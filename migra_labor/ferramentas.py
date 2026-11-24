# ==============================================================
# FERRAMENTAS: estimadores e cálculos usados em vários scripts
# --------------------------------------------------------------
# Funciona como um arquivo .ado do Stata: os scripts chamam estas
# funções, mas não é preciso ler o que está aqui para acompanhar o
# passo a passo da análise. Cada função diz o que recebe e devolve.
#
#   1. Resultado de uma regressão (tabela, teste de Wald, diferença)
#   2. Regressões individuais com efeitos fixos (modelo básico, inserção):
#      regressao_ef, regressao_ef_multiplos
#   3. Regressões entre microrregiões (modelo auxiliar, externalidade):
#      preparar, mqo, mq2e, primeiros_estagios, residualizar_exposicao,
#      erros_akm, pesos_rotemberg
#   4. Matrizes origem-destino e distâncias:
#      matriz_od, participacoes_linha, matrizes_exposicao,
#      distancia_cosseno, quantil_ponderado
# ==============================================================

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats


# ==============================================================
# 1. RESULTADO DE UMA REGRESSÃO
# ==============================================================
class Resultado:
    """Guarda coeficientes (b), variância (V), observações (n) e número de clusters (G).

    Os valores-p usam a distribuição t com G - 1 graus de liberdade, como o
    vce(cluster) do Stata.
    """

    def __init__(self, nomes, b, V, n, G):
        self.nomes = list(nomes)
        self.b = np.asarray(b)
        self.V = np.asarray(V)
        self.n = n
        self.G = G

    @property
    def ep(self):
        return np.sqrt(np.diag(self.V))

    def tabela(self) -> pd.DataFrame:
        """Tabela com coef, ep e p, uma linha por variável."""
        t = self.b / self.ep
        p = 2 * stats.t.sf(np.abs(t), self.G - 1)
        return pd.DataFrame({"coef": self.b, "ep": self.ep, "p": p}, index=self.nomes)

    def wald(self, R, r=None) -> tuple[float, float]:
        """Teste de Wald de R b = r. Devolve (F, valor-p)."""
        R = np.atleast_2d(R)
        r = np.zeros(R.shape[0]) if r is None else r
        d = R @ self.b - r
        F = float(d @ np.linalg.solve(R @ self.V @ R.T, d) / R.shape[0])
        return F, float(stats.f.sf(F, R.shape[0], self.G - 1))

    def diferenca(self, a: str, c: str) -> tuple[float, float, float]:
        """Diferença entre os coeficientes a e c: (diferença, erro-padrão, valor-p)."""
        R = np.zeros(len(self.nomes))
        R[self.nomes.index(a)], R[self.nomes.index(c)] = 1, -1
        d = float(R @ self.b)
        return d, float(np.sqrt(R @ self.V @ R)), self.wald(R)[1]


# ==============================================================
# 2. REGRESSÕES INDIVIDUAIS COM EFEITOS FIXOS (MODELO BÁSICO)
# --------------------------------------------------------------
# Equivalem a reghdfe y x, absorb(ef) vce(cluster c) com pesos.
# ==============================================================
def regressao_ef(dados: pl.DataFrame | pl.LazyFrame, y: str, xs: list[str], ef: list[str],
                 cluster: str, peso: str = "peso") -> Resultado:  # fmt: skip
    """MQO ponderado com UM efeito fixo, calculado por momentos (somas) em polars.

    Pensada para milhões de linhas: o EF sai por desvio da média ponderada do grupo;
    X'WX e X'Wy são somas de produtos; os escores somados por cluster dão a variância.
    Linhas com ausentes em y ou xs são descartadas.
    """
    cols = [y, *xs]
    ids = list(dict.fromkeys([*ef, cluster]))  # o cluster pode coincidir com o EF
    lf = dados.lazy().select(*ids, peso, *[pl.col(c).cast(pl.Float64) for c in cols]).drop_nulls()
    w = pl.col(peso)
    medias = lf.group_by(ef).agg([((pl.col(c) * w).sum() / w.sum()).alias(f"_m_{c}") for c in cols])
    dm = lf.join(medias, on=ef).select(
        cluster, peso, *[(pl.col(c) - pl.col(f"_m_{c}")).alias(c) for c in cols]
    )

    k = len(xs)
    pares = [(i, j) for i in range(k) for j in range(i, k)]
    mom = dm.select(
        n=pl.len(), sw=w.sum(),
        *[(w * pl.col(xs[i]) * pl.col(xs[j])).sum().alias(f"xx{i}_{j}") for i, j in pares],
        *[(w * pl.col(x) * pl.col(y)).sum().alias(f"xy{i}") for i, x in enumerate(xs)],
    ).collect().row(0, named=True)  # fmt: skip
    XX = np.zeros((k, k))
    for i, j in pares:
        XX[i, j] = XX[j, i] = mom[f"xx{i}_{j}"]
    Xy = np.array([mom[f"xy{i}"] for i in range(k)])
    bread = np.linalg.inv(XX)
    b = bread @ Xy

    e = pl.col(y) - pl.sum_horizontal([float(bi) * pl.col(x) for bi, x in zip(b, xs)])
    S = (
        dm.with_columns(_e=e)
        .group_by(cluster)
        .agg([(w * pl.col(x) * pl.col("_e")).sum().alias(x) for x in xs])
        .collect()
        .select(xs)
        .to_numpy()
    )
    n, G = mom["n"], S.shape[0]
    c = G / (G - 1) * (n - 1) / (n - k)  # EF aninhado no cluster não entra na correção
    V = c * bread @ (S.T @ S) @ bread
    return Resultado(xs, b, V, n, G)


def regressao_ef_multiplos(dados: pl.DataFrame | pl.LazyFrame, y: str, xs: list[str],
                           ef: list[str], cluster: str, peso: str = "peso",
                           tol: float = 1e-9, maxit: int = 2000) -> Resultado:  # fmt: skip
    """MQO ponderado com VÁRIOS efeitos fixos, retirados por projeções alternadas.

    Para amostras que cabem na memória (só migrantes). Os EF são retirados em
    sequência até que a maior correção, relativa ao desvio-padrão da coluna, fique
    abaixo de tol. A correção de graus de liberdade segue regressao_ef.
    """
    cols = [y, *xs]
    ids = list(dict.fromkeys([*ef, cluster]))
    d = (
        dados.lazy().select(*ids, peso, *[pl.col(c).cast(pl.Float64) for c in cols])
        .drop_nulls().collect()
    )  # fmt: skip
    w = d[peso].to_numpy()
    V = d.select(cols).to_numpy().copy()
    codigos = [np.unique(d[f].to_numpy(), return_inverse=True)[1] for f in ef]
    somas_w = [np.bincount(g, weights=w) for g in codigos]
    escala = V.std(0)
    escala[escala == 0] = 1
    for _ in range(maxit):
        delta = 0.0
        for g, s in zip(codigos, somas_w):
            medias = np.column_stack(
                [np.bincount(g, weights=w * V[:, j]) for j in range(V.shape[1])]
            ) / s[:, None]
            V -= medias[g]
            delta = max(delta, float((np.abs(medias) / escala).max()))
        if delta < tol:
            break
    yv, X = V[:, 0], V[:, 1:]
    Xw = X * w[:, None]
    bread = np.linalg.inv(Xw.T @ X)
    b = bread @ Xw.T @ yv
    e = yv - X @ b
    cl = np.unique(d[cluster].to_numpy(), return_inverse=True)[1]
    S = np.column_stack([np.bincount(cl, weights=Xw[:, j] * e) for j in range(X.shape[1])])
    n, k, G = len(yv), X.shape[1], S.shape[0]
    c = G / (G - 1) * (n - 1) / (n - k)
    return Resultado(xs, b, c * bread @ (S.T @ S) @ bread, n, G)


# ==============================================================
# 3. REGRESSÕES ENTRE MICRORREGIÕES (MODELO AUXILIAR)
# --------------------------------------------------------------
# Os efeitos fixos (de UF) são retirados por desvio da média ponderada
# do grupo e os controles por Frisch-Waugh-Lovell. Os coeficientes de
# interesse e a variância agrupada coincidem com os da regressão
# completa (a correção de graus de liberdade conta EF e controles).
# ==============================================================
class DadosIV:
    """Variáveis já sem efeitos fixos e sem controles, prontas para estimar."""

    def __init__(self, y, X, Z, w, cl, k_absorvidos, nomes_x, nomes_z):
        self.y = y  # desfecho
        self.X = X  # regressores de interesse (endógenos ou não)
        self.Z = Z  # instrumentos excluídos (ou None)
        self.w = w  # pesos
        self.cl = cl  # rótulo do cluster de cada observação
        self.k_absorvidos = k_absorvidos  # EF + controles, para os graus de liberdade
        self.nomes_x = list(nomes_x)
        self.nomes_z = list(nomes_z)


def tirar_media_por_grupo(df: pd.DataFrame, cols: list[str], ef: str | None, peso: str):
    """Desvio de cada coluna em relação à média ponderada do grupo ef (ou geral)."""
    if ef is None:
        mu = (df[cols].mul(df[peso], axis=0)).sum() / df[peso].sum()
        return df[cols] - mu
    W = df[peso]
    soma = df[cols].mul(W, axis=0).groupby(df[ef]).transform("sum")
    return df[cols] - soma.div(W.groupby(df[ef]).transform("sum"), axis=0)


def residualizar(A: np.ndarray, C: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Resíduo da regressão ponderada de cada coluna de A nas colunas de C."""
    if C.shape[1] == 0:
        return A
    sw = np.sqrt(w)[:, None]
    coef = np.linalg.lstsq(C * sw, A * sw, rcond=None)[0]
    return A - C @ coef


def preparar(df: pd.DataFrame, y: str, x: list[str], controles: list[str],
             z: list[str] | None = None, ef: str | None = "uf", peso: str = "P2010",
             cluster: str = "meso") -> DadosIV:  # fmt: skip
    """Monta y, X e Z sem efeitos fixos e sem controles (descarta linhas com ausentes)."""
    cols = [y, *x, *controles, *(z or [])]
    d = df.dropna(subset=cols)
    dm = tirar_media_por_grupo(d, cols, ef, peso)
    w = d[peso].to_numpy(float)
    C = dm[controles].to_numpy(float)
    n_ef = d[ef].nunique() if ef else 1
    return DadosIV(
        y=residualizar(dm[[y]].to_numpy(float), C, w).ravel(),
        X=residualizar(dm[x].to_numpy(float), C, w),
        Z=residualizar(dm[z].to_numpy(float), C, w) if z else None,
        w=w, cl=d[cluster].to_numpy(), k_absorvidos=n_ef + len(controles),
        nomes_x=x, nomes_z=z or [],
    )  # fmt: skip


def variancia_cluster(bread: np.ndarray, S: np.ndarray, cl: np.ndarray, k: int) -> np.ndarray:
    """Variância sanduíche com escores S somados por cluster e correção de pequenas amostras."""
    n, G = len(cl), len(np.unique(cl))
    g = pd.DataFrame(S).groupby(cl).sum().to_numpy()
    c = G / (G - 1) * (n - 1) / (n - k)
    return c * bread @ (g.T @ g) @ bread


def mqo(D: DadosIV, X: np.ndarray | None = None, nomes: list[str] | None = None) -> Resultado:
    """MQO ponderado de D.y em D.X (ou em X), erros agrupados."""
    X = D.X if X is None else X
    Xw = X * D.w[:, None]
    bread = np.linalg.inv(Xw.T @ X)
    b = bread @ Xw.T @ D.y
    e = D.y - X @ b
    V = variancia_cluster(bread, X * (D.w * e)[:, None], D.cl, X.shape[1] + D.k_absorvidos)
    return Resultado(nomes or D.nomes_x, b, V, len(D.y), len(np.unique(D.cl)))


def mq2e(D: DadosIV) -> Resultado:
    """Mínimos quadrados em dois estágios (2SLS), ponderado, erros agrupados."""
    Zw = D.Z * D.w[:, None]
    Xhat = D.Z @ np.linalg.solve(Zw.T @ D.Z, Zw.T @ D.X)
    Xhw = Xhat * D.w[:, None]
    bread = np.linalg.inv(Xhw.T @ D.X)
    b = bread @ Xhw.T @ D.y
    e = D.y - D.X @ b
    V = variancia_cluster(bread, Xhat * (D.w * e)[:, None], D.cl, D.X.shape[1] + D.k_absorvidos)
    return Resultado(D.nomes_x, b, V, len(D.y), len(np.unique(D.cl)))


def _r2_parcial(x: np.ndarray, Z: np.ndarray, w: np.ndarray) -> float:
    sw = np.sqrt(w)
    b = np.linalg.lstsq(Z * sw[:, None], x * sw, rcond=None)[0]
    e = x - Z @ b
    return float(1 - (w * e**2).sum() / (w * x**2).sum())


def primeiros_estagios(D: DadosIV) -> pd.DataFrame:
    """Uma linha por endógena: coeficientes dos instrumentos, F conjunto, F de
    Sanderson-Windmeijer (2016) e R² parcial, com variância agrupada."""
    linhas = []
    kz, p = D.Z.shape[1], D.X.shape[1]
    for j, nome in enumerate(D.nomes_x):
        fs = mqo(DadosIV(D.X[:, j], D.Z, None, D.w, D.cl, D.k_absorvidos, D.nomes_z, []))
        F, _ = fs.wald(np.eye(kz))
        # Sanderson-Windmeijer: residualiza x_j nas demais endógenas instrumentadas
        outras = [i for i in range(p) if i != j]
        if outras:
            Dj = DadosIV(D.X[:, j], D.X[:, outras], D.Z, D.w, D.cl, D.k_absorvidos, [], [])
            delta = mq2e(Dj).b
            eps = D.X[:, j] - D.X[:, outras] @ delta
            sw = mqo(DadosIV(eps, D.Z, None, D.w, D.cl, D.k_absorvidos, D.nomes_z, []))
            F_sw = sw.wald(np.eye(kz))[0] * kz / (kz - len(outras))
        else:
            F_sw = F
        linhas.append({"endogena": nome,
                       **{f"coef_{z}": c for z, c in zip(D.nomes_z, fs.b)},
                       **{f"ep_{z}": s for z, s in zip(D.nomes_z, fs.ep)},
                       "F_instrumentos": F, "F_SW": F_sw,
                       "R2_parcial": _r2_parcial(D.X[:, j], D.Z, D.w)})  # fmt: skip
    return pd.DataFrame(linhas)


def residualizar_exposicao(df: pd.DataFrame, A: np.ndarray, controles: list[str]) -> np.ndarray:
    """Retira de cada coluna de A (destino x origem) os EF de UF e os controles."""
    w = df["P2010"].to_numpy()
    g = df["uf"].to_numpy()
    out = A.copy()
    for u in np.unique(g):
        m = g == u
        out[m] -= (w[m, None] * out[m]).sum(0) / w[m].sum()
    C = tirar_media_por_grupo(df, controles, "uf", "P2010").to_numpy(float)
    return residualizar(out, C, w)


def erros_akm(A_res: list[np.ndarray], O: np.ndarray, D: DadosIV, r: Resultado) -> np.ndarray:
    """Variância de Adão, Kolesár e Morales (2019) para o 2SLS shift-share.

    A_res: uma matriz de exposição (destino x origem) residualizada por instrumento;
    O: choque comum de cada origem. V = H^-1 [sum_o O_o^2 r_o r_o'] H^-T, com
    r_ko = sum_d A_k,do w_d e_d.
    """
    e = D.y - D.X @ r.b
    H = (D.Z * D.w[:, None]).T @ D.X
    R = np.column_stack([A.T @ (D.w * e) for A in A_res])
    meio = (R * O[:, None] ** 2).T @ R
    Hi = np.linalg.inv(H)
    return Hi @ meio @ Hi.T


def pesos_rotemberg(df: pd.DataFrame, y: str, x: str, controles: list[str], A: np.ndarray,
                    O: np.ndarray, outros_z: list[str] | None = None) -> pd.DataFrame:  # fmt: skip
    """Pesos de Rotemberg por origem (Goldsmith-Pinkham, Sorkin e Swift, 2020).

    Modelo exatamente identificado de x com o instrumento sem leave-one-out Z0 = A O,
    com EF de UF, os controles e os instrumentos de outros_z como controles.
    A: exposição destino x origem; O: choque de cada origem. O 2SLS se decompõe em
    beta = soma_o alpha_o beta_o, com alpha_o = O_o z_o'x / soma(O z'x) e
    beta_o = z_o'y / z_o'x, onde z_o é a coluna de A sem EF e sem controles.
    Devolve uma linha por origem (alpha, beta_o) e, em todas, o beta implícito.
    """
    outros_z = outros_z or []
    D = preparar(df, y, [x], controles + outros_z)
    assert len(D.y) == len(df), "a base tem ausentes: a exposição não casaria com as linhas"
    A_res = residualizar_exposicao(df, A, controles)
    if outros_z:
        # os outros instrumentos, já sem EF e sem os controles, também saem da exposição
        C = tirar_media_por_grupo(df, controles, "uf", "P2010").to_numpy(float)
        Z_outros = tirar_media_por_grupo(df, outros_z, "uf", "P2010").to_numpy(float)
        A_res = residualizar(A_res, residualizar(Z_outros, C, D.w), D.w)
    zx = A_res.T @ (D.w * D.X[:, 0])
    zy = A_res.T @ (D.w * D.y)
    numerador = O * zx
    with np.errstate(divide="ignore", invalid="ignore"):
        beta_o = zy / zx
    return pd.DataFrame({"origem": df["d"].to_numpy(), "alpha": numerador / numerador.sum(),
                         "beta_o": beta_o, "beta": (O * zy).sum() / numerador.sum()})  # fmt: skip


# ==============================================================
# 4. MATRIZES ORIGEM-DESTINO E DISTÂNCIAS
# ==============================================================
def matriz_od(pares: pl.DataFrame, coluna: str, regioes: list[str]) -> np.ndarray:
    """Matriz origem (linhas) x destino (colunas) com os valores de `coluna`.

    `pares` tem as colunas o, d e `coluna`; pares ausentes ficam com zero.
    """
    idx = {r: i for i, r in enumerate(regioes)}
    M = np.zeros((len(regioes), len(regioes)))
    M[[idx[o] for o in pares["o"]], [idx[d] for d in pares["d"]]] = pares[coluna].to_numpy()
    return M


def participacoes_linha(M: np.ndarray) -> np.ndarray:
    """s_od = M_od / soma_d' M_od' (cada linha soma 1; linhas zeradas continuam zero)."""
    total = M.sum(1, keepdims=True)
    return np.divide(M, total, out=np.zeros_like(M), where=total > 0)


def matrizes_exposicao(S: np.ndarray, distante: np.ndarray, P: np.ndarray) -> dict:
    """Exposição de cada destino (linhas) a cada origem (colunas), A_do = s_od / P_d.

    S: shares origem x destino; distante: matriz booleana origem x destino; P: população
    de cada destino. Devolve A para o influxo agregado e para os pares distantes e
    próximos; o instrumento sem leave-one-out de cada um é A @ O.
    """
    A = S.T / P[:, None]
    return {"agregada": A, "dist": A * distante.T, "prox": A * ~distante.T}


def distancia_cosseno(participacoes: pl.DataFrame) -> pl.DataFrame:
    """D_od = 1 - cos(omega_o, omega_d) para todos os pares de regiões (Jaffe, 1986).

    participacoes: colunas r (região), j (setor) e w (participação no emprego).
    Devolve o, d e D (sem os pares o = d).
    """
    largo = participacoes.pivot(on="j", index="r", values="w", sort_columns=True).fill_null(0)
    largo = largo.sort("r")
    W = largo.drop("r").to_numpy()
    Wn = W / np.linalg.norm(W, axis=1, keepdims=True)
    D = 1 - Wn @ Wn.T
    regs = largo["r"].to_list()
    n = len(regs)
    return pl.DataFrame(
        {"o": np.repeat(regs, n), "d": np.tile(regs, n), "D": D.ravel().clip(0, None)}
    ).filter(pl.col("o") != pl.col("d"))


def quantil_ponderado(x: np.ndarray, w: np.ndarray, q: float) -> float:
    """Quantil q de x com pesos w (primeiro valor cujo peso acumulado atinge q)."""
    o = np.argsort(x)
    acumulado = np.cumsum(w[o]) / w.sum()
    return float(x[o][np.searchsorted(acumulado, q)])

"""Diagnósticos do instrumento de Card no Bloco A (guia, seções 8.1 a 8.3).

    1. Erros AKM (Adão, Kolesár e Morales, 2019) para o 2SLS com o choque comum O_o, sem
       leave-one-out, como recomenda o guia para essa inferência.
    2. Conjuntos de confiança de Anderson-Rubin (1949) para beta_L e beta_H, por projeção do
       teste conjunto (conservador), com variância agrupada por mesorregião.
    3. Pesos de Rotemberg (Goldsmith-Pinkham, Sorkin e Swift, 2020) por origem, em cada grupo,
       no modelo exatamente identificado de m_k com Z_k (Z_{-k} entra como controle).
    4. Balanceamento: níveis de 2010 dos desfechos e características dos destinos regredidos nos
       instrumentos, com os controles e os efeitos fixos de UF.

Regras de decisão (Tabela 15 do guia): origem com peso de Rotemberg acima de 0,3 ou número
efetivo de choques abaixo de 20 -> reestimar sem a origem dominante; instrumento que prevê níveis
de 2010 -> incluir a característica desbalanceada nos controles e reportar as duas versões.

Saídas em reports/bloco_a: diag_akm_ar.csv, diag_rotemberg.csv e diag_balanceamento.csv.
"""

from pathlib import Path

from loguru import logger
import numpy as np
import pandas as pd
from scipy import stats
import typer

from migra_labor.config import INTERIM_DATA_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from migra_labor.modeling import iv
from migra_labor.modeling.block_a import CONTROLES, ENDOG, INSTR, PRIMARIOS

app = typer.Typer()

ROTEMBERG_MAX, N_EFETIVO_MIN = 0.3, 20
BALANCO = {
    "y10_formalidade_todos": "formalidade 2010",
    "y10_ln_rend_todos_aj": "log rendimento 2010 (aj.)",
    "y10_ocupacao_todos": "ocupação 2010",
    "y10_tf_todos": "TF 2010",
    "y10_pobreza_todos": "pobreza 2010",
    "y10_desocupacao_todos": "desocupação 2010",
    "emig_0510": "emigração 2005-10",
    "mt": "influxo 2005-10",
}


def share_matrices(df: pd.DataFrame, input_dir: Path):
    """A (destino x origem) = s_od / P_d, choque comum O_o e grupo de cada origem."""
    regs = df["d"].tolist()
    idx = {r: i for i, r in enumerate(regs)}
    n = len(regs)
    ex = pd.read_parquet(input_dir / "exposicao_od.parquet")
    S = np.zeros((n, n))  # origem x destino
    S[ex["o"].map(idx), ex["d"].map(idx)] = ex["s"]
    fl = pd.read_parquet(input_dir / "fluxos_od.parquet").query("janela == '12-22'")
    M = np.zeros((n, n))
    M[fl["o"].map(idx), fl["d"].map(idx)] = fl["M"]
    grupo = pd.read_parquet(input_dir / "complexidade_micro.parquet").set_index("d").loc[
        regs, "grupo"].to_numpy()  # fmt: skip
    A = S.T / df["P2010"].to_numpy()[:, None]
    return A, M.sum(1), M, S, grupo


def residualize_cols(df: pd.DataFrame, A: np.ndarray, controls: list[str]) -> np.ndarray:
    """Remove EF de UF (média ponderada) e controles de cada coluna de A."""
    w = df["P2010"].to_numpy()
    g = df["uf"].to_numpy()
    out = A.copy()
    for u in np.unique(g):
        m = g == u
        out[m] -= (w[m, None] * out[m]).sum(0) / w[m].sum()
    C = iv.demean(df, controls, "uf", "P2010").to_numpy(float)
    return iv.residualize(out, C, w)


def akm(df, A_res, O, grupo, D: iv.Data, r: iv.Result) -> np.ndarray:
    """V_AKM = H^-1 [sum_o O_o^2 r_o r_o'] H^-T, r_o = sum_d A~_do w_d e_d no instrumento k(o)."""
    e = D.y - D.X @ r.b
    H = (D.Z * D.w[:, None]).T @ D.X
    R = A_res.T @ (D.w * e)  # por origem
    meat = np.zeros((2, 2))
    for k, kk in enumerate(("L", "H")):
        m = grupo == kk
        meat[k, k] = ((O[m] * R[m]) ** 2).sum()
    Hi = np.linalg.inv(H)
    return Hi @ meat @ Hi.T


def anderson_rubin(D: iv.Data, b_hat: np.ndarray, se: np.ndarray, alpha: float = 0.05,
                   n_grid: int = 241, width: float = 6.0) -> dict:  # fmt: skip
    """Projeção do conjunto de AR conjunto em cada coordenada (grade em torno do 2SLS)."""
    grids = [np.linspace(b - width * s, b + width * s, n_grid) for b, s in zip(b_hat, se)]
    Zw = D.Z * D.w[:, None]
    bread = np.linalg.inv(Zw.T @ D.Z)
    piy, piX = bread @ Zw.T @ D.y, bread @ Zw.T @ D.X
    ey, eX = D.y - D.Z @ piy, D.X - D.Z @ piX
    G = len(np.unique(D.cl))
    n, kz = len(D.y), D.Z.shape[1]
    c = G / (G - 1) * (n - 1) / (n - kz - D.k_absorbed)
    clus = pd.Series(D.cl).factorize()[0]
    # escores agregados por cluster, lineares em b: S_g(b) = Sy_g - SX_g b
    Sy = np.zeros((G, kz))
    SX = np.zeros((G, kz, D.X.shape[1]))
    np.add.at(Sy, clus, Zw * ey[:, None])
    np.add.at(SX, clus, Zw[:, :, None] * eX[:, None, :])
    crit = stats.f.ppf(1 - alpha, kz, G - 1)
    accept = np.zeros((n_grid, n_grid), bool)
    for i, bL in enumerate(grids[0]):
        B = np.column_stack([np.full(n_grid, bL), grids[1]])  # n_grid x 2
        coef = piy[None, :] - B @ piX.T  # coeficientes de Z na regressão de y - Xb em Z
        Sg = Sy[None] - np.einsum("gkp,bp->bgk", SX, B)
        meat = np.einsum("bgk,bgl->bkl", Sg, Sg)
        V = c * bread[None] @ meat @ bread[None]
        F = np.einsum("bk,bk->b", coef, np.linalg.solve(V, coef[..., None])[..., 0]) / kz
        accept[i] = F < crit
    out = {}
    for j, name in enumerate(D.xnames):
        ok = grids[j][accept.any(axis=1 - j)]
        edge = ok.size and (ok.min() == grids[j][0] or ok.max() == grids[j][-1])
        out[f"AR_{name}"] = (f"[{ok.min():.3f}, {ok.max():.3f}]" + (" (borda)" if edge else "")
                             if ok.size else "vazio")  # fmt: skip
    return out


def rotemberg(df, A_res, O, grupo, y: str) -> pd.DataFrame:
    """Pesos de Rotemberg no modelo exatamente identificado de m_k com Z_k (Z_{-k} controle)."""
    rows = []
    for kk in ("L", "H"):
        other = "Z_H" if kk == "L" else "Z_L"
        ctrl = CONTROLES + [other]
        D = iv.prepare(df, y, [f"m_{kk}"], ctrl)
        # Z_{-k} sem EF e sem os demais controles; A_res já está ortogonal a eles (FWL)
        Cx = iv.demean(df, CONTROLES, "uf", "P2010").to_numpy(float)
        C = iv.residualize(iv.demean(df, [other], "uf", "P2010").to_numpy(float), Cx, D.w)
        Ak = iv.residualize(A_res[:, grupo == kk], C, D.w)
        Ok = O[grupo == kk]
        x, yv, w = D.X[:, 0], D.y, D.w
        zx = Ak.T @ (w * x)  # por origem
        num = Ok * zx
        alpha = num / num.sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            beta_o = (Ak.T @ (w * yv)) / zx
        beta = (Ok * (Ak.T @ (w * yv))).sum() / num.sum()
        orig = df["d"].to_numpy()[grupo == kk]
        rows.append(pd.DataFrame({"grupo": kk, "desfecho": y, "origem": orig, "alpha": alpha,
                                  "beta_o": beta_o, "beta_2sls_k": beta}))  # fmt: skip
    return pd.concat(rows)


def balance(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for v, label in BALANCO.items():
        D = iv.prepare(df, v, INSTR, CONTROLES)
        r = iv.ols(D)
        sd = np.sqrt(np.cov(df[v], aweights=df["P2010"]))
        t = r.table()
        rows.append({"variavel": label,
                     **{f"coef_{z}_dp": t.loc[z, "coef"] * df[z].std() / sd for z in INSTR},
                     **{f"p_{z}": t.loc[z, "p"] for z in INSTR},
                     "p_conjunto": r.wald(np.eye(2))[1]})  # fmt: skip
    return pd.DataFrame(rows)


@app.command()
def main(input_path: Path = PROCESSED_DATA_DIR / "bloco_a.parquet",
         input_dir: Path = INTERIM_DATA_DIR, output_dir: Path = REPORTS_DIR / "bloco_a"):  # fmt: skip
    df = pd.read_parquet(input_path).sort_values("d").reset_index(drop=True)
    A, O, M, S, grupo = share_matrices(df, input_dir)

    # instrumento com o choque comum (sem leave-one-out), usado na inferência AKM
    for kk in ("L", "H"):
        df[f"Z0_{kk}"] = A[:, grupo == kk] @ O[grupo == kk]
    logger.info(
        "corr(Z, Z sem LOO): "
        + ", ".join(f"{k} {np.corrcoef(df[f'Z_{k}'], df[f'Z0_{k}'])[0, 1]:.3f}" for k in "LH")
    )
    A_res = residualize_cols(df, A, CONTROLES)

    rows, rot = [], []
    for nome, pat in PRIMARIOS.items():
        y = pat.format(g="todos")
        D = iv.prepare(df, y, ENDOG, CONTROLES, INSTR)
        r = iv.tsls(D)
        D0 = iv.prepare(df, y, ENDOG, CONTROLES, ["Z0_L", "Z0_H"])
        r0 = iv.tsls(D0)
        # checagem: Z0 residualizado = A~ O (linearidade da residualização)
        assert np.allclose(D0.Z[:, 0], A_res[:, grupo == "L"] @ O[grupo == "L"], atol=1e-8)
        se_akm = np.sqrt(np.diag(akm(df, A_res, O, grupo, D0, r0)))
        ar = anderson_rubin(D, r.b, r.se)
        for j, m in enumerate(ENDOG):
            rows.append({"desfecho": nome, "variavel": m, "coef_LOO": r.b[j],
                         "ep_cluster": r.se[j], "coef_sem_LOO": r0.b[j],
                         "ep_cluster_sem_LOO": r0.se[j], "ep_AKM": se_akm[j],
                         "p_AKM": 2 * stats.norm.sf(abs(r0.b[j] / se_akm[j])),
                         "AR_95": ar[f"AR_{m}"]})  # fmt: skip
        rot.append(rotemberg(df, A_res, O, grupo, y))

    res = pd.DataFrame(rows)
    res.to_csv(output_dir / "diag_akm_ar.csv", index=False)
    logger.info(f"Inferência (2SLS de Card):\n{res.round(3).to_string(index=False)}")

    rot = pd.concat(rot)
    rot.to_csv(output_dir / "diag_rotemberg.csv", index=False)
    cx = pd.read_parquet(input_dir / "complexidade_micro.parquet").set_index("d")
    for kk in ("L", "H"):
        r_k = rot[(rot["grupo"] == kk) & (rot["desfecho"] == PRIMARIOS["ocupacao"].format(g="todos"))]
        top = r_k.nlargest(5, "alpha").assign(
            uf=lambda t: t["origem"].str[:2], eci=lambda t: cx.loc[t["origem"], "eci"].to_numpy()
        )
        neg = r_k.loc[r_k["alpha"] < 0, "alpha"].sum()
        n_eff = 1 / (r_k["alpha"] ** 2).sum()
        logger.info(
            f"Rotemberg, grupo {kk} (ocupação): soma dos negativos {neg:.3f}, "
            f"1/HHI dos pesos {n_eff:.1f}, beta do modelo {r_k['beta_2sls_k'].iloc[0]:.3f}\n"
            f"{top[['origem', 'uf', 'eci', 'alpha', 'beta_o']].round(3).to_string(index=False)}"
        )
        if r_k["alpha"].max() > ROTEMBERG_MAX:
            logger.warning(f"Origem com peso de Rotemberg acima de {ROTEMBERG_MAX} no grupo {kk}")

    bal = balance(df)
    bal.to_csv(output_dir / "diag_balanceamento.csv", index=False)
    logger.info(f"Balanceamento (coef. em dp do desfecho por dp do instrumento):\n"
                f"{bal.round(3).to_string(index=False)}")  # fmt: skip

    # regras de decisão: sem as origens dominantes; com as características desbalanceadas
    dominantes = rot.query("alpha > @ROTEMBERG_MAX")["origem"].unique().tolist()
    desbal = [v for v, lab in BALANCO.items()
              if v != "mt" and bal.set_index("variavel").loc[lab, "p_conjunto"] < 0.05]  # fmt: skip
    regs = df["d"].to_numpy()
    keep = ~np.isin(regs, dominantes)
    O_loo = M.sum(1, keepdims=True) - M
    for kk in ("L", "H"):
        m = (grupo == kk) & keep
        df[f"Zd_{kk}"] = (S[m] * O_loo[m]).sum(0) / df["P2010"].to_numpy()
    especs = {
        "principal": (INSTR, CONTROLES),
        f"sem origens {', '.join(dominantes)}": (["Zd_L", "Zd_H"], CONTROLES),
        f"+ controles {', '.join(desbal)}": (INSTR, CONTROLES + desbal),
    }
    rows = []
    for nome, pat in PRIMARIOS.items():
        for esp, (z, ctrl) in especs.items():
            r = iv.tsls(iv.prepare(df, pat.format(g="todos"), ENDOG, ctrl, z))
            for j, mname in enumerate(ENDOG):
                rows.append({"desfecho": nome, "variavel": mname, "especificacao": esp,
                             "est": f"{r.b[j]:.3f} ({r.se[j]:.3f})"})  # fmt: skip
    regras = pd.DataFrame(rows).pivot_table(
        index=["desfecho", "variavel"], columns="especificacao", values="est", aggfunc="first"
    )[list(especs)]
    regras.to_csv(output_dir / "diag_regras.csv")
    logger.info(f"Regras de decisão (2SLS de Card, ep agrupado):\n{regras.to_string()}")
    logger.success(f"Diagnósticos salvos em {output_dir}")


if __name__ == "__main__":
    app()

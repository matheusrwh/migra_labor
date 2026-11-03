"""Estimadores lineares ponderados com efeitos fixos absorvidos e erros agrupados.

Os efeitos fixos são removidos por desvio em relação à média ponderada do grupo e os controles
exógenos por Frisch-Waugh-Lovell; nos dois casos os coeficientes de interesse e a matriz de
variância agrupada coincidem com os da regressão completa (com a correção de graus de
liberdade contando efeitos fixos e controles).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class Data:
    """Variáveis já sem efeitos fixos e sem controles, prontas para estimar."""

    y: np.ndarray
    X: np.ndarray  # regressores de interesse (endógenos ou não)
    Z: np.ndarray | None  # instrumentos excluídos
    w: np.ndarray
    cl: np.ndarray  # rótulos de cluster
    k_absorbed: int  # efeitos fixos + controles, para os graus de liberdade
    xnames: list[str]
    znames: list[str]


def demean(df: pd.DataFrame, cols: list[str], fe: str | None, w: str) -> pd.DataFrame:
    if fe is None:
        mu = (df[cols].mul(df[w], axis=0)).sum() / df[w].sum()
        return df[cols] - mu
    W = df[w]
    num = df[cols].mul(W, axis=0).groupby(df[fe]).transform("sum")
    return df[cols] - num.div(W.groupby(df[fe]).transform("sum"), axis=0)


def residualize(A: np.ndarray, C: np.ndarray, w: np.ndarray) -> np.ndarray:
    if C.shape[1] == 0:
        return A
    sw = np.sqrt(w)[:, None]
    coef = np.linalg.lstsq(C * sw, A * sw, rcond=None)[0]
    return A - C @ coef


def prepare(
    df: pd.DataFrame, y: str, x: list[str], controls: list[str], z: list[str] | None = None,
    fe: str | None = "uf", w: str = "P2010", cluster: str = "meso",
) -> Data:  # fmt: skip
    cols = [y, *x, *controls, *(z or [])]
    d = df.dropna(subset=cols)
    dm = demean(d, cols, fe, w)
    wt = d[w].to_numpy(float)
    C = dm[controls].to_numpy(float)
    r = lambda c: residualize(dm[c].to_numpy(float), C, wt)  # noqa: E731
    n_fe = d[fe].nunique() if fe else 1
    return Data(
        y=r([y]).ravel(), X=r(x), Z=r(z) if z else None, w=wt, cl=d[cluster].to_numpy(),
        k_absorbed=n_fe + len(controls), xnames=list(x), znames=list(z or []),
    )  # fmt: skip


def _meat(S: np.ndarray, cl: np.ndarray) -> np.ndarray:
    """Soma dos produtos externos dos escores agregados por cluster."""
    g = pd.DataFrame(S).groupby(cl).sum().to_numpy()
    return g.T @ g


def _cluster_V(bread: np.ndarray, S: np.ndarray, cl: np.ndarray, k: int) -> np.ndarray:
    n, G = len(cl), len(np.unique(cl))
    c = G / (G - 1) * (n - 1) / (n - k)
    return c * bread @ _meat(S, cl) @ bread


@dataclass
class Result:
    names: list[str]
    b: np.ndarray
    V: np.ndarray
    n: int
    G: int

    @property
    def se(self) -> np.ndarray:
        return np.sqrt(np.diag(self.V))

    def wald(self, R: np.ndarray, r: np.ndarray | None = None) -> tuple[float, float]:
        """Teste de Wald de R b = r; retorna (F, p) com G-1 graus de liberdade no denominador."""
        R = np.atleast_2d(R)
        r = np.zeros(R.shape[0]) if r is None else r
        d = R @ self.b - r
        F = float(d @ np.linalg.solve(R @ self.V @ R.T, d) / R.shape[0])
        return F, float(stats.f.sf(F, R.shape[0], self.G - 1))

    def table(self) -> pd.DataFrame:
        t = self.b / self.se
        p = 2 * stats.t.sf(np.abs(t), self.G - 1)
        return pd.DataFrame({"coef": self.b, "ep": self.se, "p": p}, index=self.names)


def ols(D: Data, X: np.ndarray | None = None, names: list[str] | None = None) -> Result:
    X = D.X if X is None else X
    Xw = X * D.w[:, None]
    bread = np.linalg.inv(Xw.T @ X)
    b = bread @ Xw.T @ D.y
    e = D.y - X @ b
    V = _cluster_V(bread, X * (D.w * e)[:, None], D.cl, X.shape[1] + D.k_absorbed)
    return Result(names or D.xnames, b, V, len(D.y), len(np.unique(D.cl)))


def tsls(D: Data) -> Result:
    Zw = D.Z * D.w[:, None]
    Xhat = D.Z @ np.linalg.solve(Zw.T @ D.Z, Zw.T @ D.X)
    Xhw = Xhat * D.w[:, None]
    bread = np.linalg.inv(Xhw.T @ D.X)
    b = bread @ Xhw.T @ D.y
    e = D.y - D.X @ b
    V = _cluster_V(bread, Xhat * (D.w * e)[:, None], D.cl, D.X.shape[1] + D.k_absorbed)
    return Result(D.xnames, b, V, len(D.y), len(np.unique(D.cl)))


def first_stages(D: Data) -> pd.DataFrame:
    """Coeficientes de cada primeiro estágio, F conjunto dos instrumentos e F de
    Sanderson-Windmeijer (2016), ambos com variância agrupada."""
    rows = []
    kz, p = D.Z.shape[1], D.X.shape[1]
    for j, name in enumerate(D.xnames):
        fs = ols(Data(D.X[:, j], D.Z, None, D.w, D.cl, D.k_absorbed, D.znames, []))
        F, _ = fs.wald(np.eye(kz))
        # SW: residualiza x_j nas demais endógenas instrumentadas e testa os instrumentos
        others = [i for i in range(p) if i != j]
        if others:
            Dj = Data(D.X[:, j], D.X[:, others], D.Z, D.w, D.cl, D.k_absorbed, [], [])
            delta = tsls(Dj).b
            eps = D.X[:, j] - D.X[:, others] @ delta
            sw = ols(Data(eps, D.Z, None, D.w, D.cl, D.k_absorbed, D.znames, []))
            F_sw = sw.wald(np.eye(kz))[0] * kz / (kz - len(others))
        else:
            F_sw = F
        r2p = _partial_r2(D.X[:, j], D.Z, D.w)
        rows.append({"endogena": name, **{f"coef_{z}": c for z, c in zip(D.znames, fs.b)},
                     **{f"ep_{z}": s for z, s in zip(D.znames, fs.se)},
                     "F_instrumentos": F, "F_SW": F_sw, "R2_parcial": r2p})  # fmt: skip
    return pd.DataFrame(rows)


def cragg_donald(D: Data) -> float:
    """Menor autovalor de Cragg-Donald (homocedástico), indicativo frente a Stock-Yogo."""
    W = D.w[:, None]
    PZX = D.Z @ np.linalg.solve((D.Z * W).T @ D.Z, (D.Z * W).T @ D.X)
    V = D.X - PZX
    n, kz = len(D.y), D.Z.shape[1]
    S = (V * W).T @ V / (n - kz - D.k_absorbed)
    Si = np.linalg.inv(np.linalg.cholesky(S))
    G = Si @ ((PZX * W).T @ D.X) @ Si.T / kz
    return float(np.linalg.eigvalsh(G).min())


def _partial_r2(x: np.ndarray, Z: np.ndarray, w: np.ndarray) -> float:
    sw = np.sqrt(w)
    b = np.linalg.lstsq(Z * sw[:, None], x * sw, rcond=None)[0]
    e = x - Z @ b
    return float(1 - (w * e**2).sum() / (w * x**2).sum())


def dwh(D: Data) -> tuple[float, float]:
    """Durbin-Wu-Hausman robusto por função de controle: testa os resíduos do 1o estágio."""
    sw = np.sqrt(D.w)[:, None]
    V = D.X - D.Z @ np.linalg.lstsq(D.Z * sw, D.X * sw, rcond=None)[0]
    X = np.column_stack([D.X, V])
    r = ols(D, X, D.xnames + [f"v_{n}" for n in D.xnames])
    p = D.X.shape[1]
    return r.wald(np.eye(2 * p)[p:])

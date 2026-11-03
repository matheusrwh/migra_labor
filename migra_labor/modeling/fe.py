"""MQO ponderado com um efeito fixo de alta dimensão, calculado por momentos em polars.

Pensado para regressões individuais com milhões de linhas (Bloco B): o efeito fixo é removido
por desvio da média ponderada do grupo, X'WX e X'Wy são somas de produtos e os escores agregados
por cluster dão a variância robusta. Nada além de k colunas e uma linha por cluster chega ao
numpy.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats


@dataclass
class FEResult:
    names: list[str]
    b: np.ndarray
    V: np.ndarray
    n: int
    G: int
    sw: float

    @property
    def se(self) -> np.ndarray:
        return np.sqrt(np.diag(self.V))

    def table(self) -> pd.DataFrame:
        t = self.b / self.se
        return pd.DataFrame(
            {"coef": self.b, "ep": self.se, "p": 2 * stats.t.sf(np.abs(t), self.G - 1)},
            index=self.names,
        )

    def wald(self, R: np.ndarray) -> float:
        """Valor-p do teste de R b = 0."""
        R = np.atleast_2d(R)
        d = R @ self.b
        F = float(d @ np.linalg.solve(R @ self.V @ R.T, d) / R.shape[0])
        return float(stats.f.sf(F, R.shape[0], self.G - 1))

    def diff(self, a: str, c: str) -> tuple[float, float, float]:
        """Diferença entre dois coeficientes, seu erro-padrão e valor-p."""
        R = np.zeros(len(self.names))
        R[self.names.index(a)], R[self.names.index(c)] = 1, -1
        d = float(R @ self.b)
        return d, float(np.sqrt(R @ self.V @ R)), self.wald(R)


def felm(lf: pl.LazyFrame, y: str, xs: list[str], fe: list[str], cluster: str,
         weight: str = "peso") -> FEResult:  # fmt: skip
    cols = [y, *xs]
    ids = list(dict.fromkeys([*fe, cluster]))  # o cluster pode coincidir com o EF
    lf = lf.select(*ids, weight, *[pl.col(c).cast(pl.Float64) for c in cols]).drop_nulls()
    w = pl.col(weight)
    means = lf.group_by(fe).agg([((pl.col(c) * w).sum() / w.sum()).alias(f"_m_{c}") for c in cols])
    dm = lf.join(means, on=fe).select(
        cluster, weight, *[(pl.col(c) - pl.col(f"_m_{c}")).alias(c) for c in cols]
    )

    k = len(xs)
    pairs = [(i, j) for i in range(k) for j in range(i, k)]
    mom = dm.select(
        n=pl.len(), sw=w.sum(),
        *[(w * pl.col(xs[i]) * pl.col(xs[j])).sum().alias(f"xx{i}_{j}") for i, j in pairs],
        *[(w * pl.col(x) * pl.col(y)).sum().alias(f"xy{i}") for i, x in enumerate(xs)],
    ).collect().row(0, named=True)  # fmt: skip
    XX = np.zeros((k, k))
    for i, j in pairs:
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
    return FEResult(xs, b, V, n, G, mom["sw"])


def felm_multi(lf: pl.LazyFrame | pl.DataFrame, y: str, xs: list[str], fe: list[str],
               cluster: str, weight: str = "peso", tol: float = 1e-9,
               maxit: int = 2000) -> FEResult:  # fmt: skip
    """MQO ponderado com vários efeitos fixos, removidos por projeções alternadas.

    Para amostras que cabem na memória (só migrantes, corredores). Os EF são demeaned em
    sequência até que a maior correção, relativa ao desvio-padrão da coluna, fique abaixo de
    `tol`. A correção de graus de liberdade segue `felm` (EF aninhados no cluster não contam).
    """
    cols = [y, *xs]
    ids = list(dict.fromkeys([*fe, cluster]))
    d = (
        lf.lazy().select(*ids, weight, *[pl.col(c).cast(pl.Float64) for c in cols])
        .drop_nulls().collect()
    )  # fmt: skip
    w = d[weight].to_numpy()
    V = d.select(cols).to_numpy().copy()
    codes = [np.unique(d[f].to_numpy(), return_inverse=True)[1] for f in fe]
    sw = [np.bincount(g, weights=w) for g in codes]
    scale = V.std(0)
    scale[scale == 0] = 1
    for _ in range(maxit):
        delta = 0.0
        for g, s in zip(codes, sw):
            means = np.column_stack(
                [np.bincount(g, weights=w * V[:, j]) for j in range(V.shape[1])]
            ) / s[:, None]
            V -= means[g]
            delta = max(delta, float((np.abs(means) / scale).max()))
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
    Vb = c * bread @ (S.T @ S) @ bread
    return FEResult(xs, b, Vb, n, G, float(w.sum()))

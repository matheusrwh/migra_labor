"""Bloco B, regressão B7: substituição entre migrantes e residentes (ponte entre os blocos).

Em células de destino d, escolaridade e, faixa etária a e censo t (eq. subst. do guia):

    ln(w^{M_k} / w^N)_deat = psi_de + psi_at - (1/sigma_k) ln(L^{M_k} / L^N)_deat + u

w: média do log do rendimento do trabalho dos ocupados (média geométrica); L: ocupados
(ponderados); M_k: migrantes recentes do grupo de origem k; N: residentes estabelecidos.

A oferta relativa é instrumentada pelo influxo previsto da célula: participações históricas dos
destinos nas saídas de cada origem (00-05 para 2010, 05-10 para 2022) vezes as saídas da origem
naquela célula de escolaridade e idade, sem o próprio destino (leave-one-out).

Estimado para L e H em separado e empilhado (para testar sigma_L = sigma_H), com EF de
destino x escolaridade (x grupo) e de idade x censo (x grupo), ponderado pelos ocupados
migrantes da célula, erros agrupados por destino.

Saída: reports/bloco_b/b7_substituicao.csv.
"""

from pathlib import Path

from loguru import logger
import numpy as np
import pandas as pd
import polars as pl
import typer

from migra_labor.config import INTERIM_DATA_DIR, REPORTS_DIR
from migra_labor.modeling import iv

app = typer.Typer()

FAIXAS = [(18, 29), (30, 44), (45, 64)]
JANELA_SHARES = {2010: "00-05", 2022: "05-10"}
MIN_OBS_MIGRANTES, MIN_OBS_RESIDENTES = 5, 20


def cells(ano: int, input_dir: Path, grupos: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    faixa = pl.lit(None, pl.Int8)
    for i, (lo, hi) in enumerate(FAIXAS):
        faixa = pl.when(pl.col("idade").is_between(lo, hi)).then(pl.lit(i, pl.Int8)).otherwise(faixa)
    h = (
        pl.scan_parquet(input_dir / f"harm{ano}.parquet")
        .filter(pl.col("idade_trab") & pl.col("ocupado").fill_null(False)
                & pl.col("educ5").is_not_null() & pl.col("status").is_in(["estab", "migr_rec"]))
        .with_columns(e=pl.col("educ5"), a=faixa)
        .join(grupos.lazy(), on="o", how="left")
    )  # fmt: skip
    w = pl.col("peso")
    lnw = pl.col("ln_rend_trab")
    agg = [w.sum().alias("L"), pl.len().alias("n"),
           ((w * lnw).sum() / w.filter(lnw.is_not_null()).sum()).alias("lnw")]  # fmt: skip
    nat = h.filter(pl.col("status") == "estab").group_by("d", "e", "a").agg(agg).collect()
    mig_by_od = (
        h.filter(pl.col("status") == "migr_rec")
        .group_by("o", "d", "e", "a", "k").agg(agg).collect()
    )
    return nat, mig_by_od


def predicted(mig_by_od: pl.DataFrame, shares: pl.DataFrame) -> pl.DataFrame:
    """M^_kdea = sum_o s_od (O_oeak - M_odeak)."""
    O = mig_by_od.group_by("o", "e", "a", "k").agg(O=pl.col("L").sum())
    gross = (
        shares.join(O, on="o").with_columns(v=pl.col("s") * pl.col("O"))
        .group_by("d", "e", "a", "k").agg(bruto=pl.col("v").sum())
    )  # fmt: skip
    own = (
        mig_by_od.join(shares, on=["o", "d"])
        .with_columns(v=pl.col("s") * pl.col("L"))
        .group_by("d", "e", "a", "k").agg(proprio=pl.col("v").sum())
    )
    return gross.join(own, on=["d", "e", "a", "k"], how="left").with_columns(
        Mhat=pl.col("bruto") - pl.col("proprio").fill_null(0)
    ).select("d", "e", "a", "k", "Mhat")


def build(input_dir: Path) -> pd.DataFrame:
    grupos = pl.read_parquet(input_dir / "complexidade_micro.parquet").select(o="d", k="grupo")
    fl = pl.read_parquet(input_dir / "fluxos_od.parquet")
    partes = []
    for ano in (2010, 2022):
        nat, mig_od = cells(ano, input_dir, grupos)
        f = fl.filter(pl.col("janela") == JANELA_SHARES[ano])
        shares = f.with_columns(s=pl.col("M") / pl.col("M").sum().over("o")).select("o", "d", "s")
        mig = mig_od.group_by("d", "e", "a", "k").agg(
            L_M=pl.col("L").sum(), n_M=pl.col("n").sum(),
            lnw_M=(pl.col("lnw") * pl.col("L")).sum() / pl.col("L").filter(pl.col("lnw").is_not_null()).sum(),
        )  # fmt: skip # noqa: E501
        cel = (
            mig.join(nat.rename({"L": "L_N", "n": "n_N", "lnw": "lnw_N"}), on=["d", "e", "a"])
            .join(predicted(mig_od, shares), on=["d", "e", "a", "k"], how="left")
            .with_columns(ano=pl.lit(ano))
        )
        partes.append(cel)
    df = pl.concat(partes).filter(
        (pl.col("n_M") >= MIN_OBS_MIGRANTES) & (pl.col("n_N") >= MIN_OBS_RESIDENTES)
        & (pl.col("Mhat") > 0) & pl.col("lnw_M").is_not_null() & pl.col("lnw_N").is_not_null()
    ).with_columns(
        y=pl.col("lnw_M") - pl.col("lnw_N"),
        x=(pl.col("L_M") / pl.col("L_N")).log(),
        z=(pl.col("Mhat") / pl.col("L_N")).log(),
        uf=pl.col("d").str.slice(0, 2),
    ).to_pandas()  # fmt: skip
    df["fe_de"] = df["d"] + "_" + df["e"].astype(str)
    df["at"] = df["a"].astype(str) + "_" + df["ano"].astype(str)
    return df


def estimate(df: pd.DataFrame, k: str | None, grupos: tuple[str, str] = ("L", "H")) -> dict:
    t = df if k is None else df[df["k"] == k]
    t = t.copy()
    if k is None:  # empilhado: EF e coeficientes específicos por grupo
        t["fe"] = t["fe_de"] + "_" + t["k"]
        t["at"] = t["at"] + "_" + t["k"]
        for g in grupos:
            t[f"x_{g}"] = t["x"] * (t["k"] == g)
            t[f"z_{g}"] = t["z"] * (t["k"] == g)
        xs, zs = [f"x_{g}" for g in grupos], [f"z_{g}" for g in grupos]
    else:
        t["fe"] = t["fe_de"]
        xs, zs = ["x"], ["z"]
    dummies = pd.get_dummies(t["at"], prefix="at", drop_first=True, dtype=float)
    t = pd.concat([t, dummies], axis=1)
    D = iv.prepare(t, "y", xs, list(dummies.columns), zs, fe="fe", w="L_M", cluster="d")
    ols, tsls = iv.ols(D), iv.tsls(D)
    fs = iv.first_stages(D)
    out = {"grupo": k or "empilhado", "celulas": len(t)}
    for name, r in (("mqo", ols), ("2sls", tsls)):
        for j, x in enumerate(xs):
            out[f"{name}_{x}"] = r.b[j]
            out[f"{name}_{x}_ep"] = r.se[j]
            # sigma = -1/coef, erro pelo método delta
            out[f"{name}_sigma_{x}"] = -1 / r.b[j]
            out[f"{name}_sigma_{x}_ep"] = r.se[j] / r.b[j] ** 2
        if k is None:
            out[f"{name}_p_igual"] = r.wald(np.array([[1, -1]]))[1]
    out["F_SW_min"] = fs["F_SW"].min()
    return out


@app.command()
def main(input_dir: Path = INTERIM_DATA_DIR, output_dir: Path = REPORTS_DIR / "bloco_b"):
    df = build(input_dir)
    logger.info(
        f"Células: {len(df):,} ({df.groupby(['k', 'ano']).size().to_dict()}); "
        f"corr(x, z) = {np.corrcoef(df['x'], df['z'])[0, 1]:.3f}"
    )
    res = pd.DataFrame([estimate(df, "L"), estimate(df, "H"), estimate(df, None)])
    res.to_csv(output_dir / "b7_substituicao.csv", index=False)
    logger.info(f"B7:\n{res.T.to_string()}")
    logger.success(f"Resultados salvos em {output_dir}")


if __name__ == "__main__":
    app()

"""Bloco B, regressões B5 (seleção) e B6 (retorno) (guia, seção 7).

B5  Seleção dos migrantes (Chiquiar e Hanson, 2005). Em cada censo e Grande Região g, estima-se
    ln w = x'b_g entre os residentes estabelecidos de 25 a 64 anos (escolaridade, idade e seu
    quadrado, sexo e cor ou raça). O salário previsto na origem compara emigrantes e não
    migrantes de cada origem o:
        Sel_o = (x_bar emigrantes de o - x_bar não migrantes de o)' b_g(o)
    (o intercepto se cancela). Emigrantes: migrantes recentes de 25 a 64 anos, com 25 anos ou
    mais ao chegar, observados em qualquer destino. Também a diferença na participação com
    ensino médio completo ou mais. Sel_o é regredido no ECI_o, ponderado pelos emigrantes.

B6  Retorno (Borjas e Bratsberg, 1996). r_od = R^{12-22}_od / M^{00-10}_od, com R os residentes
    de o em 2022 naturais do município que voltaram há até 9 anos vindos de d, e M^{00-10} o
    fluxo o -> d da última etapa de 2010 (18 a 64 anos nos dois censos). Regressão de r_od em
    ECI_o, ECI_d e D_od, ponderada por M^{00-10}_od, erros agrupados por origem.

Saídas em reports/bloco_b: b5_selecao.csv e b6_retorno.csv.
"""

from pathlib import Path

from loguru import logger
import numpy as np
import pandas as pd
import polars as pl
import typer

from migra_labor.config import INTERIM_DATA_DIR, REPORTS_DIR
from migra_labor.modeling.fe import felm

app = typer.Typer()

X = {
    "educ2": pl.col("educ5") == 2, "educ3": pl.col("educ5") == 3, "educ4": pl.col("educ5") == 4,
    "idade": pl.col("idade"), "idade2": pl.col("idade") ** 2, "mulher": pl.col("mulher"),
    "preta": pl.col("raca") == 2, "amarela": pl.col("raca") == 3, "parda": pl.col("raca") == 4,
    "indigena": pl.col("raca") == 5,
}  # fmt: skip
MIN_EMIGRANTES = 30  # observações não ponderadas por origem para calcular Sel_o
MIN_FLUXO_OBS = 10  # observações não ponderadas por corredor em 2010 para a taxa de retorno


def wls(df: pd.DataFrame, y: str, xs: list[str], w: str, cluster: str | None = None):
    """MQO ponderado com constante; erros robustos (HC1) ou agrupados."""
    Xm = np.column_stack([np.ones(len(df)), df[xs].to_numpy(float)])
    W = df[w].to_numpy(float)
    yv = df[y].to_numpy(float)
    bread = np.linalg.inv((Xm * W[:, None]).T @ Xm)
    b = bread @ (Xm * W[:, None]).T @ yv
    S = Xm * (W * (yv - Xm @ b))[:, None]
    n, k = Xm.shape
    if cluster:
        S = pd.DataFrame(S).groupby(df[cluster].to_numpy()).sum().to_numpy()
        G = S.shape[0]
        c = G / (G - 1) * (n - 1) / (n - k)
    else:
        c = n / (n - k)
    V = c * bread @ (S.T @ S) @ bread
    se = np.sqrt(np.diag(V))
    return pd.DataFrame({"coef": b, "ep": se, "t": b / se}, index=["const", *xs])


def selection(ano: int, input_dir: Path, cx: pl.DataFrame) -> pd.DataFrame:
    h = pl.scan_parquet(input_dir / f"harm{ano}.parquet").filter(
        pl.col("idade").is_between(25, 64) & pl.col("educ5").is_not_null()
        & pl.col("raca").is_not_null()
    ).with_columns(regiao_d=pl.col("d").str.slice(0, 1).cast(pl.Int8), **X)  # fmt: skip
    xs = list(X)

    # b_g: equação de rendimentos entre os estabelecidos de cada Grande Região
    estab = h.filter((pl.col("status") == "estab") & pl.col("ln_rend_trab").is_not_null())
    coefs = {}
    for g in range(1, 6):
        r = felm(estab.filter(pl.col("regiao_d") == g).with_columns(um=pl.lit(1)),
                 "ln_rend_trab", xs, ["um"], "d")  # fmt: skip
        coefs[g] = r.b

    w = pl.col("peso")
    medias = [(w * pl.col(x).cast(pl.Float64)).sum() / w.sum() for x in xs]
    alta = (w * (pl.col("educ5") >= 3)).sum() / w.sum()
    stay = (
        h.filter(pl.col("status") == "estab").group_by(o="d")
        .agg(*[m.alias(x) for m, x in zip(medias, xs)], educ_alta=alta).collect()
    )  # fmt: skip
    emig = (
        h.filter((pl.col("status") == "migr_rec")
                 & (pl.col("idade") - pl.col("anos_mun") >= 25))
        .group_by("o")
        .agg(*[m.alias(x) for m, x in zip(medias, xs)], educ_alta=alta, n_emig=pl.len(),
             emigrantes=w.sum())
        .collect()
    )  # fmt: skip
    df = (
        emig.join(stay, on="o", suffix="_stay").join(cx, left_on="o", right_on="d")
        .filter(pl.col("n_emig") >= MIN_EMIGRANTES).to_pandas()
    )  # fmt: skip
    dx = df[xs].to_numpy() - df[[f"{x}_stay" for x in xs]].to_numpy()
    B = np.vstack([coefs[g] for g in df["regiao"]])
    df["sel"] = (dx * B).sum(1)
    df["sel_educ"] = df["educ_alta"] - df["educ_alta_stay"]
    df["ano"] = ano
    return df[["ano", "o", "regiao", "grupo", "eci", "emigrantes", "n_emig", "sel", "sel_educ"]]


def returns(input_dir: Path, cx: pl.DataFrame) -> pd.DataFrame:
    fl = pl.read_parquet(input_dir / "fluxos_od.parquet").filter(
        pl.col("janela").is_in(["00-05", "05-10ue"])
    )
    M = fl.group_by("o", "d").agg(M=pl.col("M").sum(), n_obs=pl.col("n_obs").sum())
    # retornados: moram em o (residência) e vieram de d (origem da última etapa)
    R = (
        pl.scan_parquet(input_dir / "harm2022.parquet")
        .filter(pl.col("idade_trab") & pl.col("retornado") & (pl.col("anos_mun") <= 9)
                & pl.col("o").is_not_null() & (pl.col("o") != pl.col("d")))
        .group_by(o_ret="d", d_ret="o").agg(R=pl.col("peso").sum())
        .collect()
        .rename({"o_ret": "o", "d_ret": "d"})
    )  # fmt: skip
    dist = pl.read_parquet(input_dir / "dist_od.parquet")
    c = cx.select("d", "eci", "grupo", "regiao")
    df = (
        M.filter(pl.col("n_obs") >= MIN_FLUXO_OBS)
        .join(R, on=["o", "d"], how="left").with_columns(pl.col("R").fill_null(0))
        .with_columns(r=pl.col("R") / pl.col("M"))
        .join(c.rename({"d": "o", "eci": "eci_o", "grupo": "grupo_o", "regiao": "regiao_o"}), on="o")
        .join(c.select("d", eci_d="eci"), on="d")
        .join(dist, on=["o", "d"])
    )  # fmt: skip
    return df.to_pandas()


@app.command()
def main(input_dir: Path = INTERIM_DATA_DIR, output_dir: Path = REPORTS_DIR / "bloco_b"):
    output_dir.mkdir(parents=True, exist_ok=True)
    cx = pl.read_parquet(input_dir / "complexidade_micro.parquet").select(
        "d", "eci", "grupo", "regiao"
    )

    sel = pd.concat([selection(a, input_dir, cx) for a in (2010, 2022)])
    sel.to_csv(output_dir / "b5_selecao.csv", index=False)
    resumo = sel.groupby(["ano", "grupo"]).apply(
        lambda t: pd.Series({
            "origens": len(t),
            "sel_medio": np.average(t["sel"], weights=t["emigrantes"]),
            "sel_educ_medio": np.average(t["sel_educ"], weights=t["emigrantes"]),
            "share_sel_positiva": np.average(t["sel"] > 0, weights=t["emigrantes"]),
        }), include_groups=False,
    )  # fmt: skip
    logger.info(f"B5, seleção (diferença de log do salário previsto na origem):\n{resumo.round(3)}")
    resumo.to_csv(output_dir / "b5_resumo.csv")
    coefs = []
    for ano in (2010, 2022):
        t = sel[sel["ano"] == ano].copy()
        for g in range(2, 6):
            t[f"rg{g}"] = (t["regiao"] == g).astype(float)
        for y in ("sel", "sel_educ"):
            r1 = wls(t, y, ["eci"], "emigrantes")
            r2 = wls(t, y, ["eci"] + [f"rg{g}" for g in range(2, 6)], "emigrantes")
            for esp, r_ in (("sem_ef", r1), ("ef_regiao", r2)):
                coefs.append({"ano": ano, "desfecho": y, "espec": esp,
                              "coef_eci": r_.loc["eci", "coef"], "ep_eci": r_.loc["eci", "ep"]})
            logger.info(
                f"B5 {ano}, {y} ~ ECI_o: {r1.loc['eci', 'coef']:.4f} ({r1.loc['eci', 'ep']:.4f}); "
                f"com EF de região: {r2.loc['eci', 'coef']:.4f} ({r2.loc['eci', 'ep']:.4f})"
            )

    pd.DataFrame(coefs).to_csv(output_dir / "b5_eci.csv", index=False)

    ret = returns(input_dir, cx)
    ret.to_csv(output_dir / "b6_retorno.csv", index=False)
    g = ret.groupby("grupo_o").apply(
        lambda t: pd.Series({"corredores": len(t), "taxa_retorno": t["R"].sum() / t["M"].sum()}),
        include_groups=False,
    )
    logger.info(f"B6, taxa de retorno (R 2012-22 / M 2000-10) por grupo de origem:\n{g.round(4)}")
    g.to_csv(output_dir / "b6_grupos.csv")
    for g_ in range(2, 6):
        ret[f"rg{g_}"] = (ret["regiao_o"] == g_).astype(float)
    r = wls(ret, "r", ["eci_o", "eci_d", "D"], "M", cluster="o")
    r2 = wls(ret, "r", ["eci_o", "eci_d", "D"] + [f"rg{g_}" for g_ in range(2, 6)], "M",
             cluster="o")  # fmt: skip
    pd.concat({"sem_ef": r, "ef_regiao": r2}, names=["espec", "variavel"]).to_csv(
        output_dir / "b6_coef.csv"
    )
    logger.info(f"B6, r_od ~ ECI_o + ECI_d + D_od (ponderado, agrupado por origem):\n"
                f"{r.round(4)}\ncom EF de região de origem:\n{r2.loc[['eci_o', 'eci_d', 'D']].round(4)}")  # fmt: skip # noqa: E501
    logger.success(f"Resultados salvos em {output_dir}")


if __name__ == "__main__":
    app()

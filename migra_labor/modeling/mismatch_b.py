"""Bloco B pela lógica do descasamento: a inserção depende da distância entre origem e destino?

    B1d  y = θ_near N_i + θ_far F_i + w'φ + μ_dt + e, para X em {set, ocup}. F: migrante recente
         de par (o, d) no terço superior da distância (mesmo corte do Bloco A); N: os demais.
    B1x  nível e descasamento juntos (X = set): L-próximo, L-distante, H-próximo, H-distante.
    B2d  só migrantes, medidas padronizadas pelo dp entre os migrantes do censo:
         ef_regiao  EF de destino e de Grande Região de origem; ECI_o, D_set e D_ocup juntos;
         ef_origem  EF de destino e de origem; D_set ou D_ocup. O nível da origem é absorvido:
                    a distância é identificada por migrantes da mesma origem em destinos
                    diferentes, comparados no mesmo destino. O hiato (ECI_d - ECI_o)^+ fica de
                    fora: com os dois EF, sua parte linear é absorvida e só resta (ECI_o - ECI_d)^+.
    B3d  assimilação: F e N interagidos com o tempo desde a chegada (0-1, 2-4, 5-9 anos).
    B5d  seleção por corredor: salário previsto dos migrantes (equação de rendimentos dos
         estabelecidos da Grande Região de origem; 25-64 anos, chegados com 25 ou mais) sobre a
         distância padronizada, com EF de origem (e de destino).
    B6d  retorno por corredor: r_od (de B6) sobre a distância padronizada, com EF de origem e de
         destino, ponderado por M_od, erros agrupados por origem.
    B7d  substituição: sigma dos migrantes de pares distantes e próximos, nas células de B7. A
         oferta prevista usa as saídas totais da origem na célula, pois a partição é por par:
         M^_kdea = sum_{o: k(o,d)=k} s_od (O_oea - M_odea).

Mesmo desenho do Bloco B (por censo, ponderado, EF de destino, erros agrupados por destino em
B1d, B1x e B3d e por origem nas regressões com EF de origem).

Saídas em reports/descasamento: b1d.csv, b1x.csv, b2d.csv, b3d.csv, b5d.csv, b6d.csv e b7d.csv.
"""

from pathlib import Path

from loguru import logger
import numpy as np
import pandas as pd
import polars as pl
import typer

from migra_labor.config import INTERIM_DATA_DIR, REPORTS_DIR
from migra_labor.mismatch import MEDIDAS
from migra_labor.modeling.block_b import CONTROLES, DESFECHOS, FAIXAS, run, sample
from migra_labor.modeling.fe import FEResult, felm, felm_multi
from migra_labor.modeling.selection_return import X as X_SEL
from migra_labor.modeling.selection_return import returns
from migra_labor.modeling import substitution as sub

app = typer.Typer()

GRUPOS_X = ["LN", "LF", "HN", "HF"]
CONTRASTES_X = {"L: distante - próximo": ("LF", "LN"), "H: distante - próximo": ("HF", "HN"),
                "próximo: L - H": ("LN", "HN"), "distante: L - H": ("LF", "HF")}  # fmt: skip
ESPECS_B2 = {
    "ef_regiao": (["z_eci_o", "z_D_set", "z_D_ocup"], ["dt", "regiao_o"]),
    "ef_origem_set": (["z_D_set"], ["dt", "o"]),
    "ef_origem_ocup": (["z_D_ocup"], ["dt", "o"]),
}


def mismatch_sample(ano: int, input_dir: Path) -> pl.LazyFrame:
    od = pl.scan_parquet(input_dir / "descasamento_od.parquet").select(
        "o", "d", "D_ocup", "gap", "far_set", "far_ocup"
    )
    mig = pl.col("status") == "migr_rec"
    cols = {}
    for x in MEDIDAS:
        far = mig & pl.col(f"far_{x}").fill_null(False)
        cols[f"F_{x}"], cols[f"N_{x}"] = far, mig & ~far
    far = pl.col("far_set").fill_null(False)
    cols.update(LF=pl.col("L") & far, LN=pl.col("L") & ~far, HF=pl.col("H") & far,
                HN=pl.col("H") & ~far)  # fmt: skip
    faixas = {f"{g}_{f}": pl.col(f"{g}_set") & pl.col("anos_mun").is_between(*lim)
              for g in "FN" for f, lim in FAIXAS.items()}  # fmt: skip
    return (
        sample(ano, input_dir).join(od, on=["o", "d"], how="left")
        .rename({"D_od": "D_set"}).with_columns(**cols).with_columns(**faixas)
    )  # fmt: skip


def standardize(lf: pl.LazyFrame, cols: list[str]) -> dict[str, pl.Expr]:
    """z_c = c / dp ponderado de c entre os migrantes (a média é absorvida pelos EF)."""
    w = pl.col("peso")
    m = lf.filter(pl.col("status") == "migr_rec")
    sd = m.select([
        (((w * pl.col(c) ** 2).sum() / w.sum() - ((w * pl.col(c)).sum() / w.sum()) ** 2).sqrt())
        .alias(c) for c in cols
    ]).collect().row(0, named=True)  # fmt: skip
    return {f"z_{c}": pl.col(c) / sd[c] for c in cols}


def run_multi(lf: pl.LazyFrame, y: str, xs: list[str], fe: list[str], cluster: str) -> FEResult:
    yexpr, amostra = DESFECHOS[y]
    s = lf.filter(amostra.fill_null(False)).with_columns(_y=yexpr.cast(pl.Float64))
    return felm_multi(s, "_y", xs, fe, cluster, tol=1e-8)


def row(r: FEResult, names: list[str]) -> dict:
    t = r.table()
    return {**{f"{v}_{c}": t.loc[v, c] for v in names for c in ("coef", "ep", "p")}, "n": r.n}


def selection(lf: pl.LazyFrame) -> list[dict]:
    """B5d: o salário previsto dos migrantes cresce com a distância do destino escolhido?"""
    xs = list(X_SEL)
    base = lf.filter(pl.col("idade").is_between(25, 64)).with_columns(um=pl.lit(1), **X_SEL)
    estab = base.filter((pl.col("status") == "estab") & pl.col("ln_rend_trab").is_not_null())
    regiao_d = pl.col("d").str.slice(0, 1).cast(pl.Int8)
    pw = pl.lit(None, pl.Float64)
    for g in range(1, 6):
        b = felm(estab.filter(regiao_d == g), "ln_rend_trab", xs, ["um"], "d").b
        pw = pl.when(pl.col("regiao_o") == g).then(
            pl.sum_horizontal([float(bj) * pl.col(x).cast(pl.Float64) for bj, x in zip(b, xs)])
        ).otherwise(pw)
    mig = base.filter((pl.col("status") == "migr_rec")
                      & (pl.col("idade") - pl.col("anos_mun") >= 25)).with_columns(pw=pw)  # fmt: skip
    out = []
    for z in ("z_D_set", "z_D_ocup"):
        for nome, fe in (("ef_origem", ["o"]), ("ef_origem_destino", ["o", "dt"])):
            r = felm_multi(mig, "pw", [z], fe, "o", tol=1e-8)
            out.append({"variavel": z, "espec": nome, **row(r, [z])})
    return out


def substitution_cells(input_dir: Path) -> pd.DataFrame:
    """Células de B7 com a partição distante/próximo por par (distância setorial)."""
    far = pl.read_parquet(input_dir / "descasamento_od.parquet").select(
        "o", "d", k=pl.when("far_set").then(pl.lit("far")).otherwise(pl.lit("near"))
    )
    todos = pl.read_parquet(input_dir / "complexidade_micro.parquet").select(o="d", k=pl.lit("T"))
    fl = pl.read_parquet(input_dir / "fluxos_od.parquet")
    partes = []
    for ano in (2010, 2022):
        nat, mig_od = sub.cells(ano, input_dir, todos)
        mig_od = mig_od.drop("k").join(far, on=["o", "d"])
        f = fl.filter(pl.col("janela") == sub.JANELA_SHARES[ano])
        shares = f.with_columns(s=pl.col("M") / pl.col("M").sum().over("o")).select(
            "o", "d", "s"
        ).join(far, on=["o", "d"])
        O = mig_od.group_by("o", "e", "a").agg(O=pl.col("L").sum())
        gross = (
            shares.join(O, on="o").with_columns(v=pl.col("s") * pl.col("O"))
            .group_by("d", "e", "a", "k").agg(bruto=pl.col("v").sum())
        )  # fmt: skip
        own = (
            mig_od.join(shares.select("o", "d", "s"), on=["o", "d"])
            .with_columns(v=pl.col("s") * pl.col("L"))
            .group_by("d", "e", "a", "k").agg(proprio=pl.col("v").sum())
        )  # fmt: skip
        pred = gross.join(own, on=["d", "e", "a", "k"], how="left").with_columns(
            Mhat=pl.col("bruto") - pl.col("proprio").fill_null(0)
        )
        mig = mig_od.group_by("d", "e", "a", "k").agg(
            L_M=pl.col("L").sum(), n_M=pl.col("n").sum(),
            lnw_M=(pl.col("lnw") * pl.col("L")).sum()
            / pl.col("L").filter(pl.col("lnw").is_not_null()).sum(),
        )  # fmt: skip
        partes.append(
            mig.join(nat.rename({"L": "L_N", "n": "n_N", "lnw": "lnw_N"}), on=["d", "e", "a"])
            .join(pred.select("d", "e", "a", "k", "Mhat"), on=["d", "e", "a", "k"], how="left")
            .with_columns(ano=pl.lit(ano))
        )  # fmt: skip
    df = pl.concat(partes).filter(
        (pl.col("n_M") >= sub.MIN_OBS_MIGRANTES) & (pl.col("n_N") >= sub.MIN_OBS_RESIDENTES)
        & (pl.col("Mhat") > 0) & pl.col("lnw_M").is_not_null() & pl.col("lnw_N").is_not_null()
    ).with_columns(
        y=pl.col("lnw_M") - pl.col("lnw_N"),
        x=(pl.col("L_M") / pl.col("L_N")).log(),
        z=(pl.col("Mhat") / pl.col("L_N")).log(),
    ).to_pandas()  # fmt: skip
    df["fe_de"] = df["d"] + "_" + df["e"].astype(str)
    df["at"] = df["a"].astype(str) + "_" + df["ano"].astype(str)
    return df


@app.command()
def main(input_dir: Path = INTERIM_DATA_DIR, output_dir: Path = REPORTS_DIR / "descasamento"):
    output_dir.mkdir(parents=True, exist_ok=True)
    ctrl = list(CONTROLES)
    b1d, b1x, b2d, b3d, b5d = [], [], [], [], []
    for ano in (2010, 2022):
        tmp = output_dir / f"_amostra{ano}.parquet"
        mismatch_sample(ano, input_dir).sink_parquet(tmp)
        lf = pl.scan_parquet(tmp)
        lf = lf.with_columns(**standardize(lf, ["eci_o", "D_set", "D_ocup"]))
        mig = lf.filter(pl.col("status") == "migr_rec")
        for y in DESFECHOS:
            if y == "bf" and ano == 2022:
                continue
            for x in MEDIDAS:
                r = run(lf, y, [f"N_{x}", f"F_{x}"] + ctrl)
                d, se, p = r.diff(f"F_{x}", f"N_{x}")
                b1d.append({"ano": ano, "desfecho": y, "medida": x, **row(r, [f"N_{x}", f"F_{x}"]),
                            "far_menos_near": d, "ep_dif": se, "p_dif": p})  # fmt: skip

            r = run(lf, y, GRUPOS_X + ctrl)
            out = {"ano": ano, "desfecho": y, **row(r, GRUPOS_X)}
            for nome, (a, c) in CONTRASTES_X.items():
                out[f"{nome}"], out[f"{nome} ep"], out[f"{nome} p"] = r.diff(a, c)
            b1x.append(out)

            for esp, (xs, fe) in ESPECS_B2.items():
                r = run_multi(mig, y, xs + ctrl, fe, cluster="o")
                b2d.append({"ano": ano, "desfecho": y, "espec": esp, **row(r, xs)})

            xs3 = [f"{g}_{f}" for g in "FN" for f in FAIXAS]
            t3 = run(lf, y, xs3 + ctrl).table()
            for g in "FN":
                for f in FAIXAS:
                    b3d.append({"ano": ano, "desfecho": y, "grupo": g, "faixa": f,
                                "coef": t3.loc[f"{g}_{f}", "coef"],
                                "ep": t3.loc[f"{g}_{f}", "ep"]})  # fmt: skip
            logger.info(f"CD {ano}, {y}: B1d, B1x, B2d e B3d estimados")
        b5d += [{"ano": ano, **r} for r in selection(lf)]
        tmp.unlink()

    tabelas = {"b1d": b1d, "b1x": b1x, "b2d": b2d, "b3d": b3d, "b5d": b5d}
    for nome, t in tabelas.items():
        pd.DataFrame(t).to_csv(output_dir / f"{nome}.csv", index=False)
        logger.info(f"{nome.upper()}:\n{pd.DataFrame(t).round(4).to_string(index=False)}")

    # B6d: retorno por corredor
    cx = pl.read_parquet(input_dir / "complexidade_micro.parquet").select(
        "d", "eci", "grupo", "regiao"
    )
    od = pl.read_parquet(input_dir / "descasamento_od.parquet").select("o", "d", "D_ocup")
    ret = pl.from_pandas(returns(input_dir, cx)).join(od, on=["o", "d"]).rename({"D": "D_set"})
    W = ret["M"].to_numpy()
    sd = {c: np.sqrt(np.cov(ret[c].to_numpy(), aweights=W)) for c in ("D_set", "D_ocup")}
    ret = ret.with_columns(**{f"z_{c}": pl.col(c) / s for c, s in sd.items()})
    b6d = []
    for z in ("z_D_set", "z_D_ocup"):
        r = felm_multi(ret, "r", [z], ["o", "d"], "o", weight="M", tol=1e-10)
        b6d.append({"variavel": z, "espec": "ef_origem_destino", **row(r, [z])})
    b6d = pd.DataFrame(b6d).assign(taxa_media=ret["R"].sum() / ret["M"].sum())
    b6d.to_csv(output_dir / "b6d.csv", index=False)
    logger.info(f"B6d, retorno por corredor:\n{b6d.round(4).to_string(index=False)}")

    # B7d: substituição por distância
    cel = substitution_cells(input_dir)
    grupos = ("far", "near")
    b7d = pd.DataFrame([sub.estimate(cel, "far"), sub.estimate(cel, "near"),
                        sub.estimate(cel, None, grupos)])  # fmt: skip
    b7d.to_csv(output_dir / "b7d.csv", index=False)
    logger.info(f"B7d:\n{b7d.T.to_string()}")
    logger.success(f"Resultados salvos em {output_dir}")


if __name__ == "__main__":
    app()

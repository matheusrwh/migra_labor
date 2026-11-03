"""Base final do Bloco A: uma linha por unidade espacial de destino (Tabela 7 do guia).

Junta tratamentos e instrumentos (inst_d), controles de 2010 (x_d), desfechos (variação
2010-2022 bruta e ajustada, por grupo, e níveis de 2010) e desfechos de população e estrutura.

Controles x_d (todos medidos em 2010, entre os residentes de 18 a 64 anos):
    lnP, urb, sup, semfund, agro, ind, svmod, informal, eci, B_d, W_L, W_H.
Identificadores: uf, meso (agrupamento dos erros em A1), regiao; peso P2010.

Saída: data/processed/bloco_a.parquet.
"""

from pathlib import Path

from loguru import logger
import polars as pl
import typer

from migra_labor.config import INTERIM_DATA_DIR, PROCESSED_DATA_DIR

app = typer.Typer()

# divisões CNAE: agropecuária, transformação e serviços modernos (informação e comunicação,
# atividades financeiras, imobiliárias e profissionais, científicas e técnicas)
DIV_AGRO = [f"{i:02d}" for i in range(1, 4)]
DIV_IND = [f"{i:02d}" for i in range(10, 34)]
DIV_SVMOD = [f"{i:02d}" for i in (*range(58, 67), *range(68, 76))]


def controls_2010(input_dir: Path) -> pl.DataFrame:
    w = pl.col("peso")
    ocup = pl.col("ocupado").fill_null(False)
    div = pl.col("ativ_div")

    def share(cond: pl.Expr, base: pl.Expr = pl.lit(True)) -> pl.Expr:
        return w.filter(cond.fill_null(False) & base).sum() / w.filter(base).sum()

    return (
        pl.scan_parquet(input_dir / "harm2010.parquet")
        .filter("idade_trab")
        .group_by("d")
        .agg(
            urb=share(pl.col("urbano")),
            sup=share(pl.col("educ5") == 4, pl.col("educ5").is_not_null()),
            semfund=share(pl.col("educ5") == 1, pl.col("educ5").is_not_null()),
            agro=share(div.is_in(DIV_AGRO), ocup),
            ind=share(div.is_in(DIV_IND), ocup),
            svmod=share(div.is_in(DIV_SVMOD), ocup),
            informal=1 - share(pl.col("formal"), ocup),
        )
        .collect()
    )


def outcomes_wide(input_dir: Path) -> pl.DataFrame:
    """dy_{desfecho}_{grupo}[_aj] (variação 2010-22) e y10_... (nível de 2010)."""
    long = pl.read_parquet(input_dir / "desfechos_long.parquet").with_columns(
        nome=pl.col("desfecho") + "_" + pl.col("grupo")
        + pl.when(pl.col("versao") == "ajustada").then(pl.lit("_aj")).otherwise(pl.lit(""))
    )  # fmt: skip
    w = long.pivot(on="ano", index=["d", "nome"], values="valor").with_columns(
        dy=pl.col("2022") - pl.col("2010")
    )
    dy = w.pivot(on="nome", index="d", values="dy").select(
        "d", pl.exclude("d").name.prefix("dy_")
    )
    y10 = w.pivot(on="nome", index="d", values="2010").select(
        "d", pl.exclude("d").name.prefix("y10_")
    )
    # sem 2022 (Bolsa Família), a variação é toda ausente
    dy = dy.select([c for c in dy.columns if dy[c].null_count() < dy.height])
    return dy.join(y10, on="d")


@app.command()
def main(input_dir: Path = INTERIM_DATA_DIR, output_dir: Path = PROCESSED_DATA_DIR):
    inst = pl.read_parquet(input_dir / "inst_d.parquet")
    cx = pl.read_parquet(input_dir / "complexidade_micro.parquet").select(
        "d", "eci", "tercil", "grupo", "regiao", "S2010", "S2022", "eci_ocup", "pct_qualif"
    )
    ch = pl.read_parquet(input_dir / "choques.parquet").select("d", B_d="B", J_d="J")
    xw = (
        pl.read_parquet(input_dir / "xw_mun.parquet")
        .select(d="unidade", meso="meso_unidade")
        .unique()
    )
    assert xw["d"].is_unique().all(), "unidade em mais de uma mesorregião"

    pop22 = (
        pl.scan_parquet(input_dir / "harm2022.parquet").filter("idade_trab")
        .group_by("d").agg(P2022=pl.col("peso").sum()).collect()
    )  # fmt: skip
    emig = (
        pl.read_parquet(input_dir / "emigracao_d.parquet")
        .pivot(on="ano", index="d", values="emig")
        .rename({"2010": "emig_0510", "2022": "emig_1722"})
    )

    base = (
        inst.join(cx, on="d").join(ch, on="d").join(xw, on="d")
        .join(controls_2010(input_dir), on="d").join(outcomes_wide(input_dir), on="d")
        .join(pop22, on="d").join(emig, on="d")
        .with_columns(
            uf=pl.col("d").str.slice(0, 2),
            lnP=pl.col("P2010").log(),
            m=pl.col("m_L") + pl.col("m_H"),
            mt=pl.col("mt_L") + pl.col("mt_H"),
            T_eci=pl.col("tercil") == 3,  # destino no tercil superior do ECI (A7)
            dpop=pl.col("P2022") / pl.col("P2010") - 1,
            dS=pl.col("S2022") - pl.col("S2010"),
            demig=pl.col("emig_1722") - pl.col("emig_0510"),
        )
        .rename({"grupo": "grupo_eci"})
        .sort("d")
    )  # fmt: skip
    assert base.height == xw.height, f"esperadas {xw.height} unidades, há {base.height}"

    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / "bloco_a.parquet"
    base.write_parquet(out)
    logger.success(f"Base do Bloco A salva em {out}: {base.height} linhas, {base.width} colunas")

    x = ["lnP", "urb", "sup", "semfund", "agro", "ind", "svmod", "informal", "eci", "B_d",
         "W_L", "W_H"]  # fmt: skip
    logger.info(f"Controles (x_d), distribuição:\n{base.select(x).describe()}")
    nulls = {c: n for c, n in zip(base.columns, base.null_count().row(0)) if n}
    logger.info(f"Colunas com ausentes: {nulls or 'nenhuma'}")
    corr = base.select(
        [pl.corr(a, b).alias(f"{a}~{b}") for a, b in
         [("eci", "B_d"), ("eci", "svmod"), ("eci", "sup"), ("eci", "informal"),
          ("m_L", "m_H"), ("eci", "m_L")]]
    )  # fmt: skip
    logger.info(f"Correlações selecionadas:\n{corr.transpose(include_header=True)}")


if __name__ == "__main__":
    app()

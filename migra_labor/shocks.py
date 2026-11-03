"""Choques de demanda e de expulsão (Etapa 2 do guia, seção 5.3).

    B_r = sum_j omega^2010_rj * g_{j,-g(r)}, com g_{j,-g} o crescimento do emprego de 18 a 64 anos
          na divisão CNAE j entre 2010 e 2022 fora da Grande Região g (leave-region-out).
          Calculado para todas as microrregiões: B_d entra nos controles do Bloco A, B_o no
          estágio zero (P7).
    J_o = P_{15-24} / P_{15-64} em 2010 (pressão demográfica; Hanson e McIntosh, 2010).

Saídas em data/interim: choques.parquet (uma linha por microrregião) e
choques_setoriais.parquet (crescimento g por divisão e Grande Região excluída).
"""

from pathlib import Path

from loguru import logger
import polars as pl
import typer

from migra_labor.config import INTERIM_DATA_DIR

app = typer.Typer()

# atividades mal definidas ficam fora das participações e do crescimento
DIV_EXCLUIDAS = ["00"]
# DECISÃO: divisões com quebra de codificação entre os censos são agregadas. Construção: 41
# passa de 0,55 a 2,74 milhões e 43 cai de 5,26 a 3,74 (41-43 somadas: +10%). Serviços a
# edifícios (81, +135%) e serviços domésticos (97, -37%). Transporte terrestre, armazenagem e
# entregas (49, 52 e 53, esta com +188%).
DIV_AGRUPADAS = {
    "41": "41-43", "42": "41-43", "43": "41-43",
    "81": "81+97", "97": "81+97",
    "49": "49+52+53", "52": "49+52+53", "53": "49+52+53",
}  # fmt: skip


def employment_by_division(lf: pl.LazyFrame) -> pl.DataFrame:
    return (
        lf.filter(pl.col("idade_trab") & pl.col("ocupado") & pl.col("ativ").is_not_null())
        .with_columns(j=pl.col("ativ").str.slice(0, 2))
        .filter(~pl.col("j").is_in(DIV_EXCLUIDAS))
        .with_columns(pl.col("j").replace(DIV_AGRUPADAS),
                      regiao=pl.col("d").str.slice(0, 1).cast(pl.Int8))  # região da unidade
        .group_by("d", "regiao", "j")
        .agg(E=pl.col("peso").sum())
        .collect()
    )


def leave_region_out_growth(E10: pl.DataFrame, E22: pl.DataFrame) -> pl.DataFrame:
    """g_{j,-g}: crescimento nacional da divisão j excluída a Grande Região g."""
    # grade completa região x divisão, para que divisões ausentes de uma região contem como zero
    grid = pl.concat([E10.select("regiao"), E22.select("regiao")]).unique().join(
        pl.concat([E10.select("j"), E22.select("j")]).unique(), how="cross"
    )

    def outside(E: pl.DataFrame, name: str) -> pl.DataFrame:
        r = grid.join(E.group_by("regiao", "j").agg(pl.col("E").sum()), on=["regiao", "j"],
                      how="left").fill_null(0)
        return r.select("regiao", "j", (pl.col("E").sum().over("j") - pl.col("E")).alias(name))

    return (
        outside(E10, "E10_fora")
        .join(outside(E22, "E22_fora"), on=["regiao", "j"])
        .with_columns(g=(pl.col("E22_fora") - pl.col("E10_fora")) / pl.col("E10_fora"))
    )  # fmt: skip


def bartik(E10: pl.DataFrame, g: pl.DataFrame) -> pl.DataFrame:
    w = E10.with_columns(omega=pl.col("E") / pl.col("E").sum().over("d"))
    return (
        w.join(g.select("regiao", "j", "g"), on=["regiao", "j"], how="left")
        .group_by("d")
        .agg(B=(pl.col("omega") * pl.col("g")).sum(),
             cobertura=pl.col("omega").filter(pl.col("g").is_not_null()).sum())
    )  # fmt: skip


def demographic_pressure(lf: pl.LazyFrame) -> pl.DataFrame:
    idade, w = pl.col("idade"), pl.col("peso")
    return (
        lf.group_by("d")
        .agg(J=w.filter(idade.is_between(15, 24)).sum() / w.filter(idade.is_between(15, 64)).sum())
        .collect()
    )  # fmt: skip


@app.command()
def main(input_dir: Path = INTERIM_DATA_DIR, output_dir: Path = INTERIM_DATA_DIR):
    h10 = pl.scan_parquet(input_dir / "harm2010.parquet")
    h22 = pl.scan_parquet(input_dir / "harm2022.parquet")
    E10, E22 = employment_by_division(h10), employment_by_division(h22)

    g = leave_region_out_growth(E10, E22)
    assert g.filter(pl.col("E10_fora") == 0).is_empty(), "divisão sem emprego fora da região"
    B = bartik(E10, g)
    J = demographic_pressure(h10)

    # crescimento observado do emprego, para checagem (não entra no instrumento)
    obs = (
        E10.group_by("d").agg(E10=pl.col("E").sum())
        .join(E22.group_by("d").agg(E22=pl.col("E").sum()), on="d")
        .with_columns(cresc_emprego=pl.col("E22") / pl.col("E10") - 1)
    )  # fmt: skip
    choques = B.join(J, on="d").join(obs.select("d", "cresc_emprego"), on="d").sort("d")

    choques.write_parquet(output_dir / "choques.parquet")
    g.write_parquet(output_dir / "choques_setoriais.parquet")
    logger.success(f"Choques salvos em {output_dir}")
    checks(choques, g, E10, E22, input_dir)


def checks(choques, g, E10, E22, input_dir: Path) -> None:
    cx = pl.read_parquet(input_dir / "complexidade_micro.parquet").select("d", "eci", "P2010")
    c = choques.join(cx, on="d")
    logger.info(f"Distribuição:\n{c.select('B', 'J', 'cresc_emprego').describe()}")
    logger.info(
        "Correlações:\n"
        f"{c.select(B_x_cresc_emprego=pl.corr('B', 'cresc_emprego'), B_x_eci=pl.corr('B', 'eci'), J_x_eci=pl.corr('J', 'eci'), B_x_J=pl.corr('B', 'J')).transpose(include_header=True)}"  # noqa: E501
    )
    nac = (
        E10.group_by("j").agg(E10=pl.col("E").sum())
        .join(E22.group_by("j").agg(E22=pl.col("E").sum()), on="j", how="full", coalesce=True)
        .with_columns(g_nacional=pl.col("E22") / pl.col("E10") - 1)
        .sort("g_nacional")
    )  # fmt: skip
    logger.info(f"Divisões de menor e maior crescimento nacional:\n"
                f"{pl.concat([nac.head(6), nac.filter(pl.col('E10') > 1e5).tail(6)])}")  # fmt: skip
    logger.info(f"Cobertura das participações: mínimo {choques['cobertura'].min():.4f}")


if __name__ == "__main__":
    app()

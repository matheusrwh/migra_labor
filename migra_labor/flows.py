"""Matrizes origem-destino entre microrregiões (Etapa 2 do guia, seção 5.1 e Tabela 6).

M^tau_od = soma dos pesos das pessoas de 18 a 64 anos residentes em d na data do censo, com
origem o != d na janela tau. Origem desconhecida, origem no exterior e o == d ficam de fora.

Janelas:
    00-05  CD 2010, última etapa (V6254), chegada há 5 a 9 anos   -> shares defasados
    05-10  CD 2010, data fixa (V6264, 31/07/2005)                  -> shares, influxo defasado
    12-22  CD 2022, última etapa (P0580), chegada há até 9 anos    -> tratamento e shift
    17-22  CD 2022, data fixa (P0620, 31/07/2017)                  -> robustez
    05-10ue CD 2010, última etapa, chegada há 0 a 4 anos            -> retorno (B6) e checagens

Saída: data/interim/fluxos_od.parquet, em formato longo (janela, o, d, M, n_obs).
"""

from pathlib import Path

from loguru import logger
import polars as pl
import typer

from migra_labor.config import INTERIM_DATA_DIR

app = typer.Typer()

# janela -> (censo, coluna de origem, filtro de chegada)
JANELAS = {
    "00-05": (2010, "o", (pl.col("status") == "migr_rec") & (pl.col("janela") == "00-05")),
    "05-10ue": (2010, "o", (pl.col("status") == "migr_rec") & (pl.col("janela") == "05-10")),
    "05-10": (2010, "o5", pl.col("migr_5anos").fill_null(False)),
    "12-22": (2022, "o", pl.col("status") == "migr_rec"),
    "17-22": (2022, "o5", pl.col("migr_5anos").fill_null(False)),
}


def flow(lf: pl.LazyFrame, origem: str, filtro: pl.Expr) -> pl.LazyFrame:
    return (
        lf.filter(pl.col("idade_trab") & filtro)
        .group_by(o=pl.col(origem), d=pl.col("d"))
        .agg(M=pl.col("peso").sum(), n_obs=pl.len())
    )


def check(fl: pl.DataFrame, harm: dict[int, pl.LazyFrame], output_dir: Path) -> None:
    """Checagens do passo a passo do guia: totais, origem desconhecida e corredores."""
    w = pl.col("peso")
    tot = (
        fl.group_by("janela")
        .agg(
            M=pl.col("M").sum(),
            pares=pl.len(),
            pares_n_lt5=(pl.col("n_obs") < 5).sum(),
            M_em_pares_n_lt5=pl.col("M").filter(pl.col("n_obs") < 5).sum(),
        )
        .sort("janela")
    )
    logger.info(f"Fluxos de 18 a 64 anos entre microrregiões:\n{tot}")

    # migrantes interestaduais de data fixa, todas as idades de 5 anos ou mais
    for ano, lf in harm.items():
        r = (
            lf.filter(pl.col("mun_5anos").is_not_null())
            .select(
                interestadual=w.filter(
                    pl.col("mun_5anos").str.slice(0, 2) != pl.col("uf_cod")
                ).sum(),
                intermicro=w.filter(pl.col("migr_5anos")).sum(),
            )
            .collect()
        )
        logger.info(f"CD {ano}, data fixa, 5 anos ou mais: {r.to_dicts()[0]}")

    # participação da origem desconhecida entre os chegados há até 9 anos (18 a 64), por UF
    chegou = (pl.col("anos_mun") <= 9) & ~pl.col("exterior_ant").fill_null(False)
    desc = pl.concat(
        [
            lf.filter(pl.col("idade_trab") & chegou)
            .group_by("ano", "uf")
            .agg(share_origem_desc=w.filter(pl.col("status") == "origem_desc").sum() / w.sum())
            .collect()
            for lf in harm.values()
        ]
    ).pivot(on="ano", index="uf", values="share_origem_desc")
    desc.write_csv(output_dir / "fluxos_origem_desconhecida_uf.csv")
    logger.info(f"Origem desconhecida (% dos chegados há até 9 anos), maiores UFs:\n"
                f"{desc.sort('2022', descending=True).head(6)}")  # fmt: skip

    top = (
        fl.filter(pl.col("janela").is_in(["05-10", "12-22"]))
        .sort("M", descending=True)
        .group_by("janela", maintain_order=True)
        .head(8)
    )
    logger.info(f"Maiores corredores:\n{top}")


@app.command()
def main(input_dir: Path = INTERIM_DATA_DIR, output_dir: Path = INTERIM_DATA_DIR):
    harm = {a: pl.scan_parquet(input_dir / f"harm{a}.parquet") for a in (2010, 2022)}
    fl = pl.concat(
        [
            flow(harm[ano], origem, filtro).with_columns(janela=pl.lit(j)).collect()
            for j, (ano, origem, filtro) in JANELAS.items()
        ]
    ).select("janela", "o", "d", "M", "n_obs")
    assert fl.filter(pl.col("o") == pl.col("d")).is_empty(), "fluxo com o == d"
    assert fl.null_count().sum_horizontal().item() == 0, "fluxo com origem ou destino ausente"

    out = output_dir / "fluxos_od.parquet"
    fl.sort("janela", "o", "d").write_parquet(out)
    logger.success(f"Matrizes O-D salvas em {out}")
    check(fl, harm, output_dir)


if __name__ == "__main__":
    app()

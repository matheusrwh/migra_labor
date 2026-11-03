"""Proxy de transferências focalizadas (Etapa 2 do guia, seção 5.4; eq. P1).

    TF_i = 1[0 < OF_i < teto_t] * 1[y~_h(i) <= z_t]

OF_i é o valor de outras fontes (V6591; P1100), em valores nominais do ano, e y~_h a renda
domiciliar per capita líquida de OF. A regra é calibrada em 2010 contra o indicador observado
de Bolsa Família (V0657), no nível do domicílio, pelo índice de Youden, validada no nível
regional e então aplicada a 2022 com os parâmetros daquele ano.

Saídas em data/interim: tf_dom{ano}.parquet (id_dom, tf_dom e, em 2010, bf_dom),
tf_validacao.csv (grade de calibração) e tf_regional.parquet (participações por microrregião).
"""

from pathlib import Path

from loguru import logger
import numpy as np
import polars as pl
import typer

from migra_labor.config import INTERIM_DATA_DIR

app = typer.Typer()

# Tabela 3 do guia, valores nominais
SM = {2010: 510.0, 2022: 1212.0}
TETOS = {"beneficio_max": {2010: 200.0}, "1sm": {2010: 510.0, 2022: 1212.0}}
LINHAS = {"programa": {2010: 140.0, 2022: 210.0}, "meio_sm": {2010: 255.0, 2022: 606.0}}
# DECISÃO: em 2022 o teto é sempre 1 SM (guia, passo 4); o benefício máximo de 2010 não tem
# equivalente após o piso de R$ 400 por família do Auxílio Brasil
TETO_2022 = 1212.0
# pensionistas, empregados domésticos e seus parentes não entram na renda per capita (IBGE)
FORA_DO_PER_CAPITA = [17, 18, 19]

# limiares da regra de decisão (Tabela 15 do guia)
YOUDEN_MIN, CORR_REGIONAL_MIN = 0.5, 0.8


def households(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Uma linha por domicílio particular, com OF por morador e renda per capita líquida."""
    membro = ~pl.col("parentesco").is_in(FORA_DO_PER_CAPITA)
    return (
        lf.filter(~pl.col("coletivo") & pl.col("ypc_dom_nom").is_not_null())
        .group_by("id_dom")
        .agg(
            d=pl.col("d").first(),
            peso=pl.col("peso").first(),
            n=membro.sum(),
            of_total=pl.col("of_nom").filter(membro).fill_null(0).sum(),
            of_pessoas=pl.col("of_nom").filter(membro & (pl.col("of_nom") > 0)),
            ypc=pl.col("ypc_dom_nom").first(),
            bf_dom=pl.col("bf").max(),
        )
        .with_columns(ypc_liq=pl.col("ypc") - pl.col("of_total") / pl.col("n"))
    )


def tf_rule(teto: float, z: float) -> pl.Expr:
    """TF_h = max_i TF_i: algum morador com 0 < OF < teto e domicílio com y~ <= z."""
    return (pl.col("of_pessoas").list.eval(pl.element() < teto).list.any()) & (
        pl.col("ypc_liq") <= z
    )


def youden(h: pl.DataFrame, tf: pl.Expr) -> dict:
    w = pl.col("peso")
    r = h.select(
        sens=w.filter(tf & pl.col("bf_dom")).sum() / w.filter(pl.col("bf_dom")).sum(),
        espec=w.filter(~tf & ~pl.col("bf_dom")).sum() / w.filter(~pl.col("bf_dom")).sum(),
        razao_totais=w.filter(tf).sum() / w.filter(pl.col("bf_dom")).sum(),
    ).to_dicts()[0]
    return {**r, "youden": r["sens"] + r["espec"] - 1}


def regional(h: pl.DataFrame, tf: pl.Expr) -> pl.DataFrame:
    w = pl.col("peso")
    return h.group_by("d").agg(
        share_bf=w.filter(pl.col("bf_dom")).sum() / w.sum(),
        share_tf=w.filter(tf).sum() / w.sum(),
        P=w.sum(),
    )


@app.command()
def main(input_dir: Path = INTERIM_DATA_DIR, output_dir: Path = INTERIM_DATA_DIR):
    h10 = households(pl.scan_parquet(input_dir / "harm2010.parquet")).collect()
    h10 = h10.filter(pl.col("bf_dom").is_not_null())
    logger.info(
        f"2010: {h10.height:,} domicílios particulares; "
        f"{h10.select((pl.col('peso') * pl.col('bf_dom')).sum() / pl.col('peso').sum()).item():.3%}"
        " com Bolsa Família/PETI"
    )

    grade = []
    for teto_nome, teto in TETOS.items():
        for linha_nome, linha in LINHAS.items():
            tf = tf_rule(teto[2010], linha[2010])
            reg = regional(h10, tf)
            corr = reg.select(pl.corr("share_bf", "share_tf")).item()
            grade.append({"teto": teto_nome, "linha": linha_nome, **youden(h10, tf),
                          "corr_regional": corr})  # fmt: skip
    grade = pl.DataFrame(grade).sort("youden", descending=True)
    grade.write_csv(output_dir / "tf_validacao.csv")
    logger.info(f"Calibração em 2010 (domicílios):\n{grade}")

    best = grade.row(0, named=True)
    passa = best["youden"] >= YOUDEN_MIN and best["corr_regional"] >= CORR_REGIONAL_MIN
    logger.info(
        f"Regra escolhida: teto {best['teto']}, linha {best['linha']} | Youden "
        f"{best['youden']:.3f}, corr. regional {best['corr_regional']:.3f} -> "
        + ("TF permanece desfecho primário" if passa else "TF sai dos desfechos primários")
    )

    tf10 = tf_rule(TETOS[best["teto"]][2010], LINHAS[best["linha"]][2010])
    h10.select("id_dom", tf_dom=tf10, bf_dom="bf_dom").write_parquet(output_dir / "tf_dom2010.parquet")
    regional(h10, tf10).write_parquet(output_dir / "tf_regional.parquet")

    h22 = households(pl.scan_parquet(input_dir / "harm2022.parquet")).collect()
    tf22 = tf_rule(TETO_2022, LINHAS[best["linha"]][2022])
    h22 = h22.with_columns(tf_dom=tf22)
    h22.select("id_dom", "tf_dom", bf_dom=pl.lit(None, pl.Boolean)).write_parquet(
        output_dir / "tf_dom2022.parquet"
    )
    share = lambda h: h.select((pl.col("peso") * pl.col("tf_dom")).sum() / pl.col("peso").sum())  # noqa: E731
    logger.info(
        f"Domicílios com TF: 2010 {share(h10.with_columns(tf_dom=tf10)).item():.3%}, "
        f"2022 {share(h22).item():.3%} ({h22['peso'].filter(h22['tf_dom']).sum():,.0f} domicílios)"
    )
    logger.success(f"Proxy TF salva em {output_dir}")


if __name__ == "__main__":
    app()

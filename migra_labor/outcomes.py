"""Desfechos no nível da microrregião (Etapa 2 do guia, seção 5.5; Tabela 3 do mini-projeto).

Para cada microrregião d e censo t, entre os residentes estabelecidos de 18 a 64 anos:
    - versão bruta: média ponderada do desfecho;
    - versão ajustada por composição (Dix-Carneiro e Kovak, 2017): efeito fixo phi_dt de
      y_idt = phi_dt + w_it'b_t + e, com w = escolaridade, idade e seu quadrado, sexo, cor ou raça
      e situação urbana; phi_dt é avaliado no perfil médio nacional de 2010;
para todos, por escolaridade (baixa: educ5 1-2; alta: 3-4) e por sexo.

Também calcula a taxa de emigração quinquenal dos residentes (data fixa) e a variação da
população de 18 a 64 anos.

Saída: data/interim/desfechos_long.parquet (d, ano, desfecho, grupo, versao, valor, n_obs) e
data/interim/emigracao_d.parquet.
"""

from pathlib import Path

from loguru import logger
import numpy as np
import polars as pl
import typer

from migra_labor.config import INTERIM_DATA_DIR
from migra_labor.harmonize import inpc_factor

app = typer.Typer()

# linha de pobreza: meio salário mínimo de 2010 (R$ 255), fixa em termos reais (jul/2022)
LINHA_POBREZA_2010 = 255.0

ocup = pl.col("ocupado").fill_null(False)
gg = pl.col("gg_ocup")
# desfecho -> (variável, amostra em que a média é calculada)
DESFECHOS = {
    "ocupacao": (pl.col("ocupado").cast(pl.Float64), pl.col("ocupado").is_not_null()),
    "desocupacao": (pl.col("desocupado").cast(pl.Float64), pl.col("desocupado").is_not_null()),
    "formalidade": (pl.col("formal").cast(pl.Float64), ocup & pl.col("formal").is_not_null()),
    "ocup_formal_pop": ((ocup & pl.col("formal").fill_null(False)).cast(pl.Float64),
                        pl.col("ocupado").is_not_null()),
    "cp_informal": (pl.col("cp_informal").cast(pl.Float64), ocup),
    "ln_rend": (pl.col("ln_rend_trab"), ocup & pl.col("ln_rend_trab").is_not_null()),
    "elementar": ((gg == 9).cast(pl.Float64), ocup & gg.is_not_null()),
    "qualificada": (gg.is_between(1, 3).cast(pl.Float64), ocup & gg.is_not_null()),
    "pobreza": (pl.col("pobre").cast(pl.Float64), pl.col("pobre").is_not_null()),
    "tf": (pl.col("tf_dom").cast(pl.Float64), pl.col("tf_dom").is_not_null()),
    "bf": (pl.col("bf_dom").cast(pl.Float64), pl.col("bf_dom").is_not_null()),
}  # fmt: skip
# desfechos com versão ajustada por composição (principal para o rendimento)
AJUSTADOS = ["ocupacao", "desocupacao", "formalidade", "ln_rend", "tf"]

GRUPOS = {
    "todos": pl.lit(True),
    "educ_baixa": pl.col("educ5").is_in([1, 2]),
    "educ_alta": pl.col("educ5").is_in([3, 4]),
    "homens": ~pl.col("mulher"),
    "mulheres": pl.col("mulher"),
}

COVARIAVEIS = {
    "educ2": pl.col("educ5") == 2, "educ3": pl.col("educ5") == 3, "educ4": pl.col("educ5") == 4,
    "idade": pl.col("idade") - 40, "idade2": (pl.col("idade") - 40) ** 2,
    "mulher": pl.col("mulher"), "preta": pl.col("raca") == 2, "amarela": pl.col("raca") == 3,
    "parda": pl.col("raca") == 4, "indigena": pl.col("raca") == 5, "urbano": pl.col("urbano"),
}  # fmt: skip


def load(ano: int, input_dir: Path, fator: float) -> pl.LazyFrame:
    tf = pl.scan_parquet(input_dir / f"tf_dom{ano}.parquet")
    linha = LINHA_POBREZA_2010 * fator  # preços de jul/2022
    return (
        pl.scan_parquet(input_dir / f"harm{ano}.parquet")
        .join(tf, on="id_dom", how="left")
        .with_columns(pobre=pl.col("ypc_dom") < linha)
    )


def raw_means(lf: pl.LazyFrame) -> pl.DataFrame:
    """Médias ponderadas brutas por microrregião, desfecho e grupo."""
    w = pl.col("peso")
    aggs = []
    for g, gexpr in GRUPOS.items():
        for y, (yexpr, amostra) in DESFECHOS.items():
            m = amostra.fill_null(False) & gexpr.fill_null(False)
            aggs += [
                ((yexpr * w).filter(m).sum() / w.filter(m).sum()).alias(f"{y}|{g}|valor"),
                m.sum().alias(f"{y}|{g}|n_obs"),
            ]
    wide = lf.group_by("d").agg(aggs).collect()
    return to_long(wide, "bruta")


def to_long(wide: pl.DataFrame, versao: str) -> pl.DataFrame:
    long = wide.unpivot(index="d").with_columns(
        pl.col("variable").str.split("|").list.to_struct(fields=["desfecho", "grupo", "stat"])
    ).unnest("variable")
    return long.pivot(on="stat", index=["d", "desfecho", "grupo"], values="value").with_columns(
        versao=pl.lit(versao), n_obs=pl.col("n_obs").cast(pl.Int64)
    )


def adjusted(lf: pl.LazyFrame, y: str, g: str, ref: np.ndarray | None):
    """phi_dt por FWL: momentos ponderados por microrregião, regressão within e média ajustada.

    Retorna (DataFrame d, valor) e o vetor de médias nacionais das covariáveis (referência).
    """
    yexpr, amostra = DESFECHOS[y]
    xs = list(COVARIAVEIS)
    sub = lf.filter(
        amostra.fill_null(False) & GRUPOS[g].fill_null(False)
        & pl.col("educ5").is_not_null() & pl.col("raca").is_not_null()
    ).select(
        "d", w=pl.col("peso"), y=yexpr, **{k: v.cast(pl.Float64) for k, v in COVARIAVEIS.items()}
    )  # fmt: skip
    w = pl.col("w")
    aggs = [w.sum().alias("sw"), (w * pl.col("y")).sum().alias("sy"), pl.len().alias("n_obs")]
    aggs += [(w * pl.col(a)).sum().alias(f"s_{a}") for a in xs]
    aggs += [(w * pl.col(a) * pl.col("y")).sum().alias(f"sy_{a}") for a in xs]
    aggs += [
        (w * pl.col(a) * pl.col(b)).sum().alias(f"sxx_{a}_{b}")
        for i, a in enumerate(xs) for b in xs[i:]
    ]  # fmt: skip
    mom = sub.group_by("d").agg(aggs).collect().sort("d")

    k = len(xs)
    sw = mom["sw"].to_numpy()
    Sx = mom.select([f"s_{a}" for a in xs]).to_numpy()
    Sxy = mom.select([f"sy_{a}" for a in xs]).to_numpy()
    sy = mom["sy"].to_numpy()
    XX = np.zeros((k, k))
    for i, a in enumerate(xs):
        for j in range(i, k):
            v = mom[f"sxx_{a}_{xs[j]}"].sum()
            XX[i, j] = XX[j, i] = v
    XX -= (Sx / sw[:, None]).T @ Sx  # remove as médias de cada microrregião
    Xy = Sxy.sum(0) - (Sx / sw[:, None]).T @ sy
    b = np.linalg.lstsq(XX, Xy, rcond=None)[0]

    xbar = Sx / sw[:, None]
    if ref is None:
        ref = Sx.sum(0) / sw.sum()
    phi = sy / sw - (xbar - ref) @ b
    return pl.DataFrame({"d": mom["d"], "valor": phi, "n_obs": mom["n_obs"].cast(pl.Int64)}), ref


def emigration(lf: pl.LazyFrame) -> pl.DataFrame:
    """Saídas quinquenais: pessoas de 18 a 64 que viviam em d há 5 anos e hoje moram fora de d."""
    w = pl.col("peso")
    return (
        lf.filter(pl.col("idade_trab") & pl.col("o5").is_not_null())
        .group_by(d="o5")
        .agg(emig=w.filter(pl.col("d") != pl.col("o5")).sum() / w.sum())
        .collect()
    )


@app.command()
def main(input_dir: Path = INTERIM_DATA_DIR, output_dir: Path = INTERIM_DATA_DIR):
    fator = inpc_factor()
    partes, emig, refs = [], [], {}
    for ano in (2010, 2022):
        lf = load(ano, input_dir, fator)
        estab = lf.filter(pl.col("idade_trab") & (pl.col("status") == "estab"))
        partes.append(raw_means(estab).with_columns(ano=pl.lit(ano, pl.Int16)))

        for y in AJUSTADOS:
            if y == "bf" and ano == 2022:
                continue
            for g in ("todos", "educ_baixa", "educ_alta"):
                adj, refs[(y, g)] = adjusted(estab, y, g, refs.get((y, g)))
                partes.append(adj.with_columns(
                    ano=pl.lit(ano, pl.Int16), desfecho=pl.lit(y), grupo=pl.lit(g),
                    versao=pl.lit("ajustada"),
                ))  # fmt: skip
        emig.append(emigration(lf).with_columns(ano=pl.lit(ano, pl.Int16)))
        logger.info(f"CD {ano}: desfechos calculados")

    cols = ["d", "ano", "desfecho", "grupo", "versao", "valor", "n_obs"]
    # sem observações na célula (p.ex. Bolsa Família em 2022): não há desfecho
    long = pl.concat([p.select(cols) for p in partes]).filter(pl.col("n_obs") > 0).sort(cols[:5])
    long.write_parquet(output_dir / "desfechos_long.parquet")
    pl.concat(emig).write_parquet(output_dir / "emigracao_d.parquet")
    logger.success(f"Desfechos salvos em {output_dir}")
    checks(long)


def checks(long: pl.DataFrame) -> None:
    resumo = (
        long.filter((pl.col("grupo") == "todos") & (pl.col("versao") == "bruta"))
        .pivot(on="ano", index=["d", "desfecho"], values="valor")
        .with_columns(delta=pl.col("2022") - pl.col("2010"))
        .group_by("desfecho")
        .agg(pl.col("2010").median(), pl.col("2022").median(), pl.col("delta").median(),
             pl.col("delta").std().alias("dp_delta"))
        .sort("desfecho")
    )  # fmt: skip
    logger.info(f"Desfechos brutos, residentes estabelecidos (medianas entre microrregiões):\n{resumo}")
    small = long.filter((pl.col("versao") == "bruta") & (pl.col("n_obs") < 100))
    logger.info(
        "Células com menos de 100 observações: "
        f"{small.group_by('grupo').len().sort('grupo').to_dicts()}"
    )
    comp = (
        long.filter(pl.col("desfecho").is_in(AJUSTADOS) & (pl.col("grupo") == "todos"))
        .with_columns(chave=pl.col("versao") + "_" + pl.col("ano").cast(pl.String))
        .pivot(on="chave", index=["d", "desfecho"], values="valor")
    )
    corr = comp.group_by("desfecho").agg(
        corr_delta_bruta_ajustada=pl.corr(
            pl.col("bruta_2022") - pl.col("bruta_2010"),
            pl.col("ajustada_2022") - pl.col("ajustada_2010"),
        )
    )
    logger.info(f"Correlação entre Δy bruto e ajustado:\n{corr.sort('desfecho')}")


if __name__ == "__main__":
    app()

# ==============================================================
# 03 - MATRIZES ORIGEM-DESTINO ENTRE MICRORREGIÕES
# --------------------------------------------------------------
# M_od = soma dos pesos das pessoas de 18 a 64 anos que moram em d na
# data do censo e vieram de o != d na janela. Origem desconhecida,
# origem no exterior e o = d ficam de fora.
#
# Janelas (guia, Tabela 6):
#   00-05    CD 2010, última etapa, chegada há 5 a 9 anos  -> shares defasados
#   05-10ue  CD 2010, última etapa, chegada há 0 a 4 anos  -> retorno (B6)
#   05-10    CD 2010, data fixa (31/07/2005)               -> shares, influxo defasado
#   12-22    CD 2022, última etapa, chegada há até 9 anos  -> tratamento e shift
#   17-22    CD 2022, data fixa (31/07/2017)               -> robustez
#
# Entrada: harm2010.parquet e harm2022.parquet
# Saída:   fluxos_od.parquet (janela, o, d, M, n_obs) e
#          fluxos_origem_desconhecida_uf.csv
# ==============================================================

import polars as pl

from config import pasta_interim

# ------------------------- Carrega só as colunas necessárias
colunas = ["ano", "uf", "uf_cod", "peso", "idade_trab", "d", "o", "o5", "status", "janela",
           "migr_5anos", "mun_5anos", "anos_mun", "exterior_ant"]  # fmt: skip
harm = {
    2010: pl.read_parquet(pasta_interim / "harm2010.parquet", columns=colunas),
    2022: pl.read_parquet(pasta_interim / "harm2022.parquet", columns=colunas),
}

# ------------------------- Fluxos de cada janela
# janela -> (censo, coluna da origem, quem entra no fluxo)
janelas = {
    "00-05": (2010, "o", (pl.col("status") == "migr_rec") & (pl.col("janela") == "00-05")),
    "05-10ue": (2010, "o", (pl.col("status") == "migr_rec") & (pl.col("janela") == "05-10")),
    "05-10": (2010, "o5", pl.col("migr_5anos").fill_null(False)),
    "12-22": (2022, "o", pl.col("status") == "migr_rec"),
    "17-22": (2022, "o5", pl.col("migr_5anos").fill_null(False)),
}

partes = []
for janela, (ano, col_origem, quem) in janelas.items():
    migrantes = harm[ano].filter(pl.col("idade_trab") & quem)
    fluxo = migrantes.group_by(o=pl.col(col_origem), d=pl.col("d")).agg(
        M=pl.col("peso").sum(), n_obs=pl.len()
    )
    partes.append(fluxo.with_columns(janela=pl.lit(janela)))

fluxos = pl.concat(partes).select("janela", "o", "d", "M", "n_obs")
assert fluxos.filter(pl.col("o") == pl.col("d")).is_empty(), "fluxo com o == d"
assert fluxos.null_count().sum_horizontal().item() == 0, "fluxo com origem ou destino ausente"

fluxos = fluxos.sort("janela", "o", "d")
fluxos.write_parquet(pasta_interim / "fluxos_od.parquet")

# ------------------------- Conferência: totais por janela
totais = fluxos.group_by("janela").agg(
    M=pl.col("M").sum(),
    pares=pl.len(),
    pares_n_lt5=(pl.col("n_obs") < 5).sum(),
    M_em_pares_n_lt5=pl.col("M").filter(pl.col("n_obs") < 5).sum(),
).sort("janela")
print(f"Fluxos de 18 a 64 anos entre microrregiões:\n{totais}")

# ------------------------- Conferência: migrantes de data fixa (5 anos ou mais)
for ano in (2010, 2022):
    com_data_fixa = harm[ano].filter(pl.col("mun_5anos").is_not_null())
    r = com_data_fixa.select(
        interestadual=pl.col("peso").filter(
            pl.col("mun_5anos").str.slice(0, 2) != pl.col("uf_cod")
        ).sum(),
        intermicro=pl.col("peso").filter(pl.col("migr_5anos")).sum(),
    )
    print(f"CD {ano}, data fixa, 5 anos ou mais: {r.to_dicts()[0]}")

# ------------------------- Conferência: origem desconhecida por UF
# participação entre os chegados há até 9 anos (18 a 64), fora os vindos do exterior
partes = []
for ano in (2010, 2022):
    chegou = (pl.col("anos_mun") <= 9) & ~pl.col("exterior_ant").fill_null(False)
    chegados = harm[ano].filter(pl.col("idade_trab") & chegou)
    partes.append(chegados.group_by("ano", "uf").agg(
        share_origem_desc=pl.col("peso").filter(pl.col("status") == "origem_desc").sum()
        / pl.col("peso").sum()
    ))  # fmt: skip
desconhecida = pl.concat(partes).pivot(on="ano", index="uf", values="share_origem_desc")
desconhecida.write_csv(pasta_interim / "fluxos_origem_desconhecida_uf.csv")
print(f"Origem desconhecida (% dos chegados há até 9 anos), maiores UFs:\n"
      f"{desconhecida.sort('2022', descending=True).head(6)}")  # fmt: skip

# ------------------------- Conferência: maiores corredores
maiores = (
    fluxos.filter(pl.col("janela").is_in(["05-10", "12-22"]))
    .sort("M", descending=True)
    .group_by("janela", maintain_order=True)
    .head(8)
)
print(f"Maiores corredores:\n{maiores}")

# ==============================================================
# 03 - MATRIZES ORIGEM-DESTINO ENTRE MICRORREGIÕES
# --------------------------------------------------------------
# M_od = soma dos pesos das pessoas de 18 a 64 anos que moram em d na
# data do censo e vieram de o != d na janela. Origem desconhecida,
# origem no exterior e o = d ficam de fora.
#
# Janelas:
#   05-10    CD 2010, data fixa (31/07/2005)               -> shares do instrumento
#   12-22    CD 2022, última etapa, chegada há até 9 anos  -> tratamento e shift
#
# Entrada: harm2010.parquet e harm2022.parquet
# Saída:   fluxos_od.parquet (janela, o, d, M, n_obs)
# ==============================================================

import polars as pl

from config import pasta_interim

# ------------------------- Carrega só as colunas necessárias
colunas = ["peso", "idade_trab", "d", "o", "o5", "status", "migr_5anos"]
harm = {
    2010: pl.read_parquet(pasta_interim / "harm2010.parquet", columns=colunas),
    2022: pl.read_parquet(pasta_interim / "harm2022.parquet", columns=colunas),
}

# ------------------------- Fluxos de cada janela
# janela -> (censo, coluna da origem, quem entra no fluxo)
janelas = {
    "05-10": (2010, "o5", pl.col("migr_5anos").fill_null(False)),
    "12-22": (2022, "o", pl.col("status") == "migr_rec"),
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

# ------------------------- Conferência: totais e maiores corredores por janela
totais = fluxos.group_by("janela").agg(
    M=pl.col("M").sum(),
    pares=pl.len(),
    pares_n_lt5=(pl.col("n_obs") < 5).sum(),
    M_em_pares_n_lt5=pl.col("M").filter(pl.col("n_obs") < 5).sum(),
).sort("janela")
print(f"Fluxos de 18 a 64 anos entre microrregiões:\n{totais}")

maiores = fluxos.sort("M", descending=True).group_by("janela", maintain_order=True).head(8)
print(f"Maiores corredores:\n{maiores}")

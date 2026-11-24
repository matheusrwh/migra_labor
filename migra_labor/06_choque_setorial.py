# ==============================================================
# 06 - CHOQUE SETORIAL DE DEMANDA (BARTIK)
# --------------------------------------------------------------
#   B_d = soma_j omega_dj(2010) * g_{j,-g(d)}
#         omega: participação da divisão CNAE j no emprego de d em 2010;
#         g_{j,-g}: crescimento do emprego da divisão j entre 2010 e 2022
#         fora da Grande Região g de d (leave-region-out).
# B_d entra nos controles do modelo auxiliar: separa o efeito dos
# influxos do de choques de demanda que também atraem migrantes.
#
# Entrada: harm2010.parquet e harm2022.parquet
# Saída:   choques.parquet (d, B, cobertura, cresc_emprego)
# ==============================================================

import polars as pl

from config import pasta_interim

# ------------------------- Parâmetros
# atividades mal definidas ficam fora das participações e do crescimento
div_excluidas = ["00"]
# DECISÃO: divisões com quebra de codificação entre os censos são agregadas.
# Construção: 41 passa de 0,55 a 2,74 milhões e 43 cai de 5,26 a 3,74 (41-43
# somadas: +10%). Serviços a edifícios (81, +135%) e domésticos (97, -37%).
# Transporte terrestre, armazenagem e entregas (49, 52 e 53, esta com +188%).
div_agrupadas = {
    "41": "41-43", "42": "41-43", "43": "41-43",
    "81": "81+97", "97": "81+97",
    "49": "49+52+53", "52": "49+52+53", "53": "49+52+53",
}  # fmt: skip

# ------------------------- Emprego por microrregião e divisão CNAE, em cada censo
colunas = ["d", "peso", "idade_trab", "ocupado", "ativ"]
emprego = {}
for ano in (2010, 2022):
    harm = pl.read_parquet(pasta_interim / f"harm{ano}.parquet", columns=colunas)
    E_ano = harm.filter(pl.col("idade_trab") & pl.col("ocupado") & pl.col("ativ").is_not_null())
    E_ano = E_ano.with_columns(j=pl.col("ativ").str.slice(0, 2))
    E_ano = E_ano.filter(~pl.col("j").is_in(div_excluidas))
    E_ano = E_ano.with_columns(pl.col("j").replace(div_agrupadas),
                               regiao=pl.col("d").str.slice(0, 1).cast(pl.Int8))  # fmt: skip
    emprego[ano] = E_ano.group_by("d", "regiao", "j").agg(E=pl.col("peso").sum())
    del harm

E10, E22 = emprego[2010], emprego[2022]

# ------------------------- Crescimento de cada divisão fora de cada Grande Região
# grade completa região x divisão, para que divisões ausentes de uma região contem zero
regioes = pl.concat([E10.select("regiao"), E22.select("regiao")]).unique()
divisoes = pl.concat([E10.select("j"), E22.select("j")]).unique()
grade = regioes.join(divisoes, how="cross")

fora = {}
for ano, E_ano, nome in ((2010, E10, "E10_fora"), (2022, E22, "E22_fora")):
    por_regiao = E_ano.group_by("regiao", "j").agg(pl.col("E").sum())
    g_ano = grade.join(por_regiao, on=["regiao", "j"], how="left").fill_null(0)
    # emprego nacional da divisão menos o da própria região
    fora[ano] = g_ano.select("regiao", "j", (pl.col("E").sum().over("j") - pl.col("E")).alias(nome))

g = fora[2010].join(fora[2022], on=["regiao", "j"])
g = g.with_columns(g=(pl.col("E22_fora") - pl.col("E10_fora")) / pl.col("E10_fora"))
assert g.filter(pl.col("E10_fora") == 0).is_empty(), "divisão sem emprego fora da região"

# ------------------------- Bartik: participações de 2010 x crescimento fora da região
participacoes = E10.with_columns(omega=pl.col("E") / pl.col("E").sum().over("d"))
participacoes = participacoes.join(g.select("regiao", "j", "g"), on=["regiao", "j"], how="left")
B = participacoes.group_by("d").agg(
    B=(pl.col("omega") * pl.col("g")).sum(),
    cobertura=pl.col("omega").filter(pl.col("g").is_not_null()).sum(),
)

# ------------------------- Crescimento observado do emprego (só para conferência)
observado = E10.group_by("d").agg(E10=pl.col("E").sum())
observado = observado.join(E22.group_by("d").agg(E22=pl.col("E").sum()), on="d")
observado = observado.with_columns(cresc_emprego=pl.col("E22") / pl.col("E10") - 1)

# ------------------------- Salva
choques = B.join(observado.select("d", "cresc_emprego"), on="d").sort("d")
choques.write_parquet(pasta_interim / "choques.parquet")
print(f"Choque setorial salvo:\n{choques.select('B', 'cresc_emprego').describe()}")
print(f"corr(B, crescimento observado) = {choques.select(pl.corr('B', 'cresc_emprego')).item():.3f}; "
      f"cobertura mínima das participações = {choques['cobertura'].min():.4f}")  # fmt: skip

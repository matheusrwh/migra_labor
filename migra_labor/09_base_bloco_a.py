# ==============================================================
# 09 - BASE DO BLOCO A: UMA LINHA POR MICRORREGIÃO DE DESTINO
# --------------------------------------------------------------
# Junta tratamentos e instrumentos (06), controles de 2010, desfechos
# (variação 2010-2022, bruta e ajustada, por grupo; e níveis de 2010),
# população, emigração e sofisticação produtiva.
#
# Controles x_d (2010, residentes de 18 a 64 anos):
#   lnP, urb, sup, semfund, agro, ind, svmod, informal, eci, B_d, W_L, W_H
# Identificadores: uf (efeito fixo), meso (cluster), regiao; peso P2010.
#
# Entrada: inst_d, complexidade_micro, choques, xw_mun, harm2010,
#          desfechos_long, harm2022 e emigracao_d
# Saída:   data/processed/bloco_a.parquet
# ==============================================================

import polars as pl

from config import pasta_interim, pasta_processed

# ------------------------- Divisões CNAE dos controles de estrutura produtiva
div_agro = [f"{i:02d}" for i in range(1, 4)]
div_ind = [f"{i:02d}" for i in range(10, 34)]
# serviços modernos: informação e comunicação, finanças, imobiliárias, profissionais
div_svmod = [f"{i:02d}" for i in (*range(58, 67), *range(68, 76))]

# ------------------------- Tratamentos, instrumentos, complexidade e choques
inst = pl.read_parquet(pasta_interim / "inst_d.parquet")
cx = pl.read_parquet(pasta_interim / "complexidade_micro.parquet").select(
    "d", "eci", "tercil", "grupo", "regiao", "S2010", "S2022", "eci_ocup", "pct_qualif"
)
choques = pl.read_parquet(pasta_interim / "choques.parquet").select("d", B_d="B", J_d="J")
xw = pl.read_parquet(pasta_interim / "xw_mun.parquet").select(d="unidade", meso="meso_unidade")
xw = xw.unique()
assert xw["d"].is_unique().all(), "unidade em mais de uma mesorregião"

# ------------------------- Controles de 2010
colunas = ["d", "peso", "idade_trab", "urbano", "educ5", "ocupado", "ativ_div", "formal"]
adultos10 = pl.read_parquet(pasta_interim / "harm2010.parquet", columns=colunas)
adultos10 = adultos10.filter("idade_trab")

w = pl.col("peso")
ocupado = pl.col("ocupado").fill_null(False)
com_educ = pl.col("educ5").is_not_null()
div = pl.col("ativ_div")
controles = adultos10.group_by("d").agg(
    urb=w.filter(pl.col("urbano").fill_null(False)).sum() / w.sum(),
    sup=w.filter((pl.col("educ5") == 4).fill_null(False) & com_educ).sum()
    / w.filter(com_educ).sum(),
    semfund=w.filter((pl.col("educ5") == 1).fill_null(False) & com_educ).sum()
    / w.filter(com_educ).sum(),
    agro=w.filter(div.is_in(div_agro).fill_null(False) & ocupado).sum()
    / w.filter(ocupado).sum(),
    ind=w.filter(div.is_in(div_ind).fill_null(False) & ocupado).sum() / w.filter(ocupado).sum(),
    svmod=w.filter(div.is_in(div_svmod).fill_null(False) & ocupado).sum()
    / w.filter(ocupado).sum(),
    informal=1 - w.filter(pl.col("formal").fill_null(False) & ocupado).sum()
    / w.filter(ocupado).sum(),
)  # fmt: skip
del adultos10

# ------------------------- Desfechos: variação 2010-2022 (dy_) e nível de 2010 (y10_)
# nome de cada desfecho: {desfecho}_{grupo}, com sufixo _aj na versão ajustada
longo = pl.read_parquet(pasta_interim / "desfechos_long.parquet")
longo = longo.with_columns(
    nome=pl.col("desfecho") + "_" + pl.col("grupo")
    + pl.when(pl.col("versao") == "ajustada").then(pl.lit("_aj")).otherwise(pl.lit(""))
)  # fmt: skip
por_ano = longo.pivot(on="ano", index=["d", "nome"], values="valor")
por_ano = por_ano.with_columns(dy=pl.col("2022") - pl.col("2010"))

dy = por_ano.pivot(on="nome", index="d", values="dy")
dy = dy.select("d", pl.exclude("d").name.prefix("dy_"))
# desfechos sem 2022 (Bolsa Família) ficam com a variação toda ausente: saem
dy = dy.select([c for c in dy.columns if dy[c].null_count() < dy.height])

y10 = por_ano.pivot(on="nome", index="d", values="2010")
y10 = y10.select("d", pl.exclude("d").name.prefix("y10_"))

# ------------------------- População de 2022 e emigração
pop22 = pl.read_parquet(pasta_interim / "harm2022.parquet", columns=["d", "peso", "idade_trab"])
pop22 = pop22.filter("idade_trab").group_by("d").agg(P2022=pl.col("peso").sum())
emig = pl.read_parquet(pasta_interim / "emigracao_d.parquet")
emig = emig.pivot(on="ano", index="d", values="emig")
emig = emig.rename({"2010": "emig_0510", "2022": "emig_1722"})

# ------------------------- Junta tudo e cria variáveis
base = inst.join(cx, on="d").join(choques, on="d").join(xw, on="d")
base = base.join(controles, on="d").join(dy.join(y10, on="d"), on="d")
base = base.join(pop22, on="d").join(emig, on="d")
base = base.with_columns(
    uf=pl.col("d").str.slice(0, 2),
    lnP=pl.col("P2010").log(),
    m=pl.col("m_L") + pl.col("m_H"),
    mt=pl.col("mt_L") + pl.col("mt_H"),
    T_eci=pl.col("tercil") == 3,  # destino no tercil superior do ECI
    dpop=pl.col("P2022") / pl.col("P2010") - 1,
    dS=pl.col("S2022") - pl.col("S2010"),
    demig=pl.col("emig_1722") - pl.col("emig_0510"),
)
base = base.rename({"grupo": "grupo_eci"}).sort("d")
assert base.height == xw.height, f"esperadas {xw.height} unidades, há {base.height}"

# ------------------------- Salva
base.write_parquet(pasta_processed / "bloco_a.parquet")
print(f"Base do Bloco A salva: {base.height} linhas, {base.width} colunas")

# ------------------------- Conferências
x = ["lnP", "urb", "sup", "semfund", "agro", "ind", "svmod", "informal", "eci", "B_d",
     "W_L", "W_H"]  # fmt: skip
print(f"Controles, distribuição:\n{base.select(x).describe()}")
ausentes = {c: n for c, n in zip(base.columns, base.null_count().row(0)) if n}
print(f"Colunas com ausentes: {ausentes or 'nenhuma'}")

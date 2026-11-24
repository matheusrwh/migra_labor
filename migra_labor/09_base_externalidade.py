# ==============================================================
# 09 - BASE DO MODELO AUXILIAR: UMA LINHA POR MICRORREGIÃO DE DESTINO
# --------------------------------------------------------------
# Junta tratamentos e instrumentos (07), choque setorial (06), controles
# de 2010 e a variação 2010-2022 dos desfechos dos residentes (08).
#
# Controles x_d (2010, residentes de 18 a 64 anos): lnP, urb, sup,
#   semfund, agro, ind, svmod, informal e B_d. As exposições (W_dist,
#   W_prox) e a distância média (Dbar) entram no script 12.
# Identificadores: uf (efeito fixo) e meso (cluster); peso P2010.
#
# Entrada: instrumentos_d, choques, xw_mun, harm2010 e desfechos_long
# Saída:   data/processed/base_externalidade.parquet
# ==============================================================

import polars as pl

from config import pasta_interim, pasta_processed

# ------------------------- Divisões CNAE dos controles de estrutura produtiva
div_agro = [f"{i:02d}" for i in range(1, 4)]
div_ind = [f"{i:02d}" for i in range(10, 34)]
# serviços modernos: informação e comunicação, finanças, imobiliárias, profissionais
div_svmod = [f"{i:02d}" for i in (*range(58, 67), *range(68, 76))]

# ------------------------- Tratamentos, instrumentos, choque e mesorregião
inst = pl.read_parquet(pasta_interim / "instrumentos_d.parquet")
choques = pl.read_parquet(pasta_interim / "choques.parquet").select("d", B_d="B")
xw = pl.read_parquet(pasta_interim / "xw_mun.parquet").select(d="unidade", meso="meso_unidade")
xw = xw.unique()
assert xw["d"].is_unique().all(), "microrregião em mais de uma mesorregião"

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

# ------------------------- Desfechos: variação 2010-2022 (dy_)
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

# ------------------------- Junta tudo
base = inst.join(choques, on="d").join(xw, on="d").join(controles, on="d").join(dy, on="d")
base = base.with_columns(uf=pl.col("d").str.slice(0, 2), lnP=pl.col("P2010").log()).sort("d")
assert base.height == xw.height, f"esperadas {xw.height} microrregiões, há {base.height}"

# ------------------------- Salva
base.write_parquet(pasta_processed / "base_externalidade.parquet")
print(f"Base do modelo auxiliar salva: {base.height} linhas, {base.width} colunas")

# ------------------------- Conferências
x = ["lnP", "urb", "sup", "semfund", "agro", "ind", "svmod", "informal", "B_d"]
print(f"Controles, distribuição:\n{base.select(x).describe()}")
ausentes = {c: n for c, n in zip(base.columns, base.null_count().row(0)) if n}
print(f"Colunas com ausentes: {ausentes or 'nenhuma'}")

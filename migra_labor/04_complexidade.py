# ==============================================================
# 04 - COMPLEXIDADE PRODUTIVA DAS MICRORREGIÕES EM 2010
# --------------------------------------------------------------
# Com o emprego de 18 a 64 anos de 2010 por microrregião e atividade:
#   - ECI das regiões e PCI das atividades (Hausmann et al., 2014);
#   - grupos de origem: L (tercil inferior do ECI, ponderado pela
#     população) e H (demais);
#   - distância de capacidades D_od (1 - cosseno entre as estruturas de
#     emprego por divisão CNAE);
#   - sofisticação S_d em 2010 e 2022, com o PCI fixo em 2010;
#   - variantes de robustez do ECI: grupos de 3 dígitos, só setores
#     transacionáveis e ocupações (COD).
#
# Entrada: harm2010.parquet e harm2022.parquet
# Saída:   complexidade_micro.parquet, pci.parquet e dist_od.parquet
# ==============================================================

import numpy as np
import polars as pl

from config import pasta_interim
import ferramentas as fe

# ------------------------- Parâmetros
# atividades mal definidas e serviços domésticos ficam fora da versão principal
ativ_excluidas = ["00000", "97000"]
# mínimo nacional de ocupados (ponderados) por atividade; exclui ~0,1% do emprego em 2010
min_emprego = 10_000
# agropecuária (01-03), extrativas (05-09) e transformação (10-33)
div_transacionaveis = [f"{i:02d}" for i in (*range(1, 4), *range(5, 34))]

# ------------------------- Carrega só as colunas necessárias
colunas = ["d", "peso", "idade_trab", "ocupado", "ativ", "cod_ocup", "gg_ocup", "ypc_dom"]
harm10 = pl.read_parquet(pasta_interim / "harm2010.parquet", columns=colunas)
harm22 = pl.read_parquet(pasta_interim / "harm2022.parquet", columns=colunas)

ocupados10 = harm10.filter(pl.col("idade_trab") & pl.col("ocupado"))

# ------------------------- ECI principal: classes CNAE-Domiciliar (5 dígitos)
E = (
    ocupados10.filter(pl.col("ativ").is_not_null() & ~pl.col("ativ").is_in(ativ_excluidas))
    .group_by(r=pl.col("d"), j=pl.col("ativ")).agg(E=pl.col("peso").sum())
)  # fmt: skip
eci, pci = fe.calcular_eci(E, min_emprego)
print(f"ECI: {eci.height} microrregiões, {pci.height} atividades")

# ------------------------- ECI de robustez
# grupos CNAE de 3 dígitos
E_g3 = (
    ocupados10.with_columns(ativ3=pl.col("ativ").str.slice(0, 3))
    .filter(pl.col("ativ3").is_not_null() & ~pl.col("ativ3").is_in(["000", "970"]))
    .group_by(r=pl.col("d"), j=pl.col("ativ3")).agg(E=pl.col("peso").sum())
)  # fmt: skip
eci_g3, _ = fe.calcular_eci(E_g3)

# só setores transacionáveis
E_trans = E.filter(pl.col("j").str.slice(0, 2).is_in(div_transacionaveis))
eci_trans, _ = fe.calcular_eci(E_trans)

# ocupações (COD de 4 dígitos)
E_ocup = (
    ocupados10.filter(pl.col("cod_ocup").is_not_null() & (pl.col("cod_ocup") != "0000"))
    .group_by(r=pl.col("d"), j=pl.col("cod_ocup")).agg(E=pl.col("peso").sum())
)  # fmt: skip
eci_ocup, _ = fe.calcular_eci(E_ocup, min_emprego)

# ------------------------- Características de 2010 (população, renda, ocupações qualificadas)
w = pl.col("peso")
base = harm10.filter("idade_trab").group_by("d").agg(
    P2010=w.sum(),
    ypc_dom=(pl.col("ypc_dom") * w).sum() / w.filter(pl.col("ypc_dom").is_not_null()).sum(),
    pct_qualif=w.filter(pl.col("ocupado") & pl.col("gg_ocup").is_between(1, 3)).sum()
    / w.filter(pl.col("ocupado")).sum(),
)  # fmt: skip

# ------------------------- Sofisticação S_d = soma_j omega_dj PCI_j (PCI fixo em 2010)
sofisticacao = {}
for ano, harm in ((2010, harm10), (2022, harm22)):
    E_ano = (
        harm.filter(pl.col("idade_trab") & pl.col("ocupado") & pl.col("ativ").is_not_null()
                    & ~pl.col("ativ").is_in(ativ_excluidas))
        .group_by(r=pl.col("d"), j=pl.col("ativ")).agg(E=pl.col("peso").sum())
        .join(pci.rename({"ativ": "j"}), on="j", how="left")
    )  # fmt: skip
    com_pci = pl.col("pci").is_not_null()
    S_ano = E_ano.group_by("r").agg(
        S=(pl.col("E") * pl.col("pci")).sum() / pl.col("E").filter(com_pci).sum(),
        cobertura=pl.col("E").filter(com_pci).sum() / pl.col("E").sum(),
    )
    sofisticacao[ano] = S_ano.rename({"r": "d", "S": f"S{ano}", "cobertura": f"cob_pci{ano}"})

# ------------------------- Junta tudo numa linha por microrregião
micro = base.join(eci, on="d", how="left")
micro = micro.join(eci_g3.select("d", eci_g3="eci"), on="d", how="left")
micro = micro.join(eci_trans.select("d", eci_trans="eci"), on="d", how="left")
micro = micro.join(eci_ocup.select("d", eci_ocup="eci"), on="d", how="left")
micro = micro.join(sofisticacao[2010], on="d", how="left")
micro = micro.join(sofisticacao[2022], on="d", how="left")

# ------------------------- Tercis do ECI ponderados pela população e grupos L / H
com_eci = micro.filter(pl.col("eci").is_not_null()).sort("eci")
acumulado = (com_eci["P2010"].cum_sum() / com_eci["P2010"].sum()).to_numpy()
tercil = (acumulado > np.array([[1 / 3], [2 / 3]])).sum(0) + 1
tercis = com_eci.select("d").with_columns(tercil=pl.Series(tercil, dtype=pl.Int8))

micro = micro.join(tercis, on="d", how="left")
micro = micro.with_columns(
    grupo=pl.when(pl.col("tercil") == 1).then(pl.lit("L")).otherwise(pl.lit("H")),
    regiao=pl.col("d").str.slice(0, 1).cast(pl.Int8),
).sort("d")

# ------------------------- Distância de capacidades por divisão CNAE (2 dígitos)
participacoes = (
    ocupados10.with_columns(div=pl.col("ativ").str.slice(0, 2))
    .filter(pl.col("div").is_not_null() & ~pl.col("div").is_in(["00", "97"]))
    .group_by(r=pl.col("d"), j=pl.col("div")).agg(E=pl.col("peso").sum())
    .with_columns(w=pl.col("E") / pl.col("E").sum().over("r"))
)  # fmt: skip
dist = fe.distancia_cosseno(participacoes)

# ------------------------- Salva
micro.write_parquet(pasta_interim / "complexidade_micro.parquet")
pci.write_parquet(pasta_interim / "pci.parquet")
dist.write_parquet(pasta_interim / "dist_od.parquet")
print("Complexidade salva")

# ------------------------- Conferências
m = micro.filter(pl.col("eci").is_not_null())
correlacoes = m.select(
    eci_x_log_ypc=pl.corr("eci", pl.col("ypc_dom").log()),
    eci_x_diversidade=pl.corr("eci", "diversidade"),
    spearman_g3=pl.corr("eci", "eci_g3", method="spearman"),
    spearman_trans=pl.corr("eci", "eci_trans", method="spearman"),
    eci_x_eci_ocup=pl.corr("eci", "eci_ocup"),
    eci_x_pct_qualif=pl.corr("eci", "pct_qualif"),
    eci_x_S2010=pl.corr("eci", "S2010"),
)
print(f"Correlações do ECI:\n{correlacoes.transpose(include_header=True)}")

grupos = m.group_by("grupo").agg(microrregioes=pl.len(), pop=pl.col("P2010").sum(),
                                 eci_medio=pl.col("eci").mean())  # fmt: skip
print(f"Grupos de origem:\n{grupos.sort('grupo')}")
regioes = m.group_by("regiao").agg(microrregioes=pl.len(), share_L=(pl.col("grupo") == "L").mean(),
                                   eci_medio=pl.col("eci").mean())  # fmt: skip
print(f"ECI por Grande Região (1=N ... 5=CO):\n{regioes.sort('regiao')}")
print(f"Cobertura do PCI no emprego de 2022: média {micro['cob_pci2022'].mean():.3f}, "
      f"mínimo {micro['cob_pci2022'].min():.3f}")  # fmt: skip

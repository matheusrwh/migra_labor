# ==============================================================
# 10 - MEDIDAS DE DESCASAMENTO ORIGEM-DESTINO
# --------------------------------------------------------------
# A hipótese de descasamento fala da DISTÂNCIA entre as capacidades da
# origem e as do destino (Neffke e Henning, 2013), e não do nível de
# complexidade da origem. Para cada par (o, d), com o emprego de 2010:
#   D_set   1 - cosseno entre as participações por divisão CNAE (04)
#   D_ocup  1 - cosseno entre as participações por ocupação (COD 4 dígitos)
#   gap     (ECI_d - ECI_o)^+, distância rumo a um destino mais complexo
#
# São "distantes" os pares no terço superior de D entre os migrantes de
# 2012-22 (mesmo corte para todos os destinos). Para cada destino:
#   m_far_X, m_near_X   influxos 2012-22 de pares distantes e próximos
#   Z_far_X, Z_near_X   instrumentos de Card com a mesma partição
#   Z0_...              idem sem leave-one-out (para os erros AKM)
#   W_far_X, W_near_X   exposição (soma_o s_od P_o / P_d)
#   mD_X, ZD_X, Z0D_X, WD_X   versões ponderadas pela distância
#   Dbar_X              distância média do destino às demais regiões
#   mG, ZG, Z0G, WG     versões ponderadas pelo hiato de complexidade
#
# Entrada: dist_od, complexidade_micro, harm2010 e fluxos_od
# Saída:   descasamento_od.parquet e descasamento_d.parquet (interim);
#          medidas_*.csv em reports/descasamento
# ==============================================================

import numpy as np
import polars as pl

from config import pasta_interim, pasta_resultados
import ferramentas as fe

# ------------------------- Parâmetros
medidas = ("set", "ocup")
quantil_distante = 2 / 3  # terço superior da distância entre os migrantes de 2012-22
pasta_saida = pasta_resultados / "descasamento"
pasta_saida.mkdir(parents=True, exist_ok=True)

# ------------------------- Distância ocupacional (COD de 4 dígitos)
colunas = ["d", "peso", "idade_trab", "ocupado", "cod_ocup"]
ocupados10 = pl.read_parquet(pasta_interim / "harm2010.parquet", columns=colunas)
ocupados10 = ocupados10.filter(pl.col("idade_trab") & pl.col("ocupado")
                               & pl.col("cod_ocup").is_not_null()
                               & (pl.col("cod_ocup") != "0000"))  # fmt: skip
part_ocup = ocupados10.group_by(r=pl.col("d"), j=pl.col("cod_ocup")).agg(E=pl.col("peso").sum())
part_ocup = part_ocup.with_columns(w=pl.col("E") / pl.col("E").sum().over("r"))
dist_ocup = fe.distancia_cosseno(part_ocup).rename({"D": "D_ocup"})
del ocupados10

# ------------------------- Medidas por par origem-destino
cx = pl.read_parquet(pasta_interim / "complexidade_micro.parquet").sort("d")
pares = pl.read_parquet(pasta_interim / "dist_od.parquet").rename({"D": "D_set"})
pares = pares.join(dist_ocup, on=["o", "d"], how="left")
pares = pares.join(cx.select(o="d", eci_o="eci"), on="o")
pares = pares.join(cx.select("d", eci_d="eci"), on="d")
pares = pares.with_columns(gap=(pl.col("eci_d") - pl.col("eci_o")).clip(lower_bound=0))

# ------------------------- Matrizes origem (linhas) x destino (colunas)
regioes = cx["d"].to_list()
P = cx["P2010"].to_numpy()
fluxos = pl.read_parquet(pasta_interim / "fluxos_od.parquet")
M = fe.matriz_od(fluxos.filter(pl.col("janela") == "12-22"), "M", regioes)
s = fe.participacoes_linha(fe.matriz_od(fluxos.filter(pl.col("janela") == "05-10"), "M",
                                        regioes))  # fmt: skip
O = M.sum(1, keepdims=True)  # saídas de cada origem em 2012-22
O_loo = O - M  # sem o próprio destino (leave-one-out)
w_od = s * P[:, None] / P[None, :]
com_fluxo = M > 0

# ------------------------- Tratamentos e instrumentos por destino
destino = {"d": regioes, "m": M.sum(0) / P, "Z": (s * O_loo).sum(0) / P,
           "Z0": (s * O).sum(0) / P, "W": w_od.sum(0)}  # fmt: skip
cortes = {}
for x in medidas:
    X = fe.matriz_od(pares, f"D_{x}", regioes)

    # corte de "distante": terço superior da distância, ponderado pelos migrantes
    corte = fe.quantil_ponderado(X[com_fluxo], M[com_fluxo], quantil_distante)
    cortes[x] = corte
    distante = X >= corte
    pares = pares.with_columns((pl.col(f"D_{x}") >= corte).alias(f"far_{x}"))

    for k, sel in (("far", distante), ("near", ~distante)):
        destino[f"m_{k}_{x}"] = (M * sel).sum(0) / P
        destino[f"Z_{k}_{x}"] = (s * O_loo * sel).sum(0) / P
        destino[f"Z0_{k}_{x}"] = (s * O * sel).sum(0) / P
        destino[f"W_{k}_{x}"] = (w_od * sel).sum(0)
    destino[f"mD_{x}"] = (M * X).sum(0) / P
    destino[f"ZD_{x}"] = (s * O_loo * X).sum(0) / P
    destino[f"Z0D_{x}"] = (s * O * X).sum(0) / P
    destino[f"WD_{x}"] = (w_od * X).sum(0)
    destino[f"Dbar_{x}"] = (P[:, None] * X).sum(0) / (P.sum() - P)

G = fe.matriz_od(pares, "gap", regioes)
destino["mG"] = (M * G).sum(0) / P
destino["ZG"] = (s * O_loo * G).sum(0) / P
destino["Z0G"] = (s * O * G).sum(0) / P
destino["WG"] = (w_od * G).sum(0)
destino = pl.DataFrame(destino)

# ------------------------- Salva
pares.write_parquet(pasta_interim / "descasamento_od.parquet")
destino.write_parquet(pasta_interim / "descasamento_d.parquet")
print(f"Descasamento salvo. Cortes de 'distante': {cortes}")

# ------------------------- Descritivas (vão para o relatório)
migrantes = fluxos.filter(pl.col("janela") == "12-22").select("o", "d", "M")
migrantes = migrantes.join(pares, on=["o", "d"])
migrantes = migrantes.join(cx.select(o="d", grupo_o="grupo"), on="o")
peso_m = migrantes["M"].to_numpy()

# correlações entre as medidas, ponderadas pelos migrantes de 2012-22
cols = ["D_set", "D_ocup", "gap", "eci_o", "eci_d"]
C = np.cov(migrantes.select(cols).to_numpy().T, aweights=peso_m)
dp = np.sqrt(np.diag(C))
correlacoes = pl.DataFrame(C / np.outer(dp, dp), schema=cols)
correlacoes = correlacoes.insert_column(0, pl.Series("", cols))
correlacoes.write_csv(pasta_saida / "medidas_correlacoes.csv")
print(f"Correlações entre pares:\n{correlacoes}")

# distribuição de cada distância entre os migrantes
linhas = []
for x in medidas:
    valores = migrantes[f"D_{x}"].to_numpy()
    linhas.append({"medida": x,
                   "p10": fe.quantil_ponderado(valores, peso_m, 0.1),
                   "p50": fe.quantil_ponderado(valores, peso_m, 0.5),
                   "p90": fe.quantil_ponderado(valores, peso_m, 0.9),
                   "media": float(np.average(valores, weights=peso_m)),
                   "dp": float(np.sqrt(np.cov(valores, aweights=peso_m))),
                   "corte": cortes[x]})  # fmt: skip
distribuicao = pl.DataFrame(linhas)
distribuicao.write_csv(pasta_saida / "medidas_distribuicao.csv")
print(f"Distribuição entre os migrantes de 2012-22:\n{distribuicao}")

# participação dos pares distantes entre os migrantes, por grupo de origem
participacao_far = {x: (pl.col("M") * pl.col(f"far_{x}")).sum() / pl.col("M").sum()
                    for x in medidas}  # fmt: skip
distantes = pl.concat([
    migrantes.group_by("grupo_o").agg(**participacao_far).rename({"grupo_o": "grupo"}),
    migrantes.select(pl.lit("todos").alias("grupo"), **participacao_far),
]).sort("grupo")  # fmt: skip
distantes.write_csv(pasta_saida / "medidas_distantes.csv")
print(f"Participação dos pares distantes entre os migrantes de 2012-22:\n{distantes}")

# ==============================================================
# 07 - TRATAMENTOS E INSTRUMENTOS SHIFT-SHARE DO MODELO AUXILIAR
# --------------------------------------------------------------
# Para cada destino d, com P_d = população de 18 a 64 anos em 2010,
# s_od = participação de d nas saídas de o em 2005-10 (redes) e
# O_o = saídas de o em 2012-22 (choque comum de cada origem):
#   m     influxo 2012-22 / P_d                         (tratamento)
#   Z     Card: soma_o s_od O_{o,-d} / P_d               (leave-one-out)
#   Z0    idem com O_o, sem leave-one-out                (erros AKM e Rotemberg)
#   W     exposição: soma_o s_od P_o / P_d
# e as mesmas variáveis só com os pares distantes (_dist) e próximos
# (_prox), pela classificação do script 04. Dbar_d é a distância média
# do destino às demais regiões, ponderada pela população.
#
# Entrada: harm2010.parquet, fluxos_od.parquet e dist_od.parquet
# Saída:   instrumentos_d.parquet (uma linha por microrregião)
# ==============================================================

import numpy as np
import polars as pl

from config import pasta_interim
import ferramentas as fe

# ------------------------- População de 18 a 64 anos em 2010
harm10 = pl.read_parquet(pasta_interim / "harm2010.parquet", columns=["d", "peso", "idade_trab"])
populacao = harm10.filter("idade_trab").group_by("d").agg(P2010=pl.col("peso").sum()).sort("d")
del harm10
regioes = populacao["d"].to_list()
P = populacao["P2010"].to_numpy()

# ------------------------- Matrizes origem (linhas) x destino (colunas)
fluxos = pl.read_parquet(pasta_interim / "fluxos_od.parquet")
M = fe.matriz_od(fluxos.filter(pl.col("janela") == "12-22"), "M", regioes)
s = fe.participacoes_linha(fe.matriz_od(fluxos.filter(pl.col("janela") == "05-10"), "M",
                                        regioes))  # fmt: skip
O = M.sum(1, keepdims=True)  # saídas de cada origem em 2012-22
O_loo = O - M  # sem o próprio destino (leave-one-out)
w_od = s * P[:, None] / P[None, :]

pares = pl.read_parquet(pasta_interim / "dist_od.parquet")
X = fe.matriz_od(pares, "D", regioes)
distante = fe.matriz_od(pares.with_columns(pl.col("distante").cast(pl.Float64)), "distante",
                        regioes).astype(bool)  # fmt: skip

# ------------------------- Tratamentos e instrumentos por destino
destino = {"d": regioes, "P2010": P}
for sufixo, sel in (("", np.ones_like(distante)), ("_dist", distante), ("_prox", ~distante)):
    destino[f"m{sufixo}"] = (M * sel).sum(0) / P
    destino[f"Z{sufixo}"] = (s * O_loo * sel).sum(0) / P
    destino[f"Z0{sufixo}"] = (s * O * sel).sum(0) / P
    destino[f"W{sufixo}"] = (w_od * sel).sum(0)
destino["Dbar"] = (P[:, None] * X).sum(0) / (P.sum() - P)
destino = pl.DataFrame(destino)

# ------------------------- Salva
destino.write_parquet(pasta_interim / "instrumentos_d.parquet")
print(f"Instrumentos salvos: {destino.height} microrregiões")

# ------------------------- Conferências
w = pl.col("P2010")
medias = destino.select([((pl.col(c) * w).sum() / w.sum()).alias(c)
                         for c in ("m", "m_dist", "m_prox")])  # fmt: skip
print(f"Influxo médio 2012-22 (fração de P2010, ponderado):\n{medias}")
print("corr(Z, Z0): " + ", ".join(
    f"{k or 'agregado'} {destino.select(pl.corr(f'Z{k}', f'Z0{k}')).item():.3f}"
    for k in ("", "_dist", "_prox")))  # fmt: skip

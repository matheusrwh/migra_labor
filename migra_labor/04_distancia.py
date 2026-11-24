# ==============================================================
# 04 - DISTÂNCIA ENTRE AS ESTRUTURAS PRODUTIVAS DE ORIGEM E DESTINO
# --------------------------------------------------------------
# Cada microrregião r é descrita pelo vetor omega_r das participações
# das divisões CNAE no emprego de 18 a 64 anos de 2010. A distância
# entre o par (o, d) é o complemento do cosseno (Jaffe, 1986):
#     D_od = 1 - cos(omega_o, omega_d)
#
# São "distantes" os pares no terço superior de D entre os migrantes de
# 2012-22 (ponderado pelos migrantes; mesmo corte para todos os
# destinos) e "próximos" os demais.
#
# Entrada: harm2010.parquet e fluxos_od.parquet
# Saída:   dist_od.parquet (o, d, D, distante) e
#          reports/distancia/resumo.csv
# ==============================================================

import numpy as np
import polars as pl

from config import pasta_interim, pasta_reports
import ferramentas as fe

# ------------------------- Parâmetros
quantil_distante = 2 / 3  # terço superior da distância entre os migrantes de 2012-22
# atividades mal definidas (00) e serviços domésticos (97) ficam fora das participações
div_excluidas = ["00", "97"]

pasta_saida = pasta_reports / "distancia"
pasta_saida.mkdir(parents=True, exist_ok=True)

# ------------------------- Participações das divisões CNAE no emprego de 2010
colunas = ["d", "peso", "idade_trab", "ocupado", "ativ"]
ocupados10 = pl.read_parquet(pasta_interim / "harm2010.parquet", columns=colunas)
ocupados10 = ocupados10.filter(pl.col("idade_trab") & pl.col("ocupado"))
participacoes = (
    ocupados10.with_columns(div=pl.col("ativ").str.slice(0, 2))
    .filter(pl.col("div").is_not_null() & ~pl.col("div").is_in(div_excluidas))
    .group_by(r=pl.col("d"), j=pl.col("div")).agg(E=pl.col("peso").sum())
    .with_columns(w=pl.col("E") / pl.col("E").sum().over("r"))
)  # fmt: skip
del ocupados10

# ------------------------- Distância de cada par
dist = fe.distancia_cosseno(participacoes)

# ------------------------- Corte de "distante" entre os migrantes de 2012-22
fluxos = pl.read_parquet(pasta_interim / "fluxos_od.parquet")
migrantes = fluxos.filter((pl.col("janela") == "12-22") & (pl.col("M") > 0)).select("o", "d", "M")
migrantes = migrantes.join(dist, on=["o", "d"])
D, M = migrantes["D"].to_numpy(), migrantes["M"].to_numpy()
corte = fe.quantil_ponderado(D, M, quantil_distante)

dist = dist.with_columns(distante=pl.col("D") >= corte)
dist.write_parquet(pasta_interim / "dist_od.parquet")
print(f"Distância salva: {dist.height} pares; corte de 'distante' = {corte:.4f}")

# ------------------------- Resumo (vai para o relatório)
# distribuição de D entre os migrantes e participação dos distantes, no país e em SC
distante = D >= corte
em_sc = migrantes["d"].str.starts_with("42").to_numpy()
resumo = {
    "corte_distante": corte,
    "p10": fe.quantil_ponderado(D, M, 0.10),
    "p33": fe.quantil_ponderado(D, M, 1 / 3),
    "p50": fe.quantil_ponderado(D, M, 0.50),
    "p90": fe.quantil_ponderado(D, M, 0.90),
    "media": float(np.average(D, weights=M)),
    "dp": float(np.sqrt(np.cov(D, aweights=M))),
    "pct_distantes_brasil": float(M[distante].sum() / M.sum()),
    "pct_distantes_destino_sc": float(M[distante & em_sc].sum() / M[em_sc].sum()),
}
resumo = pl.DataFrame({"estatistica": list(resumo), "valor": list(resumo.values())})
resumo.write_csv(pasta_saida / "resumo.csv")
print(f"Distância entre os migrantes de 2012-22:\n{resumo}")

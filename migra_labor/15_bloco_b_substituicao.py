# ==============================================================
# 15 - BLOCO B: SUBSTITUIÇÃO ENTRE MIGRANTES E RESIDENTES (B7)
# --------------------------------------------------------------
# Em células de destino d, escolaridade e, faixa etária a e censo t:
#
#   ln(w_Mk / w_N) = psi_de + psi_at - (1/sigma_k) ln(L_Mk / L_N) + u
#
# w: média do log do rendimento dos ocupados; L: ocupados (ponderados);
# Mk: migrantes recentes do grupo de origem k; N: estabelecidos.
#
# A oferta relativa é instrumentada pelo influxo previsto da célula:
# participações históricas dos destinos nas saídas de cada origem (00-05
# para 2010, 05-10 para 2022) vezes as saídas da origem naquela célula
# de escolaridade e idade, sem o próprio destino (leave-one-out).
#
# Estimado para L e H em separado e empilhado (teste sigma_L = sigma_H),
# ponderado pelos ocupados migrantes, erros agrupados por destino.
#
# Entrada: harm{ano}, complexidade_micro e fluxos_od
# Saída:   reports/bloco_b/b7_substituicao.csv e, para o script 17,
#          data/processed/b7_nativos.parquet e b7_migrantes_od.parquet
# ==============================================================

import numpy as np
import pandas as pd
import polars as pl

from config import pasta_interim, pasta_processed, pasta_resultados
import ferramentas as fe

pasta_saida = pasta_resultados / "bloco_b"

# ------------------------- Parâmetros
faixas = [(18, 29), (30, 44), (45, 64)]
janela_shares = {2010: "00-05", 2022: "05-10"}
min_obs_migrantes, min_obs_residentes = 5, 20

grupos = pl.read_parquet(pasta_interim / "complexidade_micro.parquet").select(o="d", k="grupo")
fluxos = pl.read_parquet(pasta_interim / "fluxos_od.parquet")

partes, guardar_nativos, guardar_migrantes = [], [], []
for ano in (2010, 2022):
    # ------------------------- Ocupados de 18 a 64: estabelecidos e migrantes recentes
    colunas = ["d", "o", "peso", "status", "idade", "idade_trab", "ocupado", "educ5",
               "ln_rend_trab"]  # fmt: skip
    pessoas = pl.read_parquet(pasta_interim / f"harm{ano}.parquet", columns=colunas)
    pessoas = pessoas.filter(pl.col("idade_trab") & pl.col("ocupado").fill_null(False)
                             & pl.col("educ5").is_not_null()
                             & pl.col("status").is_in(["estab", "migr_rec"]))  # fmt: skip
    faixa = pl.lit(None, pl.Int8)
    for i, (ini, fim) in enumerate(faixas):
        faixa = pl.when(pl.col("idade").is_between(ini, fim)).then(pl.lit(i, pl.Int8)).otherwise(faixa)
    pessoas = pessoas.with_columns(e=pl.col("educ5"), a=faixa)
    pessoas = pessoas.join(grupos, on="o", how="left")

    # ocupados (L), observações (n) e média do log do rendimento (lnw) por célula
    w, lnw = pl.col("peso"), pl.col("ln_rend_trab")
    agregados = [w.sum().alias("L"), pl.len().alias("n"),
                 ((w * lnw).sum() / w.filter(lnw.is_not_null()).sum()).alias("lnw")]  # fmt: skip
    nativos = pessoas.filter(pl.col("status") == "estab").group_by("d", "e", "a").agg(agregados)
    mig_od = pessoas.filter(pl.col("status") == "migr_rec").group_by("o", "d", "e", "a", "k")
    mig_od = mig_od.agg(agregados)
    del pessoas
    guardar_nativos.append(nativos.with_columns(ano=pl.lit(ano)))
    guardar_migrantes.append(mig_od.with_columns(ano=pl.lit(ano)))

    # ------------------------- Influxo previsto: M^_kdea = soma_o s_od (O_oeak - M_odeak)
    f = fluxos.filter(pl.col("janela") == janela_shares[ano])
    shares = f.with_columns(s=pl.col("M") / pl.col("M").sum().over("o")).select("o", "d", "s")
    saidas = mig_od.group_by("o", "e", "a", "k").agg(O=pl.col("L").sum())
    bruto = shares.join(saidas, on="o").with_columns(v=pl.col("s") * pl.col("O"))
    bruto = bruto.group_by("d", "e", "a", "k").agg(bruto=pl.col("v").sum())
    proprio = mig_od.join(shares, on=["o", "d"]).with_columns(v=pl.col("s") * pl.col("L"))
    proprio = proprio.group_by("d", "e", "a", "k").agg(proprio=pl.col("v").sum())
    previsto = bruto.join(proprio, on=["d", "e", "a", "k"], how="left")
    previsto = previsto.with_columns(Mhat=pl.col("bruto") - pl.col("proprio").fill_null(0))

    # ------------------------- Células de migrantes com os nativos e o influxo previsto
    migrantes = mig_od.group_by("d", "e", "a", "k").agg(
        L_M=pl.col("L").sum(), n_M=pl.col("n").sum(),
        lnw_M=(pl.col("lnw") * pl.col("L")).sum()
        / pl.col("L").filter(pl.col("lnw").is_not_null()).sum(),
    )  # fmt: skip
    celulas = migrantes.join(nativos.rename({"L": "L_N", "n": "n_N", "lnw": "lnw_N"}),
                             on=["d", "e", "a"])  # fmt: skip
    celulas = celulas.join(previsto.select("d", "e", "a", "k", "Mhat"), on=["d", "e", "a", "k"],
                           how="left")  # fmt: skip
    partes.append(celulas.with_columns(ano=pl.lit(ano)))

# células por par origem-destino, reaproveitadas no script 17
pl.concat(guardar_nativos).write_parquet(pasta_processed / "b7_nativos.parquet")
pl.concat(guardar_migrantes).write_parquet(pasta_processed / "b7_migrantes_od.parquet")

# ------------------------- Variáveis da regressão
celulas = pl.concat(partes)
celulas = celulas.filter((pl.col("n_M") >= min_obs_migrantes)
                         & (pl.col("n_N") >= min_obs_residentes) & (pl.col("Mhat") > 0)
                         & pl.col("lnw_M").is_not_null() & pl.col("lnw_N").is_not_null())  # fmt: skip
celulas = celulas.with_columns(
    y=pl.col("lnw_M") - pl.col("lnw_N"),  # salário relativo
    x=(pl.col("L_M") / pl.col("L_N")).log(),  # oferta relativa
    z=(pl.col("Mhat") / pl.col("L_N")).log(),  # oferta relativa prevista
)
celulas = celulas.to_pandas()
celulas["fe_de"] = celulas["d"] + "_" + celulas["e"].astype(str)
celulas["at"] = celulas["a"].astype(str) + "_" + celulas["ano"].astype(str)
print(f"Células: {len(celulas):,}; corr(x, z) = {np.corrcoef(celulas['x'], celulas['z'])[0, 1]:.3f}")

# ------------------------- Estimação: L, H e empilhado
b7 = pd.DataFrame([
    fe.estimar_substituicao(celulas, "L"),
    fe.estimar_substituicao(celulas, "H"),
    fe.estimar_substituicao(celulas, None),
])  # fmt: skip
b7.to_csv(pasta_saida / "b7_substituicao.csv", index=False)
print(f"B7:\n{b7.T.to_string()}")

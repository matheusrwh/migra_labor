# ==============================================================
# 14 - BLOCO B: SELEÇÃO (B5) E RETORNO (B6)
# --------------------------------------------------------------
# B5  Seleção dos migrantes (Chiquiar e Hanson, 2005). Em cada censo e
#     Grande Região g, estima-se ln w = x'b_g entre os estabelecidos de
#     25 a 64 anos (escolaridade, idade e seu quadrado, sexo e cor). O
#     salário previsto na origem compara emigrantes e não migrantes de
#     cada origem o:
#         Sel_o = (x médio dos emigrantes de o - x médio dos que ficam)' b_g(o)
#     Emigrantes: migrantes recentes de 25 a 64 anos que chegaram com 25 ou
#     mais. Sel_o é regredido no ECI_o, ponderado pelos emigrantes.
#
# B6  Retorno (Borjas e Bratsberg, 1996). r_od = R(12-22)_od / M(00-10)_od:
#     naturais de o que voltaram em 2012-22 vindos de d, sobre o fluxo o -> d
#     da última etapa de 2010. Regressão de r_od em ECI_o, ECI_d e D_od,
#     ponderada por M(00-10)_od, erros agrupados por origem.
#
# Entrada: harm{ano}, complexidade_micro, fluxos_od e dist_od
# Saída:   reports/bloco_b/b5_selecao.csv, b5_resumo.csv, b5_eci.csv,
#          b6_retorno.csv, b6_grupos.csv e b6_coef.csv
# ==============================================================

import numpy as np
import pandas as pd
import polars as pl

from config import pasta_interim, pasta_resultados
import ferramentas as fe

pasta_saida = pasta_resultados / "bloco_b"
pasta_saida.mkdir(parents=True, exist_ok=True)

# ------------------------- Parâmetros
min_emigrantes = 30  # observações (não ponderadas) por origem para calcular Sel_o
min_fluxo_obs = 10  # observações por corredor em 2010 para a taxa de retorno

# características usadas no salário previsto
caracteristicas = {
    "educ2": pl.col("educ5") == 2, "educ3": pl.col("educ5") == 3, "educ4": pl.col("educ5") == 4,
    "idade": pl.col("idade"), "idade2": pl.col("idade") ** 2, "mulher": pl.col("mulher"),
    "preta": pl.col("raca") == 2, "amarela": pl.col("raca") == 3, "parda": pl.col("raca") == 4,
    "indigena": pl.col("raca") == 5,
}  # fmt: skip
xs = list(caracteristicas)

cx = pl.read_parquet(pasta_interim / "complexidade_micro.parquet").select(
    "d", "eci", "grupo", "regiao"
)

# ==============================================================
# B5: SELEÇÃO
# ==============================================================
partes = []
for ano in (2010, 2022):
    colunas = ["d", "o", "peso", "status", "idade", "anos_mun", "educ5", "raca", "mulher",
               "ln_rend_trab"]  # fmt: skip
    pessoas = pl.read_parquet(pasta_interim / f"harm{ano}.parquet", columns=colunas)
    pessoas = pessoas.filter(pl.col("idade").is_between(25, 64) & pl.col("educ5").is_not_null()
                             & pl.col("raca").is_not_null())  # fmt: skip
    pessoas = pessoas.with_columns(regiao_d=pl.col("d").str.slice(0, 1).cast(pl.Int8),
                                   um=pl.lit(1), **caracteristicas)  # fmt: skip

    # ------------------------- Equação de rendimentos dos estabelecidos, por Grande Região
    estab = pessoas.filter((pl.col("status") == "estab") & pl.col("ln_rend_trab").is_not_null())
    coef_regiao = {}
    for g in range(1, 6):
        r = fe.regressao_ef(estab.filter(pl.col("regiao_d") == g), "ln_rend_trab", xs,
                            ef=["um"], cluster="d")  # fmt: skip
        coef_regiao[g] = r.b

    # ------------------------- Médias das características: quem fica e quem sai de cada origem
    w = pl.col("peso")
    medias = [((w * pl.col(x).cast(pl.Float64)).sum() / w.sum()).alias(x) for x in xs]
    educ_alta = (w * (pl.col("educ5") >= 3)).sum() / w.sum()

    ficam = pessoas.filter(pl.col("status") == "estab").group_by(o="d").agg(
        *medias, educ_alta=educ_alta
    )
    saem = pessoas.filter((pl.col("status") == "migr_rec")
                          & (pl.col("idade") - pl.col("anos_mun") >= 25))  # fmt: skip
    saem = saem.group_by("o").agg(*medias, educ_alta=educ_alta, n_emig=pl.len(),
                                  emigrantes=w.sum())  # fmt: skip
    del pessoas, estab

    sel = saem.join(ficam, on="o", suffix="_stay").join(cx, left_on="o", right_on="d")
    sel = sel.filter(pl.col("n_emig") >= min_emigrantes).to_pandas()

    # salário previsto: diferença de características vezes os coeficientes da região
    dx = sel[xs].to_numpy() - sel[[f"{x}_stay" for x in xs]].to_numpy()
    B = np.vstack([coef_regiao[g] for g in sel["regiao"]])
    sel["sel"] = (dx * B).sum(1)
    sel["sel_educ"] = sel["educ_alta"] - sel["educ_alta_stay"]
    sel["ano"] = ano
    partes.append(sel[["ano", "o", "regiao", "grupo", "eci", "emigrantes", "n_emig", "sel",
                       "sel_educ"]])  # fmt: skip

selecao = pd.concat(partes)
selecao.to_csv(pasta_saida / "b5_selecao.csv", index=False)

# ------------------------- Resumo por censo e grupo de origem
linhas = []
for (ano, grupo), t in selecao.groupby(["ano", "grupo"]):
    linhas.append({"ano": ano, "grupo": grupo, "origens": len(t),
                   "sel_medio": np.average(t["sel"], weights=t["emigrantes"]),
                   "sel_educ_medio": np.average(t["sel_educ"], weights=t["emigrantes"]),
                   "share_sel_positiva": np.average(t["sel"] > 0, weights=t["emigrantes"])})  # fmt: skip # noqa: E501
resumo = pd.DataFrame(linhas)
resumo.to_csv(pasta_saida / "b5_resumo.csv", index=False)
print(f"B5, seleção (diferença de log do salário previsto):\n{resumo.round(3).to_string(index=False)}")

# ------------------------- Seleção contra o ECI da origem, sem e com EF de Grande Região
linhas = []
for ano in (2010, 2022):
    t = selecao[selecao["ano"] == ano].copy()
    for g in range(2, 6):
        t[f"rg{g}"] = (t["regiao"] == g).astype(float)
    for y in ("sel", "sel_educ"):
        r1 = fe.mqo_ponderado(t, y, ["eci"], "emigrantes")
        r2 = fe.mqo_ponderado(t, y, ["eci"] + [f"rg{g}" for g in range(2, 6)], "emigrantes")
        for espec, r in (("sem_ef", r1), ("ef_regiao", r2)):
            linhas.append({"ano": ano, "desfecho": y, "espec": espec,
                           "coef_eci": r.loc["eci", "coef"], "ep_eci": r.loc["eci", "ep"]})
pd.DataFrame(linhas).to_csv(pasta_saida / "b5_eci.csv", index=False)

# ==============================================================
# B6: RETORNO
# ==============================================================
# ------------------------- Fluxo o -> d em 2000-10 (última etapa de 2010)
fluxos = pl.read_parquet(pasta_interim / "fluxos_od.parquet")
fluxos = fluxos.filter(pl.col("janela").is_in(["00-05", "05-10ue"]))
M = fluxos.group_by("o", "d").agg(M=pl.col("M").sum(), n_obs=pl.col("n_obs").sum())

# ------------------------- Retornados em 2022: moram em o e vieram de d
retornados = pl.read_parquet(pasta_interim / "harm2022.parquet",
                             columns=["d", "o", "peso", "idade_trab", "retornado", "anos_mun"])  # fmt: skip # noqa: E501
retornados = retornados.filter(pl.col("idade_trab") & pl.col("retornado")
                               & (pl.col("anos_mun") <= 9) & pl.col("o").is_not_null()
                               & (pl.col("o") != pl.col("d")))  # fmt: skip
# a origem do migrante é onde o retornado mora hoje (d); o destino é de onde voltou (o)
R = retornados.group_by(o_ret="d", d_ret="o").agg(R=pl.col("peso").sum())
R = R.rename({"o_ret": "o", "d_ret": "d"})

# ------------------------- Taxa de retorno por corredor
dist = pl.read_parquet(pasta_interim / "dist_od.parquet")
retorno = M.filter(pl.col("n_obs") >= min_fluxo_obs)
retorno = retorno.join(R, on=["o", "d"], how="left").with_columns(pl.col("R").fill_null(0))
retorno = retorno.with_columns(r=pl.col("R") / pl.col("M"))
retorno = retorno.join(cx.rename({"d": "o", "eci": "eci_o", "grupo": "grupo_o",
                                  "regiao": "regiao_o"}), on="o")  # fmt: skip
retorno = retorno.join(cx.select("d", eci_d="eci"), on="d")
retorno = retorno.join(dist, on=["o", "d"])
retorno = retorno.to_pandas()
retorno.to_csv(pasta_saida / "b6_retorno.csv", index=False)

# ------------------------- Taxa de retorno por grupo de origem
linhas = []
for grupo, t in retorno.groupby("grupo_o"):
    linhas.append({"grupo_o": grupo, "corredores": len(t),
                   "taxa_retorno": t["R"].sum() / t["M"].sum()})  # fmt: skip
grupos = pd.DataFrame(linhas)
grupos.to_csv(pasta_saida / "b6_grupos.csv", index=False)
print(f"B6, taxa de retorno por grupo de origem:\n{grupos.round(4).to_string(index=False)}")

# ------------------------- Retorno contra ECI_o, ECI_d e D_od, sem e com EF de região
for g in range(2, 6):
    retorno[f"rg{g}"] = (retorno["regiao_o"] == g).astype(float)
r1 = fe.mqo_ponderado(retorno, "r", ["eci_o", "eci_d", "D"], "M", cluster="o")
r2 = fe.mqo_ponderado(retorno, "r", ["eci_o", "eci_d", "D"] + [f"rg{g}" for g in range(2, 6)],
                      "M", cluster="o")  # fmt: skip
coef = pd.concat({"sem_ef": r1, "ef_regiao": r2}, names=["espec", "variavel"])
coef.to_csv(pasta_saida / "b6_coef.csv")
print(f"B6, r_od ~ ECI_o + ECI_d + D_od:\n{coef.round(4).to_string()}")

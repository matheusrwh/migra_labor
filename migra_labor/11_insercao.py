# ==============================================================
# 11 - MODELO BÁSICO: CUSTO DE INSERÇÃO DOS MIGRANTES (CENSO 2022)
# --------------------------------------------------------------
# Amostra: residentes estabelecidos e migrantes recentes (chegaram há
# menos de 10 anos de outra microrregião), de 18 a 64 anos.
#
#   eq. (2)  y_i = theta_dist Dist_i + theta_prox Prox_i + x_i'g + a_d + e_i
#            Dist/Prox: migrante de par (o, d) distante/próximo (script 04);
#            os residentes do mesmo destino são a referência. Também com
#            um único indicador de migrante (theta_mig).
#            EF de microrregião de destino; erros agrupados por destino.
#   eq. (3)  só migrantes: y_i = kappa D~_od + x_i'g + a_o + a_d + e_i
#            D~: distância em desvios-padrão (ponderados) entre os migrantes;
#            kappa é identificado por migrantes da mesma origem em destinos
#            diferentes. EF de origem e de destino; erros agrupados por origem.
#
# x_i: escolaridade, idade e seu quadrado, sexo, cor ou raça, condição no
# domicílio e situação urbana. Ponderado pelo peso amostral; desfechos
# binários como modelos lineares de probabilidade. Equivale a:
#   reghdfe y Dist Prox x [aw=peso], absorb(d) vce(cluster d)
#
# Entrada: harm2022, tf_dom2022 e dist_od
# Saída:   reports/insercao/eq2.csv e eq3.csv
# ==============================================================

import pandas as pd
import polars as pl

from config import pasta_interim, pasta_reports
import ferramentas as fe

pasta_saida = pasta_reports / "insercao"
pasta_saida.mkdir(parents=True, exist_ok=True)

# ------------------------- Controles individuais (x_i)
controles = {
    "educ2": pl.col("educ5") == 2, "educ3": pl.col("educ5") == 3, "educ4": pl.col("educ5") == 4,
    "idade2": pl.col("idade") ** 2, "preta": pl.col("raca") == 2,
    "amarela": pl.col("raca") == 3, "parda": pl.col("raca") == 4,
    "indigena": pl.col("raca") == 5, "conjuge": pl.col("cond_dom") == "conjuge",
    "filho": pl.col("cond_dom") == "filho", "outro_dom": pl.col("cond_dom") == "outro",
}  # fmt: skip
# idade, mulher e urbano já existem na base com esses nomes
nomes_controles = ["educ2", "educ3", "educ4", "idade", "idade2", "mulher", "preta", "amarela",
                   "parda", "indigena", "conjuge", "filho", "outro_dom", "urbano"]  # fmt: skip

desfechos = ["ocupado", "formal", "ln_rend", "elementar", "sobreeduc", "tf"]

# ------------------------- Pessoas do censo de 2022 (só as colunas necessárias)
colunas = ["d", "o", "id_dom", "peso", "status", "idade", "idade_trab", "educ5", "raca", "mulher",
           "cond_dom", "urbano", "ocupado", "formal", "ln_rend_trab", "gg_ocup", "cod_ocup"]  # fmt: skip
harm = pl.read_parquet(pasta_interim / "harm2022.parquet", columns=colunas)
ocupado = pl.col("ocupado").fill_null(False)

# ------------------------- Sobre-educação
# escolaridade acima da moda da ocupação entre os estabelecidos de 25 a 64 anos
ref = harm.filter((pl.col("status") == "estab") & pl.col("idade").is_between(25, 64)
                  & ocupado & pl.col("cod_ocup").is_not_null()
                  & pl.col("educ5").is_not_null())  # fmt: skip
ref = ref.group_by("cod_ocup", "educ5").agg(w=pl.col("peso").sum())
moda = ref.sort("w", descending=True).group_by("cod_ocup").agg(educ_moda=pl.col("educ5").first())

# ------------------------- Amostra: estabelecidos e migrantes recentes de 18 a 64 anos
amostra = harm.filter(pl.col("idade_trab") & pl.col("status").is_in(["estab", "migr_rec"])
                      & pl.col("educ5").is_not_null() & pl.col("raca").is_not_null())
del harm
amostra = amostra.join(pl.read_parquet(pasta_interim / "dist_od.parquet"), on=["o", "d"],
                       how="left")  # fmt: skip
amostra = amostra.join(pl.read_parquet(pasta_interim / "tf_dom2022.parquet"), on="id_dom",
                       how="left")  # fmt: skip
amostra = amostra.join(moda, on="cod_ocup", how="left")

# ------------------------- Desfechos (ausentes fora da amostra de cada um)
amostra = amostra.with_columns(
    y_ocupado=pl.when(pl.col("ocupado").is_not_null()).then(pl.col("ocupado")),
    y_formal=pl.when(ocupado & pl.col("formal").is_not_null()).then(pl.col("formal")),
    y_ln_rend=pl.when(ocupado).then(pl.col("ln_rend_trab")),
    y_elementar=pl.when(ocupado & pl.col("gg_ocup").is_not_null()).then(pl.col("gg_ocup") == 9),
    y_sobreeduc=pl.when(ocupado).then(pl.col("educ5") > pl.col("educ_moda")),
    y_tf=pl.col("tf_dom"),
)  # fmt: skip

# ------------------------- Controles e indicadores de migrante
migrante = pl.col("status") == "migr_rec"
distante = migrante & pl.col("distante").fill_null(False)
amostra = amostra.with_columns(**controles, mig=migrante, mig_dist=distante,
                               mig_prox=migrante & ~distante)  # fmt: skip
print(f"Amostra de 2022: {amostra.height:,} pessoas, "
      f"{amostra.filter(migrante).height:,} migrantes recentes")  # fmt: skip

# distância em desvios-padrão (ponderados pelo peso amostral) entre os migrantes
migrantes = amostra.filter(migrante)
w = pl.col("peso")
dp = migrantes.select(((w * pl.col("D") ** 2).sum() / w.sum()
                       - ((w * pl.col("D")).sum() / w.sum()) ** 2).sqrt()).item()  # fmt: skip
migrantes = migrantes.with_columns(D_padronizada=pl.col("D") / dp)
print(f"Desvio-padrão da distância entre os migrantes: {dp:.4f}")

# ------------------------- Estimação, desfecho por desfecho
eq2, eq3 = [], []
for y in desfechos:
    # eq. (2), todos os migrantes juntos
    r = fe.regressao_ef(amostra, f"y_{y}", ["mig"] + nomes_controles, ef=["d"], cluster="d")
    t = r.tabela()
    linha = {"desfecho": y, **{f"mig_{c}": t.loc["mig", c] for c in ("coef", "ep", "p")}}

    # eq. (2), migrantes de pares distantes e próximos
    xs = ["mig_prox", "mig_dist"]
    r = fe.regressao_ef(amostra, f"y_{y}", xs + nomes_controles, ef=["d"], cluster="d")
    t = r.tabela()
    dif, ep_dif, p_dif = r.diferenca("mig_dist", "mig_prox")
    linha.update({f"{v}_{c}": t.loc[v, c] for v in xs for c in ("coef", "ep", "p")})
    linha.update({"dist_menos_prox": dif, "dist_menos_prox_ep": ep_dif,
                  "dist_menos_prox_p": p_dif, "n": r.n, "clusters": r.G})  # fmt: skip
    eq2.append(linha)

    # eq. (3), só migrantes, com EF de origem e de destino
    r = fe.regressao_ef_multiplos(migrantes, f"y_{y}", ["D_padronizada"] + nomes_controles,
                                  ef=["d", "o"], cluster="o", tol=1e-8)  # fmt: skip
    t = r.tabela()
    eq3.append({"desfecho": y, **{f"kappa_{c}": t.loc["D_padronizada", c]
                                  for c in ("coef", "ep", "p")},
                "n": r.n, "clusters": r.G})  # fmt: skip
    print(f"{y}: eq. (2) e eq. (3) estimadas")

# ------------------------- Salva
eq2, eq3 = pd.DataFrame(eq2), pd.DataFrame(eq3)
eq2.to_csv(pasta_saida / "eq2.csv", index=False)
eq3.to_csv(pasta_saida / "eq3.csv", index=False)
print(f"\neq. (2), em relação aos residentes do mesmo destino:\n"
      f"{eq2[['desfecho', 'mig_coef', 'mig_prox_coef', 'mig_dist_coef', 'dist_menos_prox', 'dist_menos_prox_p']].round(4).to_string(index=False)}")  # noqa: E501
print(f"\neq. (3), kappa (por desvio-padrão de distância):\n"
      f"{eq3[['desfecho', 'kappa_coef', 'kappa_ep', 'kappa_p']].round(4).to_string(index=False)}")  # noqa: E501

# ==============================================================
# 13 - BLOCO B: CUSTO DE INSERÇÃO DOS MIGRANTES (B1 A B3)
# --------------------------------------------------------------
#   B1  y_i = theta_L L_i + theta_H H_i + controles + EF de destino
#       amostra: residentes estabelecidos e migrantes recentes de 18 a 64;
#       L/H: migrante recente (última etapa) de origem em O_L / O_H.
#   B2  só migrantes: y = theta ECI_o + kappa D_od + controles
#       + EF de destino + EF de Grande Região de origem
#   B3  assimilação: L e H interagidos com o tempo desde a chegada
#       (0-1, 2-4 e 5-9 anos)
#
# Estimado em cada censo, ponderado pelo peso amostral, com EF de
# microrregião de destino e erros agrupados por destino (B2 também por
# origem). Equivale a: reghdfe y L H controles [aw=peso], absorb(d)
# vce(cluster d).
#
# A amostra de cada censo é gravada para os scripts 17 (descasamento).
#
# Entrada: harm{ano}, tf_dom{ano}, complexidade_micro e dist_od
# Saída:   data/processed/amostra_bloco_b_{ano}.parquet e
#          reports/bloco_b/b1.csv, b2.csv e b3.csv
# ==============================================================

import pandas as pd
import polars as pl

from config import pasta_interim, pasta_processed, pasta_resultados
import ferramentas as fe

pasta_saida = pasta_resultados / "bloco_b"
pasta_saida.mkdir(parents=True, exist_ok=True)

# ------------------------- Controles individuais (w_i)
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

desfechos = ["ocupado", "formal", "ocup_formal_pop", "ln_rend", "elementar", "sobreeduc",
             "tf", "bf"]  # fmt: skip
faixas = {"0-1": (0, 1), "2-4": (2, 4), "5-9": (5, 9)}

# características das origens e distância de capacidades entre os pares
origens = pl.read_parquet(pasta_interim / "complexidade_micro.parquet").select(
    o="d", grupo_o="grupo", eci_o="eci", regiao_o="regiao"
)
dist = pl.read_parquet(pasta_interim / "dist_od.parquet").rename({"D": "D_od"})

b1, b2, b3 = [], [], []
for ano in (2010, 2022):
    # ------------------------- Pessoas do censo (só as colunas necessárias)
    colunas = ["d", "o", "id_dom", "peso", "status", "idade", "idade_trab", "anos_mun", "educ5",
               "raca", "mulher", "cond_dom", "urbano", "ocupado", "formal", "ln_rend_trab",
               "gg_ocup", "cod_ocup"]  # fmt: skip
    harm = pl.read_parquet(pasta_interim / f"harm{ano}.parquet", columns=colunas)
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
    amostra = amostra.join(origens, on="o", how="left")
    amostra = amostra.join(dist, on=["o", "d"], how="left")
    amostra = amostra.join(pl.read_parquet(pasta_interim / f"tf_dom{ano}.parquet"), on="id_dom",
                           how="left")  # fmt: skip
    amostra = amostra.join(moda, on="cod_ocup", how="left")

    # ------------------------- Desfechos (ausentes fora da amostra de cada um)
    amostra = amostra.with_columns(sobreeduc=pl.col("educ5") > pl.col("educ_moda"))
    amostra = amostra.with_columns(
        y_ocupado=pl.when(pl.col("ocupado").is_not_null()).then(pl.col("ocupado")),
        y_formal=pl.when(ocupado & pl.col("formal").is_not_null()).then(pl.col("formal")),
        y_ocup_formal_pop=pl.when(pl.col("ocupado").is_not_null())
        .then(ocupado & pl.col("formal").fill_null(False)),
        y_ln_rend=pl.when(ocupado).then(pl.col("ln_rend_trab")),
        y_elementar=pl.when(ocupado & pl.col("gg_ocup").is_not_null())
        .then(pl.col("gg_ocup") == 9),
        y_sobreeduc=pl.when(ocupado).then(pl.col("sobreeduc")),
        y_tf=pl.col("tf_dom"),
        y_bf=pl.col("bf_dom"),
    )  # fmt: skip

    # ------------------------- Controles e indicadores de migrante
    migrante = pl.col("status") == "migr_rec"
    amostra = amostra.with_columns(
        **controles,
        L=migrante & (pl.col("grupo_o") == "L"),
        H=migrante & (pl.col("grupo_o") == "H"),
    )
    for g in ("L", "H"):
        for f, (ini, fim) in faixas.items():
            amostra = amostra.with_columns(
                (pl.col(g) & pl.col("anos_mun").is_between(ini, fim)).alias(f"{g}_{f}")
            )

    # ------------------------- Grava a amostra (usada também no script 17)
    manter = (["d", "o", "peso", "status", "anos_mun", "ln_rend_trab", "grupo_o",
               "eci_o", "regiao_o", "D_od", "L", "H"] + nomes_controles
              + [f"y_{y}" for y in desfechos]
              + [f"{g}_{f}" for g in ("L", "H") for f in faixas])  # fmt: skip
    amostra = amostra.select(manter)
    amostra.write_parquet(pasta_processed / f"amostra_bloco_b_{ano}.parquet")
    print(f"\nCD {ano}: amostra com {amostra.height:,} pessoas")

    # só migrantes, com dummies de Grande Região de origem (como i.regiao_o no Stata)
    migrantes = amostra.filter(pl.col("status") == "migr_rec")
    migrantes = migrantes.with_columns([(pl.col("regiao_o") == r).alias(f"rg{r}")
                                        for r in range(2, 6)])  # fmt: skip
    dummies_regiao = [f"rg{r}" for r in range(2, 6)]

    for y in desfechos:
        if y == "bf" and ano == 2022:
            continue  # 2022 não identifica o Bolsa Família

        # ------------------------- B1: hiatos de L e H em relação aos estabelecidos
        r = fe.regressao_ef(amostra, f"y_{y}", ["L", "H"] + nomes_controles, ef=["d"],
                            cluster="d")  # fmt: skip
        t = r.tabela()
        dif, ep_dif, p_dif = r.diferenca("L", "H")
        b1.append({"ano": ano, "desfecho": y, "theta_L": t.loc["L", "coef"],
                   "ep_L": t.loc["L", "ep"], "theta_H": t.loc["H", "coef"],
                   "ep_H": t.loc["H", "ep"], "L_menos_H": dif, "ep_dif": ep_dif,
                   "p_dif": p_dif, "n": r.n, "clusters": r.G})  # fmt: skip

        # ------------------------- B2: só migrantes, ECI da origem e distância,
        # com EF de Grande Região de origem (complexidade dentro da mesma região)
        for cluster in ("d", "o"):
            r = fe.regressao_ef(migrantes, f"y_{y}",
                                ["eci_o", "D_od"] + dummies_regiao + nomes_controles,
                                ef=["d"], cluster=cluster)  # fmt: skip
            t = r.tabela()
            b2.append({"ano": ano, "desfecho": y, "cluster": cluster,
                       **{f"{v}_{c}": t.loc[v, c] for v in ("eci_o", "D_od")
                          for c in ("coef", "ep", "p")},
                       "n": r.n})  # fmt: skip

        # ------------------------- B3: assimilação
        xs3 = [f"{g}_{f}" for g in ("L", "H") for f in faixas]
        t = fe.regressao_ef(amostra, f"y_{y}", xs3 + nomes_controles, ef=["d"],
                            cluster="d").tabela()  # fmt: skip
        for g in ("L", "H"):
            for f in faixas:
                b3.append({"ano": ano, "desfecho": y, "grupo": g, "faixa": f,
                           "coef": t.loc[f"{g}_{f}", "coef"], "ep": t.loc[f"{g}_{f}", "ep"]})
        print(f"CD {ano}, {y}: B1, B2 e B3 estimados")
    del amostra, migrantes

# ------------------------- Salva
b1, b2, b3 = pd.DataFrame(b1), pd.DataFrame(b2), pd.DataFrame(b3)
b1.to_csv(pasta_saida / "b1.csv", index=False)
b2.to_csv(pasta_saida / "b2.csv", index=False)
b3.to_csv(pasta_saida / "b3.csv", index=False)
print(f"\nB1, hiatos de inserção:\n"
      f"{b1[['ano', 'desfecho', 'theta_L', 'theta_H', 'L_menos_H', 'p_dif']].round(4).to_string(index=False)}")  # noqa: E501

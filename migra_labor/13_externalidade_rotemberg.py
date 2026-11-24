# ==============================================================
# 13 - MODELO AUXILIAR: PESOS DE ROTEMBERG DO INSTRUMENTO DE CARD
# --------------------------------------------------------------
# Goldsmith-Pinkham, Sorkin e Swift (2020): o 2SLS exatamente
# identificado com o instrumento shift-share Z0 = A O se decompõe em
#     beta = soma_o alpha_o beta_o,
# em que alpha_o é o peso da origem o (quanto da variação identificadora
# vem do seu choque O_o) e beta_o é a estimativa só com o choque de o.
# Pesos concentrados em poucas origens dizem de onde vem a identificação.
#
# Uma decomposição por endógena, com a mesma especificação do script 12:
#   agregada  m      com Z0
#   distante  m_dist com Z0_dist (Z0_prox entre os controles)
#   próximo   m_prox com Z0_prox (Z0_dist entre os controles)
# Os alpha_o dependem só do primeiro estágio; os beta_o, do desfecho.
#
# Entrada: base_externalidade.parquet, fluxos_od, dist_od e a malha de
#          microrregiões (nomes)
# Saída:   reports/externalidade/rotemberg.csv e rotemberg_resumo.csv
# ==============================================================

import geopandas as gpd
import numpy as np
import pandas as pd
import polars as pl

from config import arquivo_microrregioes, pasta_interim, pasta_processed, pasta_reports
import ferramentas as fe

pasta_saida = pasta_reports / "externalidade"
pasta_saida.mkdir(parents=True, exist_ok=True)

# ------------------------- Especificação (a mesma do script 12)
desfechos = {
    "formalidade": "dy_formalidade_{g}",
    "ln_rend": "dy_ln_rend_{g}_aj",
    "ocupacao": "dy_ocupacao_{g}",
    "tf": "dy_tf_{g}",
}
grupos = ["todos", "educ_baixa"]
controles = ["lnP", "urb", "sup", "semfund", "agro", "ind", "svmod", "informal", "B_d",
             "W_dist", "W_prox", "Dbar"]  # fmt: skip
# endógena -> (instrumento sem LOO, exposição, outro instrumento que vira controle)
decomposicoes = {
    "m": ("Z0", "agregada", []),
    "m_dist": ("Z0_dist", "dist", ["Z0_prox"]),
    "m_prox": ("Z0_prox", "prox", ["Z0_dist"]),
}
n_maiores = 5

df = pd.read_parquet(pasta_processed / "base_externalidade.parquet")
df = df.sort_values("d").reset_index(drop=True)
regioes = df["d"].tolist()
P = df["P2010"].to_numpy()

# ------------------------- Exposições A_do = s_od / P_d e choque comum O_o
fluxos = pl.read_parquet(pasta_interim / "fluxos_od.parquet")
M = fe.matriz_od(fluxos.filter(pl.col("janela") == "12-22"), "M", regioes)
S = fe.participacoes_linha(fe.matriz_od(fluxos.filter(pl.col("janela") == "05-10"), "M",
                                        regioes))  # fmt: skip
O = M.sum(1)
pares = pl.read_parquet(pasta_interim / "dist_od.parquet")
distante = fe.matriz_od(pares.with_columns(pl.col("distante").cast(pl.Float64)), "distante",
                        regioes).astype(bool)  # fmt: skip
A = fe.matrizes_exposicao(S, distante, P)

# nomes das microrregiões de origem, para a leitura
nomes = gpd.read_file(arquivo_microrregioes, ignore_geometry=True)
nomes = nomes.drop_duplicates("codmicro").set_index("codmicro")["nomemicro"]

# ------------------------- Decomposição, endógena por endógena e desfecho por desfecho
partes = []
for x, (z0, exposicao, outros_z) in decomposicoes.items():
    for g in grupos:
        for nome, padrao in desfechos.items():
            y = padrao.format(g=g)
            pesos = fe.pesos_rotemberg(df, y, x, controles, A[exposicao], O, outros_z)

            # conferência: a soma ponderada reproduz o 2SLS exatamente identificado com Z0
            r = fe.mq2e(fe.preparar(df, y, [x], controles + outros_z, [z0]))
            assert np.isclose(pesos["beta"].iloc[0], r.b[0], rtol=1e-8), (x, y)
            assert np.isclose(pesos["alpha"].sum(), 1.0)

            partes.append(pesos.assign(variavel=x, grupo=g, desfecho=nome))
rotemberg = pd.concat(partes, ignore_index=True)
rotemberg["nome_origem"] = rotemberg["origem"].map(nomes)
rotemberg = rotemberg[["variavel", "grupo", "desfecho", "origem", "nome_origem", "alpha",
                       "beta_o", "beta"]]  # fmt: skip
rotemberg.to_csv(pasta_saida / "rotemberg.csv", index=False)

# ------------------------- Resumo: concentração dos pesos e origens de maior peso
# os alpha não dependem do desfecho: basta um (rendimento, todos os residentes)
resumo = []
for x in decomposicoes:
    r = rotemberg.query("variavel == @x and grupo == 'todos' and desfecho == 'ln_rend'")
    maiores = r.nlargest(n_maiores, "alpha")
    resumo.append({"variavel": x,
                   "soma_negativos": r.loc[r["alpha"] < 0, "alpha"].sum(),
                   "origens_efetivas_1_hhi": 1 / (r["alpha"] ** 2).sum(),
                   f"soma_{n_maiores}_maiores": maiores["alpha"].sum(),
                   **{f"origem_{i + 1}": f"{o.nome_origem} ({o.alpha:.3f})"
                      for i, o in enumerate(maiores.itertuples())}})  # fmt: skip
resumo = pd.DataFrame(resumo)
resumo.to_csv(pasta_saida / "rotemberg_resumo.csv", index=False)

with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(f"Pesos de Rotemberg (alpha), resumo:\n{resumo.round(3).to_string(index=False)}")
    for x in decomposicoes:
        r = rotemberg.query("variavel == @x and grupo == 'todos'")
        maiores = r.query("desfecho == 'ln_rend'").nlargest(n_maiores, "alpha")
        tabela = r[r["origem"].isin(maiores["origem"])].pivot_table(
            index="nome_origem", columns="desfecho", values="beta_o")
        tabela.insert(0, "alpha", maiores.set_index("nome_origem")["alpha"])
        print(f"\n{x}: beta_o das {n_maiores} origens de maior peso (todos os residentes)\n"
              f"{tabela.sort_values('alpha', ascending=False).round(3).to_string()}")

# ==============================================================
# 12 - MODELO AUXILIAR: EXTERNALIDADE DOS INFLUXOS SOBRE OS RESIDENTES
# --------------------------------------------------------------
# Diferenças longas 2010-2022 nas 558 microrregiões de destino:
#   agregada      dy_d = b m_d + x_d'g + a_uf + e_d
#   por distância dy_d = b_dist m_dist_d + b_prox m_prox_d + x_d'g + a_uf + e_d
# m: migrantes chegados em 2012-22 / população de 18 a 64 anos de 2010;
# instrumentos de Card com a mesma partição dos pares (script 07).
#
# Controles x_d: os de 2010 (script 09), as exposições W_dist e W_prox e
# a distância média do destino às demais regiões (Dbar), iguais nas duas
# especificações. Ponderação por P2010; EF de UF; erros agrupados por
# mesorregião. Para cada desfecho dos residentes: MQO, 2SLS (com
# leave-one-out), F de Sanderson-Windmeijer e, como robustez, erros AKM
# (Adão, Kolesár e Morales, 2019) com o choque comum O_o, sem leave-one-out.
#
# Entrada: base_externalidade.parquet, fluxos_od e dist_od
# Saída:   reports/externalidade/primeiro_estagio.csv, resultados.csv e
#          efeito_um_dp.csv (efeito de um desvio-padrão de cada influxo)
# ==============================================================

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats

from config import pasta_interim, pasta_processed, pasta_reports
import ferramentas as fe

pasta_saida = pasta_reports / "externalidade"
pasta_saida.mkdir(parents=True, exist_ok=True)

# ------------------------- Desfechos e controles
# variação 2010-2022 entre os residentes; o rendimento usa a versão ajustada por
# composição (script 08)
desfechos = {
    "formalidade": "dy_formalidade",
    "ln_rend": "dy_ln_rend_aj",
    "ocupacao": "dy_ocupacao",
    "tf": "dy_tf",
}
controles = ["lnP", "urb", "sup", "semfund", "agro", "ind", "svmod", "informal", "B_d",
             "W_dist", "W_prox", "Dbar"]  # fmt: skip

especificacoes = {
    "agregada": {"endog": ["m"], "z": ["Z"], "z0": ["Z0"], "exposicao": ["agregada"]},
    "por_distancia": {"endog": ["m_dist", "m_prox"], "z": ["Z_dist", "Z_prox"],
                      "z0": ["Z0_dist", "Z0_prox"], "exposicao": ["dist", "prox"]},
}  # fmt: skip

df = pd.read_parquet(pasta_processed / "base_externalidade.parquet")
df = df.sort_values("d").reset_index(drop=True)
regioes = df["d"].tolist()
P = df["P2010"].to_numpy()

# ------------------------- Exposições (para os erros AKM): A_do = s_od / P_d
fluxos = pl.read_parquet(pasta_interim / "fluxos_od.parquet")
M = fe.matriz_od(fluxos.filter(pl.col("janela") == "12-22"), "M", regioes)
S = fe.participacoes_linha(fe.matriz_od(fluxos.filter(pl.col("janela") == "05-10"), "M",
                                        regioes))  # fmt: skip
O = M.sum(1)  # choque comum: saídas totais de cada origem em 2012-22
pares = pl.read_parquet(pasta_interim / "dist_od.parquet")
distante = fe.matriz_od(pares.with_columns(pl.col("distante").cast(pl.Float64)), "distante",
                        regioes).astype(bool)  # fmt: skip
A = fe.matrizes_exposicao(S, distante, P)

# ------------------------- Estimação
linhas_fs, linhas = [], []
for nome_esp, esp in especificacoes.items():
    endog, z, z0 = esp["endog"], esp["z"], esp["z0"]

    # primeiros estágios (não dependem do desfecho)
    D = fe.preparar(df, desfechos["formalidade"], endog, controles, z)
    fs = fe.primeiros_estagios(D)
    fs.insert(0, "especificacao", nome_esp)
    linhas_fs.append(fs)

    # exposições residualizadas e conferência: o instrumento sem LOO é A @ O
    A_res = [fe.residualizar_exposicao(df, A[k], controles) for k in esp["exposicao"]]
    D0 = fe.preparar(df, desfechos["formalidade"], endog, controles, z0)
    assert np.allclose(D0.Z, np.column_stack([a @ O for a in A_res]), atol=1e-8)

    for nome, y in desfechos.items():
        # MQO e 2SLS com leave-one-out (erros agrupados por mesorregião)
        D = fe.preparar(df, y, endog, controles, z)
        r_mqo, r = fe.mqo(D), fe.mq2e(D)
        p_cluster = r.tabela()["p"]

        # 2SLS com o choque comum (sem LOO) e erros AKM
        D0 = fe.preparar(df, y, endog, controles, z0)
        r0 = fe.mq2e(D0)
        ep_akm = np.sqrt(np.diag(fe.erros_akm(A_res, O, D0, r0)))

        for j, m in enumerate(endog):
            linhas.append({"especificacao": nome_esp, "desfecho": nome, "variavel": m,
                           "mqo": r_mqo.b[j], "mqo_ep": r_mqo.ep[j],
                           "mqo_p": r_mqo.tabela()["p"][m], "coef": r.b[j], "ep": r.ep[j],
                           "p": p_cluster[m], "coef_sem_LOO": r0.b[j], "ep_AKM": ep_akm[j],
                           "p_AKM": 2 * stats.norm.sf(abs(r0.b[j] / ep_akm[j])),
                           "n": r.n})  # fmt: skip

# ------------------------- Salva
primeiro_estagio = pd.concat(linhas_fs)
primeiro_estagio.to_csv(pasta_saida / "primeiro_estagio.csv", index=False)
resultados = pd.DataFrame(linhas)
resultados.to_csv(pasta_saida / "resultados.csv", index=False)

print(f"Primeiros estágios (F de Sanderson-Windmeijer):\n"
      f"{primeiro_estagio[['especificacao', 'endogena', 'F_SW']].round(1).to_string(index=False)}")
print(f"\nMQO e 2SLS (ep agrupado por mesorregião; p de AKM):\n"
      f"{resultados[['especificacao', 'desfecho', 'variavel', 'mqo', 'coef', 'ep', 'p', 'p_AKM']].round(3).to_string(index=False)}")  # noqa: E501

# ------------------------- Efeito de um desvio-padrão de cada influxo
# dp ponderado pela população de 2010; intervalo de 95% com os erros agrupados.
# No slide: um dp do influxo de pares diferentes e o rendimento dos residentes.
dp = {m: float(np.sqrt(np.cov(df[m], aweights=df["P2010"]))) for m in ("m", "m_dist", "m_prox")}
efeito = resultados[["especificacao", "desfecho", "variavel", "coef", "ep"]].copy()
efeito["dp_influxo"] = efeito["variavel"].map(dp)
efeito["efeito"] = efeito["coef"] * efeito["dp_influxo"]
efeito["ic95_inf"] = (efeito["coef"] - 1.96 * efeito["ep"]) * efeito["dp_influxo"]
efeito["ic95_sup"] = (efeito["coef"] + 1.96 * efeito["ep"]) * efeito["dp_influxo"]
efeito.to_csv(pasta_saida / "efeito_um_dp.csv", index=False)
print(f"\nEfeito de um desvio-padrão do influxo (2SLS, IC de 95%):\n"
      f"{efeito.drop(columns=['coef', 'ep']).round(4).to_string(index=False)}")

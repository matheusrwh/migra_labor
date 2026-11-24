# ==============================================================
# 16 - DESCASAMENTO, BLOCO A: INFLUXOS DE PARES DISTANTES E PRÓXIMOS
# --------------------------------------------------------------
#   Dicotômica  dy_d = b_far m_far + b_near m_near + controles + EF de UF
#               m_far: influxo 2012-22 de pares (o, d) no terço superior da
#               distância de capacidades; instrumentos de Card com a mesma
#               partição dos pares.
#   Contínua    dy_d = b m + g mD + ...,  mD_d = soma_o X_od M_od / P_d:
#               o efeito de um migrante vindo a distância X é b + g X;
#               g < 0 seria a externalidade do descasamento.
#   Hiato       idem, com (ECI_d - ECI_o)^+ no lugar da distância.
#
# Controles: os do Bloco A, trocando W_L e W_H pela exposição da mesma
# partição e acrescentando a distância média do destino às demais regiões
# (Dbar). Ponderação por P2010, EF de UF, erros agrupados por mesorregião;
# erros AKM com o choque comum O_o e intervalos de Anderson-Rubin.
#
# Entrada: bloco_a.parquet, descasamento_d, descasamento_od e fluxos_od
# Saída:   reports/descasamento/a_primeiro_estagio.csv e a_resultados.csv
# ==============================================================

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats

from config import pasta_interim, pasta_processed, pasta_resultados
import ferramentas as fe

pasta_saida = pasta_resultados / "descasamento"
pasta_saida.mkdir(parents=True, exist_ok=True)

# ------------------------- Desfechos e controles do Bloco A
primarios = {
    "formalidade": "dy_formalidade_{g}",
    "ln_rend": "dy_ln_rend_{g}_aj",
    "ocupacao": "dy_ocupacao_{g}",
    "tf": "dy_tf_{g}",
}
grupos = ["todos", "educ_baixa"]
controles_base = ["lnP", "urb", "sup", "semfund", "agro", "ind", "svmod", "informal", "eci",
                  "B_d"]  # fmt: skip

# ------------------------- Base: Bloco A + tratamentos e instrumentos por distância
# o influxo total "m" é recalculado em descasamento_d com os mesmos fluxos
bloco_a = pd.read_parquet(pasta_processed / "bloco_a.parquet").drop(columns=["m"])
destinos = pd.read_parquet(pasta_interim / "descasamento_d.parquet")
df = bloco_a.merge(destinos, on="d").sort_values("d").reset_index(drop=True)
regioes = df["d"].tolist()
P = df["P2010"].to_numpy()[:, None]

# ------------------------- Especificações
# para cada uma: endógenas, instrumentos (com e sem leave-one-out) e controles
especificacoes = {}
for x in ("set", "ocup"):
    especificacoes[f"dicotomica_{x}"] = {
        "endog": [f"m_far_{x}", f"m_near_{x}"],
        "z": [f"Z_far_{x}", f"Z_near_{x}"],
        "z0": [f"Z0_far_{x}", f"Z0_near_{x}"],
        "controles": controles_base + [f"W_far_{x}", f"W_near_{x}", f"Dbar_{x}"],
    }
    especificacoes[f"continua_{x}"] = {
        "endog": ["m", f"mD_{x}"],
        "z": ["Z", f"ZD_{x}"],
        "z0": ["Z0", f"Z0D_{x}"],
        "controles": controles_base + ["W", f"WD_{x}", f"Dbar_{x}"],
    }
especificacoes["continua_gap"] = {
    "endog": ["m", "mG"],
    "z": ["Z", "ZG"],
    "z0": ["Z0", "Z0G"],
    "controles": controles_base + ["W", "WG"],
}
# referência: o influxo de todos os migrantes, sem distinguir a distância, com os
# mesmos controles da dicotômica setorial (só o tratamento é agregado)
especificacoes["agregada"] = {
    "endog": ["m"],
    "z": ["Z"],
    "z0": ["Z0"],
    "controles": controles_base + ["W_far_set", "W_near_set", "Dbar_set"],
}

# ------------------------- Matrizes de exposição de cada especificação (para os erros AKM)
# A_do = participação do destino d nas redes da origem o (s_od), dividida por P_d,
# restrita aos pares do instrumento correspondente
fluxos = pl.read_parquet(pasta_interim / "fluxos_od.parquet")
M = fe.matriz_od(fluxos.filter(pl.col("janela") == "12-22"), "M", regioes)
S = fe.participacoes_linha(fe.matriz_od(fluxos.filter(pl.col("janela") == "05-10"), "M",
                                        regioes))  # fmt: skip
O = M.sum(1)  # choque comum: saídas totais de cada origem em 2012-22
pares = pl.read_parquet(pasta_interim / "descasamento_od.parquet")

exposicao = {}
for x in ("set", "ocup"):
    X = fe.matriz_od(pares, f"D_{x}", regioes)
    corte = pares.filter(pl.col(f"far_{x}"))[f"D_{x}"].min()  # menor distância "distante"
    distante = X >= corte
    exposicao[f"dicotomica_{x}"] = [(S * distante).T / P, (S * ~distante).T / P]
    exposicao[f"continua_{x}"] = [S.T / P, (S * X).T / P]
G = fe.matriz_od(pares, "gap", regioes)
exposicao["continua_gap"] = [S.T / P, (S * G).T / P]
exposicao["agregada"] = [S.T / P]

# ------------------------- Estimação
linhas_fs, linhas = [], []
for nome_esp, esp in especificacoes.items():
    endog, controles = esp["endog"], esp["controles"]

    # primeiros estágios (com o desfecho de formalidade; não dependem do desfecho)
    D = fe.preparar(df, primarios["formalidade"].format(g="todos"), endog, controles, esp["z"])
    fs = fe.primeiros_estagios(D)
    fs["especificacao"] = nome_esp
    fs["cragg_donald"] = fe.cragg_donald(D)
    fs = fs.rename(columns={f"{p}_{z}": f"{p}_Z{i + 1}" for i, z in enumerate(esp["z"])
                            for p in ("coef", "ep")})  # fmt: skip
    linhas_fs.append(fs)

    for g in grupos:
        for nome, padrao in primarios.items():
            y = padrao.format(g=g)

            # MQO e 2SLS com leave-one-out (erros agrupados por mesorregião)
            D = fe.preparar(df, y, endog, controles, esp["z"])
            r_mqo, r = fe.mqo(D), fe.mq2e(D)
            p_cluster = r.tabela()["p"]
            dwh_p = fe.dwh(D)[1]  # H0: MQO consistente (os influxos são exógenos)

            # 2SLS com o choque comum e erros AKM, nas mesmas linhas
            sub = df.dropna(subset=[y, *endog, *controles, *esp["z0"]])
            D0 = fe.preparar(sub, y, endog, controles, esp["z0"])
            r0 = fe.mq2e(D0)
            A_res = [fe.residualizar_exposicao(sub, a[sub.index], controles)
                     for a in exposicao[nome_esp]]  # fmt: skip
            assert np.allclose(D0.Z, np.column_stack([a @ O for a in A_res]), atol=1e-8)
            ep_akm = np.sqrt(np.diag(fe.erros_akm(A_res, O, D0, r0)))

            # Anderson-Rubin (a função projeta a grade de duas endógenas) e teste de
            # igualdade (só na dicotômica)
            if len(endog) == 2:
                ar = fe.anderson_rubin(D, r.b, r.ep)
            else:
                ar = {f"AR_{m}": "" for m in endog}
            if nome_esp.startswith("dicotomica"):
                wald_p = r.wald(np.array([[1, -1]]))[1]
            else:
                wald_p = np.nan

            for j, m in enumerate(endog):
                linhas.append({"especificacao": nome_esp, "grupo": g, "desfecho": nome,
                               "variavel": m, "mqo": r_mqo.b[j], "mqo_ep": r_mqo.ep[j],
                               "coef": r.b[j], "ep": r.ep[j], "p": p_cluster[m],
                               "coef_sem_LOO": r0.b[j], "ep_AKM": ep_akm[j],
                               "p_AKM": 2 * stats.norm.sf(abs(r0.b[j] / ep_akm[j])),
                               "AR_95": ar[f"AR_{m}"], "wald_p": wald_p, "dwh_p": dwh_p,
                               "n": r.n})  # fmt: skip

# ------------------------- Salva
primeiro_estagio = pd.concat(linhas_fs)
primeiro_estagio.to_csv(pasta_saida / "a_primeiro_estagio.csv", index=False)
print(f"Primeiros estágios:\n"
      f"{primeiro_estagio[['especificacao', 'endogena', 'coef_Z1', 'coef_Z2', 'F_SW', 'cragg_donald']].round(3).to_string(index=False)}")  # noqa: E501

resultados = pd.DataFrame(linhas)
resultados.to_csv(pasta_saida / "a_resultados.csv", index=False)
print(f"2SLS (ep agrupado; p de AKM):\n"
      f"{resultados[['especificacao', 'grupo', 'desfecho', 'variavel', 'coef', 'ep', 'p', 'p_AKM']].round(3).to_string(index=False)}")  # noqa: E501

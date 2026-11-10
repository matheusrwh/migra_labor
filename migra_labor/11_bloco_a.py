# ==============================================================
# 11 - BLOCO A: EFEITO DOS INFLUXOS SOBRE OS RESIDENTES (A0 A A4)
# --------------------------------------------------------------
#   A0  descritivas do tratamento e do instrumento
#   A1  MQO:   dy_d = b_L m_L + b_H m_H + controles + EF de UF
#   A2  primeiros estágios (F conjunto, F de Sanderson-Windmeijer,
#       Cragg-Donald)
#   A3  forma reduzida (dy em Z_L e Z_H)
#   A4  2SLS com o instrumento de Card; Wald b_L = b_H; Durbin-Wu-Hausman
#
# Todas as regressões: uma linha por microrregião, ponderadas por P2010,
# EF de UF, erros agrupados por mesorregião. Erros AKM e intervalos de
# Anderson-Rubin ficam para os diagnósticos (12).
#
# Entrada: data/processed/bloco_a.parquet
# Saída:   reports/bloco_a/a0_descritivas.csv, a2_primeiro_estagio.csv e
#          a1_a4_resultados.csv
# ==============================================================

import numpy as np
import pandas as pd

from config import pasta_processed, pasta_resultados
import ferramentas as fe

pasta_saida = pasta_resultados / "bloco_a"
pasta_saida.mkdir(parents=True, exist_ok=True)

# ------------------------- Especificação
endogenas = ["m_L", "m_H"]
instrumentos = ["Z_L", "Z_H"]
controles = ["lnP", "urb", "sup", "semfund", "agro", "ind", "svmod", "informal", "eci", "B_d",
             "W_L", "W_H"]  # fmt: skip
# desfechos primários; o rendimento usa a versão ajustada por composição
primarios = {
    "formalidade": "dy_formalidade_{g}",
    "ln_rend": "dy_ln_rend_{g}_aj",
    "ocupacao": "dy_ocupacao_{g}",
    "tf": "dy_tf_{g}",
}
grupos = ["todos", "educ_baixa"]

df = pd.read_parquet(pasta_processed / "bloco_a.parquet")
peso = df["P2010"]


def dp_ponderado(x, w):
    m = np.average(x, weights=w)
    return float(np.sqrt(np.average((x - m) ** 2, weights=w)))


# ------------------------- A0: descritivas
linhas = []
for v in endogenas + instrumentos + ["W_L", "W_H"]:
    # variação que sobra depois dos controles e dos EF de UF
    D = fe.preparar(df, v, [], [c for c in controles if c != v])
    total = df[v].mul(peso)
    linhas.append({
        "variavel": v,
        "media": np.average(df[v], weights=peso),
        "dp": dp_ponderado(df[v], peso),
        "p10": df[v].quantile(0.1),
        "p90": df[v].quantile(0.9),
        "share_top10_destinos": total.nlargest(10).sum() / total.sum(),
        "r2_controles_ef": 1 - (D.w * D.y**2).sum()
        / (peso * (df[v] - np.average(df[v], weights=peso)) ** 2).sum(),
    })  # fmt: skip
a0 = pd.DataFrame(linhas)
a0.to_csv(pasta_saida / "a0_descritivas.csv", index=False)
print(f"A0, descritivas (ponderadas por P2010):\n{a0.round(4).to_string(index=False)}")

# ------------------------- A2: primeiros estágios
D = fe.preparar(df, primarios["formalidade"].format(g="todos"), endogenas, controles,
                instrumentos)  # fmt: skip
a2 = fe.primeiros_estagios(D)
a2["cragg_donald"] = fe.cragg_donald(D)
a2.to_csv(pasta_saida / "a2_primeiro_estagio.csv", index=False)
print(f"A2, primeiros estágios:\n{a2.round(3).to_string(index=False)}")

# ------------------------- A1, A3 e A4, para cada grupo e desfecho primário
dp_tratamento = {m: dp_ponderado(df[m], peso) for m in endogenas}
linhas = []
for g in grupos:
    for nome, padrao in primarios.items():
        y = padrao.format(g=g)
        D = fe.preparar(df, y, endogenas, controles, instrumentos)

        # A1: MQO
        a1 = fe.mqo(D)
        # A3: forma reduzida (o desfecho regredido nos instrumentos)
        a3 = fe.mqo(fe.DadosIV(D.y, D.Z, None, D.w, D.cl, D.k_absorvidos, instrumentos, []))
        # A4: 2SLS
        a4 = fe.mq2e(D)

        teste_LH = np.array([[1, -1]])  # b_L - b_H = 0
        especificacoes = [
            ("A1_MQO", a1, {"wald_LH_p": a1.wald(teste_LH)[1]}),
            ("A3_forma_reduzida", a3, {"wald_LH_p": a3.wald(teste_LH)[1]}),
            ("A4_2SLS_Card", a4, {"wald_LH_p": a4.wald(teste_LH)[1], "dwh_p": fe.dwh(D)[1]}),
        ]
        for espec, r, testes in especificacoes:
            t = r.tabela()
            for variavel in t.index:
                linhas.append({"grupo": g, "nome": nome, "desfecho": y, "spec": espec,
                               "variavel": variavel, **t.loc[variavel].to_dict(),
                               "efeito_1dp": t.loc[variavel, "coef"]
                               * dp_tratamento.get(variavel, np.nan),
                               "n": r.n, "clusters": r.G, **testes})  # fmt: skip

resultados = pd.DataFrame(linhas)
resultados.to_csv(pasta_saida / "a1_a4_resultados.csv", index=False)

# ------------------------- Tabela resumo na tela
estrelas = np.select([resultados["p"] < 0.01, resultados["p"] < 0.05, resultados["p"] < 0.1],
                     ["***", "**", "*"], "")  # fmt: skip
resultados["est"] = (resultados["coef"].map("{:.3f}".format) + " ("
                     + resultados["ep"].map("{:.3f}".format) + ")" + estrelas)  # fmt: skip
resumo = resultados.pivot_table(index=["grupo", "nome", "variavel"], columns="spec",
                                values="est", aggfunc="first")  # fmt: skip
print(f"A1, A3 e A4 (coef., ep agrupado por mesorregião):\n{resumo.to_string()}")

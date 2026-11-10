# ==============================================================
# 18 - COMPARAÇÃO DOS RESULTADOS ENTRE UNIDADES ESPACIAIS
# --------------------------------------------------------------
# Critério fixado antes da comparação: há diferença relevante quando algum
# resultado-chave muda de sinal ou de significância a 5% entre as
# unidades, na inferência principal de cada bloco (AKM em A4; erros
# agrupados em B1, B2, B5 e B6; 2SLS em B7). Mudanças só de magnitude são
# reportadas, mas não acionam a regra.
#
# As variantes de pendularidade são geradas rodando os scripts 02 a 15
# com config.pendularidade = 0.10 e 0.05.
#
# Entrada: reports/bloco_a e bloco_b (558 microrregiões) e
#          reports/variantes/{pend10,pend05}/bloco_a e bloco_b
# Saída:   reports/variantes/comparacao.csv
# ==============================================================

import numpy as np
import pandas as pd
from scipy import stats

from config import pasta_reports

variantes = {
    "micro": pasta_reports,  # versão principal
    "pend10": pasta_reports / "variantes" / "pend10",
    "pend05": pasta_reports / "variantes" / "pend05",
}
alpha = 0.05


def valor_p(coef, ep):
    """Valor-p bicaudal pela normal."""
    return float(2 * stats.norm.sf(abs(coef / ep)))


# ------------------------- Junta os resultados-chave de cada variante
linhas = []
for v, pasta in variantes.items():
    a, b = pasta / "bloco_a", pasta / "bloco_b"

    akm = pd.read_csv(a / "diag_akm_ar.csv")
    for _, r in akm.iterrows():
        linhas.append({"variante": v, "bloco": "A4 (AKM)", "resultado": f"{r.desfecho} {r.variavel}",
                       "coef": r.coef_sem_LOO, "ep": r.ep_AKM, "p": r.p_AKM})  # fmt: skip
        linhas.append({"variante": v, "bloco": "A4 (cluster, LOO)",
                       "resultado": f"{r.desfecho} {r.variavel}", "coef": r.coef_LOO,
                       "ep": r.ep_cluster, "p": valor_p(r.coef_LOO, r.ep_cluster)})  # fmt: skip

    b1 = pd.read_csv(b / "b1.csv")
    for _, r in b1.iterrows():
        linhas.append({"variante": v, "bloco": "B1 L-H", "resultado": f"{r.desfecho} {r.ano}",
                       "coef": r.L_menos_H, "ep": r.ep_dif, "p": r.p_dif})  # fmt: skip

    b2 = pd.read_csv(b / "b2.csv").query("cluster == 'd'")
    for _, r in b2.iterrows():
        for x in ("eci_o", "D_od"):
            linhas.append({"variante": v, "bloco": f"B2 {x}", "resultado": f"{r.desfecho} {r.ano}",
                           "coef": r[f"{x}_coef"], "ep": r[f"{x}_ep"], "p": r[f"{x}_p"]})  # fmt: skip

    b5 = pd.read_csv(b / "b5_eci.csv").query("espec == 'ef_regiao'")
    for _, r in b5.iterrows():
        linhas.append({"variante": v, "bloco": "B5 ECI", "resultado": f"{r.desfecho} {r.ano}",
                       "coef": r.coef_eci, "ep": r.ep_eci, "p": valor_p(r.coef_eci, r.ep_eci)})

    b6 = pd.read_csv(b / "b6_coef.csv").query("espec == 'ef_regiao'")
    b6 = b6[b6["variavel"].isin(["eci_o", "eci_d", "D"])]  # sem constante e dummies de região
    for _, r in b6.iterrows():
        linhas.append({"variante": v, "bloco": "B6", "resultado": r.variavel, "coef": r.coef,
                       "ep": r.ep, "p": valor_p(r.coef, r.ep)})  # fmt: skip

    b7 = pd.read_csv(b / "b7_substituicao.csv").set_index("grupo")
    for g in ("L", "H"):
        c, e = b7.loc[g, "2sls_x"], b7.loc[g, "2sls_x_ep"]
        linhas.append({"variante": v, "bloco": "B7 -1/sigma", "resultado": g, "coef": c, "ep": e,
                       "p": valor_p(c, e)})  # fmt: skip
    linhas.append({"variante": v, "bloco": "B7 teste L=H", "resultado": "p", "coef": np.nan,
                   "ep": np.nan, "p": b7.loc["empilhado", "2sls_p_igual"]})  # fmt: skip

df = pd.DataFrame(linhas)
df["sig"] = df["p"] < alpha
df["sinal"] = np.sign(df["coef"])

# ------------------------- Uma linha por resultado, colunas por variante
largo = df.pivot_table(index=["bloco", "resultado"], columns="variante",
                       values=["coef", "ep", "p", "sig", "sinal"], aggfunc="first")  # fmt: skip
vs = list(variantes)
muda_significancia = largo["sig"][vs].nunique(axis=1) > 1
# o sinal só conta quando a estimativa é significativa em alguma variante
muda_sinal = (largo["sinal"][vs].nunique(axis=1) > 1) & largo["sig"][vs].any(axis=1)
referencia = largo["coef"]["micro"]
maior_desvio = largo["coef"][vs].sub(referencia, axis=0).abs().max(axis=1) / largo["ep"]["micro"]

comparacao = pd.DataFrame({
    **{f"coef_{v}": largo["coef"][v] for v in vs},
    **{f"p_{v}": largo["p"][v] for v in vs},
    "muda_significancia": muda_significancia,
    "muda_sinal": muda_sinal,
    "maior_desvio_em_ep_micro": maior_desvio,
})  # fmt: skip
comparacao.to_csv(pasta_reports / "variantes" / "comparacao.csv")

# ------------------------- Resumo na tela
principal = ~comparacao.index.get_level_values("bloco").str.contains("cluster")
mudam = comparacao[principal & (comparacao["muda_significancia"] | comparacao["muda_sinal"])]
print(f"Resultados-chave: {principal.sum()}; com mudança de sinal ou significância: {len(mudam)}")
with pd.option_context("display.width", 250):
    print(mudam.round(3).to_string())

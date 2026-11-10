# ==============================================================
# 12 - BLOCO A: DIAGNÓSTICOS DO INSTRUMENTO DE CARD
# --------------------------------------------------------------
#   1. Erros AKM (Adão, Kolesár e Morales, 2019) para o 2SLS com o choque
#      comum O_o, sem leave-one-out.
#   2. Intervalos de Anderson-Rubin (1949) para b_L e b_H.
#   3. Pesos de Rotemberg (Goldsmith-Pinkham, Sorkin e Swift, 2020) por
#      origem, no modelo exatamente identificado de m_k com Z_k.
#   4. Balanceamento: características de 2010 regredidas nos instrumentos.
#   5. Regras de decisão (guia, Tabela 15): sem as origens com peso de
#      Rotemberg acima de 0,3; com as características desbalanceadas
#      como controles.
#
# Entrada: bloco_a.parquet, exposicao_od, fluxos_od e complexidade_micro
# Saída:   reports/bloco_a/diag_akm_ar.csv, diag_rotemberg.csv,
#          diag_balanceamento.csv e diag_regras.csv
# ==============================================================

import numpy as np
import pandas as pd
from scipy import stats

from config import pasta_interim, pasta_processed, pasta_resultados
import ferramentas as fe

pasta_saida = pasta_resultados / "bloco_a"

# ------------------------- Especificação (a mesma de 11_bloco_a.py)
endogenas = ["m_L", "m_H"]
instrumentos = ["Z_L", "Z_H"]
controles = ["lnP", "urb", "sup", "semfund", "agro", "ind", "svmod", "informal", "eci", "B_d",
             "W_L", "W_H"]  # fmt: skip
primarios = {"formalidade": "dy_formalidade_todos", "ln_rend": "dy_ln_rend_todos_aj",
             "ocupacao": "dy_ocupacao_todos", "tf": "dy_tf_todos"}  # fmt: skip
rotemberg_max = 0.3
balanco = {
    "y10_formalidade_todos": "formalidade 2010",
    "y10_ln_rend_todos_aj": "log rendimento 2010 (aj.)",
    "y10_ocupacao_todos": "ocupação 2010",
    "y10_tf_todos": "TF 2010",
    "y10_pobreza_todos": "pobreza 2010",
    "y10_desocupacao_todos": "desocupação 2010",
    "emig_0510": "emigração 2005-10",
    "mt": "influxo 2005-10",
}

df = pd.read_parquet(pasta_processed / "bloco_a.parquet").sort_values("d").reset_index(drop=True)
regioes = df["d"].tolist()
idx = {r: i for i, r in enumerate(regioes)}
P = df["P2010"].to_numpy()

# ------------------------- Matrizes do shift-share
# S: shares das redes de 2005-10 (origem x destino); M: fluxos de 2012-22
exposicao = pd.read_parquet(pasta_interim / "exposicao_od.parquet")
S = np.zeros((len(regioes), len(regioes)))
S[exposicao["o"].map(idx), exposicao["d"].map(idx)] = exposicao["s"]
fluxos = pd.read_parquet(pasta_interim / "fluxos_od.parquet").query("janela == '12-22'")
M = np.zeros((len(regioes), len(regioes)))
M[fluxos["o"].map(idx), fluxos["d"].map(idx)] = fluxos["M"]
O = M.sum(1)  # choque comum: saídas totais de cada origem
cx = pd.read_parquet(pasta_interim / "complexidade_micro.parquet").set_index("d")
grupo = cx.loc[regioes, "grupo"].to_numpy()

# exposição de cada destino (linhas) a cada origem (colunas): A_do = s_od / P_d
A = S.T / P[:, None]

# instrumento com o choque comum (sem leave-one-out), usado nos erros AKM
for k in ("L", "H"):
    df[f"Z0_{k}"] = A[:, grupo == k] @ O[grupo == k]
print("corr(Z, Z sem LOO): " + ", ".join(
    f"{k} {np.corrcoef(df[f'Z_{k}'], df[f'Z0_{k}'])[0, 1]:.3f}" for k in "LH"))  # fmt: skip

# exposição sem EF de UF e sem controles (FWL), uma matriz por grupo de origem
A_res = fe.residualizar_exposicao(df, A, controles)
A_res_grupo = {k: A_res * (grupo == k)[None, :] for k in ("L", "H")}

# ------------------------- 1 e 2: erros AKM e intervalos de Anderson-Rubin
linhas = []
for nome, y in primarios.items():
    D = fe.preparar(df, y, endogenas, controles, instrumentos)
    r = fe.mq2e(D)
    D0 = fe.preparar(df, y, endogenas, controles, ["Z0_L", "Z0_H"])
    r0 = fe.mq2e(D0)
    # conferência: o instrumento residualizado é A~ O
    assert np.allclose(D0.Z[:, 0], A_res_grupo["L"] @ O, atol=1e-8)
    ep_akm = np.sqrt(np.diag(fe.erros_akm([A_res_grupo["L"], A_res_grupo["H"]], O, D0, r0)))
    ar = fe.anderson_rubin(D, r.b, r.ep)
    for j, m in enumerate(endogenas):
        linhas.append({"desfecho": nome, "variavel": m, "coef_LOO": r.b[j],
                       "ep_cluster": r.ep[j], "coef_sem_LOO": r0.b[j],
                       "ep_cluster_sem_LOO": r0.ep[j], "ep_AKM": ep_akm[j],
                       "p_AKM": 2 * stats.norm.sf(abs(r0.b[j] / ep_akm[j])),
                       "AR_95": ar[f"AR_{m}"]})  # fmt: skip
akm_ar = pd.DataFrame(linhas)
akm_ar.to_csv(pasta_saida / "diag_akm_ar.csv", index=False)
print(f"Inferência (2SLS de Card):\n{akm_ar.round(3).to_string(index=False)}")

# ------------------------- 3: pesos de Rotemberg
# modelo exatamente identificado de m_k com Z_k, com o instrumento do outro grupo nos
# controles; alpha_o é a participação da origem o na estimativa
partes = []
for nome, y in primarios.items():
    for k in ("L", "H"):
        outro = "Z_H" if k == "L" else "Z_L"
        D = fe.preparar(df, y, [f"m_{k}"], controles + [outro])
        # Z do outro grupo sem EF e sem os demais controles; A_res já está ortogonal a eles
        Cx = fe.tirar_media_por_grupo(df, controles, "uf", "P2010").to_numpy(float)
        C = fe.residualizar(fe.tirar_media_por_grupo(df, [outro], "uf", "P2010").to_numpy(float),
                            Cx, D.w)  # fmt: skip
        Ak = fe.residualizar(A_res[:, grupo == k], C, D.w)
        Ok = O[grupo == k]
        x, yv, w = D.X[:, 0], D.y, D.w
        zx = Ak.T @ (w * x)  # por origem
        numerador = Ok * zx
        alpha = numerador / numerador.sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            beta_o = (Ak.T @ (w * yv)) / zx
        beta_k = (Ok * (Ak.T @ (w * yv))).sum() / numerador.sum()
        partes.append(pd.DataFrame({"grupo": k, "desfecho": y,
                                    "origem": df["d"].to_numpy()[grupo == k],
                                    "alpha": alpha, "beta_o": beta_o,
                                    "beta_2sls_k": beta_k}))  # fmt: skip
rotemberg = pd.concat(partes)
rotemberg.to_csv(pasta_saida / "diag_rotemberg.csv", index=False)

for k in ("L", "H"):
    rk = rotemberg[(rotemberg["grupo"] == k) & (rotemberg["desfecho"] == primarios["ocupacao"])]
    print(f"Rotemberg, grupo {k} (ocupação): soma dos negativos "
          f"{rk.loc[rk['alpha'] < 0, 'alpha'].sum():.3f}; 1/HHI {1 / (rk['alpha'] ** 2).sum():.1f}")
    print(rk.nlargest(5, "alpha")[["origem", "alpha", "beta_o"]].round(3).to_string(index=False))

# ------------------------- 4: balanceamento
linhas = []
for v, rotulo in balanco.items():
    D = fe.preparar(df, v, instrumentos, controles)
    r = fe.mqo(D)
    t = r.tabela()
    dp_v = np.sqrt(np.cov(df[v], aweights=df["P2010"]))
    linhas.append({"variavel": rotulo,
                   **{f"coef_{z}_dp": t.loc[z, "coef"] * df[z].std() / dp_v for z in instrumentos},
                   **{f"p_{z}": t.loc[z, "p"] for z in instrumentos},
                   "p_conjunto": r.wald(np.eye(2))[1]})  # fmt: skip
balanceamento = pd.DataFrame(linhas)
balanceamento.to_csv(pasta_saida / "diag_balanceamento.csv", index=False)
print(f"Balanceamento (dp do desfecho por dp do instrumento):\n"
      f"{balanceamento.round(3).to_string(index=False)}")

# ------------------------- 5: regras de decisão
# origens dominantes (peso de Rotemberg > 0,3) e características desbalanceadas
dominantes = rotemberg.query("alpha > @rotemberg_max")["origem"].unique().tolist()
desbalanceadas = [v for v, rotulo in balanco.items() if v != "mt"
                  and balanceamento.set_index("variavel").loc[rotulo, "p_conjunto"] < 0.05]

# instrumento sem as origens dominantes
O_loo = M.sum(1, keepdims=True) - M
manter = ~np.isin(regioes, dominantes)
for k in ("L", "H"):
    m = (grupo == k) & manter
    df[f"Zd_{k}"] = (S[m] * O_loo[m]).sum(0) / P

especificacoes = {
    "principal": (instrumentos, controles),
    f"sem origens {', '.join(dominantes)}": (["Zd_L", "Zd_H"], controles),
    f"+ controles {', '.join(desbalanceadas)}": (instrumentos, controles + desbalanceadas),
}
linhas = []
for nome, y in primarios.items():
    for espec, (z, ctrl) in especificacoes.items():
        r = fe.mq2e(fe.preparar(df, y, endogenas, ctrl, z))
        for j, m in enumerate(endogenas):
            linhas.append({"desfecho": nome, "variavel": m, "especificacao": espec,
                           "est": f"{r.b[j]:.3f} ({r.ep[j]:.3f})"})  # fmt: skip
regras = pd.DataFrame(linhas).pivot_table(index=["desfecho", "variavel"],
                                          columns="especificacao", values="est",
                                          aggfunc="first")[list(especificacoes)]  # fmt: skip
regras.to_csv(pasta_saida / "diag_regras.csv")
print(f"Regras de decisão (2SLS de Card, ep agrupado):\n{regras.to_string()}")

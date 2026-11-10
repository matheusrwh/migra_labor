# ==============================================================
# 06 - TRATAMENTOS E INSTRUMENTOS SHIFT-SHARE DO BLOCO A
# --------------------------------------------------------------
# Para cada destino d e grupo de origem k (L ou H):
#   m_k   influxo 2012-22 (última etapa) / P2010_d            (tratamento)
#   mt_k  influxo 2005-10 (data fixa) / P2005_d reconstruída  (defasado)
#   Z_k   Card: soma_o s(05-10)_od * O(12-22)_{o,-d} / P2010_d
#   Zt_k  Card defasado: soma_o s(00-05)_od * O(05-10)_{o,-d} / P2005_d
#   W_k   exposição total: soma_o w_od, w_od = s_od * P_o / P_d
#   Zexp_k, ZB_k, ZJ_k  expulsão prevista e choques separados, com
#                       versões recentradas (_rc) por permutações dos
#                       choques dentro da Grande Região
#
# Entrada: complexidade_micro.parquet, choques.parquet, fluxos_od.parquet
#          e harm2010.parquet
# Saída:   inst_d.parquet, estagio_zero.parquet, exposicao_od.parquet e
#          permutacoes.npy
# ==============================================================

import numpy as np
import polars as pl

from config import pasta_interim
import ferramentas as fe

# ------------------------- Parâmetros
n_permutacoes = 1_000
semente = 20260831

# ------------------------- Microrregiões, população, grupos e choques de origem
cx = pl.read_parquet(pasta_interim / "complexidade_micro.parquet")
choques = pl.read_parquet(pasta_interim / "choques.parquet")
cx = cx.join(choques.select("d", "B", "J"), on="d", how="left").sort("d")

regioes = cx["d"].to_list()
P = cx["P2010"].to_numpy()
regiao = cx["regiao"].to_numpy()
grupo = cx["grupo"].to_numpy()
B = cx["B"].to_numpy()
J = cx["J"].to_numpy()

# ------------------------- Matrizes de fluxos (origem nas linhas, destino nas colunas)
fluxos = pl.read_parquet(pasta_interim / "fluxos_od.parquet")
M0005 = fe.matriz_od(fluxos.filter(pl.col("janela") == "00-05"), "M", regioes)
M0510 = fe.matriz_od(fluxos.filter(pl.col("janela") == "05-10"), "M", regioes)
M1222 = fe.matriz_od(fluxos.filter(pl.col("janela") == "12-22"), "M", regioes)

# shares: cada linha (origem) soma 1
s0510 = fe.participacoes_linha(M0510)
s0005 = fe.participacoes_linha(M0005)

# ------------------------- População de 2005 reconstruída
# pessoas de 23 a 69 anos em 2010 (18 a 64 em 2005) que viviam em d em 31/07/2005
pop05 = (
    pl.scan_parquet(pasta_interim / "harm2010.parquet")
    .filter(pl.col("idade").is_between(23, 69) & pl.col("o5").is_not_null())
    .group_by(d="o5").agg(P2005=pl.col("peso").sum())
    .collect()
)  # fmt: skip
P05 = cx.select("d").join(pop05, on="d", how="left")["P2005"].to_numpy()

# ------------------------- Estágio zero: saídas de cada origem previstas por B_o e J_o
# g_o = phi1 B_o + phi2 J_o + EF de Grande Região, ponderado por P_o, erros HC1
g_obs = M1222.sum(1) / P
dummies_regiao = (regiao[:, None] == np.unique(regiao)[None, :]).astype(float)
X0 = np.column_stack([B, J, dummies_regiao])
coef0, *_ = np.linalg.lstsq(X0 * np.sqrt(P)[:, None], g_obs * np.sqrt(P), rcond=None)
e0 = g_obs - X0 @ coef0
bread0 = np.linalg.inv((X0 * P[:, None]).T @ X0)
meio0 = (X0 * (P * e0)[:, None]).T @ (X0 * (P * e0)[:, None])
n0, k0 = X0.shape
V0 = bread0 @ meio0 @ bread0 * n0 / (n0 - k0)
phi, V_phi = coef0[:2], V0[:2, :2]
F0 = phi @ np.linalg.solve(V_phi, phi) / 2
ep_phi = np.sqrt(np.diag(V_phi))
print(f"Estágio zero: B {phi[0]:.3f} ({ep_phi[0]:.3f}), J {phi[1]:.3f} ({ep_phi[1]:.3f}), "
      f"F {F0:.1f}")  # fmt: skip

# choque previsto (sem o efeito fixo de região)
g_previsto = phi[0] * B + phi[1] * J

# ------------------------- Exposição e permutações para a recentralização
w_od = s0510 * P[:, None] / P[None, :]  # origem nas linhas

# cada permutação embaralha as origens dentro da sua Grande Região
rng = np.random.default_rng(semente)
permutacoes = np.tile(np.arange(len(regiao)), (n_permutacoes, 1))
for r in np.unique(regiao):
    posicoes = np.flatnonzero(regiao == r)
    for s in range(n_permutacoes):
        permutacoes[s, posicoes] = posicoes[rng.permutation(len(posicoes))]

choques_origem = {"exp": g_previsto, "B": B, "J": J}

# saídas de cada origem, sem o próprio destino (leave-one-out)
O1222_loo = M1222.sum(1, keepdims=True) - M1222
O0510_loo = M0510.sum(1, keepdims=True) - M0510

# ------------------------- Tratamentos e instrumentos, por grupo de origem
inst = {"d": regioes, "P2010": P, "P2005": P05}
for k in ("L", "H"):
    na_k = grupo == k  # origens do grupo k
    inst[f"m_{k}"] = M1222[na_k].sum(0) / P
    inst[f"mt_{k}"] = M0510[na_k].sum(0) / P05
    inst[f"Z_{k}"] = (s0510 * O1222_loo)[na_k].sum(0) / P
    inst[f"Zt_{k}"] = (s0005 * O0510_loo)[na_k].sum(0) / P05
    inst[f"W_{k}"] = w_od[na_k].sum(0)
    for nome, x in choques_origem.items():
        z = x[na_k] @ w_od[na_k]
        # média do instrumento sob as permutações dos choques
        media_perm = (x[permutacoes][:, na_k] @ w_od[na_k]).mean(0)
        inst[f"Z{nome}_{k}"] = z
        inst[f"Z{nome}_{k}_rc"] = z - media_perm

inst = pl.DataFrame(inst)

# ------------------------- Salva
inst.write_parquet(pasta_interim / "inst_d.parquet")
estagio_zero = pl.DataFrame({"o": regioes, "regiao": regiao, "grupo": grupo, "P2010": P,
                             "g_obs": g_obs, "B": B, "J": J, "g_hat": g_previsto})  # fmt: skip
estagio_zero.write_parquet(pasta_interim / "estagio_zero.parquet")
oo, dd = np.nonzero(s0510)
exposicao = pl.DataFrame({"o": np.array(regioes)[oo], "d": np.array(regioes)[dd],
                          "grupo": grupo[oo], "s": s0510[oo, dd], "w": w_od[oo, dd]})  # fmt: skip
exposicao.write_parquet(pasta_interim / "exposicao_od.parquet")
np.save(pasta_interim / "permutacoes.npy", permutacoes)
print("Instrumentos salvos")

# ------------------------- Conferências
for k in ("L", "H"):
    importancia = (w_od[grupo == k] * P[None, :]).sum(1)
    importancia = importancia / importancia.sum()
    print(f"Grupo {k}: corr(Z, m) {inst.select(pl.corr(f'Z_{k}', f'm_{k}')).item():.3f}; "
          f"corr(Z, Z defasado) {inst.select(pl.corr(f'Z_{k}', f'Zt_{k}')).item():.3f}; "
          f"número efetivo de origens {1 / (importancia**2).sum():.1f}")  # fmt: skip
print(f"Distribuição:\n{inst.select('m_L', 'm_H', 'Z_L', 'Z_H', 'Zexp_L_rc', 'Zexp_H_rc').describe()}")  # noqa: E501

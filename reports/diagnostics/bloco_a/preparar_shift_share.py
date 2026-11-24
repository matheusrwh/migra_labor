"""Monta os arquivos do shift-share do Bloco A para a skill econometric-diagnostics.

Não altera nada do projeto: lê data/ e grava só nesta pasta.

Instrumento sem leave-one-out (o mesmo dos erros AKM em 12_bloco_a_diagnosticos.py):
  Z0_k(d) = sum_{o em k} s_od O_o / P_d = sum_{o em k} w_od g_o
  w_od = s_od P_o / P_d   (exposição; sua soma em o é W_k, que já é controle)
  g_o  = O_o / P_o        (choque: taxa de saída 2012-22 da origem)
A fatoração não muda o instrumento, os erros AKM nem os pesos de Rotemberg; com ela a
"soma das participações" é W_k, como em Borusyak, Hull e Jaravel.

Saída: exposicao_od.csv (d, o, w), choques_L.csv e choques_H.csv (o, g, meso_o).
"""

from pathlib import Path

import pandas as pd

raiz = Path(__file__).resolve().parents[3]
aqui = Path(__file__).resolve().parent

base = pd.read_parquet(raiz / "data/processed/bloco_a.parquet")
exp = pd.read_parquet(raiz / "data/interim/exposicao_od.parquet")
fluxos = pd.read_parquet(raiz / "data/interim/fluxos_od.parquet").query("janela == '12-22'")
cx = pd.read_parquet(raiz / "data/interim/complexidade_micro.parquet")[["d", "grupo", "P2010"]]

O = fluxos.groupby("o")["M"].sum()
orig = cx.rename(columns={"d": "o"}).set_index("o")
orig["O"] = O.reindex(orig.index).fillna(0.0)
orig["g"] = orig["O"] / orig["P2010"]
orig["meso_o"] = base.set_index("d")["meso"].reindex(orig.index)
assert orig["meso_o"].notna().all()

exp[["d", "o", "w"]].to_csv(aqui / "exposicao_od.csv", index=False)
for k in ("L", "H"):
    o = orig[orig["grupo"] == k].reset_index()
    o[["o", "g", "meso_o"]].to_csv(aqui / f"choques_{k}.csv", index=False)
    print(f"grupo {k}: {len(o)} origens, g médio {o['g'].mean():.4f}")
print(f"exposição: {len(exp)} pares origem-destino")

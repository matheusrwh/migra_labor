"""Compara os resultados dos Blocos A e B entre as unidades espaciais.

Critério fixado antes da comparação: há diferença relevante quando algum resultado-chave muda
de sinal ou de significância a 5% entre as unidades, na inferência principal de cada bloco
(AKM em A4; erros agrupados em B1, B2, B5 e B6; teste de igualdade e sinal em B7). Mudanças
apenas de magnitude são reportadas, mas não acionam a regra.

Entrada: reports/variantes/{micro,pend10,pend05}. Saída: reports/variantes/comparacao.csv.
"""

from pathlib import Path

from loguru import logger
import numpy as np
import pandas as pd
from scipy import stats
import typer

from migra_labor.config import REPORTS_DIR

app = typer.Typer()

VARIANTES = {"micro": "558 microrregiões", "pend10": "pendularidade 10%",
             "pend05": "pendularidade 5%"}  # fmt: skip
ALPHA = 0.05


def p_from(coef: float, ep: float, df: float | None = None) -> float:
    z = abs(coef / ep)
    return float(2 * (stats.t.sf(z, df) if df else stats.norm.sf(z)))


def collect(base: Path, v: str) -> pd.DataFrame:
    a, b = base / v / "bloco_a", base / v / "bloco_b"
    rows = []

    akm = pd.read_csv(a / "diag_akm_ar.csv")
    for _, r in akm.iterrows():
        rows.append({"bloco": "A4 (AKM)", "resultado": f"{r.desfecho} {r.variavel}",
                     "coef": r.coef_sem_LOO, "ep": r.ep_AKM, "p": r.p_AKM})  # fmt: skip
        rows.append({"bloco": "A4 (cluster, LOO)", "resultado": f"{r.desfecho} {r.variavel}",
                     "coef": r.coef_LOO, "ep": r.ep_cluster,
                     "p": p_from(r.coef_LOO, r.ep_cluster)})  # fmt: skip

    b1 = pd.read_csv(b / "b1.csv")
    for _, r in b1.iterrows():
        rows.append({"bloco": "B1 L-H", "resultado": f"{r.desfecho} {r.ano}",
                     "coef": r.L_menos_H, "ep": r.ep_dif, "p": r.p_dif})  # fmt: skip

    b2 = pd.read_csv(b / "b2.csv").query("cluster == 'd'")
    for _, r in b2.iterrows():
        for x in ("eci_o", "D_od"):
            rows.append({"bloco": f"B2 {x}", "resultado": f"{r.desfecho} {r.ano}",
                         "coef": r[f"{x}_coef"], "ep": r[f"{x}_ep"], "p": r[f"{x}_p"]})  # fmt: skip

    b5 = pd.read_csv(b / "b5_eci.csv").query("espec == 'ef_regiao'")
    for _, r in b5.iterrows():
        rows.append({"bloco": "B5 ECI", "resultado": f"{r.desfecho} {r.ano}",
                     "coef": r.coef_eci, "ep": r.ep_eci, "p": p_from(r.coef_eci, r.ep_eci)})

    b6 = pd.read_csv(b / "b6_coef.csv").query("espec == 'ef_regiao'")
    b6 = b6[b6["variavel"].isin(["eci_o", "eci_d", "D"])]  # sem constante e EF de região
    for _, r in b6.iterrows():
        rows.append({"bloco": "B6", "resultado": r.variavel, "coef": r.coef, "ep": r.ep,
                     "p": p_from(r.coef, r.ep)})  # fmt: skip

    b7 = pd.read_csv(b / "b7_substituicao.csv").set_index("grupo")
    for g in ("L", "H"):
        c, e = b7.loc[g, "2sls_x"], b7.loc[g, "2sls_x_ep"]
        rows.append({"bloco": "B7 -1/sigma", "resultado": g, "coef": c, "ep": e,
                     "p": p_from(c, e)})  # fmt: skip
    rows.append({"bloco": "B7 teste L=H", "resultado": "p", "coef": np.nan, "ep": np.nan,
                 "p": b7.loc["empilhado", "2sls_p_igual"]})  # fmt: skip
    return pd.DataFrame(rows).assign(variante=v)


@app.command()
def main(base: Path = REPORTS_DIR / "variantes"):
    df = pd.concat([collect(base, v) for v in VARIANTES])
    df["sig"] = df["p"] < ALPHA
    df["sinal"] = np.sign(df["coef"])
    wide = df.pivot_table(index=["bloco", "resultado"], columns="variante",
                          values=["coef", "ep", "p", "sig", "sinal"], aggfunc="first")  # fmt: skip
    vs = list(VARIANTES)
    muda_sig = wide["sig"][vs].nunique(axis=1) > 1
    # sinal só conta quando a estimativa é significativa em alguma variante
    muda_sinal = (wide["sinal"][vs].nunique(axis=1) > 1) & wide["sig"][vs].any(axis=1)
    ref = wide["coef"]["micro"]
    var_mag = (wide["coef"][vs].sub(ref, axis=0).abs().max(axis=1) / wide["ep"]["micro"])
    out = pd.DataFrame({
        **{f"coef_{v}": wide["coef"][v] for v in vs}, **{f"p_{v}": wide["p"][v] for v in vs},
        "muda_significancia": muda_sig, "muda_sinal": muda_sinal,
        "maior_desvio_em_ep_micro": var_mag,
    })  # fmt: skip
    out.to_csv(base / "comparacao.csv")
    principal = ~out.index.get_level_values("bloco").str.contains("cluster")
    rel = out[principal & (out["muda_significancia"] | out["muda_sinal"])]
    logger.info(f"Resultados-chave: {principal.sum()}; com mudança de sinal ou significância: "
                f"{len(rel)}")  # fmt: skip
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        logger.info(f"Mudanças:\n{rel.round(3).to_string()}")
        logger.info(f"Comparação completa:\n{out.round(3).to_string()}")


if __name__ == "__main__":
    app()

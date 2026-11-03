"""Bloco A, regressões A0 a A4 (guia, seção 6), com o instrumento de Card como principal.

    A0  descritivas do tratamento e do instrumento; R² parcial depois de controles e EF
    A1  MQO de (P4)
    A2  primeiros estágios (P6): coeficientes, F conjunto, F de Sanderson-Windmeijer, Cragg-Donald
    A3  forma reduzida
    A4  2SLS de (P4) instrumentado por (P5); Wald beta_L = beta_H; Durbin-Wu-Hausman

Todas as regressões: nível da microrregião, ponderadas por P2010, EF de UF, erros agrupados
por mesorregião. Os erros AKM e os intervalos de Anderson-Rubin ficam para os diagnósticos.

Saídas em reports/bloco_a: a0_descritivas.csv, a2_primeiro_estagio.csv e a1_a4_resultados.csv.
"""

from pathlib import Path

from loguru import logger
import numpy as np
import pandas as pd
import typer

from migra_labor.config import PROCESSED_DATA_DIR, REPORTS_DIR
from migra_labor.modeling import iv

app = typer.Typer()

ENDOG = ["m_L", "m_H"]
INSTR = ["Z_L", "Z_H"]
CONTROLES = ["lnP", "urb", "sup", "semfund", "agro", "ind", "svmod", "informal", "eci", "B_d",
             "W_L", "W_H"]  # fmt: skip
# desfechos primários (seção 1 do guia): o rendimento usa a versão ajustada por composição
PRIMARIOS = {
    "formalidade": "dy_formalidade_{g}",
    "ln_rend": "dy_ln_rend_{g}_aj",
    "ocupacao": "dy_ocupacao_{g}",
    "tf": "dy_tf_{g}",
}
GRUPOS = ["todos", "educ_baixa"]


def wstd(x: pd.Series, w: pd.Series) -> float:
    m = np.average(x, weights=w)
    return float(np.sqrt(np.average((x - m) ** 2, weights=w)))


def a0(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for v in ENDOG + INSTR + ["W_L", "W_H"]:
        D = iv.prepare(df, v, [], [c for c in CONTROLES if c != v])
        total = df[v].mul(df["P2010"])
        top10 = total.nlargest(10).sum() / total.sum()
        rows.append({
            "variavel": v, "media": np.average(df[v], weights=df["P2010"]),
            "dp": wstd(df[v], df["P2010"]), "p10": df[v].quantile(0.1), "p90": df[v].quantile(0.9),
            "share_top10_destinos": top10,
            # variação que sobra depois dos controles e dos EF de UF
            "r2_controles_ef": 1 - (D.w * D.y**2).sum()
            / (df["P2010"] * (df[v] - np.average(df[v], weights=df["P2010"])) ** 2).sum(),
        })  # fmt: skip
    out = pd.DataFrame(rows)
    corr = df[ENDOG + INSTR + ["W_L", "W_H", "B_d", "eci"]].corr().round(2)
    logger.info(f"A0, descritivas (ponderadas por P2010):\n{out.round(4).to_string(index=False)}")
    logger.info(f"A0, correlações:\n{corr.to_string()}")
    return out


def estimate(df: pd.DataFrame, y: str) -> list[dict]:
    rows = []
    sd = {m: wstd(df[m], df["P2010"]) for m in ENDOG}

    def add(spec: str, r: iv.Result, extra: dict | None = None):
        t = r.table()
        for name in t.index:
            rows.append({"desfecho": y, "spec": spec, "variavel": name, **t.loc[name].to_dict(),
                         "efeito_1dp": t.loc[name, "coef"] * sd.get(name, np.nan),
                         "n": r.n, "clusters": r.G, **(extra or {})})  # fmt: skip

    D = iv.prepare(df, y, ENDOG, CONTROLES, INSTR)
    r1 = iv.ols(D)
    add("A1_MQO", r1, {"wald_LH_p": r1.wald(np.array([[1, -1]]))[1]})
    rf = iv.ols(iv.Data(D.y, D.Z, None, D.w, D.cl, D.k_absorbed, INSTR, []))
    add("A3_forma_reduzida", rf, {"wald_LH_p": rf.wald(np.array([[1, -1]]))[1]})
    r4 = iv.tsls(D)
    add("A4_2SLS_Card", r4, {"wald_LH_p": r4.wald(np.array([[1, -1]]))[1],
                             "dwh_p": iv.dwh(D)[1]})  # fmt: skip
    return rows


@app.command()
def main(input_path: Path = PROCESSED_DATA_DIR / "bloco_a.parquet",
         output_dir: Path = REPORTS_DIR / "bloco_a"):  # fmt: skip
    df = pd.read_parquet(input_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    a0(df).to_csv(output_dir / "a0_descritivas.csv", index=False)

    D = iv.prepare(df, PRIMARIOS["formalidade"].format(g="todos"), ENDOG, CONTROLES, INSTR)
    fs = iv.first_stages(D)
    cd = iv.cragg_donald(D)
    fs["cragg_donald"] = cd
    fs.to_csv(output_dir / "a2_primeiro_estagio.csv", index=False)
    logger.info(f"A2, primeiros estágios (Cragg-Donald {cd:.1f}):\n{fs.round(3).to_string(index=False)}")

    rows = []
    for g in GRUPOS:
        for nome, pat in PRIMARIOS.items():
            for r in estimate(df, pat.format(g=g)):
                rows.append({"grupo": g, "nome": nome, **r})
    res = pd.DataFrame(rows)
    res.to_csv(output_dir / "a1_a4_resultados.csv", index=False)

    show = res.assign(
        est=lambda t: t["coef"].map("{:.3f}".format) + " (" + t["ep"].map("{:.3f}".format) + ")"
        + np.select([t["p"] < 0.01, t["p"] < 0.05, t["p"] < 0.1], ["***", "**", "*"], "")
    ).pivot_table(index=["grupo", "nome", "variavel"], columns="spec", values="est",
                  aggfunc="first")  # fmt: skip
    logger.info(f"A1, A3 e A4 (coef., ep agrupado por mesorregião):\n{show.to_string()}")
    tests = res[res["spec"] == "A4_2SLS_Card"].groupby(["grupo", "nome"])[
        ["wald_LH_p", "dwh_p"]].first()  # fmt: skip
    logger.info(f"A4, testes (valores-p): beta_L = beta_H e DWH:\n{tests.round(3).to_string()}")
    logger.success(f"Resultados salvos em {output_dir}")


if __name__ == "__main__":
    app()

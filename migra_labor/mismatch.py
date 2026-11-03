"""Medidas de descasamento origem-destino e tratamentos do Bloco A pela distância de capacidades.

A hipótese de descasamento fala da distância entre as capacidades da origem e as do destino
(Neffke e Henning, 2013), e não do nível de complexidade da origem: uma origem pouco complexa
pode ser próxima de um destino agrícola e distante de uma metrópole. Para cada par (o, d), com a
estrutura de emprego de 18 a 64 anos em 2010:
    D_set   1 - cos(omega_o, omega_d), participações por divisão CNAE (dist_od)
    D_ocup  1 - cos(omega_o, omega_d), participações por ocupação (COD de 4 dígitos)
    gap     (ECI_d - ECI_o)^+, distância de complexidade rumo a um destino mais complexo

Para cada destino d e medida X em {set, ocup}, os pares distantes são os do terço superior de
X_od entre os migrantes de 2012-22 (corte ponderado pelos fluxos, fixo para todos os destinos):
    m_far_X, m_near_X    influxos 2012-22 / P2010_d
    Z_far_X, Z_near_X    Card com leave-one-out, mesma partição dos pares
    Z0_far_X, ...        idem sem leave-one-out (choque comum O_o, para a inferência AKM)
    W_far_X, W_near_X    exposição sum_o w_od, w_od = s_od P_o / P_d
    mD_X, ZD_X, Z0D_X, WD_X   versão contínua: influxo, instrumento e exposição ponderados por X_od
    Dbar_X               distância média de d às demais regiões, ponderada pela população
e a versão contínua do hiato de complexidade (mG, ZG, Z0G, WG), além dos totais m, Z, Z0 e W.

Saídas em data/interim: descasamento_od.parquet e descasamento_d.parquet; descritivas das
medidas em reports/descasamento (medidas_correlacoes, medidas_distribuicao, medidas_distantes).
"""

from pathlib import Path

from loguru import logger
import numpy as np
import polars as pl
import typer

from migra_labor.complexity import cosine_distance, emprego
from migra_labor.config import INTERIM_DATA_DIR, REPORTS_DIR
from migra_labor.instruments import flow_matrix, shares

app = typer.Typer()

MEDIDAS = ("set", "ocup")
QUANTIL_DISTANTE = 2 / 3  # terço superior da distância entre os migrantes de 2012-22


def occupational_distance(h10: pl.LazyFrame) -> pl.DataFrame:
    E = emprego(h10, "cod_ocup", ["0000"])
    return cosine_distance(E.with_columns(w=pl.col("E") / pl.col("E").sum().over("r")))


def pair_measures(input_dir: Path) -> pl.DataFrame:
    cx = pl.read_parquet(input_dir / "complexidade_micro.parquet").select("d", "eci")
    ocup = occupational_distance(pl.scan_parquet(input_dir / "harm2010.parquet"))
    return (
        pl.read_parquet(input_dir / "dist_od.parquet").rename({"D": "D_set"})
        .join(ocup.rename({"D": "D_ocup"}), on=["o", "d"], how="left")
        .join(cx.select(o="d", eci_o="eci"), on="o")
        .join(cx.select("d", eci_d="eci"), on="d")
        .with_columns(gap=(pl.col("eci_d") - pl.col("eci_o")).clip(lower_bound=0))
    )  # fmt: skip


def pair_matrix(od: pl.DataFrame, col: str, regs: list[str]) -> np.ndarray:
    """Matriz origem x destino da medida `col` (zero na diagonal)."""
    idx = {r: i for i, r in enumerate(regs)}
    X = np.zeros((len(regs), len(regs)))
    X[[idx[o] for o in od["o"]], [idx[d] for d in od["d"]]] = od[col].to_numpy()
    return X


def weighted_quantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return float(x[o][np.searchsorted(cw, q)])


@app.command()
def main(input_dir: Path = INTERIM_DATA_DIR, output_dir: Path = INTERIM_DATA_DIR,
         report_dir: Path = REPORTS_DIR / "descasamento"):  # fmt: skip
    od = pair_measures(input_dir)
    cx = pl.read_parquet(input_dir / "complexidade_micro.parquet").sort("d")
    regs, P = cx["d"].to_list(), cx["P2010"].to_numpy()
    fl = pl.read_parquet(input_dir / "fluxos_od.parquet")
    M = flow_matrix(fl, "12-22", regs)
    s = shares(flow_matrix(fl, "05-10", regs))
    O = M.sum(1, keepdims=True)
    O_loo = O - M
    w = s * P[:, None] / P[None, :]
    pos = M > 0

    out = {"d": regs, "m": M.sum(0) / P, "Z": (s * O_loo).sum(0) / P, "Z0": (s * O).sum(0) / P,
           "W": w.sum(0)}  # fmt: skip
    cortes = {}
    for x in MEDIDAS:
        X = pair_matrix(od, f"D_{x}", regs)
        c = weighted_quantile(X[pos], M[pos], QUANTIL_DISTANTE)
        cortes[x] = c
        far = X >= c
        od = od.with_columns((pl.col(f"D_{x}") >= c).alias(f"far_{x}"))
        for k, sel in (("far", far), ("near", ~far)):
            out[f"m_{k}_{x}"] = (M * sel).sum(0) / P
            out[f"Z_{k}_{x}"] = (s * O_loo * sel).sum(0) / P
            out[f"Z0_{k}_{x}"] = (s * O * sel).sum(0) / P
            out[f"W_{k}_{x}"] = (w * sel).sum(0)
        out[f"mD_{x}"] = (M * X).sum(0) / P
        out[f"ZD_{x}"] = (s * O_loo * X).sum(0) / P
        out[f"Z0D_{x}"] = (s * O * X).sum(0) / P
        out[f"WD_{x}"] = (w * X).sum(0)
        out[f"Dbar_{x}"] = (P[:, None] * X).sum(0) / (P.sum() - P)
    G = pair_matrix(od, "gap", regs)
    out.update(mG=(M * G).sum(0) / P, ZG=(s * O_loo * G).sum(0) / P, Z0G=(s * O * G).sum(0) / P,
               WG=(w * G).sum(0))  # fmt: skip

    dest = pl.DataFrame(out)
    od.write_parquet(output_dir / "descasamento_od.parquet")
    dest.write_parquet(output_dir / "descasamento_d.parquet")
    logger.success(f"Descasamento salvo em {output_dir}")
    report_dir.mkdir(parents=True, exist_ok=True)
    checks(od, dest, fl, cx, cortes, report_dir)


def checks(od: pl.DataFrame, dest: pl.DataFrame, fl: pl.DataFrame, cx: pl.DataFrame,
           cortes: dict[str, float], report_dir: Path) -> None:  # fmt: skip
    """Correlações entre as medidas, ponderadas pelos migrantes de 2012-22, e cruzamento com L/H."""
    f = (
        fl.filter(pl.col("janela") == "12-22").select("o", "d", "M")
        .join(od, on=["o", "d"]).join(cx.select(o="d", grupo_o="grupo"), on="o")
    )  # fmt: skip
    cols = ["D_set", "D_ocup", "gap", "eci_o", "eci_d"]
    X = f.select(cols).to_numpy()
    M = f["M"].to_numpy()
    C = np.cov(X.T, aweights=M)
    sd = np.sqrt(np.diag(C))
    corr = pl.DataFrame(C / np.outer(sd, sd), schema=cols).insert_column(0, pl.Series("", cols))
    corr.write_csv(report_dir / "medidas_correlacoes.csv")
    logger.info(f"Cortes de 'distante' (quantil {QUANTIL_DISTANTE:.2f} ponderado): {cortes}")
    logger.info(f"Correlações entre pares, ponderadas pelos migrantes de 2012-22:\n{corr}")

    dist = pl.DataFrame([
        {"medida": x, **{f"p{int(100 * q)}": weighted_quantile(f[f"D_{x}"].to_numpy(), M, q)
                         for q in (0.1, 0.5, 0.9)},
         "media": float(np.average(f[f"D_{x}"].to_numpy(), weights=M)),
         "dp": float(np.sqrt(np.cov(f[f"D_{x}"].to_numpy(), aweights=M))), "corte": cortes[x]}
        for x in MEDIDAS
    ])  # fmt: skip
    dist.write_csv(report_dir / "medidas_distribuicao.csv")
    logger.info(f"Distribuição entre os migrantes de 2012-22:\n{dist}")

    share = lambda x: (pl.col("M") * pl.col(f"far_{x}")).sum() / pl.col("M").sum()  # noqa: E731
    far = pl.concat([
        f.group_by("grupo_o").agg(*[share(x).alias(x) for x in MEDIDAS]).rename({"grupo_o": "grupo"}),
        f.select(pl.lit("todos").alias("grupo"), *[share(x).alias(x) for x in MEDIDAS]),
    ]).sort("grupo")  # fmt: skip
    far.write_csv(report_dir / "medidas_distantes.csv")
    logger.info(f"Participação dos pares distantes entre os migrantes de 2012-22:\n{far}")
    r = dest.select([pl.corr(a, b).alias(f"{a}~{b}") for a, b in
                     [("m_far_set", "m_far_ocup"), ("m_far_set", "m_near_set"), ("m", "mD_set"),
                      ("Z_far_set", "m_far_set"), ("Z_near_set", "m_near_set"),
                      ("Z_far_ocup", "m_far_ocup"), ("ZD_set", "mD_set"), ("ZG", "mG")]])  # fmt: skip
    logger.info(f"Correlações entre destinos:\n{r.transpose(include_header=True)}")


if __name__ == "__main__":
    app()

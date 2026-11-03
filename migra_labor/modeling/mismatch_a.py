"""Bloco A pela lógica do descasamento: influxos de pares distantes e próximos.

    Dicotômica  Δy_d = β_far m^far_d + β_near m^near_d + x_d'δ + α_u(d) + ε_d
                m^far_d: influxo 2012-22 de pares (o, d) no terço superior da distância de
                capacidades; instrumentos de Card com a mesma partição dos pares.
    Contínua    Δy_d = β m_d + γ mD_d + x_d'δ + α_u(d) + ε_d, mD_d = Σ_o X_od M_od / P_d:
                o efeito de um migrante vindo a distância X é β + γ X; γ < 0 é o descasamento.
    Hiato       idem, com (ECI_d - ECI_o)^+ no lugar de X_od.

Controles: os do Bloco A, trocando a exposição W_L, W_H pela exposição da mesma partição
(W^far, W^near; ou W e WD) e acrescentando a distância média do destino às demais regiões
(Dbar), para comparar destinos igualmente atípicos. Ponderação por P2010, EF de UF, erros
agrupados por mesorregião; erros AKM com o choque comum O_o (sem leave-one-out) e intervalos de
Anderson-Rubin, como nos diagnósticos do Bloco A.

Saídas em reports/descasamento: a_primeiro_estagio.csv e a_resultados.csv.
"""

from pathlib import Path

from loguru import logger
import numpy as np
import pandas as pd
import polars as pl
from scipy import stats
import typer

from migra_labor.config import INTERIM_DATA_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from migra_labor.instruments import flow_matrix, shares
from migra_labor.mismatch import MEDIDAS, pair_matrix
from migra_labor.modeling import iv
from migra_labor.modeling.block_a import CONTROLES, GRUPOS, PRIMARIOS
from migra_labor.modeling.diagnostics_a import anderson_rubin, residualize_cols

app = typer.Typer()

BASE = [c for c in CONTROLES if c not in ("W_L", "W_H")]


def specs() -> dict[str, dict]:
    """Endógenas, instrumentos (com e sem LOO), controles e matrizes de exposição de cada versão."""
    out = {}
    for x in MEDIDAS:
        out[f"dicotomica_{x}"] = {
            "endog": [f"m_far_{x}", f"m_near_{x}"],
            "z": [f"Z_far_{x}", f"Z_near_{x}"], "z0": [f"Z0_far_{x}", f"Z0_near_{x}"],
            "controles": BASE + [f"W_far_{x}", f"W_near_{x}", f"Dbar_{x}"],
            "pesos": ("far", x),
        }
        out[f"continua_{x}"] = {
            "endog": ["m", f"mD_{x}"], "z": ["Z", f"ZD_{x}"], "z0": ["Z0", f"Z0D_{x}"],
            "controles": BASE + ["W", f"WD_{x}", f"Dbar_{x}"], "pesos": ("cont", x),
        }
    out["continua_gap"] = {
        "endog": ["m", "mG"], "z": ["Z", "ZG"], "z0": ["Z0", "Z0G"],
        "controles": BASE + ["W", "WG"], "pesos": ("cont", "gap"),
    }  # fmt: skip
    return out


def exposures(df: pd.DataFrame, input_dir: Path, cortes: dict[str, float]):
    """Matrizes A (destino x origem) dos dois instrumentos de cada versão e o choque O_o."""
    regs = df["d"].tolist()
    fl = pl.read_parquet(input_dir / "fluxos_od.parquet")
    M = flow_matrix(fl, "12-22", regs)
    S = shares(flow_matrix(fl, "05-10", regs))
    od = pl.read_parquet(input_dir / "descasamento_od.parquet")
    P = df["P2010"].to_numpy()[:, None]
    A = {}
    for x in (*MEDIDAS, "gap"):
        X = pair_matrix(od, "gap" if x == "gap" else f"D_{x}", regs)
        A[("cont", x)] = [S.T / P, (S * X).T / P]
        if x in cortes:
            far = X >= cortes[x]
            A[("far", x)] = [(S * far).T / P, (S * ~far).T / P]
    return A, M.sum(1)


def akm(A_res: list[np.ndarray], O: np.ndarray, D: iv.Data, r: iv.Result) -> np.ndarray:
    """V = H^-1 [sum_o O_o^2 r_o r_o'] H^-T, com r_ko = sum_d A~_k,do w_d e_d (Adão et al., 2019).

    Um mesmo choque O_o entra nos dois instrumentos quando a partição é por par, daí os termos
    fora da diagonal.
    """
    e = D.y - D.X @ r.b
    H = (D.Z * D.w[:, None]).T @ D.X
    R = np.column_stack([A.T @ (D.w * e) for A in A_res])
    meat = (R * O[:, None] ** 2).T @ R
    Hi = np.linalg.inv(H)
    return Hi @ meat @ Hi.T


def estimate(df: pd.DataFrame, y: str, esp: dict, A: list[np.ndarray], O: np.ndarray) -> list[dict]:
    endog, ctrl = esp["endog"], esp["controles"]
    D = iv.prepare(df, y, endog, ctrl, esp["z"])
    ols, r = iv.ols(D), iv.tsls(D)
    # AKM: mesmas linhas, choque comum
    sub = df.dropna(subset=[y, *endog, *ctrl, *esp["z0"]])
    D0 = iv.prepare(sub, y, endog, ctrl, esp["z0"])
    r0 = iv.tsls(D0)
    A_res = [residualize_cols(sub, a[sub.index], ctrl) for a in A]
    assert np.allclose(D0.Z, np.column_stack([a @ O for a in A_res]), atol=1e-8)
    se_akm = np.sqrt(np.diag(akm(A_res, O, D0, r0)))
    ar = anderson_rubin(D, r.b, r.se)
    rows = []
    for j, m in enumerate(endog):
        rows.append({
            "variavel": m, "mqo": ols.b[j], "mqo_ep": ols.se[j],
            "coef": r.b[j], "ep": r.se[j], "p": r.table().loc[m, "p"],
            "coef_sem_LOO": r0.b[j], "ep_AKM": se_akm[j],
            "p_AKM": 2 * stats.norm.sf(abs(r0.b[j] / se_akm[j])), "AR_95": ar[f"AR_{m}"],
            "wald_p": r.wald(np.array([[1, -1]]))[1] if esp["pesos"][0] == "far" else np.nan,
            "n": r.n,
        })  # fmt: skip
    return rows


@app.command()
def main(input_path: Path = PROCESSED_DATA_DIR / "bloco_a.parquet",
         input_dir: Path = INTERIM_DATA_DIR, output_dir: Path = REPORTS_DIR / "descasamento"):  # fmt: skip
    output_dir.mkdir(parents=True, exist_ok=True)
    dest = pd.read_parquet(input_dir / "descasamento_d.parquet")
    df = (
        pd.read_parquet(input_path).drop(columns=["m", "W"], errors="ignore")
        .merge(dest, on="d").sort_values("d").reset_index(drop=True)
    )  # fmt: skip
    od = pl.read_parquet(input_dir / "descasamento_od.parquet")
    # corte de cada medida: menor distância classificada como distante
    cortes = {x: od.filter(pl.col(f"far_{x}"))[f"D_{x}"].min() for x in MEDIDAS}
    A, O = exposures(df, input_dir, cortes)

    fs_rows, rows = [], []
    for nome_esp, esp in specs().items():
        D = iv.prepare(df, PRIMARIOS["formalidade"].format(g="todos"), esp["endog"],
                       esp["controles"], esp["z"])  # fmt: skip
        fs = iv.first_stages(D).assign(especificacao=nome_esp, cragg_donald=iv.cragg_donald(D))
        fs_rows.append(fs.rename(columns={f"{p}_{z}": f"{p}_Z{i + 1}" for i, z in
                                          enumerate(esp["z"]) for p in ("coef", "ep")}))  # fmt: skip
        for g in GRUPOS:
            for nome, pat in PRIMARIOS.items():
                for r in estimate(df, pat.format(g=g), esp, A[esp["pesos"]], O):
                    rows.append({"especificacao": nome_esp, "grupo": g, "desfecho": nome, **r})

    fs = pd.concat(fs_rows)
    fs.to_csv(output_dir / "a_primeiro_estagio.csv", index=False)
    logger.info(f"Primeiros estágios:\n{fs[['especificacao', 'endogena', 'coef_Z1', 'coef_Z2', 'F_SW', 'cragg_donald']].round(3).to_string(index=False)}")  # noqa: E501

    res = pd.DataFrame(rows)
    res.to_csv(output_dir / "a_resultados.csv", index=False)
    star = lambda p: "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""  # noqa: E731
    show = res.assign(
        est=lambda t: [f"{c:.3f} ({s:.3f}){star(p)} AKM p={pa:.2f}"
                       for c, s, p, pa in zip(t.coef, t.ep, t.p, t.p_AKM)]
    ).pivot_table(index=["especificacao", "grupo", "desfecho"], columns="variavel",
                  values="est", aggfunc="first")  # fmt: skip
    logger.info(f"2SLS (ep agrupado por mesorregião; p de AKM):\n{show.to_string()}")
    logger.success(f"Resultados salvos em {output_dir}")


if __name__ == "__main__":
    app()

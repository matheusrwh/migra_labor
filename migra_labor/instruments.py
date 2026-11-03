"""Tratamentos e instrumentos shift-share (Etapa 2 do guia, seção 5.6; eqs. P3, P5, P7, P8).

Para cada destino d e grupo de origem k em {L, H}:
    m_kd      influxo 2012-22 (última etapa) / P2010_d                          (P3)
    mt_kd     influxo 2005-10 (data fixa) / P2005_d reconstruída                (P8)
    Z_kd      Card: sum_o s^{05-10}_od * O^{12-22}_{o,-d} / P2010_d             (P5)
    W_kd      exposição total: sum_o w_od, w_od = s_od P_o / P_d               (eq. exposição)
    Zexp_kd   expulsão prevista: sum_o w_od * g_hat_o, g_hat do estágio zero    (P7)
    ZB_kd     sum_o w_od * B_o;  ZJ_kd = sum_o w_od * J_o (choques separados)
    *_rc      versões recentradas: Z - E[Z | permutações dos choques na Grande Região]
    Zt_kd     defasado (JRS): sum_o s^{00-05}_od * O^{05-10}_{o,-d} / P2005_d   (P8)

Saídas em data/interim: inst_d.parquet (uma linha por destino), estagio_zero.parquet
(uma linha por origem), exposicao_od.parquet e permutacoes.npy (S x origens, índices).
"""

from pathlib import Path

from loguru import logger
import numpy as np
import polars as pl
import typer

from migra_labor.config import INTERIM_DATA_DIR

app = typer.Typer()

S_PERMUTACOES = 1_000
SEMENTE = 20260831
GRUPOS = ("L", "H")


def flow_matrix(fl: pl.DataFrame, janela: str, regs: list[str]) -> np.ndarray:
    """Matriz origem x destino (mesma ordem de `regs`) da janela."""
    idx = {r: i for i, r in enumerate(regs)}
    f = fl.filter(pl.col("janela") == janela)
    M = np.zeros((len(regs), len(regs)))
    M[[idx[o] for o in f["o"]], [idx[d] for d in f["d"]]] = f["M"].to_numpy()
    return M


def shares(M: np.ndarray) -> np.ndarray:
    """s_od = M_od / sum_d' M_od' (linhas somam 1; origens sem saídas ficam com zero)."""
    out = M.sum(1, keepdims=True)
    return np.divide(M, out, out=np.zeros_like(M), where=out > 0)


def card(s: np.ndarray, M_shift: np.ndarray, in_k: np.ndarray, P_d: np.ndarray) -> np.ndarray:
    """Z_kd com leave-one-out: O_{o,-d} = O_o - M_od."""
    O_loo = M_shift.sum(1, keepdims=True) - M_shift
    return ((s * O_loo)[in_k].sum(0)) / P_d


def stage_zero(g: np.ndarray, B: np.ndarray, J: np.ndarray, reg: np.ndarray, P: np.ndarray):
    """g_o = phi1 B_o + phi2 J_o + alpha_g(o), ponderado por P_o, erros robustos (HC1)."""
    D = (reg[:, None] == np.unique(reg)[None, :]).astype(float)
    X = np.column_stack([B, J, D])
    sw = np.sqrt(P)
    beta, *_ = np.linalg.lstsq(X * sw[:, None], g * sw, rcond=None)
    e = g - X @ beta
    bread = np.linalg.inv((X * P[:, None]).T @ X)
    meat = (X * (P * e)[:, None]).T @ (X * (P * e)[:, None])
    n, k = X.shape
    V = bread @ meat @ bread * n / (n - k)
    phi, Vphi = beta[:2], V[:2, :2]
    F = phi @ np.linalg.solve(Vphi, phi) / 2
    return phi, np.sqrt(np.diag(Vphi)), F


def permutations(reg: np.ndarray, S: int, seed: int) -> np.ndarray:
    """S permutações dos índices das origens, cada uma dentro da Grande Região."""
    rng = np.random.default_rng(seed)
    perms = np.tile(np.arange(len(reg)), (S, 1))
    for r in np.unique(reg):
        pos = np.flatnonzero(reg == r)
        for s in range(S):
            perms[s, pos] = pos[rng.permutation(len(pos))]
    return perms


@app.command()
def main(input_dir: Path = INTERIM_DATA_DIR, output_dir: Path = INTERIM_DATA_DIR):
    cx = pl.read_parquet(input_dir / "complexidade_micro.parquet").sort("d")
    ch = pl.read_parquet(input_dir / "choques.parquet")
    cx = cx.join(ch.select("d", "B", "J"), on="d", how="left").sort("d")
    regs = cx["d"].to_list()
    P = cx["P2010"].to_numpy()
    reg = cx["regiao"].to_numpy()
    grupo = cx["grupo"].to_numpy()
    B, J = cx["B"].to_numpy(), cx["J"].to_numpy()

    fl = pl.read_parquet(input_dir / "fluxos_od.parquet")
    M0005, M0510 = flow_matrix(fl, "00-05", regs), flow_matrix(fl, "05-10", regs)
    M1222 = flow_matrix(fl, "12-22", regs)

    # população de 2005 reconstruída: 23 a 69 anos em 2010 que viviam em d em 31/07/2005
    p05 = (
        pl.scan_parquet(input_dir / "harm2010.parquet")
        .filter(pl.col("idade").is_between(23, 69) & pl.col("o5").is_not_null())
        .group_by(d="o5").agg(P2005=pl.col("peso").sum()).collect()
    )  # fmt: skip
    P05 = cx.select("d").join(p05, on="d", how="left")["P2005"].to_numpy()

    s0510, s0005 = shares(M0510), shares(M0005)
    out = {"d": regs, "P2010": P, "P2005": P05}

    # estágio zero (P7) e choque previsto g_hat (sem o efeito fixo de região)
    g_obs = M1222.sum(1) / P
    phi, se, F0 = stage_zero(g_obs, B, J, reg, P)
    g_hat = phi[0] * B + phi[1] * J
    logger.info(
        f"Estágio zero: B {phi[0]:.3f} ({se[0]:.3f}), J {phi[1]:.3f} ({se[1]:.3f}), F {F0:.1f}"
    )

    w = s0510 * P[:, None] / P[None, :]  # w_od, origem nas linhas
    perms = permutations(reg, S_PERMUTACOES, SEMENTE)
    shocks = {"exp": g_hat, "B": B, "J": J}

    for k in GRUPOS:
        in_k = grupo == k
        out[f"m_{k}"] = M1222[in_k].sum(0) / P
        out[f"mt_{k}"] = M0510[in_k].sum(0) / P05
        out[f"Z_{k}"] = card(s0510, M1222, in_k, P)
        out[f"Zt_{k}"] = card(s0005, M0510, in_k, P05)
        wk = w[in_k]
        out[f"W_{k}"] = wk.sum(0)
        for name, x in shocks.items():
            z = x[in_k] @ wk
            mu = (x[perms][:, in_k] @ wk).mean(0)  # E[Z] sob as permutações
            out[f"Z{name}_{k}"], out[f"Z{name}_{k}_rc"] = z, z - mu

    inst = pl.DataFrame(out)
    inst.write_parquet(output_dir / "inst_d.parquet")
    pl.DataFrame({"o": regs, "regiao": reg, "grupo": grupo, "P2010": P, "g_obs": g_obs,
                  "B": B, "J": J, "g_hat": g_hat}).write_parquet(output_dir / "estagio_zero.parquet")  # fmt: skip
    oo, dd = np.nonzero(s0510)
    pl.DataFrame({"o": np.array(regs)[oo], "d": np.array(regs)[dd], "grupo": grupo[oo],
                  "s": s0510[oo, dd], "w": w[oo, dd]}).write_parquet(output_dir / "exposicao_od.parquet")  # fmt: skip
    np.save(output_dir / "permutacoes.npy", perms)
    logger.success(f"Instrumentos salvos em {output_dir}")
    checks(inst, s0510, w, grupo, P)


def checks(inst: pl.DataFrame, s: np.ndarray, w: np.ndarray, grupo: np.ndarray, P: np.ndarray):
    """Checagens da seção 5.6 do guia."""
    rows = []
    for k in GRUPOS:
        c = lambda a, b: inst.select(pl.corr(f"{a}_{k}", f"{b}_{k}")).item()  # noqa: E731
        imp = (w[grupo == k] * P[None, :]).sum(1)  # importância dos choques, s_hat_o
        imp = imp / imp.sum()
        rows.append({
            "grupo": k,
            "corr_Z_m": c("Z", "m"), "corr_Zexp_m": c("Zexp", "m"),
            "corr_ZJ_m": c("ZJ", "m"), "corr_ZB_m": c("ZB", "m"),
            "corr_Zexp_rc_m": inst.select(pl.corr(f"Zexp_{k}_rc", f"m_{k}")).item(),
            "corr_Z_Zt": c("Z", "Zt"),
            "n_efetivo_choques": 1 / (imp**2).sum(),
        })  # fmt: skip
    logger.info(f"Checagens dos instrumentos:\n{pl.DataFrame(rows).transpose(include_header=True)}")
    maxs = s.max(1)
    logger.info(
        f"max_d s_od por origem: mediana {np.median(maxs):.3f}, p90 {np.quantile(maxs, 0.9):.3f}"
    )
    logger.info(
        "Distribuição:\n"
        f"{inst.select('m_L', 'm_H', 'Z_L', 'Z_H', 'Zexp_L_rc', 'Zexp_H_rc').describe()}"
    )


if __name__ == "__main__":
    app()

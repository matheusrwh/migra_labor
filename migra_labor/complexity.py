"""Complexidade produtiva das microrregiões em 2010 (Etapa 2 do guia, seção 5.2).

Constrói, a partir do emprego de 18 a 64 anos de 2010 por microrregião e atividade:
    - RCA, matriz binária M, diversidade e ubiquidade (eq. RCA do guia);
    - ECI das regiões e PCI das atividades (eq. P2), com sinal normalizado;
    - grupos de origem L (tercil inferior do ECI, ponderado pela população) e H (demais);
    - distância de capacidades D_od (complemento do cosseno entre estruturas por divisão);
    - sofisticação S_d em 2010 e 2022, com o PCI fixo em 2010;
    - variantes de robustez: grupos de 3 dígitos, só transacionáveis, ECI ocupacional (COD)
      e participação das ocupações dos grandes grupos 1 a 3.

Saídas em data/interim: complexidade_micro.parquet, pci.parquet e dist_od.parquet.
"""

from pathlib import Path

from loguru import logger
import numpy as np
import polars as pl
import typer

from migra_labor.config import INTERIM_DATA_DIR

app = typer.Typer()

# atividades mal definidas e serviços domésticos ficam fora da versão principal
ATIV_EXCLUIDAS = ["00000", "97000"]
# mínimo nacional de ocupados (ponderados) por atividade; exclui ~0,1% do emprego em 2010
MIN_EMPREGO = 10_000
# agropecuária (01-03), extrativas (05-09) e transformação (10-33)
DIV_TRANSACIONAVEIS = [f"{i:02d}" for i in (*range(1, 4), *range(5, 34))]


def emprego(lf: pl.LazyFrame, col: str, excluir: list[str] | None = None) -> pl.DataFrame:
    """E_rj: soma dos pesos dos ocupados de 18 a 64 anos por microrregião e categoria."""
    lf = lf.filter(pl.col("idade_trab") & pl.col("ocupado") & pl.col(col).is_not_null())
    if excluir:
        lf = lf.filter(~pl.col(col).is_in(excluir))
    return lf.group_by(r=pl.col("d"), j=pl.col(col)).agg(E=pl.col("peso").sum()).collect()


def complexity(E: pl.DataFrame, min_emprego: float = 0) -> tuple[pl.DataFrame, pl.DataFrame]:
    """ECI e PCI pelo autovetor do segundo maior autovalor (Hausmann et al., 2014).

    M~ = D_r^{-1} M D_j^{-1} M' é semelhante à matriz simétrica D_r^{-1/2} M D_j^{-1} M' D_r^{-1/2};
    resolve-se esta última com eigh e volta-se ao autovetor de M~ multiplicando por D_r^{-1/2}.
    """
    nac = E.group_by("j").agg(pl.col("E").sum())
    keep = nac.filter(pl.col("E") >= min_emprego)["j"]
    wide = E.filter(pl.col("j").is_in(keep.implode())).pivot(
        on="j", index="r", values="E", sort_columns=True
    ).fill_null(0).sort("r")
    regions, acts = wide["r"].to_list(), wide.columns[1:]
    X = wide.select(acts).to_numpy()

    rca = (X / X.sum(1, keepdims=True)) / (X.sum(0, keepdims=True) / X.sum())
    M = (rca >= 1).astype(float)
    rows, cols = M.sum(1) > 0, M.sum(0) > 0
    M = M[rows][:, cols]
    regions = [r for r, k in zip(regions, rows) if k]
    acts = [a for a, k in zip(acts, cols) if k]
    kr, kj = M.sum(1), M.sum(0)

    def second_vector(A: np.ndarray, k_own: np.ndarray, k_other: np.ndarray) -> np.ndarray:
        S = (A / np.sqrt(k_own)[:, None]) / k_other @ (A / np.sqrt(k_own)[:, None]).T
        vals, vecs = np.linalg.eigh(S)
        v = vecs[:, np.argsort(vals)[-2]] / np.sqrt(k_own)
        return (v - v.mean()) / v.std(ddof=1)

    eci = second_vector(M, kr, kj)
    if np.corrcoef(eci, kr)[0, 1] < 0:  # ECI cresce com a diversidade
        eci = -eci
    pci = second_vector(M.T, kj, kr)
    if np.corrcoef(pci, kj)[0, 1] > 0:  # PCI decresce com a ubiquidade
        pci = -pci

    reg = pl.DataFrame({"d": regions, "eci": eci, "diversidade": kr.astype(int)})
    act = pl.DataFrame({"ativ": acts, "pci": pci, "ubiquidade": kj.astype(int)})
    return reg, act


def weighted_terciles(df: pl.DataFrame, col: str, w: str) -> pl.Series:
    """Tercil (1 a 3) de `col` com cortes na distribuição ponderada por `w`."""
    o = df.sort(col)
    cum = o[w].cum_sum() / o[w].sum()
    terc = (cum.to_numpy() > np.array([[1 / 3], [2 / 3]])).sum(0) + 1
    return o.select("d").with_columns(tercil=pl.Series(terc, dtype=pl.Int8))


def shares_by_division(lf: pl.LazyFrame) -> pl.DataFrame:
    E = emprego(lf.with_columns(div=pl.col("ativ").str.slice(0, 2)), "div", ["00", "97"])
    return E.with_columns(w=pl.col("E") / pl.col("E").sum().over("r"))


def cosine_distance(shares: pl.DataFrame) -> pl.DataFrame:
    """D_od = 1 - cos(omega_o, omega_d), sobre participações por divisão (Jaffe, 1986)."""
    wide = shares.pivot(on="j", index="r", values="w", sort_columns=True).fill_null(0).sort("r")
    W = wide.drop("r").to_numpy()
    Wn = W / np.linalg.norm(W, axis=1, keepdims=True)
    D = 1 - Wn @ Wn.T
    regs = wide["r"].to_list()
    n = len(regs)
    return pl.DataFrame(
        {"o": np.repeat(regs, n), "d": np.tile(regs, n), "D": D.ravel().clip(0, None)}
    ).filter(pl.col("o") != pl.col("d"))


def sophistication(lf: pl.LazyFrame, pci: pl.DataFrame) -> pl.DataFrame:
    """S_d = sum_j omega_dj PCI_j, com PCI de 2010; reporta a cobertura do emprego."""
    E = emprego(lf, "ativ", ATIV_EXCLUIDAS).join(pci.rename({"ativ": "j"}), on="j", how="left")
    return E.group_by("r").agg(
        S=(pl.col("E") * pl.col("pci")).sum() / pl.col("E").filter(pl.col("pci").is_not_null()).sum(),
        cobertura_pci=pl.col("E").filter(pl.col("pci").is_not_null()).sum() / pl.col("E").sum(),
    ).rename({"r": "d"})  # fmt: skip


@app.command()
def main(input_dir: Path = INTERIM_DATA_DIR, output_dir: Path = INTERIM_DATA_DIR):
    h10 = pl.scan_parquet(input_dir / "harm2010.parquet")
    h22 = pl.scan_parquet(input_dir / "harm2022.parquet")
    w = pl.col("peso")

    # versão principal: classes CNAE-Domiciliar de 5 dígitos
    E = emprego(h10, "ativ", ATIV_EXCLUIDAS)
    eci, pci = complexity(E, MIN_EMPREGO)
    logger.info(f"ECI: {eci.height} microrregiões, {pci.height} atividades")

    # robustez: grupos de 3 dígitos, transacionáveis, ocupações (COD de 4 dígitos)
    h10g = h10.with_columns(ativ3=pl.col("ativ").str.slice(0, 3))
    eci_g3, _ = complexity(emprego(h10g, "ativ3", ["000", "970"]))
    E_trans = E.filter(pl.col("j").str.slice(0, 2).is_in(DIV_TRANSACIONAVEIS))
    eci_tr, _ = complexity(E_trans)
    eci_oc, _ = complexity(emprego(h10, "cod_ocup", ["0000"]), MIN_EMPREGO)

    base = h10.filter("idade_trab").group_by("d").agg(
        P2010=w.sum(),
        ypc_dom=(pl.col("ypc_dom") * w).sum() / w.filter(pl.col("ypc_dom").is_not_null()).sum(),
        pct_qualif=w.filter(pl.col("ocupado") & pl.col("gg_ocup").is_between(1, 3)).sum()
        / w.filter(pl.col("ocupado")).sum(),
    ).collect()  # fmt: skip

    s10 = sophistication(h10, pci).rename({"S": "S2010", "cobertura_pci": "cob_pci2010"})
    s22 = sophistication(h22, pci).rename({"S": "S2022", "cobertura_pci": "cob_pci2022"})

    micro = (
        base.join(eci, on="d", how="left")
        .join(eci_g3.select("d", eci_g3="eci"), on="d", how="left")
        .join(eci_tr.select("d", eci_trans="eci"), on="d", how="left")
        .join(eci_oc.select("d", eci_ocup="eci"), on="d", how="left")
        .join(s10, on="d", how="left")
        .join(s22, on="d", how="left")
    )
    terc = weighted_terciles(micro.filter(pl.col("eci").is_not_null()), "eci", "P2010")
    micro = micro.join(terc, on="d", how="left").with_columns(
        grupo=pl.when(pl.col("tercil") == 1).then(pl.lit("L")).otherwise(pl.lit("H")),
        regiao=pl.col("d").str.slice(0, 1).cast(pl.Int8),
    ).sort("d")

    dist = cosine_distance(shares_by_division(h10))

    micro.write_parquet(output_dir / "complexidade_micro.parquet")
    pci.write_parquet(output_dir / "pci.parquet")
    dist.write_parquet(output_dir / "dist_od.parquet")
    logger.success(f"Complexidade salva em {output_dir}")
    checks(micro, pci, E)


def checks(micro: pl.DataFrame, pci: pl.DataFrame, E: pl.DataFrame) -> None:
    """Checagens da seção 5.2: renda, estabilidade entre versões, ocupacional e grupos."""
    m = micro.filter(pl.col("eci").is_not_null())
    corr = m.select(
        eci_x_log_ypc=pl.corr("eci", pl.col("ypc_dom").log()),
        eci_x_diversidade=pl.corr("eci", "diversidade"),
        spearman_g3=pl.corr("eci", "eci_g3", method="spearman"),
        spearman_trans=pl.corr("eci", "eci_trans", method="spearman"),
        eci_x_eci_ocup=pl.corr("eci", "eci_ocup"),
        eci_x_pct_qualif=pl.corr("eci", "pct_qualif"),
        eci_x_S2010=pl.corr("eci", "S2010"),
    )
    logger.info(f"Correlações do ECI:\n{corr.transpose(include_header=True)}")

    g = m.group_by("grupo").agg(
        microrregioes=pl.len(), pop=pl.col("P2010").sum(), eci_medio=pl.col("eci").mean()
    )
    logger.info(f"Grupos de origem:\n{g.sort('grupo')}")
    r = m.group_by("regiao").agg(
        microrregioes=pl.len(),
        share_L=(pl.col("grupo") == "L").mean(),
        eci_medio=pl.col("eci").mean(),
    )
    logger.info(f"ECI por Grande Região (1=N ... 5=CO):\n{r.sort('regiao')}")

    nomes = E.group_by("j").agg(pl.col("E").sum())
    p = pci.join(nomes, left_on="ativ", right_on="j").sort("pci")
    logger.info(f"Atividades de menor e maior PCI:\n{pl.concat([p.head(5), p.tail(5)])}")
    logger.info(
        f"Cobertura do PCI no emprego de 2022: média {micro['cob_pci2022'].mean():.3f}, "
        f"mínimo {micro['cob_pci2022'].min():.3f}"
    )


if __name__ == "__main__":
    app()

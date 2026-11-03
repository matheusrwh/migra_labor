"""Bloco B, regressões B1 a B3 (guia, seção 7): custo de inserção dos migrantes.

    B1  y_idt = theta_L L_i + theta_H H_i + w_it'phi + mu_dt + e   (P9)
        amostra: residentes estabelecidos e migrantes internos recentes de 18 a 64 anos;
        L/H: migrante recente (última etapa) cuja origem está em O_L / O_H.
    B2  só migrantes: y = theta ECI_o + kappa D_od + w'phi + mu_dt + eta_g(o) + e
        (efeitos fixos de Grande Região de origem: complexidade dentro da mesma região).
    B3  assimilação: L e H interagidos com o tempo desde a chegada (0-1, 2-4, 5-9 anos).

Estimado separadamente em cada censo (equivale ao empilhamento com todos os coeficientes
específicos por censo), ponderado pelo peso amostral, EF de unidade de destino, erros agrupados
por destino (B2 também por origem). Os índices de tarefas (Mihaylov e Tijdens, 2019) ficam
para quando a tabela estiver disponível.

Saídas em reports/bloco_b: b1.csv, b2.csv e b3.csv.
"""

from pathlib import Path

from loguru import logger
import numpy as np
import pandas as pd
import polars as pl
import typer

from migra_labor.config import INTERIM_DATA_DIR, REPORTS_DIR
from migra_labor.modeling.fe import felm

app = typer.Typer()

ocup = pl.col("ocupado").fill_null(False)
# desfecho -> (variável, amostra)
DESFECHOS = {
    "ocupado": (pl.col("ocupado"), pl.col("ocupado").is_not_null()),
    "formal": (pl.col("formal"), ocup & pl.col("formal").is_not_null()),
    "ocup_formal_pop": (ocup & pl.col("formal").fill_null(False), pl.col("ocupado").is_not_null()),
    "ln_rend": (pl.col("ln_rend_trab"), ocup & pl.col("ln_rend_trab").is_not_null()),
    "elementar": (pl.col("gg_ocup") == 9, ocup & pl.col("gg_ocup").is_not_null()),
    "sobreeduc": (pl.col("sobreeduc"), ocup & pl.col("sobreeduc").is_not_null()),
    "tf": (pl.col("tf_dom"), pl.col("tf_dom").is_not_null()),
    "bf": (pl.col("bf_dom"), pl.col("bf_dom").is_not_null()),
}  # fmt: skip

CONTROLES = {
    "educ2": pl.col("educ5") == 2, "educ3": pl.col("educ5") == 3, "educ4": pl.col("educ5") == 4,
    "idade": pl.col("idade"), "idade2": pl.col("idade") ** 2, "mulher": pl.col("mulher"),
    "preta": pl.col("raca") == 2, "amarela": pl.col("raca") == 3, "parda": pl.col("raca") == 4,
    "indigena": pl.col("raca") == 5, "conjuge": pl.col("cond_dom") == "conjuge",
    "filho": pl.col("cond_dom") == "filho", "outro_dom": pl.col("cond_dom") == "outro",
    "urbano": pl.col("urbano"),
}  # fmt: skip
FAIXAS = {"0-1": (0, 1), "2-4": (2, 4), "5-9": (5, 9)}


def sample(ano: int, input_dir: Path) -> pl.LazyFrame:
    h = pl.scan_parquet(input_dir / f"harm{ano}.parquet")
    cx = pl.read_parquet(input_dir / "complexidade_micro.parquet").select(
        o="d", grupo_o="grupo", eci_o="eci", regiao_o="regiao"
    )
    dist = pl.scan_parquet(input_dir / "dist_od.parquet").rename({"D": "D_od"})
    tf = pl.scan_parquet(input_dir / f"tf_dom{ano}.parquet")
    # sobre-educação: escolaridade acima da moda da ocupação entre estabelecidos de 25 a 64
    moda = (
        h.filter((pl.col("status") == "estab") & pl.col("idade").is_between(25, 64) & ocup
                 & pl.col("cod_ocup").is_not_null() & pl.col("educ5").is_not_null())
        .group_by("cod_ocup", "educ5").agg(w=pl.col("peso").sum())
        .sort("w", descending=True).group_by("cod_ocup").agg(educ_moda=pl.col("educ5").first())
    )  # fmt: skip
    mig = pl.col("status") == "migr_rec"
    return (
        h.filter(pl.col("idade_trab") & pl.col("status").is_in(["estab", "migr_rec"])
                 & pl.col("educ5").is_not_null() & pl.col("raca").is_not_null())
        .join(cx.lazy(), on="o", how="left")
        .join(dist, on=["o", "d"], how="left")
        .join(tf, on="id_dom", how="left")
        .join(moda, on="cod_ocup", how="left")
        .with_columns(
            sobreeduc=pl.col("educ5") > pl.col("educ_moda"),
            L=mig & (pl.col("grupo_o") == "L"), H=mig & (pl.col("grupo_o") == "H"),
            dt=pl.col("d"), **CONTROLES,
            **{f"{g}_{f}": mig & (pl.col("grupo_o") == g) & pl.col("anos_mun").is_between(*lim)
               for g in "LH" for f, lim in FAIXAS.items()},
        )
    )  # fmt: skip


def run(lf: pl.LazyFrame, y: str, xs: list[str], fe=("dt",), cluster="d"):
    yexpr, amostra = DESFECHOS[y]
    sub = lf.filter(amostra.fill_null(False)).with_columns(_y=yexpr.cast(pl.Float64))
    return felm(sub, "_y", xs, list(fe), cluster)


@app.command()
def main(input_dir: Path = INTERIM_DATA_DIR, output_dir: Path = REPORTS_DIR / "bloco_b"):
    output_dir.mkdir(parents=True, exist_ok=True)
    ctrl = list(CONTROLES)
    b1, b2, b3 = [], [], []
    for ano in (2010, 2022):
        # materializa a amostra uma vez; as dezenas de regressões leem só as colunas que usam
        tmp = output_dir / f"_amostra{ano}.parquet"
        sample(ano, input_dir).sink_parquet(tmp)
        lf = pl.scan_parquet(tmp)
        for y in DESFECHOS:
            if y == "bf" and ano == 2022:
                continue
            r = run(lf, y, ["L", "H"] + ctrl)
            t = r.table()
            d, se_d, p_d = r.diff("L", "H")
            b1.append({"ano": ano, "desfecho": y, "theta_L": t.loc["L", "coef"],
                       "ep_L": t.loc["L", "ep"], "theta_H": t.loc["H", "coef"],
                       "ep_H": t.loc["H", "ep"], "L_menos_H": d, "ep_dif": se_d, "p_dif": p_d,
                       "n": r.n, "clusters": r.G})  # fmt: skip

            # B2: só migrantes, complexidade e distância da origem dentro da Grande Região
            mig = lf.filter(pl.col("status") == "migr_rec").with_columns(
                **{f"rg{g}": pl.col("regiao_o") == g for g in range(2, 6)}
            )
            xs2 = ["eci_o", "D_od"] + [f"rg{g}" for g in range(2, 6)] + ctrl
            for cl in ("d", "o"):
                r2 = run(mig, y, xs2, cluster=cl)
                t2 = r2.table()
                b2.append({"ano": ano, "desfecho": y, "cluster": cl,
                           **{f"{v}_{s}": t2.loc[v, c] for v in ("eci_o", "D_od")
                              for s, c in (("coef", "coef"), ("ep", "ep"), ("p", "p"))},
                           "n": r2.n})  # fmt: skip

            # B3: assimilação
            xs3 = [f"{g}_{f}" for g in "LH" for f in FAIXAS] + ctrl
            t3 = run(lf, y, xs3).table()
            for g in "LH":
                for f in FAIXAS:
                    b3.append({"ano": ano, "desfecho": y, "grupo": g, "faixa": f,
                               "coef": t3.loc[f"{g}_{f}", "coef"],
                               "ep": t3.loc[f"{g}_{f}", "ep"]})  # fmt: skip
        tmp.unlink()
        logger.info(f"CD {ano}: Bloco B estimado")

    b1, b2, b3 = pd.DataFrame(b1), pd.DataFrame(b2), pd.DataFrame(b3)
    b1.to_csv(output_dir / "b1.csv", index=False)
    b2.to_csv(output_dir / "b2.csv", index=False)
    b3.to_csv(output_dir / "b3.csv", index=False)

    fmt = lambda c, s: f"{c:.3f} ({s:.3f})"  # noqa: E731
    show = b1.assign(L=[fmt(a, b) for a, b in zip(b1.theta_L, b1.ep_L)],
                     H=[fmt(a, b) for a, b in zip(b1.theta_H, b1.ep_H)],
                     L_H=[fmt(a, b) + f" p={p:.3f}" for a, b, p in zip(b1.L_menos_H, b1.ep_dif, b1.p_dif)])  # fmt: skip # noqa: E501
    logger.info(f"B1, hiatos de inserção:\n{show[['ano', 'desfecho', 'L', 'H', 'L_H', 'n']].to_string(index=False)}")  # noqa: E501
    logger.info(f"B2, só migrantes (EF de região de origem):\n{b2.round(4).to_string(index=False)}")
    piv = b3.assign(est=[fmt(a, b) for a, b in zip(b3.coef, b3.ep)]).pivot_table(
        index=["ano", "desfecho"], columns=["grupo", "faixa"], values="est", aggfunc="first")
    logger.info(f"B3, assimilação:\n{piv.to_string()}")
    logger.success(f"Resultados salvos em {output_dir}")


if __name__ == "__main__":
    app()

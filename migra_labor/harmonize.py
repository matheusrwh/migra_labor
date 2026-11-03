"""Harmonização das bases individuais de 2010 e 2022 (Etapa 1 do guia, Tabela 4).

Lê as bases de data/interim geradas por dataset.py, constrói as variáveis derivadas com os
mesmos nomes e definições nos dois censos e grava harm{ano}.parquet, além da correspondência
município -> microrregião -> unidade espacial usada para destinos e origens (xw_mun.parquet).

Unidade espacial (DECISÃO): as 558 microrregiões. Como robustez, as microrregiões integradas por
deslocamento casa-trabalho podem ser agregadas (opção --pendularidade): duas microrregiões se
juntam quando ao menos essa fração dos ocupados de 18 a 64 anos de uma trabalha na outra (CD 2010,
V0660 = 3 e V6604), por fecho transitivo. A unidade agregada recebe o código da sua microrregião
mais populosa, de modo que UF e Grande Região continuam lidas do código. Com 10% e 5% os
resultados dos Blocos A e B não mudam de forma relevante (reports/variantes/comparacao.csv).

Decisões que se afastam do texto do guia estão marcadas com "DECISÃO" e devem ir ao diário.
"""

from pathlib import Path

from loguru import logger
import pandas as pd
import polars as pl
import typer

from migra_labor.config import INTERIM_DATA_DIR, RAW_DATA_DIR

app = typer.Typer()

# None mantém as 558 microrregiões (principal); 0,10 gera 537 unidades e 0,05, 502 (robustez)
PENDULARIDADE_MIN: float | None = None

UF_SIGLA = {
    "11": "RO", "12": "AC", "13": "AM", "14": "RR", "15": "PA", "16": "AP", "17": "TO",
    "21": "MA", "22": "PI", "23": "CE", "24": "RN", "25": "PB", "26": "PE", "27": "AL",
    "28": "SE", "29": "BA", "31": "MG", "32": "ES", "33": "RJ", "35": "SP", "41": "PR",
    "42": "SC", "43": "RS", "50": "MS", "51": "MT", "52": "GO", "53": "DF",
}  # fmt: skip


def inpc_factor(path: Path = RAW_DATA_DIR / "inpc.xlsx") -> float:
    """Razão entre o INPC de julho de 2022 e o de julho de 2010 (Tabela 1736 do SIDRA)."""
    df = pd.read_excel(path, header=None).dropna()
    idx = dict(zip(df[0].astype(str).str.strip().str.lower(), df[1].astype(float)))
    return idx["julho 2022"] / idx["julho 2010"]


def commuting_units(lf10: pl.LazyFrame, xw: pl.DataFrame, limiar: float) -> pl.DataFrame:
    """Microrregião -> unidade espacial, agregando microrregiões integradas por pendularidade."""
    w = pl.col("peso")
    ocup = lf10.filter(pl.col("V6036").is_between(18, 64) & (pl.col("V6920") == 1))
    total = ocup.group_by("micro").agg(N=w.sum())
    fluxo = (
        ocup.filter(pl.col("V0660") == 3)
        .with_columns(trab=pl.col("V6604").replace_strict(xw["mun"], xw["micro"], default=None))
        .filter(pl.col("trab").is_not_null() & (pl.col("trab") != pl.col("micro")))
        .group_by("micro", "trab").agg(F=w.sum())
        .join(total, on="micro")
        .filter(pl.col("F") / pl.col("N") >= limiar)
        .collect()
    )  # fmt: skip
    pai = {m: m for m in xw["micro"].unique()}

    def raiz(m: str) -> str:
        while pai[m] != m:
            pai[m] = pai[pai[m]]
            m = pai[m]
        return m

    for a, b in zip(fluxo["micro"], fluxo["trab"]):
        pai[raiz(a)] = raiz(b)
    pop = total.collect()
    u = pl.DataFrame({"micro": list(pai)}).with_columns(
        grupo=pl.col("micro").map_elements(raiz, return_dtype=pl.String)
    ).join(pop, on="micro", how="left").with_columns(pl.col("N").fill_null(0))
    # código da unidade: a microrregião mais populosa do grupo
    cod = u.sort("N", descending=True).group_by("grupo").agg(unidade=pl.col("micro").first())
    return u.join(cod, on="grupo").select("micro", "unidade")


def build_xw(
    lfs: dict[int, pl.LazyFrame], limiar: float | None = PENDULARIDADE_MIN
) -> pl.DataFrame:
    """Município -> microrregião -> unidade espacial, a partir dos próprios microdados.

    Os 5.565 municípios de 2010 têm a mesma microrregião nos dois censos; os cinco instalados
    em 2013 só existem em 2022, já com a microrregião atribuída pelo IBGE. Mesorregião e região
    imediata seguem a divisão de 2022; a mesorregião da unidade é a da sua microrregião-código.
    """
    xw22 = (
        lfs[2022]
        .select(mun=pl.col("P0080"), micro=pl.col("P0040"), meso=pl.col("P0030"),
                rgi=pl.col("P0060"))
        .unique()
        .collect()
    )  # fmt: skip
    xw10 = lfs[2010].select(mun="mun_res", micro10="micro").unique().collect()
    check = xw22.join(xw10, on="mun", how="inner")
    assert (check["micro"] == check["micro10"]).all(), "microrregião diverge entre os censos"
    assert xw22["mun"].is_unique().all(), "município com mais de uma microrregião"
    if limiar is None:
        units = xw22.select("micro", unidade="micro").unique()
    else:
        units = commuting_units(lfs[2010], xw22, limiar)
    meso_u = xw22.select(unidade="micro", meso_unidade="meso").unique()
    return xw22.join(units, on="micro").join(meso_u, on="unidade").sort("mun")


def mun_valid(code: pl.Expr, xw: pl.DataFrame) -> pl.Expr:
    """Mantém o código só se for um município existente; especiais e ignorados viram ausentes."""
    return pl.when(code.is_in(xw["mun"].implode())).then(code)


def na_if(col: pl.Expr, code: int) -> pl.Expr:
    """Códigos de "ignorado" ou "não determinado" viram ausentes."""
    return pl.when(col != code).then(col)


def to_unit(code: pl.Expr, xw: pl.DataFrame) -> pl.Expr:
    return code.replace_strict(xw["mun"], xw["unidade"], default=None)


def common_2010(lf: pl.LazyFrame, xw: pl.DataFrame, fator: float) -> pl.LazyFrame:
    anos = pl.col("V0624").cast(pl.Int16)
    occ = pl.col("V6461")
    return lf.select(
        # identificação e geografia
        "ano", "uf", uf_cod=pl.col("V0001"), regiao=pl.col("V1001").cast(pl.Int8),
        mun_res="mun_res", micro="micro", area_pond=pl.col("V0011"),
        id_dom=pl.col("V0001") + pl.col("V0300").cast(pl.String).str.zfill(8),
        ordem=pl.col("V0504").cast(pl.Int16), peso="peso",
        urbano=pl.col("V1006") == 1, coletivo=pl.col("V4001") == 6,
        # controles
        idade=pl.col("V6036").cast(pl.Int16), mulher=pl.col("V0601") == 2,
        raca=na_if(pl.col("V0606"), 9), educ5=na_if(pl.col("V6400"), 5),
        alfab=pl.col("V0627") == 1, parentesco=pl.col("V0502"),
        # migração (última etapa)
        natural_fixo=pl.col("V0618") == 1, retornado=pl.col("V0618") == 2, anos_mun=anos,
        mun_ant=pl.when(pl.col("V0625") == 1).then(mun_valid(pl.col("V6254"), xw)),
        exterior_ant=pl.col("V0625") == 2,
        # migração (data fixa: 31/07/2005)
        mun_5anos=pl.when(pl.col("V0626") == 1).then(mun_valid(pl.col("V6264"), xw))
        .when(pl.col("V0626").is_null() & (pl.col("V6036") >= 5)).then(pl.col("mun_res")),
        exterior_5anos=pl.col("V0626") == 2,
        # naturalidade
        uf_nasc=pl.when(
            pl.col("V6222").str.ends_with("00000")
            & pl.col("V6222").str.slice(0, 2).is_in(list(UF_SIGLA))
        )
        .then(pl.col("V6222").str.slice(0, 2))
        # nasceu neste município (V0618) ou, se não, nesta UF (V0619)
        .when(pl.col("V0618").is_in([1, 2]) | pl.col("V0619").is_in([1, 2]))
        .then(pl.col("V0001")),
        mun_nasc=pl.lit(None, pl.String),  # 2010 não identifica o município de nascimento
        # trabalho
        forca_trab_orig=pl.col("V6900") == 1, ocupado_orig=pl.col("V6920") == 1,
        desocupado_orig=pl.col("V6910") == 2, proprio_consumo=(pl.col("V6930") == 7).fill_null(False),
        posicao=pl.col("V6930").replace_strict(
            {1: "emp_carteira", 2: "militar_estatutario", 3: "emp_sem_carteira",
             4: "conta_propria", 5: "empregador", 6: "nao_remunerado", 7: "proprio_consumo"},
            default=None),
        contrib_principal=pl.col("V0650") == 1, domestico=pl.col("V6940").is_in([1, 2]),
        rend_trab=pl.col("V6525") * fator, rend_total=pl.col("V6527") * fator,
        horas=pl.col("V0653").cast(pl.Int16), cod_ocup=occ,
        # 1o dígito do COD; "0xxx" = forças armadas (0), "0000" = ocupação maldefinida
        gg_ocup=pl.when(occ != "0000").then(occ.str.slice(0, 1).cast(pl.Int8)),
        ativ=pl.col("V6471"),
        # renda e transferências
        tem_of=pl.max_horizontal([pl.col(v) == 1 for v in ("V0656", "V0657", "V0658", "V0659")]),
        of_nom=pl.col("V6591").cast(pl.Float64), bf=na_if(pl.col("V0657"), 9) == 1,
        ypc_dom_nom=pl.col("V6531"), ypc_fam_nom=pl.col("V5070"),
    ).with_columns(deflator=pl.lit(fator))  # fmt: skip


def common_2022(lf: pl.LazyFrame, xw: pl.DataFrame) -> pl.LazyFrame:
    return lf.select(
        # identificação e geografia
        "ano", "uf", uf_cod=pl.col("P0020"), regiao=pl.col("P0010").cast(pl.Int8),
        mun_res="mun_res", micro="micro", area_pond=pl.col("P0090"),
        id_dom=pl.col("P0020") + pl.col("P0100").cast(pl.String).str.zfill(8),
        ordem=pl.col("P0101").cast(pl.Int16), peso="peso",
        urbano=pl.col("P0140") == 1, coletivo=pl.col("P0130") == 6,
        # controles
        idade=pl.col("P0181").cast(pl.Int16), mulher=pl.col("P0160") == 2,
        raca=na_if(pl.col("P0210"), 9), educ5=na_if(pl.col("P0770"), 5),
        alfab=pl.col("P0640") == 1, parentesco=pl.col("P0170"),
        # migração (última etapa)
        natural_fixo=(pl.col("P0480") == 1) & (pl.col("P0530") == 2),
        retornado=(pl.col("P0480") == 1) & (pl.col("P0530") == 1),
        anos_mun=pl.col("P0550").cast(pl.Int16),
        mun_ant=pl.when(pl.col("P0560") == 1).then(mun_valid(pl.col("P0580"), xw)),
        exterior_ant=pl.col("P0560") == 2,
        # migração (data fixa: 31/07/2017)
        mun_5anos=pl.when(pl.col("P0600") == 1).then(pl.col("mun_res"))
        .when(pl.col("P0600") == 2).then(mun_valid(pl.col("P0620"), xw))
        .when(pl.col("P0600").is_null() & (pl.col("P0181") >= 5)).then(pl.col("mun_res")),
        exterior_5anos=pl.col("P0600") == 3,
        # naturalidade
        uf_nasc=pl.when(pl.col("P0490").is_in(list(UF_SIGLA))).then(pl.col("P0490"))
        .when(pl.col("P0480") == 1).then(pl.col("P0020")),
        mun_nasc=pl.when(pl.col("P0480") == 1).then(pl.col("mun_res"))
        .when(pl.col("P0480") == 2).then(mun_valid(pl.col("P0500"), xw)),
        # trabalho
        forca_trab_orig=pl.col("P0930") == 1, ocupado_orig=pl.col("P0960") == 1,
        desocupado_orig=pl.col("P0950") == 0, proprio_consumo=pl.lit(False),
        posicao=pl.col("P1020").replace_strict(
            {1: "emp_carteira", 2: "emp_sem_carteira", 3: "emp_carteira",
             4: "emp_sem_carteira", 5: "emp_carteira", 6: "emp_sem_carteira",
             7: "militar_estatutario", 8: "empregador", 9: "conta_propria",
             10: "nao_remunerado"},
            default=None),
        contrib_principal=pl.col("P0940") == 1, domestico=pl.col("P1020").is_in([3, 4]),
        rend_trab=pl.col("P1080").cast(pl.Float64), rend_total=pl.col("P1110").cast(pl.Float64),
        horas=pl.lit(None, pl.Int16),  # 2022 não investiga horas
        cod_ocup=pl.col("P0970"),
        # grandes grupos 1-9; 10 = forças armadas (0, como no 1o dígito do COD); 11 = maldefinida
        gg_ocup=pl.col("P1040").replace_strict(
            {**{i: i for i in range(1, 10)}, 10: 0}, default=None, return_dtype=pl.Int8),
        ativ=pl.col("P0980"),
        # renda e transferências
        tem_of=na_if(pl.col("P1090"), 9) == 1, of_nom=pl.col("P1100").cast(pl.Float64),
        bf=pl.lit(None, pl.Boolean),  # 2022 não identifica o Bolsa Família/Auxílio Brasil
        ypc_dom_nom=pl.col("D0360"), ypc_fam_nom=pl.col("F0260"),
    ).with_columns(deflator=pl.lit(1.0))  # fmt: skip


def derived(lf: pl.LazyFrame, xw: pl.DataFrame) -> pl.LazyFrame:
    """Variáveis com a mesma receita nos dois censos."""
    ocup = pl.col("ocupado")
    lf = lf.with_columns(
        # DECISÃO: o conceito de 2022 (19a CIET) não conta a produção para o próprio consumo
        # como ocupação; em 2010 ela é excluída de ocupados e da força de trabalho.
        ocupado=pl.col("ocupado_orig") & ~pl.col("proprio_consumo"),
        forca_trab=pl.col("forca_trab_orig") & ~pl.col("proprio_consumo"),
    ).with_columns(
        desocupado=pl.when(pl.col("forca_trab")).then(pl.col("desocupado_orig")),
        # formalidade entre ocupados: carteira, militar/estatutário ou contribuição no principal
        formal=pl.when(ocup).then(
            pl.col("posicao").is_in(["emp_carteira", "militar_estatutario"])
            | pl.col("contrib_principal").fill_null(False)
        ),
        # DECISÃO: conta própria sem contribuição no trabalho PRINCIPAL nos dois anos
        # (em 2010, V0650 != 1, que inclui "contribui só em outro trabalho")
        cp_informal=pl.when(ocup).then(
            (pl.col("posicao") == "conta_propria") & ~pl.col("contrib_principal").fill_null(False)
        ),
        ln_rend_trab=pl.when(pl.col("rend_trab") > 0).then(pl.col("rend_trab").log()),
        ativ_div=pl.col("ativ").str.slice(0, 2),
        idade_trab=pl.col("idade").is_between(18, 64),
        cond_dom=pl.col("parentesco").replace_strict(
            {1: "responsavel", 2: "conjuge", 3: "conjuge", 4: "filho", 5: "filho", 6: "filho"},
            default="outro"),
        # valores reais (preços de julho de 2022)
        of_real=pl.col("of_nom") * pl.col("deflator"),
        ypc_dom=pl.col("ypc_dom_nom") * pl.col("deflator"),
        ypc_fam=pl.col("ypc_fam_nom") * pl.col("deflator"),
        # unidades espaciais de residência e de origem
        d=to_unit(pl.col("mun_res"), xw),
        o=to_unit(pl.col("mun_ant"), xw),
        o5=to_unit(pl.col("mun_5anos"), xw),
        o_nasc=to_unit(pl.col("mun_nasc"), xw),
    )  # fmt: skip

    recente = (pl.col("anos_mun") <= 9).fill_null(False)
    return lf.with_columns(
        # status migratório (seção 4.3 do guia), com mudanças intra-microrregião como estabelecido
        status=pl.when(recente & pl.col("exterior_ant")).then(pl.lit("intern_rec"))
        .when(recente & pl.col("o").is_not_null() & (pl.col("o") != pl.col("d")))
        .then(pl.lit("migr_rec"))
        .when(recente & pl.col("o").is_not_null()).then(pl.lit("estab"))
        .when(recente).then(pl.lit("origem_desc"))
        .when(pl.col("natural_fixo") | (pl.col("anos_mun") >= 10)).then(pl.lit("estab"))
        .otherwise(pl.lit("indeterminado")),
        # janela de chegada da última etapa (Tabela 6 do guia)
        janela=pl.when(~recente).then(None)
        .when(pl.col("ano") == 2022).then(pl.lit("12-22"))
        .when(pl.col("anos_mun") <= 4).then(pl.lit("05-10"))
        .otherwise(pl.lit("00-05")),
        migr_5anos=pl.when(pl.col("o5").is_not_null()).then(pl.col("o5") != pl.col("d")),
    ).drop(
        "ocupado_orig", "forca_trab_orig", "desocupado_orig", "contrib_principal"
    )  # fmt: skip


def summarize(df: pl.LazyFrame, ano: int, output_dir: Path) -> None:
    w = pl.col("peso")
    s = (
        df.filter("idade_trab")
        .group_by("status")
        .agg(n=pl.len(), pop=w.sum())
        .with_columns(share=pl.col("pop") / pl.col("pop").sum())
        .sort("status")
        .collect()
    )
    s.write_csv(output_dir / f"harm{ano}_status.csv")
    logger.info(f"CD {ano}, 18 a 64 anos, status migratório:\n{s}")
    t = (
        df.filter("idade_trab")
        .select(
            ocupacao=(pl.col("ocupado").cast(pl.Float64) * w).sum() / w.sum(),
            formalidade=(pl.col("formal").cast(pl.Float64) * w).sum()
            / w.filter(pl.col("formal").is_not_null()).sum(),
            desocupacao=(pl.col("desocupado").cast(pl.Float64) * w).sum()
            / w.filter(pl.col("desocupado").is_not_null()).sum(),
            rend_trab_medio=(pl.col("rend_trab") * w).sum()
            / w.filter(pl.col("rend_trab") > 0).sum(),
        )
        .collect()
    )
    logger.info(f"CD {ano}, 18 a 64 anos, taxas ponderadas:\n{t}")


@app.command()
def main(
    input_dir: Path = INTERIM_DATA_DIR,
    output_dir: Path = INTERIM_DATA_DIR,
    pendularidade: float | None = typer.Option(
        PENDULARIDADE_MIN, help="Limiar de agregação por pendularidade (omitido: microrregiões)"
    ),
):
    output_dir.mkdir(parents=True, exist_ok=True)
    lfs = {a: pl.scan_parquet(input_dir / f"censo{a}_pessoas.parquet") for a in (2010, 2022)}
    xw = build_xw(lfs, pendularidade)
    xw.write_parquet(output_dir / "xw_mun.parquet")
    logger.info(
        f"Correspondência: {xw.height} municípios, {xw['micro'].n_unique()} microrregiões, "
        f"{xw['unidade'].n_unique()} unidades espaciais"
    )

    fator = inpc_factor()
    logger.info(f"Deflator INPC jul/2010 -> jul/2022: {fator:.6f}")

    for ano, lf in ((2010, common_2010(lfs[2010], xw, fator)), (2022, common_2022(lfs[2022], xw))):
        out = output_dir / f"harm{ano}.parquet"
        derived(lf, xw).sink_parquet(out)
        logger.success(f"Base harmonizada salva em {out}")
        summarize(pl.scan_parquet(out), ano, output_dir)


if __name__ == "__main__":
    app()

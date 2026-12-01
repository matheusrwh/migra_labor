# ==============================================================
# 02 - HARMONIZAÇÃO DAS BASES DE 2010 E 2022
# --------------------------------------------------------------
# Constrói, a partir das bases lidas em 01, as variáveis usadas nas
# etapas seguintes, com os mesmos nomes e definições nos dois censos, e
# a correspondência município -> microrregião -> mesorregião.
#
# A unidade espacial é a microrregião (558): d é a microrregião de
# residência, o a da residência anterior (última etapa) e o5 a de cinco
# anos antes (data fixa).
#
# Decisões de harmonização estão marcadas com "DECISÃO".
#
# Entrada: data/interim/censo{ano}_pessoas.parquet e data/raw/inpc.xlsx
# Saída:   harm{ano}.parquet, harm{ano}_status.csv e xw_mun.parquet
# ==============================================================

import pandas as pd
import polars as pl

from config import pasta_interim, pasta_raw

# ------------------------- Leitura "preguiçosa" das bases do censo
# scan_parquet não carrega os dados: só registra de onde ler. As transformações
# escritas abaixo ficam anotadas e são executadas de uma vez, em partes, no
# sink_parquet do fim, sem carregar as 20 milhões de linhas na memória.
censo10 = pl.scan_parquet(pasta_interim / "censo2010_pessoas.parquet")
censo22 = pl.scan_parquet(pasta_interim / "censo2022_pessoas.parquet")

# ------------------------- Município -> microrregião -> mesorregião (divisão de 2022)
# Os 5.565 municípios de 2010 têm a mesma microrregião nos dois censos; os cinco
# instalados em 2013 só existem em 2022, já com a microrregião atribuída pelo IBGE.
xw = censo22.select(mun=pl.col("P0080"), micro=pl.col("P0040"),
                    meso=pl.col("P0030")).unique().collect().sort("mun")  # fmt: skip
xw10 = censo10.select(mun="mun_res", micro10="micro").unique().collect()

checa = xw.join(xw10, on="mun", how="inner")
assert (checa["micro"] == checa["micro10"]).all(), "microrregião diverge entre os censos"
assert xw["mun"].is_unique().all(), "município com mais de uma microrregião"
xw.write_parquet(pasta_interim / "xw_mun.parquet")
print(f"Correspondência: {xw.height} municípios, {xw['micro'].n_unique()} microrregiões, "
      f"{xw['meso'].n_unique()} mesorregiões")  # fmt: skip

# ------------------------- Deflator: INPC de julho de 2022 / julho de 2010 (SIDRA 1736)
inpc = pd.read_excel(pasta_raw / "inpc.xlsx", header=None).dropna()
indice = dict(zip(inpc[0].astype(str).str.strip().str.lower(), inpc[1].astype(float)))
fator = indice["julho 2022"] / indice["julho 2010"]
print(f"Deflator INPC jul/2010 -> jul/2022: {fator:.6f}")

# códigos de município existentes (os especiais e "ignorado" viram ausentes)
municipios = xw["mun"].implode()

# ------------------------- Variáveis de 2010 com nomes comuns
ocup10 = pl.col("V6461")
harm10 = censo10.select(
    # identificação e geografia
    "mun_res", id_dom=pl.col("V0001") + pl.col("V0300").cast(pl.String).str.zfill(8),
    peso="peso", urbano=pl.col("V1006") == 1, coletivo=pl.col("V4001") == 6,
    # controles (9 = ignorado em cor ou raça; 5 = não determinado em escolaridade)
    idade=pl.col("V6036").cast(pl.Int16), mulher=pl.col("V0601") == 2,
    raca=pl.when(pl.col("V0606") != 9).then(pl.col("V0606")),
    educ5=pl.when(pl.col("V6400") != 5).then(pl.col("V6400")),
    parentesco=pl.col("V0502"),
    # migração (última etapa)
    natural_fixo=pl.col("V0618") == 1,
    anos_mun=pl.col("V0624").cast(pl.Int16),
    mun_ant=pl.when(pl.col("V0625") == 1)
    .then(pl.when(pl.col("V6254").is_in(municipios)).then(pl.col("V6254"))),
    exterior_ant=pl.col("V0625") == 2,
    # migração (data fixa: 31/07/2005)
    mun_5anos=pl.when(pl.col("V0626") == 1)
    .then(pl.when(pl.col("V6264").is_in(municipios)).then(pl.col("V6264")))
    .when(pl.col("V0626").is_null() & (pl.col("V6036") >= 5)).then(pl.col("mun_res")),
    # trabalho
    forca_trab_orig=pl.col("V6900") == 1, ocupado_orig=pl.col("V6920") == 1,
    desocupado_orig=pl.col("V6910") == 2,
    proprio_consumo=(pl.col("V6930") == 7).fill_null(False),
    posicao=pl.col("V6930").replace_strict(
        {1: "emp_carteira", 2: "militar_estatutario", 3: "emp_sem_carteira",
         4: "conta_propria", 5: "empregador", 6: "nao_remunerado", 7: "proprio_consumo"},
        default=None),
    contrib_principal=pl.col("V0650") == 1,
    rend_trab=pl.col("V6525") * fator, cod_ocup=ocup10,
    # 1º dígito do COD; "0xxx" = forças armadas (0), "0000" = ocupação maldefinida
    gg_ocup=pl.when(ocup10 != "0000").then(ocup10.str.slice(0, 1).cast(pl.Int8)),
    ativ=pl.col("V6471"),
    # renda e transferências (o Bolsa Família só é identificado em 2010)
    of_nom=pl.col("V6591").cast(pl.Float64),
    bf=pl.when(pl.col("V0657") != 9).then(pl.col("V0657")) == 1,
    ypc_dom_nom=pl.col("V6531"),
)  # fmt: skip
harm10 = harm10.with_columns(deflator=pl.lit(fator))

# ------------------------- Variáveis de 2022 com nomes comuns
harm22 = censo22.select(
    # identificação e geografia
    "mun_res", id_dom=pl.col("P0020") + pl.col("P0100").cast(pl.String).str.zfill(8),
    peso="peso", urbano=pl.col("P0140") == 1, coletivo=pl.col("P0130") == 6,
    # controles
    idade=pl.col("P0181").cast(pl.Int16), mulher=pl.col("P0160") == 2,
    raca=pl.when(pl.col("P0210") != 9).then(pl.col("P0210")),
    educ5=pl.when(pl.col("P0770") != 5).then(pl.col("P0770")),
    parentesco=pl.col("P0170"),
    # migração (última etapa)
    natural_fixo=(pl.col("P0480") == 1) & (pl.col("P0530") == 2),
    anos_mun=pl.col("P0550").cast(pl.Int16),
    mun_ant=pl.when(pl.col("P0560") == 1)
    .then(pl.when(pl.col("P0580").is_in(municipios)).then(pl.col("P0580"))),
    exterior_ant=pl.col("P0560") == 2,
    # migração (data fixa: 31/07/2017)
    mun_5anos=pl.when(pl.col("P0600") == 1).then(pl.col("mun_res"))
    .when(pl.col("P0600") == 2)
    .then(pl.when(pl.col("P0620").is_in(municipios)).then(pl.col("P0620")))
    .when(pl.col("P0600").is_null() & (pl.col("P0181") >= 5)).then(pl.col("mun_res")),
    # trabalho
    forca_trab_orig=pl.col("P0930") == 1, ocupado_orig=pl.col("P0960") == 1,
    desocupado_orig=pl.col("P0950") == 0, proprio_consumo=pl.lit(False),
    posicao=pl.col("P1020").replace_strict(
        {1: "emp_carteira", 2: "emp_sem_carteira", 3: "emp_carteira",
         4: "emp_sem_carteira", 5: "emp_carteira", 6: "emp_sem_carteira",
         7: "militar_estatutario", 8: "empregador", 9: "conta_propria",
         10: "nao_remunerado"},
        default=None),
    contrib_principal=pl.col("P0940") == 1,
    rend_trab=pl.col("P1080").cast(pl.Float64), cod_ocup=pl.col("P0970"),
    # grandes grupos 1-9; 10 = forças armadas (0, como no 1º dígito do COD); 11 = maldefinida
    gg_ocup=pl.col("P1040").replace_strict(
        {**{i: i for i in range(1, 10)}, 10: 0}, default=None, return_dtype=pl.Int8),
    ativ=pl.col("P0980"),
    # renda (2022 não identifica o Bolsa Família/Auxílio Brasil)
    of_nom=pl.col("P1100").cast(pl.Float64), bf=pl.lit(None, pl.Boolean),
    ypc_dom_nom=pl.col("D0360"),
)  # fmt: skip
harm22 = harm22.with_columns(deflator=pl.lit(1.0))

# ------------------------- Variáveis derivadas com a mesma receita nos dois censos
# colunas gravadas na base harmonizada (as demais são auxiliares)
colunas_saida = [
    "d", "o", "o5", "id_dom", "peso", "status", "migr_5anos",
    "idade", "idade_trab", "mulher", "raca", "educ5", "urbano", "cond_dom", "parentesco",
    "coletivo", "forca_trab", "ocupado", "desocupado", "formal", "rend_trab", "ln_rend_trab",
    "gg_ocup", "cod_ocup", "ativ", "ativ_div", "of_nom", "bf", "ypc_dom_nom", "ypc_dom",
]  # fmt: skip

for ano, harm in ((2010, harm10), (2022, harm22)):
    # DECISÃO: o conceito de 2022 (19ª CIET) não conta a produção para o próprio consumo
    # como ocupação; em 2010 ela é excluída de ocupados e da força de trabalho
    harm = harm.with_columns(
        ocupado=pl.col("ocupado_orig") & ~pl.col("proprio_consumo"),
        forca_trab=pl.col("forca_trab_orig") & ~pl.col("proprio_consumo"),
    )

    ocupado = pl.col("ocupado")
    harm = harm.with_columns(
        desocupado=pl.when(pl.col("forca_trab")).then(pl.col("desocupado_orig")),
        # formalidade entre ocupados: carteira, militar/estatutário ou contribuição no principal
        formal=pl.when(ocupado).then(
            pl.col("posicao").is_in(["emp_carteira", "militar_estatutario"])
            | pl.col("contrib_principal").fill_null(False)
        ),
        ln_rend_trab=pl.when(pl.col("rend_trab") > 0).then(pl.col("rend_trab").log()),
        ativ_div=pl.col("ativ").str.slice(0, 2),
        idade_trab=pl.col("idade").is_between(18, 64),
        cond_dom=pl.col("parentesco").replace_strict(
            {1: "responsavel", 2: "conjuge", 3: "conjuge", 4: "filho", 5: "filho", 6: "filho"},
            default="outro"),
        # renda domiciliar per capita em reais de julho de 2022
        ypc_dom=pl.col("ypc_dom_nom") * pl.col("deflator"),
        # microrregiões de residência e de origem
        d=pl.col("mun_res").replace_strict(xw["mun"], xw["micro"], default=None),
        o=pl.col("mun_ant").replace_strict(xw["mun"], xw["micro"], default=None),
        o5=pl.col("mun_5anos").replace_strict(xw["mun"], xw["micro"], default=None),
    )  # fmt: skip

    # status migratório; mudança dentro da microrregião = estabelecido
    recente = (pl.col("anos_mun") <= 9).fill_null(False)
    harm = harm.with_columns(
        status=pl.when(recente & pl.col("exterior_ant")).then(pl.lit("intern_rec"))
        .when(recente & pl.col("o").is_not_null() & (pl.col("o") != pl.col("d")))
        .then(pl.lit("migr_rec"))
        .when(recente & pl.col("o").is_not_null()).then(pl.lit("estab"))
        .when(recente).then(pl.lit("origem_desc"))
        .when(pl.col("natural_fixo") | (pl.col("anos_mun") >= 10)).then(pl.lit("estab"))
        .otherwise(pl.lit("indeterminado")),
        migr_5anos=pl.when(pl.col("o5").is_not_null()).then(pl.col("o5") != pl.col("d")),
    )  # fmt: skip

    # ------------------------- Executa e grava (aqui os dados são de fato processados)
    harm.select(colunas_saida).sink_parquet(pasta_interim / f"harm{ano}.parquet")
    print(f"\nBase harmonizada de {ano} salva")

    # ------------------------- Conferência: status migratório e taxas, 18 a 64 anos
    adultos = pl.scan_parquet(pasta_interim / f"harm{ano}.parquet").filter("idade_trab")
    w = pl.col("peso")
    status = (
        adultos.group_by("status").agg(n=pl.len(), pop=w.sum())
        .with_columns(share=pl.col("pop") / pl.col("pop").sum())
        .sort("status").collect()
    )  # fmt: skip
    status.write_csv(pasta_interim / f"harm{ano}_status.csv")
    print(f"CD {ano}, 18 a 64 anos, status migratório:\n{status}")
    taxas = adultos.select(
        ocupacao=(pl.col("ocupado").cast(pl.Float64) * w).sum() / w.sum(),
        formalidade=(pl.col("formal").cast(pl.Float64) * w).sum()
        / w.filter(pl.col("formal").is_not_null()).sum(),
        desocupacao=(pl.col("desocupado").cast(pl.Float64) * w).sum()
        / w.filter(pl.col("desocupado").is_not_null()).sum(),
        rend_trab_medio=(pl.col("rend_trab") * w).sum() / w.filter(pl.col("rend_trab") > 0).sum(),
    ).collect()  # fmt: skip
    print(f"CD {ano}, 18 a 64 anos, taxas ponderadas:\n{taxas}")

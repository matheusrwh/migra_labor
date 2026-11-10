# ==============================================================
# 02 - HARMONIZAÇÃO DAS BASES DE 2010 E 2022
# --------------------------------------------------------------
# Constrói, a partir das bases lidas em 01, as variáveis derivadas com
# os mesmos nomes e definições nos dois censos (guia, Tabela 4), e a
# correspondência município -> microrregião -> unidade espacial usada
# para destinos e origens.
#
# Unidade espacial: as 558 microrregiões (config.pendularidade = None).
# Na robustez, microrregiões integradas por deslocamento casa-trabalho
# são agregadas: duas se juntam quando ao menos essa fração dos ocupados
# de uma trabalha na outra (CD 2010, V0660 = 3 e V6604). A unidade
# agregada recebe o código da sua microrregião mais populosa.
#
# Decisões que se afastam do texto do guia estão marcadas com "DECISÃO".
#
# Entrada: data/interim/censo{ano}_pessoas.parquet e data/raw/inpc.xlsx
# Saída:   harm{ano}.parquet, harm{ano}_status.csv e xw_mun.parquet
# ==============================================================

import pandas as pd
import polars as pl

from config import pasta_censo, pasta_interim, pasta_raw, pendularidade

uf_sigla = {
    "11": "RO", "12": "AC", "13": "AM", "14": "RR", "15": "PA", "16": "AP", "17": "TO",
    "21": "MA", "22": "PI", "23": "CE", "24": "RN", "25": "PB", "26": "PE", "27": "AL",
    "28": "SE", "29": "BA", "31": "MG", "32": "ES", "33": "RJ", "35": "SP", "41": "PR",
    "42": "SC", "43": "RS", "50": "MS", "51": "MT", "52": "GO", "53": "DF",
}  # fmt: skip

# ------------------------- Leitura "preguiçosa" das bases do censo
# scan_parquet não carrega os dados: só registra de onde ler. As transformações
# escritas abaixo ficam anotadas e são executadas de uma vez, em partes, no
# sink_parquet do fim, sem carregar as 20 milhões de linhas na memória.
censo10 = pl.scan_parquet(pasta_censo / "censo2010_pessoas.parquet")
censo22 = pl.scan_parquet(pasta_censo / "censo2022_pessoas.parquet")

# ------------------------- Município -> microrregião (divisão de 2022)
# Os 5.565 municípios de 2010 têm a mesma microrregião nos dois censos; os cinco
# instalados em 2013 só existem em 2022, já com a microrregião atribuída pelo IBGE.
xw22 = censo22.select(mun=pl.col("P0080"), micro=pl.col("P0040"), meso=pl.col("P0030"),
                      rgi=pl.col("P0060")).unique().collect()  # fmt: skip
xw10 = censo10.select(mun="mun_res", micro10="micro").unique().collect()

checa = xw22.join(xw10, on="mun", how="inner")
assert (checa["micro"] == checa["micro10"]).all(), "microrregião diverge entre os censos"
assert xw22["mun"].is_unique().all(), "município com mais de uma microrregião"

# ------------------------- Unidade espacial
if pendularidade is None:
    unidades = xw22.select("micro", unidade="micro").unique()
else:
    # ocupados de 18 a 64 anos e quantos trabalham em outra microrregião
    ocupados10 = censo10.filter(pl.col("V6036").is_between(18, 64) & (pl.col("V6920") == 1))
    total_ocupados = ocupados10.group_by("micro").agg(N=pl.col("peso").sum()).collect()
    pendular = (
        ocupados10.filter(pl.col("V0660") == 3)
        .with_columns(trab=pl.col("V6604").replace_strict(xw22["mun"], xw22["micro"],
                                                          default=None))
        .filter(pl.col("trab").is_not_null() & (pl.col("trab") != pl.col("micro")))
        .group_by("micro", "trab").agg(F=pl.col("peso").sum())
        .collect()
    )  # fmt: skip
    pendular = pendular.join(total_ocupados, on="micro")
    pendular = pendular.filter(pl.col("F") / pl.col("N") >= pendularidade)

    # agrupa as microrregiões ligadas, direta ou indiretamente (fecho transitivo):
    # cada microrregião aponta para um "representante" do seu grupo
    representante = {m: m for m in xw22["micro"].unique()}
    for a, b in zip(pendular["micro"], pendular["trab"]):
        ra = a
        while representante[ra] != ra:
            ra = representante[ra]
        rb = b
        while representante[rb] != rb:
            rb = representante[rb]
        representante[ra] = rb
    grupo = {}
    for m in representante:
        r = m
        while representante[r] != r:
            r = representante[r]
        grupo[m] = r

    unidades = pl.DataFrame({"micro": list(grupo), "grupo": list(grupo.values())})
    unidades = unidades.join(total_ocupados, on="micro", how="left")
    unidades = unidades.with_columns(pl.col("N").fill_null(0))
    # código da unidade: a microrregião mais populosa do grupo
    codigo = unidades.sort("N", descending=True).group_by("grupo").agg(
        unidade=pl.col("micro").first()
    )
    unidades = unidades.join(codigo, on="grupo").select("micro", "unidade")

# a mesorregião da unidade é a da sua microrregião-código
meso_unidade = xw22.select(unidade="micro", meso_unidade="meso").unique()
xw = xw22.join(unidades, on="micro").join(meso_unidade, on="unidade").sort("mun")
xw.write_parquet(pasta_interim / "xw_mun.parquet")
print(f"Correspondência: {xw.height} municípios, {xw['micro'].n_unique()} microrregiões, "
      f"{xw['unidade'].n_unique()} unidades espaciais")  # fmt: skip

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
    "ano", "uf", uf_cod=pl.col("V0001"), regiao=pl.col("V1001").cast(pl.Int8),
    mun_res="mun_res", micro="micro", area_pond=pl.col("V0011"),
    id_dom=pl.col("V0001") + pl.col("V0300").cast(pl.String).str.zfill(8),
    ordem=pl.col("V0504").cast(pl.Int16), peso="peso",
    urbano=pl.col("V1006") == 1, coletivo=pl.col("V4001") == 6,
    # controles (9 = ignorado em cor ou raça; 5 = não determinado em escolaridade)
    idade=pl.col("V6036").cast(pl.Int16), mulher=pl.col("V0601") == 2,
    raca=pl.when(pl.col("V0606") != 9).then(pl.col("V0606")),
    educ5=pl.when(pl.col("V6400") != 5).then(pl.col("V6400")),
    alfab=pl.col("V0627") == 1, parentesco=pl.col("V0502"),
    # migração (última etapa)
    natural_fixo=pl.col("V0618") == 1, retornado=pl.col("V0618") == 2,
    anos_mun=pl.col("V0624").cast(pl.Int16),
    mun_ant=pl.when(pl.col("V0625") == 1)
    .then(pl.when(pl.col("V6254").is_in(municipios)).then(pl.col("V6254"))),
    exterior_ant=pl.col("V0625") == 2,
    # migração (data fixa: 31/07/2005)
    mun_5anos=pl.when(pl.col("V0626") == 1)
    .then(pl.when(pl.col("V6264").is_in(municipios)).then(pl.col("V6264")))
    .when(pl.col("V0626").is_null() & (pl.col("V6036") >= 5)).then(pl.col("mun_res")),
    exterior_5anos=pl.col("V0626") == 2,
    # naturalidade: UF de nascimento; ou, se nasceu neste município (V0618) ou nesta
    # UF (V0619), a própria UF
    uf_nasc=pl.when(pl.col("V6222").str.ends_with("00000")
                    & pl.col("V6222").str.slice(0, 2).is_in(list(uf_sigla)))
    .then(pl.col("V6222").str.slice(0, 2))
    .when(pl.col("V0618").is_in([1, 2]) | pl.col("V0619").is_in([1, 2]))
    .then(pl.col("V0001")),
    mun_nasc=pl.lit(None, pl.String),  # 2010 não identifica o município de nascimento
    # trabalho
    forca_trab_orig=pl.col("V6900") == 1, ocupado_orig=pl.col("V6920") == 1,
    desocupado_orig=pl.col("V6910") == 2,
    proprio_consumo=(pl.col("V6930") == 7).fill_null(False),
    posicao=pl.col("V6930").replace_strict(
        {1: "emp_carteira", 2: "militar_estatutario", 3: "emp_sem_carteira",
         4: "conta_propria", 5: "empregador", 6: "nao_remunerado", 7: "proprio_consumo"},
        default=None),
    contrib_principal=pl.col("V0650") == 1, domestico=pl.col("V6940").is_in([1, 2]),
    rend_trab=pl.col("V6525") * fator, rend_total=pl.col("V6527") * fator,
    horas=pl.col("V0653").cast(pl.Int16), cod_ocup=ocup10,
    # 1º dígito do COD; "0xxx" = forças armadas (0), "0000" = ocupação maldefinida
    gg_ocup=pl.when(ocup10 != "0000").then(ocup10.str.slice(0, 1).cast(pl.Int8)),
    ativ=pl.col("V6471"),
    # renda e transferências
    tem_of=pl.max_horizontal([pl.col(v) == 1 for v in ("V0656", "V0657", "V0658", "V0659")]),
    of_nom=pl.col("V6591").cast(pl.Float64),
    bf=pl.when(pl.col("V0657") != 9).then(pl.col("V0657")) == 1,
    ypc_dom_nom=pl.col("V6531"), ypc_fam_nom=pl.col("V5070"),
)  # fmt: skip
harm10 = harm10.with_columns(deflator=pl.lit(fator))

# ------------------------- Variáveis de 2022 com nomes comuns
harm22 = censo22.select(
    # identificação e geografia
    "ano", "uf", uf_cod=pl.col("P0020"), regiao=pl.col("P0010").cast(pl.Int8),
    mun_res="mun_res", micro="micro", area_pond=pl.col("P0090"),
    id_dom=pl.col("P0020") + pl.col("P0100").cast(pl.String).str.zfill(8),
    ordem=pl.col("P0101").cast(pl.Int16), peso="peso",
    urbano=pl.col("P0140") == 1, coletivo=pl.col("P0130") == 6,
    # controles
    idade=pl.col("P0181").cast(pl.Int16), mulher=pl.col("P0160") == 2,
    raca=pl.when(pl.col("P0210") != 9).then(pl.col("P0210")),
    educ5=pl.when(pl.col("P0770") != 5).then(pl.col("P0770")),
    alfab=pl.col("P0640") == 1, parentesco=pl.col("P0170"),
    # migração (última etapa)
    natural_fixo=(pl.col("P0480") == 1) & (pl.col("P0530") == 2),
    retornado=(pl.col("P0480") == 1) & (pl.col("P0530") == 1),
    anos_mun=pl.col("P0550").cast(pl.Int16),
    mun_ant=pl.when(pl.col("P0560") == 1)
    .then(pl.when(pl.col("P0580").is_in(municipios)).then(pl.col("P0580"))),
    exterior_ant=pl.col("P0560") == 2,
    # migração (data fixa: 31/07/2017)
    mun_5anos=pl.when(pl.col("P0600") == 1).then(pl.col("mun_res"))
    .when(pl.col("P0600") == 2)
    .then(pl.when(pl.col("P0620").is_in(municipios)).then(pl.col("P0620")))
    .when(pl.col("P0600").is_null() & (pl.col("P0181") >= 5)).then(pl.col("mun_res")),
    exterior_5anos=pl.col("P0600") == 3,
    # naturalidade
    uf_nasc=pl.when(pl.col("P0490").is_in(list(uf_sigla))).then(pl.col("P0490"))
    .when(pl.col("P0480") == 1).then(pl.col("P0020")),
    mun_nasc=pl.when(pl.col("P0480") == 1).then(pl.col("mun_res"))
    .when(pl.col("P0480") == 2)
    .then(pl.when(pl.col("P0500").is_in(municipios)).then(pl.col("P0500"))),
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
    # grandes grupos 1-9; 10 = forças armadas (0, como no 1º dígito do COD); 11 = maldefinida
    gg_ocup=pl.col("P1040").replace_strict(
        {**{i: i for i in range(1, 10)}, 10: 0}, default=None, return_dtype=pl.Int8),
    ativ=pl.col("P0980"),
    # renda e transferências
    tem_of=pl.when(pl.col("P1090") != 9).then(pl.col("P1090")) == 1,
    of_nom=pl.col("P1100").cast(pl.Float64),
    bf=pl.lit(None, pl.Boolean),  # 2022 não identifica o Bolsa Família/Auxílio Brasil
    ypc_dom_nom=pl.col("D0360"), ypc_fam_nom=pl.col("F0260"),
)  # fmt: skip
harm22 = harm22.with_columns(deflator=pl.lit(1.0))

# ------------------------- Variáveis derivadas com a mesma receita nos dois censos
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
        # DECISÃO: conta própria sem contribuição no trabalho PRINCIPAL nos dois anos
        # (em 2010, V0650 != 1, que inclui "contribui só em outro trabalho")
        cp_informal=pl.when(ocupado).then(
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
        d=pl.col("mun_res").replace_strict(xw["mun"], xw["unidade"], default=None),
        o=pl.col("mun_ant").replace_strict(xw["mun"], xw["unidade"], default=None),
        o5=pl.col("mun_5anos").replace_strict(xw["mun"], xw["unidade"], default=None),
        o_nasc=pl.col("mun_nasc").replace_strict(xw["mun"], xw["unidade"], default=None),
    )  # fmt: skip

    # status migratório (guia, seção 4.3); mudança dentro da microrregião = estabelecido
    recente = (pl.col("anos_mun") <= 9).fill_null(False)
    harm = harm.with_columns(
        status=pl.when(recente & pl.col("exterior_ant")).then(pl.lit("intern_rec"))
        .when(recente & pl.col("o").is_not_null() & (pl.col("o") != pl.col("d")))
        .then(pl.lit("migr_rec"))
        .when(recente & pl.col("o").is_not_null()).then(pl.lit("estab"))
        .when(recente).then(pl.lit("origem_desc"))
        .when(pl.col("natural_fixo") | (pl.col("anos_mun") >= 10)).then(pl.lit("estab"))
        .otherwise(pl.lit("indeterminado")),
        # janela de chegada da última etapa (guia, Tabela 6)
        janela=pl.when(~recente).then(None)
        .when(pl.col("ano") == 2022).then(pl.lit("12-22"))
        .when(pl.col("anos_mun") <= 4).then(pl.lit("05-10"))
        .otherwise(pl.lit("00-05")),
        migr_5anos=pl.when(pl.col("o5").is_not_null()).then(pl.col("o5") != pl.col("d")),
    )  # fmt: skip
    harm = harm.drop("ocupado_orig", "forca_trab_orig", "desocupado_orig", "contrib_principal")

    # ------------------------- Executa e grava (aqui os dados são de fato processados)
    harm.sink_parquet(pasta_interim / f"harm{ano}.parquet")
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

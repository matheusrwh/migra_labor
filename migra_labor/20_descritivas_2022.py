# ==============================================================
# 20 - ESTATÍSTICAS DESCRITIVAS DE 2022, POR GRUPO
# --------------------------------------------------------------
# Médias e participações ponderadas pelo peso amostral, pessoas de 18 a
# 64 anos, para quatro grupos:
#   residentes            residentes estabelecidos
#   migrantes             migrantes recentes (chegaram há menos de 10 anos
#                         de outra microrregião)
#   migrantes distantes   migrantes de pares (o, d) no terço superior da
#                         distância setorial de capacidades (script 10)
#   migrantes próximos    os demais migrantes
# São diferenças brutas, sem controles: refletem também a composição de
# cada grupo (escolaridade, idade etc.).
#
# Entrada: harm2022, tf_dom2022, descasamento_od, complexidade_micro e
#          data/raw/inpc.xlsx
# Saída:   reports/descritivas/descritivas_2022.csv e .xlsx
# ==============================================================

import numpy as np
import pandas as pd
import polars as pl

from config import pasta_interim, pasta_raw, pasta_resultados
import ferramentas as fe

pasta_saida = pasta_resultados / "descritivas"
pasta_saida.mkdir(parents=True, exist_ok=True)

# ------------------------- Linha de pobreza: meio salário mínimo de 2010 a preços de jul/2022
inpc = pd.read_excel(pasta_raw / "inpc.xlsx", header=None).dropna()
indice = dict(zip(inpc[0].astype(str).str.strip().str.lower(), inpc[1].astype(float)))
linha_pobreza = 255.0 * indice["julho 2022"] / indice["julho 2010"]

# ------------------------- Pessoas de 2022 (só as colunas necessárias)
colunas = ["d", "o", "id_dom", "peso", "status", "idade", "idade_trab", "anos_mun", "mulher",
           "raca", "educ5", "urbano", "cond_dom", "forca_trab", "ocupado", "desocupado", "formal",
           "cp_informal", "domestico", "rend_trab", "gg_ocup", "cod_ocup", "ativ_div",
           "ypc_dom"]  # fmt: skip
pessoas = pl.read_parquet(pasta_interim / "harm2022.parquet", columns=colunas)
ocupado = pl.col("ocupado").fill_null(False)

# sobre-educação: escolaridade acima da moda da ocupação entre os estabelecidos de 25 a 64
# (mesma definição do Bloco B)
ref = pessoas.filter((pl.col("status") == "estab") & pl.col("idade").is_between(25, 64)
                     & ocupado & pl.col("cod_ocup").is_not_null() & pl.col("educ5").is_not_null())
ref = ref.group_by("cod_ocup", "educ5").agg(w=pl.col("peso").sum())
moda = ref.sort("w", descending=True).group_by("cod_ocup").agg(educ_moda=pl.col("educ5").first())

# ------------------------- Amostra: residentes estabelecidos e migrantes recentes, 18 a 64
amostra = pessoas.filter(pl.col("idade_trab") & pl.col("status").is_in(["estab", "migr_rec"]))
del pessoas
amostra = amostra.join(moda, on="cod_ocup", how="left")
amostra = amostra.join(pl.read_parquet(pasta_interim / "tf_dom2022.parquet"), on="id_dom",
                       how="left")  # fmt: skip

# distância do par e complexidade da origem (só migrantes) e do destino (todos)
pares = pl.read_parquet(pasta_interim / "descasamento_od.parquet")
pares = pares.select("o", "d", "D_set", "D_ocup", "gap", "far_set")
amostra = amostra.join(pares, on=["o", "d"], how="left")
cx = pl.read_parquet(pasta_interim / "complexidade_micro.parquet")
amostra = amostra.join(cx.select(o="d", eci_o="eci", grupo_o="grupo", regiao_o="regiao"),
                       on="o", how="left")  # fmt: skip
amostra = amostra.join(cx.select("d", eci_d="eci"), on="d", how="left")
amostra = amostra.with_columns(sobreeduc=pl.col("educ5") > pl.col("educ_moda"))

# ------------------------- Grupos
migrante = pl.col("status") == "migr_rec"
grupos = {
    "residentes": pl.col("status") == "estab",
    "migrantes": migrante,
    "migrantes_distantes": migrante & pl.col("far_set").fill_null(False),
    "migrantes_proximos": migrante & ~pl.col("far_set").fill_null(False),
}

# ------------------------- Variáveis: (bloco, rótulo, valor, quem entra na média)
# rótulos com "(%)" são participações e saem multiplicados por 100
todos = pl.lit(True)
gg = pl.col("gg_ocup")
div = pl.col("ativ_div")
com_ativ = ocupado & div.is_not_null() & (div != "00")
variaveis = [
    ("Demografia", "Idade (anos)", pl.col("idade"), todos),
    ("Demografia", "Mulheres (%)", pl.col("mulher"), todos),
    ("Demografia", "Brancos (%)", pl.col("raca") == 1, pl.col("raca").is_not_null()),
    ("Demografia", "Pretos (%)", pl.col("raca") == 2, pl.col("raca").is_not_null()),
    ("Demografia", "Pardos (%)", pl.col("raca") == 4, pl.col("raca").is_not_null()),
    ("Demografia", "Amarelos ou indígenas (%)", pl.col("raca").is_in([3, 5]),
     pl.col("raca").is_not_null()),
    ("Demografia", "Sem instrução ou fundamental incompleto (%)", pl.col("educ5") == 1,
     pl.col("educ5").is_not_null()),
    ("Demografia", "Fundamental completo (%)", pl.col("educ5") == 2, pl.col("educ5").is_not_null()),
    ("Demografia", "Médio completo (%)", pl.col("educ5") == 3, pl.col("educ5").is_not_null()),
    ("Demografia", "Superior completo (%)", pl.col("educ5") == 4, pl.col("educ5").is_not_null()),
    ("Demografia", "Mora em área urbana (%)", pl.col("urbano"), todos),
    ("Demografia", "Responsável pelo domicílio (%)", pl.col("cond_dom") == "responsavel", todos),
    ("Trabalho", "Na força de trabalho (%)", pl.col("forca_trab"), pl.col("forca_trab").is_not_null()),
    ("Trabalho", "Ocupados, sobre a população (%)", pl.col("ocupado"),
     pl.col("ocupado").is_not_null()),
    ("Trabalho", "Desocupação, sobre a força de trabalho (%)", pl.col("desocupado"),
     pl.col("forca_trab").fill_null(False)),
    ("Trabalho", "Formalidade, entre ocupados (%)", pl.col("formal"),
     ocupado & pl.col("formal").is_not_null()),
    ("Trabalho", "Conta própria sem contribuição, entre ocupados (%)", pl.col("cp_informal"),
     ocupado),
    ("Trabalho", "Trabalho doméstico, entre ocupados (%)", pl.col("domestico"), ocupado),
    ("Trabalho", "Ocupação elementar, entre ocupados (%)", gg == 9, ocupado & gg.is_not_null()),
    ("Trabalho", "Ocupação qualificada (grupos 1-3), entre ocupados (%)", gg.is_between(1, 3),
     ocupado & gg.is_not_null()),
    ("Trabalho", "Sobre-educação, entre ocupados (%)", pl.col("sobreeduc"),
     ocupado & pl.col("sobreeduc").is_not_null()),
    ("Trabalho", "Rendimento do trabalho, média (R$ de jul/2022)", pl.col("rend_trab"),
     ocupado & (pl.col("rend_trab") > 0)),
    ("Setor dos ocupados", "Agropecuária (%)", div.is_in(["01", "02", "03"]), com_ativ),
    ("Setor dos ocupados", "Indústria de transformação (%)",
     div.is_in([f"{i}" for i in range(10, 34)]), com_ativ),
    ("Setor dos ocupados", "Construção (%)", div.is_in(["41", "42", "43"]), com_ativ),
    # na CNAE-Domiciliar, o comércio é 45 (veículos) e 48 (demais; atacado e varejo juntos)
    ("Setor dos ocupados", "Comércio (%)", div.is_in(["45", "48"]), com_ativ),
    ("Setor dos ocupados", "Serviços modernos (%)",
     div.is_in([f"{i}" for i in (*range(58, 67), *range(68, 76))]), com_ativ),
    ("Setor dos ocupados", "Serviços domésticos (%)", div == "97", com_ativ),
    ("Renda e transferências", "Renda domiciliar per capita, média (R$ de jul/2022)",
     pl.col("ypc_dom"), pl.col("ypc_dom").is_not_null()),
    ("Renda e transferências", f"Pobreza: renda per capita < R$ {linha_pobreza:.0f} (%)",
     pl.col("ypc_dom") < linha_pobreza, pl.col("ypc_dom").is_not_null()),
    ("Renda e transferências", "Domicílio com transferência focalizada (TF) (%)",
     pl.col("tf_dom"), pl.col("tf_dom").is_not_null()),
    ("Origem e destino", "Anos no município de destino", pl.col("anos_mun"), migrante),
    ("Origem e destino", "ECI da origem", pl.col("eci_o"), migrante),
    ("Origem e destino", "Origem no grupo L, ECI baixo (%)", pl.col("grupo_o") == "L", migrante),
    ("Origem e destino", "Distância setorial origem-destino", pl.col("D_set"), migrante),
    ("Origem e destino", "Distância ocupacional origem-destino", pl.col("D_ocup"), migrante),
    ("Origem e destino", "Hiato de complexidade (ECI_d - ECI_o)+", pl.col("gap"), migrante),
    ("Origem e destino", "ECI do destino (onde mora)", pl.col("eci_d"), todos),
    ("Origem e destino", "Origem no Norte (%)", pl.col("regiao_o") == 1, migrante),
    ("Origem e destino", "Origem no Nordeste (%)", pl.col("regiao_o") == 2, migrante),
    ("Origem e destino", "Origem no Sudeste (%)", pl.col("regiao_o") == 3, migrante),
    ("Origem e destino", "Origem no Sul (%)", pl.col("regiao_o") == 4, migrante),
    ("Origem e destino", "Origem no Centro-Oeste (%)", pl.col("regiao_o") == 5, migrante),
]  # fmt: skip

# ------------------------- Médias ponderadas, grupo por grupo
w = pl.col("peso")
resultado = {}
for nome_grupo, filtro in grupos.items():
    g = amostra.filter(filtro)
    valores = {"Pessoas na amostra (n)": g.height, "População representada": g["peso"].sum()}
    for bloco, rotulo, valor, quem in variaveis:
        quem = quem.fill_null(False)
        media = g.select((w * valor.cast(pl.Float64)).filter(quem).sum()
                         / w.filter(quem & valor.is_not_null()).sum()).item()  # fmt: skip
        valores[rotulo] = media * 100 if "(%)" in rotulo else media
    # mediana do rendimento do trabalho
    com_rend = g.filter(ocupado & (pl.col("rend_trab") > 0))
    valores["Rendimento do trabalho, mediana (R$ de jul/2022)"] = fe.quantil_ponderado(
        com_rend["rend_trab"].to_numpy(), com_rend["peso"].to_numpy(), 0.5)
    resultado[nome_grupo] = valores

# ------------------------- Tabela final
blocos = {"Pessoas na amostra (n)": "Tamanho", "População representada": "Tamanho",
          "Rendimento do trabalho, mediana (R$ de jul/2022)": "Trabalho"}  # fmt: skip
blocos.update({rotulo: bloco for bloco, rotulo, _, _ in variaveis})
ordem = (["Pessoas na amostra (n)", "População representada"]
         + [rotulo for _, rotulo, _, _ in variaveis[:22]]
         + ["Rendimento do trabalho, mediana (R$ de jul/2022)"]
         + [rotulo for _, rotulo, _, _ in variaveis[22:]])  # fmt: skip
tabela = pd.DataFrame(resultado).loc[ordem]
tabela.insert(0, "bloco", [blocos[r] for r in tabela.index])
tabela.index.name = "variavel"
tabela["distantes_menos_proximos"] = tabela["migrantes_distantes"] - tabela["migrantes_proximos"]
# nos residentes, as variáveis de origem não se aplicam
tabela.loc[tabela["bloco"].eq("Origem e destino") & ~tabela.index.str.startswith("ECI do destino"),
           "residentes"] = np.nan  # fmt: skip

tabela.round(4).to_csv(pasta_saida / "descritivas_2022.csv", encoding="utf-8-sig")
tabela.round(4).to_excel(pasta_saida / "descritivas_2022.xlsx")
with pd.option_context("display.width", 220, "display.max_rows", 100,
                       "display.float_format", "{:,.2f}".format):  # fmt: skip
    print(tabela.drop(columns="bloco").to_string())

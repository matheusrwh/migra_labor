# ==============================================================
# 10 - ESTATÍSTICAS DESCRITIVAS DE 2022, POR GRUPO
# --------------------------------------------------------------
# Médias e participações ponderadas pelo peso amostral, pessoas de 18 a
# 64 anos, para quatro grupos:
#   residentes            residentes estabelecidos
#   migrantes             migrantes recentes (chegaram há menos de 10 anos
#                         de outra microrregião)
#   migrantes distantes   migrantes de pares (o, d) no terço superior da
#                         distância entre estruturas produtivas (script 04);
#                         na apresentação, "pares diferentes"
#   migrantes próximos    os demais migrantes ("pares similares")
# São diferenças brutas, sem controles: refletem também a composição de
# cada grupo (escolaridade, idade etc.).
#
# As linhas seguem a tabela do slide "Residentes e migrantes recentes,
# 2022"; o rendimento médio e a origem no Nordeste são citados no slide
# seguinte.
#
# Entrada: harm2022, tf_dom2022 e dist_od
# Saída:   reports/descritivas/descritivas_2022.csv
# ==============================================================

import pandas as pd
import polars as pl

from config import pasta_interim, pasta_reports
import ferramentas as fe

pasta_saida = pasta_reports / "descritivas"
pasta_saida.mkdir(parents=True, exist_ok=True)

# ------------------------- Linha de pobreza: meio salário mínimo per capita (julho de 2022)
# a mesma régua da proxy de transferências focalizadas (script 05)
salario_minimo_2022 = 1212.0
linha_pobreza = salario_minimo_2022 / 2

# ------------------------- Residentes estabelecidos e migrantes recentes de 18 a 64 anos
colunas = ["d", "o", "id_dom", "peso", "status", "idade", "idade_trab", "educ5", "forca_trab",
           "ocupado", "desocupado", "formal", "rend_trab", "gg_ocup", "ypc_dom"]  # fmt: skip
amostra = pl.read_parquet(pasta_interim / "harm2022.parquet", columns=colunas)
amostra = amostra.filter(pl.col("idade_trab") & pl.col("status").is_in(["estab", "migr_rec"]))
amostra = amostra.join(pl.read_parquet(pasta_interim / "tf_dom2022.parquet"), on="id_dom",
                       how="left")  # fmt: skip

# classificação do par e Grande Região de origem (1º dígito do código), só para migrantes
amostra = amostra.join(pl.read_parquet(pasta_interim / "dist_od.parquet"), on=["o", "d"],
                       how="left")  # fmt: skip
amostra = amostra.with_columns(regiao_o=pl.col("o").str.slice(0, 1).cast(pl.Int8))

# ------------------------- Grupos
migrante = pl.col("status") == "migr_rec"
grupos = {
    "residentes": pl.col("status") == "estab",
    "migrantes": migrante,
    "migrantes_distantes": migrante & pl.col("distante").fill_null(False),
    "migrantes_proximos": migrante & ~pl.col("distante").fill_null(False),
}

# ------------------------- Variáveis: (rótulo, valor, quem entra na média)
# rótulos com "(%)" são participações e saem multiplicados por 100
ocupado = pl.col("ocupado").fill_null(False)
gg = pl.col("gg_ocup")
todos = pl.lit(True)
variaveis = [
    ("Idade média (anos)", pl.col("idade"), todos),
    ("Superior completo (%)", pl.col("educ5") == 4, pl.col("educ5").is_not_null()),
    ("Ocupados, sobre a população (%)", pl.col("ocupado"), pl.col("ocupado").is_not_null()),
    ("Desocupação, sobre a força de trabalho (%)", pl.col("desocupado"),
     pl.col("forca_trab").fill_null(False)),
    ("Formalidade, entre ocupados (%)", pl.col("formal"), ocupado & pl.col("formal").is_not_null()),
    ("Ocupação elementar, grupo 9 da COD (%)", gg == 9, ocupado & gg.is_not_null()),
    ("Ocupação qualificada, grupos 1 a 3 da COD (%)", gg.is_between(1, 3),
     ocupado & gg.is_not_null()),
    (f"Pobreza: renda domiciliar per capita < 1/2 SM, R$ {linha_pobreza:.0f} (%)",
     pl.col("ypc_dom") < linha_pobreza, pl.col("ypc_dom").is_not_null()),
    ("Domicílio com transferência focalizada, TF (%)", pl.col("tf_dom"),
     pl.col("tf_dom").is_not_null()),
    # citados no texto do slide seguinte
    ("Rendimento do trabalho, média (R$ de jul/2022)", pl.col("rend_trab"),
     ocupado & (pl.col("rend_trab") > 0)),
    ("Origem no Nordeste, migrantes (%)", pl.col("regiao_o") == 2, migrante),
]  # fmt: skip

# ------------------------- Médias ponderadas, grupo por grupo
w = pl.col("peso")
resultado = {}
for nome_grupo, filtro in grupos.items():
    g = amostra.filter(filtro)
    valores = {"População representada (milhões)": g["peso"].sum() / 1e6}
    for rotulo, valor, quem in variaveis:
        quem = quem.fill_null(False)
        media = g.select((w * valor.cast(pl.Float64)).filter(quem).sum()
                         / w.filter(quem & valor.is_not_null()).sum()).item()  # fmt: skip
        valores[rotulo] = media * 100 if "(%)" in rotulo else media
    # mediana do rendimento do trabalho
    com_rend = g.filter(ocupado & (pl.col("rend_trab") > 0))
    valores["Rendimento do trabalho, mediana (R$ de jul/2022)"] = fe.quantil_ponderado(
        com_rend["rend_trab"].to_numpy(), com_rend["peso"].to_numpy(), 0.5)
    resultado[nome_grupo] = valores

# ------------------------- Tabela final, na ordem do slide
rotulos = [r for r, _, _ in variaveis]
ordem = (["População representada (milhões)"] + rotulos[:7]
         + ["Rendimento do trabalho, mediana (R$ de jul/2022)"] + rotulos[7:])  # fmt: skip
tabela = pd.DataFrame(resultado).loc[ordem]
tabela.index.name = "variavel"
# entre os residentes, a origem não se aplica
tabela.loc["Origem no Nordeste, migrantes (%)", "residentes"] = None

tabela.round(4).to_csv(pasta_saida / "descritivas_2022.csv", encoding="utf-8-sig")
with pd.option_context("display.width", 200, "display.float_format", "{:,.2f}".format):
    print(tabela.to_string())

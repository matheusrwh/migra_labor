# ==============================================================
# 21 - MAPA DA DISTÂNCIA DE CAPACIDADES EM RELAÇÃO A FLORIANÓPOLIS
# --------------------------------------------------------------
# Para cada microrregião d, mostra D = 1 - cos(omega_ref, omega_d), a
# distância entre a estrutura de emprego por divisão CNAE (2010) da
# microrregião de referência e a de d. A referência é a microrregião de
# Florianópolis (42016: Florianópolis, São José, Palhoça, Biguaçu e mais
# cinco municípios), núcleo da região metropolitana.
#
# Para trocar a referência ou usar a distância ocupacional, mude os
# parâmetros abaixo.
#
# Entrada: descasamento_od.parquet e o shapefile de municípios com o código
#          da microrregião (data/external/microrregioes_..._1990)
# Saída:   reports/figures/mapa_distancia_{referencia}.png e .pdf
# ==============================================================

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import polars as pl

from config import pasta_interim, pasta_reports, raiz

# ------------------------- Parâmetros
referencia = "42016"  # microrregião de Florianópolis
nome_referencia = "Florianópolis"
medida = "D_set"  # "D_set" (setorial) ou "D_ocup" (ocupacional)
corte_distante = 0.215  # terço superior da distância entre os migrantes (script 10)

pasta_saida = pasta_reports / "figures"
pasta_saida.mkdir(parents=True, exist_ok=True)
arquivo_shape = (raiz / "data" / "external" / "microrregioes_e_mesorregioes_geograficas_1990"
                 / "RG2017_micromeso89.shp")  # fmt: skip

# ------------------------- Cores (rampa sequencial azul; destaque laranja para a referência)
superficie = "#fcfcfb"
tinta = "#0b0b0b"
tinta_secundaria = "#52514e"
destaque = "#eb6834"
# faixas de distância; o corte de "distante" (0,215) é uma das fronteiras
limites = [0, 0.05, 0.10, corte_distante, 0.30, 0.40, 0.50, 1.0]
cores = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
rotulos = ["até 0,05", "0,05 a 0,10", "0,10 a 0,215", "0,215 a 0,30", "0,30 a 0,40",
           "0,40 a 0,50", "acima de 0,50"]  # fmt: skip

# ------------------------- Microrregiões: municípios do shapefile agregados por microrregião
municipios = gpd.read_file(arquivo_shape)
micro = municipios.dissolve(by="codmicro", as_index=False, aggfunc="first")
micro = micro[["codmicro", "nomemicro", "UF", "geometry"]]
micro = micro.to_crs("EPSG:5880")  # projeção policônica do Brasil (SIRGAS 2000)
assert len(micro) == 558, f"esperadas 558 microrregiões, há {len(micro)}"

# contorno das UFs, para orientação
ufs = micro.dissolve(by="UF", as_index=False)

# ------------------------- Distância de cada microrregião à referência
pares = pl.read_parquet(pasta_interim / "descasamento_od.parquet")
dist = pares.filter(pl.col("o") == referencia).select(codmicro="d", D=pl.col(medida))
micro = micro.merge(dist.to_pandas(), on="codmicro", how="left")
assert micro.loc[micro["codmicro"] != referencia, "D"].notna().all(), "microrregião sem distância"

# ------------------------- Exemplos para o texto: as mais próximas e as mais distantes
outras = micro[micro["codmicro"] != referencia].sort_values("D")
mais_proximas = ", ".join(f"{n} ({uf})" for n, uf in zip(outras["nomemicro"].head(5),
                                                        outras["UF"].head(5)))  # fmt: skip
mais_distantes = ", ".join(f"{n} ({uf})" for n, uf in zip(outras["nomemicro"].tail(3),
                                                         outras["UF"].tail(3)))  # fmt: skip
uf_sigla = {"11": "RO", "12": "AC", "13": "AM", "14": "RR", "15": "PA", "16": "AP", "17": "TO",
            "21": "MA", "22": "PI", "23": "CE", "24": "RN", "25": "PB", "26": "PE", "27": "AL",
            "28": "SE", "29": "BA", "31": "MG", "32": "ES", "33": "RJ", "35": "SP", "41": "PR",
            "42": "SC", "43": "RS", "50": "MS", "51": "MT", "52": "GO", "53": "DF"}  # fmt: skip
for codigo, sigla in uf_sigla.items():
    mais_proximas = mais_proximas.replace(f"({codigo})", f"({sigla})")
    mais_distantes = mais_distantes.replace(f"({codigo})", f"({sigla})")

# ------------------------- Mapa
fig, ax = plt.subplots(figsize=(8, 8.6), facecolor=superficie)
ax.set_facecolor(superficie)
mapa_cores = ListedColormap(cores)
normalizacao = BoundaryNorm(limites, mapa_cores.N)

# microrregiões coloridas pela distância, com borda fina na cor do fundo
micro[micro["codmicro"] != referencia].plot(
    ax=ax, column="D", cmap=mapa_cores, norm=normalizacao, edgecolor=superficie, linewidth=0.15
)
ufs.boundary.plot(ax=ax, color=tinta_secundaria, linewidth=0.5)

# referência em laranja, com contorno escuro e chamada
ref = micro[micro["codmicro"] == referencia]
ref.plot(ax=ax, color=destaque, edgecolor=tinta, linewidth=0.8)
x, y = ref.geometry.centroid.iloc[0].x, ref.geometry.centroid.iloc[0].y
ax.annotate(f"{nome_referencia}\n(referência)", xy=(x, y), xytext=(x + 7.0e5, y - 2.5e5),
            fontsize=10, color=tinta, ha="left", va="center",
            arrowprops={"arrowstyle": "-", "color": tinta, "linewidth": 0.8})  # fmt: skip

ax.set_axis_off()
ax.set_aspect("equal")

# ------------------------- Título, legenda e notas
fig.text(0.06, 0.965, f"Distância da estrutura produtiva em relação a {nome_referencia}",
         fontsize=14, fontweight="bold", color=tinta, ha="left")  # fmt: skip
nome_medida = "setoriais (divisões CNAE)" if medida == "D_set" else "ocupacionais (COD)"
fig.text(0.06, 0.94, f"1 − cosseno entre as participações {nome_medida} do emprego, 2010; "
         "558 microrregiões", fontsize=10, color=tinta_secundaria, ha="left")  # fmt: skip

itens = [Patch(facecolor=c, edgecolor="none", label=r) for c, r in zip(cores, rotulos)]
itens.append(Patch(facecolor=destaque, edgecolor=tinta, label=f"{nome_referencia} (referência)"))
legenda = ax.legend(handles=itens, title="Distância de capacidades", loc="lower left",
                    frameon=False, fontsize=9, title_fontsize=9.5, labelcolor=tinta)  # fmt: skip
legenda.get_title().set_color(tinta)
legenda._legend_box.align = "left"

fig.text(0.06, 0.092, f"Mais próximas: {mais_proximas}.", fontsize=8.5, color=tinta, ha="left")
fig.text(0.06, 0.070, f"Mais distantes: {mais_distantes}.", fontsize=8.5, color=tinta, ha="left")
fig.text(0.06, 0.018, "A faixa a partir de 0,215 corresponde aos pares classificados como "
         "distantes no estudo (terço superior entre os migrantes de 2012-22).\n"
         "Fonte: Censo Demográfico 2010 (IBGE); malha de microrregiões do IBGE. "
         "Elaboração própria.", fontsize=7.5, color=tinta_secundaria, ha="left")  # fmt: skip

fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.12)
saida = pasta_saida / f"mapa_distancia_{referencia}"
fig.savefig(saida.with_suffix(".png"), dpi=200, facecolor=superficie)
fig.savefig(saida.with_suffix(".pdf"), facecolor=superficie)
print(f"Mapa salvo em {saida}.png e .pdf")
print(f"Mais próximas: {mais_proximas}")
print(f"Mais distantes: {mais_distantes}")

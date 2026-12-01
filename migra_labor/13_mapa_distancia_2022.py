# ==============================================================
# 13 - MAPA DA DISTÂNCIA ENTRE ESTRUTURAS PRODUTIVAS, REFERÊNCIA FLORIANÓPOLIS, 2022
# --------------------------------------------------------------
# Figura do slide "Pares diferentes e similares". Mesma medida do script
# 04, D = 1 - cos(omega_ref, omega_d) sobre as participações por divisão
# CNAE do emprego de 18 a 64 anos, mas com o Censo 2022 no lugar do de
# 2010 (o mapa é ilustrativo; os modelos usam as estruturas de 2010).
#
# O corte de "distante" é recalculado com as distâncias de 2022: terço
# superior entre os migrantes de 2012-22 (com as de 2010, o corte é 0,215).
#
# Paleta divergente: azul para as microrregiões próximas ("similares" no
# slide; quanto mais escuro, mais próxima) e vermelho para as distantes
# ("diferentes"; quanto mais escuro, mais distante). A legenda é uma barra
# com setas para os dois sentidos.
#
# Entrada: harm2022.parquet, fluxos_od.parquet e a malha de microrregiões
#          (config.arquivo_microrregioes)
# Saída:   reports/figures/mapa_distancia_42016_2022_slides.pdf
# ==============================================================

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Circle, Patch
import polars as pl

from config import arquivo_microrregioes, pasta_interim, pasta_reports
import ferramentas as fe

# ------------------------- Parâmetros
referencia = "42016"  # microrregião de Florianópolis
nome_referencia = "Florianópolis"
quantil_distante = 2 / 3  # terço superior da distância entre os migrantes de 2012-22

pasta_saida = pasta_reports / "figures"
pasta_saida.mkdir(parents=True, exist_ok=True)

# ------------------------- Cores: paleta divergente com o corte no centro
# as duas rampas têm a mesma claridade junto ao corte (OKLab L = 0,82) e escurecem
# para as pontas: azul até 0,43 (mais próximas) e vinho, da paleta da apresentação,
# até 0,30 (mais distantes). A referência vai em dourado, fora das duas rampas.
superficie = "#ffffff"
tinta = "#0b0b0b"
contorno_uf = "#8a8784"
azul = ["#1d4f91", "#4a84c9", "#a6c6ec"]  # até 0,05 | 0,05 a 0,10 | 0,10 ao corte
vinho = ["#e3b8bf", "#c27a87", "#8f3b4b", "#4d1822"]  # corte a 0,20 | ... | acima de 0,40
cores = azul + vinho
destaque = "#e8a317"
tamanho_fonte = 16  # no slide, a figura é reduzida a menos da metade

# ------------------------- Distância com o emprego de 2022 (mesma receita do script 04)
colunas = ["d", "peso", "idade_trab", "ocupado", "ativ"]
ocupados22 = pl.read_parquet(pasta_interim / "harm2022.parquet", columns=colunas)
ocupados22 = ocupados22.filter(pl.col("idade_trab") & pl.col("ocupado"))
participacoes = (
    ocupados22.with_columns(div=pl.col("ativ").str.slice(0, 2))
    .filter(pl.col("div").is_not_null() & ~pl.col("div").is_in(["00", "97"]))
    .group_by(r=pl.col("d"), j=pl.col("div")).agg(E=pl.col("peso").sum())
    .with_columns(w=pl.col("E") / pl.col("E").sum().over("r"))
)  # fmt: skip
dist22 = fe.distancia_cosseno(participacoes)
del ocupados22

# ------------------------- Corte de "distante" com as distâncias de 2022
fluxos = pl.read_parquet(pasta_interim / "fluxos_od.parquet")
migrantes = fluxos.filter((pl.col("janela") == "12-22") & (pl.col("M") > 0)).select("o", "d", "M")
migrantes = migrantes.join(dist22, on=["o", "d"])
corte = fe.quantil_ponderado(migrantes["D"].to_numpy(), migrantes["M"].to_numpy(),
                             quantil_distante)  # fmt: skip
print(f"Corte de 'distante' com as distâncias de 2022: {corte:.4f}")

# faixas de distância; o corte de "distante" é uma das fronteiras
limites = [0, 0.05, 0.10, corte, 0.20, 0.30, 0.40, 1.0]
rotulo_corte = f"{corte:.3f}".replace(".", ",")
rotulos_barra = ["0,05", "0,10", rotulo_corte, "0,20", "0,30", "0,40"]

# ------------------------- Microrregiões: municípios da malha agregados por microrregião
municipios = gpd.read_file(arquivo_microrregioes)
micro = municipios.dissolve(by="codmicro", as_index=False, aggfunc="first")
micro = micro[["codmicro", "nomemicro", "UF", "geometry"]]
micro = micro.to_crs("EPSG:5880")  # projeção policônica do Brasil (SIRGAS 2000)
assert len(micro) == 558, f"esperadas 558 microrregiões, há {len(micro)}"
ufs = micro.dissolve(by="UF", as_index=False)  # contorno das UFs, para orientação

# ------------------------- Distância de cada microrregião à referência
dist = dist22.filter(pl.col("o") == referencia).select(codmicro="d", D="D")
micro = micro.merge(dist.to_pandas(), on="codmicro", how="left")
assert micro.loc[micro["codmicro"] != referencia, "D"].notna().all(), "microrregião sem distância"
outras = micro[micro["codmicro"] != referencia]
ref = micro[micro["codmicro"] == referencia]

# ------------------------- Exemplos citados no slide
ordenadas = outras.sort_values("D")
print(f"Mais próximas de {nome_referencia}: {', '.join(ordenadas['nomemicro'].head(5))}")
print(f"Mais distantes: {', '.join(ordenadas['nomemicro'].tail(3))}")
sc = ordenadas[ordenadas["UF"] == "42"][["nomemicro", "D"]].assign(distante=lambda t: t["D"] >= corte)
print(f"Microrregiões de Santa Catarina:\n{sc.round(3).to_string(index=False)}")

# ------------------------- Mapa
mapa_cores = ListedColormap(cores)
normalizacao = BoundaryNorm(limites, mapa_cores.N)

fig = plt.figure(figsize=(7, 8.2), facecolor=superficie)
ax = fig.add_axes([0, 0.2, 1, 0.8])
ax.set_facecolor(superficie)
outras.plot(ax=ax, column="D", cmap=mapa_cores, norm=normalizacao, edgecolor=superficie,
            linewidth=0.15)  # fmt: skip
ufs.boundary.plot(ax=ax, color=contorno_uf, linewidth=0.45)
ref.plot(ax=ax, color=destaque, edgecolor=tinta, linewidth=0.6)
# a microrregião de referência é pequena na escala do país: um anel em volta a localiza
centro = ref.geometry.centroid.iloc[0]
ax.add_patch(Circle((centro.x, centro.y), 1.1e5, facecolor="none", edgecolor=tinta,
                    linewidth=1.4))  # fmt: skip
ax.set_axis_off()
ax.set_aspect("equal")
item = Patch(facecolor=destaque, edgecolor=tinta, linewidth=0.6, label=nome_referencia)
ax.legend(handles=[item], loc="lower left", frameon=False, fontsize=tamanho_fonte,
          labelcolor=tinta, handlelength=1.4, handleheight=1.1)  # fmt: skip

# ------------------------- Legenda: barra divergente com setas para os dois sentidos
cax = fig.add_axes([0.06, 0.09, 0.88, 0.04])
barra = fig.colorbar(ScalarMappable(norm=normalizacao, cmap=mapa_cores), cax=cax,
                     orientation="horizontal", ticks=limites[1:-1])  # fmt: skip
barra.outline.set_visible(False)
cax.tick_params(which="both", length=0, pad=0.35 * tamanho_fonte)
cax.set_xticklabels(rotulos_barra, fontsize=tamanho_fonte, color=tinta)
cax.get_xticklabels()[rotulos_barra.index(rotulo_corte)].set_fontweight("bold")
cax.axvline(corte, color=tinta, linewidth=1.3)

# setas e rótulos (coordenadas do eixo: as 7 faixas têm a mesma largura na barra)
fracao_proximas = len(azul) / len(cores)
y_seta, y_texto = 1.55, 2.0
seta = {"arrowstyle": "-|>", "linewidth": 1.5, "mutation_scale": 1.1 * tamanho_fonte,
        "shrinkA": 0, "shrinkB": 0}  # fmt: skip
cax.annotate("", xy=(0.0, y_seta), xytext=(fracao_proximas - 0.012, y_seta),
             xycoords="axes fraction", arrowprops={**seta, "color": azul[0]})  # fmt: skip
cax.annotate("", xy=(1.0, y_seta), xytext=(fracao_proximas + 0.012, y_seta),
             xycoords="axes fraction", arrowprops={**seta, "color": vinho[-1]})  # fmt: skip
cax.text(fracao_proximas / 2, y_texto, "mais próximas", transform=cax.transAxes,
         ha="center", va="bottom", fontsize=tamanho_fonte, color=tinta)  # fmt: skip
cax.text((1 + fracao_proximas) / 2, y_texto, "mais distantes", transform=cax.transAxes,
         ha="center", va="bottom", fontsize=tamanho_fonte, color=tinta)  # fmt: skip
cax.set_xlabel(f"Distância a {nome_referencia}", fontsize=tamanho_fonte, color=tinta,
               labelpad=0.5 * tamanho_fonte)  # fmt: skip

saida = pasta_saida / f"mapa_distancia_{referencia}_2022_slides.pdf"
fig.savefig(saida, facecolor=superficie, bbox_inches="tight", pad_inches=0.05)
plt.close(fig)
print(f"Mapa salvo em {saida}")

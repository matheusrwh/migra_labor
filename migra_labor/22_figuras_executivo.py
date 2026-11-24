# ==============================================================
# 22 - FIGURA DO RELATÓRIO EXECUTIVO: DISTÂNCIA A FLORIANÓPOLIS POR ESTRATOS
# --------------------------------------------------------------
# Versão do mapa do script 21 para o relatório executivo, organizada pela
# classificação usada nas estimações. Os estratos vêm da distribuição de
# D_set entre os migrantes de 2012-22 (todos os pares do país):
#   próximos   1º tercil e 2º tercil (abaixo do corte de 0,215)
#   distantes  do percentil 66,7 ao 90 e os 10% mais distantes
# Painel (a): cada microrregião colorida pelo estrato da sua distância a
# Florianópolis. Painel (b): a distribuição nacional, com os mesmos estratos.
#
# O título, as notas e a fonte ficam no LaTeX (reports/resultados_executivo.tex).
#
# Entrada: descasamento_od.parquet, fluxos_od.parquet e o shapefile de
#          municípios (data/external/microrregioes_..._1990)
# Saída:   reports/figures/exec_mapa_estratos.pdf e .png
# ==============================================================

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import polars as pl

from config import pasta_interim, pasta_reports, raiz
import ferramentas as fe

# ------------------------- Parâmetros
referencia = "42016"  # microrregião de Florianópolis
nome_referencia = "Florianópolis"
medida = "D_set"

pasta_saida = pasta_reports / "figures"
pasta_saida.mkdir(parents=True, exist_ok=True)
arquivo_shape = (raiz / "data" / "external" / "microrregioes_e_mesorregioes_geograficas_1990"
                 / "RG2017_micromeso89.shp")  # fmt: skip

# ------------------------- Cores: dois polos (azul = próximo, vermelho = distante),
# mais intensos quanto mais longe do corte
superficie = "#ffffff"  # fundo branco, igual ao da página do relatório
tinta = "#0b0b0b"
tinta_secundaria = "#52514e"
cores = ["#256abf", "#9ec5f4", "#f4a582", "#b2302a"]
cor_referencia = tinta
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]

# ------------------------- Estratos: quantis de D entre os migrantes de 2012-22
pares = pl.read_parquet(pasta_interim / "descasamento_od.parquet")
fluxos = pl.read_parquet(pasta_interim / "fluxos_od.parquet")
migrantes = fluxos.filter((pl.col("janela") == "12-22") & (pl.col("M") > 0)).select("o", "d", "M")
migrantes = migrantes.join(pares.select("o", "d", medida), on=["o", "d"])
valores = migrantes[medida].to_numpy()
pesos = migrantes["M"].to_numpy()

p33 = fe.quantil_ponderado(valores, pesos, 1 / 3)
p67 = fe.quantil_ponderado(valores, pesos, 2 / 3)  # corte de "distante" (script 10)
p90 = fe.quantil_ponderado(valores, pesos, 0.9)
limites = [0, p33, p67, p90, np.inf]
print(f"Estratos de {medida}: p33,3 = {p33:.3f}; p66,7 = {p67:.3f}; p90 = {p90:.3f}")


def estrato(x: np.ndarray) -> np.ndarray:
    """Índice do estrato (0 a 3) de cada distância."""
    return np.digitize(x, limites[1:-1])


def numero(x: float) -> str:
    return f"{x:.3f}".replace(".", ",")


# ------------------------- Microrregiões e distância a Florianópolis
municipios = gpd.read_file(arquivo_shape)
micro = municipios.dissolve(by="codmicro", as_index=False, aggfunc="first")
micro = micro[["codmicro", "nomemicro", "UF", "geometry"]].to_crs("EPSG:5880")
assert len(micro) == 558, f"esperadas 558 microrregiões, há {len(micro)}"
ufs = micro.dissolve(by="UF", as_index=False)

dist = pares.filter(pl.col("o") == referencia).select(codmicro="d", D=pl.col(medida))
micro = micro.merge(dist.to_pandas(), on="codmicro", how="left")
outras = micro[micro["codmicro"] != referencia].copy()
assert outras["D"].notna().all(), "microrregião sem distância"
outras["estrato"] = estrato(outras["D"].to_numpy())
contagem = outras["estrato"].value_counts().reindex(range(4), fill_value=0)
print(f"Microrregiões por estrato (distância a {nome_referencia}): {contagem.to_list()}")

# ------------------------- Figura: mapa em cima, distribuição embaixo
fig = plt.figure(figsize=(6.3, 7.9), facecolor=superficie)
ax_mapa = fig.add_axes([0.0, 0.215, 1.0, 0.785])
ax_dist = fig.add_axes([0.09, 0.06, 0.86, 0.13])
for ax in (ax_mapa, ax_dist):
    ax.set_facecolor(superficie)

# (a) mapa
for k in range(4):
    outras[outras["estrato"] == k].plot(ax=ax_mapa, color=cores[k], edgecolor=superficie,
                                        linewidth=0.15)  # fmt: skip
ufs.boundary.plot(ax=ax_mapa, color=tinta_secundaria, linewidth=0.45)
ref = micro[micro["codmicro"] == referencia]
ref.plot(ax=ax_mapa, color=cor_referencia, edgecolor=superficie, linewidth=0.4)
x, y = ref.geometry.centroid.iloc[0].x, ref.geometry.centroid.iloc[0].y
ax_mapa.annotate(f"{nome_referencia}\n(referência)", xy=(x, y), xytext=(x + 6.5e5, y - 2.2e5),
                 fontsize=9, color=tinta, ha="left", va="center",
                 arrowprops={"arrowstyle": "-", "color": tinta, "linewidth": 0.7})  # fmt: skip
ax_mapa.set_axis_off()
ax_mapa.set_aspect("equal")
ax_mapa.text(0.02, 0.98, "(a)", transform=ax_mapa.transAxes, fontsize=10, color=tinta,
             va="top")  # fmt: skip

# legenda desenhada à mão (cabeçalhos dos grupos sem marcador), de cima para baixo
rotulos = [f"1º tercil: até {numero(p33)}", f"2º tercil: {numero(p33)} a {numero(p67)}",
           f"p66,7 a p90: {numero(p67)} a {numero(p90)}", f"10% mais distantes: acima de {numero(p90)}"]  # fmt: skip
linhas = [("titulo", f"Distância a {nome_referencia} (nº de microrregiões)", None),
          ("grupo", "Próximos (dois terços inferiores dos migrantes)", None),
          ("item", f"{rotulos[0]} ({contagem[0]})", cores[0]),
          ("item", f"{rotulos[1]} ({contagem[1]})", cores[1]),
          ("grupo", "Distantes (terço superior dos migrantes)", None),
          ("item", f"{rotulos[2]} ({contagem[2]})", cores[2]),
          ("item", f"{rotulos[3]} ({contagem[3]})", cores[3]),
          ("espaco", "", None),
          ("item", f"{nome_referencia} (referência)", cor_referencia)]  # fmt: skip
y = 0.335
for tipo, texto, cor in linhas:
    if tipo == "item":
        ax_mapa.add_patch(Rectangle((0.03, y - 0.009), 0.035, 0.018, facecolor=cor,
                                    transform=ax_mapa.transAxes, clip_on=False))  # fmt: skip
        ax_mapa.text(0.075, y, texto, transform=ax_mapa.transAxes, fontsize=8, color=tinta,
                     va="center")  # fmt: skip
    elif tipo != "espaco":
        ax_mapa.text(0.03 if tipo == "grupo" else 0.02, y, texto, transform=ax_mapa.transAxes,
                     fontsize=8.5 if tipo == "titulo" else 8, color=tinta, va="center",
                     fontweight="normal" if tipo == "titulo" else "bold")  # fmt: skip
    y -= 0.031 if tipo != "espaco" else 0.012

# (b) distribuição de D entre os migrantes de 2012-22, com os mesmos estratos;
# classes de 0,02 com uma das bordas no corte de "distante"
largura = 0.02
bordas = p67 + largura * np.arange(-np.ceil(p67 / largura), np.ceil((valores.max() - p67) / largura) + 1)
bordas[0] = 0.0
massa, _ = np.histogram(valores, bins=bordas, weights=pesos)
massa = 100 * massa / pesos.sum()
centros = (bordas[:-1] + bordas[1:]) / 2
ax_dist.bar(bordas[:-1], massa, width=np.diff(bordas) * 0.9, align="edge",
            color=[cores[k] for k in estrato(centros)], linewidth=0)  # fmt: skip
ax_dist.axvline(p67, color=tinta, linewidth=0.9, linestyle="--")
ax_dist.text(p67 + 0.01, massa.max() * 0.95, f"corte de “distante”: {numero(p67)}\n"
             "(terço superior dos migrantes)", fontsize=8, color=tinta, va="top")  # fmt: skip
ax_dist.set_xlim(0, min(1.0, bordas[-1]))
ax_dist.set_xlabel(f"Distância setorial entre origem e destino ($D_{{od}}$)", fontsize=8.5,
                   color=tinta)  # fmt: skip
ax_dist.set_ylabel("% dos migrantes", fontsize=8.5, color=tinta)
ax_dist.tick_params(labelsize=8, colors=tinta_secundaria, length=2)
ax_dist.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
for lado in ("top", "right"):
    ax_dist.spines[lado].set_visible(False)
for lado in ("left", "bottom"):
    ax_dist.spines[lado].set_color("#c3c2b7")
ax_dist.text(-0.085, 1.18, "(b)", transform=ax_dist.transAxes, fontsize=10, color=tinta,
             va="top")  # fmt: skip

saida = pasta_saida / "exec_mapa_estratos"
fig.savefig(saida.with_suffix(".pdf"), facecolor=superficie)
fig.savefig(saida.with_suffix(".png"), dpi=200, facecolor=superficie)
print(f"Figura salva em {saida}.pdf e .png")

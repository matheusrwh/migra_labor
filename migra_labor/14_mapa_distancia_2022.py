# ==============================================================
# 14 - MAPA DA DISTÂNCIA ENTRE ESTRUTURAS PRODUTIVAS, REFERÊNCIA FLORIANÓPOLIS, 2022
# --------------------------------------------------------------
# Figura do relatório executivo. Mesma medida do script 04,
# D = 1 - cos(omega_ref, omega_d) sobre as participações por divisão CNAE
# do emprego de 18 a 64 anos, mas com o Censo 2022 no lugar do de 2010.
#
# O corte de "distante" é recalculado com as distâncias de 2022: terço
# superior entre os migrantes de 2012-22 (com as de 2010, o corte é 0,215).
#
# Paleta divergente: azul para as microrregiões próximas (quanto mais escuro,
# mais próxima) e vermelho para as distantes (quanto mais escuro, mais
# distante); a legenda é uma barra com setas para os dois sentidos.
#
# Três versões:
#   completa      título, legenda, exemplos e fonte
#   minimalista   só o mapa e a legenda (relatório executivo)
#   slides        a minimalista com letras maiores
#
# Entrada: harm2022.parquet, fluxos_od.parquet e a malha de microrregiões
#          (config.arquivo_microrregioes)
# Saída:   dist_od_2022.parquet (interim);
#          reports/figures/mapa_distancia_{referencia}_2022{,_min,_slides}.png e .pdf
# ==============================================================

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Circle, Patch
import numpy as np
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
tinta_secundaria = "#52514e"
contorno_uf = "#8a8784"
azul = ["#1d4f91", "#4a84c9", "#a6c6ec"]  # até 0,05 | 0,05 a 0,10 | 0,10 ao corte
vinho = ["#e3b8bf", "#c27a87", "#8f3b4b", "#4d1822"]  # corte a 0,20 | ... | acima de 0,40
cores = azul + vinho
destaque = "#e8a317"

# ------------------------- Distância de capacidades com o emprego de 2022 (como no script 04)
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
dist22.write_parquet(pasta_interim / "dist_od_2022.parquet")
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
rotulos = ["até 0,05", "0,05 a 0,10", f"0,10 a {rotulo_corte}", f"{rotulo_corte} a 0,20",
           "0,20 a 0,30", "0,30 a 0,40", "acima de 0,40"]  # fmt: skip

# ------------------------- Microrregiões: municípios do shapefile agregados por microrregião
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

# quantas microrregiões em cada faixa (conferência)
faixas = pl.Series(outras["D"]).cut(limites[1:-1], labels=rotulos)
print(f"Microrregiões por faixa:\n{faixas.value_counts().sort(by=faixas.name)}")

# ------------------------- Exemplos para o texto: as mais próximas e as mais distantes
uf_sigla = {"11": "RO", "12": "AC", "13": "AM", "14": "RR", "15": "PA", "16": "AP", "17": "TO",
            "21": "MA", "22": "PI", "23": "CE", "24": "RN", "25": "PB", "26": "PE", "27": "AL",
            "28": "SE", "29": "BA", "31": "MG", "32": "ES", "33": "RJ", "35": "SP", "41": "PR",
            "42": "SC", "43": "RS", "50": "MS", "51": "MT", "52": "GO", "53": "DF"}  # fmt: skip
ordenadas = outras.sort_values("D")
mais_proximas = ", ".join(f"{n} ({uf_sigla[uf]})" for n, uf in zip(ordenadas["nomemicro"].head(5),
                                                                  ordenadas["UF"].head(5)))  # fmt: skip
mais_distantes = ", ".join(f"{n} ({uf_sigla[uf]})" for n, uf in zip(ordenadas["nomemicro"].tail(3),
                                                                   ordenadas["UF"].tail(3)))  # fmt: skip

# ------------------------- Mapa (comum às três versões)
mapa_cores = ListedColormap(cores)
normalizacao = BoundaryNorm(limites, mapa_cores.N)
rotulos_barra = ["0,05", "0,10", rotulo_corte, "0,20", "0,30", "0,40"]

# a microrregião de referência é pequena na escala do país: um anel em volta a localiza
centro = ref.geometry.centroid.iloc[0]
raio_anel = 1.1e5  # metros


def desenhar_mapa(ax):
    """Microrregiões coloridas pela distância, contorno das UFs e a referência em destaque."""
    ax.set_facecolor(superficie)
    outras.plot(ax=ax, column="D", cmap=mapa_cores, norm=normalizacao,
                edgecolor=superficie, linewidth=0.15)  # fmt: skip
    ufs.boundary.plot(ax=ax, color=contorno_uf, linewidth=0.45)
    ref.plot(ax=ax, color=destaque, edgecolor=tinta, linewidth=0.6)
    ax.add_patch(Circle((centro.x, centro.y), raio_anel, facecolor="none", edgecolor=tinta,
                        linewidth=1.4))  # fmt: skip
    ax.set_axis_off()
    ax.set_aspect("equal")


def legenda_referencia(ax, rotulo, tamanho):
    """Item único da legenda dentro do mapa: a microrregião de referência."""
    item = Patch(facecolor=destaque, edgecolor=tinta, linewidth=0.6, label=rotulo)
    ax.legend(handles=[item], loc="lower left", frameon=False, fontsize=tamanho,
              labelcolor=tinta, handlelength=1.4, handleheight=1.1)  # fmt: skip


def legenda_barra(fig, retangulo, tamanho):
    """Barra divergente sob o mapa, com as faixas na ordem da distância.

    Acima da barra, uma seta azul aponta para as faixas mais próximas e uma vermelha
    para as mais distantes; o corte entre próximas e distantes vem marcado e em negrito.
    """
    cax = fig.add_axes(retangulo)
    barra = fig.colorbar(ScalarMappable(norm=normalizacao, cmap=mapa_cores), cax=cax,
                         orientation="horizontal", ticks=limites[1:-1])  # fmt: skip
    barra.outline.set_visible(False)
    cax.tick_params(which="both", length=0, pad=0.35 * tamanho)
    cax.set_xticklabels(rotulos_barra, fontsize=tamanho, color=tinta)
    cax.get_xticklabels()[rotulos_barra.index(rotulo_corte)].set_fontweight("bold")
    cax.axvline(corte, color=tinta, linewidth=1.3)

    # setas e rótulos (coordenadas do eixo: as 7 faixas têm a mesma largura na barra)
    fracao_proximas = len(azul) / len(cores)
    y_seta, y_texto = 1.55, 2.0
    seta = {"arrowstyle": "-|>", "linewidth": 1.5, "mutation_scale": 1.1 * tamanho,
            "shrinkA": 0, "shrinkB": 0}  # fmt: skip
    cax.annotate("", xy=(0.0, y_seta), xytext=(fracao_proximas - 0.012, y_seta),
                 xycoords="axes fraction", arrowprops={**seta, "color": azul[0]})  # fmt: skip
    cax.annotate("", xy=(1.0, y_seta), xytext=(fracao_proximas + 0.012, y_seta),
                 xycoords="axes fraction", arrowprops={**seta, "color": vinho[-1]})  # fmt: skip
    cax.text(fracao_proximas / 2, y_texto, "mais próximas", transform=cax.transAxes,
             ha="center", va="bottom", fontsize=tamanho, color=tinta)  # fmt: skip
    cax.text((1 + fracao_proximas) / 2, y_texto, "mais distantes", transform=cax.transAxes,
             ha="center", va="bottom", fontsize=tamanho, color=tinta)  # fmt: skip
    cax.set_xlabel(f"Distância a {nome_referencia}", fontsize=tamanho, color=tinta,
                   labelpad=0.5 * tamanho)  # fmt: skip


def salvar(fig, saida, dpi):
    fig.savefig(saida.with_suffix(".png"), dpi=dpi, facecolor=superficie, bbox_inches="tight",
                pad_inches=0.05)  # fmt: skip
    fig.savefig(saida.with_suffix(".pdf"), facecolor=superficie, bbox_inches="tight",
                pad_inches=0.05)  # fmt: skip
    plt.close(fig)


# ------------------------- Versão completa
fig = plt.figure(figsize=(8, 9.7), facecolor=superficie)
ax = fig.add_axes([0.02, 0.215, 0.96, 0.70])
desenhar_mapa(ax)
# a chamada parte da borda do anel, na direção do rótulo
deslocamento = np.array([7.0e5, -2.5e5])
borda = np.array([centro.x, centro.y]) + raio_anel * deslocamento / np.linalg.norm(deslocamento)
ax.annotate(f"{nome_referencia}\n(referência)", xy=tuple(borda),
            xytext=(centro.x + deslocamento[0], centro.y + deslocamento[1]),
            fontsize=10, color=tinta, ha="left", va="center",
            arrowprops={"arrowstyle": "-", "color": tinta, "linewidth": 0.8})  # fmt: skip
legenda_barra(fig, [0.14, 0.15, 0.72, 0.022], 10)

fig.text(0.06, 0.965, f"Distância da estrutura produtiva em relação a {nome_referencia}, 2022",
         fontsize=14, fontweight="bold", color=tinta, ha="left")  # fmt: skip
fig.text(0.06, 0.942, "1 − cosseno entre as participações setoriais (divisões CNAE) do emprego, "
         "2022; 558 microrregiões", fontsize=10, color=tinta_secundaria, ha="left")  # fmt: skip
fig.text(0.06, 0.068, f"Mais próximas: {mais_proximas}.", fontsize=8.5, color=tinta, ha="left")
fig.text(0.06, 0.048, f"Mais distantes: {mais_distantes}.", fontsize=8.5, color=tinta, ha="left")
fig.text(0.06, 0.008, f"Em azul, as microrregiões próximas; em vermelho, as distantes, a partir de "
         f"{rotulo_corte}: o terço superior da distância entre os migrantes\nde 2012-22, medida com "
         "as estruturas de 2022 (com as de 2010, o corte é 0,215). Fonte: Censo Demográfico 2022 "
         "(IBGE). Elaboração própria.", fontsize=7.5, color=tinta_secundaria, ha="left")  # fmt: skip
saida = pasta_saida / f"mapa_distancia_{referencia}_2022"
salvar(fig, saida, 200)

# ------------------------- Versão minimalista (relatório): só o mapa e a legenda
fig = plt.figure(figsize=(7, 7.9), facecolor=superficie)
ax = fig.add_axes([0, 0.17, 1, 0.83])
desenhar_mapa(ax)
legenda_referencia(ax, f"{nome_referencia} (referência)", 11)
legenda_barra(fig, [0.1, 0.08, 0.8, 0.03], 11)
saida_min = pasta_saida / f"mapa_distancia_{referencia}_2022_min"
salvar(fig, saida_min, 250)

# ------------------------- Versão para slides: a mesma, com letras maiores
# no slide a figura é reduzida a menos da metade
fig = plt.figure(figsize=(7, 8.2), facecolor=superficie)
ax = fig.add_axes([0, 0.2, 1, 0.8])
desenhar_mapa(ax)
legenda_referencia(ax, nome_referencia, 16)
legenda_barra(fig, [0.06, 0.09, 0.88, 0.04], 16)
saida_slides = pasta_saida / f"mapa_distancia_{referencia}_2022_slides"
salvar(fig, saida_slides, 250)

print(f"Mapas salvos em {saida}, {saida_min} e {saida_slides} (.png/.pdf)")
print(f"Mais próximas: {mais_proximas}")
print(f"Mais distantes: {mais_distantes}")

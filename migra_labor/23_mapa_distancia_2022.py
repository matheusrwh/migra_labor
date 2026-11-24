# ==============================================================
# 23 - MAPA DA DISTÂNCIA DE CAPACIDADES EM RELAÇÃO A FLORIANÓPOLIS, 2022
# --------------------------------------------------------------
# Mesma medida do script 21, D = 1 - cos(omega_ref, omega_d) sobre as
# participações por divisão CNAE do emprego de 18 a 64 anos, mas com o
# Censo 2022 no lugar do de 2010 (mesma receita do script 04).
#
# O corte de "distante" é recalculado com as distâncias de 2022: terço
# superior entre os migrantes de 2012-22 (com as de 2010, o corte é 0,215).
#
# Duas versões, nas cores da apresentação da proposta (paleta "vinho"):
#   completa      título, legenda, exemplos e fonte
#   minimalista   só o mapa e a legenda
#
# Entrada: harm2022.parquet, fluxos_od.parquet e o shapefile de municípios
#          (data/external/microrregioes_..._1990)
# Saída:   dist_od_2022.parquet (interim);
#          reports/figures/mapa_distancia_{referencia}_2022.png e .pdf
#          reports/figures/mapa_distancia_{referencia}_2022_min.png e .pdf
# ==============================================================

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Circle, Patch
import numpy as np
import polars as pl

from config import pasta_interim, pasta_reports, raiz
import ferramentas as fe

# ------------------------- Parâmetros
referencia = "42016"  # microrregião de Florianópolis
nome_referencia = "Florianópolis"
quantil_distante = 2 / 3  # terço superior da distância entre os migrantes de 2012-22

pasta_saida = pasta_reports / "figures"
pasta_saida.mkdir(parents=True, exist_ok=True)
arquivo_shape = (raiz / "data" / "external" / "microrregioes_e_mesorregioes_geograficas_1990"
                 / "RG2017_micromeso89.shp")  # fmt: skip

# ------------------------- Cores: rampa sequencial na paleta "vinho" da apresentação
# do rosa quase branco (fundo do rodapé, F2E6E8) ao vinho escuro; a 6ª faixa é a
# cor principal dos slides (7A2E3A). A referência vai em azul-petróleo, fora da rampa.
superficie = "#ffffff"
tinta = "#0b0b0b"
tinta_secundaria = "#52514e"
contorno_uf = "#8a8784"
cores = ["#f3e7e9", "#e6c7cc", "#d6a2ab", "#c27a87", "#a85566", "#7a2e3a", "#4d1822"]
destaque = "#14505c"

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
municipios = gpd.read_file(arquivo_shape)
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

# ------------------------- Mapa (comum às duas versões)
mapa_cores = ListedColormap(cores)
normalizacao = BoundaryNorm(limites, mapa_cores.N)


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
    ax.add_patch(Circle((centro.x, centro.y), raio_anel, facecolor="none", edgecolor=destaque,
                        linewidth=1.6))  # fmt: skip
    ax.set_axis_off()
    ax.set_aspect("equal")


def itens_legenda():
    itens = [Patch(facecolor=c, edgecolor="none", label=r) for c, r in zip(cores, rotulos)]
    itens.append(Patch(facecolor=destaque, edgecolor=tinta, linewidth=0.6,
                       label=f"{nome_referencia} (referência)"))  # fmt: skip
    return itens


def legenda(ax, tamanho, tamanho_titulo):
    leg = ax.legend(handles=itens_legenda(), title="Distância de capacidades", loc="lower left",
                    frameon=False, fontsize=tamanho, title_fontsize=tamanho_titulo,
                    labelcolor=tinta, handlelength=1.6, handleheight=1.1)  # fmt: skip
    leg.get_title().set_color(tinta)
    leg._legend_box.align = "left"


# ------------------------- Versão completa
fig, ax = plt.subplots(figsize=(8, 8.6), facecolor=superficie)
desenhar_mapa(ax)
# a chamada parte da borda do anel, na direção do rótulo
deslocamento = np.array([7.0e5, -2.5e5])
borda = np.array([centro.x, centro.y]) + raio_anel * deslocamento / np.linalg.norm(deslocamento)
ax.annotate(f"{nome_referencia}\n(referência)", xy=tuple(borda),
            xytext=(centro.x + deslocamento[0], centro.y + deslocamento[1]),
            fontsize=10, color=tinta, ha="left", va="center",
            arrowprops={"arrowstyle": "-", "color": tinta, "linewidth": 0.8})  # fmt: skip
legenda(ax, 9, 9.5)

fig.text(0.06, 0.965, f"Distância da estrutura produtiva em relação a {nome_referencia}, 2022",
         fontsize=14, fontweight="bold", color=tinta, ha="left")  # fmt: skip
fig.text(0.06, 0.94, "1 − cosseno entre as participações setoriais (divisões CNAE) do emprego, "
         "2022; 558 microrregiões", fontsize=10, color=tinta_secundaria, ha="left")  # fmt: skip
fig.text(0.06, 0.092, f"Mais próximas: {mais_proximas}.", fontsize=8.5, color=tinta, ha="left")
fig.text(0.06, 0.070, f"Mais distantes: {mais_distantes}.", fontsize=8.5, color=tinta, ha="left")
fig.text(0.06, 0.018, f"A faixa a partir de {rotulo_corte} é o terço superior da distância "
         "entre os migrantes de 2012-22, medida com as estruturas de 2022\n"
         "(com as de 2010, o corte é 0,215). Fonte: Censo Demográfico 2022 (IBGE); malha de "
         "microrregiões do IBGE. Elaboração própria.", fontsize=7.5, color=tinta_secundaria,
         ha="left")  # fmt: skip

fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.12)
saida = pasta_saida / f"mapa_distancia_{referencia}_2022"
fig.savefig(saida.with_suffix(".png"), dpi=200, facecolor=superficie)
fig.savefig(saida.with_suffix(".pdf"), facecolor=superficie)
plt.close(fig)

# ------------------------- Versão minimalista: só o mapa e a legenda
fig, ax = plt.subplots(figsize=(7, 7), facecolor=superficie)
desenhar_mapa(ax)
legenda(ax, 9, 9.5)
fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
saida_min = pasta_saida / f"mapa_distancia_{referencia}_2022_min"
fig.savefig(saida_min.with_suffix(".png"), dpi=250, facecolor=superficie, bbox_inches="tight",
            pad_inches=0.05)  # fmt: skip
fig.savefig(saida_min.with_suffix(".pdf"), facecolor=superficie, bbox_inches="tight",
            pad_inches=0.05)  # fmt: skip
plt.close(fig)

print(f"Mapas salvos em {saida}.png/.pdf e {saida_min}.png/.pdf")
print(f"Mais próximas: {mais_proximas}")
print(f"Mais distantes: {mais_distantes}")

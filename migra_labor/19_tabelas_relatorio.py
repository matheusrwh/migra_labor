# ==============================================================
# 19 - TABELAS LATEX DO RELATÓRIO DE RESULTADOS
# --------------------------------------------------------------
# Cada tabela vira um fragmento (só as linhas; cabeçalho e notas ficam no
# .tex do relatório), gravado em reports/tabelas/. Assim nenhum
# coeficiente é transcrito à mão.
#
# Entrada: CSVs de reports/bloco_a, bloco_b, descasamento e variantes
# Saída:   reports/tabelas/tab_*.tex
# ==============================================================

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats

from config import pasta_dicionarios, pasta_interim, pasta_reports

pasta_a = pasta_reports / "bloco_a"
pasta_b = pasta_reports / "bloco_b"
pasta_d = pasta_reports / "descasamento"
pasta_tabelas = pasta_reports / "tabelas"
pasta_tabelas.mkdir(parents=True, exist_ok=True)

nomes_a = {"formalidade": "Formalidade", "ln_rend": "Log rend. (aj.)",
           "ocupacao": "Ocupação", "tf": "TF"}  # fmt: skip
nomes_b = {"ocupado": "Ocupado", "formal": "Formal", "ocup_formal_pop": "Ocupado formal",
           "ln_rend": "Log do rendimento", "elementar": "Ocup. elementar",
           "sobreeduc": "Sobre-educação", "tf": "Domicílio com TF",
           "bf": "Domicílio com BF"}  # fmt: skip


# ------------------------- Funções de formatação
def num(x, d=3):
    """Número com vírgula decimal e sinal de menos do LaTeX; ausente vira ---."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "---"
    s = f"{abs(x):,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"$-${s}" if x < 0 and round(abs(x), d) > 0 else s


def estrelas(p):
    if p is None or np.isnan(p):
        return ""
    return "$^{***}$" if p < 0.01 else "$^{**}$" if p < 0.05 else "$^{*}$" if p < 0.1 else ""


def celula(coef, ep, p=None, d=3):
    """coef com estrelas e erro-padrão entre parênteses."""
    return f"{num(coef, d)}{estrelas(p) if p is not None else ''} ({num(ep, d)})"


def valor_p(coef, ep):
    return float(2 * stats.norm.sf(abs(coef / ep)))


def inteiro(x):
    return f"{int(x):,}".replace(",", ".")


def beta(m):
    return r"$\beta_L$" if m == "m_L" else r"$\beta_H$"


def escrever(nome, linhas):
    (pasta_tabelas / nome).write_text("\n".join(linhas).strip() + "\n", encoding="utf-8")


# ------------------------- Nome de cada microrregião: o município mais populoso (2010)
dicionario = pd.read_excel(pasta_dicionarios / "migra_munic_cd_2010.xls", header=None, dtype=str)
nome_municipio = {}
minusculas = {"de", "da", "do", "das", "dos", "e"}
for codigo, nome in zip(dicionario[2].str.strip(), dicionario[1].str.strip()):
    if isinstance(codigo, str) and isinstance(nome, str):
        # caixa de título com preposições em minúscula (Guarantã do Norte)
        partes = nome.lower().split()
        nome_municipio[codigo] = " ".join(p if i and p in minusculas else p.capitalize()
                                          for i, p in enumerate(partes))  # fmt: skip
xw = pl.read_parquet(pasta_interim / "xw_mun.parquet")
populacao = pl.read_parquet(pasta_interim / "harm2010.parquet", columns=["mun_res", "peso"])
populacao = populacao.group_by("mun_res").agg(P=pl.col("peso").sum())
mais_populoso = xw.join(populacao, left_on="mun", right_on="mun_res")
mais_populoso = mais_populoso.sort("P", descending=True).group_by("unidade").agg(pl.col("mun").first())
nome_unidade = {u: nome_municipio.get(m, m)
                for u, m in zip(mais_populoso["unidade"], mais_populoso["mun"])}  # fmt: skip

# ==============================================================
# BLOCO A
# ==============================================================
# ------------------------- Primeiros estágios
fs = pd.read_csv(pasta_a / "a2_primeiro_estagio.csv").set_index("endogena")
linhas = []
for m, rotulo in (("m_L", "$m^L_d$"), ("m_H", "$m^H_d$")):
    r = fs.loc[m]
    linhas.append(f"{rotulo} & {celula(r.coef_Z_L, r.ep_Z_L, valor_p(r.coef_Z_L, r.ep_Z_L))} & "
                  f"{celula(r.coef_Z_H, r.ep_Z_H, valor_p(r.coef_Z_H, r.ep_Z_H))} & "
                  f"{num(r.F_instrumentos, 1)} & {num(r.F_SW, 1)} & {num(r.R2_parcial, 3)} \\\\")
linhas.append(f"\\multicolumn{{6}}{{@{{}}l}}{{Cragg--Donald: {num(fs['cragg_donald'].iloc[0], 1)}}} \\\\")  # noqa: E501
escrever("tab_primeiro_estagio.tex", linhas)

# ------------------------- MQO, forma reduzida, 2SLS, AKM e Anderson-Rubin
res = pd.read_csv(pasta_a / "a1_a4_resultados.csv")
akm = pd.read_csv(pasta_a / "diag_akm_ar.csv").set_index(["desfecho", "variavel"])
linhas = []
paineis = (("todos", "Painel A: todos os residentes estabelecidos"),
           ("educ_baixa", "Painel B: residentes estabelecidos de baixa escolaridade"))  # fmt: skip
for g, titulo in paineis:
    linhas.append(f"\\addlinespace[2pt]\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{titulo}}}}} \\\\")
    for nome, rotulo in nomes_a.items():
        sub = res[(res.grupo == g) & (res.nome == nome)]
        for j, (m, z) in enumerate((("m_L", "Z_L"), ("m_H", "Z_H"))):
            o = sub[(sub.spec == "A1_MQO") & (sub.variavel == m)].iloc[0]
            f = sub[(sub.spec == "A3_forma_reduzida") & (sub.variavel == z)].iloc[0]
            t = sub[(sub.spec == "A4_2SLS_Card") & (sub.variavel == m)].iloc[0]
            if g == "todos":
                k = akm.loc[(nome, m)]
                lo, hi = k.AR_95.split(" (")[0].strip("[]").split(", ")
                extra = f"{celula(k.coef_sem_LOO, k.ep_AKM, k.p_AKM)} & [{num(float(lo))}; {num(float(hi))}]"  # noqa: E501
            else:
                extra = "--- & ---"
            rot = f"\\multirow{{2}}{{*}}{{{rotulo}}}" if j == 0 else ""
            linhas.append(f"{rot} & {beta(m)} & {celula(o.coef, o.ep, o.p)} & "
                          f"{celula(f.coef, f.ep, f.p)} & {celula(t.coef, t.ep, t.p)} & {extra} \\\\")
        tt = sub[sub.spec == "A4_2SLS_Card"].iloc[0]
        linhas.append(f"& \\multicolumn{{6}}{{@{{}}l}}{{$p$ ($\\beta_L=\\beta_H$): "
                      f"{num(tt.wald_LH_p)}; $p$ Durbin--Wu--Hausman: {num(tt.dwh_p)}}} \\\\")
escrever("tab_bloco_a.tex", linhas)

# ------------------------- Pesos de Rotemberg (desfecho: ocupação)
rot = pd.read_csv(pasta_a / "diag_rotemberg.csv", dtype={"origem": str})
rot = rot[rot.desfecho == "dy_ocupacao_todos"]
cx = pd.read_parquet(pasta_interim / "complexidade_micro.parquet").set_index("d")
linhas = []
for g in ("L", "H"):
    r = rot[rot.grupo == g]
    negativos = r.loc[r.alpha < 0, "alpha"].sum()
    linhas.append(f"\\addlinespace[2pt]\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{Grupo {g}: soma dos "
                  f"pesos negativos {num(negativos, 2)}}}}} \\\\")  # fmt: skip
    for _, x in r.nlargest(5, "alpha").iterrows():
        nome = nome_unidade.get(x.origem, x.origem).replace("&", "\\&")
        linhas.append(f"{x.origem} & {nome} & {num(cx.loc[x.origem, 'eci'], 2)} & "
                      f"{num(x.alpha, 3)} & {num(x.beta_o, 3)} \\\\")  # fmt: skip
escrever("tab_rotemberg.tex", linhas)

# ------------------------- Balanceamento
bal = pd.read_csv(pasta_a / "diag_balanceamento.csv")
linhas = [f"{r.variavel.replace('aj.', 'ajust.')} & {num(r.coef_Z_L_dp)}{estrelas(r.p_Z_L)} & "
          f"{num(r.coef_Z_H_dp)}{estrelas(r.p_Z_H)} & {num(r.p_conjunto)} \\\\"
          for _, r in bal.iterrows()]  # fmt: skip
escrever("tab_balanceamento.tex", linhas)

# ------------------------- Regras de decisão
regras = pd.read_csv(pasta_a / "diag_regras.csv")
colunas = regras.columns[2:]
linhas = []
for nome, rotulo in nomes_a.items():
    for m in ("m_L", "m_H"):
        r = regras[(regras.desfecho == nome) & (regras.variavel == m)].iloc[0]
        valores = " & ".join(str(r[c]).replace(".", ",").replace("-", "$-$") for c in colunas)
        linhas.append(f"{rotulo if m == 'm_L' else ''} & {beta(m)} & {valores} \\\\")
escrever("tab_regras.tex", linhas)

# ==============================================================
# BLOCO B
# ==============================================================
# ------------------------- B1
b1 = pd.read_csv(pasta_b / "b1.csv").set_index(["desfecho", "ano"])
linhas = []
for y, rotulo in nomes_b.items():
    partes = []
    for ano in (2010, 2022):
        if (y, ano) not in b1.index:
            partes += ["---"] * 3
            continue
        r = b1.loc[(y, ano)]
        partes += [celula(r.theta_L, r.ep_L, valor_p(r.theta_L, r.ep_L)),
                   celula(r.theta_H, r.ep_H, valor_p(r.theta_H, r.ep_H)),
                   celula(r.L_menos_H, r.ep_dif, r.p_dif)]  # fmt: skip
    linhas.append(f"{rotulo} & " + " & ".join(partes) + " \\\\")
n10 = b1.xs(2010, level="ano").loc["ocupado", "n"]
n22 = b1.xs(2022, level="ano").loc["ocupado", "n"]
linhas.append(f"\\addlinespace[2pt]\\multicolumn{{7}}{{@{{}}l}}{{Observações (ocupado): "
              f"{inteiro(n10)} em 2010; {inteiro(n22)} em 2022}} \\\\")  # fmt: skip
escrever("tab_b1.tex", linhas)

# ------------------------- B2
b2 = pd.read_csv(pasta_b / "b2.csv").query("cluster == 'd'").set_index(["desfecho", "ano"])
linhas = []
for y, rotulo in nomes_b.items():
    partes = []
    for ano in (2010, 2022):
        if (y, ano) not in b2.index:
            partes += ["---"] * 2
            continue
        r = b2.loc[(y, ano)]
        partes += [celula(r.eci_o_coef, r.eci_o_ep, r.eci_o_p, 4),
                   celula(r.D_od_coef, r.D_od_ep, r.D_od_p, 3)]  # fmt: skip
    linhas.append(f"{rotulo} & " + " & ".join(partes) + " \\\\")
escrever("tab_b2.tex", linhas)

# ------------------------- B3
b3 = pd.read_csv(pasta_b / "b3.csv")
linhas = []
for y in ("ln_rend", "elementar", "sobreeduc", "formal", "ocupado"):
    for ano in (2010, 2022):
        s = b3[(b3.desfecho == y) & (b3.ano == ano)].set_index(["grupo", "faixa"])
        valores = [celula(s.loc[(g, f), "coef"], s.loc[(g, f), "ep"],
                          valor_p(s.loc[(g, f), "coef"], s.loc[(g, f), "ep"]))
                   for g in "LH" for f in ("0-1", "2-4", "5-9")]  # fmt: skip
        linhas.append(f"{nomes_b[y] if ano == 2010 else ''} & {ano} & " + " & ".join(valores) + " \\\\")  # noqa: E501
escrever("tab_b3.tex", linhas)

# ------------------------- B5
resumo = pd.read_csv(pasta_b / "b5_resumo.csv")
eci = pd.read_csv(pasta_b / "b5_eci.csv").set_index(["ano", "desfecho", "espec"])
linhas = []
for ano in (2010, 2022):
    for g in ("L", "H"):
        r = resumo[(resumo.ano == ano) & (resumo.grupo == g)].iloc[0]
        linhas.append(f"{ano} & {g} & {int(r.origens)} & {num(r.sel_medio)} & "
                      f"{num(r.sel_educ_medio)} & {num(100 * r.share_sel_positiva, 1)}\\% \\\\")
linhas.append("\\midrule")
for ano in (2010, 2022):
    partes = []
    for y in ("sel", "sel_educ"):
        for espec in ("sem_ef", "ef_regiao"):
            r = eci.loc[(ano, y, espec)]
            partes.append(celula(r.coef_eci, r.ep_eci, valor_p(r.coef_eci, r.ep_eci), 4))
    linhas.append(f"\\multicolumn{{2}}{{@{{}}l}}{{ECI$_o$, {ano}}} & " + " & ".join(partes) + " \\\\")  # noqa: E501
escrever("tab_b5.tex", linhas)

# ------------------------- B6
grupos_b6 = pd.read_csv(pasta_b / "b6_grupos.csv").set_index("grupo_o")
coef_b6 = pd.read_csv(pasta_b / "b6_coef.csv").set_index(["espec", "variavel"])
linhas = [f"Taxa de retorno, origens ${k}$ & \\multicolumn{{2}}{{c}}{{"
          f"{num(100 * grupos_b6.loc[k, 'taxa_retorno'], 1)}\\% "
          f"({inteiro(grupos_b6.loc[k, 'corredores'])} corredores)}} \\\\" for k in ("L", "H")]
linhas.append("\\midrule")
for v, rotulo in (("eci_o", "ECI$_o$"), ("eci_d", "ECI$_d$"), ("D", "$D_{od}$")):
    partes = []
    for espec in ("sem_ef", "ef_regiao"):
        r = coef_b6.loc[(espec, v)]
        partes.append(celula(r.coef, r.ep, valor_p(r.coef, r.ep), 4))
    linhas.append(f"{rotulo} & " + " & ".join(partes) + " \\\\")
escrever("tab_b6.tex", linhas)

# ------------------------- B7
b7 = pd.read_csv(pasta_b / "b7_substituicao.csv").set_index("grupo")
linhas = []
for g in ("L", "H"):
    r = b7.loc[g]
    linhas.append(f"Migrantes {g} & {inteiro(r.celulas)} & "
                  f"{celula(r.mqo_x, r.mqo_x_ep, valor_p(r.mqo_x, r.mqo_x_ep))} & "
                  f"{celula(r['2sls_x'], r['2sls_x_ep'], valor_p(r['2sls_x'], r['2sls_x_ep']))} & "
                  f"{num(r.F_SW_min, 1)} \\\\")  # fmt: skip
e = b7.loc["empilhado"]
linhas.append(f"\\addlinespace[2pt]\\multicolumn{{5}}{{@{{}}l}}{{Teste "
              f"$-1/\\sigma_L=-1/\\sigma_H$ (empilhado): $p$ = {num(e.mqo_p_igual)} (MQO); "
              f"{num(e['2sls_p_igual'])} (2SLS)}} \\\\")  # fmt: skip
escrever("tab_b7.tex", linhas)

# ==============================================================
# DESCASAMENTO
# ==============================================================
medidas = {"set": "$D^{set}_{od}$", "ocup": "$D^{ocup}_{od}$"}

# ------------------------- Medidas
corr = pd.read_csv(pasta_d / "medidas_correlacoes.csv", index_col=0)
dist = pd.read_csv(pasta_d / "medidas_distribuicao.csv").set_index("medida")
far = pd.read_csv(pasta_d / "medidas_distantes.csv").set_index("grupo")
linhas = ["\\multicolumn{5}{@{}l}{\\textit{Painel A: correlação entre pares, ponderada pelos "
          "migrantes de 2012--22}} \\\\",
          "& $D^{ocup}_{od}$ & $(\\mathrm{ECI}_d-\\mathrm{ECI}_o)^+$ & ECI$_o$ & ECI$_d$ \\\\"]
for x, rotulo in medidas.items():
    r = corr.loc[f"D_{x}"]
    linhas.append(f"{rotulo} & {num(r.D_ocup, 2) if x == 'set' else '---'} & {num(r.gap, 2)} & "
                  f"{num(r.eci_o, 2)} & {num(r.eci_d, 2)} \\\\")  # fmt: skip
linhas += ["\\addlinespace[3pt]\\multicolumn{5}{@{}l}{\\textit{Painel B: distribuição entre os "
           "migrantes de 2012--22}} \\\\", "& p10 & Mediana & p90 & Corte de ``distante'' \\\\"]
for x, rotulo in medidas.items():
    r = dist.loc[x]
    linhas.append(f"{rotulo} & {num(r.p10)} & {num(r.p50)} & {num(r.p90)} & {num(r.corte)} \\\\")
linhas += ["\\addlinespace[3pt]\\multicolumn{5}{@{}l}{\\textit{Painel C: participação dos pares "
           "distantes entre os migrantes de 2012--22}} \\\\",
           "& Origens $L$ & Origens $H$ & Todos & \\\\"]
for x, rotulo in medidas.items():
    valores = [f"{num(100 * far.loc[g, x], 1)}\\%" for g in ("L", "H", "todos")]
    linhas.append(f"{rotulo} & " + " & ".join(valores) + " & \\\\")
escrever("tab_desc_medidas.tex", linhas)

# ------------------------- Bloco A por distância (todos os residentes)
res = pd.read_csv(pasta_d / "a_resultados.csv").query("grupo == 'todos'")
fs = pd.read_csv(pasta_d / "a_primeiro_estagio.csv").set_index(["especificacao", "endogena"])


def coef_akm(especificacao, desfecho, variavel):
    """'coef (ep) & p AKM' de uma linha de a_resultados."""
    r = res[(res.especificacao == especificacao) & (res.desfecho == desfecho)
            & (res.variavel == variavel)].iloc[0]  # fmt: skip
    return f"{celula(r.coef, r.ep, r.p)} & {num(r.p_AKM, 2)}"


linhas = ["\\multicolumn{8}{@{}l}{\\textit{Painel A: influxos de pares distantes e próximos}} \\\\"]
for y, rotulo in nomes_a.items():
    for j, k in enumerate(("far", "near")):
        valores = [coef_akm(f"dicotomica_{x}", y, f"m_{k}_{x}") for x in medidas]
        rot = f"\\multirow{{2}}{{*}}{{{rotulo}}}" if j == 0 else ""
        nome_coef = "$\\beta_{dist}$" if k == "far" else "$\\beta_{prox}$"
        linhas.append(f"{rot} & {nome_coef} & " + " & ".join(valores) + " & --- & --- \\\\")
    wald = [num(res[(res.especificacao == f"dicotomica_{x}") & (res.desfecho == y)
                    & (res.variavel == f"m_far_{x}")].iloc[0].wald_p, 2) for x in medidas]  # fmt: skip
    linhas.append(f"& \\multicolumn{{7}}{{@{{}}l}}{{$p$ ($\\beta_{{dist}}=\\beta_{{prox}}$): "
                  f"{wald[0]} (setorial); {wald[1]} (ocupacional)}} \\\\")  # fmt: skip
f_sw = "; ".join(f"{num(fs.loc[(f'dicotomica_{x}', f'm_far_{x}'), 'F_SW'], 1)} e "
                 f"{num(fs.loc[(f'dicotomica_{x}', f'm_near_{x}'), 'F_SW'], 1)} ({n})"
                 for x, n in (("set", "setorial"), ("ocup", "ocupacional")))  # fmt: skip
linhas.append(f"\\multicolumn{{8}}{{@{{}}l}}{{$F$ de Sanderson--Windmeijer (distante e "
              f"próximo): {f_sw}}} \\\\")  # fmt: skip
linhas.append("\\addlinespace[3pt]\\multicolumn{8}{@{}l}{\\textit{Painel B: influxo ponderado "
              "pela distância (coeficiente $\\gamma$ de $mD_d$, com o influxo total $m_d$)}} \\\\")
for y, rotulo in nomes_a.items():
    valores = [coef_akm(f"continua_{x}", y, f"mD_{x}") for x in medidas]
    valores.append(coef_akm("continua_gap", y, "mG"))
    linhas.append(f"{rotulo} & $\\gamma$ & " + " & ".join(valores) + " \\\\")
f_sw = "; ".join(f"{num(fs.loc[(f'continua_{x}', v), 'F_SW'], 1)} ({n})"
                 for x, v, n in (("set", "mD_set", "setorial"), ("ocup", "mD_ocup", "ocupacional"),
                                 ("gap", "mG", "hiato")))  # fmt: skip
linhas.append(f"\\multicolumn{{8}}{{@{{}}l}}{{$F$ de Sanderson--Windmeijer de $mD_d$: {f_sw}}} \\\\")
escrever("tab_desc_a.tex", linhas)

# ------------------------- B1 por distância, ao lado de L - H
b1d = pd.read_csv(pasta_d / "b1d.csv").set_index(["desfecho", "ano", "medida"])
linhas = []
for y, rotulo in nomes_b.items():
    partes = []
    for ano in (2010, 2022):
        if (y, ano) not in b1.index:
            partes += ["---"] * 3
            continue
        partes += [celula(b1d.loc[(y, ano, x), "far_menos_near"], b1d.loc[(y, ano, x), "ep_dif"],
                          b1d.loc[(y, ano, x), "p_dif"]) for x in medidas]  # fmt: skip
        r = b1.loc[(y, ano)]
        partes.append(celula(r.L_menos_H, r.ep_dif, r.p_dif))
    linhas.append(f"{rotulo} & " + " & ".join(partes) + " \\\\")
escrever("tab_desc_b1.tex", linhas)

# ------------------------- Nível e distância juntos
b1x = pd.read_csv(pasta_d / "b1x.csv").set_index(["desfecho", "ano"])
contrastes = ("L: distante - próximo", "H: distante - próximo", "próximo: L - H",
              "distante: L - H")  # fmt: skip
linhas = []
for y in ("ln_rend", "elementar", "sobreeduc", "ocupado", "formal"):
    for ano in (2010, 2022):
        r = b1x.loc[(y, ano)]
        valores = [celula(r[k], r[f"{k} ep"], r[f"{k} p"]) for k in contrastes]
        linhas.append(f"{nomes_b[y] if ano == 2010 else ''} & {ano} & " + " & ".join(valores) + " \\\\")  # noqa: E501
escrever("tab_desc_b1x.tex", linhas)

# ------------------------- B2 por distância
b2d = pd.read_csv(pasta_d / "b2d.csv").set_index(["ano", "desfecho", "espec"])
colunas = [("ef_origem_set", "z_D_set"), ("ef_origem_ocup", "z_D_ocup"), ("ef_regiao", "z_eci_o"),
           ("ef_regiao", "z_D_set"), ("ef_regiao", "z_D_ocup")]  # fmt: skip
linhas = []
for ano in (2010, 2022):
    linhas.append(f"\\addlinespace[2pt]\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{ano}}}}} \\\\")
    for y, rotulo in nomes_b.items():
        if (ano, y, "ef_regiao") not in b2d.index:
            continue
        valores = [celula(b2d.loc[(ano, y, e), f"{v}_coef"], b2d.loc[(ano, y, e), f"{v}_ep"],
                          b2d.loc[(ano, y, e), f"{v}_p"], 4) for e, v in colunas]  # fmt: skip
        linhas.append(f"{rotulo} & " + " & ".join(valores) + " \\\\")
escrever("tab_desc_b2.tex", linhas)

# ------------------------- B3 por distância
b3d = pd.read_csv(pasta_d / "b3d.csv")
linhas = []
for y in ("ln_rend", "elementar", "sobreeduc", "ocupado"):
    for ano in (2010, 2022):
        s = b3d[(b3d.desfecho == y) & (b3d.ano == ano)].set_index(["grupo", "faixa"])
        valores = [celula(s.loc[(g, f), "coef"], s.loc[(g, f), "ep"],
                          valor_p(s.loc[(g, f), "coef"], s.loc[(g, f), "ep"]))
                   for g in "FN" for f in ("0-1", "2-4", "5-9")]  # fmt: skip
        linhas.append(f"{nomes_b[y] if ano == 2010 else ''} & {ano} & " + " & ".join(valores) + " \\\\")  # noqa: E501
escrever("tab_desc_b3.tex", linhas)

# ------------------------- Seleção, retorno e substituição por distância
b5d = pd.read_csv(pasta_d / "b5d.csv").set_index(["ano", "variavel", "espec"])
b6d = pd.read_csv(pasta_d / "b6d.csv").set_index("variavel")
b7d = pd.read_csv(pasta_d / "b7d.csv").set_index("grupo")
efeitos = {"ef_origem": "EF de origem", "ef_origem_destino": "EF de origem e de destino"}
rotulo_z = {"z_D_set": "$D^{set}_{od}$", "z_D_ocup": "$D^{ocup}_{od}$"}
linhas = ["\\multicolumn{4}{@{}l}{\\textit{Painel A: seleção por corredor (log do salário "
          "previsto dos migrantes)}} \\\\", "& 2010 & 2022 & \\\\"]
for z, rz in rotulo_z.items():
    for ef, rotulo_ef in efeitos.items():
        valores = [celula(b5d.loc[(a, z, ef), f"{z}_coef"], b5d.loc[(a, z, ef), f"{z}_ep"],
                          b5d.loc[(a, z, ef), f"{z}_p"], 4) for a in (2010, 2022)]  # fmt: skip
        linhas.append(f"{rz}, {rotulo_ef} & " + " & ".join(valores) + " & \\\\")
linhas += ["\\addlinespace[3pt]\\multicolumn{4}{@{}l}{\\textit{Painel B: taxa de retorno por "
           "corredor (EF de origem e de destino)}} \\\\",
           "& Coeficiente & Corredores & Taxa média \\\\"]
for z, rz in rotulo_z.items():
    r = b6d.loc[z]
    linhas.append(f"{rz} & {celula(r[f'{z}_coef'], r[f'{z}_ep'], r[f'{z}_p'], 4)} & "
                  f"{inteiro(r.n)} & {num(100 * r.taxa_media, 1)}\\% \\\\")  # fmt: skip
linhas += ["\\addlinespace[3pt]\\multicolumn{4}{@{}l}{\\textit{Painel C: resposta do salário "
           "relativo à oferta relativa ($-1/\\sigma$)}} \\\\", "& MQO & 2SLS & Células \\\\"]
for g, rg in (("far", "Migrantes de pares distantes"), ("near", "Migrantes de pares próximos")):
    r = b7d.loc[g]
    mqo_x, mqo_ep = float(r.mqo_x), float(r.mqo_x_ep)
    tsls_x, tsls_ep = float(r["2sls_x"]), float(r["2sls_x_ep"])
    linhas.append(f"{rg} & {celula(mqo_x, mqo_ep, valor_p(mqo_x, mqo_ep))} & "
                  f"{celula(tsls_x, tsls_ep, valor_p(tsls_x, tsls_ep))} & "
                  f"{inteiro(float(r.celulas))} \\\\")  # fmt: skip
e = b7d.loc["empilhado"]
linhas.append(f"$p$ (distantes = próximos) & {num(float(e.mqo_p_igual))} & "
              f"{num(float(e['2sls_p_igual']))} & \\\\")  # fmt: skip
escrever("tab_desc_b567.tex", linhas)

# ==============================================================
# SENSIBILIDADE À UNIDADE ESPACIAL
# ==============================================================
comparacao = pd.read_csv(pasta_reports / "variantes" / "comparacao.csv")
comparacao = comparacao.set_index(["bloco", "resultado"])
selecionados = [("A4 (AKM)", f"{y} {m}") for y in nomes_a for m in ("m_L", "m_H")]
selecionados += [("B1 L-H", f"{y} {a}") for y in ("ln_rend", "elementar", "sobreeduc")
                 for a in (2010, 2022)]  # fmt: skip
selecionados += [("B1 L-H", "tf 2022")]
selecionados += [("B2 eci_o", "ln_rend 2022"), ("B2 D_od", "ln_rend 2022"), ("B2 eci_o", "tf 2022")]
selecionados += [("B6", v) for v in ("eci_o", "eci_d", "D")]
selecionados += [("B7 -1/sigma", g) for g in ("L", "H")] + [("B7 teste L=H", "p")]
rotulo_bloco = {"A4 (AKM)": "A4", "B1 L-H": "B1, $\\theta_L-\\theta_H$", "B2 eci_o": "B2, ECI$_o$",
                "B2 D_od": "B2, $D_{od}$", "B6": "B6", "B7 -1/sigma": "B7, $-1/\\sigma$",
                "B7 teste L=H": "B7"}  # fmt: skip
rotulo_resultado = {
    **{f"{y} {m}": f"{nomes_a[y]}, {beta(m)}" for y in nomes_a for m in ("m_L", "m_H")},
    **{f"{y} {a}": f"{nomes_b[y]}, {a}" for y in ("ln_rend", "elementar", "sobreeduc")
       for a in (2010, 2022)},
    "ln_rend 2022": "Log do rendimento, 2022", "tf 2022": "Domicílio com TF, 2022",
    "eci_o": "ECI$_o$", "eci_d": "ECI$_d$", "D": "$D_{od}$", "L": "grupo $L$",
    "H": "grupo $H$", "p": "$p$ ($L=H$)",
}  # fmt: skip
linhas = []
for bloco, resultado in selecionados:
    r = comparacao.loc[(bloco, str(resultado))]
    valores = []
    for v in ("micro", "pend10", "pend05"):
        c, p = r[f"coef_{v}"], r[f"p_{v}"]
        valores.append(num(p) if np.isnan(c) else f"{num(c)} [{num(p, 2)}]")
    muda = "sim" if (r.muda_significancia or r.muda_sinal) else "não"
    linhas.append(f"{rotulo_bloco[bloco]} & {rotulo_resultado[str(resultado)]} & "
                  + " & ".join(valores) + f" & {muda} \\\\")
escrever("tab_variantes.tex", linhas)

print(f"Tabelas salvas em {pasta_tabelas}")

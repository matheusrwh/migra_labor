"""Tabelas LaTeX do relatório de resultados, geradas a partir dos CSVs de reports/.

Cada tabela vira um fragmento (tabular com cabeçalho e notas fica no .tex do relatório),
gravado em reports/tabelas/. Assim nenhum coeficiente é transcrito à mão.
"""

from pathlib import Path

from loguru import logger
import numpy as np
import pandas as pd
import polars as pl
import typer

from migra_labor.config import DICS_DIR, INTERIM_DATA_DIR, REPORTS_DIR

app = typer.Typer()

NOMES_A = {"formalidade": "Formalidade", "ln_rend": "Log rend. (aj.)",
           "ocupacao": "Ocupação", "tf": "TF"}  # fmt: skip
NOMES_B = {"ocupado": "Ocupado", "formal": "Formal",
           "ocup_formal_pop": "Ocupado formal", "ln_rend": "Log do rendimento",
           "elementar": "Ocup. elementar", "sobreeduc": "Sobre-educação",
           "tf": "Domicílio com TF", "bf": "Domicílio com BF"}  # fmt: skip
VARIANTES = {"micro": "558 microrregiões", "pend10": "Pendularidade 10\\%",
             "pend05": "Pendularidade 5\\%"}  # fmt: skip


def beta(m: str) -> str:
    return r"$\beta_L$" if m == "m_L" else r"$\beta_H$"


def inteiro(x: float) -> str:
    return f"{int(x):,}".replace(",", ".")


def nome_proprio(s: str) -> str:
    """Caixa de título com preposições em minúscula (Guarantã do Norte)."""
    minus = {"de", "da", "do", "das", "dos", "e"}
    partes = s.lower().split()
    return " ".join(p if i and p in minus else p.capitalize() for i, p in enumerate(partes))


def num(x: float, d: int = 3) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "---"
    s = f"{abs(x):,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"$-${s}" if x < 0 and round(abs(x), d) > 0 else s


def stars(p: float) -> str:
    if p is None or np.isnan(p):
        return ""
    return "$^{***}$" if p < 0.01 else "$^{**}$" if p < 0.05 else "$^{*}$" if p < 0.1 else ""


def cell(c: float, e: float, p: float | None = None, d: int = 3) -> str:
    return f"{num(c, d)}{stars(p) if p is not None else ''} ({num(e, d)})"


def pval(c: float, e: float) -> float:
    from scipy import stats

    return float(2 * stats.norm.sf(abs(c / e)))


def write(path: Path, body: str) -> None:
    path.write_text(body.strip() + "\n", encoding="utf-8")


def unit_names(interim: Path) -> dict[str, str]:
    """Nome da unidade: município mais populoso (2010) da unidade."""
    raw = pd.read_excel(DICS_DIR / "migra_munic_cd_2010.xls", header=None, dtype=str)
    nomes = {c: nome_proprio(n) for c, n in zip(raw[2].str.strip(), raw[1].str.strip())
             if isinstance(c, str) and isinstance(n, str)}  # fmt: skip
    xw = pl.read_parquet(interim / "xw_mun.parquet")
    pop = (
        pl.scan_parquet(interim / "harm2010.parquet").group_by("mun_res")
        .agg(P=pl.col("peso").sum()).collect()
    )  # fmt: skip
    top = (
        xw.join(pop, left_on="mun", right_on="mun_res").sort("P", descending=True)
        .group_by("unidade").agg(pl.col("mun").first())
    )  # fmt: skip
    return {u: nomes.get(m, m) for u, m in zip(top["unidade"], top["mun"])}


def bloco_a(a: Path, out: Path, nomes: dict[str, str]) -> None:
    fs = pd.read_csv(a / "a2_primeiro_estagio.csv").set_index("endogena")
    lines = []
    for m, lab in (("m_L", "$m^L_d$"), ("m_H", "$m^H_d$")):
        r = fs.loc[m]
        lines.append(f"{lab} & {cell(r.coef_Z_L, r.ep_Z_L, pval(r.coef_Z_L, r.ep_Z_L))} & "
                     f"{cell(r.coef_Z_H, r.ep_Z_H, pval(r.coef_Z_H, r.ep_Z_H))} & "
                     f"{num(r.F_instrumentos, 1)} & {num(r.F_SW, 1)} & {num(r.R2_parcial, 3)} \\\\")  # fmt: skip # noqa: E501
    lines.append(f"\\multicolumn{{6}}{{@{{}}l}}{{Cragg--Donald: "
                 f"{num(fs['cragg_donald'].iloc[0], 1)}}} \\\\")  # fmt: skip
    write(out / "tab_primeiro_estagio.tex", "\n".join(lines))

    res = pd.read_csv(a / "a1_a4_resultados.csv")
    akm = pd.read_csv(a / "diag_akm_ar.csv").set_index(["desfecho", "variavel"])
    lines = []
    for g, titulo in (("todos", "Painel A: todos os residentes estabelecidos"),
                      ("educ_baixa", "Painel B: residentes estabelecidos de baixa escolaridade")):  # fmt: skip # noqa: E501
        lines.append(f"\\addlinespace[2pt]\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{titulo}}}}} \\\\")
        for nome, lab in NOMES_A.items():
            sub = res[(res.grupo == g) & (res.nome == nome)]
            for j, (m, z) in enumerate((("m_L", "Z_L"), ("m_H", "Z_H"))):
                get = lambda spec, v: sub[(sub.spec == spec) & (sub.variavel == v)].iloc[0]  # noqa: E731
                o, f, t = get("A1_MQO", m), get("A3_forma_reduzida", z), get("A4_2SLS_Card", m)
                if g == "todos":
                    k = akm.loc[(nome, m)]
                    lo, hi = k.AR_95.split(" (")[0].strip("[]").split(", ")
                    ar = f"[{num(float(lo))}; {num(float(hi))}]"
                    extra = f"{cell(k.coef_sem_LOO, k.ep_AKM, k.p_AKM)} & {ar}"
                else:
                    extra = "--- & ---"
                rot = (f"\\multirow{{2}}{{*}}{{{lab}}}" if j == 0 else "")
                lines.append(f"{rot} & {beta(m)} & "
                             f"{cell(o.coef, o.ep, o.p)} & {cell(f.coef, f.ep, f.p)} & "
                             f"{cell(t.coef, t.ep, t.p)} & {extra} \\\\")  # fmt: skip
            tt = sub[sub.spec == "A4_2SLS_Card"].iloc[0]
            lines.append(f"& \\multicolumn{{6}}{{@{{}}l}}{{$p$ ($\\beta_L=\\beta_H$): "
                         f"{num(tt.wald_LH_p)}; $p$ Durbin--Wu--Hausman: {num(tt.dwh_p)}}} \\\\")  # fmt: skip # noqa: E501
    write(out / "tab_bloco_a.tex", "\n".join(lines))

    rot = pd.read_csv(a / "diag_rotemberg.csv", dtype={"origem": str})
    rot = rot[rot.desfecho == "dy_ocupacao_todos"]
    cx = pd.read_parquet(INTERIM_DATA_DIR / "complexidade_micro.parquet").set_index("d")
    lines = []
    for g in ("L", "H"):
        r = rot[rot.grupo == g]
        neg = r.loc[r.alpha < 0, "alpha"].sum()
        lines.append(f"\\addlinespace[2pt]\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{Grupo {g}: soma dos "
                     f"pesos negativos {num(neg, 2)}}}}} \\\\")  # fmt: skip
        for _, x in r.nlargest(5, "alpha").iterrows():
            nm = nomes.get(x.origem, x.origem).replace("&", "\\&")
            lines.append(f"{x.origem} & {nm} & {num(cx.loc[x.origem, 'eci'], 2)} & "
                         f"{num(x.alpha, 3)} & {num(x.beta_o, 3)} \\\\")  # fmt: skip
    write(out / "tab_rotemberg.tex", "\n".join(lines))

    bal = pd.read_csv(a / "diag_balanceamento.csv")
    lines = [f"{r.variavel.replace('aj.', 'ajust.')} & {num(r.coef_Z_L_dp)}{stars(r.p_Z_L)} & "
             f"{num(r.coef_Z_H_dp)}{stars(r.p_Z_H)} & {num(r.p_conjunto)} \\\\"
             for _, r in bal.iterrows()]  # fmt: skip
    write(out / "tab_balanceamento.tex", "\n".join(lines))

    reg = pd.read_csv(a / "diag_regras.csv")
    cols = reg.columns[2:]
    lines = []
    for nome, lab in NOMES_A.items():
        for m in ("m_L", "m_H"):
            r = reg[(reg.desfecho == nome) & (reg.variavel == m)].iloc[0]
            vals = " & ".join(str(r[c]).replace(".", ",").replace("-", "$-$") for c in cols)
            lines.append(f"{lab if m == 'm_L' else ''} & {beta(m)} & {vals} \\\\")
    write(out / "tab_regras.tex", "\n".join(lines))
    logger.info(f"Especificações das regras de decisão: {list(cols)}")


def bloco_b(b: Path, out: Path) -> None:
    b1 = pd.read_csv(b / "b1.csv").set_index(["desfecho", "ano"])
    lines = []
    for y, lab in NOMES_B.items():
        parts = []
        for ano in (2010, 2022):
            if (y, ano) not in b1.index:
                parts += ["---"] * 3
                continue
            r = b1.loc[(y, ano)]
            parts += [cell(r.theta_L, r.ep_L, pval(r.theta_L, r.ep_L)),
                      cell(r.theta_H, r.ep_H, pval(r.theta_H, r.ep_H)),
                      cell(r.L_menos_H, r.ep_dif, r.p_dif)]  # fmt: skip
        lines.append(f"{lab} & " + " & ".join(parts) + " \\\\")
    n = b1.xs(2010, level="ano").loc["ocupado", "n"], b1.xs(2022, level="ano").loc["ocupado", "n"]
    lines.append(f"\\addlinespace[2pt]\\multicolumn{{7}}{{@{{}}l}}{{Observações "
                 f"(ocupado): {inteiro(n[0])} em 2010; {inteiro(n[1])} em 2022}} \\\\")  # fmt: skip
    write(out / "tab_b1.tex", "\n".join(lines))

    b2 = pd.read_csv(b / "b2.csv").query("cluster == 'd'").set_index(["desfecho", "ano"])
    lines = []
    for y, lab in NOMES_B.items():
        parts = []
        for ano in (2010, 2022):
            if (y, ano) not in b2.index:
                parts += ["---"] * 2
                continue
            r = b2.loc[(y, ano)]
            parts += [cell(r.eci_o_coef, r.eci_o_ep, r.eci_o_p, 4),
                      cell(r.D_od_coef, r.D_od_ep, r.D_od_p, 3)]  # fmt: skip
        lines.append(f"{lab} & " + " & ".join(parts) + " \\\\")
    write(out / "tab_b2.tex", "\n".join(lines))

    b3 = pd.read_csv(b / "b3.csv")
    lines = []
    for y in ("ln_rend", "elementar", "sobreeduc", "formal", "ocupado"):
        for ano in (2010, 2022):
            s = b3[(b3.desfecho == y) & (b3.ano == ano)].set_index(["grupo", "faixa"])
            vals = [cell(s.loc[(g, f), "coef"], s.loc[(g, f), "ep"],
                         pval(s.loc[(g, f), "coef"], s.loc[(g, f), "ep"]))
                    for g in "LH" for f in ("0-1", "2-4", "5-9")]  # fmt: skip
            lab = NOMES_B[y] if ano == 2010 else ""
            lines.append(f"{lab} & {ano} & " + " & ".join(vals) + " \\\\")
    write(out / "tab_b3.tex", "\n".join(lines))

    res = pd.read_csv(b / "b5_resumo.csv")
    eci = pd.read_csv(b / "b5_eci.csv").set_index(["ano", "desfecho", "espec"])
    lines = []
    for ano in (2010, 2022):
        for g in ("L", "H"):
            r = res[(res.ano == ano) & (res.grupo == g)].iloc[0]
            lines.append(f"{ano} & {g} & {int(r.origens)} & {num(r.sel_medio)} & "
                         f"{num(r.sel_educ_medio)} & {num(100 * r.share_sel_positiva, 1)}\\% \\\\")  # fmt: skip # noqa: E501
    lines.append("\\midrule")
    for ano in (2010, 2022):
        parts = []
        for y in ("sel", "sel_educ"):
            for esp in ("sem_ef", "ef_regiao"):
                r = eci.loc[(ano, y, esp)]
                parts.append(cell(r.coef_eci, r.ep_eci, pval(r.coef_eci, r.ep_eci), 4))
        lines.append(f"\\multicolumn{{2}}{{@{{}}l}}{{ECI$_o$, {ano}}} & " + " & ".join(parts) + " \\\\")  # noqa: E501
    write(out / "tab_b5.tex", "\n".join(lines))

    g = pd.read_csv(b / "b6_grupos.csv").set_index("grupo_o")
    co = pd.read_csv(b / "b6_coef.csv").set_index(["espec", "variavel"])
    lines = [f"Taxa de retorno, origens ${k}$ & \\multicolumn{{2}}{{c}}{{"
             f"{num(100 * g.loc[k, 'taxa_retorno'], 1)}\\% ({inteiro(g.loc[k, 'corredores'])} "
             "corredores)} \\\\" for k in ("L", "H")] + ["\\midrule"]  # fmt: skip
    for v, lab in (("eci_o", "ECI$_o$"), ("eci_d", "ECI$_d$"), ("D", "$D_{od}$")):
        parts = []
        for esp in ("sem_ef", "ef_regiao"):
            r = co.loc[(esp, v)]
            parts.append(cell(r.coef, r.ep, pval(r.coef, r.ep), 4))
        lines.append(f"{lab} & " + " & ".join(parts) + " \\\\")
    write(out / "tab_b6.tex", "\n".join(lines))

    b7 = pd.read_csv(b / "b7_substituicao.csv").set_index("grupo")
    lines = []
    for g in ("L", "H"):
        r = b7.loc[g]
        lines.append(f"Migrantes {g} & {inteiro(r.celulas)} & "
                     f"{cell(r.mqo_x, r.mqo_x_ep, pval(r.mqo_x, r.mqo_x_ep))} & "
                     f"{cell(r['2sls_x'], r['2sls_x_ep'], pval(r['2sls_x'], r['2sls_x_ep']))} & "
                     f"{num(r.F_SW_min, 1)} \\\\")  # fmt: skip
    e = b7.loc["empilhado"]
    lines.append(f"\\addlinespace[2pt]\\multicolumn{{5}}{{@{{}}l}}{{Teste "
                 f"$-1/\\sigma_L=-1/\\sigma_H$ (empilhado): $p$ = {num(e.mqo_p_igual)} (MQO); "
                 f"{num(e['2sls_p_igual'])} (2SLS)}} \\\\")  # fmt: skip
    write(out / "tab_b7.tex", "\n".join(lines))


def descasamento(c: Path, b: Path, out: Path) -> None:
    """Tabelas da Seção de descasamento (reports/descasamento)."""
    medidas = {"set": "$D^{set}_{od}$", "ocup": "$D^{ocup}_{od}$"}

    corr = pd.read_csv(c / "medidas_correlacoes.csv", index_col=0)
    dist = pd.read_csv(c / "medidas_distribuicao.csv").set_index("medida")
    far = pd.read_csv(c / "medidas_distantes.csv").set_index("grupo")
    lines = ["\\multicolumn{5}{@{}l}{\\textit{Painel A: correlação entre pares, ponderada pelos "
             "migrantes de 2012--22}} \\\\",
             "& $D^{ocup}_{od}$ & $(\\mathrm{ECI}_d-\\mathrm{ECI}_o)^+$ & ECI$_o$ & ECI$_d$ \\\\"]  # fmt: skip
    for x, lab in medidas.items():
        r = corr.loc[f"D_{x}"]
        lines.append(f"{lab} & {num(r.D_ocup, 2) if x == 'set' else '---'} & {num(r.gap, 2)} & "
                     f"{num(r.eci_o, 2)} & {num(r.eci_d, 2)} \\\\")  # fmt: skip
    lines += ["\\addlinespace[3pt]\\multicolumn{5}{@{}l}{\\textit{Painel B: distribuição entre os "
              "migrantes de 2012--22}} \\\\", "& p10 & Mediana & p90 & Corte de ``distante'' \\\\"]
    for x, lab in medidas.items():
        r = dist.loc[x]
        lines.append(f"{lab} & {num(r.p10)} & {num(r.p50)} & {num(r.p90)} & {num(r.corte)} \\\\")
    lines += ["\\addlinespace[3pt]\\multicolumn{5}{@{}l}{\\textit{Painel C: participação dos pares "
              "distantes entre os migrantes de 2012--22}} \\\\",
              "& Origens $L$ & Origens $H$ & Todos & \\\\"]  # fmt: skip
    for x, lab in medidas.items():
        v = [f"{num(100 * far.loc[g, x], 1)}\\%" for g in ("L", "H", "todos")]
        lines.append(f"{lab} & " + " & ".join(v) + " & \\\\")
    write(out / "tab_desc_medidas.tex", "\n".join(lines))

    # Bloco A: dicotômica e contínua, todos os residentes
    res = pd.read_csv(c / "a_resultados.csv").query("grupo == 'todos'")
    fs = pd.read_csv(c / "a_primeiro_estagio.csv").set_index(["especificacao", "endogena"])
    get = lambda e, y, v: res[(res.especificacao == e) & (res.desfecho == y)  # noqa: E731
                              & (res.variavel == v)].iloc[0]
    par = lambda r: f"{cell(r.coef, r.ep, r.p)} & {num(r.p_AKM, 2)}"  # noqa: E731
    lines = ["\\multicolumn{8}{@{}l}{\\textit{Painel A: influxos de pares distantes e próximos}} \\\\"]
    for y, lab in NOMES_A.items():
        for j, k in enumerate(("far", "near")):
            vals = [par(get(f"dicotomica_{x}", y, f"m_{k}_{x}")) for x in medidas]
            rot = f"\\multirow{{2}}{{*}}{{{lab}}}" if j == 0 else ""
            coef = "$\\beta_{dist}$" if k == "far" else "$\\beta_{prox}$"
            lines.append(f"{rot} & {coef} & " + " & ".join(vals) + " & --- & --- \\\\")
        w = [num(get(f"dicotomica_{x}", y, f"m_far_{x}").wald_p, 2) for x in medidas]
        lines.append(f"& \\multicolumn{{7}}{{@{{}}l}}{{$p$ ($\\beta_{{dist}}=\\beta_{{prox}}$): "
                     f"{w[0]} (setorial); {w[1]} (ocupacional)}} \\\\")  # fmt: skip
    f_sw = "; ".join(f"{num(fs.loc[(f'dicotomica_{x}', f'm_far_{x}'), 'F_SW'], 1)} e "
                     f"{num(fs.loc[(f'dicotomica_{x}', f'm_near_{x}'), 'F_SW'], 1)} ({n})"
                     for x, n in (("set", "setorial"), ("ocup", "ocupacional")))  # fmt: skip
    lines.append(f"\\multicolumn{{8}}{{@{{}}l}}{{$F$ de Sanderson--Windmeijer (distante e "
                 f"próximo): {f_sw}}} \\\\")  # fmt: skip
    lines.append("\\addlinespace[3pt]\\multicolumn{8}{@{}l}{\\textit{Painel B: influxo ponderado "
                 "pela distância (coeficiente $\\gamma$ de $mD_d$, com o influxo total $m_d$)}} \\\\")
    for y, lab in NOMES_A.items():
        vals = [par(get(f"continua_{x}", y, f"mD_{x}")) for x in medidas]
        vals.append(par(get("continua_gap", y, "mG")))
        lines.append(f"{lab} & $\\gamma$ & " + " & ".join(vals) + " \\\\")
    f_sw = "; ".join(f"{num(fs.loc[(f'continua_{x}', v), 'F_SW'], 1)} ({n})"
                     for x, v, n in (("set", "mD_set", "setorial"), ("ocup", "mD_ocup", "ocupacional"),
                                     ("gap", "mG", "hiato")))  # fmt: skip
    lines.append(f"\\multicolumn{{8}}{{@{{}}l}}{{$F$ de Sanderson--Windmeijer de $mD_d$: {f_sw}}} \\\\")
    write(out / "tab_desc_a.tex", "\n".join(lines))

    # B1: distante - próximo, ao lado de L - H
    b1d = pd.read_csv(c / "b1d.csv").set_index(["desfecho", "ano", "medida"])
    b1 = pd.read_csv(b / "b1.csv").set_index(["desfecho", "ano"])
    lines = []
    for y, lab in NOMES_B.items():
        parts = []
        for ano in (2010, 2022):
            if (y, ano) not in b1.index:
                parts += ["---"] * 3
                continue
            parts += [cell(b1d.loc[(y, ano, x), "far_menos_near"], b1d.loc[(y, ano, x), "ep_dif"],
                           b1d.loc[(y, ano, x), "p_dif"]) for x in medidas]  # fmt: skip
            r = b1.loc[(y, ano)]
            parts.append(cell(r.L_menos_H, r.ep_dif, r.p_dif))
        lines.append(f"{lab} & " + " & ".join(parts) + " \\\\")
    write(out / "tab_desc_b1.tex", "\n".join(lines))

    # B1x: nível e distância juntos
    b1x = pd.read_csv(c / "b1x.csv").set_index(["desfecho", "ano"])
    contr = ("L: distante - próximo", "H: distante - próximo", "próximo: L - H", "distante: L - H")
    lines = []
    for y in ("ln_rend", "elementar", "sobreeduc", "ocupado", "formal"):
        for ano in (2010, 2022):
            r = b1x.loc[(y, ano)]
            vals = [cell(r[k], r[f"{k} ep"], r[f"{k} p"]) for k in contr]
            lines.append(f"{NOMES_B[y] if ano == 2010 else ''} & {ano} & " + " & ".join(vals) + " \\\\")
    write(out / "tab_desc_b1x.tex", "\n".join(lines))

    # B2d: só migrantes, distância padronizada
    b2 = pd.read_csv(c / "b2d.csv").set_index(["ano", "desfecho", "espec"])
    cols = [("ef_origem_set", "z_D_set"), ("ef_origem_ocup", "z_D_ocup"), ("ef_regiao", "z_eci_o"),
            ("ef_regiao", "z_D_set"), ("ef_regiao", "z_D_ocup")]  # fmt: skip
    lines = []
    for ano in (2010, 2022):
        lines.append(f"\\addlinespace[2pt]\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{ano}}}}} \\\\")
        for y, lab in NOMES_B.items():
            if (ano, y, "ef_regiao") not in b2.index:
                continue
            vals = [cell(b2.loc[(ano, y, e), f"{v}_coef"], b2.loc[(ano, y, e), f"{v}_ep"],
                         b2.loc[(ano, y, e), f"{v}_p"], 4) for e, v in cols]  # fmt: skip
            lines.append(f"{lab} & " + " & ".join(vals) + " \\\\")
    write(out / "tab_desc_b2.tex", "\n".join(lines))

    # B3d: assimilação
    b3 = pd.read_csv(c / "b3d.csv")
    lines = []
    for y in ("ln_rend", "elementar", "sobreeduc", "ocupado"):
        for ano in (2010, 2022):
            s = b3[(b3.desfecho == y) & (b3.ano == ano)].set_index(["grupo", "faixa"])
            vals = [cell(s.loc[(g, f), "coef"], s.loc[(g, f), "ep"],
                         pval(s.loc[(g, f), "coef"], s.loc[(g, f), "ep"]))
                    for g in "FN" for f in ("0-1", "2-4", "5-9")]  # fmt: skip
            lines.append(f"{NOMES_B[y] if ano == 2010 else ''} & {ano} & " + " & ".join(vals) + " \\\\")
    write(out / "tab_desc_b3.tex", "\n".join(lines))

    # B5d, B6d e B7d
    b5 = pd.read_csv(c / "b5d.csv").set_index(["ano", "variavel", "espec"])
    b6 = pd.read_csv(c / "b6d.csv").set_index("variavel")
    b7 = pd.read_csv(c / "b7d.csv").set_index("grupo")
    esp = {"ef_origem": "EF de origem", "ef_origem_destino": "EF de origem e de destino"}
    lab_z = {"z_D_set": "$D^{set}_{od}$", "z_D_ocup": "$D^{ocup}_{od}$"}
    lines = ["\\multicolumn{4}{@{}l}{\\textit{Painel A: seleção por corredor (log do salário "
             "previsto dos migrantes)}} \\\\", "& 2010 & 2022 & \\\\"]  # fmt: skip
    for z, lz in lab_z.items():
        for e, le in esp.items():
            vals = [cell(b5.loc[(a, z, e), f"{z}_coef"], b5.loc[(a, z, e), f"{z}_ep"],
                         b5.loc[(a, z, e), f"{z}_p"], 4) for a in (2010, 2022)]  # fmt: skip
            lines.append(f"{lz}, {le} & " + " & ".join(vals) + " & \\\\")
    lines += ["\\addlinespace[3pt]\\multicolumn{4}{@{}l}{\\textit{Painel B: taxa de retorno por "
              "corredor (EF de origem e de destino)}} \\\\", "& Coeficiente & Corredores & "
              "Taxa média \\\\"]  # fmt: skip
    for z, lz in lab_z.items():
        r = b6.loc[z]
        lines.append(f"{lz} & {cell(r[f'{z}_coef'], r[f'{z}_ep'], r[f'{z}_p'], 4)} & "
                     f"{inteiro(r.n)} & {num(100 * r.taxa_media, 1)}\\% \\\\")  # fmt: skip
    lines += ["\\addlinespace[3pt]\\multicolumn{4}{@{}l}{\\textit{Painel C: resposta do salário "
              "relativo à oferta relativa ($-1/\\sigma$)}} \\\\", "& MQO & 2SLS & Células \\\\"]
    for g, lg in (("far", "Migrantes de pares distantes"), ("near", "Migrantes de pares próximos")):
        r = b7.loc[g]
        lines.append(f"{lg} & {cell(float(r.mqo_x), float(r.mqo_x_ep), pval(float(r.mqo_x), float(r.mqo_x_ep)))} & "  # noqa: E501
                     f"{cell(float(r['2sls_x']), float(r['2sls_x_ep']), pval(float(r['2sls_x']), float(r['2sls_x_ep'])))} & "  # noqa: E501
                     f"{inteiro(float(r.celulas))} \\\\")  # fmt: skip
    e = b7.loc["empilhado"]
    lines.append(f"$p$ (distantes = próximos) & {num(float(e.mqo_p_igual))} & "
                 f"{num(float(e['2sls_p_igual']))} & \\\\")  # fmt: skip
    write(out / "tab_desc_b567.tex", "\n".join(lines))


def variantes(base: Path, out: Path) -> None:
    comp = pd.read_csv(base / "comparacao.csv").set_index(["bloco", "resultado"])
    sel = [("A4 (AKM)", f"{y} {m}") for y in NOMES_A for m in ("m_L", "m_H")]
    sel += [("B1 L-H", f"{y} {a}") for y in ("ln_rend", "elementar", "sobreeduc") for a in (2010, 2022)]  # noqa: E501
    sel += [("B1 L-H", "tf 2022")]
    sel += [("B2 eci_o", "ln_rend 2022"), ("B2 D_od", "ln_rend 2022"), ("B2 eci_o", "tf 2022")]
    sel += [("B6", v) for v in ("eci_o", "eci_d", "D")]
    sel += [("B7 -1/sigma", g) for g in ("L", "H")] + [("B7 teste L=H", "p")]
    rot = {"A4 (AKM)": "A4", "B1 L-H": "B1, $\\theta_L-\\theta_H$", "B2 eci_o": "B2, ECI$_o$",
           "B2 D_od": "B2, $D_{od}$", "B6": "B6", "B7 -1/sigma": "B7, $-1/\\sigma$",
           "B7 teste L=H": "B7"}  # fmt: skip
    lab_res = {**{f"{y} {m}": f"{NOMES_A[y]}, {beta(m)}"
                  for y in NOMES_A for m in ("m_L", "m_H")},
               **{f"{y} {a}": f"{NOMES_B[y]}, {a}" for y in ("ln_rend", "elementar", "sobreeduc")
                  for a in (2010, 2022)},
               "ln_rend 2022": "Log do rendimento, 2022", "tf 2022": "Domicílio com TF, 2022",
               "eci_o": "ECI$_o$", "eci_d": "ECI$_d$",
               "D": "$D_{od}$", "L": "grupo $L$", "H": "grupo $H$", "p": "$p$ ($L=H$)"}  # fmt: skip
    lines = []
    for bloco, res in sel:
        r = comp.loc[(bloco, str(res))]
        vals = []
        for v in VARIANTES:
            c, p = r[f"coef_{v}"], r[f"p_{v}"]
            vals.append(num(p) if np.isnan(c) else f"{num(c)} [{num(p, 2)}]")
        flag = "sim" if (r.muda_significancia or r.muda_sinal) else "não"
        lines.append(f"{rot[bloco]} & {lab_res[str(res)]} & " + " & ".join(vals) + f" & {flag} \\\\")  # noqa: E501
    write(out / "tab_variantes.tex", "\n".join(lines))


@app.command()
def main(results: Path = REPORTS_DIR, base: Path = REPORTS_DIR / "variantes",
         interim: Path = INTERIM_DATA_DIR, out: Path = REPORTS_DIR / "tabelas"):  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    nomes = unit_names(interim)
    bloco_a(results / "bloco_a", out, nomes)
    bloco_b(results / "bloco_b", out)
    descasamento(results / "descasamento", results / "bloco_b", out)
    variantes(base, out)
    logger.success(f"Tabelas salvas em {out}")


if __name__ == "__main__":
    app()

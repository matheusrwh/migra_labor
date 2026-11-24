# ==============================================================
# 17 - DESCASAMENTO, BLOCO B: A INSERÇÃO DEPENDE DA DISTÂNCIA?
# --------------------------------------------------------------
#   B1d  y = theta_near N_i + theta_far F_i + controles + EF de destino
#        F: migrante de par (o, d) no terço superior da distância
#        (mesmo corte do script 10); N: os demais migrantes. Para a
#        distância setorial e a ocupacional. Como referência, também
#        y = theta M_i + ..., com M = todos os migrantes (medida "todos").
#   B1x  nível e distância juntos: L-próximo, L-distante, H-próximo e
#        H-distante (distância setorial).
#   B2d  só migrantes, medidas padronizadas pelo dp entre os migrantes:
#        ef_regiao  EF de destino e de Grande Região de origem; ECI_o,
#                   D_set e D_ocup juntos;
#        ef_origem  EF de destino e de origem; D_set ou D_ocup. O nível da
#                   origem é absorvido: a distância é identificada por
#                   migrantes da mesma origem em destinos diferentes.
#                   (O hiato (ECI_d - ECI_o)^+ fica de fora: com os dois EF,
#                   sua parte linear é absorvida.)
#   B3d  assimilação: F, N e M interagidos com o tempo desde a chegada.
#   B5d  seleção por corredor: salário previsto dos migrantes sobre a
#        distância, com EF de origem (e de destino).
#   B6d  retorno por corredor sobre a distância, com EF de origem e destino.
#   B7d  substituição: sigma dos migrantes de pares distantes e próximos.
#
# Entrada: amostra_bloco_b_{ano} (13), descasamento_od (10),
#          b6_retorno.csv (14), b7_nativos e b7_migrantes_od (15), fluxos_od
# Saída:   reports/descasamento/b1d, b1x, b2d, b3d, b5d, b6d e b7d.csv
# ==============================================================

import numpy as np
import pandas as pd
import polars as pl

from config import pasta_interim, pasta_processed, pasta_resultados
import ferramentas as fe

pasta_saida = pasta_resultados / "descasamento"
pasta_saida.mkdir(parents=True, exist_ok=True)

# ------------------------- Especificação
nomes_controles = ["educ2", "educ3", "educ4", "idade", "idade2", "mulher", "preta", "amarela",
                   "parda", "indigena", "conjuge", "filho", "outro_dom", "urbano"]  # fmt: skip
desfechos = ["ocupado", "formal", "ocup_formal_pop", "ln_rend", "elementar", "sobreeduc",
             "tf", "bf"]  # fmt: skip
faixas = {"0-1": (0, 1), "2-4": (2, 4), "5-9": (5, 9)}
grupos_x = ["LN", "LF", "HN", "HF"]
contrastes_x = {"L: distante - próximo": ("LF", "LN"), "H: distante - próximo": ("HF", "HN"),
                "próximo: L - H": ("LN", "HN"), "distante: L - H": ("LF", "HF")}  # fmt: skip
especificacoes_b2 = {
    "ef_regiao": (["z_eci_o", "z_D_set", "z_D_ocup"], ["d", "regiao_o"]),
    "ef_origem_set": (["z_D_set"], ["d", "o"]),
    "ef_origem_ocup": (["z_D_ocup"], ["d", "o"]),
}
# características do salário previsto (mesmas do B5)
caracteristicas = ["educ2", "educ3", "educ4", "idade", "idade2", "mulher", "preta", "amarela",
                   "parda", "indigena"]  # fmt: skip

pares = pl.read_parquet(pasta_interim / "descasamento_od.parquet")
pares = pares.select("o", "d", "D_ocup", "far_set", "far_ocup")

b1d, b1x, b2d, b3d, b5d = [], [], [], [], []
for ano in (2010, 2022):
    # ------------------------- Amostra do Bloco B (script 13) + distâncias do par
    amostra = pl.read_parquet(pasta_processed / f"amostra_bloco_b_{ano}.parquet")
    amostra = amostra.join(pares, on=["o", "d"], how="left").rename({"D_od": "D_set"})

    # ------------------------- Indicadores de migrante (M), distante (F) e próximo (N)
    migrante = pl.col("status") == "migr_rec"
    amostra = amostra.with_columns(migrante.alias("M"))
    for x in ("set", "ocup"):
        distante = migrante & pl.col(f"far_{x}").fill_null(False)
        amostra = amostra.with_columns(distante.alias(f"F_{x}"), (migrante & ~distante).alias(f"N_{x}"))
    distante = pl.col("far_set").fill_null(False)
    amostra = amostra.with_columns(LF=pl.col("L") & distante, LN=pl.col("L") & ~distante,
                                   HF=pl.col("H") & distante, HN=pl.col("H") & ~distante)  # fmt: skip
    for g, coluna in (("F", "F_set"), ("N", "N_set"), ("M", "M")):
        for f, (ini, fim) in faixas.items():
            amostra = amostra.with_columns(
                (pl.col(coluna) & pl.col("anos_mun").is_between(ini, fim)).alias(f"{g}_{f}")
            )

    # ------------------------- Medidas padronizadas pelo dp ponderado entre os migrantes
    migrantes = amostra.filter(migrante)
    w = pl.col("peso")
    for c in ("eci_o", "D_set", "D_ocup"):
        media_quadrado = (w * pl.col(c) ** 2).sum() / w.sum()
        quadrado_media = ((w * pl.col(c)).sum() / w.sum()) ** 2
        dp = migrantes.select((media_quadrado - quadrado_media).sqrt()).item()
        amostra = amostra.with_columns((pl.col(c) / dp).alias(f"z_{c}"))
    migrantes = amostra.filter(migrante)

    for y in desfechos:
        if y == "bf" and ano == 2022:
            continue

        # ------------------------- B1d: todos os migrantes, sem distinguir a distância
        r = fe.regressao_ef(amostra, f"y_{y}", ["M"] + nomes_controles, ef=["d"], cluster="d")
        t = r.tabela()
        b1d.append({"ano": ano, "desfecho": y, "medida": "todos",
                    **{f"M_{c}": t.loc["M", c] for c in ("coef", "ep", "p")}, "n": r.n})

        # ------------------------- B1d: distantes e próximos, em relação aos estabelecidos
        for x in ("set", "ocup"):
            xs = [f"N_{x}", f"F_{x}"]
            r = fe.regressao_ef(amostra, f"y_{y}", xs + nomes_controles, ef=["d"], cluster="d")
            t = r.tabela()
            dif, ep_dif, p_dif = r.diferenca(f"F_{x}", f"N_{x}")
            b1d.append({"ano": ano, "desfecho": y, "medida": x,
                        **{f"{v}_{c}": t.loc[v, c] for v in xs for c in ("coef", "ep", "p")},
                        "n": r.n, "far_menos_near": dif, "ep_dif": ep_dif, "p_dif": p_dif})  # fmt: skip

        # ------------------------- B1x: nível (L/H) e distância juntos
        r = fe.regressao_ef(amostra, f"y_{y}", grupos_x + nomes_controles, ef=["d"], cluster="d")
        t = r.tabela()
        linha = {"ano": ano, "desfecho": y,
                 **{f"{v}_{c}": t.loc[v, c] for v in grupos_x for c in ("coef", "ep", "p")},
                 "n": r.n}  # fmt: skip
        for nome, (a, c) in contrastes_x.items():
            linha[nome], linha[f"{nome} ep"], linha[f"{nome} p"] = r.diferenca(a, c)
        b1x.append(linha)

        # ------------------------- B2d: só migrantes, distância contínua
        for espec, (xs, efeitos) in especificacoes_b2.items():
            r = fe.regressao_ef_multiplos(migrantes, f"y_{y}", xs + nomes_controles, ef=efeitos,
                                          cluster="o", tol=1e-8)  # fmt: skip
            t = r.tabela()
            b2d.append({"ano": ano, "desfecho": y, "espec": espec,
                        **{f"{v}_{c}": t.loc[v, c] for v in xs for c in ("coef", "ep", "p")},
                        "n": r.n})  # fmt: skip

        # ------------------------- B3d: assimilação (distantes e próximos; todos os migrantes)
        for grupos_b3 in (("F", "N"), ("M",)):
            xs3 = [f"{g}_{f}" for g in grupos_b3 for f in faixas]
            t = fe.regressao_ef(amostra, f"y_{y}", xs3 + nomes_controles, ef=["d"],
                                cluster="d").tabela()  # fmt: skip
            for g in grupos_b3:
                for f in faixas:
                    b3d.append({"ano": ano, "desfecho": y, "grupo": g, "faixa": f,
                                "coef": t.loc[f"{g}_{f}", "coef"], "ep": t.loc[f"{g}_{f}", "ep"]})
        print(f"CD {ano}, {y}: B1d, B1x, B2d e B3d estimados")

    # ------------------------- B5d: seleção por corredor
    # salário previsto pela equação dos estabelecidos de 25 a 64 da Grande Região de origem
    adultos = amostra.filter(pl.col("idade").is_between(25, 64)).with_columns(um=pl.lit(1))
    estab = adultos.filter((pl.col("status") == "estab") & pl.col("ln_rend_trab").is_not_null())
    regiao_d = pl.col("d").str.slice(0, 1).cast(pl.Int8)
    salario_previsto = pl.lit(None, pl.Float64)
    for g in range(1, 6):
        b = fe.regressao_ef(estab.filter(regiao_d == g), "ln_rend_trab", caracteristicas,
                            ef=["um"], cluster="d").b  # fmt: skip
        previsto_g = pl.sum_horizontal([float(bj) * pl.col(x).cast(pl.Float64)
                                        for bj, x in zip(b, caracteristicas)])  # fmt: skip
        salario_previsto = pl.when(pl.col("regiao_o") == g).then(previsto_g).otherwise(salario_previsto)
    # migrantes de 25 a 64 que chegaram com 25 anos ou mais
    chegaram_adultos = adultos.filter(migrante & (pl.col("idade") - pl.col("anos_mun") >= 25))
    chegaram_adultos = chegaram_adultos.with_columns(pw=salario_previsto)
    for z in ("z_D_set", "z_D_ocup"):
        for nome, efeitos in (("ef_origem", ["o"]), ("ef_origem_destino", ["o", "d"])):
            r = fe.regressao_ef_multiplos(chegaram_adultos, "pw", [z], ef=efeitos, cluster="o",
                                          tol=1e-8)  # fmt: skip
            t = r.tabela()
            b5d.append({"ano": ano, "variavel": z, "espec": nome,
                        **{f"{z}_{c}": t.loc[z, c] for c in ("coef", "ep", "p")}, "n": r.n})
    del amostra, migrantes, adultos, estab, chegaram_adultos

# ------------------------- Salva B1d, B1x, B2d, B3d e B5d
for nome, tabela in (("b1d", b1d), ("b1x", b1x), ("b2d", b2d), ("b3d", b3d), ("b5d", b5d)):
    pd.DataFrame(tabela).to_csv(pasta_saida / f"{nome}.csv", index=False)

# ==============================================================
# B6d: RETORNO POR CORREDOR (base de retorno do script 14)
# ==============================================================
retorno = pl.read_csv(pasta_resultados / "bloco_b" / "b6_retorno.csv",
                      schema_overrides={"o": pl.String, "d": pl.String})  # fmt: skip
retorno = retorno.join(pares.select("o", "d", "D_ocup"), on=["o", "d"]).rename({"D": "D_set"})
M = retorno["M"].to_numpy()
for c in ("D_set", "D_ocup"):
    dp = np.sqrt(np.cov(retorno[c].to_numpy(), aweights=M))
    retorno = retorno.with_columns((pl.col(c) / dp).alias(f"z_{c}"))

b6d = []
for z in ("z_D_set", "z_D_ocup"):
    r = fe.regressao_ef_multiplos(retorno, "r", [z], ef=["o", "d"], cluster="o", peso="M",
                                  tol=1e-10)  # fmt: skip
    t = r.tabela()
    b6d.append({"variavel": z, "espec": "ef_origem_destino",
                **{f"{z}_{c}": t.loc[z, c] for c in ("coef", "ep", "p")}, "n": r.n})
b6d = pd.DataFrame(b6d)
b6d["taxa_media"] = retorno["R"].sum() / retorno["M"].sum()
b6d.to_csv(pasta_saida / "b6d.csv", index=False)
print(f"B6d, retorno por corredor:\n{b6d.round(4).to_string(index=False)}")

# ==============================================================
# B7d: SUBSTITUIÇÃO, MIGRANTES DE PARES DISTANTES E PRÓXIMOS
# ==============================================================
# partição por par (distância setorial)
particao = pares.select("o", "d", k=pl.when("far_set").then(pl.lit("far")).otherwise(pl.lit("near")))
nativos_todos = pl.read_parquet(pasta_processed / "b7_nativos.parquet")
migrantes_todos = pl.read_parquet(pasta_processed / "b7_migrantes_od.parquet")
fluxos = pl.read_parquet(pasta_interim / "fluxos_od.parquet")
janela_shares = {2010: "00-05", 2022: "05-10"}

partes = []
for ano in (2010, 2022):
    nativos = nativos_todos.filter(pl.col("ano") == ano).drop("ano")
    # células de migrantes por par, agora rotuladas pela distância do par
    mig_od = migrantes_todos.filter(pl.col("ano") == ano).drop("ano", "k")
    mig_od = mig_od.join(particao, on=["o", "d"])

    # influxo previsto: shares históricos x saídas TOTAIS da origem na célula (a partição
    # é por par, então a saída da origem não pode ser dividida por grupo)
    f = fluxos.filter(pl.col("janela") == janela_shares[ano])
    shares = f.with_columns(s=pl.col("M") / pl.col("M").sum().over("o")).select("o", "d", "s")
    shares = shares.join(particao, on=["o", "d"])
    saidas = mig_od.group_by("o", "e", "a").agg(O=pl.col("L").sum())
    bruto = shares.join(saidas, on="o").with_columns(v=pl.col("s") * pl.col("O"))
    bruto = bruto.group_by("d", "e", "a", "k").agg(bruto=pl.col("v").sum())
    proprio = mig_od.join(shares.select("o", "d", "s"), on=["o", "d"])
    proprio = proprio.with_columns(v=pl.col("s") * pl.col("L"))
    proprio = proprio.group_by("d", "e", "a", "k").agg(proprio=pl.col("v").sum())
    previsto = bruto.join(proprio, on=["d", "e", "a", "k"], how="left")
    previsto = previsto.with_columns(Mhat=pl.col("bruto") - pl.col("proprio").fill_null(0))

    migrantes_cel = mig_od.group_by("d", "e", "a", "k").agg(
        L_M=pl.col("L").sum(), n_M=pl.col("n").sum(),
        lnw_M=(pl.col("lnw") * pl.col("L")).sum()
        / pl.col("L").filter(pl.col("lnw").is_not_null()).sum(),
    )  # fmt: skip
    celulas = migrantes_cel.join(nativos.rename({"L": "L_N", "n": "n_N", "lnw": "lnw_N"}),
                                 on=["d", "e", "a"])  # fmt: skip
    celulas = celulas.join(previsto.select("d", "e", "a", "k", "Mhat"), on=["d", "e", "a", "k"],
                           how="left")  # fmt: skip
    partes.append(celulas.with_columns(ano=pl.lit(ano)))

celulas = pl.concat(partes)
celulas = celulas.filter((pl.col("n_M") >= 5) & (pl.col("n_N") >= 20) & (pl.col("Mhat") > 0)
                         & pl.col("lnw_M").is_not_null() & pl.col("lnw_N").is_not_null())  # fmt: skip
celulas = celulas.with_columns(
    y=pl.col("lnw_M") - pl.col("lnw_N"),
    x=(pl.col("L_M") / pl.col("L_N")).log(),
    z=(pl.col("Mhat") / pl.col("L_N")).log(),
)
celulas = celulas.to_pandas()
celulas["fe_de"] = celulas["d"] + "_" + celulas["e"].astype(str)
celulas["at"] = celulas["a"].astype(str) + "_" + celulas["ano"].astype(str)

b7d = pd.DataFrame([
    fe.estimar_substituicao(celulas, "far"),
    fe.estimar_substituicao(celulas, "near"),
    fe.estimar_substituicao(celulas, None, grupos=("far", "near")),
])  # fmt: skip
b7d.to_csv(pasta_saida / "b7d.csv", index=False)
print(f"B7d:\n{b7d.T.to_string()}")

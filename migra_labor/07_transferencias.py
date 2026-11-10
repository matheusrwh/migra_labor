# ==============================================================
# 07 - PROXY DE TRANSFERÊNCIAS FOCALIZADAS (TF)
# --------------------------------------------------------------
#   TF_i = 1[0 < OF_i < teto] * 1[renda domiciliar per capita líquida <= z]
#
# OF_i é o valor de outras fontes (V6591; P1100), em valores nominais do
# ano. A regra é calibrada em 2010 contra o indicador observado de Bolsa
# Família (V0657), no nível do domicílio, pelo índice de Youden; é
# validada no nível regional e aplicada a 2022 com os parâmetros daquele
# ano. Um domicílio tem TF se algum morador atende à regra.
#
# Entrada: harm2010.parquet e harm2022.parquet
# Saída:   tf_dom{ano}.parquet, tf_validacao.csv e tf_regional.parquet
# ==============================================================

import polars as pl

from config import pasta_interim

# ------------------------- Parâmetros (guia, Tabela 3; valores nominais)
tetos = {"beneficio_max": {2010: 200.0}, "1sm": {2010: 510.0, 2022: 1212.0}}
linhas = {"programa": {2010: 140.0, 2022: 210.0}, "meio_sm": {2010: 255.0, 2022: 606.0}}
# DECISÃO: em 2022 o teto é sempre 1 SM (guia, passo 4); o benefício máximo de 2010 não
# tem equivalente após o piso de R$ 400 por família do Auxílio Brasil
teto_2022 = 1212.0
# pensionistas, empregados domésticos e seus parentes não entram na renda per capita (IBGE)
fora_per_capita = [17, 18, 19]
# limiares da regra de decisão (guia, Tabela 15)
youden_min, corr_regional_min = 0.5, 0.8

# ------------------------- Uma linha por domicílio particular, em cada censo
# OF por morador (lista) e renda per capita líquida de OF
domicilios = {}
for ano in (2010, 2022):
    colunas = ["id_dom", "d", "peso", "parentesco", "coletivo", "ypc_dom_nom", "of_nom", "bf"]
    pessoas = pl.read_parquet(pasta_interim / f"harm{ano}.parquet", columns=colunas)
    pessoas = pessoas.filter(~pl.col("coletivo") & pl.col("ypc_dom_nom").is_not_null())
    membro = ~pl.col("parentesco").is_in(fora_per_capita)
    dom = pessoas.group_by("id_dom").agg(
        d=pl.col("d").first(),
        peso=pl.col("peso").first(),
        n=membro.sum(),
        of_total=pl.col("of_nom").filter(membro).fill_null(0).sum(),
        of_pessoas=pl.col("of_nom").filter(membro & (pl.col("of_nom") > 0)),
        ypc=pl.col("ypc_dom_nom").first(),
        bf_dom=pl.col("bf").max(),
    )
    dom = dom.with_columns(ypc_liq=pl.col("ypc") - pl.col("of_total") / pl.col("n"))
    domicilios[ano] = dom
    del pessoas

dom10 = domicilios[2010].filter(pl.col("bf_dom").is_not_null())
w = pl.col("peso")
print(f"2010: {dom10.height:,} domicílios particulares; "
      f"{dom10.select((w * pl.col('bf_dom')).sum() / w.sum()).item():.3%} com Bolsa Família/PETI")

# ------------------------- Calibração em 2010: grade de tetos e linhas
grade = []
for nome_teto, teto in tetos.items():
    for nome_linha, linha in linhas.items():
        # algum morador com 0 < OF < teto e domicílio com renda líquida <= linha
        tf = pl.col("of_pessoas").list.eval(pl.element() < teto[2010]).list.any()
        tf = tf & (pl.col("ypc_liq") <= linha[2010])
        bf = pl.col("bf_dom")

        # acerto no nível do domicílio
        acerto = dom10.select(
            sens=w.filter(tf & bf).sum() / w.filter(bf).sum(),
            espec=w.filter(~tf & ~bf).sum() / w.filter(~bf).sum(),
            razao_totais=w.filter(tf).sum() / w.filter(bf).sum(),
        ).to_dicts()[0]

        # acerto no nível da microrregião
        regional = dom10.group_by("d").agg(share_bf=w.filter(bf).sum() / w.sum(),
                                           share_tf=w.filter(tf).sum() / w.sum())  # fmt: skip
        grade.append({"teto": nome_teto, "linha": nome_linha, **acerto,
                      "youden": acerto["sens"] + acerto["espec"] - 1,
                      "corr_regional": regional.select(pl.corr("share_bf", "share_tf")).item()})  # fmt: skip # noqa: E501

grade = pl.DataFrame(grade).sort("youden", descending=True)
grade.write_csv(pasta_interim / "tf_validacao.csv")
print(f"Calibração em 2010 (domicílios):\n{grade}")

# ------------------------- Regra escolhida: a de maior índice de Youden
melhor = grade.row(0, named=True)
passa = melhor["youden"] >= youden_min and melhor["corr_regional"] >= corr_regional_min
print(f"Regra escolhida: teto {melhor['teto']}, linha {melhor['linha']} | Youden "
      f"{melhor['youden']:.3f}, corr. regional {melhor['corr_regional']:.3f} -> "
      + ("TF permanece desfecho primário" if passa else "TF sai dos desfechos primários"))

# ------------------------- Aplica a regra em 2010
teto10 = tetos[melhor["teto"]][2010]
linha10 = linhas[melhor["linha"]][2010]
tf10 = pl.col("of_pessoas").list.eval(pl.element() < teto10).list.any()
tf10 = tf10 & (pl.col("ypc_liq") <= linha10)
dom10 = dom10.with_columns(tf_dom=tf10)
dom10.select("id_dom", "tf_dom", "bf_dom").write_parquet(pasta_interim / "tf_dom2010.parquet")
regional10 = dom10.group_by("d").agg(share_bf=w.filter(pl.col("bf_dom")).sum() / w.sum(),
                                     share_tf=w.filter(pl.col("tf_dom")).sum() / w.sum(),
                                     P=w.sum())  # fmt: skip
regional10.write_parquet(pasta_interim / "tf_regional.parquet")

# ------------------------- Aplica a regra em 2022 (teto de 1 SM e a linha escolhida)
linha22 = linhas[melhor["linha"]][2022]
tf22 = pl.col("of_pessoas").list.eval(pl.element() < teto_2022).list.any()
tf22 = tf22 & (pl.col("ypc_liq") <= linha22)
dom22 = domicilios[2022].with_columns(tf_dom=tf22)
dom22 = dom22.with_columns(bf_dom=pl.lit(None, pl.Boolean))
dom22.select("id_dom", "tf_dom", "bf_dom").write_parquet(pasta_interim / "tf_dom2022.parquet")

share10 = dom10.select((w * pl.col("tf_dom")).sum() / w.sum()).item()
share22 = dom22.select((w * pl.col("tf_dom")).sum() / w.sum()).item()
print(f"Domicílios com TF: 2010 {share10:.3%}, 2022 {share22:.3%}")

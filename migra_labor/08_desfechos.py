# ==============================================================
# 08 - DESFECHOS NO NÍVEL DA MICRORREGIÃO
# --------------------------------------------------------------
# Para cada microrregião d e censo t, entre os residentes estabelecidos
# de 18 a 64 anos:
#   - versão bruta: média ponderada do desfecho;
#   - versão ajustada por composição (Dix-Carneiro e Kovak, 2017): o
#     efeito fixo phi_dt de y = phi_dt + w'b_t + e, com w = escolaridade,
#     idade e seu quadrado, sexo, cor ou raça e situação urbana; phi_dt é
#     avaliado no perfil médio nacional de 2010.
# Grupos: todos, escolaridade baixa (educ5 1-2) e alta (3-4), homens e
# mulheres. Também calcula a emigração quinquenal dos residentes.
#
# Entrada: harm{ano}.parquet, tf_dom{ano}.parquet e data/raw/inpc.xlsx
# Saída:   desfechos_long.parquet (d, ano, desfecho, grupo, versao, valor,
#          n_obs) e emigracao_d.parquet
# ==============================================================

import numpy as np
import pandas as pd
import polars as pl

from config import pasta_interim, pasta_raw

# ------------------------- Parâmetros
# linha de pobreza: meio salário mínimo de 2010 (R$ 255), fixa em termos reais
linha_pobreza_2010 = 255.0
inpc = pd.read_excel(pasta_raw / "inpc.xlsx", header=None).dropna()
indice = dict(zip(inpc[0].astype(str).str.strip().str.lower(), inpc[1].astype(float)))
fator = indice["julho 2022"] / indice["julho 2010"]

# ------------------------- Desfechos: (variável, amostra em que a média é calculada)
ocupado = pl.col("ocupado").fill_null(False)
gg = pl.col("gg_ocup")
desfechos = {
    "ocupacao": (pl.col("ocupado").cast(pl.Float64), pl.col("ocupado").is_not_null()),
    "desocupacao": (pl.col("desocupado").cast(pl.Float64), pl.col("desocupado").is_not_null()),
    "formalidade": (pl.col("formal").cast(pl.Float64), ocupado & pl.col("formal").is_not_null()),
    "ocup_formal_pop": ((ocupado & pl.col("formal").fill_null(False)).cast(pl.Float64),
                        pl.col("ocupado").is_not_null()),
    "cp_informal": (pl.col("cp_informal").cast(pl.Float64), ocupado),
    "ln_rend": (pl.col("ln_rend_trab"), ocupado & pl.col("ln_rend_trab").is_not_null()),
    "elementar": ((gg == 9).cast(pl.Float64), ocupado & gg.is_not_null()),
    "qualificada": (gg.is_between(1, 3).cast(pl.Float64), ocupado & gg.is_not_null()),
    "pobreza": (pl.col("pobre").cast(pl.Float64), pl.col("pobre").is_not_null()),
    "tf": (pl.col("tf_dom").cast(pl.Float64), pl.col("tf_dom").is_not_null()),
    "bf": (pl.col("bf_dom").cast(pl.Float64), pl.col("bf_dom").is_not_null()),
}  # fmt: skip
# desfechos com versão ajustada por composição (principal para o rendimento)
ajustados = ["ocupacao", "desocupacao", "formalidade", "ln_rend", "tf"]

grupos = {
    "todos": pl.lit(True),
    "educ_baixa": pl.col("educ5").is_in([1, 2]),
    "educ_alta": pl.col("educ5").is_in([3, 4]),
    "homens": ~pl.col("mulher"),
    "mulheres": pl.col("mulher"),
}

covariaveis = {
    "educ2": pl.col("educ5") == 2, "educ3": pl.col("educ5") == 3, "educ4": pl.col("educ5") == 4,
    "idade": pl.col("idade") - 40, "idade2": (pl.col("idade") - 40) ** 2,
    "mulher": pl.col("mulher"), "preta": pl.col("raca") == 2, "amarela": pl.col("raca") == 3,
    "parda": pl.col("raca") == 4, "indigena": pl.col("raca") == 5, "urbano": pl.col("urbano"),
}  # fmt: skip
xs = list(covariaveis)
k = len(xs)

colunas = ["d", "o5", "id_dom", "peso", "idade", "idade_trab", "status", "ocupado", "desocupado",
           "formal", "cp_informal", "ln_rend_trab", "gg_ocup", "ypc_dom", "educ5", "mulher",
           "raca", "urbano"]  # fmt: skip

partes, emigracao = [], []
perfil_referencia = {}  # médias nacionais das covariáveis em 2010, por desfecho e grupo

for ano in (2010, 2022):
    # ------------------------- Base do ano: pessoas + TF do domicílio + pobreza
    harm = pl.read_parquet(pasta_interim / f"harm{ano}.parquet", columns=colunas)
    tf = pl.read_parquet(pasta_interim / f"tf_dom{ano}.parquet")
    harm = harm.join(tf, on="id_dom", how="left")
    harm = harm.with_columns(pobre=pl.col("ypc_dom") < linha_pobreza_2010 * fator)

    estab = harm.filter(pl.col("idade_trab") & (pl.col("status") == "estab"))

    # ------------------------- Médias brutas por microrregião, desfecho e grupo
    w = pl.col("peso")
    for g, filtro_g in grupos.items():
        for y, (expr_y, amostra) in desfechos.items():
            m = amostra.fill_null(False) & filtro_g.fill_null(False)
            bruta = estab.group_by("d").agg(
                valor=(expr_y * w).filter(m).sum() / w.filter(m).sum(),
                n_obs=m.sum().cast(pl.Int64),
            )
            partes.append(bruta.with_columns(ano=pl.lit(ano, pl.Int16), desfecho=pl.lit(y),
                                             grupo=pl.lit(g), versao=pl.lit("bruta")))  # fmt: skip

    # ------------------------- Médias ajustadas por composição
    # regressão within de y nas covariáveis (EF de microrregião), por somas ponderadas
    # dentro de cada microrregião; phi_d = média de y em d - (médias de w em d - perfil) * b
    for y in ajustados:
        for g in ("todos", "educ_baixa", "educ_alta"):
            expr_y, amostra = desfechos[y]
            sub = estab.filter(amostra.fill_null(False) & grupos[g].fill_null(False)
                               & pl.col("educ5").is_not_null() & pl.col("raca").is_not_null())
            sub = sub.select("d", w=pl.col("peso"), y=expr_y,
                             **{c: e.cast(pl.Float64) for c, e in covariaveis.items()})

            # somas ponderadas por microrregião: sw, sy, s_x, sy_x, sxx_x_x
            ww = pl.col("w")
            somas = [ww.sum().alias("sw"), (ww * pl.col("y")).sum().alias("sy"),
                     pl.len().alias("n_obs")]  # fmt: skip
            somas += [(ww * pl.col(a)).sum().alias(f"s_{a}") for a in xs]
            somas += [(ww * pl.col(a) * pl.col("y")).sum().alias(f"sy_{a}") for a in xs]
            somas += [(ww * pl.col(a) * pl.col(b)).sum().alias(f"sxx_{a}_{b}")
                      for i, a in enumerate(xs) for b in xs[i:]]  # fmt: skip
            mom = sub.group_by("d").agg(somas).sort("d")

            sw = mom["sw"].to_numpy()
            sy = mom["sy"].to_numpy()
            Sx = mom.select([f"s_{a}" for a in xs]).to_numpy()
            Sxy = mom.select([f"sy_{a}" for a in xs]).to_numpy()
            XX = np.zeros((k, k))
            for i, a in enumerate(xs):
                for j in range(i, k):
                    XX[i, j] = XX[j, i] = mom[f"sxx_{a}_{xs[j]}"].sum()
            XX -= (Sx / sw[:, None]).T @ Sx  # tira as médias de cada microrregião
            Xy = Sxy.sum(0) - (Sx / sw[:, None]).T @ sy
            b = np.linalg.lstsq(XX, Xy, rcond=None)[0]

            # perfil de referência: médias nacionais das covariáveis em 2010
            if (y, g) not in perfil_referencia:
                perfil_referencia[(y, g)] = Sx.sum(0) / sw.sum()
            medias_x = Sx / sw[:, None]
            phi = sy / sw - (medias_x - perfil_referencia[(y, g)]) @ b

            ajustada = pl.DataFrame({"d": mom["d"], "valor": phi,
                                     "n_obs": mom["n_obs"].cast(pl.Int64)})  # fmt: skip
            partes.append(ajustada.with_columns(ano=pl.lit(ano, pl.Int16), desfecho=pl.lit(y),
                                                grupo=pl.lit(g), versao=pl.lit("ajustada")))  # fmt: skip

    # ------------------------- Emigração quinquenal
    # pessoas de 18 a 64 que viviam em d há 5 anos e hoje moram fora de d
    viviam = harm.filter(pl.col("idade_trab") & pl.col("o5").is_not_null())
    emig = viviam.group_by(d="o5").agg(
        emig=w.filter(pl.col("d") != pl.col("o5")).sum() / w.sum()
    )
    emigracao.append(emig.with_columns(ano=pl.lit(ano, pl.Int16)))
    print(f"CD {ano}: desfechos calculados")
    del harm, estab

# ------------------------- Junta e salva
colunas_saida = ["d", "ano", "desfecho", "grupo", "versao", "valor", "n_obs"]
desfechos_long = pl.concat([p.select(colunas_saida) for p in partes])
# sem observações na célula (p.ex. Bolsa Família em 2022) não há desfecho
desfechos_long = desfechos_long.filter(pl.col("n_obs") > 0).sort(colunas_saida[:5])
desfechos_long.write_parquet(pasta_interim / "desfechos_long.parquet")
pl.concat(emigracao).write_parquet(pasta_interim / "emigracao_d.parquet")
print("Desfechos salvos")

# ------------------------- Conferências
resumo = (
    desfechos_long.filter((pl.col("grupo") == "todos") & (pl.col("versao") == "bruta"))
    .pivot(on="ano", index=["d", "desfecho"], values="valor")
    .with_columns(delta=pl.col("2022") - pl.col("2010"))
    .group_by("desfecho")
    .agg(pl.col("2010").median(), pl.col("2022").median(), pl.col("delta").median(),
         pl.col("delta").std().alias("dp_delta"))
    .sort("desfecho")
)  # fmt: skip
print(f"Desfechos brutos, estabelecidos (medianas entre microrregiões):\n{resumo}")

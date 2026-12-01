# ==============================================================
# 01 - LEITURA DOS MICRODADOS DA AMOSTRA (CENSOS 2010 E 2022)
# --------------------------------------------------------------
# Lê os arquivos de largura fixa (.txt) de todas as UFs, recorta as
# variáveis usadas no projeto conforme o layout do IBGE, junta as
# variáveis de domicílio ao registro de pessoas e grava uma base por
# censo.
#
# Os códigos ficam como no layout (inclusive "ignorado"); a recodificação
# é feita na harmonização (02). Campos em branco viram ausentes.
#
# Entrada: data/raw/microdados_cd_{ano}/{UF}/*.txt e references/dics/layout_*
# Saída:   data/interim/censo{ano}_pessoas.parquet e censo{ano}_resumo_leitura.csv
# ==============================================================

import pandas as pd
import polars as pl

from config import pasta_dicionarios, pasta_interim, pasta_raw

# ------------------------- Variáveis a ler (o uso de cada uma está no script 02)
variaveis = {
    2010: {
        "PESS": [
            # identificação, geografia e peso
            "V0001", "V0002", "V1003", "V0300", "V0010", "V1006",
            # controles
            "V0502", "V0601", "V6036", "V0606", "V6400",
            # migração: última etapa e data fixa (31/07/2005)
            "V0618", "V0624", "V0625", "V6254", "V0626", "V6264",
            # trabalho
            "V6900", "V6910", "V6920", "V6930", "V0650", "V6461", "V6471", "V6525",
            # renda e transferências
            "V0657", "V6591", "V6531",
        ],
        "DOMI": ["V4001"],
    },
    2022: {
        "PESS": [
            # identificação, geografia e peso
            "P0020", "P0030", "P0040", "P0080", "P0100", "P0111", "P0130", "P0140",
            # controles
            "P0160", "P0170", "P0181", "P0210", "P0770",
            # migração: última etapa e data fixa (31/07/2017)
            "P0480", "P0530", "P0550", "P0560", "P0580", "P0600", "P0620",
            # trabalho
            "P0930", "P0940", "P0950", "P0960", "P0970", "P0980", "P1020", "P1040", "P1080",
            # renda
            "P1100",
        ],
        "DOMI": ["D0360"],
    },
}  # fmt: skip

arquivo_layout = {2010: "layout_cd_2010.xls", 2022: "layout_cd_2022.xlsx"}

# chaves que ligam o registro de domicílios ao de pessoas: (em pessoas, no domicílio)
chaves = {
    (2010, "DOMI"): (["V0300"], ["V0300"]),
    (2022, "DOMI"): (["P0100"], ["D0100"]),
}

nome_arquivo = {"PESS": "Pessoas", "DOMI": "Domicilios"}

for ano in (2010, 2022):
    print(f"\n========== CD {ano} ==========")

    # ------------------------- Layout: posição, casas decimais e tipo de cada variável
    layout = {}
    abas = pd.read_excel(pasta_dicionarios / arquivo_layout[ano], sheet_name=None, header=None)
    for aba, tab in abas.items():
        cabecalho = [str(h).strip() for h in tab.iloc[1]]
        col_ini = next(i for i, h in enumerate(cabecalho) if "INICIAL" in h)
        tab = tab.iloc[2:]
        tab = tab[tab[0].notna()]
        layout[aba] = pd.DataFrame({
            "var": tab[0].astype(str).str.strip().values,
            "ini": tab[col_ini].astype(int).values,
            "fim": tab[col_ini + 1].astype(int).values,
            "dec": pd.to_numeric(tab[col_ini + 3], errors="coerce").fillna(0).astype(int).values,
            "tipo": tab[col_ini + 4].astype(str).str.strip().values,
        }).set_index("var")  # fmt: skip

    # ------------------------- Leitura, UF por UF
    pasta_partes = pasta_interim / f"_partes_{ano}"
    pasta_partes.mkdir(parents=True, exist_ok=True)
    pastas_uf = sorted(p for p in (pasta_raw / f"microdados_cd_{ano}").iterdir() if p.is_dir())
    resumo = []

    for pasta_uf in pastas_uf:
        uf = pasta_uf.name

        # pessoas e domicílios são lidos da mesma forma
        registros = {}
        for registro in variaveis[ano]:
            if registro == "PESS":
                vars_ler = variaveis[ano]["PESS"]
            else:
                vars_ler = chaves[(ano, registro)][1] + variaveis[ano][registro]

            # recorta cada variável da linha e aplica o tipo do layout:
            # A (alfanumérico) fica texto, preservando zeros à esquerda; C (categórico)
            # vira inteiro; N (numérico) vira inteiro ou real com as casas decimais
            recortes = []
            for v in vars_ler:
                pos = layout[registro].loc[v]
                campo = pl.col("linha").str.slice(pos.ini - 1, pos.fim - pos.ini + 1)
                campo = campo.str.strip_chars()
                campo = pl.when(campo == "").then(None).otherwise(campo)
                if pos.tipo == "A":
                    recortes.append(campo.alias(v))
                elif pos.dec > 0:
                    recortes.append((campo.cast(pl.Int64) / 10**pos.dec).alias(v))
                elif pos.tipo == "C":
                    recortes.append(campo.cast(pl.Int16).alias(v))
                else:
                    recortes.append(campo.cast(pl.Int64).alias(v))

            # SP de 2010 vem em duas partes (_RMSP e _outras)
            partes = []
            for arquivo in sorted(pasta_uf.glob(f"{nome_arquivo[registro]}_{uf}*.txt")):
                linhas = pl.read_csv(arquivo, has_header=False, separator="\x01",
                                     quote_char=None, new_columns=["linha"],
                                     schema_overrides={"linha": pl.String})  # fmt: skip
                partes.append(linhas.select(recortes))
            registros[registro] = pl.concat(partes)

        # junta as variáveis de domicílio ao registro de pessoas (merge m:1)
        pessoas = registros["PESS"]
        n_pessoas = pessoas.height
        chave_pess, chave_dom = chaves[(ano, "DOMI")]
        domicilios = registros["DOMI"]
        assert domicilios.select(chave_dom).is_unique().all(), f"{ano} {uf}: chave duplicada"
        pessoas = pessoas.join(domicilios.with_columns(_achou=pl.lit(True)),
                               left_on=chave_pess, right_on=chave_dom, how="left")
        # pessoas com chave preenchida que não acharam o domicílio correspondente
        sem_par = pessoas.filter(
            pl.all_horizontal(pl.col(chave_pess).is_not_null()) & pl.col("_achou").is_null()
        ).height
        if sem_par:
            print(f"Atenção: {ano} {uf}: {sem_par:,} pessoas sem registro de domicílio")
        pessoas = pessoas.drop("_achou")
        assert pessoas.height == n_pessoas, f"{ano} {uf}: a junção alterou o número de pessoas"

        # identificadores com o mesmo nome nos dois censos
        if ano == 2010:
            pessoas = pessoas.with_columns(
                mun_res=pl.col("V0001") + pl.col("V0002"),
                micro=pl.col("V0001") + pl.col("V1003"),
                peso=pl.col("V0010"),
            )
        else:
            pessoas = pessoas.with_columns(
                mun_res=pl.col("P0080"), micro=pl.col("P0040"), peso=pl.col("P0111")
            )
        pessoas = pessoas.with_columns(ano=pl.lit(ano, pl.Int16), uf=pl.lit(uf))
        pessoas = pessoas.select(["ano", "uf", "mun_res", "micro", "peso",
                                  *variaveis[ano]["PESS"], *variaveis[ano]["DOMI"]])  # fmt: skip

        pessoas.write_parquet(pasta_partes / f"{uf}.parquet")
        resumo.append({"uf": uf, "registros": pessoas.height,
                       "pop_expandida": pessoas["peso"].sum()})  # fmt: skip
        print(f"{uf}: {pessoas.height:,} pessoas")

    # ------------------------- Junta as UFs numa base única e apaga as partes
    pl.scan_parquet(pasta_partes / "*.parquet").sink_parquet(
        pasta_interim / f"censo{ano}_pessoas.parquet"
    )
    for parte in pasta_partes.iterdir():
        parte.unlink()
    pasta_partes.rmdir()

    # ------------------------- Resumo da leitura
    resumo = pl.DataFrame(resumo)
    resumo.write_csv(pasta_interim / f"censo{ano}_resumo_leitura.csv")
    print(f"CD {ano}: {resumo['registros'].sum():,} registros; "
          f"população expandida {resumo['pop_expandida'].sum():,.0f}")  # fmt: skip

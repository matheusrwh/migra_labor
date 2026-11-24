# ==============================================================
# 01 - LEITURA DOS MICRODADOS DA AMOSTRA (CENSOS 2010 E 2022)
# --------------------------------------------------------------
# Lê os arquivos de largura fixa (.txt) de todas as UFs, recorta as
# variáveis usadas no projeto conforme o layout do IBGE, junta as
# variáveis de domicílio (e de família, em 2022) ao registro de
# pessoas e grava uma base por censo.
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

# ------------------------- Variáveis a ler (mini-projeto, Tabelas 1 e 2)
variaveis = {
    2010: {
        "PESS": [
            # identificação, geografia e peso
            "V0001", "V0002", "V0011", "V0300", "V0504", "V0010",
            "V1001", "V1002", "V1003", "V1004", "V1006",
            # controles
            "V0502", "V0601", "V6036", "V0606", "V0627", "V6400",
            # naturalidade e migração
            "V0618", "V0619", "V6222", "V0623", "V0624", "V0625", "V6252", "V6254",
            "V0626", "V6262", "V6264",
            # trabalho
            "V6900", "V6910", "V6920", "V6930", "V6940", "V0648", "V0650",
            "V6461", "V6471", "V6525", "V0653", "V0660", "V6604",
            # renda e transferências
            "V6527", "V0656", "V0657", "V0658", "V0659", "V6591", "V6531", "V5020", "V5070",
        ],
        "DOMI": ["V4001"],
    },
    2022: {
        "PESS": [
            # identificação, geografia e peso
            "P0010", "P0020", "P0030", "P0040", "P0050", "P0060", "P0080", "P0090",
            "P0100", "P0101", "P0111", "P0115", "P0130", "P0140",
            # controles
            "P0160", "P0170", "P0181", "P0210", "P0640", "P0770",
            # naturalidade e migração
            "P0480", "P0490", "P0500", "P0530", "P0550", "P0560", "P0570", "P0580",
            "P0600", "P0610", "P0620",
            # trabalho
            "P0860", "P0930", "P0940", "P0950", "P0960", "P0970", "P0980",
            "P1000", "P1010", "P1020", "P1030", "P1040", "P1080", "P1120", "P1140",
            # renda e transferências
            "P1090", "P1100", "P1110",
        ],
        "DOMI": ["D0360"],
        "FAMI": ["F0260"],
    },
}  # fmt: skip

arquivo_layout = {2010: "layout_cd_2010.xls", 2022: "layout_cd_2022.xlsx"}

# chaves que ligam cada registro ao de pessoas: (chaves em pessoas, chaves no registro)
chaves = {
    (2010, "DOMI"): (["V0300"], ["V0300"]),
    (2022, "DOMI"): (["P0100"], ["D0100"]),
    (2022, "FAMI"): (["P0100", "P0115"], ["F0100", "F0101"]),
}

nome_arquivo = {"PESS": "Pessoas", "DOMI": "Domicilios", "FAMI": "Familia"}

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

        # cada registro (pessoas, domicílios, família) é lido da mesma forma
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

        # junta domicílio e família ao registro de pessoas (merge m:1)
        pessoas = registros["PESS"]
        n_pessoas = pessoas.height
        for registro in ("DOMI", "FAMI"):
            if registro not in registros:
                continue
            chave_pess, chave_reg = chaves[(ano, registro)]
            outro = registros[registro]
            assert outro.select(chave_reg).is_unique().all(), f"{ano} {uf}: chave duplicada"
            pessoas = pessoas.join(outro.with_columns(_achou=pl.lit(True)),
                                   left_on=chave_pess, right_on=chave_reg, how="left")
            # pessoas com chave preenchida que não acharam o registro correspondente
            sem_par = pessoas.filter(
                pl.all_horizontal(pl.col(chave_pess).is_not_null()) & pl.col("_achou").is_null()
            ).height
            if sem_par:
                print(f"Atenção: {ano} {uf}: {sem_par:,} pessoas sem registro de {registro}")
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
        outras = [v for reg in ("DOMI", "FAMI") for v in variaveis[ano].get(reg, [])]
        pessoas = pessoas.select(["ano", "uf", "mun_res", "micro", "peso",
                                  *variaveis[ano]["PESS"], *outras])  # fmt: skip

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

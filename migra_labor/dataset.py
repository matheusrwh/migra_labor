"""Leitura dos microdados da amostra dos Censos de 2010 e 2022 (Etapa 0 do guia).

Para cada ano, lê os arquivos posicionais de todas as UFs, seleciona as variáveis mapeadas
no mini-projeto, aplica tipos e casas decimais do layout, junta as variáveis de domicílio
(e de família, em 2022) ao registro de pessoas e grava uma base única em data/interim.

Os códigos permanecem como no layout (inclusive "ignorado" e "não sabe"); a recodificação
fica para a harmonização (Etapa 1). Brancos viram ausentes.
"""

from pathlib import Path

from loguru import logger
import pandas as pd
import polars as pl
from tqdm import tqdm
import typer

from migra_labor.config import DICS_DIR, INTERIM_DATA_DIR, RAW_DATA_DIR

app = typer.Typer()

# Variáveis mapeadas (Tabelas 1 e 2 do mini-projeto; Tabela 4 do guia), por registro
VARS = {
    2010: {
        "layout": "layout_cd_2010.xls",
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
        "layout": "layout_cd_2022.xlsx",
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
}

# Chaves de junção ao registro de pessoas: (chaves em pessoas, chaves no outro registro)
KEYS = {
    (2010, "DOMI"): (["V0300"], ["V0300"]),
    (2022, "DOMI"): (["P0100"], ["D0100"]),
    (2022, "FAMI"): (["P0100", "P0115"], ["F0100", "F0101"]),
}

FILE_TYPE = {"PESS": "Pessoas", "DOMI": "Domicilios", "FAMI": "Familia"}


def read_layout(fn: str) -> dict[str, pd.DataFrame]:
    """Lê as abas do layout como (var, ini, fim, dec, tipo)."""
    out = {}
    for sheet, df in pd.read_excel(DICS_DIR / fn, sheet_name=None, header=None).items():
        hdr = [str(h).strip() for h in df.iloc[1]]
        ini = next(i for i, h in enumerate(hdr) if "INICIAL" in h)
        df = df.iloc[2:]
        df = df[df[0].notna()]
        out[sheet] = pd.DataFrame(
            {
                "var": df[0].astype(str).str.strip().values,
                "ini": df[ini].astype(int).values,
                "fim": df[ini + 1].astype(int).values,
                "dec": pd.to_numeric(df[ini + 3], errors="coerce").fillna(0).astype(int).values,
                "tipo": df[ini + 4].astype(str).str.strip().values,
            }
        ).set_index("var")
    return out


def field_exprs(layout: pd.DataFrame, vars_: list[str]) -> list[pl.Expr]:
    """Recorta cada variável da linha e aplica o tipo do layout.

    A (alfanumérico): texto, preservando zeros à esquerda.
    C (categórico): inteiro. N (numérico): inteiro, ou real com as casas decimais implícitas.
    """
    exprs = []
    for v in vars_:
        r = layout.loc[v]
        raw = pl.col("linha").str.slice(r.ini - 1, r.fim - r.ini + 1).str.strip_chars()
        raw = pl.when(raw == "").then(None).otherwise(raw)
        if r.tipo == "A":
            e = raw
        elif r.dec > 0:
            e = raw.cast(pl.Int64) / 10**r.dec
        elif r.tipo == "C":
            e = raw.cast(pl.Int16)
        else:
            e = raw.cast(pl.Int64)
        exprs.append(e.alias(v))
    return exprs


def read_fixed(path: Path, layout: pd.DataFrame, vars_: list[str]) -> pl.DataFrame:
    lines = pl.read_csv(
        path,
        has_header=False,
        separator="\x01",
        quote_char=None,
        new_columns=["linha"],
        schema_overrides={"linha": pl.String},
    )
    return lines.select(field_exprs(layout, vars_))


def read_uf(ano: int, uf_dir: Path, layouts: dict[str, pd.DataFrame]) -> pl.DataFrame:
    """Lê pessoas de uma UF e junta as variáveis de domicílio e família."""
    spec = VARS[ano]
    uf = uf_dir.name

    def files(rec: str) -> list[Path]:
        # SP de 2010 vem em duas partes (_RMSP e _outras)
        return sorted(uf_dir.glob(f"{FILE_TYPE[rec]}_{uf}*.txt"))

    pess = pl.concat([read_fixed(f, layouts["PESS"], spec["PESS"]) for f in files("PESS")])
    n = pess.height
    for rec in ("DOMI", "FAMI"):
        if rec not in spec:
            continue
        left, right = KEYS[(ano, rec)]
        other = pl.concat([read_fixed(f, layouts[rec], right + spec[rec]) for f in files(rec)])
        assert other.select(right).is_unique().all(), f"{ano} {uf}: chave duplicada em {rec}"
        pess = pess.join(
            other.with_columns(_achou=pl.lit(True)), left_on=left, right_on=right, how="left"
        )
        # pessoas com chave preenchida que não encontraram o registro correspondente
        miss = pess.filter(
            pl.all_horizontal(pl.col(left).is_not_null()) & pl.col("_achou").is_null()
        ).height
        if miss:
            logger.warning(f"{ano} {uf}: {miss:,} pessoas sem registro de {rec} correspondente")
        pess = pess.drop("_achou")
    assert pess.height == n, f"{ano} {uf}: a junção alterou o número de pessoas"

    # identificadores harmonizados entre os anos
    if ano == 2010:
        pess = pess.with_columns(
            mun_res=pl.col("V0001") + pl.col("V0002"),
            micro=pl.col("V0001") + pl.col("V1003"),
            peso=pl.col("V0010"),
        )
    else:
        pess = pess.with_columns(
            mun_res=pl.col("P0080"), micro=pl.col("P0040"), peso=pl.col("P0111")
        )
    return pess.with_columns(ano=pl.lit(ano, pl.Int16), uf=pl.lit(uf)).select(
        ["ano", "uf", "mun_res", "micro", "peso", *spec["PESS"],
         *[v for rec in ("DOMI", "FAMI") for v in spec.get(rec, [])]]
    )


def build_year(ano: int, output_dir: Path) -> Path:
    layouts = read_layout(VARS[ano]["layout"])
    uf_dirs = sorted(p for p in (RAW_DATA_DIR / f"microdados_cd_{ano}").iterdir() if p.is_dir())
    parts_dir = output_dir / f"_partes_{ano}"
    parts_dir.mkdir(parents=True, exist_ok=True)

    resumo = []
    for uf_dir in tqdm(uf_dirs, desc=f"CD {ano}"):
        df = read_uf(ano, uf_dir, layouts)
        df.write_parquet(parts_dir / f"{uf_dir.name}.parquet")
        resumo.append({"uf": uf_dir.name, "registros": df.height, "pop_expandida": df["peso"].sum()})

    out = output_dir / f"censo{ano}_pessoas.parquet"
    pl.scan_parquet(parts_dir / "*.parquet").sink_parquet(out)
    for p in parts_dir.iterdir():
        p.unlink()
    parts_dir.rmdir()

    resumo = pl.DataFrame(resumo)
    resumo.write_csv(output_dir / f"censo{ano}_resumo_leitura.csv")
    logger.info(
        f"CD {ano}: {resumo['registros'].sum():,} registros; "
        f"população expandida {resumo['pop_expandida'].sum():,.0f}"
    )
    return out


@app.command()
def main(
    anos: list[int] = typer.Option([2010, 2022], help="Censos a processar"),
    output_dir: Path = INTERIM_DATA_DIR,
):
    for ano in anos:
        logger.info(f"Lendo os microdados do CD {ano}...")
        out = build_year(ano, output_dir)
        logger.success(f"Base salva em {out}")


if __name__ == "__main__":
    app()

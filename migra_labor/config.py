# ==============================================================
# CONFIGURAÇÃO DO PROJETO: pastas
# --------------------------------------------------------------
# Funciona como os "globals" de um do-file mestre: todos os scripts
# importam daqui as pastas onde leem e gravam os dados.
# A unidade espacial é a microrregião (558).
# ==============================================================

from pathlib import Path

raiz = Path(__file__).resolve().parents[1]

pasta_raw = raiz / "data" / "raw"
pasta_interim = raiz / "data" / "interim"
pasta_processed = raiz / "data" / "processed"
pasta_dicionarios = raiz / "references" / "dics"
pasta_reports = raiz / "reports"

# malha municipal com o código e o nome da microrregião (IBGE)
arquivo_microrregioes = (raiz / "data" / "external" / "microrregioes_e_mesorregioes_geograficas_1990"
                         / "RG2017_micromeso89.shp")  # fmt: skip

for pasta in (pasta_interim, pasta_processed, pasta_reports):
    pasta.mkdir(parents=True, exist_ok=True)

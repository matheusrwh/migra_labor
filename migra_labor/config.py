# ==============================================================
# CONFIGURAÇÃO DO PROJETO: pastas e parâmetros gerais
# --------------------------------------------------------------
# Funciona como os "globals" de um do-file mestre: todos os scripts
# importam daqui as pastas onde leem e gravam os dados.
# ==============================================================

from pathlib import Path

# ------------------------- Unidade espacial
# None mantém as 558 microrregiões (versão principal).
# 0.10 ou 0.05 agregam microrregiões ligadas por deslocamento casa-trabalho
# (teste de robustez). Nesse caso, tudo o que vem depois da leitura dos
# microdados é gravado nas pastas "variantes/pend10" ou "variantes/pend05".
pendularidade = None

# ------------------------- Pastas fixas
raiz = Path(__file__).resolve().parents[1]

pasta_raw = raiz / "data" / "raw"
pasta_dicionarios = raiz / "references" / "dics"
pasta_reports = raiz / "reports"

# bases lidas dos microdados: não dependem da unidade espacial
pasta_censo = raiz / "data" / "interim"

# ------------------------- Pastas que dependem da unidade espacial
if pendularidade is None:
    variante = "micro"
    pasta_interim = raiz / "data" / "interim"
    pasta_processed = raiz / "data" / "processed"
    pasta_resultados = raiz / "reports"
else:
    variante = f"pend{round(pendularidade * 100):02d}"
    pasta_interim = raiz / "data" / "interim" / "variantes" / variante
    pasta_processed = raiz / "data" / "processed" / "variantes" / variante
    pasta_resultados = raiz / "reports" / "variantes" / variante

for pasta in (pasta_interim, pasta_processed, pasta_resultados):
    pasta.mkdir(parents=True, exist_ok=True)

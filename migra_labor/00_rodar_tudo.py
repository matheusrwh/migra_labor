# ==============================================================
# 00 - RODA O PROJETO INTEIRO, NA ORDEM (como um do-file mestre)
# --------------------------------------------------------------
# Cada script roda em um processo separado, o que libera a memória entre
# as etapas. Para pular uma etapa, comente a linha correspondente.
#
# Uso, a partir da raiz do projeto:  python migra_labor/00_rodar_tudo.py
# ==============================================================

from pathlib import Path
import subprocess
import sys
import time

pasta = Path(__file__).resolve().parent

etapas = [
    # dados
    "01_leitura.py",  # microdados -> bases por censo
    "02_harmonizacao.py",  # variáveis comuns aos dois censos
    "03_fluxos.py",  # matrizes origem-destino
    "04_distancia.py",  # distância entre estruturas produtivas e pares distantes
    "05_transferencias.py",  # proxy de transferências focalizadas
    "06_choque_setorial.py",  # controle de demanda (Bartik)
    "07_instrumentos.py",  # influxos e instrumentos de Card
    "08_desfechos.py",  # desfechos dos residentes por microrregião
    "09_base_externalidade.py",  # base do modelo auxiliar
    # resultados
    "10_descritivas_2022.py",  # quatro grupos de 2022
    "11_insercao.py",  # modelo básico: custo de inserção
    "12_externalidade.py",  # modelo auxiliar: MQO, 2SLS e AKM
    "13_externalidade_rotemberg.py",  # modelo auxiliar: pesos de Rotemberg
    "14_mapa_distancia_2022.py",  # figura do relatório executivo
]

inicio_total = time.time()
for etapa in etapas:
    print(f"\n>>>>>>>>>> {etapa}")
    inicio = time.time()
    subprocess.run([sys.executable, str(pasta / etapa)], check=True)
    print(f"<<<<<<<<<< {etapa}: {time.time() - inicio:.0f} s")
print(f"\nTudo pronto em {(time.time() - inicio_total) / 60:.1f} min")

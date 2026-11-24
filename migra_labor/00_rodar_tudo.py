# ==============================================================
# 00 - RODA O PROJETO INTEIRO, NA ORDEM (como um do-file mestre)
# --------------------------------------------------------------
# Cada script roda em um processo separado, o que libera a memória entre
# as etapas. Para pular uma etapa, comente a linha correspondente.
#
# Para gerar as variantes de unidade espacial, mude config.pendularidade
# (0.10 ou 0.05) e rode as etapas 02 a 15; depois volte para None e rode
# 18 e 19.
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
    "01_leitura.py",  # microdados -> bases por censo (~3 min)
    "02_harmonizacao.py",
    "03_fluxos.py",
    "04_complexidade.py",
    "05_choques.py",
    "06_instrumentos.py",
    "07_transferencias.py",
    "08_desfechos.py",  # (~1,5 min)
    "09_base_bloco_a.py",
    "10_descasamento_medidas.py",
    # modelos
    "11_bloco_a.py",
    "12_bloco_a_diagnosticos.py",
    "13_bloco_b.py",
    "14_bloco_b_selecao_retorno.py",
    "15_bloco_b_substituicao.py",
    "16_descasamento_bloco_a.py",
    "17_descasamento_bloco_b.py",
    # relatório
    "18_comparar_unidades.py",
    "19_tabelas_relatorio.py",
    "20_descritivas_2022.py",
    "21_mapa_distancia_florianopolis.py",
    "22_figuras_executivo.py",
    "23_mapa_distancia_2022.py",
]

inicio_total = time.time()
for etapa in etapas:
    print(f"\n>>>>>>>>>> {etapa}")
    inicio = time.time()
    subprocess.run([sys.executable, str(pasta / etapa)], check=True)
    print(f"<<<<<<<<<< {etapa}: {time.time() - inicio:.0f} s")
print(f"\nTudo pronto em {(time.time() - inicio_total) / 60:.1f} min")

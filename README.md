# Migração interna e diferença entre estruturas produtivas no Brasil

Código que reproduz os resultados da apresentação *Migração interna e diferença entre estruturas
produtivas no Brasil: custo de inserção dos migrantes e efeitos sobre os residentes* (Economia do
Trabalho, PPGEco/UFSC), com os microdados da amostra dos Censos Demográficos de 2010 e 2022.

## Pergunta e desenho

A pergunta é se a semelhança entre as estruturas produtivas da origem e do destino condiciona o
sucesso da migração interna.

- **Medida.** A distância entre a microrregião de origem $o$ e a de destino $d$ é
  $D_{od} = 1 - \cos(\omega_o, \omega_d)$, em que $\omega$ são as participações das divisões da
  CNAE no emprego de 2010 (Jaffe, 1986). São *diferentes* os pares no terço superior de $D_{od}$
  entre os migrantes de 2012–2022 e *similares* os demais.
- **Modelo básico: custo de inserção.** Usa os indivíduos de 18 a 64 anos do Censo 2022 e tem
  duas equações:
  - migrantes recentes (todos, de pares similares e de pares diferentes) comparados aos residentes
    do mesmo destino, com efeito fixo de destino;
  - só migrantes, com efeitos fixos de origem e de destino; $\kappa$ é o efeito de um
    desvio-padrão da distância.
- **Modelo auxiliar: externalidade.** Diferenças longas 2010–2022 nas 558 microrregiões. O
  desfecho dos residentes é regredido no influxo de migrantes, total e separado por tipo de par,
  por MQO e por 2SLS com o instrumento de assentamento prévio (Card, 2001). Os erros são agrupados
  por mesorregião, e os erros AKM (Adão, Kolesár e Morales, 2019) servem de robustez.

**Terminologia.** O código usa *distante* e *próximo*; a apresentação usa *diferente* e
*similar*. Assim, `mig_dist`/`mig_prox` são $\theta_{dif}$/$\theta_{sim}$, e `m_dist`/`m_prox` são
os influxos de $\beta_{dif}$/$\beta_{sim}$.

## Como reproduzir

**1. Ambiente.** Python 3.12 ou mais recente (os resultados foram gerados com o 3.14.9):

```bash
pip install -r requirements.txt
```

**2. Dados.** O repositório já traz os layouts dos microdados (`references/dics/`), a tabela do
INPC (`data/raw/inpc.xlsx`, SIDRA 1736) e a malha municipal com os códigos de microrregião e
mesorregião (`data/external/`). Falta baixar os **microdados da amostra dos Censos de 2010 e 2022**
no site do IBGE (cerca de 22 GB descompactados) e organizá-los assim, um diretório por UF:

```
data/raw/microdados_cd_2010/AC/Pessoas_AC.txt
data/raw/microdados_cd_2010/AC/Domicilios_AC.txt
...                                    (SP vem em duas partes: _RMSP e _outras)
data/raw/microdados_cd_2022/AC/Pessoas_AC_controlado.txt
data/raw/microdados_cd_2022/AC/Domicilios_AC_controlado.txt
...
```

**3. Execução.** A partir da raiz do projeto, o pipeline inteiro leva cerca de 7 minutos:

```bash
python migra_labor/00_rodar_tudo.py
```

Cada etapa também roda sozinha (`python migra_labor/NN_nome.py`), desde que as anteriores já
tenham sido executadas. Cada script começa com um cabeçalho que diz o que faz, o que lê e o que
grava.

## De onde vem cada resultado da apresentação

| Slide | Resultado | Arquivo | Script |
|---|---|---|---|
| Dados | Proxy de transferências focalizadas: acerto de 78,3% em 2010 | `reports/transferencias/validacao.csv` (linha `1sm`/`meio_sm`, coluna `sens`) | 05 |
| Pares diferentes e similares | 42% dos migrantes que chegam a SC vêm de pares diferentes, contra 33% no país | `reports/distancia/resumo.csv` | 04 |
| Pares diferentes e similares | Mapa da distância a Florianópolis (estruturas de 2022) e microrregiões citadas | `reports/figures/mapa_distancia_42016_2022_slides.pdf`; as listas saem no console | 13 |
| Residentes e migrantes recentes, 2022; O que as descritivas mostram | Tabela dos quatro grupos e números do texto | `reports/descritivas/descritivas_2022.csv` | 10 |
| Modelo básico: resultados e leitura | $\theta_{mig}$, $\theta_{sim}$, $\theta_{dif}$, diferença, $\kappa$ e número de observações | `reports/insercao/eq2.csv`, `eq3.csv` | 11 |
| Modelo auxiliar: especificação | F de Sanderson–Windmeijer | `reports/externalidade/primeiro_estagio.csv` | 12 |
| Modelo auxiliar: resultados e leitura | MQO, 2SLS, erros agrupados e valores-p AKM | `reports/externalidade/resultados.csv` | 12 |
| Modelo auxiliar: leitura | Efeito de um desvio-padrão do influxo de pares diferentes no rendimento (IC de 95%) | `reports/externalidade/efeito_um_dp.csv` | 12 |

## Estrutura

```
├── data/
│   ├── raw/            <- microdados dos Censos (fora do git) e inpc.xlsx
│   ├── external/       <- malha municipal com micro e mesorregiões (IBGE)
│   ├── interim/        <- bases intermediárias (geradas)
│   └── processed/      <- base do modelo auxiliar (gerada)
├── migra_labor/        <- scripts numerados, rodados na ordem
│   ├── config.py       <- pastas do projeto
│   └── ferramentas.py  <- estimadores usados por vários scripts
├── references/dics/    <- layouts dos microdados (IBGE)
└── reports/            <- resultados (CSV) e o mapa
```

| Etapa | O que faz | Grava |
|---|---|---|
| 01_leitura | Lê os microdados de largura fixa e junta pessoas e domicílios | `censo{ano}_pessoas.parquet` |
| 02_harmonizacao | Variáveis comuns aos dois censos; município → microrregião | `harm{ano}.parquet`, `xw_mun.parquet` |
| 03_fluxos | Matrizes origem–destino (2005–10 para as redes, 2012–22 para os influxos) | `fluxos_od.parquet` |
| 04_distancia | Distância entre estruturas produtivas e classificação dos pares | `dist_od.parquet`, `reports/distancia/` |
| 05_transferencias | Proxy de transferências focalizadas, calibrada em 2010 | `tf_dom{ano}.parquet`, `reports/transferencias/` |
| 06_choque_setorial | Choque de demanda de Bartik (controle do modelo auxiliar) | `choques.parquet` |
| 07_instrumentos | Influxos, instrumentos de Card e exposições | `instrumentos_d.parquet` |
| 08_desfechos | Desfechos dos residentes por microrregião e censo | `desfechos_long.parquet` |
| 09_base_externalidade | Base do modelo auxiliar, uma linha por microrregião | `base_externalidade.parquet` |
| 10_descritivas_2022 | Residentes, migrantes e migrantes de pares diferentes e similares | `reports/descritivas/` |
| 11_insercao | Modelo básico | `reports/insercao/` |
| 12_externalidade | Modelo auxiliar | `reports/externalidade/` |
| 13_mapa_distancia_2022 | Mapa do slide "Pares diferentes e similares" | `reports/figures/` |

## Principais decisões

- **Unidade espacial e populações:**
  - mercados de trabalho locais: as 558 microrregiões;
  - população: pessoas de 18 a 64 anos;
  - *residentes*: não mudaram de microrregião nos dez anos anteriores ao Censo;
  - *migrantes recentes*: chegaram ao município há menos de dez anos, vindos de outra
    microrregião.
- **Distância.** É calculada com as estruturas de emprego de 2010, anteriores aos fluxos
  analisados. O corte de "diferente" (0,215) é o mesmo para todos os destinos. O mapa usa as
  estruturas de 2022 apenas como ilustração, com o corte equivalente de 0,146.
- **Proxy de transferências focalizadas.** Um domicílio tem TF se algum morador recebe de outras
  fontes um valor positivo e menor que 1 salário mínimo e a renda domiciliar per capita líquida
  desse valor não passa de meio salário mínimo. A regra foi escolhida em 2010, contra o Bolsa
  Família observado, pelo índice de Youden.
- **Ocupação.** Em 2010, a produção para o próprio consumo fica fora da ocupação, como no
  conceito usado em 2022.
- **Modelo auxiliar:**
  - controles de 2010: população, urbanização, escolaridade, estrutura setorial, informalidade,
    choque de Bartik, exposição às redes e distância média;
  - efeitos fixos de UF e ponderação pela população de 2010;
  - o rendimento dos residentes é ajustado pela composição (Dix-Carneiro e Kovak, 2017).
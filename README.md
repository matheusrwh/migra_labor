# migra_labor

Migração interna, distância entre estruturas produtivas e mercados de trabalho de destino no
Brasil, com os microdados da amostra dos Censos Demográficos de 2010 e 2022.

## Objetivo

O projeto testa se a semelhança entre as estruturas produtivas da origem e do destino condiciona
o sucesso da migração.

- **Medida.** A distância entre o par origem–destino é o complemento do cosseno entre as
  participações das divisões CNAE no emprego de 2010 (Jaffe, 1986):
  `D_od = 1 − cos(ω_o, ω_d)`. São *distantes* os pares no terço superior de `D` entre os
  migrantes de 2012–2022 e *próximos* os demais.
- **Modelo básico: custo de inserção.** Usa os indivíduos de 18 a 64 anos do Censo 2022 e tem
  duas equações:
  - eq. (2): migrantes recentes (todos, de pares próximos e de pares distantes) comparados aos
    residentes do mesmo destino, com efeito fixo de destino;
  - eq. (3): só migrantes, com efeitos fixos de origem e de destino; `κ` mede o efeito de um
    desvio-padrão de distância.
- **Modelo auxiliar: externalidade.** Mede o efeito dos influxos de 2012–2022 sobre os
  residentes, em diferenças longas 2010–2022 nas 558 microrregiões:
  - especificações agregada e por distância (próximos e distantes);
  - MQO e 2SLS com o instrumento de Card (2001);
  - robustez restrita aos erros AKM (Adão, Kolesár e Morales, 2019) e aos pesos de Rotemberg
    (Goldsmith-Pinkham, Sorkin e Swift, 2020).

## Estrutura

```
├── data/              <- fora do git: raw (microdados e INPC), external (malha), interim, processed
├── migra_labor/       <- scripts sequenciais, um por etapa, rodados na ordem
│   ├── config.py      <- pastas (como os globals do Stata)
│   └── ferramentas.py <- estimadores usados por vários scripts (como um .ado)
├── references/dics/   <- layouts dos microdados e dicionários de atividade (CNAE) e ocupação (COD)
└── reports/           <- resultados (CSV), figura e relatório executivo
```

| Etapa | O que faz | Grava |
|---|---|---|
| 01_leitura | Lê os microdados de largura fixa | `censo{ano}_pessoas.parquet` |
| 02_harmonizacao | Variáveis comuns aos dois censos; município → microrregião | `harm{ano}.parquet`, `xw_mun.parquet` |
| 03_fluxos | Matrizes origem-destino (2005-10, shares; 2012-22, tratamento) | `fluxos_od.parquet` |
| 04_distancia | Distância de Jaffe e classificação dos pares | `dist_od.parquet`, `reports/distancia/` |
| 05_transferencias | Proxy de transferências focalizadas (TF) | `tf_dom{ano}.parquet` |
| 06_choque_setorial | Choque de demanda (Bartik), controle do modelo auxiliar | `choques.parquet` |
| 07_instrumentos | Influxos, instrumentos de Card e exposições | `instrumentos_d.parquet` |
| 08_desfechos | Desfechos dos residentes por microrregião | `desfechos_long.parquet` |
| 09_base_externalidade | Base do modelo auxiliar | `base_externalidade.parquet` |
| 10_descritivas_2022 | Residentes, migrantes, migrantes distantes e próximos | `reports/descritivas/` |
| 11_insercao | Modelo básico, eq. (2) e eq. (3) | `reports/insercao/` |
| 12_externalidade | Modelo auxiliar: MQO, 2SLS, F de Sanderson-Windmeijer, AKM | `reports/externalidade/` |
| 13_externalidade_rotemberg | Pesos de Rotemberg por origem | `reports/externalidade/` |
| 14_mapa_distancia_2022 | Mapa da distância a Florianópolis (figura do relatório) | `reports/figures/` |

O relatório executivo (`reports/resultados_executivo.tex`) organiza os resultados; os números das
tabelas vêm dos CSVs de `reports/`.

## Como rodar

A partir da raiz do projeto, o projeto inteiro roda com `python migra_labor/00_rodar_tudo.py` (ou
`make tudo`) e cada etapa com `python migra_labor/NN_nome.py`. Cada script começa com um cabeçalho
que diz o que faz, o que lê e o que grava.

## Passos futuros

O projeto foi enxugado em 24/11/2026. Tudo o que saiu está no commit `1ebe2e4`, e cada arquivo
pode ser recuperado com `git show 1ebe2e4:caminho/do/arquivo` (os scripts antigos estão em
`migra_labor/`).

- **Replicação com o Censo 2010.** Modelo básico com os migrantes de 2000–2010
  (`13_bloco_b.py`, `17_descasamento_bloco_b.py`).
- **Assimilação.** Penalidade por tempo desde a chegada (0–1, 2–4 e 5–9 anos); era o B3d em
  `17_descasamento_bloco_b.py`.
- **Variantes da medida:**
  - distância ocupacional (COD de 4 dígitos), em `10_descasamento_medidas.py`;
  - distância contínua no modelo auxiliar (`m` e `m·D`), em `16_descasamento_bloco_a.py`.
- **Outros diagnósticos do instrumento:**
  - intervalos de Anderson–Rubin, Durbin–Wu–Hausman e Cragg–Donald;
  - balanceamento das características de 2010;
  - regras de decisão: sem as origens dominantes no Rotemberg e com os controles desbalanceados.

  Estão em `12_bloco_a_diagnosticos.py` e `16_descasamento_bloco_a.py`.
- **Outros instrumentos.** Card defasado (redes de 2000–05) e recentrado por permutações,
  expulsão demográfica e estágio zero (`05_choques.py`, `06_instrumentos.py`).
- **Unidades espaciais alternativas.** Microrregiões integradas por deslocamento casa-trabalho
  (`config.pendularidade`, em `02_harmonizacao.py`), regiões metropolitanas e a comparação
  entre unidades (`18_comparar_unidades.py`).
- **Seleção dos migrantes.** Salário previsto (Chiquiar e Hanson, 2005), por origem e por
  corredor (`14_bloco_b_selecao_retorno.py`; B5d em `17`).
- **Migração de retorno** por corredor (`14_bloco_b_selecao_retorno.py`; B6d em `17`).
- **Substituição entre migrantes e residentes** (elasticidade σ; `15_bloco_b_substituicao.py`;
  B7d em `17`).
- **Complexidade econômica.** ECI e PCI, grupos de origem L/H, sofisticação e hiato de
  complexidade (`04_complexidade.py`, `11_bloco_a.py`, `13_bloco_b.py`; B1x em `17`).
- **Outros desfechos e grupos:**
  - desocupação, pobreza, Bolsa Família (2010) e ocupação formal na população;
  - residentes de escolaridade alta, homens e mulheres;
  - emigração.

  Estão em `08_desfechos.py`.
- **Tabelas LaTeX geradas a partir dos CSVs** (`19_tabelas_relatorio.py`). Hoje o relatório
  executivo transcreve os números.
- **Documentos que saíram:**
  - apresentação da proposta (`presentations/proposal`);
  - relatório de resultados completo (`reports/relatorio_resultados.tex`);
  - guia de execução, mini-projeto e resumo do exercício empírico (`references/`);
  - mapas de 2010 (`21_mapa_distancia_florianopolis.py`, `22_figuras_executivo.py`).

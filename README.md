# migra_labor

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

Execução do artigo apresentado à disciplina de Economia do Trabalho, PPGEco 26.2

## Project Organization

```
├── LICENSE            <- Open-source license if one is chosen
├── Makefile           <- Makefile with convenience commands like `make data` or `make train`
├── README.md          <- The top-level README for developers using this project.
├── data
│   ├── external       <- Data from third party sources.
│   ├── interim        <- Intermediate data that has been transformed.
│   ├── processed      <- The final, canonical data sets for modeling.
│   └── raw            <- The original, immutable data dump.
│
├── docs               <- A default mkdocs project; see www.mkdocs.org for details
│
├── models             <- Trained and serialized models, model predictions, or model summaries
│
├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering),
│                         the creator's initials, and a short `-` delimited description, e.g.
│                         `1.0-jqp-initial-data-exploration`.
│
├── pyproject.toml     <- Project configuration file with package metadata for 
│                         migra_labor and configuration for tools like black
│
├── references         <- Data dictionaries, manuals, and all other explanatory materials.
│
├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
│   └── figures        <- Generated graphics and figures to be used in reporting
│
├── requirements.txt   <- The requirements file for reproducing the analysis environment, e.g.
│                         generated with `pip freeze > requirements.txt`
│
├── setup.cfg          <- Configuration file for flake8
│
└── migra_labor   <- Código: scripts sequenciais, um por etapa, rodados na ordem
    │
    ├── 00_rodar_tudo.py        <- Roda todas as etapas, como um do-file mestre
    ├── 01_leitura.py ...       <- Dados: leitura, harmonização, fluxos, complexidade,
    ├── ... 10_*.py                choques, instrumentos, transferências e desfechos
    ├── 11_bloco_a.py ...       <- Modelos: Blocos A e B e descasamento
    ├── ... 17_*.py
    ├── 18_comparar_unidades.py <- Sensibilidade à unidade espacial
    ├── 19_tabelas_relatorio.py <- Tabelas LaTeX do relatório
    │
    ├── config.py               <- Pastas e parâmetros (como os globals do Stata)
    └── ferramentas.py          <- Estimadores usados por vários scripts (como um .ado)
```

## Como rodar

A partir da raiz do projeto, cada etapa roda com `python migra_labor/NN_nome.py`; o projeto
inteiro, com `python migra_labor/00_rodar_tudo.py` (ou `make tudo`). Cada script começa com um
cabeçalho que diz o que faz, o que lê e o que grava.

--------


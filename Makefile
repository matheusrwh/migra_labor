#################################################################################
# GLOBALS                                                                       #
#################################################################################

PROJECT_NAME = migra_labor
PYTHON_VERSION = 3.10
PYTHON_INTERPRETER = python

#################################################################################
# COMMANDS                                                                      #
#################################################################################


## Install Python dependencies
.PHONY: requirements
requirements:
	$(PYTHON_INTERPRETER) -m pip install -U pip
	$(PYTHON_INTERPRETER) -m pip install -r requirements.txt
	



## Delete all compiled Python files
.PHONY: clean
clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete


## Lint using ruff (use `make format` to do formatting)
.PHONY: lint
lint:
	ruff format --check
	ruff check

## Format source code with ruff
.PHONY: format
format:
	ruff check --fix
	ruff format





## Set up Python interpreter environment
.PHONY: create_environment
create_environment:
	
	conda create --name $(PROJECT_NAME) python=$(PYTHON_VERSION) -y
	
	@echo ">>> conda env created. Activate with:\nconda activate $(PROJECT_NAME)"
	



#################################################################################
# PROJECT RULES                                                                 #
#################################################################################


## Tudo, na ordem (como um do-file mestre)
.PHONY: tudo
tudo:
	$(PYTHON_INTERPRETER) migra_labor/00_rodar_tudo.py

## Etapa 01: leitura dos microdados
.PHONY: data
data: requirements
	$(PYTHON_INTERPRETER) migra_labor/01_leitura.py

## Etapas 02 a 10: harmonização e bases de análise
.PHONY: build
build:
	$(PYTHON_INTERPRETER) migra_labor/02_harmonizacao.py
	$(PYTHON_INTERPRETER) migra_labor/03_fluxos.py
	$(PYTHON_INTERPRETER) migra_labor/04_complexidade.py
	$(PYTHON_INTERPRETER) migra_labor/05_choques.py
	$(PYTHON_INTERPRETER) migra_labor/06_instrumentos.py
	$(PYTHON_INTERPRETER) migra_labor/07_transferencias.py
	$(PYTHON_INTERPRETER) migra_labor/08_desfechos.py
	$(PYTHON_INTERPRETER) migra_labor/09_base_bloco_a.py
	$(PYTHON_INTERPRETER) migra_labor/10_descasamento_medidas.py

## Bloco A: regressões A0-A4 e diagnósticos
.PHONY: bloco_a
bloco_a:
	$(PYTHON_INTERPRETER) migra_labor/11_bloco_a.py
	$(PYTHON_INTERPRETER) migra_labor/12_bloco_a_diagnosticos.py

## Bloco B: regressões B1-B3, B5-B6 e B7
.PHONY: bloco_b
bloco_b:
	$(PYTHON_INTERPRETER) migra_labor/13_bloco_b.py
	$(PYTHON_INTERPRETER) migra_labor/14_bloco_b_selecao_retorno.py
	$(PYTHON_INTERPRETER) migra_labor/15_bloco_b_substituicao.py

## Descasamento: Blocos A e B pela distância de capacidades
.PHONY: descasamento
descasamento:
	$(PYTHON_INTERPRETER) migra_labor/16_descasamento_bloco_a.py
	$(PYTHON_INTERPRETER) migra_labor/17_descasamento_bloco_b.py

## Relatório de resultados: comparação de unidades, tabelas e PDF
.PHONY: relatorio
relatorio:
	$(PYTHON_INTERPRETER) migra_labor/18_comparar_unidades.py
	$(PYTHON_INTERPRETER) migra_labor/19_tabelas_relatorio.py
	cd reports && latexmk -pdf -interaction=nonstopmode relatorio_resultados.tex && latexmk -c relatorio_resultados.tex


#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

define PRINT_HELP_PYSCRIPT
import re, sys; \
lines = '\n'.join([line for line in sys.stdin]); \
matches = re.findall(r'\n## (.*)\n[\s\S]+?\n([a-zA-Z_-]+):', lines); \
print('Available rules:\n'); \
print('\n'.join(['{:25}{}'.format(*reversed(match)) for match in matches]))
endef
export PRINT_HELP_PYSCRIPT

help:
	@$(PYTHON_INTERPRETER) -c "${PRINT_HELP_PYSCRIPT}" < $(MAKEFILE_LIST)

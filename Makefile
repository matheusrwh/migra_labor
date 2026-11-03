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


## Make dataset
.PHONY: data
data: requirements
	$(PYTHON_INTERPRETER) -m migra_labor.dataset

## Etapas 1 e 2: harmonização e blocos de construção (a partir de data/interim)
.PHONY: build
build:
	$(PYTHON_INTERPRETER) -m migra_labor.harmonize
	$(PYTHON_INTERPRETER) -m migra_labor.flows
	$(PYTHON_INTERPRETER) -m migra_labor.complexity
	$(PYTHON_INTERPRETER) -m migra_labor.shocks
	$(PYTHON_INTERPRETER) -m migra_labor.instruments
	$(PYTHON_INTERPRETER) -m migra_labor.transfers
	$(PYTHON_INTERPRETER) -m migra_labor.outcomes
	$(PYTHON_INTERPRETER) -m migra_labor.block_a

## Bloco A: regressões A0-A4 e diagnósticos
.PHONY: bloco_a
bloco_a:
	$(PYTHON_INTERPRETER) -m migra_labor.modeling.block_a
	$(PYTHON_INTERPRETER) -m migra_labor.modeling.diagnostics_a

## Bloco B: regressões B1-B3, B5-B6 e B7
.PHONY: bloco_b
bloco_b:
	$(PYTHON_INTERPRETER) -m migra_labor.modeling.block_b
	$(PYTHON_INTERPRETER) -m migra_labor.modeling.selection_return
	$(PYTHON_INTERPRETER) -m migra_labor.modeling.substitution

## Descasamento: distância de capacidades por par e Blocos A e B por essa lógica
.PHONY: descasamento
descasamento:
	$(PYTHON_INTERPRETER) -m migra_labor.mismatch
	$(PYTHON_INTERPRETER) -m migra_labor.modeling.mismatch_a
	$(PYTHON_INTERPRETER) -m migra_labor.modeling.mismatch_b

## Relatório de resultados: tabelas a partir dos CSVs e PDF
.PHONY: relatorio
relatorio:
	$(PYTHON_INTERPRETER) -m migra_labor.modeling.compare_units
	$(PYTHON_INTERPRETER) -m migra_labor.report_tables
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

PYTHON_INTERPRETER = python

## Instala as dependências
.PHONY: requirements
requirements:
	$(PYTHON_INTERPRETER) -m pip install -U pip
	$(PYTHON_INTERPRETER) -m pip install -r requirements.txt

## Roda o projeto inteiro, na ordem (como um do-file mestre)
.PHONY: tudo
tudo:
	$(PYTHON_INTERPRETER) migra_labor/00_rodar_tudo.py

## Confere o estilo do código (ruff)
.PHONY: lint
lint:
	ruff format --check
	ruff check

## Formata o código (ruff)
.PHONY: format
format:
	ruff check --fix
	ruff format

.PHONY: setup ollama-up data train export eval all test lint api

PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest
RUFF := .venv/bin/ruff

setup:
	uv venv --python 3.12 .venv
	uv pip install --python $(PYTHON) --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu -e ".[dev]"

ollama-up:
	docker compose up -d ollama

data:
	$(PYTHON) -m app.cli data

train:
	$(PYTHON) -m app.cli train

export:
	$(PYTHON) -m app.cli export

eval:
	$(PYTHON) -m app.cli eval

all: ollama-up
	$(PYTHON) -m app.cli all

api:
	.venv/bin/uvicorn app.api.main:app --host 0.0.0.0 --port 8000 --reload

test:
	$(PYTEST) tests -v --cov=app --cov-report=term-missing

lint:
	$(RUFF) check app tests

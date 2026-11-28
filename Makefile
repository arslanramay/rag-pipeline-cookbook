# Uses a local virtualenv so nothing is installed system-wide.
VENV ?= .venv
PY := $(VENV)/bin/python
QUESTION ?= How long do I have to get a refund on a monthly plan?

.PHONY: install test lint format eval compare chunks ask run db-up db-down clean

$(PY):
	python3 -m venv $(VENV)
	$(PY) -m pip install --upgrade pip

install: $(PY)
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest --cov

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .
	$(PY) -m mypy

format:
	$(PY) -m ruff format .
	$(PY) -m ruff check --fix .

# Quality gate: exits non-zero if the configured pipeline drops below evals/thresholds.toml.
eval:
	$(PY) -m evals.run

# Every chunker x retriever over the golden set, plus the default pipeline's gate
# result; rewrites results/.
compare:
	$(PY) -m evals.compare --write results
	$(PY) -m evals.run --json results/eval-default.json

chunks:
	$(PY) -m scripts.show_chunks

ask:
	$(PY) -m scripts.ask "$(QUESTION)"

run:
	$(PY) -m rag

# Postgres with pgvector, for the pgvector store and its integration test.
db-up:
	docker compose up -d

db-down:
	docker compose down

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov

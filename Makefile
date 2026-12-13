PY ?= .venv/bin/python
PORT ?= 8000

.PHONY: help install install-dev web lint format test serve dev evaluate docker

help:            ## List targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

install:         ## Create .venv and install runtime dependencies
	python3 -m venv .venv && $(PY) -m pip install -U pip && $(PY) -m pip install -r requirements.txt

install-dev:     ## Runtime + test/lint dependencies
	$(PY) -m pip install -r requirements-dev.txt

web:             ## Build the React UI into web/dist (served by the API)
	npm --prefix web ci && npm --prefix web run build

lint:            ## Static checks (ruff, mypy, ESLint, TypeScript)
	$(PY) -m ruff check . && $(PY) -m ruff format --check . && $(PY) -m mypy
	npm --prefix web run lint && npm --prefix web exec tsc -- --noEmit -p web

format:          ## Auto-format Python
	$(PY) -m ruff check --fix . && $(PY) -m ruff format .

test:            ## Run the Python and web test suites
	$(PY) -m pytest -q && npm --prefix web test

serve:           ## API + built UI on http://127.0.0.1:$(PORT)
	$(PY) -m uvicorn src.api.server:app --host 127.0.0.1 --port $(PORT)

dev:             ## API with reload + Vite dev server (hot reload)
	./scripts/deploy/run_webapp.sh --dev

evaluate:        ## Re-run the benchmark and regenerate outputs/ (needs data/)
	$(PY) scripts/evaluation/evaluate_m13_project_readiness.py

docker:          ## Build the production image
	docker build -t spotlightqc .

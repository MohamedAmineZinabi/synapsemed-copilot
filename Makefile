# SynapseMed Copilot — Monorepo Entry Points
# Works with GNU Make (Git Bash / WSL2 / Linux / macOS) or invoke the underlying
# commands directly from Windows PowerShell.

COMPOSE := docker compose --env-file .env -f deploy/docker-compose.yml
PROFILES ?= core mlops
PROFILE_FLAGS := $(foreach p,$(PROFILES),--profile $(p))
BASE_MODEL ?= ollama:qwen2.5:3b

DATA_CONFIG ?= ml/configs/data.yaml

.PHONY: up down logs ps config lint test clean schema baseline data data-clean

## Start core + mlops services and wait until healthy
up:
	$(COMPOSE) $(PROFILE_FLAGS) up -d --build --wait

## Stop and remove containers
down:
	$(COMPOSE) $(PROFILE_FLAGS) down

## Follow logs for active services
logs:
	$(COMPOSE) $(PROFILE_FLAGS) logs -f

## Show container status
ps:
	$(COMPOSE) $(PROFILE_FLAGS) ps -a

## Validate compose configuration
config:
	docker compose --env-file .env.example -f deploy/docker-compose.yml $(PROFILE_FLAGS) config -q

## Regenerate the committed ClinicalExtraction JSON Schema
schema:
	uv run python -m ml.schemas.clinical_extraction --write

## Day 2 smoke baseline: untrained base model, 20 real notes, logged to MLflow
baseline:
	uv run python -m ml.eval.predict --model $(BASE_MODEL) --task extraction --limit 20 --log-mlflow

## Day 3 dataset: fetch -> clean/dedupe -> format -> split -> golden -> manifest (+ MLflow)
data:
	uv run python -m ml.data.pipeline --config $(DATA_CONFIG) --log-mlflow

## Remove generated splits/manifest outputs (keeps the raw source cache and frozen golden set)
data-clean:
	rm -f ml/data/artifacts/train.jsonl ml/data/artifacts/val.jsonl ml/data/artifacts/test.jsonl
	rm -f ml/data/artifacts/manifest.json ml/data/artifacts/token_length_histogram.json

## Run Python (ruff + mypy) and Go (go vet) linters
lint:
	uv run ruff check ml services/ai-service
	uv run mypy ml services/ai-service
	cd services/core-go && go vet ./...

## Run Python (pytest) and Go (go test) unit test suites
test:
	uv run pytest
	cd services/core-go && go test -race ./...

## Stop services, remove volumes, and clean local caches
clean:
	$(COMPOSE) $(PROFILE_FLAGS) down -v --remove-orphans
	rm -rf .pytest_cache .mypy_cache .ruff_cache

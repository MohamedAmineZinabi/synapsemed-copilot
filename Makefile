# SynapseMed Copilot — Monorepo Entry Points
# Works with GNU Make (Git Bash / WSL2 / Linux / macOS) or invoke the underlying
# commands directly from Windows PowerShell.

COMPOSE := docker compose --env-file .env -f deploy/docker-compose.yml
PROFILE ?= core

.PHONY: up down logs lint test clean

## Start core services and wait until healthy
up:
	$(COMPOSE) --profile $(PROFILE) up -d --build --wait

## Stop and remove containers
down:
	$(COMPOSE) --profile $(PROFILE) down

## Follow logs for active services
logs:
	$(COMPOSE) --profile $(PROFILE) logs -f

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
	$(COMPOSE) --profile $(PROFILE) down -v --remove-orphans
	rm -rf .pytest_cache .mypy_cache .ruff_cache

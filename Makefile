# =====================================================================
# Legal/Financial Auditor — Makefile
# =====================================================================

.PHONY: help install dev test test-unit test-integration lint format \
        seed seed-reset up down logs shell qdrant-ui build clean

# Default target
help:
	@echo ""
	@echo "  Legal/Financial Auditor — Available Commands"
	@echo "  ─────────────────────────────────────────────"
	@echo "  Setup:"
	@echo "    install          Install production dependencies (uv)"
	@echo "    dev              Install all dependencies including dev tools"
	@echo "    .env             Copy .env.example → .env (edit before use)"
	@echo ""
	@echo "  Development:"
	@echo "    up               Start Qdrant + API (Docker Compose)"
	@echo "    down             Stop all containers"
	@echo "    seed             Load compliance rules into Qdrant"
	@echo "    seed-reset       Drop all collections then re-seed"
	@echo "    logs             Tail application logs"
	@echo "    shell            Open shell in running app container"
	@echo "    qdrant-ui        Open Qdrant Web UI in browser"
	@echo ""
	@echo "  Testing:"
	@echo "    test             Run all tests with coverage"
	@echo "    test-unit        Run unit tests only"
	@echo "    test-integration Run integration tests only"
	@echo ""
	@echo "  Code Quality:"
	@echo "    lint             Run ruff + mypy"
	@echo "    format           Auto-format with ruff"
	@echo ""
	@echo "  Docker:"
	@echo "    build            Build Docker image"
	@echo "    clean            Remove containers, volumes, images"
	@echo ""


# ---- Setup ----

install:
	uv sync --no-dev

dev:
	uv sync --extra dev

.env:
	cp .env.example .env
	@echo "✅ Created .env — edit it and add your ANTHROPIC_API_KEY"


# ---- Docker Compose ----

up:
	docker compose up -d
	@echo "✅ Services started. API: http://localhost:8000/docs"
	@echo "   Qdrant UI: http://localhost:6333/dashboard"

down:
	docker compose down

logs:
	docker compose logs -f app

shell:
	docker compose exec app bash

qdrant-ui:
	open http://localhost:6333/dashboard || xdg-open http://localhost:6333/dashboard


# ---- Database Seeding ----

seed:
	@echo "🌱 Seeding compliance rules into Qdrant..."
	docker compose --profile seed run --rm seed
	@echo "✅ Seed complete. Run 'curl http://localhost:8000/ready' to verify."

seed-reset:
	@echo "⚠️  Resetting all Qdrant collections and re-seeding..."
	docker compose --profile seed run --rm seed python scripts/seed_compliance_db.py --reset
	@echo "✅ Reset + seed complete."

seed-local:
	@echo "🌱 Seeding locally (no Docker)..."
	PYTHONPATH=src uv run python scripts/seed_compliance_db.py


# ---- Testing ----

test:
	uv run pytest tests/ -v \
		--cov=src/auditor \
		--cov-report=term-missing \
		--cov-report=html:htmlcov \
		--tb=short

test-unit:
	uv run pytest tests/unit/ -v --tb=short

test-integration:
	uv run pytest tests/integration/ -v --tb=short -s


# ---- Code Quality ----

lint:
	uv run ruff check src/ tests/
	uv run mypy src/auditor/ --ignore-missing-imports

format:
	uv run ruff format src/ tests/
	uv run ruff check --fix src/ tests/


# ---- Docker Build ----

build:
	docker compose build app

clean:
	docker compose down -v --remove-orphans
	docker image rm legal-financial-auditor-app 2>/dev/null || true
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name htmlcov -exec rm -rf {} + 2>/dev/null || true
	rm -f .coverage


# ---- Local dev server (no Docker) ----

run:
	PYTHONPATH=src uv run uvicorn auditor.api.app:create_app \
		--factory \
		--host 0.0.0.0 \
		--port 8000 \
		--reload \
		--log-level warning

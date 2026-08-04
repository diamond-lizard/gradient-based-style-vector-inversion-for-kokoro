.DEFAULT_GOAL := help

.PHONY: help
help:
	@echo "Available targets:"
	@echo "  make mypy             - run strict type checking (src, tests)"
	@echo "  make ruff             - run linting (src, tests)"
	@echo "  make ruff-fix         - run linting with automatic fixes (src, tests)"
	@echo "  make test             - run ruff, then mypy, then the fast non-integration test suite"
	@echo "  make test-integration - run only the integration-marked test suite"

.PHONY: mypy
mypy:
	uv run mypy src tests

.PHONY: ruff
ruff:
	uv run ruff check src tests

.PHONY: ruff-fix
ruff-fix:
	uv run ruff check --fix src tests

.PHONY: test
test: ruff mypy
	uv run pytest

.PHONY: test-integration
test-integration:
	uv run pytest tests/integration -m integration

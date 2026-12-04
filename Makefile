.PHONY: all help format-check format check test test-slow

check_dirs := src tests scripts run_agent.py generate_multiturn_benchmark.py

all: format-check check

help:
	@echo "Targets: format-check, format, check, test, test-slow"

format-check:
	uvx ruff check $(check_dirs)
	uvx ruff format --check $(check_dirs)

format:
	uvx ruff check $(check_dirs) --fix
	uvx ruff format $(check_dirs)

check:
	uvx ty check src

test:
	uv run pytest tests

test-slow:
	uv run pytest tests -rA

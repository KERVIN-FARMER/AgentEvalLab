# Development

The public project is named AgentEvalLab. Python imports and existing CLI module
paths retain `medharnessbench` for compatibility with the original ZIP code.

Python 3.12+ and uv are required. Install dependencies with `uv sync --group dev`.
The lockfile is versioned for reproducible installation; update it together with
pyproject.toml when changing dependencies.

```sh
make                 # format/lint check and type check
make format-check
make format
make check
make test
make test-slow
```

Windows without Make can use:

```sh
uvx ruff check src tests scripts run_agent.py generate_multiturn_benchmark.py
uvx ruff format --check src tests scripts run_agent.py generate_multiturn_benchmark.py
uvx ty check src
uv run pytest tests
```

`make test-slow` runs the full existing suite with detailed reporting; no separate
live-model test suite is enabled. All routine tests use synthetic data and mocked
provider calls. Do not invoke paid model stages as a substitute for unit tests.
New CLI tools use Typer; retain existing CLI flags when maintaining older tools.

Existing local environments can run `uv run --no-sync pytest tests`; `--no-sync`
does not verify that installed packages match the lockfile. See the [README](../README.md) and [case study](CASE_STUDY.md) for the recorded
verification and its limits.

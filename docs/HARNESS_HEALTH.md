# Local harness health checks

The optional health checker supports OpenClaw, Hermes and Codex. Install and
configure the selected CLIs separately; no personal configuration or credentials
are included in this repository. The existing adapters use provider-specific
model names and Windows installation paths; inspect the CLI options and adapters
before using another environment.

```sh
# Installation checks and OpenClaw gateway health; no model requests
uv run python scripts/check_agent_harnesses.py

# Explicit paid synthetic model calls
uv run python scripts/check_agent_harnesses.py --live
uv run python scripts/check_agent_harnesses.py --live --tools --harness codex

# Offline regression tests
uv run pytest tests/test_agent_harness_health.py
```

Default live deadline: 180 seconds per harness, one round. `--rounds` and
`--interval` request finite repeated checks; no background service is installed.
Reports are private and stored outside the repository under
`~/.harness-health/runs/`. Environment secrets and common token patterns are
redacted, but reports should still remain private.

File probes use an unpredictable synthetic token, not patient records. Exit code
alone is insufficient; the checker compares the final answer with that token.
Temporary working directories do not themselves provide a security boundary.
OpenClaw uses its configured gateway; Hermes oneshot uses its file toolset and
its native approval behavior. Do not substitute untrusted prompts for the probes.

For MCQ work, use the separately isolated runner described in MCQ_WORKFLOW.md.
Health checks verify operational behavior, not benchmark performance or clinical
quality. Historical machine-specific repairs are retained in the private archive.

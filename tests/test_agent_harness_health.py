"""Offline regression tests for synthetic harness checks."""

import importlib.util
import json
from pathlib import Path

from typer.testing import CliRunner

SPEC = importlib.util.spec_from_file_location(
    "harness_health", Path(__file__).parents[1] / "scripts/check_agent_harnesses.py"
)
assert SPEC is not None and SPEC.loader is not None
health = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(health)


def test_redacts_environment_secrets(monkeypatch):
    monkeypatch.setenv("EXAMPLE_API_KEY", "private_example_123")
    assert "private_example_123" not in health.redact("key=private_example_123")
    assert "sk-private-example" not in health.redact("key=sk-private-example")


def test_openclaw_does_not_accept_echoed_prompt(tmp_path):
    result = {"stdout": json.dumps({"status": "error", "prompt": "TOKEN"})}
    assert health.final_text("openclaw", result, tmp_path / "answer") == ""


def test_codex_uses_final_file_not_echoed_events(tmp_path):
    output = tmp_path / "answer"
    assert health.final_text("codex", {"stdout": "TOKEN"}, output) == ""
    output.write_text("TOKEN\n", encoding="utf-8")
    assert health.final_text("codex", {}, output) == "TOKEN"


def test_workspace_cleanup():
    with health.workspace("offline-test") as directory:
        assert directory.is_dir()
        (directory / "fixture").write_text("synthetic", encoding="utf-8")
    assert not directory.exists()


def test_tools_require_explicit_live():
    result = CliRunner().invoke(health.app, ["--tools"])
    assert result.exit_code != 0
    assert "requires --live" in result.output


def test_default_does_not_call_model(tmp_path, monkeypatch):
    monkeypatch.setattr(health.shutil, "which", lambda name: "fake-cli")
    monkeypatch.setattr(
        health, "execute", lambda *args: {"ok": True, "stdout": '{"ok":true}'}
    )

    def unexpected(*args):
        raise AssertionError("Offline mode must not call a model")

    monkeypatch.setattr(health, "probe", unexpected)
    result = CliRunner().invoke(health.app, ["--output", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert len(list(tmp_path.rglob("round_001.json"))) == 1

"""Offline tests for native harness invocation and response parsing."""

import json
from pathlib import Path

from medharnessbench import harness_adapters as adapters


def test_builds_pinned_native_commands_and_preserves_existing_tool_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    for harness in ("openclaw", "codex", "hermes", "pi"):
        command = adapters._command(harness, tmp_path, tmp_path / "out.txt", tmp_path / "prompt.txt")
        assert command
    openclaw = adapters._command("openclaw", tmp_path, tmp_path / "out", tmp_path / "prompt")
    assert "custom-api-bianxie-ai/gpt-6-luna" in openclaw
    assert "--code-mode" in openclaw and "direct" in openclaw
    codex = adapters._command("codex", tmp_path, tmp_path / "out", tmp_path / "prompt")
    assert "gpt-6-luna" in codex and "--ephemeral" in codex
    assert "--sandbox" in codex and "read-only" in codex
    hermes = adapters._command("hermes", tmp_path, tmp_path / "out", tmp_path / "prompt")
    assert "bianxie" in " ".join(hermes)
    pi = adapters._command("pi", tmp_path, tmp_path / "out", tmp_path / "prompt")
    assert "bianxie-gpt" in pi and "gpt-6-luna" in pi
    assert "--no-tools" not in pi


def test_openclaw_extracts_final_payload_only():
    text, tool_count = adapters._text_from_openclaw(
        json.dumps({"status": "ok", "payloads": [{"text": "final"}], "toolSummary": {"calls": 2}})
    )
    assert text == "final"
    assert tool_count == 2
    assert adapters._text_from_openclaw(json.dumps({"status": "ok", "final": "fallback"}))[0] == "fallback"
    assert adapters._text_from_openclaw('{"status":"error"}')[0] == ""


def test_openclaw_cleanup_exit_keeps_completed_answer(monkeypatch, tmp_path):
    class CompletedProcess:
        returncode = 1
        stdout = json.dumps({
            "status": "ok", "final": "completed answer", "error": {"kind": "cleanup"}
        })

    monkeypatch.setattr(adapters.tempfile, "TemporaryDirectory", lambda **kwargs: _TemporaryDirectory(tmp_path))
    monkeypatch.setattr(adapters.subprocess, "run", lambda *args, **kwargs: CompletedProcess())
    result = adapters.invoke_harness("openclaw", "synthetic prompt")
    assert result["status"] == "success"
    assert result["answer"] == "completed answer"
    assert result["error_category"] == "cleanup_exit"


class _TemporaryDirectory:
    def __init__(self, path):
        self.path = path
    def __enter__(self):
        self.path.mkdir(exist_ok=True)
        return str(self.path)
    def __exit__(self, *args):
        return False


def test_codex_extracts_final_file_and_counts_observed_tool_events(tmp_path):
    output = tmp_path / "answer.txt"
    output.write_text("answer", encoding="utf-8")
    events = "\n".join(
        json.dumps({"type": "item.completed", "item": {"type": item_type}})
        for item_type in ("agent_message", "mcp_tool_call", "command_execution")
    )
    assert adapters._text_from_codex(events, output) == ("answer", 2)


def test_pi_parses_json_events_and_observed_tools():
    events = [
        {"type": "message_update", "assistantMessageEvent": {"type": "toolcall_start"}},
        {"type": "message_end", "message": {"role": "assistant", "content": [{"type": "text", "text": "result"}]}},
    ]
    text, count = adapters._text_from_pi("\n".join(map(json.dumps, events)))
    assert text == "result"
    assert count == 1


def test_render_transcript_keeps_turn_order_and_roles():
    rendered = adapters.render_transcript(
        [
            {"role": "system", "content": "safety"},
            {"role": "user", "content": "turn 1"},
            {"role": "assistant", "content": "answer 1"},
            {"role": "user", "content": "turn 2"},
        ]
    )
    assert rendered.index("safety") < rendered.index("turn 1") < rendered.index("answer 1") < rendered.index("turn 2")

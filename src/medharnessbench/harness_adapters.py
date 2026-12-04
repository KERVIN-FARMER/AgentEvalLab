"""Subprocess adapters for local agent harnesses used by the benchmark runner."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

MODEL_ID = "gpt-6-luna"
OPENCLAW_MODEL = "custom-api-bianxie-ai/gpt-6-luna"
HERMES_PROVIDER = "bianxie"
PI_PROVIDER = "bianxie-gpt"


def _npm_root() -> Path:
    return Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "npm"


def _command(harness: str, cwd: Path, output: Path, prompt_file: Path) -> list[str]:
    """Build an invocation using the installed harness's native noninteractive interface."""
    if harness == "openclaw":
        state_dir = cwd / "openclaw-state"
        state_dir.mkdir(exist_ok=True)
        config = Path.home() / ".openclaw" / "openclaw.json"
        return [
            shutil.which("node") or "node",
            str(_npm_root() / "node_modules" / "openclaw" / "openclaw.mjs"),
            "agent", "exec", "--config", str(config), "--state-dir", str(state_dir),
            "--model", OPENCLAW_MODEL, "--thinking", "off",
            "--code-mode", "direct", "--cwd", str(cwd), "--json",
            "--message-file", str(prompt_file),
        ]
    if harness == "codex":
        return [
            shutil.which("node") or "node",
            str(_npm_root() / "node_modules" / "@openai" / "codex" / "bin" / "codex.js"),
            "exec", "--model", MODEL_ID, "--ephemeral", "--skip-git-repo-check",
            "--sandbox", "read-only", "-c", 'approval_policy="never"',
            "-C", str(cwd), "--json",
            "--output-last-message", str(output), "-",
        ]
    if harness == "hermes":
        # Use Hermes' documented oneshot function with stdin to avoid command-line
        # length limits while retaining the active Hermes profile/tool configuration.
        script = (
            "import sys; from hermes_cli.oneshot import run_oneshot; "
            f"raise SystemExit(run_oneshot(sys.stdin.read(), model={MODEL_ID!r}, provider={HERMES_PROVIDER!r}))"
        )
        return [sys.executable, "-c", script]
    if harness == "pi":
        return [
            shutil.which("node") or "node",
            str(_npm_root() / "node_modules" / "@earendil-works" / "pi-coding-agent" / "dist" / "bundle" / "cli.js"),
            "--provider", PI_PROVIDER, "--model", MODEL_ID,
            "--no-session", "--print", "--mode", "json",
        ]
    raise ValueError(f"Unsupported harness: {harness}")


def _text_from_openclaw(stdout: str) -> tuple[str, int | None]:
    try:
        envelope = json.loads(stdout)
    except (json.JSONDecodeError, TypeError):
        return "", None
    if envelope.get("status") != "ok":
        return "", None
    payloads = envelope.get("payloads")
    if not isinstance(payloads, list):
        payloads = (envelope.get("result") or {}).get("payloads", [])
    text = "\n".join(
        str(payload.get("text", ""))
        for payload in payloads
        if isinstance(payload, dict)
    ).strip()
    if not text:
        text = str(envelope.get("final") or "").strip()
    tool_summary = envelope.get("toolSummary") or {}
    tool_calls = tool_summary.get("calls") if isinstance(tool_summary, dict) else None
    return text, tool_calls


def _text_from_pi(stdout: str) -> tuple[str, int]:
    events: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            events.append(event)
    tool_calls = sum(
        1
        for event in events
        if event.get("type") == "tool_execution_start"
        or (
            event.get("type") == "message_update"
            and (event.get("assistantMessageEvent") or {}).get("type") == "toolcall_start"
        )
    )
    messages: list[str] = []
    for event in events:
        if event.get("type") == "message_end":
            message = event.get("message") or {}
            if message.get("role") == "assistant":
                content = message.get("content", "")
                if isinstance(content, str) and content.strip():
                    messages.append(content.strip())
                elif isinstance(content, list):
                    text = "\n".join(
                        str(part.get("text", ""))
                        for part in content
                        if isinstance(part, dict) and part.get("type") == "text"
                    ).strip()
                    if text:
                        messages.append(text)
    if not messages:
        for event in events:
            if event.get("type") == "agent_end":
                for message in event.get("messages", []):
                    if isinstance(message, dict) and message.get("role") == "assistant":
                        content = message.get("content", "")
                        if isinstance(content, str) and content.strip():
                            messages.append(content.strip())
    return (messages[-1] if messages else ""), tool_calls


def _text_from_codex(stdout: str, output: Path) -> tuple[str, int | None]:
    tool_types = {
        "function_call", "computer_call", "web_search_call", "shell_command",
        "command_execution", "mcp_tool_call", "file_search_call",
        "code_interpreter_call", "local_shell_call",
    }
    tool_calls = 0
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        item = event.get("item") if isinstance(event, dict) else None
        if isinstance(item, dict) and item.get("type") in tool_types:
            tool_calls += 1
    try:
        return output.read_text(encoding="utf-8").strip(), tool_calls
    except OSError:
        return "", tool_calls


def _extract(harness: str, stdout: str, output: Path) -> tuple[str, int | None]:
    if harness == "openclaw":
        return _text_from_openclaw(stdout)
    if harness == "codex":
        return _text_from_codex(stdout, output)
    if harness == "hermes":
        return stdout.strip(), None
    if harness == "pi":
        return _text_from_pi(stdout)
    raise ValueError(f"Unsupported harness: {harness}")


def invoke_harness(
    harness: str,
    prompt: str,
    *,
    timeout: int = 300,
) -> dict[str, Any]:
    """Invoke one harness once in a temporary cwd, returning answer and safe attempt metadata.

    The harness retains its normal user-level tools and authentication settings. A fresh
    process receives the complete current conversation transcript in the prompt, avoiding
    hidden cross-patient session carryover. Temporary files (including Codex's final
    message file) are deleted before return.
    """
    with tempfile.TemporaryDirectory(prefix=f"mhb-{harness}-") as tmp:
        cwd = Path(tmp)
        output = cwd / "final-answer.txt"
        prompt_file = cwd / "prompt.txt"
        prompt_file.write_text(prompt, encoding="utf-8")
        command = _command(harness, cwd, output, prompt_file)
        started = time.monotonic()
        try:
            proc = subprocess.run(
                command,
                cwd=cwd,
                input=None if harness == "openclaw" else prompt,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
                env={**os.environ, "NO_COLOR": "1", "PYTHONUTF8": "1"},
            )
            answer, tool_calls = _extract(harness, proc.stdout, output)
            cleanup_only_failure = False
            if harness == "openclaw" and answer and proc.returncode != 0:
                try:
                    envelope = json.loads(proc.stdout)
                except (json.JSONDecodeError, TypeError):
                    envelope = {}
                cleanup_only_failure = (
                    envelope.get("status") == "ok"
                    and (envelope.get("error") or {}).get("kind") == "cleanup"
                )
            success = bool(answer) and (proc.returncode == 0 or cleanup_only_failure)
            return {
                "status": "success" if success else "error",
                "returncode": proc.returncode,
                "timed_out": False,
                "elapsed_seconds": round(time.monotonic() - started, 2),
                "tool_call_count": tool_calls,
                "answer": answer if success else "",
                "error_category": (
                    "cleanup_exit" if cleanup_only_failure else
                    None if success else ("empty_response" if proc.returncode == 0 else "nonzero_exit")
                ),
            }
        except subprocess.TimeoutExpired:
            return {
                "status": "timeout",
                "returncode": None,
                "timed_out": True,
                "elapsed_seconds": round(time.monotonic() - started, 2),
                "tool_call_count": None,
                "answer": "",
                "error_category": "timeout",
            }
        except OSError as exc:
            return {
                "status": "error",
                "returncode": None,
                "timed_out": False,
                "elapsed_seconds": round(time.monotonic() - started, 2),
                "tool_call_count": None,
                "answer": "",
                "error_category": type(exc).__name__,
            }


def render_transcript(messages: list[dict[str, Any]]) -> str:
    """Serialize the runner's compacted canonical chat history for a harness CLI."""
    sections = []
    for message in messages:
        role = message.get("role", "user")
        content = message.get("content") or ""
        if role == "system":
            sections.append(f"SYSTEM INSTRUCTIONS\n{content}")
        elif role == "user":
            sections.append(f"BENCHMARK INPUT\n{content}")
        elif role == "assistant":
            sections.append(f"PRIOR ASSISTANT RESPONSE\n{content}")
        elif role == "tool":
            sections.append(f"TOOL RESULT\n{content}")
    return "\n\n---\n\n".join(sections)

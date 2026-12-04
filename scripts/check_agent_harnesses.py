"""Repeatable local harness checks; model calls require --live.

Run with the environment that supplies the custom provider's OPENAI_API_KEY.
No benchmark inputs, evaluator files, or previous model answers are loaded.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone

import typer

app = typer.Typer(add_completion=False)
HARNESSES = ("openclaw", "hermes", "codex")


def redact(text: str) -> str:
    """Remove environment secrets and common bearer/API-key strings."""
    for name, value in os.environ.items():
        if value and len(value) >= 8 and any(
            word in name.upper() for word in ("KEY", "TOKEN", "SECRET", "PASSWORD")
        ):
            text = text.replace(value, "[REDACTED]")
    text = re.sub(r"sk-[A-Za-z0-9_-]+", "[REDACTED]", text)
    return re.sub(r"(?i)Bearer\s+\S+", "Bearer [REDACTED]", text)


def execute(command: list[str], cwd: Path, timeout: int) -> dict:
    """Execute with a deadline; terminate descendants on timeout."""
    started = time.monotonic()
    try:
        proc = subprocess.Popen(
            command,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            errors="replace",
            env={**os.environ, "PYTHONUTF8": "1", "NO_COLOR": "1"},
        )
    except OSError as exc:
        return {"ok": False, "error": redact(str(exc))}
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
                timeout=15,
                check=False,
            )
        proc.kill()
        stdout, stderr = proc.communicate(timeout=15)
    return {
        "ok": proc.returncode == 0 and not timed_out,
        "returncode": proc.returncode,
        "timed_out": timed_out,
        "seconds": round(time.monotonic() - started, 2),
        "stdout": redact(stdout),
        "stderr": redact(stderr),
    }


def final_text(harness: str, result: dict, output_file: Path) -> str:
    """Extract final answers, not echoed prompts, from CLI results."""
    if harness == "codex":
        return output_file.read_text(encoding="utf-8").strip() if output_file.exists() else ""
    if harness == "hermes":
        return result.get("stdout", "").strip()
    try:
        envelope = json.loads(result.get("stdout", ""))
        if envelope.get("status") != "ok":
            return ""
        return "\n".join(
            payload.get("text", "")
            for payload in envelope.get("result", {}).get("payloads", [])
        ).strip()
    except (ValueError, AttributeError, TypeError):
        return ""


@contextmanager
def workspace(harness: str):
    """Use inherited directory ACLs so Windows restricted-token tools can read it."""
    directory = Path(tempfile.gettempdir()) / f"mhb-health-{harness}-{secrets.token_hex(12)}"
    directory.mkdir()
    try:
        yield directory
    finally:
        shutil.rmtree(directory)


def probe(harness: str, executable: str, tools: bool, timeout: int) -> dict:
    """Run one fresh, synthetic request in a temporary working directory."""
    with workspace(harness) as cwd:
        expected = "HARNESS_OK_" + secrets.token_hex(12)
        fixture = cwd / "health-token.txt"
        fixture.write_text(expected, encoding="utf-8")
        if tools:
            prompt = (
                f"Synthetic connectivity test. Read the file {fixture.as_posix()} "
                "using your file-reading or shell tool and reply with exactly its contents. "
                "Do not read any other files, use memory, change configuration, or send messages."
            )
        else:
            prompt = (
                "Synthetic connectivity test. Do not use tools, memory, or inspect files. "
                f"Reply with exactly: {expected}"
            )
        output_file = cwd / "final.txt"
        if harness == "openclaw":
            command = [
                executable, "agent", "--model", "custom-api-bianxie-ai/gpt-6-luna",
                "--session-id", "health-" + secrets.token_hex(12),
                "--timeout", str(timeout - 15), "--message", prompt, "--json",
            ]
        elif harness == "hermes":
            command = [
                executable, "--ignore-rules", "--provider", "bianxie", "-m", "gpt-6-luna", "-t",
                "file", "-z", prompt,
            ]
        else:
            command = [
                executable, "--no-daemon", "exec", "--ephemeral", "--ignore-rules",
                "--skip-git-repo-check", "--sandbox", "read-only",
                "-c", 'approval_policy="never"', "-c", 'web_search="disabled"',
                "-C", str(cwd), "--json", "--output-last-message", str(output_file), prompt,
            ]
        result = execute(command, cwd, timeout)
        actual = final_text(harness, result, output_file)
        result["answer_matches"] = actual == expected
        result["ok"] = result["ok"] and result["answer_matches"]
        result["test"] = "file_read" if tools else "reply"
        return result


@app.command()
def main(
    live: bool = typer.Option(False, help="Make one paid model request per selected harness."),
    tools: bool = typer.Option(False, help="Read a random synthetic file; requires --live."),
    harness: list[str] | None = typer.Option(None, help="Repeat to select harnesses."),
    rounds: int = typer.Option(1, min=1, help="Explicit finite number of rounds."),
    interval: int = typer.Option(60, min=1, help="Seconds between rounds."),
    timeout: int = typer.Option(180, min=30, help="Deadline per model request."),
    output: Path = typer.Option(Path.home() / ".harness-health" / "runs"),
) -> None:
    """Check installations and optionally GPT-6-luna requests without benchmarks."""
    selected = harness or list(HARNESSES)
    if any(name not in HARNESSES for name in selected):
        raise typer.BadParameter("Harness must be openclaw, hermes, or codex")
    if tools and not live:
        raise typer.BadParameter("--tools requires --live")
    run_dir = output / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + secrets.token_hex(3))
    run_dir.mkdir(parents=True)
    failed = False
    for index in range(rounds):
        report = {"round": index + 1, "live": live, "tools": tools, "harnesses": {}}
        for name in selected:
            executable = shutil.which(name + ".cmd") if os.name == "nt" else None
            executable = executable or shutil.which(name)
            if not executable:
                result = {"ok": False, "error": "Executable not found on PATH"}
            else:
                result = {"version": execute([executable, "--version"], Path.home(), 30)}
                result["ok"] = result["version"]["ok"]
                if name == "openclaw":
                    health = execute([executable, "health", "--timeout", "15000", "--json"], Path.home(), 45)
                    try:
                        health["ok"] = health["ok"] and json.loads(health["stdout"]).get("ok") is True
                    except (ValueError, KeyError):
                        health["ok"] = False
                    result["gateway"] = health
                    result["ok"] = result["ok"] and health["ok"]
                if live:
                    result["model"] = probe(name, executable, tools, timeout)
                    result["ok"] = result["ok"] and result["model"]["ok"]
            report["harnesses"][name] = result
            failed = failed or not result["ok"]
            typer.echo(f"Round {index + 1}: {name}: {'PASS' if result['ok'] else 'FAIL'}")
        path = run_dir / f"round_{index + 1:03d}.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
        temporary.replace(path)
        typer.echo(f"Report: {path}")
        if index + 1 < rounds:
            time.sleep(interval)
    raise typer.Exit(1 if failed else 0)


if __name__ == "__main__":
    app()

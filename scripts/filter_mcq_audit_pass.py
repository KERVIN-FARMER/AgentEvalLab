"""Create a separate pass-only evaluator checkpoint without modifying source items."""

import copy
import json
from pathlib import Path

import typer

from medharnessbench.mcq_protocol import fingerprint, write_json


def main(source: Path, destination: Path) -> None:
    """Retain only current, passing audits; record exclusions in a new checkpoint."""
    if destination.exists():
        raise typer.BadParameter("Destination exists; use a new version")
    state = copy.deepcopy(json.loads(source.read_text(encoding="utf-8")))
    kept = []
    excluded = []
    for record in state["results"].values():
        if not record.get("item") or record.get("generation_skip"):
            continue
        audit = record.get("audit") or {}
        if audit.get("status") == "pass" and record.get(
            "audit_item_sha256"
        ) == fingerprint(record["item"]):
            kept.append(record["turn_id"])
            continue
        reason = f"Audit-pass filter excluded item: status={audit.get('status', 'unknown')}; {audit.get('reason', '')}"
        record["generation_skip"] = {"reason": reason, "category": "audit_filter"}
        record["manual_curation"] = {"action": "exclude", "rationale": reason}
        excluded.append(record["turn_id"])
    state["audit_filter"] = {
        "source": str(source),
        "rule": "pass and matching item fingerprint; no rewriting",
        "kept_turns": kept,
        "excluded_turns": excluded,
    }
    write_json(destination, state)
    typer.echo(
        f"Kept {len(kept)}; audit-filter exclusions {excluded}; saved {destination}"
    )


if __name__ == "__main__":
    typer.run(main)

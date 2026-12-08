"""The manager's own note for each gameweek: their call (following the engine or not) and
why. Written on the dashboard to the store (collection ``data/fpl/notes``, one document
``gwNN`` per gameweek), restored by the refresh routine to ``data/notes/gwNN.json``, and
shown beside each graded gameweek with what the call netted against the engine's."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

CHOICES = ("Following the engine", "Going my own way", "Not decided")


def load(notes_dir: Path) -> dict[int, dict[str, Any]]:
    """{gw: note} from ``gwNN.json`` files; unreadable or mislabelled files are skipped."""
    out: dict[int, dict[str, Any]] = {}
    if not notes_dir.exists():
        return out
    for p in sorted(notes_dir.glob("gw*.json")):
        try:
            d = json.loads(p.read_text())
            gw = int(d.get("gw") or p.stem[2:])
        except (ValueError, json.JSONDecodeError, AttributeError):
            continue
        out[gw] = {"choice": str(d.get("choice") or ""), "note": str(d.get("note") or "")[:2000],
                   "updated_utc": str(d.get("updated_utc") or "")}
    return out


def merge(summary: dict[str, Any], note: dict[str, Any] | None) -> dict[str, Any]:
    """Add the note to a ``review_gw`` summary row."""
    summary["your_choice"] = note["choice"] if note else ""
    summary["your_note"] = note["note"] if note else ""
    return summary

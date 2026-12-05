"""Manager preferences from ``prefs.toml`` at the repo root (``FPL_PREFS`` overrides the
path): players never to buy (``avoid``, FPL web names). Applied as ``OptInput.banned``."""

from __future__ import annotations

import logging
import os
import tomllib
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)
DEFAULT = Path(__file__).resolve().parents[2] / "prefs.toml"


def load(path: Path | None = None) -> dict:
    p = Path(os.environ.get("FPL_PREFS", "")) if os.environ.get("FPL_PREFS") else (
        path or DEFAULT)
    if not p.exists():
        return {}
    return tomllib.loads(p.read_text())


def avoided(players: pd.DataFrame, prefs: dict | None = None) -> set[int]:
    """Element ids of avoided players (``players``: the engine frame with a ``name``
    column). A name that matches nobody is logged, not fatal."""
    names = (prefs if prefs is not None else load()).get("avoid", [])
    out: set[int] = set()
    for n in names:
        hit = players.index[players["name"] == n]
        if len(hit) == 0:
            log.warning("prefs: no player named %r", n)
        out |= {int(e) for e in hit}
    return out

"""Training data for the minutes model (v2): last season's matches and availability flags.

- **Matches:** the vaastav mirror's ``merged_gw.csv`` for the previous season (the same
  cached download the team prior uses), in the engine's ``player_matches`` format.
- **Flags:** FPL-Core-Insights keeps one ``playerstats.csv`` per gameweek (FPL bootstrap
  fields incl. ``status`` and ``chance_of_playing_next_round``), updated several times a day
  until the next gameweek starts. The GW n-1 file is therefore the flag state shortly before
  the GW n deadline (checked on 2025-26: its cumulative minutes match the totals through
  GW n-1 on 99.9% of rows). Its ``id`` is the FPL element id of that season.

Re-verify the season names and URLs each season (``PRIOR_SEASON``, ``CI_SEASONS``).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from fpl.api.models import Fixture
from fpl.data.features import build_player_features, minutes_context
from fpl.data.priors import MIRROR, PRIOR_SEASON, _get_csv
from fpl.data.tables import team_matches_frame

log = logging.getLogger(__name__)

CI_RAW = "https://raw.githubusercontent.com/olbauday/FPL-Core-Insights/main/data"
CI_SEASONS = {"2025-26": "2025-2026", "2026-27": "2026-2027"}
CURRENT_SEASON = "2026-27"
FLAG_COLS = ["id", "status", "chance_of_playing_next_round"]


@dataclass
class MinutesData:
    """``extra``: last season's rows with v2 features (training only; its element ids are
    last season's). ``flags``: this season's element, round, status, chance."""

    extra: pd.DataFrame
    flags: pd.DataFrame


def _ci_flags(data_dir: Path, season: str, gw: int, fresh: bool) -> pd.DataFrame | None:
    ci = CI_SEASONS[season]
    sub = datetime.now(UTC).strftime("%Y-%m-%d") if fresh else "final"
    cache = data_dir / "external" / "ci_flags" / ci / sub / f"GW{gw}.csv"
    url = f"{CI_RAW}/{ci}/By%20Gameweek/GW{gw}/playerstats.csv"
    try:
        d = _get_csv(url, cache)
    except Exception as e:  # missing gameweek or network: that round has no flags
        log.info("no flags for %s GW%s: %s", season, gw, e)
        return None
    d = d[[c for c in FLAG_COLS if c in d]].rename(
        columns={"id": "element", "chance_of_playing_next_round": "chance"})
    d["round"] = gw + 1
    return d


def season_flags(data_dir: Path, season: str, last_gw: int, final: bool) -> pd.DataFrame:
    """Flags for rounds 2..last_gw+1 (from the GW 1..last_gw files)."""
    parts = []
    for gw in range(1, last_gw + 1):
        d = _ci_flags(data_dir, season, gw, fresh=not final and gw >= last_gw - 1)
        if d is not None:
            parts.append(d)
        time.sleep(0.05)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["element", "status", "chance", "round"])


def prior_season_tables(data_dir: Path, season: str = PRIOR_SEASON):
    from fpl.backtest.past_season import player_matches_from_merged_gw
    ext = data_dir / "external" / season
    gw = _get_csv(f"{MIRROR}/{season}/gws/merged_gw.csv", ext / "merged_gw.csv")
    teams = _get_csv(f"{MIRROR}/{season}/teams.csv", ext / "teams.csv")
    fx = _get_csv(f"{MIRROR}/{season}/fixtures.csv", ext / "fixtures.csv")
    pm = player_matches_from_merged_gw(gw, teams).reset_index(drop=True)
    fixtures = [Fixture(id=int(r.id), event=int(r.event), kickoff_time=r.kickoff_time,
                        team_h=int(r.team_h), team_a=int(r.team_a),
                        team_h_score=int(r.team_h_score), team_a_score=int(r.team_a_score),
                        finished=True)
                for r in fx.dropna(subset=["event", "team_h_score"]).itertuples()]
    return pm, team_matches_frame(pm, fixtures)


def prior_season_features(data_dir: Path, season: str = PRIOR_SEASON) -> pd.DataFrame:
    pm, tm = prior_season_tables(data_dir, season)
    flags = season_flags(data_dir, season, int(pm["round"].max()) - 1, final=True)
    f = minutes_context(build_player_features(pm, tm), flags)
    f["season"] = season
    return f


def load(data_dir: Path, current_last_gw: int) -> MinutesData | None:
    """Everything v2 needs, or None (with a warning) when a source is unreachable, in which
    case the engine keeps the v1 minutes model."""
    try:
        extra = prior_season_features(data_dir)
        flags = season_flags(data_dir, CURRENT_SEASON, current_last_gw, final=False)
    except Exception as e:
        log.warning("minutes v2 data unavailable, using v1: %s", e)
        return None
    if extra.empty or flags.empty or extra["flag_known"].mean() < 0.5:
        log.warning("minutes v2 data incomplete, using v1")
        return None
    return MinutesData(extra, flags)

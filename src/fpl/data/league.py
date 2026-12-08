"""Mini-league data: standings, every manager's season history, chips and latest picks.

The FPL API shows another manager's picks only from a deadline on, so before a deadline the
rivals' teams are the ones they fielded in the last gameweek (``League.picks_gw``); after it,
they are the teams they actually fielded. Only team names are kept, never the managers'
own names.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from fpl.api import endpoints as ep
from fpl.api.client import FPLAPIError, FPLClient

DEFAULT_LEAGUE_ID = 464118


@dataclass
class League:
    league_id: int
    name: str
    you: int
    picks_gw: int
    standings: pd.DataFrame  # entry, team, rank, last_rank, total, event_total, is_you
    history: pd.DataFrame  # entry, event, points, cost, total
    chips: pd.DataFrame  # entry, chip, event
    picks: pd.DataFrame  # entry, element, multiplier, slot, is_captain, is_vice, chip

    def to_json(self) -> dict:
        return {"league_id": self.league_id, "name": self.name, "you": self.you,
                "picks_gw": self.picks_gw,
                **{k: getattr(self, k).to_dict("records")
                   for k in ("standings", "history", "chips", "picks")}}

    @classmethod
    def from_json(cls, d: dict) -> League:
        cols = {"standings": ["entry", "team", "rank", "last_rank", "total", "event_total",
                              "is_you"],
                "history": ["entry", "event", "points", "cost", "total"],
                "chips": ["entry", "chip", "event"],
                "picks": ["entry", "element", "multiplier", "slot", "is_captain", "is_vice",
                          "chip"]}
        return cls(d["league_id"], d["name"], d["you"], d["picks_gw"],
                   **{k: pd.DataFrame(d[k], columns=cols[k]) for k in cols})

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json()))

    @classmethod
    def load(cls, path: Path) -> League | None:
        return cls.from_json(json.loads(path.read_text())) if path.exists() else None


def fetch_league(c: FPLClient, league_id: int, you: int, gw: int) -> League:
    """``gw``: the latest gameweek whose deadline has passed (its picks are public)."""
    stand, page, name = [], 1, ""
    while True:
        d = ep.league_classic_standings(c, league_id, page)
        name = d["league"]["name"]
        stand += d["standings"]["results"]
        if not d["standings"]["has_next"]:
            break
        page += 1
    st = pd.DataFrame([{"entry": r["entry"], "team": r["entry_name"], "rank": r["rank"],
                        "last_rank": r["last_rank"], "total": r["total"],
                        "event_total": r["event_total"], "is_you": r["entry"] == you}
                       for r in stand])
    hist, chips, picks = [], [], []
    for e in st["entry"]:
        e = int(e)
        h = ep.entry_history(c, e)
        hist += [{"entry": e, "event": r.event, "points": r.points,
                  "cost": r.event_transfers_cost, "total": r.total_points} for r in h.current]
        chips += [{"entry": e, "chip": ch.name, "event": ch.event} for ch in h.chips]
        try:
            p = ep.entry_picks(c, e, gw)
        except FPLAPIError:  # joined after that deadline
            continue
        picks += [{"entry": e, "element": x.element, "multiplier": x.multiplier,
                   "slot": x.position, "is_captain": x.is_captain,
                   "is_vice": x.is_vice_captain, "chip": p.active_chip or ""}
                  for x in p.picks]
    return League(league_id, name, you, gw, st, pd.DataFrame(hist), pd.DataFrame(chips),
                  pd.DataFrame(picks))


def league_eo(league: League, exclude_you: bool = True) -> pd.DataFrame:
    """Effective ownership among the league's other managers, in percent: the mean pick
    multiplier (0 bench, 1 starter, 2 captain, 3 triple captain) times 100, and the share
    who own the player at all."""
    p = league.picks
    if exclude_you:
        p = p[p["entry"] != league.you]
    n = p["entry"].nunique()
    if n == 0:
        return pd.DataFrame(columns=["element", "league_eo", "league_owned"])
    g = p.groupby("element")
    return pd.DataFrame({"league_eo": 100 * g["multiplier"].sum() / n,
                         "league_owned": 100 * g["entry"].nunique() / n}).reset_index()

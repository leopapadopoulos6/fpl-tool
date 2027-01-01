"""Which chips to plan now, how far ahead, and which to hold.

First-half chips (GW1-19) must be used by the GW19 deadline, so the planner always places
them. Second-half chips last to GW38, far beyond what the planner can search, and without
announced doubles or blanks every gameweek is worth about the same to a Bench Boost or a
Triple Captain. Placing them anyway would turn noise into advice (the first set-2 run, on
1 Jan 2027, put a Triple Captain in GW21 at 6.1 against 5.2-6.0 in every other week). So a
chip that can be carried past the planning horizon is played only when its best week
clearly beats a normal one; otherwise the advice is to hold it.

The hold rule is a judgment threshold, not backtested (chip timing as a whole is not):
- Bench Boost, Triple Captain, Free Hit: play only in a week worth at least ``HOLD_RATIO``
  times the chip's typical (median) week in the horizon. A double gameweek roughly doubles
  these chips, so 1.5 separates a double or blank from noise between single weeks.
- Wildcard: play only if it gains ``WC_PLAY_MIN`` expected points over the horizon, about
  two hits' worth; below that, the squad is close to what the Wildcard would build.
- The Free Hit is searched only when the horizon holds a blank or double gameweek: in a
  normal week it has nothing to fix.
"""

from __future__ import annotations

from collections import Counter
from statistics import median

from fpl.rules import ChipWindow

CHIP_TAIL_GWS = 4    # plan this many GWs past the chips' deadline (squad value after it)
CHIP_LOOKAHEAD = 8   # GWs searched when the chips' deadline is further away than this
HOLD_RATIO = 1.5     # Bench Boost / Triple Captain / Free Hit: best week vs typical week
WC_PLAY_MIN = 8.0    # Wildcard: minimum gain over the horizon
LAST_GW = 38

HOLD_RULE = (f"a chip that lasts past the planning horizon is played only if its best week "
             f"is worth at least {HOLD_RATIO:g}× its typical week (Bench Boost, Triple "
             f"Captain, Free Hit) or {WC_PLAY_MIN:g}+ expected points over the horizon "
             f"(Wildcard); the Free Hit is searched only when a blank or double is in range. "
             f"Judgment thresholds, not backtested")


def active_chips(available: list[ChipWindow], next_gw: int) -> list[ChipWindow]:
    """The chip set in play: the unused chips with the earliest deadline that has not passed
    (first half up to GW19, the second half after it)."""
    live = [w for w in available if w.stop_event >= next_gw]
    if not live:
        return []
    stop = min(w.stop_event for w in live)
    return [w for w in live if w.stop_event == stop]


def horizon_end(stop: int, next_gw: int, last_gw: int = LAST_GW) -> int:
    """Last GW to plan. A deadline within reach: plan to it plus a tail, so a late Wildcard
    keeps its value. A deadline further away: plan ``CHIP_LOOKAHEAD`` GWs (solve time grows
    with the horizon, and forecasts that far out say little)."""
    if stop <= next_gw + CHIP_LOOKAHEAD - 1:
        return min(last_gw, stop + CHIP_TAIL_GWS)
    return min(last_gw, next_gw + CHIP_LOOKAHEAD - 1)


def irregular_gws(fixtures, gws: list[int], team_ids: list[int]) -> dict[int, str]:
    """{gw: "blank" | "double" | "blank and double"} for GWs where some team plays no match
    or more than one."""
    count = {g: Counter() for g in gws}
    for f in fixtures:
        if f.event in count:
            count[f.event][f.team_h] += 1
            count[f.event][f.team_a] += 1
    out = {}
    for g, c in count.items():
        kinds = [k for k, hit in (("blank", any(c[t] == 0 for t in team_ids)),
                                  ("double", any(c[t] > 1 for t in team_ids))) if hit]
        if kinds:
            out[g] = " and ".join(kinds)
    return out


def hold_reasons(by_gw: list[dict], assignment: dict[str, int],
                 holdable: set[str]) -> dict[str, str]:
    """{chip: reason} for the chips the plan placed that should be held instead."""
    out = {}
    for chip, gw in assignment.items():
        if chip not in holdable:
            continue
        rows = [r for r in by_gw if r["chip"] == chip]
        best = next((r["gain"] for r in rows if r["gw"] == gw), None)
        if best is None:
            continue
        if chip == "wildcard":
            if best < WC_PLAY_MIN:
                out[chip] = (f"worth {best:.1f} over the horizon, under the {WC_PLAY_MIN:g} "
                             "needed to use it")
        else:
            typical = median(r["gain"] for r in rows)
            if best <= 0 or best < HOLD_RATIO * typical:
                out[chip] = (f"best week worth {best:.1f} against {typical:.1f} in a typical "
                             "week: no standout week")
    return out


def headline(plan_rows: list[dict], span: str, irregular: bool) -> str:
    """The chip advice in one line, from ``chip_plan`` rows (``advice`` "Play now",
    "Play GWn" or "Hold")."""
    played = [r for r in plan_rows if r["hold"] != "Yes"]
    held = [r["chip"] for r in plan_rows if r["hold"] == "Yes"]
    if not played:
        return (f"Hold all {len(held)} chips: no week in {span} stands out"
                + ("" if irregular else ", and no blank or double gameweek is scheduled") + ".")
    return ("Play " + ", ".join(f"{r['chip']} {r['advice'].removeprefix('Play ')}"
                                for r in played)
            + (f"; hold {', '.join(held)}" if held else "") + ".")

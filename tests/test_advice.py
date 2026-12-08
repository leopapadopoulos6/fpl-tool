"""Decision lock (final vs provisional advice), measured ties and the chip-timing row."""

from dataclasses import dataclass, field
from datetime import UTC, datetime

import pandas as pd

from fpl.report.build import (
    TIE_SHARE,
    TIE_XPTS,
    advice_status,
    beat_shares,
    chip_timing_row,
    git_commit,
    ledger_wildcard,
    mark_ties,
    plan_score,
)

DEADLINE = datetime(2026, 12, 12, 13, 30, tzinfo=UTC)


def test_advice_is_final_only_when_the_run_says_so():
    daily = advice_status(DEADLINE, final=False)
    assert daily["advice_status"] == "provisional" and daily["run_kind"] == "daily or manual"
    assert daily["final_run_utc"] == "2026-12-12T10:30:00Z"
    assert daily["deadline_utc"] == "2026-12-12T13:30:00Z"
    pre = advice_status(DEADLINE, final=True)
    assert pre["advice_status"] == "final" and pre["run_kind"] == "pre-deadline"
    assert advice_status(None, final=False)["final_run_utc"] is None


def test_git_commit_is_short_hash_or_none(tmp_path):
    c = git_commit()
    assert c is None or (4 <= len(c) <= 12 and c.isalnum())
    assert git_commit(tmp_path) is None


def _row(option, delta, rec=False, share=None):
    return {"option": option, "delta_vs_roll": delta, "recommended": "Yes" if rec else "",
            "flags": "", "tie": "", "beat_share": share}


def test_measured_ties_use_the_rerun_share():
    rows = [_row(1, 3.0, rec=True), _row(2, 0.0, share=0.6), _row(3, 2.9, share=0.9),
            _row(4, 1.0, share=TIE_SHARE)]
    rows[1]["flags"] = "Differential in: X"
    mark_ties(rows)
    # a 3-point gap can still be a tie if the re-runs disagree; 0.1 can be clear if they agree
    assert [r["tie"] for r in rows] == ["Yes", "Yes", "", ""]
    assert rows[1]["flags"] == "Tie (recommendation ahead in 60% of re-runs) · Differential in: X"
    assert rows[0]["flags"] == "Near-tie with 1 other option"


def test_fallback_band_without_reruns():
    rows = [_row(1, 1.2, rec=True), _row(2, 1.2 - TIE_XPTS + 0.01), _row(3, 0.0)]
    mark_ties(rows)
    assert [r["tie"] for r in rows] == ["Yes", "Yes", ""]
    assert rows[1]["flags"] == f"Tie (within {TIE_XPTS})"
    rows = [_row(1, 2.0, rec=True), _row(2, 0.0)]
    mark_ties(rows)
    assert [r["tie"] for r in rows] == ["", ""] and rows[0]["flags"] == ""


@dataclass
class G:
    gw: int
    lineup: list
    bench: list
    captain: int
    chip: str | None = None


@dataclass
class P:
    gws: list


@dataclass
class Opt:
    plan: P
    delta_vs_roll: float


@dataclass
class S:
    decay: float = 0.5


@dataclass
class F:
    by_gw: pd.DataFrame


@dataclass
class R:
    forecast: F
    options: list
    best: P
    settings: S = field(default_factory=S)


def _xp(vals):  # {(element, gw): xpts}
    return pd.DataFrame([{"element": e, "event": g, "xpts": v} for (e, g), v in vals.items()])


def test_plan_score_counts_captain_chips_and_decay():
    xp = _xp({(1, 1): 2.0, (2, 1): 3.0, (3, 1): 1.0, (1, 2): 4.0, (2, 2): 1.0, (3, 2): 5.0})
    m = xp.pivot(index="element", columns="event", values="xpts")
    p = P([G(1, [1, 2], [3], 2), G(2, [1, 2], [3], 1, chip="bboost")])
    # GW1: 2 + 3 + 3 (captain) = 8; GW2 (x0.5): 4 + 1 + 4 (captain) + 5 (bench) = 14 -> 7
    assert plan_score(p, m, 0.5) == 15.0
    assert plan_score(P([G(1, [1, 2], [3], 2, chip="3xc")]), m, 0.5) == 2 + 3 + 6


def test_beat_shares_follow_the_reruns():
    rec = P([G(1, [1], [], 1)])
    alt = P([G(1, [2], [], 2)])
    base = _xp({(1, 1): 5.0, (2, 1): 4.0})
    res = R(F(base), [Opt(rec, 2.0), Opt(alt, 0.0)], rec)
    m = lambda a, b: _xp({(1, 1): a, (2, 1): b}).pivot(  # noqa: E731
        index="element", columns="event", values="xpts")
    # the optimizer gap is 2.0; a re-run shifts it by (a - b) - (5 - 4)
    boots = [m(5.0, 4.0), m(3.0, 4.0), m(6.0, 4.0), m(3.5, 4.5)]
    assert beat_shares(res, boots) == [None, 0.5]


def test_chip_timing_row_is_flagged_not_backtested():
    r = chip_timing_row()
    assert r["verdict"] == "Not backtested" and r["value"] is None and r["baseline"] is None


def test_ledger_wildcard_only_when_played_now():
    rows = [{"element": e, "role": "Starting"} for e in range(1, 10)]
    rows += [{"element": 10, "role": "Captain"}, {"element": 11, "role": "Vice-captain"}]
    rows += [{"element": 15, "role": "Bench 4"}, {"element": 12, "role": "Bench 1"},
             {"element": 14, "role": "Bench 3"}, {"element": 13, "role": "Bench 2"}]
    out = {"wildcard_squad": rows, "wildcard_summary": [{"now": "Yes"}]}
    w = ledger_wildcard(out, 14)
    assert w["gw"] == 14 and len(w["squad"]) == 15 and len(w["lineup"]) == 11
    assert w["bench"] == [12, 13, 14, 15] and (w["captain"], w["vice"]) == (10, 11)
    assert ledger_wildcard({**out, "wildcard_summary": [{"now": ""}]}, 14) is None
    assert ledger_wildcard({}, 14) is None


def test_wildcard_is_the_one_decision_when_played_now():
    from fpl.report.build import wildcard_decision

    xi = [{"element": i, "role": "Captain" if i == 1 else "Bench 1" if i == 15 else "Starting",
           "kept": "New", "price_m": 5.0, "wc_gw": 20, "next6_xpts": 20.0, "pick_rate": 0.9,
           "stability": "Core", "player": f"P{i}"} for i in range(1, 16)]
    out = {"decision": [{"option": 1, "label": "Roll the transfer", "recommended": "",
                         "flags": ""},
                        {"option": 2, "label": "1 transfer", "recommended": "Yes",
                         "flags": "x"}],
           "option_lineups": [{"option": 2, "element": 1, "recommended": "Yes"}],
           "wildcard_summary": [{"now": "", "gain": 7.1}], "wildcard_squad": xi}
    assert not wildcard_decision(out)  # not this gameweek: nothing changes
    out["wildcard_summary"][0].update(now="Yes", bought="A, B", sold="C, D", wc_gw_xpts=60.0,
                                      next_best_gw=23, cost_of_next_best=2.4)
    assert wildcard_decision(out)
    rec = [r for r in out["decision"] if r["recommended"] == "Yes"]
    assert len(rec) == 1 and rec[0]["option"] == 0 and rec[0]["delta_basis"] == "wildcard"
    assert out["decision"][2]["flags"].startswith("Best without the Wildcard")
    assert len(out["lineup"]) == 15 and "pick_rate" not in out["lineup"][0]
    assert sum(r["option"] == 0 for r in out["option_lineups"]) == 15
    assert not any(r["recommended"] for r in out["option_lineups"] if r["option"] != 0)

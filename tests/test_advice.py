"""Decision lock (final vs provisional advice), tie labels and the chip-timing health row."""

from datetime import UTC, datetime, timedelta

from fpl.report.build import (
    TIE_XPTS,
    advice_status,
    chip_timing_row,
    ledger_wildcard,
    mark_ties,
)

DEADLINE = datetime(2026, 12, 12, 13, 30, tzinfo=UTC)


def test_advice_is_final_only_in_the_pre_deadline_window():
    early = advice_status(DEADLINE, DEADLINE - timedelta(hours=10))
    assert early["advice_status"] == "provisional"
    assert early["final_run_utc"] == "2026-12-12T10:30:00Z"
    assert early["deadline_utc"] == "2026-12-12T13:30:00Z"
    assert advice_status(DEADLINE, DEADLINE - timedelta(hours=3))["advice_status"] == "final"
    assert advice_status(None, DEADLINE)["advice_status"] == "provisional"


def _row(option, delta, rec=False):
    return {"option": option, "delta_vs_roll": delta, "recommended": "Yes" if rec else "",
            "flags": "", "tie": ""}


def test_options_within_the_band_are_ties():
    rows = [_row(1, 1.2, rec=True), _row(2, 1.2 - TIE_XPTS + 0.01), _row(3, 0.0),
            _row(4, 1.0)]
    rows[3]["flags"] = "Differential in: X"
    mark_ties(rows)
    assert [r["tie"] for r in rows] == ["Yes", "Yes", "", "Yes"]
    assert rows[0]["flags"].startswith("Near-tie: 2 other options")
    tie = f"Tie with the recommendation (within {TIE_XPTS})"
    assert rows[3]["flags"] == f"{tie} · Differential in: X"


def test_no_tie_when_the_recommendation_is_clear():
    rows = [_row(1, 2.0, rec=True), _row(2, 0.0)]
    mark_ties(rows)
    assert [r["tie"] for r in rows] == ["", ""] and rows[0]["flags"] == ""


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

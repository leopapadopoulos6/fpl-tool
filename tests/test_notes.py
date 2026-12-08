"""Manager notes and the "your call vs the engine" tally."""

import json

from fpl.report import notes
from fpl.report.postmortem import overrides


def test_load_and_merge(tmp_path):
    d = tmp_path / "notes"
    d.mkdir()
    (d / "gw15.json").write_text(json.dumps({"gw": 15, "choice": "Going my own way",
                                             "note": "x" * 3000, "updated_utc": "t"}))
    (d / "gw16.json").write_text("{not json")
    (d / "gw17.json").write_text(json.dumps({"choice": "Following the engine"}))
    got = notes.load(d)
    assert set(got) == {15, 17}
    assert len(got[15]["note"]) == 2000 and got[17]["note"] == ""
    s = notes.merge({"gw": 15}, got[15])
    assert s["your_choice"] == "Going my own way"
    assert notes.merge({"gw": 14}, None) == {"gw": 14, "your_choice": "", "your_note": ""}
    assert notes.load(tmp_path / "missing") == {}


def test_overrides_count_only_your_own_calls():
    sm = [{"gw": 10, "followed_transfers": True, "followed_captain": True},
          {"gw": 11, "followed_transfers": False, "followed_captain": False},
          {"gw": 12, "followed_transfers": False, "followed_captain": True},
          {"gw": 13},  # older entries without the flags count as neither
          {"gw": 14, "followed_transfers": False, "chip": "wildcard"}]  # chip weeks: no
    you = {10: 50, 11: 40, 12: 61, 13: 30, 14: 51}
    rec = {10: 50, 11: 44, 12: 55, 13: 39, 14: 64}
    cap_you = {10: 12, 11: 4, 12: 8}
    cap_eng = {10: 12, 11: 10, 12: 8}
    assert overrides(sm, you, rec, cap_you, cap_eng) == {
        "transfer_overrides": 2, "transfer_override_net": 2.0,
        "captain_overrides": 1, "captain_override_net": -6.0}

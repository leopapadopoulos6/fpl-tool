from types import SimpleNamespace

from fpl.chips import holding
from fpl.report.build import planned_chips
from fpl.rules import ChipWindow

SET1 = [ChipWindow("bboost", 4, 1, 19)]
SET2 = [ChipWindow("3xc", 8, 20, 38), ChipWindow("bboost", 7, 20, 38),
        ChipWindow("freehit", 6, 20, 38), ChipWindow("wildcard", 2, 20, 38)]


def test_active_set_is_first_half_until_its_deadline_then_second_half():
    assert holding.active_chips(SET1 + SET2, 19) == SET1
    assert holding.active_chips(SET1 + SET2, 20) == SET2  # set 1 has expired
    assert holding.active_chips(SET2, 12) == SET2          # set 1 all used: plan set 2
    assert holding.active_chips([], 20) == []


def test_horizon_reaches_a_near_deadline_and_looks_ahead_otherwise():
    assert holding.horizon_end(19, 12) == 23   # set 1: deadline + tail, as before
    assert holding.horizon_end(19, 19) == 23
    assert holding.horizon_end(38, 20) == 20 + holding.CHIP_LOOKAHEAD - 1
    assert holding.horizon_end(38, 33) == 38   # end of season: no tail past GW38


def _fx(event, h, a):
    return SimpleNamespace(event=event, team_h=h, team_a=a)


def test_irregular_gameweeks_find_blanks_and_doubles():
    teams = [1, 2, 3, 4]
    fx = [_fx(20, 1, 2), _fx(20, 3, 4),                  # normal
          _fx(21, 1, 2),                                  # 3 and 4 blank
          _fx(22, 1, 2), _fx(22, 3, 4), _fx(22, 1, 3)]    # 1 and 3 double
    assert holding.irregular_gws(fx, [20, 21, 22], teams) == {21: "blank", 22: "double"}


def _rows(chip, gains):
    return [{"chip": chip, "gw": g, "gain": v} for g, v in gains.items()]


def test_holdable_chips_are_held_in_flat_weeks_and_played_in_a_standout_week():
    flat = _rows("bboost", {20: 11.8, 21: 13.4, 22: 13.9, 23: 13.1})
    assert "bboost" in holding.hold_reasons(flat, {"bboost": 22}, {"bboost"})
    double = _rows("bboost", {20: 12.0, 21: 13.0, 22: 25.0, 23: 12.5})
    assert holding.hold_reasons(double, {"bboost": 22}, {"bboost"}) == {}


def test_a_chip_that_must_be_used_in_the_horizon_is_never_held():
    flat = _rows("3xc", {17: 5.2, 18: 6.1, 19: 5.9})
    assert holding.hold_reasons(flat, {"3xc": 18}, holdable=set()) == {}


def test_wildcard_needs_a_minimum_gain():
    small = _rows("wildcard", {20: 2.6, 22: 3.2})
    assert "wildcard" in holding.hold_reasons(small, {"wildcard": 22}, {"wildcard"})
    big = _rows("wildcard", {20: 2.6, 22: holding.WC_PLAY_MIN + 1})
    assert holding.hold_reasons(big, {"wildcard": 22}, {"wildcard"}) == {}


def test_held_chips_are_not_fixed_into_the_transfer_plan():
    out = {"chip_plan": [
        {"chip": "Bench Boost", "best_gw": 22, "hold": "Yes"},
        {"chip": "Triple Captain", "best_gw": 21, "hold": ""},
        {"chip": "Free Hit", "best_gw": None, "hold": "Yes"}]}
    assert planned_chips(out, 20) == {21: "3xc"}


def test_headline():
    rows = [{"chip": "Bench Boost", "hold": "Yes", "advice": "Hold"},
            {"chip": "Wildcard", "hold": "Yes", "advice": "Hold"}]
    assert holding.headline(rows, "GW20–27", False).startswith("Hold all 2 chips")
    assert "no blank or double" in holding.headline(rows, "GW20–27", False)
    rows[0].update(hold="", advice="Play GW24")
    assert holding.headline(rows, "GW20–27", True) == "Play Bench Boost GW24; hold Wildcard."

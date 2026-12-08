"""Mini-league data and race model (toy data; no network)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fpl.data.league import League, league_eo
from fpl.models import league as lm
from fpl.optimize.milp import GWPlan
from fpl.report.league import chips_left, season_ranks


def _plan(lineup, captain, bench=(), chip=None, hits=0, gw=15):
    return GWPlan(gw, chip, [], [], hits, 1, list(lineup), list(bench), captain,
                  lineup[0], 0.0, 0)


def _league(totals: dict[int, int], picks: list[tuple[int, int, int, bool]]) -> League:
    st = pd.DataFrame([{"entry": e, "team": f"T{e}", "rank": i + 1, "last_rank": i + 1,
                        "total": t, "event_total": 50, "is_you": e == 1}
                       for i, (e, t) in enumerate(sorted(totals.items(),
                                                         key=lambda x: -x[1]))])
    pk = pd.DataFrame([{"entry": e, "element": el, "multiplier": 2 if cap else 1,
                        "slot": slot, "is_captain": cap, "is_vice": False, "chip": ""}
                       for e, el, slot, cap in picks])
    hist = pd.DataFrame([{"entry": e, "event": g, "points": 50, "cost": 0, "total": 50 * g}
                         for e in totals for g in range(1, 15)])
    return League(464118, "Test", 1, 14, st, hist,
                  pd.DataFrame(columns=["entry", "chip", "event"]), pk)


@pytest.fixture
def fake_draws(monkeypatch):
    """Player p scores Normal(mean[p], 3) per draw, independently."""
    means = {10: 6.0, 11: 4.0, 12: 2.0, 13: 5.0}

    def draws(fc, gw, elements, rules, n, seed):
        rng = np.random.default_rng(seed)
        els = sorted(elements)
        d = np.column_stack([means.get(e, 0.0) + 3 * rng.standard_normal(n) for e in els])
        return d, {e: i for i, e in enumerate(els)}

    monkeypatch.setattr(lm, "_element_draws", draws)
    return means


def _form(entries, mu=0.0, sd=10.0):
    return lm.Form(mu=pd.Series({e: mu for e in entries}), sd=sd,
                   shrink=pd.Series({e: 0.5 for e in entries}), gws=14)


def test_form_shrinks_noise_to_zero_and_keeps_real_gaps():
    rng = np.random.default_rng(0)
    rows = [{"entry": e, "event": g, "points": 50 + rng.normal(0, 12), "cost": 0, "total": 0}
            for e in range(20) for g in range(1, 15)]
    f = lm.form(pd.DataFrame(rows), 14)
    assert f.mu.abs().max() < 2.0  # pure noise: levels shrunk toward the league
    assert 10 < f.sd < 14
    rows = [{"entry": e, "event": g, "points": 50 + 3 * e + rng.normal(0, 4), "cost": 0,
             "total": 0} for e in range(20) for g in range(1, 15)]
    f = lm.form(pd.DataFrame(rows), 14)
    assert f.shrink.iloc[0] > 0.9  # real differences: little shrinkage
    assert f.mu[19] - f.mu[0] == pytest.approx(57, abs=4)


def test_form_charges_hits():
    h = pd.DataFrame([{"entry": e, "event": g, "points": 60, "cost": 8 if e == 1 else 0,
                       "total": 0} for e in (1, 2, 3) for g in range(1, 6)])
    f = lm.form(h, 5)
    assert f.mu[1] <= 0 <= f.mu[2]


def test_race_big_lead_is_safe_and_big_deficit_is_lost(fake_draws):
    lg = _league({1: 1000, 2: 800, 3: 790, 4: 780, 5: 770, 6: 760},
                 [(e, 11, 1, True) for e in range(2, 7)])
    r = lm.race(None, [_plan([10], 10)], lg.standings, lg.picks, _form(range(1, 7)), 1,
                None, n=2000)[0]
    assert r["p_top"] == 1.0 and r["p_win"] > 0.99
    lg = _league({1: 500, 2: 800, 3: 790, 4: 780, 5: 770, 6: 760},
                 [(e, 11, 1, True) for e in range(2, 7)])
    r = lm.race(None, [_plan([10], 10)], lg.standings, lg.picks, _form(range(1, 7)), 1,
                None, n=2000)[0]
    assert r["p_top"] == 0.0


def test_race_options_share_draws_and_rank_sensibly(fake_draws):
    lg = _league({1: 800, 2: 805, 3: 800, 4: 795, 5: 800},
                 [(e, 11, 1, True) for e in range(2, 6)])
    plans = [_plan([10], 10), _plan([10], 10), _plan([12], 12), _plan([10], 10, hits=1)]
    res = lm.race(None, plans, lg.standings, lg.picks, _form(range(1, 6)), 1, None, n=4000)
    assert res[0] == res[1]  # identical plans, identical answers: common random numbers
    assert res[0]["p_top"] > res[3]["p_top"] > res[2]["p_top"]
    assert res[0]["gw_mean"] == pytest.approx(12.0 - 0.0, abs=0.3)  # 6 doubled
    assert res[0]["vs"][2]["gain"] == pytest.approx(12 - (8 + lm.RIVAL_ACTIVITY), abs=0.3)
    later = lm.race(None, plans[:1] * 2, lg.standings, lg.picks, _form(range(1, 6)), 1, None,
                    shift=[0.0, 10.0], n=4000)
    assert later[1]["p_top"] > later[0]["p_top"]


def test_shared_player_cancels(fake_draws):
    """Owning exactly the rival's team leaves the GW gap at the activity allowance only."""
    lg = _league({1: 800, 2: 800}, [(2, 10, 1, True), (2, 13, 2, False)])
    r = lm.race(None, [_plan([10, 13], 10)], lg.standings, lg.picks, _form([1, 2]), 1, None,
                n=500)[0]
    assert r["vs"][2]["gain"] == pytest.approx(-lm.RIVAL_ACTIVITY, abs=1e-9)


def test_rival_weights_bench_out_captain_doubled():
    pk = pd.DataFrame([{"entry": 2, "element": 10, "slot": 1, "is_captain": True},
                       {"entry": 2, "element": 11, "slot": 2, "is_captain": False},
                       {"entry": 2, "element": 12, "slot": 12, "is_captain": False}])
    assert lm.rival_weights(pk) == {2: {10: 2.0, 11: 1.0}}
    assert lm.plan_weights(_plan([10, 11], 11, bench=[12], chip="bboost")) == \
        {10: 1.0, 11: 2.0, 12: 1.0}
    assert lm.plan_weights(_plan([10, 11], 11, chip="3xc"))[11] == 3.0


def test_league_eo_and_round_trip(tmp_path):
    lg = _league({1: 800, 2: 790, 3: 780},
                 [(1, 10, 1, True), (2, 10, 1, True), (3, 10, 1, False), (3, 11, 12, False)])
    eo = league_eo(lg).set_index("element")
    assert eo.loc[10, "league_eo"] == pytest.approx(150.0)  # you excluded
    assert eo.loc[10, "league_owned"] == 100.0
    p = tmp_path / "league.json"
    lg.save(p)
    back = League.load(p)
    assert back.standings.equals(lg.standings) and back.picks_gw == 14


def test_chips_left_by_half_and_ranks():
    lg = _league({1: 800, 2: 790}, [])
    lg.chips = pd.DataFrame([{"entry": 1, "chip": "wildcard", "event": 14},
                             {"entry": 2, "chip": "3xc", "event": 21}])
    assert chips_left(lg, 15) == {1: "FH BB TC", 2: "WC FH BB TC"}
    assert chips_left(lg, 22) == {1: "WC FH BB TC", 2: "WC FH BB"}
    r = season_ranks(lg)
    assert set(r["rank"]) == {1} and r["is_you"].sum() == 14

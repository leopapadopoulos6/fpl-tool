"""Minutes model v2: flags, one-off misses by regulars, rivals for the place."""

import httpx
import numpy as np
import pandas as pd
import respx

from fpl.data import minutes_data as md
from fpl.data.features import flag_columns, minutes_context, player_form_features
from fpl.models import minutes as mm


def test_flag_columns():
    st = pd.Series(["a", "a", "a", "d", "i", "u", None])
    ch = pd.Series([np.nan, 0.0, 100.0, 75.0, 0.0, np.nan, np.nan])
    f = flag_columns(st, ch)
    assert list(f["flag_never"]) == [1, 1, 0, 0, 0, 0, 0]  # 'a' with chance 0 = none given
    assert list(f["flag_cleared"]) == [0, 0, 1, 0, 0, 0, 0]
    assert list(f["flag_doubt"]) == [0, 0, 0, 0.75, 0, 0, 0]
    assert list(f["flag_out"]) == [0, 0, 0, 0, 1, 1, 0]
    assert list(f["flag_known"]) == [1, 1, 1, 1, 1, 1, 0]


def _team(n_rounds: int = 9) -> pd.DataFrame:
    """One DEF slot: A starts rounds 1-6, is injured 7-8 and back (flag cleared) for 9;
    B is on the bench 1-6 and starts 7-8. C, a midfielder, starts every round."""
    rows = []
    for r in range(1, n_rounds + 1):
        for el, pos, start in ((1, "DEF", r <= 6), (2, "DEF", r in (7, 8)), (3, "MID", True)):
            rows.append(dict(element=el, fixture=r, round=r, team=1, position=pos,
                             kickoff_time=f"2026-08-{r * 3:02d}T15:00:00Z",
                             minutes=90 if start else 0,
                             starts=int(start), expected_goals=0.1, expected_assists=0.1,
                             cbit=8, cbirt=10, value=50, rest_days=7.0))
    return pd.DataFrame(rows)


def _flags(n_rounds: int = 9) -> pd.DataFrame:
    rows = []
    for r in range(2, n_rounds + 1):
        for el in (1, 2, 3):
            st, ch = ("i", 0.0) if el == 1 and r in (7, 8) else ("a", np.nan)
            if el == 1 and r == 9:
                st, ch = "a", 100.0
            rows.append(dict(element=el, round=r, status=st, chance=ch))
    return pd.DataFrame(rows)


def test_rival_return_marks_the_deputy_not_the_returning_starter():
    f = minutes_context(player_form_features(_team()), _flags())
    r9 = f[f["round"] == 9].set_index("element")
    assert r9.loc[2, "rival_return"] > 0.9 and r9.loc[2, "deputy"] > 0.5
    assert r9.loc[2, "displaced"] > 0.4
    assert r9.loc[1, "rival_return"] == 0 and r9.loc[3, "rival_return"] == 0  # other slot
    # rounds 2-7 before the last match: five starts, then the first injured match
    assert abs(r9.loc[1, "missed_regular"] - 5 / 6) < 1e-9
    assert r9.loc[1, "miss_x_cleared"] == r9.loc[1, "missed_regular"]
    # before the return (round 8: A still flagged out) B has no returning rival
    assert f[(f["round"] == 8) & (f["element"] == 2)]["rival_return"].iloc[0] == 0


def test_minutes_context_uses_only_prior_matches():
    t = _team()
    a = minutes_context(player_form_features(t), _flags())
    t.loc[t["round"] == 9, ["minutes", "starts"]] = 0
    b = minutes_context(player_form_features(t), _flags())
    cols = ["regular6", "missed_regular", "rival_return", "deputy", "displaced_edge"]
    pd.testing.assert_frame_equal(a.loc[a["round"] == 9, cols], b.loc[b["round"] == 9, cols])


def test_flagged_out_players_get_the_flagged_out_start_rate():
    rng = np.random.default_rng(0)
    n = 600
    started = rng.random(n) < 0.6
    df = pd.DataFrame({
        "element": np.arange(n) % 60, "round": 5, "position": "MID", "value": 50,
        "prior_matches": 5, "prior_appear_rate": 1.0, "prior_start_rate": 0.9,
        "prior_60_rate": 0.8, "started_prev": 1.0, "starts_last3": 3, "starts_last5": 5,
        "minutes_last1": 90, "minutes_last3": 90, "rest_days": 7.0,
        "starts": started.astype(int), "minutes": np.where(started, 90, 0),
        "flag_out": 0.0, "flag_known": 1.0, "flag_never": 1.0,
    })
    out = df.sample(60, random_state=1).index
    df.loc[out, ["flag_out", "flag_never", "starts", "minutes"]] = [1.0, 0.0, 0, 0]
    m = mm.fit(df, v2=True)
    assert m.out_rate < 0.02
    p = m.predict(df)
    assert (p.loc[out, "p_start"] < 0.02).all() and p["p_start"].drop(out).mean() > 0.5


@respx.mock
def test_minutes_data_falls_back_when_sources_fail(tmp_path):
    respx.get(url__regex=r".*").mock(return_value=httpx.Response(404))
    assert md.load(tmp_path, 13) is None

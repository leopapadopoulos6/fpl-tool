"""Live forecast: xPts per player per upcoming GW, from all finished matches so far.

Steps: tables -> as-of features -> team strength (last-season prior) -> minutes model
(+ live FPL flags) -> shrunk rates, bonus model -> per-fixture xPts -> per-GW sums.

Flags (status / chance_of_playing) are applied fully to the first GW and fade for later
GWs (an absent player's start probability recovers halfway toward his model value each GW).
Return dates are not in the API, so this fade is an assumption.

Minutes v2 (``minutes_data`` given): flags are a model input, learned from past flag
snapshots, together with one-off misses by regulars and rivals for the place. The first GW
uses the live flags; later GWs blend toward the prediction with every injury, suspension and
doubt flag cleared (weight 0.5 per GW, as before). Without ``minutes_data`` (a source
unreachable) the v1 model and the flag multiplier are used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fpl.api.models import Bootstrap, Fixture
from fpl.data.features import (
    build_player_features,
    minutes_context,
    player_form_features,
    team_congestion,
)
from fpl.models import minutes as mm
from fpl.models.team_strength import TeamStrength, fit
from fpl.models.xpts import (
    BonusDraw,
    expected_points,
    fit_bonus,
    fit_bonus_draw,
    fit_rates,
    team_average_lambdas,
)
from fpl.rules import GameRules

TEAM_PARAMS_RIDGE = 100.0
MODEL_VERSION = ("xpts-v1 (team: xG Poisson+2025/26 prior; minutes: logistic v2 with flags, "
                 "one-off misses and rivals; DefCon NB k=6)")
MODEL_VERSION_MINUTES_V1 = ("xpts-v1 (team: xG Poisson+2025/26 prior; minutes: logistic v1, "
                            "v2 data unavailable; DefCon NB k=6)")
CLEARABLE = ("i", "s", "d")  # flags assumed cleared by later GWs (not 'u'/'n': left/loaned)


@dataclass
class Forecast:
    by_fixture: pd.DataFrame  # one row per player per upcoming fixture
    by_gw: pd.DataFrame       # element x event: xpts, p_start, p_appear, fixtures
    team: TeamStrength
    gws: list[int]
    bonus_draw: BonusDraw | None = None  # bonus given match events, for the simulations
    minutes_v2: bool = False  # minutes model v2 (flags, one-off misses, rivals) used


def _future_rows(b: Bootstrap, fixtures: list[Fixture], gws: list[int]) -> pd.DataFrame:
    pos = {t.id: t.singular_name_short for t in b.element_types}
    rows = []
    for f in fixtures:
        if f.event not in gws:
            continue
        for team, opp, home in ((f.team_h, f.team_a, True), (f.team_a, f.team_h, False)):
            rows.append({"fixture": f.id, "event": f.event, "kickoff_time":
                         f.kickoff_time.isoformat() if f.kickoff_time else None,
                         "team": team, "opponent_team": opp, "was_home": home})
    fx = pd.DataFrame(rows)
    els = pd.DataFrame([{"element": e.id, "team": e.team, "position": pos[e.element_type],
                         "now_cost": e.now_cost, "status": e.status,
                         "chance": e.chance_of_playing_next_round} for e in b.elements
                        if not getattr(e, "removed", False)])
    return els.merge(fx, on="team", how="inner")


def _asof_features(pm: pd.DataFrame, b: Bootstrap, tm: pd.DataFrame | None = None,
                   flags: pd.DataFrame | None = None, cleared: bool = False) -> pd.DataFrame:
    """Features as of now: append one synthetic future row per player and read it back.
    With ``flags`` (this season's past flags) the v2 context is added, using the live
    bootstrap flags for the future row (``cleared``: injury/doubt flags set to cleared)."""
    pos = {t.id: t.singular_name_short for t in b.element_types}
    last_ko = pd.to_datetime(pm["kickoff_time"], utc=True).max()
    fut = pd.DataFrame([{
        "element": e.id, "fixture": -1, "round": 99, "team": e.team,
        "kickoff_time": (last_ko + pd.Timedelta(days=365)).isoformat(),
        "minutes": 0, "starts": 0, "expected_goals": 0.0, "expected_assists": 0.0,
        "cbit": 0, "cbirt": 0, "value": e.now_cost, "position": pos[e.element_type],
    } for e in b.elements])
    f = player_form_features(pd.concat([pm, fut], ignore_index=True))
    if flags is not None:
        if tm is not None:
            rest = team_congestion(tm)[["team", "fixture", "rest_days"]]
            f = f.merge(rest, on=["team", "fixture"], how="left")
        live = pd.DataFrame([{"element": e.id, "round": 99, "status": e.status,
                              "chance": e.chance_of_playing_next_round} for e in b.elements])
        if cleared:
            m = live["status"].isin(CLEARABLE)
            live.loc[m, "status"], live.loc[m, "chance"] = "a", 100.0
        f = minutes_context(f, pd.concat([flags, live], ignore_index=True))
    return f[f["fixture"] == -1].set_index("element")


def forecast(b: Bootstrap, fixtures: list[Fixture], pm: pd.DataFrame, tm: pd.DataFrame,
             rules: GameRules, prior: dict | None, horizon: int = 6,
             start_gw: int | None = None, minutes_data=None,
             boot: np.random.Generator | None = None) -> Forecast:
    """``minutes_data``: ``data.minutes_data.MinutesData`` for the v2 minutes model.
    ``boot``: a re-run under model uncertainty. Player rates and bonus are refitted on each
    player's matches resampled with replacement, team strength on each team's matches
    resampled; the minutes model and flags are unchanged."""
    nxt = start_gw or next(e.id for e in b.events if e.is_next)
    gws = [g for g in range(nxt, nxt + horizon) if g <= 38]

    pm_r, tm_r = (pm, tm) if boot is None else (_resample(pm, "element", boot),
                                                 _resample(tm, "team", boot))
    team = fit(tm_r, _params(), prior=prior)
    team_avg = team_average_lambdas(team, tm_r)
    v2 = minutes_data is not None
    if v2:
        fl = minutes_data.flags
        feats = _asof_features(pm, b, tm, fl)
        feats_clear = _asof_features(pm, b, tm, fl, cleared=True)
        hist_feats = minutes_context(build_player_features(pm, tm), fl)
        minutes_model = mm.fit(hist_feats, extra=minutes_data.extra, v2=True)
    else:
        feats = _asof_features(pm, b)
        hist_feats = player_form_features(pm)
        minutes_model = mm.fit(hist_feats)
    rates, bonus = fit_rates(pm_r), fit_bonus(pm_r)

    rows = _future_rows(b, fixtures, gws)
    # rest days per future fixture (league fixtures only)
    fut_tm = rows[["team", "fixture", "kickoff_time"]].drop_duplicates()
    cong = team_congestion(tm[["team", "fixture", "kickoff_time"]], fut_tm)
    rows = rows.merge(cong[["team", "fixture", "rest_days"]], on=["team", "fixture"], how="left")

    def _frame(fs: pd.DataFrame) -> pd.DataFrame:
        f = fs.reindex(rows["element"]).reset_index()
        for c in ("rest_days",):
            f[c] = rows[c].to_numpy()
        f["position"] = rows["position"].to_numpy()
        f["value"] = rows["now_cost"].to_numpy()
        return f

    raw = minutes_model.predict(_frame(feats))
    flagged = mm.apply_status(raw, rows["status"], rows["chance"])
    k = (rows["event"] - nxt).to_numpy()
    w = 0.5 ** k  # flag weight fades with GWs ahead
    mins = raw.copy()
    if v2:  # flags are inside the model: live for the first GW, cleared later
        clear = minutes_model.predict(_frame(feats_clear))
        mins["p_start"] = w * raw["p_start"].to_numpy() + (1 - w) * clear["p_start"].to_numpy()
        mins["p_sub"] = w * flagged["p_sub"].to_numpy() + (1 - w) * raw["p_sub"].to_numpy()
        mins["e_minutes"] = (mins["p_start"] * mins["e_minutes_if_start"]
                             + (1 - mins["p_start"]) * mins["p_sub"] * mm.SUB_MINUTES)
    else:
        for c in ("p_start", "p_sub", "e_minutes"):
            mins[c] = w * flagged[c].to_numpy() + (1 - w) * raw[c].to_numpy()
    mins["p_appear"] = mins["p_start"] + (1 - mins["p_start"]) * mins["p_sub"]
    mins["p_60"] = mins["p_start"] * mins["p60_given_start"]

    xp = expected_points(rows, mins, rates, team, team_avg, bonus, rules)
    xp["now_cost"] = rows["now_cost"].to_numpy()
    by_gw = (xp.groupby(["element", "event"])
             .agg(xpts=("xpts", "sum"), p_start=("p_start", "max"),
                  p_appear=("p_appear", "max"), fixtures=("fixture", "count"))
             .reset_index())
    # blanks: players whose team has no fixture in a GW get explicit zero rows
    full = pd.MultiIndex.from_product([[e.id for e in b.elements], gws],
                                      names=["element", "event"]).to_frame(index=False)
    by_gw = full.merge(by_gw, on=["element", "event"], how="left").fillna(
        {"xpts": 0.0, "p_start": 0.0, "p_appear": 0.0, "fixtures": 0})
    return Forecast(xp, by_gw, team, gws, fit_bonus_draw(pm), minutes_v2=v2)


def _resample(df: pd.DataFrame, key: str, rng: np.random.Generator) -> pd.DataFrame:
    """Each ``key`` group's rows drawn with replacement (same count), for bootstrap runs."""
    idx = df.groupby(key).indices
    take = np.concatenate([rng.choice(v, size=len(v), replace=True) for v in idx.values()])
    return df.iloc[np.sort(take)].reset_index(drop=True)


def _params():
    from fpl.models.team_strength import TeamStrengthParams
    return TeamStrengthParams(ridge=TEAM_PARAMS_RIDGE)


def xpts_matrix(fc: Forecast) -> pd.DataFrame:
    """element x GW xPts (columns are GW ids)."""
    return fc.by_gw.pivot(index="element", columns="event", values="xpts").fillna(0.0)


def summary_stats(values: np.ndarray) -> dict[str, float]:
    return {"mean": float(np.mean(values)), "p10": float(np.percentile(values, 10)),
            "p50": float(np.percentile(values, 50)), "p90": float(np.percentile(values, 90))}

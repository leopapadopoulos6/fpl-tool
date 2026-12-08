"""Rolling-origin backtest of the full xPts model (team strength + minutes + components).

For each test round g everything is refitted on rounds < g only (team ratings with the
last-season prior, minutes model, shrunk rates, bonus model), then every relevant player's
fixture in g is predicted and compared with the actual FPL points.

Baselines: ``ppm`` (season-to-date points per match, all matches) and ``last3`` (mean
points over the last three matches) gate the model. ``xrate`` is a stronger, report-only
baseline from underlying rates: appearance points from the player's prior appearance and
60-minute rates, goals and assists from his raw season xG/xA per 90 times his mean minutes
over the last three matches, plus his position's average other points per appearance (clean
sheets, bonus, DefCon, saves, cards) on earlier rounds. Raw points are used only as
baselines and targets, never as model inputs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from fpl.models import minutes as mm
from fpl.models.team_strength import TeamStrengthParams, fit
from fpl.models.xpts import (
    expected_points,
    fit_bonus,
    fit_bonus_draw,
    fit_rates,
    team_average_lambdas,
)
from fpl.rules import DEFCON_THRESHOLD, GameRules

TEAM_PARAMS = TeamStrengthParams(ridge=100.0)


def predictions(features: pd.DataFrame, team_matches: pd.DataFrame, rules: GameRules,
                test_rounds: list[int], prior: dict | None = None,
                rate_prior_fn=None, models: dict | None = None,
                minutes_extra: pd.DataFrame | None = None, minutes_v2: bool = False,
                ) -> pd.DataFrame:
    """``rate_prior_fn(as_of) -> DataFrame`` (by element: xg90, xa90, k90) supplies the
    history-based player prior as of each round (no lookahead). ``models``, if given, is
    filled with {round: BonusDraw} fitted on earlier rounds, for the simulation backtests.
    ``minutes_v2``: the v2 minutes model (``features`` from ``minutes_context``), trained on
    ``minutes_extra`` (an earlier season) as well."""
    f = features.sort_values(["element", "kickoff", "fixture"]).copy()
    gp = f.groupby("element")["total_points"]
    f["ppm"] = gp.transform(lambda s: s.shift(1).expanding().mean())
    f["last3"] = gp.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    out = []
    for g in test_rounds:
        tr = f[f["round"] < g]
        tm_tr = team_matches[team_matches["round"] < g]
        test = f[(f["round"] == g) & mm.relevant(f)]
        if tr.empty or test.empty:
            continue
        as_of = pd.to_datetime(test["kickoff_time"], utc=True).min()
        team = fit(tm_tr, TEAM_PARAMS, as_of=as_of, prior=prior)
        mins = mm.fit(tr, extra=minutes_extra, v2=minutes_v2).predict(test)
        rp = rate_prior_fn(as_of) if rate_prior_fn is not None else None
        xp = expected_points(test, mins, fit_rates(tr, rp), team,
                             team_average_lambdas(team, tm_tr), fit_bonus(tr), rules)
        xp["round"] = g
        if models is not None:
            models[g] = fit_bonus_draw(tr)
        xp["actual"] = test["total_points"].to_numpy()
        xp["ppm"] = test["ppm"].fillna(0).to_numpy()
        xp["last3"] = test["last3"].fillna(0).to_numpy()
        xp["xrate"] = xrate_baseline(tr, test, rules)
        thr = test["position"].map(DEFCON_THRESHOLD).fillna(10_000).to_numpy()
        dc = test["cbit"].where(test["position"] == "DEF", test["cbirt"]).to_numpy()
        xp["dc_hit"] = (dc >= thr).astype(int)
        xp["started"] = (test["starts"] > 0).astype(int).to_numpy()
        out.append(xp)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def xrate_baseline(train: pd.DataFrame, test: pd.DataFrame, rules: GameRules) -> np.ndarray:
    """Points from raw underlying rates (see module docstring); no lookahead: ``train`` holds
    earlier rounds only and the per-player features are prior-only."""
    def pts(d: pd.DataFrame, stat: str) -> np.ndarray:
        return d["position"].map(lambda p: rules.points(stat, p)).to_numpy(dtype=float)

    played = train[train["minutes"] > 0]
    app = np.where(played["minutes"] >= 60, 2.0, 1.0)
    other = (played["total_points"].to_numpy() - app - pts(played, "goals_scored")
             * played["goals_scored"].to_numpy() - pts(played, "assists")
             * played["assists"].to_numpy())
    per_app = pd.Series(other, index=played.index).groupby(played["position"]).mean()
    p_app = test["prior_appear_rate"].fillna(0).to_numpy()
    p60 = test["prior_60_rate"].fillna(0).to_numpy()
    mins = test["minutes_last3"].fillna(0).to_numpy() / 90
    xg = test["prior_xg90"].fillna(0).clip(upper=1.5).to_numpy()
    xa = test["prior_xa90"].fillna(0).clip(upper=1.0).to_numpy()
    return (2 * p60 + (p_app - p60) + mins * (pts(test, "goals_scored") * xg
            + pts(test, "assists") * xa)
            + p_app * test["position"].map(per_app).fillna(0).to_numpy())


PREDICTORS = (("model", "xpts"), ("ppm", "ppm"), ("last3", "last3"), ("xrate", "xrate"))


def score(pred: pd.DataFrame, top_k: int = 20) -> pd.DataFrame:
    rows = []
    for name, col in (p for p in PREDICTORS if p[1] in pred.columns):
        err = pred[col] - pred["actual"]
        topk = (pred.sort_values(col, ascending=False).groupby("round").head(top_k)
                .groupby("round")["actual"].mean().mean())
        rows.append({"predictor": name, "mae": float(err.abs().mean()),
                     "rmse": float(np.sqrt((err ** 2).mean())),
                     "spearman": float(spearmanr(pred[col], pred["actual"]).statistic),
                     f"top{top_k}_actual": float(topk), "bias": float(err.mean()),
                     "n": len(pred)})
    return pd.DataFrame(rows)


def by_position(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pos, d in pred.groupby("position"):
        for name, col in (p for p in PREDICTORS if p[1] in d.columns):
            rows.append({"position": pos, "predictor": name,
                         "mae": float((d[col] - d["actual"]).abs().mean()),
                         "spearman": float(spearmanr(d[col], d["actual"]).statistic),
                         "n": len(d)})
    return pd.DataFrame(rows)


def calibration(pred: pd.DataFrame, col: str = "xpts", bins: int = 8) -> pd.DataFrame:
    q = pd.qcut(pred[col], bins, duplicates="drop")
    return pred.groupby(q, observed=True).agg(predicted=(col, "mean"), actual=("actual", "mean"),
                                              n=("actual", "size")).reset_index(drop=True)


def defcon_check(pred: pd.DataFrame) -> dict:
    d = pred[pred["position"] != "GKP"]
    return {"brier": float(((d["p_defcon"] - d["dc_hit"]) ** 2).mean()),
            "predicted_rate": float(d["p_defcon"].mean()), "actual_rate": float(d["dc_hit"].mean()),
            "base_brier": float(((d["dc_hit"].mean() - d["dc_hit"]) ** 2).mean())}

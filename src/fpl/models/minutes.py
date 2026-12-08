"""Minutes / start-probability model. Drives bench order, Bench Boost value and xPts.

Outputs per player per fixture:
- ``p_start``: logistic regression on prior-only form features (recent starts and minutes,
  season rates, position, price, team rest days).
- ``p60_given_start``: player's shrunk rate of 60+ minutes when starting (position prior).
- ``p_sub``: player's shrunk rate of coming off the bench when not starting.
- ``p_appear``, ``p_60``, ``e_minutes`` derived from those.

v2 (``fit(..., v2=True)``, the default in the engine when its data loads): flags,
one-off misses by regulars and rivals for the place (``data.features.minutes_context``) are
model inputs, learned from past flag snapshots and last season's matches (``extra``).
Players flagged out (injured, suspended, left) get the flagged-out start rate (about 2%),
since an additive logit can't let a flag override strong form. v1 (no flags in the model)
applies ``apply_status`` afterwards; v2 still uses it for ``p_sub``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

POSITIONS = ("GKP", "DEF", "MID", "FWD")
V2_FEATURES = ("regular6", "missed_regular", "congested_miss", "flag_known", "flag_never",
               "flag_cleared", "flag_doubt", "flag_out", "miss_x_cleared", "miss_x_never",
               "miss_x_out", "rival_return", "deputy", "displaced", "displaced_edge")
SHRINK = 3.0  # pseudo-observations for per-player rates
SUB_MINUTES = 20.0


def design(df: pd.DataFrame, v2: bool = False) -> pd.DataFrame:
    """Model features from ``player_form_features`` output (+ optional ``rest_days``); with
    ``v2`` also the ``data.features.minutes_context`` columns (flags, one-off misses,
    rivals for the place)."""
    n = df["prior_matches"].clip(lower=1)
    X = pd.DataFrame({
        "started_prev": df["started_prev"].fillna(0),
        "start_rate_3": df["starts_last3"].fillna(0) / np.minimum(n, 3),
        "start_rate_5": df["starts_last5"].fillna(0) / np.minimum(n, 5),
        "min_last1": df["minutes_last1"].fillna(0) / 90,
        "min_last3": df["minutes_last3"].fillna(0) / 90,
        "start_rate": df["prior_start_rate"].fillna(0),
        "rate_60": df["prior_60_rate"].fillna(0),
        "appear_rate": df["prior_appear_rate"].fillna(0),
        "log_price": np.log(df["value"].clip(lower=35) / 10),
        "few_matches": (df["prior_matches"] < 3).astype(float),
        "rest_days": df.get("rest_days", pd.Series(7.0, index=df.index)).fillna(7).clip(2, 14),
    }, index=df.index)
    for p in POSITIONS[:-1]:
        X[f"pos_{p}"] = (df["position"] == p).astype(float)
    if v2:
        for c in V2_FEATURES:
            X[c] = df[c].fillna(0).astype(float) if c in df else 0.0
    return X


def relevant(df: pd.DataFrame) -> pd.Series:
    """Rows worth modelling/scoring: the player has appeared at least once before."""
    return (df["prior_matches"] >= 1) & (df["prior_appear_rate"].fillna(0) > 0)


@dataclass
class MinutesModel:
    clf: object
    pos_p60: dict[str, float]
    pos_min_start: dict[str, float]
    base_sub: float
    player_stats: pd.DataFrame  # element -> starts, n60, nostart, subs, mean_min_start
    v2: bool = False
    out_rate: float = 0.0  # v2: start rate of players flagged out (injured/suspended/left)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        X = design(df, self.v2)
        p_start = self.clf.predict_proba(X)[:, 1]
        if self.v2:  # a flag that rules a player out overrides form (an additive logit can't)
            p_start = np.where(X["flag_out"].to_numpy() > 0, self.out_rate, p_start)
        p_start = np.where(relevant(df), p_start, 0.0)
        ps = self.player_stats.reindex(df["element"]).reset_index(drop=True)
        pos = df["position"].reset_index(drop=True)
        prior60 = pos.map(self.pos_p60).fillna(0.8)
        p60 = ((ps["n60"].fillna(0) + SHRINK * prior60)
               / (ps["starts"].fillna(0) + SHRINK)).to_numpy()
        psub = ((ps["subs"].fillna(0) + SHRINK * self.base_sub)
                / (ps["nostart"].fillna(0) + SHRINK)).to_numpy()
        psub = np.where(relevant(df).to_numpy(), psub, 0.0)
        min_start = ps["mean_min_start"].fillna(pos.map(self.pos_min_start)).to_numpy()
        out = pd.DataFrame({
            "p_start": p_start, "p60_given_start": p60, "p_sub": psub,
        }, index=df.index)
        out["p_appear"] = out["p_start"] + (1 - out["p_start"]) * out["p_sub"]
        out["p_60"] = out["p_start"] * out["p60_given_start"]
        out["e_minutes"] = (out["p_start"] * min_start
                            + (1 - out["p_start"]) * out["p_sub"] * SUB_MINUTES)
        out["e_minutes_if_start"] = min_start
        return out


def fit(train: pd.DataFrame, extra: pd.DataFrame | None = None,
        v2: bool = False) -> MinutesModel:
    """``extra``: more training rows for P(start) only (last season, ``minutes_data``);
    per-player rates come from ``train`` alone (element ids differ between seasons)."""
    tr = train[relevant(train)]
    X = design(tr, v2)
    y = (tr["starts"] > 0).astype(int)
    if extra is not None and len(extra):
        ex = extra[relevant(extra)]
        X = pd.concat([X, design(ex, v2)], ignore_index=True)
        y = pd.concat([y, (ex["starts"] > 0).astype(int)], ignore_index=True)
    out_rate = 0.0
    if v2:  # flagged-out rows: their own (shrunk) start rate, not the logistic
        out = X["flag_out"].to_numpy() > 0
        out_rate = float((y[out].sum() + 0.5) / (out.sum() + 10))
        X, y = X[~out], y[~out]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
    clf.fit(X, y)
    st = train[train["starts"] > 0]
    pos_p60 = (st["minutes"] >= 60).groupby(st["position"]).mean().to_dict()
    pos_min = st.groupby("position")["minutes"].mean().to_dict()
    ns = train[(train["starts"] == 0)]
    base_sub = float((ns["minutes"] > 0)[relevant(ns)].mean()) if len(ns) else 0.2
    g = train.groupby("element")
    stats = pd.DataFrame({
        "starts": g["starts"].apply(lambda s: (s > 0).sum()),
        "n60": g.apply(lambda d: ((d["starts"] > 0) & (d["minutes"] >= 60)).sum()),
        "nostart": g["starts"].apply(lambda s: (s == 0).sum()),
        "subs": g.apply(lambda d: ((d["starts"] == 0) & (d["minutes"] > 0)).sum()),
        "mean_min_start": g.apply(lambda d: d.loc[d["starts"] > 0, "minutes"].mean()),
    })
    return MinutesModel(clf, pos_p60, pos_min, base_sub, stats, v2, out_rate)


def apply_status(pred: pd.DataFrame, status: pd.Series, chance: pd.Series) -> pd.DataFrame:
    """Live-only adjustment for FPL flags (not backtestable: no historical flags).

    Available with no chance given: unchanged. A chance (e.g. 75) scales start/sub
    probabilities. Injured/suspended/unavailable with no chance: zero.
    """
    out = pred.copy()
    factor = chance.astype(float) / 100
    factor = factor.where(chance.notna(), np.where(status.isin(["i", "s", "u", "n"]), 0.0, 1.0))
    factor = factor.to_numpy()
    for col in ("p_start", "p_sub"):
        out[col] = out[col] * factor
    out["p_appear"] = out["p_start"] + (1 - out["p_start"]) * out["p_sub"]
    out["p_60"] = out["p_start"] * out["p60_given_start"]
    out["e_minutes"] = out["e_minutes"] * factor
    return out

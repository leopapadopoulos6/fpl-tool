"""Rolling-origin backtest of the minutes model vs simple baselines.

Scored only on relevant rows (players who had appeared before), since never-used squad
players are trivially predicted by every method and would flatter the numbers.

Baselines for P(start): ``prev`` (started last match, clipped to 0.1/0.9) and ``rate3``
(share of the last three matches started, shrunk toward 0.5 by one pseudo-match).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fpl.models.minutes import fit, relevant


def _ll(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def predictions(features: pd.DataFrame, test_rounds: list[int],
                extra: pd.DataFrame | None = None, v2: bool = False) -> pd.DataFrame:
    """With ``v2`` the model uses the ``minutes_context`` features (``features`` must carry
    them) and trains on ``extra`` (an earlier season) as well; ``model_v1_start`` keeps the
    v1 prediction for comparison."""
    out = []
    for g in test_rounds:
        train = features[features["round"] < g]
        test = features[(features["round"] == g) & relevant(features)]
        if train.empty or test.empty:
            continue
        m = fit(train, extra=extra, v2=v2)
        pr = m.predict(test)
        v1 = fit(train).predict(test)["p_start"].to_numpy() if v2 else pr["p_start"].to_numpy()
        n3 = np.minimum(test["prior_matches"].clip(lower=1), 3)
        out.append(pd.DataFrame({
            "round": g, "element": test["element"].to_numpy(),
            "position": test["position"].to_numpy(),
            "started": (test["starts"] > 0).astype(int).to_numpy(),
            "played60": (test["minutes"] >= 60).astype(int).to_numpy(),
            "minutes": test["minutes"].to_numpy(),
            "model_start": pr["p_start"].to_numpy(), "model_v1_start": v1,
            "model_60": pr["p_60"].to_numpy(),
            "model_min": pr["e_minutes"].to_numpy(),
            "prev_start": np.clip(test["started_prev"].fillna(0).to_numpy(), 0.1, 0.9),
            "rate3_start": ((test["starts_last3"].fillna(0) + 0.5) / (n3 + 1)).to_numpy(),
            "naive_min": test["minutes_last3"].fillna(0).to_numpy(),
            **{c: test[c].to_numpy() for c in SLICE_COLS if c in test},
        }))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def score(pred: pd.DataFrame) -> pd.DataFrame:
    y = pred["started"].to_numpy()
    rows = []
    for name, col in (("model", "model_start"), ("model_v1", "model_v1_start"),
                      ("prev", "prev_start"), ("rate3", "rate3_start")):
        if col not in pred:
            continue
        p = pred[col].to_numpy()
        rows.append({"predictor": name, "start_brier": float(np.mean((p - y) ** 2)),
                     "start_logloss": _ll(p, y), "n": len(pred)})
    s = pd.DataFrame(rows)
    s.loc[s.predictor == "model", "p60_brier"] = float(
        np.mean((pred["model_60"] - pred["played60"]) ** 2))
    s.loc[s.predictor == "model", "minutes_mae"] = float(
        np.mean(np.abs(pred["model_min"] - pred["minutes"])))
    s.loc[s.predictor == "rate3", "minutes_mae"] = float(
        np.mean(np.abs(pred["naive_min"] - pred["minutes"])))
    return s


SLICE_COLS = ("missed_regular", "regular6", "flag_cleared", "flag_never", "flag_known",
              "flag_out", "flag_doubt", "displaced", "displaced_edge", "started_prev")


def slices(pred: pd.DataFrame) -> pd.DataFrame:
    """Predicted vs actual start rate on the cases the v2 features target."""
    p = pred
    reg_miss = (p["missed_regular"] >= 0.8) if "missed_regular" in p else None
    cases = {"all": pd.Series(True, index=p.index),
             "regular started last": (p["regular6"] >= 0.8) & (p["started_prev"] == 1)}
    if reg_miss is not None:
        out_ = (p["flag_out"] > 0) | (p["flag_doubt"] > 0)
        cases |= {
            "regular missed last, flag cleared": reg_miss & (p["flag_cleared"] > 0),
            "regular missed last, never flagged": reg_miss & (p["flag_never"] > 0),
            "regular missed last, flagged now": reg_miss & out_,
            "deputy, rival returning": p["displaced"] >= 0.3,
            "deputy, rival returning, playing better": (p["displaced"] >= 0.3)
            & (p["displaced_edge"] > 0),
            "deputy, rival returning, playing worse": (p["displaced"] >= 0.3)
            & (p["displaced_edge"] <= 0),
        }
    rows = []
    for name, m in cases.items():
        d = p[m]
        r = {"case": name, "n": len(d), "actual": d["started"].mean() if len(d) else np.nan,
             "model": d["model_start"].mean() if len(d) else np.nan}
        if "model_v1_start" in d:
            r["model_v1"] = d["model_v1_start"].mean() if len(d) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def reliability(pred: pd.DataFrame, col: str = "model_start", target: str = "started",
                bins: int = 10) -> pd.DataFrame:
    b = pd.cut(pred[col], np.linspace(0, 1, bins + 1), include_lowest=True)
    r = pred.groupby(b, observed=True).agg(predicted=(col, "mean"), actual=(target, "mean"),
                                           n=(target, "size")).reset_index(drop=True)
    return r

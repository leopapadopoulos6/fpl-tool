"""As-of features per player per fixture (M1). Every feature uses only matches *before* the
row's fixture (``shift(1)`` inside each player's history), so rows are safe for backtests.

Injury/status flags are not in the FPL API's history; ``minutes_context`` takes them from
FPL-Core-Insights' per-gameweek snapshots (``data/minutes_data.py``) for training and from
the live bootstrap for the forecast.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ROLL = (1, 3, 5)


def player_form_features(player_matches: pd.DataFrame) -> pd.DataFrame:
    """Add prior-only rolling minutes/start features and cumulative per-90 rates."""
    df = player_matches.copy()
    df["kickoff"] = pd.to_datetime(df["kickoff_time"], utc=True)
    df = df.sort_values(["element", "kickoff", "fixture"]).reset_index(drop=True)
    g = df.groupby("element", sort=False)

    started = (df["starts"] > 0).astype(float)
    played = (df["minutes"] > 0).astype(float)
    full = (df["minutes"] >= 60).astype(float)
    for n in ROLL:
        df[f"starts_last{n}"] = g["starts"].transform(
            lambda s, n=n: (s > 0).astype(float).shift(1).rolling(n, min_periods=1).sum())
        df[f"minutes_last{n}"] = g["minutes"].transform(
            lambda s, n=n: s.shift(1).rolling(n, min_periods=1).mean())
    df["prior_matches"] = g.cumcount()
    df["prior_start_rate"] = _cum_rate(df, started)
    df["prior_appear_rate"] = _cum_rate(df, played)
    df["prior_60_rate"] = _cum_rate(df, full)
    df["prior_minutes"] = g["minutes"].transform(lambda s: s.shift(1).cumsum()).fillna(0)
    for col, out in (("expected_goals", "xg90"), ("expected_assists", "xa90"),
                     ("cbit", "cbit90"), ("cbirt", "cbirt90")):
        tot = g[col].transform(lambda s: s.shift(1).cumsum()).fillna(0)
        df[f"prior_{out}"] = (tot * 90 / df["prior_minutes"]).where(df["prior_minutes"] > 0)
    df["started_prev"] = g["starts"].transform(lambda s: (s > 0).astype(float).shift(1))
    return df


def _cum_rate(df: pd.DataFrame, flag: pd.Series) -> pd.Series:
    g = flag.groupby(df["element"], sort=False)
    num = g.transform(lambda s: s.shift(1).cumsum())
    den = df.groupby("element", sort=False).cumcount()
    return (num / den).where(den > 0)


def team_congestion(team_matches: pd.DataFrame,
                    fixtures: pd.DataFrame | None = None) -> pd.DataFrame:
    """Rest days before each team match (league fixtures only; cup/European games are not in
    the FPL API, so congestion is understated in weeks with midweek cup ties)."""
    tm = team_matches.copy()
    if fixtures is not None:
        tm = pd.concat([tm, fixtures], ignore_index=True)
    tm["kickoff"] = pd.to_datetime(tm["kickoff_time"], utc=True)
    tm = tm.sort_values(["team", "kickoff"])
    tm["rest_days"] = tm.groupby("team")["kickoff"].diff().dt.total_seconds() / 86400
    return tm


def build_player_features(player_matches: pd.DataFrame,
                          team_matches: pd.DataFrame) -> pd.DataFrame:
    """Form features plus the team's rest days before each fixture."""
    f = player_form_features(player_matches)
    rest = team_congestion(team_matches)[["team", "fixture", "rest_days"]]
    return f.merge(rest, on=["team", "fixture"], how="left")


# --- minutes v2: availability flags, one-off misses, rivals for the place -------------------

FLAG_OUT = ("i", "s", "u", "n")
CONGESTED_DAYS = 4.5  # rest before the missed match at or below this = a congested week
APPS_FOR_SHARE = 4  # appearances before a start share counts
VALUE_SHRINK_MIN = 270.0  # pseudo-minutes at the position mean for per-90 value
GOAL_W = {"GKP": 6.0, "DEF": 6.0, "MID": 5.0, "FWD": 4.0}  # feature weights, not scoring


def flag_columns(status: pd.Series, chance: pd.Series) -> pd.DataFrame:
    """One-hot availability flags from FPL ``status`` and ``chance_of_playing_next_round``
    (missing status = flag unknown; every column 0)."""
    known = status.notna()
    ch = pd.to_numeric(chance, errors="coerce")
    # some snapshots store "no chance given" as 0 for available players
    ch = ch.mask((status == "a") & (ch <= 0))
    out = known & status.isin(FLAG_OUT) & (ch.isna() | (ch <= 0))
    doubt = known & ~out & ch.between(1, 99)
    return pd.DataFrame({
        "flag_known": known.astype(float),
        "flag_never": (known & (status == "a") & ch.isna()).astype(float),
        "flag_cleared": (known & (status == "a") & (ch >= 100)).astype(float),
        "flag_doubt": (ch / 100).where(doubt, 0.0).astype(float),
        "flag_out": out.astype(float),
    }, index=status.index)


def _value90(df: pd.DataFrame) -> pd.Series:
    """Rough per-90 FPL value from prior rates (xG, xA, DefCon), shrunk to the position
    mean of the same round. Only compared within a position."""
    from fpl.rules import DEFCON_THRESHOLD
    thr = df["position"].map(DEFCON_THRESHOLD).astype(float)
    rate = df["prior_cbit90"].where(df["position"] == "DEF", df["prior_cbirt90"]).fillna(0)
    dc = 2 * ((rate / thr - 0.6) / 0.6).clip(0, 1).fillna(0)
    v = (df["prior_xg90"].fillna(0) * df["position"].map(GOAL_W).fillna(4.0)
         + df["prior_xa90"].fillna(0) * 3 + dc)
    m = df["prior_minutes"].fillna(0)
    w = (v * m).groupby([df["round"], df["position"]]).transform("sum")
    mm = m.groupby([df["round"], df["position"]]).transform("sum")
    mean = (w / mm.replace(0, np.nan)).fillna(v.mean())
    return (v * m + mean * VALUE_SHRINK_MIN) / (m + VALUE_SHRINK_MIN)


def minutes_context(f: pd.DataFrame, flags: pd.DataFrame | None = None) -> pd.DataFrame:
    """Extra prior-only features for the minutes model (v2), on ``player_form_features``
    output (with ``rest_days`` where known). ``flags``: element, round, status, chance as
    published before that round's deadline (none: flag features are 0 and unknown).

    - ``regular6``: start share of the six matches before the last one;
      ``missed_regular`` = not started last × regular6; ``congested_miss`` when the missed
      match came after a short rest (rotation rather than injury);
    - flags and their interactions with a missed match;
    - ``rival_return``: the strongest same-team, same-position teammate who is coming back
      (two or more of his last three matches missed and now available, or back last match
      after two missed), weighted by his start share when he plays;
    - ``deputy``: started two of the last three but rarely before; ``displaced`` =
      rival_return × deputy; ``displaced_edge`` = displaced × (own per-90 value − rival's),
      so a deputy playing well keeps more of his chance.
    """
    df = f.copy()
    df["_order"] = np.arange(len(df))
    df = df.sort_values(["element", "kickoff", "fixture"]).reset_index(drop=True)
    el = df["element"]
    started = (df["starts"] > 0).astype(float)
    zero = (df["minutes"] <= 0).astype(float)
    sh = lambda s, k: s.groupby(el).shift(k)  # noqa: E731

    before_last = (df["prior_matches"] - 1).clip(lower=0, upper=6)
    s6 = started.groupby(el).transform(lambda s: s.shift(2).rolling(6, min_periods=1).sum())
    df["regular6"] = (s6 / before_last.replace(0, np.nan)).fillna(0)
    df["missed_regular"] = (1 - df["started_prev"].fillna(0)) * df["regular6"]
    rest = df["rest_days"] if "rest_days" in df else pd.Series(np.nan, index=df.index)
    df["congested_miss"] = df["missed_regular"] * (sh(rest, 1).fillna(7) <= CONGESTED_DAYS)

    if flags is not None and len(flags):
        fl = flags[["element", "round", "status", "chance"]].drop_duplicates(["element", "round"])
        df = df.drop(columns=[c for c in ("status", "chance") if c in df]).merge(
            fl, on=["element", "round"], how="left")
    else:
        df["status"], df["chance"] = pd.Series(pd.NA, index=df.index, dtype=object), np.nan
    fc = flag_columns(df["status"], df["chance"])
    df[fc.columns] = fc
    df["miss_x_cleared"] = df["missed_regular"] * df["flag_cleared"]
    df["miss_x_never"] = df["missed_regular"] * df["flag_never"]
    df["miss_x_out"] = df["missed_regular"] * df["flag_out"]

    zero_last3 = zero.groupby(el).transform(lambda s: s.shift(1).rolling(3, min_periods=1).sum())
    back_last = (sh(zero, 1) == 0) & (sh(zero, 2) == 1) & (sh(zero, 3) == 1)
    avail_now = df["status"].eq("a")
    returning = ((zero_last3.fillna(0) >= 2) & avail_now) | back_last
    cs = started.groupby(el).transform(lambda s: s.shift(1).cumsum()).fillna(0)
    ca = (1 - zero).groupby(el).transform(lambda s: s.shift(1).cumsum()).fillna(0)
    share = (cs / ca.replace(0, np.nan)).where(ca >= APPS_FOR_SHARE, 0).fillna(0)
    df["_strength"] = share * returning.astype(float)
    df["_value"] = _value90(df)

    key = ["fixture", "team", "position"]
    top = (df[key + ["element", "_strength", "_value"]]
           .sort_values("_strength", ascending=False, kind="stable"))
    top["_rank"] = top.groupby(key).cumcount()
    t1 = top[top["_rank"] == 0].drop(columns="_rank").rename(
        columns={"element": "_e1", "_strength": "_s1", "_value": "_v1"})
    t2 = top[top["_rank"] == 1].drop(columns="_rank").rename(
        columns={"element": "_e2", "_strength": "_s2", "_value": "_v2"})
    df = df.merge(t1, on=key, how="left").merge(t2, on=key, how="left")
    me_top = df["element"] == df["_e1"]
    df["rival_return"] = np.where(me_top, df["_s2"], df["_s1"])
    df["rival_return"] = df["rival_return"].fillna(0.0)
    rival_v = pd.Series(np.where(me_top, df["_v2"], df["_v1"]), index=df.index)

    s3 = df["starts_last3"].fillna(0)
    den = (df["prior_matches"] - np.minimum(df["prior_matches"], 3))
    share_before = ((cs - s3) / den.replace(0, np.nan)).fillna(1.0).clip(0, 1)
    df["deputy"] = (s3 >= 2).astype(float) * (1 - share_before)
    df["displaced"] = df["rival_return"] * df["deputy"]
    edge = (df["_value"] - rival_v).where(df["rival_return"] > 0, 0.0).fillna(0.0)
    df["displaced_edge"] = df["displaced"] * edge
    df = df.sort_values("_order").drop(columns=[c for c in df if c.startswith("_")])
    df.index = f.index
    return df

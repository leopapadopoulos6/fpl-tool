"""Mini-league race: the chance of finishing in the top places, per decision.

This gameweek: your plan and every rival's last-seen team (captain doubled, bench out) are
scored on the same simulated draws (``xpts.simulate``: one draw per player, so shared
players cancel exactly), your hits charged. The rest of the season: each manager scores
``mu`` above the league's gameweek average plus noise ``sd`` per gameweek, both estimated
from this league's own history (``form``), so what remains is a random walk around each
manager's own level. Final totals are ranked in every draw. All options share the draws
(common random numbers), so differences between them are not simulation noise.

Rivals' moves before the deadline are a measured constant, ``RIVAL_ACTIVITY``: in this
league, GW11-14 (64 manager-gameweeks without a chip), the team a rival fielded scored
1.49 xPts (SE 0.29) more than the team they had last fielded, under the ledger's
pre-deadline forecasts, and they paid 0.19 points a gameweek in hits; net +1.3. Not
modelled: which players they buy, chips anyone has left (listed beside the table), and
auto-subs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fpl.models.xpts import simulate
from fpl.rules import HIT_COST, GameRules

LAST_GW = 38
TOP = 4  # the manager's goal: a top-4 finish
RIVAL_ACTIVITY = 1.3  # xPts a rival adds to their last-seen team before a deadline, net of hits


@dataclass
class Form:
    mu: pd.Series  # by entry: shrunk points per gameweek above the league average
    sd: float  # spread of a manager's gameweek points around their own level
    shrink: pd.Series  # by entry: weight on the manager's own record (0 = league average)
    gws: int  # gameweeks of history used


def form(history: pd.DataFrame, upto: int) -> Form:
    """Each manager's level relative to the league, shrunk by empirical Bayes: the share of
    the spread in season averages that is not explained by gameweek-to-gameweek noise."""
    h = history[history["event"] <= upto].copy()
    h["net"] = h["points"] - h["cost"]
    h["rel"] = h["net"] - h.groupby("event")["net"].transform("mean")
    g = h.groupby("entry")["rel"]
    mean, n = g.mean(), g.size()
    resid = h["rel"] - h["entry"].map(mean)
    dof = max(len(h) - len(mean), 1)
    s2 = float((resid ** 2).sum() / dof)
    between = max(float(mean.var(ddof=1)) - float((s2 / n).mean()), 0.0) if len(mean) > 1 else 0
    shrink = between / (between + s2 / n) if between > 0 else n * 0.0
    return Form(mu=mean * shrink, sd=float(np.sqrt(s2)), shrink=shrink,
                gws=int(h["event"].nunique()))


def _element_draws(fc, gw: int, elements: set[int], rules: GameRules, n: int, seed: int):
    rows = fc.by_fixture[(fc.by_fixture["event"] == gw)
                         & fc.by_fixture["element"].isin(elements)].reset_index(drop=True)
    sims = simulate(rows, rules, n=n, seed=seed, bonus=getattr(fc, "bonus_draw", None))
    els = sorted(elements)
    idx = {e: i for i, e in enumerate(els)}
    a = np.zeros((len(rows), len(els)))
    a[np.arange(len(rows)), rows["element"].map(idx).to_numpy()] = 1.0
    return sims @ a, idx  # n x elements: points per player (doubles summed, blanks 0)


def rival_weights(picks: pd.DataFrame) -> dict[int, dict[int, float]]:
    """A rival's coming team as last seen: starters 1, captain 2, bench 0 (a chip they
    played that week is not assumed again)."""
    out: dict[int, dict[int, float]] = {}
    for e, d in picks.groupby("entry"):
        w = {}
        for r in d.itertuples():
            if r.slot <= 11:
                w[int(r.element)] = 2.0 if r.is_captain else 1.0
        out[int(e)] = w
    return out


def plan_weights(g) -> dict[int, float]:
    m = {p: 1.0 for p in g.lineup}
    if g.chip == "bboost":
        m.update({p: 1.0 for p in g.bench})
    m[g.captain] = 3.0 if g.chip == "3xc" else 2.0
    return m


def race(fc, plans: list, standings: pd.DataFrame, picks: pd.DataFrame, fm: Form,
         you: int, rules: GameRules, hits: list[int] | None = None,
         shift: list[float] | None = None, n: int = 4000, seed: int = 0,
         last_gw: int = LAST_GW, top: int = TOP,
         activity: float = RIVAL_ACTIVITY) -> list[dict]:
    """For each first-gameweek plan: chance of a top-``top`` finish and of winning the
    league, chance of being in the top ``top`` after this gameweek, and the expected and
    winning chance this gameweek against each rival. ``shift`` (per plan) adds expected
    points the plan gains after this gameweek, relative to the others (its later transfers
    and chips)."""
    gw = plans[0].gw
    rivals = rival_weights(picks[picks["entry"] != you])
    wplans = [plan_weights(g) for g in plans]
    els = set().union(*wplans, *rivals.values())
    draws, idx = _element_draws(fc, gw, els, rules, n, seed)

    def score(w: dict[int, float]) -> np.ndarray:
        v = np.zeros(len(idx))
        for e, m in w.items():
            v[idx[e]] = m
        return draws @ v

    st = standings.set_index("entry")
    order = [you] + [e for e in st.index if e != you]
    totals = st.loc[order, "total"].to_numpy(dtype=float)
    riv = np.column_stack([score(rivals.get(int(e), {})) + activity for e in order[1:]]) \
        if len(order) > 1 else np.zeros((n, 0))
    left = max(last_gw - gw, 0)
    rng = np.random.default_rng(seed + 1)
    mu = fm.mu.reindex(order).fillna(0.0).to_numpy()
    rest = left * mu + np.sqrt(left) * fm.sd * rng.standard_normal((n, len(order)))
    hits = [g.hits for g in plans] if hits is None else hits
    shift = shift or [0.0] * len(plans)
    out = []
    for w, h, s in zip(wplans, hits, shift, strict=True):
        mine = score(w) - HIT_COST * h
        now = totals + np.column_stack([mine, riv])
        final = now + rest
        final[:, 0] += s
        rank_now = 1 + (now[:, 1:] > now[:, :1]).sum(axis=1)
        rank_end = 1 + (final[:, 1:] > final[:, :1]).sum(axis=1)
        out.append({
            "p_top": float((rank_end <= top).mean()), "p_win": float((rank_end == 1).mean()),
            "p_top_now": float((rank_now <= top).mean()),
            "exp_rank": float(rank_end.mean()),
            "gw_mean": float(mine.mean()),
            "vs": {int(e): {"gain": float((mine - riv[:, i]).mean()),
                            "p_beat": float((mine > riv[:, i]).mean())}
                   for i, e in enumerate(order[1:])},
        })
    return out


def captain_race(fc, plan, standings, picks, fm, you, rules, candidates: list[int],
                 hits: int = 0, **kw) -> pd.DataFrame:
    """The same race for the plan with each candidate as captain."""
    from dataclasses import replace

    plans = [replace(plan, captain=c) for c in candidates]
    res = race(fc, plans, standings, picks, fm, you, rules, hits=[hits] * len(plans), **kw)
    return pd.DataFrame([{"element": c, "p_top": r["p_top"], "p_win": r["p_win"],
                          "gw_mean": r["gw_mean"]} for c, r in zip(candidates, res,
                                                                     strict=True)])

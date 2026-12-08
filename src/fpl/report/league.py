"""Mini-league datasets: the race to a top-4 finish (``models/league.race``) per option, the
captain as the race sees it, every rival, the players that swing the race, and the season
so far. Not backtested: the race is a projection, shown beside the expected-points advice,
and it only breaks ties among options the expected-points model can't separate.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from fpl.data.league import League, league_eo
from fpl.models.league import TOP, captain_race, form, race

N_DRAWS = 20000
CONTENDERS = 6  # rivals nearest you in the table count as contenders
LEAGUE_MARGIN = 0.005  # a tied option must raise P(top 4) by this much to be the league pick
CHIP_NAMES = {"wildcard": "WC", "freehit": "FH", "bboost": "BB", "3xc": "TC"}
NOTE = ("Not backtested. Rivals' teams as last seen (GW{gw}) plus 1.3 points for the "
        "moves they make before a deadline (measured in this league, GW11-14); their chips "
        "are not modelled. The rest of the season is each manager's own level from this "
        "league's history plus gameweek noise.")


def _later(plan) -> float:
    return sum(g.xpts - 4 * g.hits for g in plan.gws[1:])


def chips_left(league: League, gw: int) -> dict[int, str]:
    """Chips each manager still has (two of each a season: one per half)."""
    out = {}
    half2 = gw >= 20
    for e in league.standings["entry"]:
        used = league.chips[league.chips["entry"] == e]
        left = []
        for chip, short in CHIP_NAMES.items():
            u = used[used["chip"] == chip]["event"]
            if not (u >= 20).any() if half2 else not (u < 20).any():
                left.append(short)
        out[int(e)] = " ".join(left) or "none"
    return out


def season_ranks(league: League) -> pd.DataFrame:
    """Each manager's league rank after every gameweek (ties share the better rank)."""
    h = league.history[["entry", "event", "total"]].copy()
    h["rank"] = h.groupby("event")["total"].rank(ascending=False, method="min").astype(int)
    team = league.standings.set_index("entry")["team"]
    h["team"] = h["entry"].map(team)
    h["is_you"] = h["entry"] == league.you
    return h.sort_values(["event", "rank"])


def league_datasets(league: League, res, rules, names: dict, teams: dict,
                    decision: list[dict[str, Any]], gw: int, n: int = N_DRAWS
                    ) -> dict[str, list[dict[str, Any]]]:
    """``decision`` rows gain league columns in place; returns the league datasets."""
    you = league.you
    st = league.standings.sort_values("rank").reset_index(drop=True)
    fm = form(league.history, gw - 1)
    plans = [o.plan.gws[0] for o in res.options]
    later_rec = _later(res.best)
    out_race = race(res.forecast, plans, st, league.picks, fm, you, rules,
                    hits=[o.plan.gws[0].hits for o in res.options],
                    shift=[_later(o.plan) - later_rec for o in res.options], n=n)
    rec_i = next(i for i, o in enumerate(res.options) if o.plan is res.best)
    for row, r in zip(decision, out_race, strict=True):
        row["league_p_top4"] = round(r["p_top"], 3)
        row["league_p_win"] = round(r["p_win"], 3)
        row["league_exp_rank"] = round(r["exp_rank"], 2)
        row["league_pick"] = ""
    # League tie-break: among options the xPts model can't separate (ties), the one with the
    # best top-4 chance, if it beats the recommendation's by LEAGUE_MARGIN.
    pool = [i for i, d in enumerate(decision) if d.get("tie") == "Yes" or i == rec_i]
    best_i = max(pool, key=lambda i: (out_race[i]["p_top"], out_race[i]["p_win"]))
    pick = rec_i
    if best_i != rec_i and out_race[best_i]["p_top"] - out_race[rec_i]["p_top"] >= LEAGUE_MARGIN:
        pick = best_i
    decision[pick]["league_pick"] = "Yes"

    rec = out_race[rec_i]
    me = st[st["entry"] == you].iloc[0]
    left = chips_left(league, gw)
    caps = league.picks[league.picks["is_captain"]].set_index("entry")["element"]
    chip_now = league.picks.drop_duplicates("entry").set_index("entry")["chip"]
    last = league.history[league.history["event"] == gw - 1].set_index("entry")
    contenders = [int(e) for e in
                  st.assign(d=(st["total"] - me["total"]).abs())
                  .loc[st["entry"] != you].sort_values("d")["entry"].head(CONTENDERS)]
    rivals = []
    for r in st.itertuples():
        e = int(r.entry)
        v = rec["vs"].get(e, {})
        rivals.append({
            "entry": e, "rank": int(r.rank), "last_rank": int(r.last_rank or 0),
            "team": r.team, "total": int(r.total), "gap": int(r.total - me["total"]),
            "is_you": e == you, "contender": e in contenders,
            "last_gw_points": int(last["points"].get(e, 0)) if e in last.index else None,
            "last_gw_hits": int(last["cost"].get(e, 0)) if e in last.index else None,
            "last_captain": names.get(int(caps[e])) if e in caps.index else None,
            "last_chip": CHIP_NAMES.get(chip_now.get(e, ""), "") if e in chip_now.index
            else "",
            "chips_left": left.get(e, ""),
            "form": round(float(fm.mu.get(e, 0.0)), 2),
            "you_gain": None if e == you else round(v.get("gain", 0.0), 2),
            "p_beat": None if e == you else round(v.get("p_beat", 0.0), 3),
        })

    # Players that swing the race: your weight this GW minus the contenders' average.
    g = res.best.gws[0]
    mine = {p: 1.0 for p in g.lineup}
    mine[g.captain] = 3.0 if g.chip == "3xc" else 2.0
    if g.chip == "bboost":
        mine.update({p: 1.0 for p in g.bench})
    owned = set(g.lineup) | set(g.bench)
    cp = league.picks[league.picks["entry"].isin(contenders)]
    n_c = max(cp["entry"].nunique(), 1)
    c_w = (cp.assign(w=cp["multiplier"].clip(upper=3)).groupby("element")["w"].sum() / n_c)
    all_eo = league_eo(league).set_index("element")
    xp = res.forecast.by_gw
    xp = xp[xp["event"] == g.gw].set_index("element")["xpts"] \
        if "event" in xp.columns else pd.Series(dtype=float)
    swing = []
    for p in set(mine) | set(c_w.index) | owned:
        x = float(xp.get(p, 0.0))
        net = mine.get(p, 0.0) - float(c_w.get(p, 0.0))
        if abs(net) < 0.05:
            continue
        swing.append({
            "element": int(p), "name": names.get(p, str(p)), "team": teams.get(p, ""),
            "xpts": round(x, 2), "your_mult": mine.get(p, 0.0), "you_own": p in owned,
            "contender_eo": round(100 * float(c_w.get(p, 0.0)), 0),
            "league_eo": round(float(all_eo["league_eo"].get(p, 0.0)), 0),
            "net_xpts": round(net * x, 2),
            "kind": "Your differential" if net > 0 else "Threat (you don't have him)"
            if p not in owned else "Threat (they have more of him)",
        })
    swing.sort(key=lambda r: -abs(r["net_xpts"]))

    cands = sorted(g.lineup, key=lambda p: -float(xp.get(p, 0.0)))[:5]
    cr = captain_race(res.forecast, g, st, league.picks, fm, you, rules, cands,
                      hits=g.hits, n=n)
    c_caps = league.picks[league.picks["is_captain"] & league.picks["entry"].isin(contenders)]
    cap_share = c_caps["element"].value_counts() / n_c
    captain = [{"element": int(r.element), "name": names.get(int(r.element), ""),
                "p_top4": round(r.p_top, 3), "p_win": round(r.p_win, 3),
                "gw_mean": round(r.gw_mean, 2),
                "contender_captain_share": round(float(cap_share.get(r.element, 0.0)), 2),
                "engine_captain": int(r.element) == g.captain}
               for r in cr.sort_values("p_top", ascending=False).itertuples()]

    behind_4 = st[st["rank"] == TOP + 1]["total"]
    summary = [{
        "league_id": league.league_id, "league": league.name, "managers": len(st),
        "rank": int(me["rank"]), "total": int(me["total"]),
        "gap_to_first": int(me["total"] - st["total"].max()),
        "gap_to_fifth": int(me["total"] - behind_4.iloc[0]) if len(behind_4) else None,
        "p_top4": round(rec["p_top"], 3), "p_win": round(rec["p_win"], 3),
        "p_top4_after_gw": round(rec["p_top_now"], 3), "exp_rank": round(rec["exp_rank"], 2),
        "gws_left": max(38 - gw + 1, 0), "form_sd": round(fm.sd, 1),
        "form_shrink": round(float(fm.shrink.mean()), 2) if len(fm.shrink) else 0.0,
        "picks_gw": league.picks_gw, "draws": n,
        "league_pick": int(decision[pick]["option"]),
        "league_pick_differs": pick != rec_i,
        "note": NOTE.format(gw=league.picks_gw),
    }]
    hist = season_ranks(league)
    return {"league_summary": summary, "league_rivals": rivals,
            "league_swing": swing[:20], "league_captain": captain,
            "league_history": hist.to_dict("records")}

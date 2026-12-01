"""Expected points per player per fixture from underlying data (no raw past points, no FDR).

Per fixture row (summed per GW, so doubles and blanks fall out naturally):

- appearance: P(appear) * 1 + P(60+) * 1
- goals:      xG90 (shrunk) * E[minutes]/90 * opponent/venue factor * goal points (position)
- assists:    xA90 likewise * assist points
- clean sheet: P(60+) * exp(-lambda_against) * CS points (position)
- conceded:   GKP/DEF: P(start) * E[floor(G/2)], G ~ Poisson(lambda_against * min/90)
- saves:      GKP: P(start) * E[floor(S/3)], S ~ Poisson(saves90 * min/90 * factor)
- DefCon:     P(start) * P(count >= threshold) * 2, count ~ NegBin(rate90 * min/90, k)
- bonus:      linear model of bonus on realised components (goals, assists, CS, saves/3,
              DefCon hit, position), fitted on past starts, applied to expected components
- cards:      yellow90 (shrunk) * E[minutes]/90 * yellow points

Per-90 rates are shrunk toward a position-and-price prior (empirical Bayes with
``PRIOR_MINUTES`` pseudo-minutes). Opponent factor = fixture lambda_for / the team's average
model lambda_for over its past fixtures, so a player's rate keeps his team context.
Scoring values come from ``GameRules`` (the API's ``game_config.scoring``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression, LogisticRegression

from fpl.models.minutes import MinutesModel
from fpl.models.team_strength import TeamStrength
from fpl.rules import DEFCON_THRESHOLD, GameRules

PRIOR_MINUTES = {"xg": 450.0, "xa": 450.0, "saves": 450.0, "yellow": 900.0, "dc": 270.0}
DEFCON_DISPERSION = 6.0  # negative-binomial size; checked in the backtest (DefCon Brier)
ID_COLS = ("element", "position", "team", "opponent_team", "was_home", "fixture", "round",
           "kickoff_time", "event")
COMPONENTS = ("appearance", "goals", "assists", "clean_sheet", "conceded", "saves", "defcon",
              "cards", "bonus")
RATE_COLS = {"xg": "expected_goals", "xa": "expected_assists", "saves": "saves",
             "yellow": "yellow_cards"}


def _floor_div_mean(lam: np.ndarray, d: int, kmax: int = 25) -> np.ndarray:
    """E[floor(X/d)] for X ~ Poisson(lam), vectorised."""
    k = np.arange(kmax)[:, None]
    pmf = stats.poisson.pmf(k, np.clip(lam, 0, None)[None, :])
    return ((k // d) * pmf).sum(axis=0)


def _nb_tail(mean: np.ndarray, thr: np.ndarray, size: float) -> np.ndarray:
    """P(X >= thr) for X ~ NegBin with the given mean and size (vectorised)."""
    mean = np.clip(mean, 1e-6, None)
    p = size / (size + mean)
    return stats.nbinom.sf(thr - 1, size, p)


@dataclass
class PlayerRates:
    table: pd.DataFrame  # element -> xg90, xa90, saves90, yellow90, dc90, minutes


def fit_rates(train: pd.DataFrame, prior: pd.DataFrame | None = None) -> PlayerRates:
    """Shrunk per-90 rates from training matches (rounds before the target).

    ``prior`` (optional, indexed by element): history-based career rates ``xg90``/``xa90``
    and prior strength ``k90`` (in 90s) from the judgment layer. Where present they replace
    the price-based prior and its fixed pseudo-minutes for xG and xA."""
    g = train.groupby("element")
    mins = g["minutes"].sum()
    last = train.sort_values("round").groupby("element").tail(1).set_index("element")
    pos = last["position"]
    price = np.log(last["value"].clip(lower=35) / 10)
    out = pd.DataFrame({"minutes": mins, "position": pos, "log_price": price})
    dc_count = train["cbit"].where(train["position"] == "DEF", train["cbirt"])
    sums = {k: g[c].sum() for k, c in RATE_COLS.items()}
    sums["dc"] = dc_count.groupby(train["element"]).sum()
    for key, s in sums.items():
        raw90 = (s * 90 / mins.replace(0, np.nan)).fillna(0)
        prior_rate = _price_prior(raw90, mins, pos, price)
        m0 = pd.Series(PRIOR_MINUTES[key], index=raw90.index, dtype=float)
        if prior is not None and key in ("xg", "xa") and f"{key}90" in prior:
            hp = prior.reindex(raw90.index)
            has = hp[f"{key}90"].notna() & (hp["k90"] > 0)
            prior_rate = prior_rate.where(~has, hp[f"{key}90"])
            m0 = m0.where(~has, hp["k90"] * 90)
        out[f"{key}90"] = (s.fillna(0) + prior_rate * m0 / 90) * 90 / (mins + m0)
    return PlayerRates(out)


def _price_prior(raw90: pd.Series, mins: pd.Series, pos: pd.Series,
                 price: pd.Series) -> pd.Series:
    """Per-position minutes-weighted regression of the per-90 rate on log price."""
    prior = pd.Series(0.0, index=raw90.index)
    for p in pos.dropna().unique():
        idx = (pos == p) & (mins > 0)
        if idx.sum() < 5:
            prior[pos == p] = float(np.average(raw90[idx], weights=mins[idx])) if idx.any() else 0
            continue
        reg = LinearRegression().fit(price[idx].to_frame(), raw90[idx], sample_weight=mins[idx])
        prior[pos == p] = np.clip(reg.predict(price[pos == p].to_frame()), 0, None)
    return prior


@dataclass
class BonusModel:
    reg: LinearRegression
    cols: list[str]

    def predict(self, comp: pd.DataFrame) -> np.ndarray:
        return np.clip(self.reg.predict(comp[self.cols]), 0, 3)


def _bonus_frame(goals, assists, cs, saves3, dc_hit, position) -> pd.DataFrame:
    df = pd.DataFrame({"goals": goals, "assists": assists, "cs_def": cs, "saves3": saves3,
                       "dc_hit": dc_hit})
    for p in ("GKP", "DEF", "MID"):
        df[f"pos_{p}"] = (np.asarray(position) == p).astype(float)
        df[f"goals_{p}"] = df["goals"] * df[f"pos_{p}"]
    return df


def fit_bonus(train: pd.DataFrame) -> BonusModel:
    st = train[train["starts"] > 0]
    thr = st["position"].map(DEFCON_THRESHOLD).fillna(10_000)
    dc = st["cbit"].where(st["position"] == "DEF", st["cbirt"])
    cs = (st["clean_sheets"] > 0) & st["position"].isin(["GKP", "DEF"])
    X = _bonus_frame(st["goals_scored"], st["assists"], cs.astype(float),
                     st["saves"] // 3, (dc >= thr).astype(float), st["position"])
    reg = LinearRegression().fit(X, st["bonus"])
    return BonusModel(reg, list(X.columns))


@dataclass
class BonusDraw:
    """P(bonus = 0/1/2/3 | realised match events) for a starter: a multinomial logistic
    regression on the same features as ``fit_bonus``. The simulations sample bonus from it
    given each draw's goals, assists, clean sheet, saves and DefCon, so bonus comes with the
    returns. Logits are computed in numpy over whole (draws x players) arrays."""
    classes: np.ndarray  # bonus values, e.g. [0, 1, 2, 3]
    coef: np.ndarray     # classes x features
    intercept: np.ndarray
    cols: list[str]

    def sample(self, feats: dict[str, np.ndarray], rng: np.random.Generator) -> np.ndarray:
        shape = next(iter(feats.values())).shape
        logits = np.stack([np.full(shape, self.intercept[c]) + sum(
            self.coef[c, j] * feats[col] for j, col in enumerate(self.cols))
            for c in range(len(self.classes))], axis=-1)
        logits -= logits.max(axis=-1, keepdims=True)
        p = np.exp(logits)
        cum = np.cumsum(p / p.sum(axis=-1, keepdims=True), axis=-1)
        k = (rng.random(shape)[..., None] > cum).sum(axis=-1)
        return self.classes[np.minimum(k, len(self.classes) - 1)].astype(float)


def fit_bonus_draw(train: pd.DataFrame) -> BonusDraw | None:
    st = train[train["starts"] > 0]
    y = st["bonus"].clip(0, 3).astype(int)
    if y.nunique() < 2:
        return None
    thr = st["position"].map(DEFCON_THRESHOLD).fillna(10_000)
    dc = st["cbit"].where(st["position"] == "DEF", st["cbirt"])
    cs = (st["clean_sheets"] > 0) & st["position"].isin(["GKP", "DEF"])
    X = _bonus_frame(st["goals_scored"], st["assists"], cs.astype(float),
                     st["saves"] // 3, (dc >= thr).astype(float), st["position"])
    reg = LogisticRegression(max_iter=2000).fit(X, y)
    return BonusDraw(reg.classes_.astype(int), reg.coef_, reg.intercept_, list(X.columns))


def team_average_lambdas(team: TeamStrength, team_matches: pd.DataFrame) -> pd.DataFrame:
    """Each team's mean model lambda_for / lambda_against over its past fixtures."""
    rows = []
    for r in team_matches.itertuples():
        fx = team.fixture(r.team, r.opponent, bool(r.home))
        rows.append((r.team, fx["lambda_for"], fx["lambda_against"]))
    df = pd.DataFrame(rows, columns=["team", "lf", "la"])
    return df.groupby("team")[["lf", "la"]].mean()


def expected_points(
    rows: pd.DataFrame, minutes: pd.DataFrame, rates: PlayerRates, team: TeamStrength,
    team_avg: pd.DataFrame, bonus: BonusModel, rules: GameRules,
) -> pd.DataFrame:
    """``rows``: element, position, team, opponent_team, was_home (one per fixture).
    ``minutes``: output of ``MinutesModel.predict`` (or ``apply_status``), same index."""
    r = rows.reset_index(drop=True)
    mnt = minutes.reset_index(drop=True)
    rt = rates.table.reindex(r["element"]).reset_index(drop=True)
    pos = r["position"].to_numpy()
    lf = np.array([team.expected_goals(t, o, bool(h))
                   for t, o, h in zip(r["team"], r["opponent_team"], r["was_home"], strict=True)])
    la = np.array([team.expected_goals(o, t, not bool(h))
                   for t, o, h in zip(r["team"], r["opponent_team"], r["was_home"], strict=True)])
    avg = team_avg.reindex(r["team"]).reset_index(drop=True)
    f_att = lf / avg["lf"].fillna(pd.Series(lf)).to_numpy()
    f_def = la / avg["la"].fillna(pd.Series(la)).to_numpy()

    p_start, p_app = mnt["p_start"].to_numpy(), mnt["p_appear"].to_numpy()
    p60 = mnt["p_60"].to_numpy()
    emin, emin_s = mnt["e_minutes"].to_numpy(), mnt["e_minutes_if_start"].to_numpy()
    pts = lambda stat: np.array([rules.points(stat, p) for p in pos], dtype=float)  # noqa: E731

    e_goals = rt["xg90"].fillna(0).to_numpy() * emin / 90 * f_att
    e_assists = rt["xa90"].fillna(0).to_numpy() * emin / 90 * f_att
    p_cs = np.exp(-la)
    gc_pts = pts("goals_conceded")
    e_gc_units = p_start * _floor_div_mean(la * emin_s / 90, 2)
    saves_lam = rt["saves90"].fillna(0).to_numpy() * emin_s / 90 * f_def
    e_save_units = np.where(pos == "GKP", p_start * _floor_div_mean(saves_lam, 3), 0.0)
    thr = np.array([DEFCON_THRESHOLD.get(p) or 10_000 for p in pos], dtype=int)
    dc_mean = rt["dc90"].fillna(0).to_numpy() * emin_s / 90
    p_dc_start = np.where(thr < 10_000, _nb_tail(dc_mean, thr, DEFCON_DISPERSION), 0.0)
    p_dc = p_start * p_dc_start

    comp = pd.DataFrame({
        "appearance": p_app * rules.scoring.get("short_play", 1)
        + p60 * (rules.scoring.get("long_play", 2) - rules.scoring.get("short_play", 1)),
        "goals": e_goals * pts("goals_scored"),
        "assists": e_assists * pts("assists"),
        "clean_sheet": p60 * p_cs * pts("clean_sheets"),
        "conceded": e_gc_units * gc_pts,
        "saves": e_save_units * rules.points("saves", "GKP"),
        "defcon": p_dc * pts("defensive_contribution"),
        "cards": rt["yellow90"].fillna(0).to_numpy() * emin / 90
        * rules.points("yellow_cards", "MID"),
    })
    cs_def = np.where(np.isin(pos, ["GKP", "DEF"]), p60 * p_cs, 0.0)
    bonus_x = _bonus_frame(e_goals, e_assists, cs_def, e_save_units, p_dc, pos)
    comp["bonus"] = bonus.predict(bonus_x) * p_start
    comp = comp.add_prefix("pts_")
    comp["xpts"] = comp.sum(axis=1)
    ids = [c for c in ID_COLS if c in r.columns]
    out = pd.concat([r[ids], comp], axis=1)
    out["e_goals"], out["e_assists"], out["p_cs"], out["p_defcon"] = e_goals, e_assists, p_cs, p_dc
    out["lambda_for"], out["lambda_against"] = lf, la
    # per-90 saves (opponent-adjusted) and expected yellows, for the simulations' draws
    out["saves90"] = np.where(pos == "GKP", rt["saves90"].fillna(0).to_numpy() * f_def, 0.0)
    out["e_yellow"] = rt["yellow90"].fillna(0).to_numpy() * emin / 90
    for c in ("p_start", "p_appear", "p_60", "e_minutes"):
        out[c] = mnt[c].to_numpy()
    return out


def simulate(xp: pd.DataFrame, rules: GameRules, n: int = 4000, seed: int = 0,
             bonus: BonusDraw | None = None) -> np.ndarray:
    """Monte Carlo points per row (n draws): for captaincy / TC variance and quantiles.

    Components are drawn independently given the row's parameters (start, 60+, goals,
    assists, clean sheet, DefCon, saves, yellow cards); goals conceded enter at their
    expected value. With ``bonus`` the bonus is drawn from the draw's own events (see
    ``BonusDraw``), rescaled per row to the row's expected bonus; without it, bonus enters at
    its expected value. Means match ``expected_points`` closely; tails are what this adds.
    """
    xp = xp.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    k = len(xp)
    start, played60, appear, mins_frac = _draw_minutes(xp, rng, n)
    g_rate, a_rate = _attack_rates(xp, mins_frac)
    g = rng.poisson(g_rate)
    a = rng.poisson(a_rate)
    cs = played60 & (rng.random((n, k)) < xp["p_cs"].to_numpy())
    dc = _draw_defcon(xp, rng, start)
    total = _total(xp, rules, appear, played60, g, a, cs, dc, rng, start, mins_frac, bonus)
    return total + xp["pts_conceded"].to_numpy()


def _draw_minutes(xp: pd.DataFrame, rng: np.random.Generator, n: int):
    k = len(xp)
    start = rng.random((n, k)) < xp["p_start"].to_numpy()
    p60s = np.where(xp["p_start"] > 0, xp["p_60"] / xp["p_start"].clip(lower=1e-9), 0)
    sub_p = np.where(xp["p_start"] < 1, (xp["p_appear"] - xp["p_start"])
                     / (1 - xp["p_start"]).clip(lower=1e-9), 0)
    played60 = start & (rng.random((n, k)) < p60s)
    sub = ~start & (rng.random((n, k)) < sub_p)
    mins_frac = np.where(played60, 1.0, np.where(start, 0.6, np.where(sub, 0.25, 0.0)))
    return start, played60, start | sub, mins_frac


def _attack_rates(xp: pd.DataFrame, mins_frac: np.ndarray):
    """Per-draw goal and assist rates: the row's expectation rescaled by minutes played."""
    scale = xp["e_minutes"].to_numpy() / 90
    scale = np.where(scale > 0, scale, 1e-9)
    return (xp["e_goals"].to_numpy() / scale * mins_frac,
            xp["e_assists"].to_numpy() / scale * mins_frac)


def _draw_defcon(xp: pd.DataFrame, rng: np.random.Generator, start: np.ndarray) -> np.ndarray:
    pdc = np.where(xp["p_start"] > 0, xp["p_defcon"] / xp["p_start"].clip(lower=1e-9), 0)
    return start & (rng.random(start.shape) < pdc)


BONUS_SCALE_CLIP = (0.5, 2.0)  # per-row rescale of drawn bonus to the row's expected bonus


def _total(xp, rules, appear, played60, g, a, cs, dc, rng, start, mins_frac,
           bonus: BonusDraw | None) -> np.ndarray:
    """Points from drawn components. Saves and yellow cards are drawn when the rows carry
    ``saves90``/``e_yellow`` (else their expected values); bonus is drawn with ``bonus``."""
    pos = xp["position"].to_numpy()
    pts = lambda stat: np.array([rules.points(stat, p) for p in pos], dtype=float)  # noqa: E731
    total = (appear * 1.0 + played60 * 1.0 + g * pts("goals_scored") + a * pts("assists")
             + cs * pts("clean_sheets") + dc * pts("defensive_contribution"))
    if "saves90" in xp:
        saves = np.where(start, rng.poisson(xp["saves90"].to_numpy() * mins_frac), 0)
        total = total + (saves // 3) * rules.points("saves", "GKP")
    else:
        saves = np.zeros_like(g)
        total = total + xp["pts_saves"].to_numpy()
    if "e_yellow" in xp:
        scale = xp["e_minutes"].to_numpy() / 90
        rate = xp["e_yellow"].to_numpy() / np.where(scale > 0, scale, 1e-9) * mins_frac
        booked = appear & (rng.random(g.shape) < np.clip(rate, 0, 1))
        total = total + booked * rules.points("yellow_cards", "MID")
    else:
        total = total + xp["pts_cards"].to_numpy()
    return total + _bonus_points(xp, bonus, rng, start, g, a, cs, dc, saves)


def _bonus_points(xp, bonus, rng, start, g, a, cs, dc, saves) -> np.ndarray:
    exp_b = xp["pts_bonus"].to_numpy()
    if bonus is None:
        return np.broadcast_to(exp_b, g.shape)
    pos = xp["position"].to_numpy()
    f = {"goals": g.astype(float), "assists": a.astype(float),
         "cs_def": (cs & np.isin(pos, ["GKP", "DEF"])).astype(float),
         "saves3": (saves // 3).astype(float), "dc_hit": dc.astype(float)}
    for p in ("GKP", "DEF", "MID"):
        is_p = np.broadcast_to((pos == p).astype(float), g.shape)
        f[f"pos_{p}"] = is_p
        f[f"goals_{p}"] = f["goals"] * is_p
    b = np.where(start, bonus.sample(f, rng), 0.0)
    m = b.mean(axis=0)
    factor = np.where(m > 0, np.clip(exp_b / np.where(m > 0, m, 1), *BONUS_SCALE_CLIP), 1.0)
    return np.where(m > 0, b * factor, exp_b)


def simulate_joint(xp: pd.DataFrame, rules: GameRules, n: int = 4000,
                   seed: int = 0, bonus: BonusDraw | None = None) -> np.ndarray:
    """Monte Carlo points per row (n draws) with **one score per match**, shared by every
    player in it, so players in the same match are correlated as they are on the pitch:
    a defender's clean sheet and goals conceded come from the same draw as the opposing
    attackers' goals, and team-mates' attacking returns come from their team's goals.

    Needs the per-fixture columns of ``expected_points`` (fixture, team, opponent_team,
    lambda_for, lambda_against, e_goals, e_assists, ...). Per (fixture, team):
      - each player's goals ~ Poisson(his per-draw rate), exactly as in ``simulate``;
      - the team's other goals ~ Poisson(max(lambda_for - sum of those rates, 0)), so team
        goals ~ Poisson(lambda_for) whenever the players' rates fit inside it;
      - each team goal is an assist for a player with probability his assist rate / team
        rate (a thinning, so his assists stay Poisson with his own mean).
    Clean sheet = 60+ minutes and the opponent scored 0; goals conceded = the opponent's
    goals while he was on (thinned by minutes). DefCon, minutes, saves, yellow cards and
    bonus are as in ``simulate`` (bonus drawn from the draw's events with ``bonus``).
    Each player's marginal matches ``simulate``; only the joint changes.
    """
    rng = np.random.default_rng(seed)
    r = xp.reset_index(drop=True)
    k = len(r)
    start, played60, appear, mins_frac = _draw_minutes(r, rng, n)
    g_rate, a_rate = _attack_rates(r, mins_frac)
    g = rng.poisson(g_rate)
    a = np.zeros((n, k), dtype=np.int64)

    lam: dict[tuple[int, int], float] = {}
    for f, t, o, lf, la in zip(r["fixture"], r["team"], r["opponent_team"], r["lambda_for"],
                               r["lambda_against"], strict=True):
        lam.setdefault((f, t), float(lf))
        lam.setdefault((f, o), float(la))
    groups = r.groupby(["fixture", "team"]).indices
    team_goals: dict[tuple[int, int], np.ndarray] = {}
    for key, lf in lam.items():
        idx = groups.get(key)
        if idx is None:
            team_goals[key] = rng.poisson(lf, n)
            continue
        mine = g_rate[:, idx].sum(axis=1)
        tot = np.maximum(lf, mine)
        team_goals[key] = g[:, idx].sum(axis=1) + rng.poisson(tot - mine)
        for j in idx:
            a[:, j] = rng.binomial(team_goals[key], np.clip(a_rate[:, j] / tot, 0, 1))

    against = np.column_stack([team_goals[(f, o)] for f, o in
                               zip(r["fixture"], r["opponent_team"], strict=True)]) \
        if k else np.zeros((n, 0), dtype=np.int64)
    cs = played60 & (against == 0)
    dc = _draw_defcon(r, rng, start)
    total = _total(r, rules, appear, played60, g, a, cs, dc, rng, start, mins_frac, bonus)
    pos = r["position"].to_numpy()
    concede = np.isin(pos, ["GKP", "DEF"])
    if concede.any():
        on = rng.binomial(against[:, concede], mins_frac[:, concede])
        on = np.where(start[:, concede], on, 0)
        gc_pts = np.array([rules.points("goals_conceded", p) for p in pos[concede]], dtype=float)
        total[:, concede] += (on // 2) * gc_pts
    return total


__all__ = ["BonusDraw", "MinutesModel", "expected_points", "fit_bonus", "fit_bonus_draw",
           "fit_rates", "simulate", "simulate_joint", "team_average_lambdas"]

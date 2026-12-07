import numpy as np
import pandas as pd

from fpl.models.xpts import _floor_div_mean, _nb_tail, simulate


def test_floor_div_mean_matches_simulation():
    rng = np.random.default_rng(0)
    lam = np.array([0.5, 1.5, 3.0])
    sim = (rng.poisson(lam, (200_000, 3)) // 2).mean(axis=0)
    assert np.allclose(_floor_div_mean(lam, 2), sim, atol=0.01)


def test_nb_tail_monotone_in_mean():
    t = _nb_tail(np.array([4.0, 8.0, 12.0]), np.array([10, 10, 10]), 6.0)
    assert t[0] < t[1] < t[2] and t[0] > 0 and t[2] < 1


def test_simulation_mean_close_to_expectation(rules):
    xp = pd.DataFrame({
        "position": ["MID", "DEF"], "p_start": [0.9, 0.95], "p_60": [0.8, 0.9],
        "p_appear": [0.95, 0.97], "e_minutes": [75.0, 84.0], "e_goals": [0.4, 0.1],
        "e_assists": [0.2, 0.05], "p_cs": [0.35, 0.35], "p_defcon": [0.1, 0.3],
        "pts_conceded": [0.0, -0.4], "pts_saves": [0.0, 0.0], "pts_bonus": [0.4, 0.3],
        "pts_cards": [-0.1, -0.1]})
    sims = simulate(xp, rules, n=40_000)
    analytic = (xp["p_appear"] + xp["p_60"] + xp["e_goals"] * [5, 6] + xp["e_assists"] * 3
                + xp["p_60"] * xp["p_cs"] * [1, 4] + xp["p_defcon"] * 2 + xp["pts_conceded"]
                + xp["pts_bonus"] + xp["pts_cards"])
    assert np.allclose(sims.mean(axis=0), analytic, atol=0.15)


def _match(rules):
    """One match: home team 1 (GKP, DEF, MID) v away team 2 (MID, FWD)."""
    from fpl.models.xpts import _floor_div_mean
    lf = {1: 1.4, 2: 1.1}
    rows = pd.DataFrame({
        "element": [1, 2, 3, 4, 5], "position": ["GKP", "DEF", "MID", "MID", "FWD"],
        "team": [1, 1, 1, 2, 2], "opponent_team": [2, 2, 2, 1, 1], "fixture": 7,
        "p_start": [1.0, 0.95, 0.9, 0.9, 0.95], "p_60": [1.0, 0.9, 0.8, 0.8, 0.85],
        "p_appear": [1.0, 0.97, 0.95, 0.95, 0.97], "e_minutes": [90.0, 84, 75, 75, 80],
        "e_goals": [0.0, 0.08, 0.3, 0.25, 0.55], "e_assists": [0.0, 0.07, 0.25, 0.2, 0.15],
        "p_defcon": [0.0, 0.3, 0.1, 0.1, 0.02], "pts_saves": [0.6, 0, 0, 0, 0],
        "pts_bonus": [0.3, 0.3, 0.4, 0.4, 0.5], "pts_cards": [-0.1] * 5})
    rows["lambda_for"] = rows["team"].map(lf)
    rows["lambda_against"] = rows["opponent_team"].map(lf)
    rows["p_cs"] = np.exp(-rows["lambda_against"])
    gc = -_floor_div_mean(rows["lambda_against"].to_numpy(), 2) * rows["p_start"]
    rows["pts_conceded"] = np.where(rows["position"].isin(["GKP", "DEF"]), gc, 0.0)
    rows["saves90"] = [3.5, 0, 0, 0, 0]
    rows["pts_saves"] = _floor_div_mean(rows["saves90"].to_numpy(), 3) * rows["p_start"]
    rows["e_yellow"] = [0.02, 0.15, 0.12, 0.12, 0.1]
    rows["pts_cards"] = -rows["e_yellow"]
    return rows


def test_joint_simulation_keeps_each_players_mean(rules):
    from fpl.models.xpts import simulate_joint
    rows = _match(rules)
    ind = simulate(rows, rules, n=80_000).mean(axis=0)
    joint = simulate_joint(rows, rules, n=80_000).mean(axis=0)
    assert np.allclose(ind, joint, atol=0.08), (ind, joint)


def test_joint_simulation_correlates_players_in_the_same_match(rules):
    from fpl.models.xpts import simulate_joint
    rows = _match(rules)
    c = np.corrcoef(simulate_joint(rows, rules, n=40_000).T)
    ci = np.corrcoef(simulate(rows, rules, n=40_000).T)
    assert c[1, 4] < -0.05 and c[0, 4] < -0.05    # home DEF / GKP v away FWD: a hedge
    assert c[0, 1] > 0.2                          # home GKP + DEF: a stack
    assert c[2, 3] < 0                            # opposing midfielders
    assert abs(ci[1, 4]) < 0.02 and abs(ci[0, 1]) < 0.02  # independent draws: none


COLS = ["goals", "assists", "cs_def", "saves3", "dc_hit", "pos_GKP", "goals_GKP", "pos_DEF",
        "goals_DEF", "pos_MID", "goals_MID"]


def _bonus_model():
    """Hand-built: goals and clean sheets earn bonus, as in real BPS."""
    from fpl.models.xpts import BonusDraw
    coef = np.zeros((4, len(COLS)))
    w = {1: {"assists": 1.0, "cs_def": 1.0, "saves3": 0.8, "dc_hit": 0.8},
         2: {"goals": 1.5, "assists": 1.0, "cs_def": 1.0},
         3: {"goals": 2.5, "cs_def": 1.5, "goals_DEF": 0.5}}
    for c, d in w.items():
        for k, v in d.items():
            coef[c, COLS.index(k)] = v
    return BonusDraw(np.array([0, 1, 2, 3]), coef, np.array([0.0, -3.2, -3.5, -3.5]), COLS)


def test_bonus_draw_follows_events():
    m = _bonus_model()
    rng = np.random.default_rng(0)
    base = {c: np.zeros(50_000) for c in COLS}
    blank = m.sample(base, rng)
    scored = m.sample(base | {"goals": np.ones(50_000)}, rng)
    assert set(np.unique(blank)) <= {0, 1, 2, 3}
    assert scored.mean() > blank.mean() + 0.3 and (scored == 3).mean() > (blank == 3).mean()


def test_drawn_bonus_saves_and_cards_keep_means_and_add_spread(rules):
    from fpl.models.xpts import simulate_joint
    rows = _match(rules)
    flat = rows.drop(columns=["saves90", "e_yellow"])
    for sim in (simulate, simulate_joint):
        old = sim(flat, rules, n=60_000)
        new = sim(rows, rules, n=60_000, bonus=_bonus_model())
        assert np.allclose(old.mean(axis=0), new.mean(axis=0), atol=0.1), sim.__name__
        assert (new.std(axis=0) > old.std(axis=0)).all(), sim.__name__  # every player wider
    # drawn bonus rides on the returns: a player's total is more skewed with it
    tot = simulate(rows, rules, n=60_000, bonus=_bonus_model())[:, 4]
    assert np.percentile(tot, 99) > np.percentile(simulate(flat, rules, n=60_000)[:, 4], 99)


def test_fit_bonus_draw_learns_goals_earn_bonus():
    from fpl.models.xpts import fit_bonus_draw
    rng = np.random.default_rng(3)
    n = 3000
    goals = rng.poisson(0.2, n)
    bonus = np.where(goals > 0, rng.choice([1, 2, 3], n, p=[0.2, 0.3, 0.5]),
                     rng.choice([0, 1], n, p=[0.93, 0.07]))
    train = pd.DataFrame({"starts": 1, "bonus": bonus, "goals_scored": goals,
                          "assists": rng.poisson(0.15, n), "clean_sheets": rng.integers(0, 2, n),
                          "saves": 0, "cbit": rng.poisson(6, n), "cbirt": rng.poisson(7, n),
                          "position": rng.choice(["DEF", "MID", "FWD"], n)})
    m = fit_bonus_draw(train)
    assert list(m.classes) == [0, 1, 2, 3]
    assert m.coef[3, m.cols.index("goals")] > m.coef[0, m.cols.index("goals")]
    assert fit_bonus_draw(train.assign(bonus=0)) is None


def test_xrate_baseline_uses_rates_minutes_and_position_remainder(rules):
    from fpl.backtest.xpts import xrate_baseline
    train = pd.DataFrame({"position": ["MID", "MID", "DEF"], "minutes": [90, 0, 90],
                          "goals_scored": [1, 0, 0], "assists": [0, 0, 0],
                          "total_points": [8, 0, 7]})
    # MID remainder per appearance: 8 - 2 (app) - 5 (goal) = 1; DEF: 7 - 2 = 5
    test = pd.DataFrame({"position": ["MID", "DEF", "MID"],
                         "prior_appear_rate": [1.0, 1.0, 0.0], "prior_60_rate": [1.0, 0.5, 0.0],
                         "minutes_last3": [90.0, 90.0, 0.0], "prior_xg90": [0.4, 0.0, None],
                         "prior_xa90": [0.2, 0.1, None]})
    got = xrate_baseline(train, test, rules)
    assert np.allclose(got, [2 + 5 * 0.4 + 3 * 0.2 + 1, 2 * 0.5 + 0.5 + 3 * 0.1 + 5, 0.0])

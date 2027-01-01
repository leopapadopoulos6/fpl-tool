"""Build every dashboard dataset from one engine run (and gate it on the backtests).

Output rules (CLAUDE.md): decisions first with the expected-points delta vs rolling;
template moves flagged rather than celebrated; differentials and divergence from top-10k
effective ownership flagged; assumptions and confidence attached; affordability is always
selling prices + bank (the optimizer enforces it; the players table marks it).
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from fpl import prefs
from fpl.api.models import Bootstrap, Fixture
from fpl.backtest import minutes as bt_min
from fpl.backtest import team_risk as bt_risk
from fpl.backtest import team_strength as bt_team
from fpl.backtest import xpts as bt_xpts
from fpl.chips import holding
from fpl.chips.joint import CHIP_DECAY, CHIP_LABEL, SEARCHED, plan_joint
from fpl.data import minutes_data
from fpl.data.features import build_player_features, minutes_context
from fpl.data.priors import team_prior
from fpl.engine import (
    CAPTAIN_HURDLE,
    HIT_HURDLE,
    EngineResult,
    apply_captain_hurdle,
    risk_note,
    run,
    team_risk,
)
from fpl.models.team_strength import TeamStrengthParams
from fpl.optimize.milp import OptInput, OptSettings, candidate_pool, solve
from fpl.pipeline import MODEL_VERSION, MODEL_VERSION_MINUTES_V1, forecast, xpts_matrix
from fpl.report import ledger
from fpl.rules import GameRules
from fpl.state import ManagerState
from fpl.ui.dashboard import NEXT_FIXTURES, card_fields

TEMPLATE_EO = 50.0      # top-10k EO at or above this: a template pick
DIFFERENTIAL_EO = 10.0  # below this: a differential
TIE_SHARE = 0.8         # the recommendation must beat an option in this share of bootstrap
                        # re-runs, or the two are a tie ("your call")
TIE_XPTS = 0.5          # fallback band (Δ vs roll) when no re-runs were made; also the floor
                        # for Wildcard alternatives, which are not re-scored
FINAL_RUN_HOURS = 3     # the pre-deadline refresh runs this long before the deadline
CHIP_TIMING_NOTE = ("not backtested: chip and Wildcard weeks are the model's view, "
                    "not a validated call")


@dataclass
class Gate:
    passed: bool
    reasons: list[str]
    risk_ok: bool = False  # shared-score team ranges beat independent ones (tie-break note)


def model_health(features: pd.DataFrame, tm: pd.DataFrame, rules: GameRules,
                 prior: dict, minutes_data=None) -> tuple[list[dict], list[dict], Gate]:
    """``minutes_data``: backtest the v2 minutes model (``features`` must then come from
    ``minutes_context``); without it, v1."""
    v2 = minutes_data is not None
    extra = minutes_data.extra if v2 else None
    rounds = sorted(features["round"].unique())
    test = [g for g in rounds if g >= 4]
    rows, calib = [], []
    bonus_models: dict = {}
    xp = bt_xpts.predictions(features, tm, rules, test, prior, models=bonus_models,
                             minutes_extra=extra, minutes_v2=v2)
    s = bt_xpts.score(xp).set_index("predictor")
    best_base_mae = min(s.loc["ppm", "mae"], s.loc["last3", "mae"])
    best_base_rho = max(s.loc["ppm", "spearman"], s.loc["last3", "spearman"])
    reasons = []
    if s.loc["model", "mae"] >= best_base_mae:
        reasons.append("xPts MAE not better than baselines")
    if s.loc["model", "spearman"] <= best_base_rho:
        reasons.append("xPts rank correlation not better than baselines")
    rows += [
        _h("xPts", "Average error (points)", s.loc["model", "mae"], best_base_mae, True),
        _h("xPts", "Rank correlation", s.loc["model", "spearman"], best_base_rho, False),
        _h("xPts", "Actual points of top 20 picks", s.loc["model", "top20_actual"],
           max(s.loc["ppm", "top20_actual"], s.loc["last3", "top20_actual"]), False),
    ]
    if "xrate" in s.index:  # report only: a stronger baseline from raw xG/xA rates
        rows += [
            _h("xPts", "Average error vs xG/xA-rate baseline (points)", s.loc["model", "mae"],
               s.loc["xrate", "mae"], True),
            _h("xPts", "Rank correlation vs xG/xA-rate baseline", s.loc["model", "spearman"],
               s.loc["xrate", "spearman"], False),
        ]
    dc = bt_xpts.defcon_check(xp)
    rows.append(_h("DefCon", "Probability error (Brier)", dc["brier"], dc["base_brier"], True))
    for r in bt_xpts.calibration(xp).itertuples():
        calib.append({"model": "xPts", "predicted": round(r.predicted, 2),
                      "actual": round(r.actual, 2), "n": int(r.n)})
    mp = bt_min.predictions(features, test, extra=extra, v2=v2)
    ms = bt_min.score(mp).set_index("predictor")
    base = min(ms.loc["prev", "start_brier"], ms.loc["rate3", "start_brier"])
    if ms.loc["model", "start_brier"] >= base:
        reasons.append("P(start) not better than baselines")
    rows.append(_h("Minutes", "Start probability error (Brier)", ms.loc["model", "start_brier"],
                   base, True))
    if v2:
        rows.append(_h("Minutes", "Start probability error vs v1 model (Brier)",
                       ms.loc["model", "start_brier"], ms.loc["model_v1", "start_brier"], True))
    for r in bt_min.reliability(mp).itertuples():
        calib.append({"model": "Start probability", "predicted": round(r.predicted, 3),
                      "actual": round(r.actual, 3), "n": int(r.n)})
    late = [g for g in rounds if g >= max(rounds) - 2]
    tp = bt_team.predictions(tm, TeamStrengthParams(ridge=100.0), late, prior)
    ts = bt_team.score(tp).set_index("predictor")
    rows.append(_h("Team strength", "Clean-sheet probability error (Brier)",
                   ts.loc["model", "cs_brier"], ts.loc["naive", "cs_brier"], True))
    rows.append(_h("Team strength", "Goals prediction loss", ts.loc["model", "goal_nll"],
                   ts.loc["naive", "goal_nll"], True))
    n_test = int(len(xp))
    for r in rows:
        r["sample"] = n_test if r["model"] in ("xPts", "DefCon") else (
            int(len(mp)) if r["model"] == "Minutes" else int(len(tp)))
        r["test_rounds"] = f"GW{min(test)}–{max(test)}" if r["model"] != "Team strength" \
            else f"GW{min(late)}–{max(late)}"
    risk = bt_risk.coverage(xp, rules, models=bonus_models)
    rows += team_range_rows(risk)
    rows.append(chip_timing_row())
    return rows, calib, Gate(not reasons, reasons, risk_ok=risk["joint_better"])


def chip_timing_row() -> dict:
    """Chip timing has no backtest yet. Listed so the gap is visible; it does not gate."""
    return {"model": "Chip timing",
            "metric": "Wildcard, Bench Boost and Triple Captain weeks vs simple rules",
            "value": None, "baseline": None, "verdict": "Not backtested", "sample": 0,
            "test_rounds": "none"}


def advice_status(deadline: datetime | None, final: bool) -> dict:
    """Final only when the run says so (``dashboard-data --final``, passed by the scheduled
    pre-deadline refresh); every other run is provisional. The page compares the time with
    ``final_run_utc`` itself, so a final run that never published shows as missing."""
    z = lambda d: d.isoformat().replace("+00:00", "Z")  # noqa: E731
    return {"advice_status": "final" if final else "provisional",
            "run_kind": "pre-deadline" if final else "daily or manual",
            "final_run_utc": z(deadline - timedelta(hours=FINAL_RUN_HOURS)) if deadline else None,
            "deadline_utc": z(deadline) if deadline else None}


def git_commit(repo: Path | None = None) -> str | None:
    """Short commit of the code that built the datasets (None outside a git checkout)."""
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                           text=True, timeout=10, cwd=repo or Path(__file__).parent)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() or None if r.returncode == 0 else None


def team_range_rows(risk: dict) -> list[dict]:
    """Model-health rows for the team points range: one shared score per match (model)
    against independent players (baseline). Coverage is better the closer it is to 80%."""
    cj, ci = risk["coverage_joint"], risk["coverage_independent"]
    t = bt_risk.TARGET
    close = abs(abs(cj - t) - abs(ci - t)) < 0.005
    cov = {"model": "Team range", "metric": "Team totals inside the 10–90% range (target 0.8)",
           "value": round(cj, 3), "baseline": round(ci, 3),
           "verdict": "About equal" if close else (
               "Better than baseline" if abs(cj - t) < abs(ci - t) else "Worse than baseline")}
    crps = _h("Team range", "Team total forecast loss (CRPS)", risk["crps_joint"],
              risk["crps_independent"], True)
    for r in (cov, crps):
        r["sample"], r["test_rounds"] = risk["teams"], risk["rounds"]
    return [cov, crps]


def _h(model, metric, value, baseline, lower_better) -> dict:
    better = value < baseline if lower_better else value > baseline
    close = abs(value - baseline) < 0.01 * abs(baseline)
    verdict = ("About equal" if close else
               "Better than baseline" if better else "Worse than baseline")
    return {"model": model, "metric": metric, "value": round(float(value), 3),
            "baseline": round(float(baseline), 3), "verdict": verdict}


def build(b: Bootstrap, fixtures: list[Fixture], pm: pd.DataFrame, tm: pd.DataFrame,
          state: ManagerState, rules: GameRules, data_dir: Path,
          eo: pd.DataFrame | None, eo_meta: dict | None, horizon: int = 6,
          chips: bool = True, squad_rows: list[dict[str, Any]] | None = None,
          wc_runs: int | None = None, final: bool = False,
          league: Any = None) -> dict[str, list[dict[str, Any]]]:
    """``squad_rows`` (the state ``squad`` dataset) gain the model fields in place, so the
    dashboard's list and formation views read one set of rows."""
    prior = team_prior(b, data_dir)
    mdata = minutes_data.load(data_dir, int(pm["round"].max()))
    feats = build_player_features(pm, tm)
    if mdata is not None:
        feats = minutes_context(feats, mdata.flags)
    health, calib, gate = model_health(feats, tm, rules, prior, mdata)
    out: dict[str, list[dict[str, Any]]] = {"model_health": health, "calibration": calib}
    now = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    settings = OptSettings()
    deadline = next((e.deadline_time for e in b.events if e.id == state.next_gw), None)
    out["assumptions"] = [{
        "model_version": MODEL_VERSION if mdata is not None else MODEL_VERSION_MINUTES_V1,
        "horizon_gws": horizon, "decay": settings.decay,
        "bench_weight": settings.bench_weight, "ft_value_end": settings.ft_value,
        "hit_hurdle": HIT_HURDLE, "captain_hurdle": CAPTAIN_HURDLE, "chip_decay": CHIP_DECAY,
        "gate": "passed" if gate.passed else "failed: " + "; ".join(gate.reasons),
        "eo_source": (f"top {eo_meta['top_k']:,} overall, {eo_meta['sampled']} sampled, "
                      f"GW{eo_meta['gw']} picks") if eo_meta else "not sampled",
        "generated_utc": now, "next_gw": state.next_gw,
        "tie_band": TIE_XPTS, "tie_share": TIE_SHARE, "chip_timing": CHIP_TIMING_NOTE,
        "commit": git_commit(), **advice_status(deadline, final),
    }]
    if not gate.passed:
        return out

    runs = WC_RUNS if wc_runs is None else wc_runs
    chip_out = (_chips(b, fixtures, pm, tm, state, rules, prior, settings, mdata, runs)
                if chips else {})
    out["assumptions"][0]["avoided"] = ", ".join(prefs.load().get("avoid", [])) or "none"
    csum = (chip_out.get("chip_summary") or [{}])[0]
    if csum.get("hold_rule"):
        out["assumptions"][0]["chip_hold_rule"] = csum["hold_rule"]
    fixed = planned_chips(chip_out, state.next_gw)
    plan_horizon = max([horizon] + [g - state.next_gw + 1 for g in fixed])
    out["assumptions"][0].update({
        "horizon_gws": plan_horizon,
        "chips_in_plan": ", ".join(f"{CHIP_LABEL.get(c, c)} GW{g}"
                                   for g, c in sorted(fixed.items())) or "none"})
    res = run(b, fixtures, pm, tm, state, rules, data_dir, horizon=plan_horizon,
              settings=settings, chips=fixed, minutes_data=mdata)
    names = res.players["name"].to_dict()
    eo_map = eo.set_index("element")["eo_pct"].to_dict() if eo is not None else {}
    cap_note = apply_captain_hurdle(res, eo_map)
    if cap_note:
        out["assumptions"][0]["captain_note"] = cap_note
    own_map = eo.set_index("element")["owned_pct"].to_dict() if eo is not None else {}
    risk = team_risk(res.forecast, [o.plan.gws[0] for o in res.options], eo_map, rules, names)
    if not eo_map:
        for r in risk:
            r["vs_top10k"] = r["p_beat_top10k"] = None
    note = risk_note(res.options, risk, res.best) if gate.risk_ok and eo_map else None
    out["assumptions"][0]["team_range"] = (
        "one shared score per match" + ("; near-tie note on" if gate.risk_ok else
                                        "; near-tie note off (backtest not better)"))
    if note:
        out["assumptions"][0]["risk_note"] = note
    shares = None
    if runs:
        boots = [forecast(b, fixtures, pm, tm, rules, prior, horizon=plan_horizon,
                          start_gw=state.next_gw, minutes_data=mdata,
                          boot=np.random.default_rng(seed)) for seed in range(1, runs + 1)]
        shares = beat_shares(res, [xpts_matrix(f) for f in boots])
    out["assumptions"][0]["tie_rule"] = (
        f"a tie unless the recommendation beats the option in {TIE_SHARE:.0%} of {runs} "
        "re-runs on resampled match histories" if shares else
        f"a tie within {TIE_XPTS} expected points of the recommendation (no re-runs)")
    out.update(_decisions(res, names, eo_map, risk, shares))
    if league is not None:
        out.update(_league(league, res, rules, names, b, out, state.next_gw))
    ratings = fixture_ratings(res.forecast.by_fixture)
    out.update(_lineup(res, names, eo_map, own_map, b, fixtures, ratings))
    out["option_lineups"] = _option_lineups(res, names, eo_map, own_map, b, fixtures, ratings)
    out["plan"] = _plan(res, names)
    out["players"] = _players(res, state, eo_map, b, horizon)
    out["fixtures_strength"] = _fixtures(res, b, ratings)
    if squad_rows is not None:
        model = squad_model(res, state, eo_map, names, ratings)
        for row in squad_rows:
            row.update(model.get(row["element"], {}))
    joint = chip_out.pop("_joint", None)
    out.update(chip_out)
    if joint is not None:
        out.update(_wildcard(joint, state, eo_map, own_map, b, fixtures,
                             out.get("chip_plan", []))
                   or {"wildcard_squad": [], "wildcard_plan": [], "wildcard_summary": [],
                       "wildcard_alternatives": []})
        if wildcard_decision(out):
            from fpl.engine import captaincy

            wc = [r for r in out["wildcard_squad"] if not r["role"].startswith("Bench")]
            cap = captaincy(joint.forecast, [r["element"] for r in wc], rules)
            role = {r["element"]: r["role"] for r in wc}
            jn = joint.players["name"].to_dict()
            out["captaincy"] = [{
                "element": int(r.element), "player": jn.get(r.element, str(r.element)),
                "mean": round(r.mean, 2), "p10": round(r.p10, 1), "p90": round(r.p90, 1),
                "p_haul": round(r.p_haul, 3), "p_blank": round(r.p_blank, 3),
                "eo_top10k": round(eo_map.get(int(r.element), 0.0), 1),
                "chosen": {"Captain": "Captain", "Vice-captain": "Vice"}.get(
                    role.get(int(r.element)), "")} for r in cap.head(6).itertuples()]
            wc_role = {r["element"]: r["role"] for r in out["wildcard_squad"]}
            for row in squad_rows or []:
                row["rec_role"] = wc_role.get(row["element"], "Sell")
                row["rec_swap"] = ""
            out["assumptions"][0]["wildcard_decision"] = (
                "the chip plan plays the Wildcard this gameweek, so it is the recommendation; "
                "the transfer options show the best without it")
    now = [{"chip": r["chip"], "gw": r["best_gw"], "gain": r["gain"]}
           for r in out.get("chip_plan", []) if r.get("now") == "Yes"]
    ledger.save(ledger.make_entry(res, eo_map, names, chips_now=now,
                                  wildcard=ledger_wildcard(out, state.next_gw)),
                data_dir / "ledger")
    return out


def _league(league, res, rules, names, b, out: dict, gw: int) -> dict:
    """Mini-league datasets; a failure here is reported, never fatal to the run."""
    from fpl.report.league import league_datasets

    short = {t.id: t.short_name for t in b.teams}
    teams = {e.id: short[e.team] for e in b.elements}
    a = out["assumptions"][0]
    try:
        data = league_datasets(league, res, rules, names, teams, out["decision"], gw)
    except Exception as exc:  # noqa: BLE001 - the advice must still be written
        a["league"] = f"failed: {type(exc).__name__}: {exc}"
        return {}
    sm = data["league_summary"][0]
    a["league"] = (f"{sm['league']} ({sm['league_id']}): rank {sm['rank']} of "
                   f"{sm['managers']}, P(top 4) {sm['p_top4']:.0%}, P(win) {sm['p_win']:.0%}")
    a["league_rule"] = ("among tied options, the one with the best P(top 4) if it gains "
                        "≥ 0.5 points of percentage; not backtested")
    return data


def wildcard_decision(out: dict) -> bool:
    """One decision, never two: when the chip plan says play the Wildcard this gameweek,
    a "Play the Wildcard" row (option 0) heads ``decision`` as the recommendation, the
    transfer option that was recommended is marked the best without it, and ``lineup`` and
    ``option_lineups`` carry the Wildcard team. Its gain is the chip plan's (expected points
    over not playing it, undiscounted, to the plan's end), not the transfer options' Δ:
    ``delta_basis`` says so. Returns whether it applied."""
    sm = (out.get("wildcard_summary") or [{}])[0]
    rows = out.get("wildcard_squad") or []
    if sm.get("now") != "Yes" or not rows or not out.get("decision"):
        return False
    for r in out["decision"]:
        r.setdefault("delta_basis", "transfers")
        if r["recommended"] == "Yes":
            r["recommended"] = ""
            r["flags"] = " · ".join(x for x in ("Best without the Wildcard", r["flags"]) if x)
    nxt = (f"; {sm['cost_of_next_best']} more than in GW{sm['next_best_gw']}, its next-best "
           "week" if sm.get("next_best_gw") else "")
    out["decision"].insert(0, {
        "option": 0, "label": "Play the Wildcard", "transfers_in": sm.get("bought") or "None",
        "transfers_out": sm.get("sold") or "None", "hits": 0,
        "delta_vs_roll": sm.get("gain"), "delta_basis": "wildcard",
        "next_gw_xpts": sm.get("wc_gw_xpts"), "horizon_xpts": None, "recommended": "Yes",
        "flags": f"Chip plan: {sm.get('gain')} expected points over not playing it{nxt}. "
                 "Chip timing is not backtested.",
        "tie": "", "beat_share": None})
    lineup = [{k: v for k, v in r.items()
               if k not in ("kept", "price_m", "wc_gw", "next6_xpts", "pick_rate", "stability")}
              for r in rows]
    out["lineup"] = lineup
    out["option_lineups"] = (
        [{"option": 0, "option_label": "Play the Wildcard", "recommended": "Yes", **r}
         for r in lineup]
        + [{**r, "recommended": ""} for r in out.get("option_lineups", [])])
    return True


def ledger_wildcard(out: dict, gw: int) -> dict | None:
    """The engine's Wildcard team when the plan says play it this gameweek, for the review."""
    sm = (out.get("wildcard_summary") or [{}])[0]
    rows = out.get("wildcard_squad") or []
    if sm.get("now") != "Yes" or not rows:
        return None
    bench = sorted((r for r in rows if r["role"].startswith("Bench")),
                   key=lambda r: int(r["role"].split()[-1]))
    return {"gw": gw, "squad": [int(r["element"]) for r in rows],
            "lineup": [int(r["element"]) for r in rows if not r["role"].startswith("Bench")],
            "bench": [int(r["element"]) for r in bench],
            "captain": next(int(r["element"]) for r in rows if r["role"] == "Captain"),
            "vice": next(int(r["element"]) for r in rows if r["role"] == "Vice-captain")}


def _fmt(ids, names) -> str:
    return ", ".join(names[i] for i in ids) if ids else ""


def plan_score(plan, xp: pd.DataFrame, decay: float) -> float:
    """A fixed plan's discounted line-up points under the xPts matrix ``xp`` (element x GW):
    starters, the captain's extra share (two with Triple Captain) and, with Bench Boost, the
    bench. Hits, bench weights and banked free transfers are left out: they do not depend
    on the forecast, so they cancel when two plans are compared across re-runs."""
    tot = 0.0
    for k, g in enumerate(plan.gws):
        col = (xp[g.gw] if g.gw in xp.columns else pd.Series(dtype=float)).to_dict()
        pts = (sum(col.get(e, 0.0) for e in g.lineup)
               + (2 if g.chip == "3xc" else 1) * col.get(g.captain, 0.0))
        if g.chip == "bboost":
            pts += sum(col.get(e, 0.0) for e in g.bench)
        tot += decay ** k * pts
    return tot


def beat_shares(res: EngineResult, boot_xp: list[pd.DataFrame]) -> list[float | None]:
    """For each option, the share of re-runs in which the recommendation beats it. Each run
    keeps the plans fixed and re-scores them on that run's forecast: the run's Δ is the
    optimizer's Δ plus how much the re-run moves the two plans apart. None for the
    recommendation itself."""
    d = res.settings.decay
    base = xpts_matrix(res.forecast)
    rec = res.best
    rec_delta = next(o.delta_vs_roll for o in res.options if o.plan is rec)
    out: list[float | None] = []
    for o in res.options:
        if o.plan is rec:
            out.append(None)
            continue
        gap = rec_delta - o.delta_vs_roll
        point = plan_score(rec, base, d) - plan_score(o.plan, base, d)
        wins = [gap + (plan_score(rec, xp, d) - plan_score(o.plan, xp, d)) - point > 0
                for xp in boot_xp]
        out.append(sum(wins) / len(wins) if wins else None)
    return out


def _decisions(res: EngineResult, names: dict, eo: dict,
               risk: list[dict] | None = None,
               shares: list[float | None] | None = None) -> dict:
    rows = []
    for i, o in enumerate(res.options):
        ins, outs = o.transfers_in, o.transfers_out
        tmpl_in = [names[p] for p in ins if eo.get(p, 0) >= TEMPLATE_EO]
        diff_in = [names[p] for p in ins if eo.get(p, 0) < DIFFERENTIAL_EO]
        sell_tmpl = [names[p] for p in outs if eo.get(p, 0) >= TEMPLATE_EO]
        flags = []
        if diff_in:
            flags.append("Differential in: " + ", ".join(diff_in))
        if sell_tmpl:
            flags.append("Selling a top-10k template player: " + ", ".join(sell_tmpl))
        if tmpl_in:
            flags.append("Template move (top-10k EO ≥ 50%): " + ", ".join(tmpl_in))
        rows.append({
            "option": i + 1, "label": o.label,
            "transfers_in": _fmt(ins, names) or "None",
            "transfers_out": _fmt(outs, names) or "None",
            "hits": o.hits, "delta_vs_roll": round(o.delta_vs_roll, 2),
            "next_gw_xpts": round(o.plan.gws[0].xpts - 4 * o.hits, 2),
            "horizon_xpts": round(o.plan.total_xpts, 1),
            "recommended": "Yes" if o.plan is res.best else "",
            "flags": " · ".join(flags), "tie": "",
            "beat_share": None if not shares or shares[i] is None else round(shares[i], 2),
        })
        if risk:
            k = risk[i]
            rows[-1].update({
                "p10": round(k["p10"], 1), "p90": round(k["p90"], 1),
                "p10_independent": round(k["p10_independent"], 1),
                "p90_independent": round(k["p90_independent"], 1),
                "vs_top10k": None if k["vs_top10k"] is None else round(k["vs_top10k"], 2),
                "p_beat_top10k": (None if k["p_beat_top10k"] is None
                                  else round(k["p_beat_top10k"], 3)),
                "pairings": k["pairings"],
            })
    mark_ties(rows)
    return {"decision": rows}


def mark_ties(rows: list[dict]) -> None:
    """An option is a tie with the recommendation when the recommendation beats it in fewer
    than TIE_SHARE of the bootstrap re-runs (``beat_share``); without re-runs, when its Δ vs
    roll is within TIE_XPTS. The model can't separate ties, so the choice is the
    manager's. Marks ``tie`` and leads ``flags``."""
    rec = next((r for r in rows if r["recommended"] == "Yes"), None)
    if rec is None:
        return

    def is_tie(r: dict) -> bool:
        if r.get("beat_share") is not None:
            return r["beat_share"] < TIE_SHARE
        return abs(r["delta_vs_roll"] - rec["delta_vs_roll"]) <= TIE_XPTS

    ties = [r for r in rows if r is not rec and is_tie(r)]
    for r in ties:
        r["tie"] = "Yes"
        why = (f"recommendation ahead in {r['beat_share']:.0%} of re-runs"
               if r.get("beat_share") is not None else f"within {TIE_XPTS}")
        r["flags"] = " · ".join(x for x in (f"Tie ({why})", r["flags"]) if x)
    if ties:
        rec["tie"] = "Yes"
        rec["flags"] = " · ".join(x for x in (f"Near-tie with {len(ties)} other option"
                                              f"{'s' if len(ties) > 1 else ''}",
                                              rec["flags"]) if x)


def fixture_ratings(by_fixture: pd.DataFrame) -> pd.DataFrame:
    """Our own fixture difficulty, 1 (easiest) to 5 (hardest), for each team fixture in the
    horizon: quintiles of team expected goals for (``attack_rating``, for MID/FWD) and of
    clean-sheet chance (``defence_rating``, for GKP/DEF) across every team fixture."""
    fx = by_fixture.drop_duplicates(["team", "fixture"])[
        ["team", "fixture", "event", "opponent_team", "was_home", "lambda_for", "p_cs"]].copy()
    for col, out in (("lambda_for", "attack_rating"), ("p_cs", "defence_rating")):
        pct = fx[col].rank(pct=True, method="average")
        fx[out] = ((1 - pct) * 5).apply(lambda v: int(min(5, max(1, -(-v // 1)))))
    return fx.reset_index(drop=True)


def _rating_for(position: str) -> str:
    return "defence_rating" if position in ("GKP", "DEF") else "attack_rating"


def _diffs(ratings: pd.DataFrame, team: int, gw: int, position: str) -> str:
    r = ratings[(ratings["team"] == team) & (ratings["event"] == gw)].sort_values("fixture")
    return "+".join(str(v) for v in r[_rating_for(position)])


def _gw_roles(g) -> dict[int, str]:
    roles = {p: ("Captain" if p == g.captain else "Vice-captain" if p == g.vice else "Starting")
             for p in g.lineup}
    roles.update({p: f"Bench {i + 1}" for i, p in enumerate(g.bench)})
    return roles


def _sale_pairs(g, pos: dict[int, str]) -> dict[int, int]:
    """Pair each sale with the purchase of the same position (squad shape forces that)."""
    buys = list(g.buys)
    pairs = {}
    for s in g.sells:
        b = next((x for x in buys if pos.get(x) == pos.get(s)), None)
        if b is not None:
            buys.remove(b)
            pairs[s] = b
    return pairs


def squad_model(res: EngineResult, state: ManagerState, eo: dict, names: dict,
                ratings: pd.DataFrame) -> dict[int, dict[str, Any]]:
    """Model fields per owned player: next-GW xPts, start chance, top-10k EO, our fixture
    ratings (next GW and the next five, aligned with ``next_fixtures``) and the engine's role
    (``rec_role``: Captain / Vice-captain / Starting / Bench n / Sell)."""
    g = res.best.gws[0]
    fc = res.forecast.by_gw[res.forecast.by_gw["event"] == g.gw].set_index("element")
    pos = res.players["position"].to_dict()
    team = res.players["team"].to_dict()
    roles, pairs = _gw_roles(g), _sale_pairs(g, pos)
    span = range(state.next_gw, min(state.next_gw + NEXT_FIXTURES, 39))
    out = {}
    for p in state.squad:
        e = p.element
        diffs = [_diffs(ratings, team[e], gw, pos[e]) for gw in span]
        out[e] = {
            "xpts_next": round(float(fc.at[e, "xpts"]), 2) if e in fc.index else 0.0,
            "p_start": round(float(fc.at[e, "p_start"]), 2) if e in fc.index else 0.0,
            "eo_top10k": round(eo.get(e, 0.0), 1),
            "next_diff": diffs[0] if diffs else "",
            "next5_diff": " · ".join(d or "—" for d in diffs),
            "rec_role": roles.get(e, "Sell"),
            "rec_swap": names[pairs[e]] if e in pairs else "",
        }
    return out


def _xi_rows(g, res: EngineResult, names: dict, eo: dict, own: dict, b: Bootstrap,
             fixtures: list[Fixture], ratings: pd.DataFrame) -> list[dict]:
    """The 15 rows (XI in pick order, then the bench in auto-sub order) of one plan's first
    gameweek, with the fields a dashboard player card reads."""
    fc = res.forecast.by_gw[res.forecast.by_gw["event"] == g.gw].set_index("element")
    pos = res.players["position"].to_dict()
    team = res.players["team"].to_dict()
    els = b.elements_by_id()
    roles, pairs = _gw_roles(g), _sale_pairs(g, pos)
    replaces = {v: k for k, v in pairs.items()}
    rows = []
    for p in g.lineup + g.bench:
        role = roles[p]
        rows.append({"element": p, "player": names[p], "pos": pos[p], "role": role,
                     "xpts": round(float(fc.at[p, "xpts"]), 2) if p in fc.index else 0.0,
                     "p_start": round(float(fc.at[p, "p_start"]), 2) if p in fc.index else 0.0,
                     "eo_top10k": round(eo.get(p, 0.0), 1),
                     "owned_top10k": round(own.get(p, 0.0), 1),
                     **card_fields(els[p], b, fixtures, g.gw),
                     "next_diff": _diffs(ratings, team[p], g.gw, pos[p]),
                     "armband": role if role in ("Captain", "Vice-captain") else "",
                     "is_new": "Yes" if p in g.buys else "",
                     "replaces": names[replaces[p]] if p in replaces else ""})
    return rows


def _option_lineups(res: EngineResult, names: dict, eo: dict, own: dict, b: Bootstrap,
                    fixtures: list[Fixture], ratings: pd.DataFrame) -> list[dict]:
    """Every transfer option's own line-up for the coming gameweek; ``option`` matches the
    ``decision`` rows (1-based, in ``res.options`` order)."""
    rows = []
    for i, o in enumerate(res.options):
        for r in _xi_rows(o.plan.gws[0], res, names, eo, own, b, fixtures, ratings):
            rows.append({"option": i + 1, "option_label": o.label,
                         "recommended": "Yes" if o.plan is res.best else "", **r})
    return rows


def _lineup(res: EngineResult, names: dict, eo: dict, own: dict, b: Bootstrap,
            fixtures: list[Fixture], ratings: pd.DataFrame) -> dict:
    g = res.best.gws[0]
    rows = _xi_rows(g, res, names, eo, own, b, fixtures, ratings)
    cap = res.captaincy.copy()
    caps = []
    for r in cap.head(6).itertuples():
        caps.append({"element": int(r.element), "player": names[r.element],
                     "mean": round(r.mean, 2), "p10": round(r.p10, 1), "p90": round(r.p90, 1),
                     "p_haul": round(r.p_haul, 3), "p_blank": round(r.p_blank, 3),
                     "eo_top10k": round(eo.get(int(r.element), 0.0), 1),
                     "chosen": "Captain" if r.element == g.captain else (
                         "Vice" if r.element == g.vice else "")})
    return {"lineup": rows, "captaincy": caps}


def _plan(res: EngineResult, names: dict) -> list[dict]:
    return [{"gw": g.gw, "free_transfers": g.free_transfers,
             "transfers_in": _fmt(g.buys, names) or "Roll",
             "transfers_out": _fmt(g.sells, names), "hits": g.hits,
             "captain": names[g.captain], "xpts": round(g.xpts - 4 * g.hits, 1),
             "bank_m": round(g.bank_after / 10, 1)} for g in res.best.gws]


def _players(res: EngineResult, state: ManagerState, eo: dict, b: Bootstrap,
             horizon: int = 6) -> list[dict]:
    gws = res.gws[:horizon]  # the dashboard shows the next `horizon` GWs ("Next 6")
    xp = xpts_matrix(res.forecast)[gws]
    pl = res.players
    short = {t.id: t.short_name for t in b.teams}
    max_sell = {ps: max((p.selling_price for p in state.squad if p.position == ps), default=0)
                for ps in ("GKP", "DEF", "MID", "FWD")}
    first = res.forecast.by_gw[res.forecast.by_gw["event"] == gws[0]].set_index("element")
    tot = xp.sum(axis=1)
    keep = set(pl.index[pl["owned"]])
    for ps in ("GKP", "DEF", "MID", "FWD"):
        idx = pl.index[(pl["position"] == ps) & pl["available"]]
        keep |= set(tot.reindex(idx).sort_values(ascending=False).head(15).index)
    rows = []
    for p in sorted(keep, key=lambda p: -tot.get(p, 0)):
        r = pl.loc[p]
        affordable = bool(r["owned"]) or r["now_cost"] <= state.bank + max_sell[r["position"]]
        row = {"element": int(p), "player": r["name"], "team": short[r["team"]],
               "pos": r["position"], "price_m": round(r["now_cost"] / 10, 1),
               "owned": "Yes" if r["owned"] else "", "affordable": "Yes" if affordable else "No",
               "p_start": round(float(first.at[p, "p_start"]), 2) if p in first.index else 0.0,
               "eo_top10k": round(eo.get(p, 0.0), 1),
               "xpts_total": round(float(tot.get(p, 0)), 1)}
        for i, g in enumerate(gws):
            row[f"gw{i + 1}"] = round(float(xp.at[p, g]), 2) if p in xp.index else 0.0
        rows.append(row)
    return rows


def _fixtures(res: EngineResult, b: Bootstrap, ratings: pd.DataFrame) -> list[dict]:
    fx = res.forecast.by_fixture.drop_duplicates(["team", "fixture"]).merge(
        ratings[["team", "fixture", "attack_rating", "defence_rating"]], on=["team", "fixture"])
    short = {t.id: t.short_name for t in b.teams}
    return [{"team": short[r.team], "gw": int(r.event),
             "opponent": f"{short[r.opponent_team]} ({'H' if r.was_home else 'A'})",
             "xg_for": round(r.lambda_for, 2), "xg_against": round(r.lambda_against, 2),
             "p_clean_sheet": round(r.p_cs, 3), "attack_rating": int(r.attack_rating),
             "defence_rating": int(r.defence_rating)}
            for r in fx.sort_values(["team", "event", "fixture"]).itertuples()]


WC_TAG = {"wildcard": "Wildcard", "bboost": "Bench Boost", "3xc": "Triple Captain",
          "freehit": "Free Hit"}


def _wildcard(joint, state: ManagerState, eo: dict, own: dict, b: Bootstrap,
              fixtures: list[Fixture], chip_plan: list[dict]) -> dict[str, list[dict]]:
    """The joint chip plan's Wildcard, made visible: the Wildcard week's 15 (XI in pick
    order, then the bench in auto-sub order, with the player-card fields), the plan from
    that week on, and a one-row summary. Empty when the plan has no Wildcard or holds it."""
    res = joint.result
    wc_gw = res.assignment.get("wildcard")
    held = any(r["chip"] == "Wildcard" and r.get("hold") == "Yes" for r in chip_plan)
    if wc_gw is None or held:
        return {}
    plan, fc, players = res.best, joint.forecast, joint.players
    names = players["name"].to_dict()
    gi = next(i for i, g in enumerate(plan.gws) if g.gw == wc_gw)
    g = plan.gws[gi]
    before = {p.element for p in state.squad}  # squad going into the Wildcard week
    for x in plan.gws[:gi]:
        before = (before - set(x.sells)) | set(x.buys)
    squad = g.lineup + g.bench
    ctx = SimpleNamespace(forecast=fc, players=players)
    ratings = fixture_ratings(fc.by_fixture)
    xp = xpts_matrix(fc)
    span = [c for c in xp.columns if wc_gw <= c < wc_gw + 6]
    stab = getattr(joint, "stability", None)
    runs = len(stab["picks"]) if stab else 0

    def rate(e):
        return round(sum(e in p for p in stab["picks"]) / runs, 2) if runs else None

    rows = []
    for r in _xi_rows(g, ctx, names, eo, own, b, fixtures, ratings):
        e = r["element"]
        pr = rate(e)
        r["pick_rate"] = pr
        r["stability"] = ("" if pr is None else "Core" if pr >= 0.8
                          else "Likely" if pr >= 0.5 else "Toss-up")
        kept = e in before
        price = players.at[e, "sell_price"] if kept else players.at[e, "now_cost"]
        r.update({"kept": "Kept" if kept else "New", "is_new": "" if kept else "Yes",
                  "replaces": "", "price_m": round(price / 10, 1), "wc_gw": wc_gw,
                  "next6_xpts": round(float(xp.loc[e, span].sum()), 1) if e in xp.index
                  else 0.0})
        rows.append(r)
    plan_rows = []
    for x in plan.gws[gi:]:
        wc = x.chip == "wildcard"
        plan_rows.append({
            "gw": x.gw, "chip": WC_TAG.get(x.chip, "") if x.chip else "",
            "transfers_in": ("Wildcard: " + str(len(x.buys)) + " in") if wc
            else (_fmt(x.buys, names) or "Roll"),
            "transfers_out": "" if wc else _fmt(x.sells, names), "hits": x.hits,
            "captain": names[x.captain], "vice": names[x.vice],
            "xpts": round(x.xpts - 4 * x.hits, 1), "bank_m": round(x.bank_after / 10, 1),
            "bench": _fmt(x.bench, names) if x.chip == "bboost" else ""})
    cp = next((r for r in chip_plan if r["chip"] == "Wildcard"), {})
    sold = sorted(before - set(squad), key=lambda e: names[e])
    others = {c: gw for c, gw in res.assignment.items() if c != "wildcard"}
    summary = [{
        "wc_gw": wc_gw, "now": "Yes" if wc_gw == fc.gws[0] else "",
        "gain": cp.get("gain"), "next_best_gw": cp.get("next_best_gw"),
        "cost_of_next_best": cp.get("cost_of_next_best"),
        "squad_cost_m": round(sum(r["price_m"] for r in rows), 1),
        "bank_after_m": round(g.bank_after / 10, 1),
        "sold": _fmt(sold, names), "bought": _fmt([e for e in squad if e not in before], names),
        "kept": _fmt([e for e in squad if e in before], names),
        "captain": names[g.captain], "vice": names[g.vice], "wc_gw_xpts": round(g.xpts, 1),
        "tc_gw": others.get("3xc"), "bb_gw": others.get("bboost"),
        "gap": round(plan.gap, 4), "gap_pts": round(plan.gap * abs(plan.objective), 2),
        "runs": runs,
        "beats_later": (f"{sum(stab['beats'])} of {len(stab['beats'])}"
                        if stab and stab["beats"] else None),
        "later_gw": stab["later_gw"] if stab else None,
        "core": _fmt([e for e in squad if (rate(e) or 0) >= 0.8], names) if runs else "",
        "tossups": _fmt([e for e in squad if runs and rate(e) < 0.5], names) if runs else "",
    }]
    alts = []
    band = max(TIE_XPTS, summary[0]["gap_pts"])
    ranked = sorted(stab["alternatives"], key=lambda a: a["cost"]) if stab else []
    for i, a in enumerate(ranked, start=1):
        def lab(es):
            return ", ".join(f"{names[e]} ({round(100 * rate(e))}%)" if runs else names[e]
                             for e in sorted(es, key=lambda e: names[e]))
        alts.append({"rank": i, "cost": round(a["cost"], 2), "out": lab(a["out"]),
                     "in": lab(a["in"]), "n_changes": len(a["in"]),
                     "tie": "Yes" if a["cost"] <= band else ""})
    summary[0]["ties"] = sum(1 for a in alts if a["tie"])
    summary[0]["tie_band"] = round(band, 2)
    return {"wildcard_squad": rows, "wildcard_plan": plan_rows, "wildcard_summary": summary,
            "wildcard_alternatives": alts}


PLAN_CHIP_WINDOW = 8  # Bench Boost / Triple Captain planned within this many GWs are fixed
#                       into the transfer plan (its horizon stretches to reach them)
PLANNED_CHIPS = {"Bench Boost": "bboost", "Triple Captain": "3xc"}


def planned_chips(chip_out: dict[str, list[dict]], next_gw: int) -> dict[int, str]:
    """{gw: chip} for the chip plan's Bench Boost and Triple Captain weeks that fall within
    PLAN_CHIP_WINDOW gameweeks. The Wildcard is not fixed: it stays a separate "play now"
    signal (a planned Wildcard would change every option's squad)."""
    out = {}
    for r in chip_out.get("chip_plan", []):
        c = PLANNED_CHIPS.get(r["chip"])
        if not c or r.get("hold") == "Yes" or r.get("best_gw") is None:
            continue
        if next_gw <= int(r["best_gw"]) < next_gw + PLAN_CHIP_WINDOW:
            out[int(r["best_gw"])] = c
    return out


def _chip_input(fc, players, state, rules, settings) -> OptInput:
    xp = xpts_matrix(fc)
    pool = candidate_pool(players, xp, {"GKP": 6, "DEF": 20, "MID": 20, "FWD": 12})
    from fpl.engine import p_start_matrix
    keep = xp.index.intersection(pool)
    return OptInput(players=players.loc[pool], xp=xp.loc[keep],
                    gws=fc.gws, bank=state.bank, free_transfers=state.free_transfers,
                    rules=rules, settings=settings,
                    p_start=p_start_matrix(fc).reindex(keep),
                    banned=prefs.avoided(players))


WC_ALTERNATIVES = 5      # next-best Wildcard squads listed (no-good cuts on the squad)
WC_RUNS = 10             # bootstrap re-runs of the Wildcard plan (model uncertainty)
EXACT = dict(mip_gap=0.0005, time_limit=120.0)  # final solves: within ~0.3 xPts


def _wc_later(res, wc_gw: int) -> dict[int, str] | None:
    """The chip plan with the Wildcard moved to its next-best free week (None if none)."""
    others = {c: g for c, g in res.assignment.items() if c != "wildcard"}
    rows = [r for r in res.by_gw if r["chip"] == "wildcard" and r["gw"] != wc_gw
            and r["gw"] not in others.values()]
    if not rows:
        return None
    alt = max(rows, key=lambda r: r["gain"])["gw"]
    return {g: c for c, g in {**others, "wildcard": alt}.items()}


def _wildcard_stability(res, inp: OptInput, boot_inputs, runs: int) -> dict:
    """Exact re-solve of the chosen chip weeks, the next-best squads in the Wildcard week,
    and ``runs`` bootstrap re-runs (player and team rates refitted on resampled matches):
    how often each player is picked and how often the Wildcard week beats the next best."""
    wc_gw = res.assignment["wildcard"]
    chips = {g: c for c, g in res.assignment.items()}
    exact_s = replace(inp.settings, decay=CHIP_DECAY, **EXACT)
    best = solve(replace(inp, chips=chips, settings=exact_s))
    g = next(x for x in best.gws if x.gw == wc_gw)
    best_sq = frozenset(g.lineup + g.bench)
    alts, excl = [], [(wc_gw, best_sq)]
    for _ in range(WC_ALTERNATIVES):
        p = solve(replace(inp, chips=chips, settings=exact_s, exclude_squads=list(excl)))
        if not p.gws:
            break
        x = next(y for y in p.gws if y.gw == wc_gw)
        sq = frozenset(x.lineup + x.bench)
        alts.append({"cost": best.objective - p.objective, "out": best_sq - sq,
                     "in": sq - best_sq, "gap": p.gap})
        excl.append((wc_gw, sq))
    later = _wc_later(res, wc_gw)
    picks, beats = [], []
    for seed in range(1, runs + 1):
        binp = boot_inputs(np.random.default_rng(seed))
        bs = replace(binp.settings, decay=CHIP_DECAY, mip_gap=0.001, time_limit=120.0)
        now = solve(replace(binp, chips=chips, settings=bs))
        y = next(z for z in now.gws if z.gw == wc_gw)
        picks.append(set(y.lineup + y.bench))
        if later is not None:
            beats.append(now.objective >= solve(replace(binp, chips=later, settings=bs)).objective)
    return {"best": best, "alternatives": alts, "picks": picks, "beats": beats,
            "later_gw": next((gw for gw, c in later.items() if c == "wildcard"), None)
            if later else None}


def _chips(b, fixtures, pm, tm, state, rules, prior, settings,
           mdata=None, wc_runs: int = WC_RUNS) -> dict[str, list[dict]]:
    """Joint timing of the chip set in play (``holding.active_chips``): the first half's
    until the GW19 deadline, the second half's after it. Chips that must be used before the
    horizon ends are always placed; chips that last past it are held unless their best week
    stands out (``holding.hold_reasons``)."""
    active = holding.active_chips(state.chips_available, state.next_gw)
    if not active:
        return {}
    stop = max(w.stop_event for w in active)
    end = holding.horizon_end(stop, state.next_gw)
    kw = dict(horizon=end - state.next_gw + 1, start_gw=state.next_gw, minutes_data=mdata)
    fc = forecast(b, fixtures, pm, tm, rules, prior, **kw)
    from fpl.engine import players_frame
    players = players_frame(b, state, rules)
    inp = _chip_input(fc, players, state, rules, replace(settings, mip_gap=0.001))
    odd = holding.irregular_gws(fixtures, list(fc.gws), [t.id for t in b.teams])
    searched = SEARCHED + (("freehit",) if odd else ())
    res = plan_joint(inp, active, searched=searched)
    holdable = {w.name for w in active if w.stop_event > fc.gws[-1]}
    holds = holding.hold_reasons(res.by_gw, res.assignment, holdable)
    stab = None
    if "wildcard" in res.assignment and "wildcard" not in holds:
        def boot_inputs(rng):
            return _chip_input(forecast(b, fixtures, pm, tm, rules, prior, boot=rng, **kw),
                               players, state, rules, inp.settings)
        stab = _wildcard_stability(res, inp, boot_inputs, wc_runs)
        res = replace(res, best=stab["best"])
    gain = [{"chip": CHIP_LABEL.get(r["chip"], r["chip"]), "gw": int(r["gw"]),
             "gain": round(float(r["gain"]), 2), "gw_xpts": round(float(r["gw_xpts"]), 1)}
            for r in res.by_gw]
    plan_rows = []
    for chip, gw in sorted(res.assignment.items(), key=lambda kv: kv[1]):
        rows = [r for r in res.by_gw if r["chip"] == chip]
        best = next(r for r in rows if r["gw"] == gw)
        alt = max((r for r in rows if r["gw"] != gw), key=lambda r: r["gain"], default=None)
        held = chip in holds
        plan_rows.append({
            "chip": CHIP_LABEL.get(chip, chip), "best_gw": gw,
            "gain": round(best["gain"], 2),
            "next_best_gw": alt["gw"] if alt else None,
            "cost_of_next_best": round(alt["gain"] - best["gain"], 2) if alt else None,
            "now": "Yes" if gw == fc.gws[0] and not held else "",
            "hold": "Yes" if held else "",
            "advice": ("Hold" if held else "Play now" if gw == fc.gws[0] else f"Play GW{gw}"),
            "reason": holds.get(chip, ""),
        })
    span = f"GW{fc.gws[0]}–{fc.gws[-1]}"
    for w in active:
        if w.name not in res.assignment and w.name not in {r["chip"] for r in plan_rows}:
            why = (f"no blank or double gameweek in {span}" if w.name == "freehit"
                   else f"not searched in {span}")
            plan_rows.append({"chip": CHIP_LABEL.get(w.name, w.name), "best_gw": None,
                              "gain": None, "next_best_gw": None, "cost_of_next_best": None,
                              "now": "", "hold": "Yes", "advice": "Hold", "reason": why})
    held_names = [r["chip"] for r in plan_rows if r["hold"] == "Yes"]
    headline = holding.headline(plan_rows, span, bool(odd))
    first_half = stop < holding.LAST_GW
    set_note = (f"All first-half chips are lost after the gameweek {stop} deadline. The plan "
                f"looks {holding.CHIP_TAIL_GWS} gameweeks past it so a late Wildcard keeps "
                "its value." if first_half else
                f"Second-half chips last until gameweek {stop}. The planner looks "
                f"{len(fc.gws)} gameweeks ahead and holds a chip unless its best week stands "
                f"out: a Bench Boost, Triple Captain or Free Hit needs a week worth "
                f"{holding.HOLD_RATIO:g}× a typical one (a double or blank gameweek), a "
                f"Wildcard {holding.WC_PLAY_MIN:g}+ expected points over the plan.")
    summary = [{"chips_value": round(res.chips_value, 2),
                "horizon": span,
                "set": "First-half" if first_half else "Second-half",
                "deadline_gw": stop,
                "headline": headline,
                "set_note": set_note,
                "irregular_gws": ", ".join(f"GW{g} {k}" for g, k in sorted(odd.items()))
                or "none",
                "held": ", ".join(held_names),
                "hold_rule": "" if first_half else holding.HOLD_RULE,
                "runner_up": ", ".join(f"{CHIP_LABEL.get(c, c)} GW{g}" for c, g in
                                       sorted(res.runner_up[0].items(), key=lambda kv: kv[1]))
                if res.runner_up else "",
                "runner_up_cost": round(res.runner_up[1] - res.best.objective, 2)
                if res.runner_up else None,
                "solves": res.solves}]
    return {"chip_gain": gain, "chip_plan": plan_rows, "chip_summary": summary,
            "_joint": SimpleNamespace(result=res, forecast=fc, players=players,
                                      stability=stab)}

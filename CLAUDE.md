# CLAUDE.md: FPL decision engine

Read `docs/HANDOFF.md` first for the current state, decisions, and next steps.

## Purpose and user
A decision engine for FPL entry **1020085** ("HaramBall"). The manager is experienced: rank 85k after GW8 and 223k after a −4 in GW9 (2026/27). Set `FPL_TEAM_ID` or `FPL_ENTRY_ID`; the default is 1020085.

This is **not a beginner tool**. It exists to find edges the manager would miss, not to restate consensus. If an output would be equally true of the template, it is noise.

It recommends, over a multi-GW horizon: transfers (including hits vs. rolling), captain and vice, XI and bench order, and chip timing.

**The manager's priority is the mini-league 464118 ("FPL 2026/27", 18 managers; `FPL_LEAGUE_ID`): top 4 at the least, a win if possible** (stated 8 Dec 2026). Top-10k EO stays as context. The league race (`models/league.py`) is shown beside every option and breaks ties among options the expected-points model can't separate.

## Requirements (from the brief)
1. **xPts per player per GW** from underlying data: xG, xA, xGC, minutes, bonus/BPS drivers, and defensive contributions (CBIT/CBIRT). Never from raw past points or official FDR.
2. **Minutes model:** P(start), P(60+) and E[min] from rotation, flags and recent starts. It drives bench order and Bench Boost.
3. **Fixture strength** from our own xG-based team ratings, never FDR or `teams[].strength*`, which are null or 0 in 2026/27.
4. **Multi-GW MILP (HiGHS)** with the real bank, selling prices, free transfers, 3 per club and squad rules. It values rolling vs. hits.
5. **Chip planner:** expected gain per chip per GW.
6. **Backtest gate:** a model feeds the optimizer only after its backtest beats baselines.

## Output rules
- Decisions first, with the expected-points Δ of each option against rolling (e.g. "roll +0.0, X→Y +1.8, X→Y & A→B −4 +0.6 over 6 GWs").
- Suppress template moves unless the timing, or hit vs. roll, is the non-obvious part. Flag differentials and divergence from **top-10k effective ownership** (league 314 sample), not `selected_by_percent`.
- Show assumptions and confidence: bands, model version, horizon, decay, hurdles.
- **Never recommend an unaffordable player.** Affordability means selling prices + bank, across multi-transfer paths.
- History-based signals (splits) must show their sample size and Δ xPts, and only appear if they pass the split gate below.

## Rules: 2026/27 (verified 2026-11-05/06)
**Sources:**
- live `bootstrap-static` (`chips`, `game_config`, `element_types`, `game_settings`);
- the rule text in the FPL web-app bundle (`fantasy.premierleague.com/assets/index-*.js`);
- checks against this entry's history.

Read everything the API exposes at runtime via `fpl.rules.GameRules`. Re-verify every season.

**Squad and transfers**
- 15 players (2/5/5/3), 11 start; formation 1 GKP, 3–5 DEF, 2–5 MID, 1–3 FWD.
- Max 3 per club; budget £100.0m.
- +1 FT per GW, banked to a **max of 5**; each extra transfer costs −4.
- WC and FH **retain** banked FTs, and the chip GW adds no +1. Confirmed on this entry: GW5 FH, 1 FT before and after.
- `GameRules.ft_overrides` covers FT top-ups (none in 2026/27).
- Selling price: purchase + floor(50% of the rise) in £0.1m; a fall is taken in full.
- Prices change daily at midnight UK. FPL publishes official predictions: `price_change_percent`, `price_change_projections[{offset, projected_percent, likelihood}]`, `price_change_locked_until`, `price_change_calibrating`. Likelihood 5/4 means very likely / likely to rise; −4/−5 likely / very likely to drop.

**Chips**
- Two each of WC, FH, BB and TC. Set 1 runs GW1–19 (WC/FH from GW2); set 2 runs GW20–38.
- Set-1 chips are lost after the **GW19 deadline, 2027-01-01 18:30 UTC**.
- One chip per GW. FH is not allowed in consecutive GWs. No Assistant Manager chip. TC passes to the vice if the captain doesn't play.

**Scoring** (from `game_config.scoring`)
- Goals: GKP 10, DEF 6, MID 5, FWD 4. Assist 3.
- Clean sheet: GKP/DEF 4, MID 1. Goals conceded: −1 per 2 for GKP/DEF.
- Saves: 1 per 3. Pen save +5, pen miss −2. Yellow −1, red −3, own goal −2. Minutes: 1, or 2 for 60+.
- **DefCon** +2, once per match: DEF CBIT ≥ 10, MID/FWD CBIRT ≥ 12, GKP none. Thresholds are constants in `fpl/rules.py`.
- **API semantics:** `defensive_contribution` in element-summary/live is the **raw action count**. The thresholds reproduce all 33 GW9 awards.

**BPS and finalisation**
- 26/27 BPS: CBI earns 1 BPS per 3. Big-chance save +1. The outside-box save metric is removed.
- Scores lock at 09:00 UK the day after the GW's last match. Bonus is provisional until `event-status` shows `bonus_added`.

## FPL API (base `https://fantasy.premierleague.com/api/`)
| Endpoint | Use |
|---|---|
| `bootstrap-static/` | players, teams, events, chips, scoring, rules, price predictions |
| `fixtures/` (`?event=N`) | schedule (blanks/doubles), scores, `finished`/`finished_provisional`, stats |
| `element-summary/{id}/` | per-match history (xG, xA, xGC, CBI, tackles, recoveries, DefCon count, BPS, `value`). **It lists a GW's fixtures with 0 minutes from the deadline on, until they are played. Keep only finished or provisionally finished fixtures** (`data/tables.py`) |
| `event/{gw}/live/` | per-player stats and points `explain` (grading ground truth) |
| `entry/{id}/`, `/history/`, `/event/{gw}/picks/`, `/transfers/` | bank, value, FT replay, picks (from the deadline on), transfers (include FH GW transfers: exclude them for purchase prices) |
| `leagues-classic/314/standings/` | top-10k sample for EO |
| `my-team/{id}/` | 403 without auth (optional `FPL_AUTH_TOKEN`, unverified) |

Quirks:
- Prices are integers in £0.1m.
- xG fields are numeric strings.
- `history.value` is the market value at that GW's prices plus bank.
- The API serves current state only, so as-of-deadline data exists only in our snapshots.

## Architecture and directory layout
```
src/fpl/
  config.py            Settings: entry_id (FPL_TEAM_ID|FPL_ENTRY_ID), data_dir (FPL_DATA_DIR,
                       default ./data), external_dir (data/external), history_dir (data/history)
  api/                 client.py (retries, throttle, gzip snapshots data/raw/<date>, --offline),
                       endpoints.py, models.py (pydantic, extra="allow")
  prefs.py             prefs.toml (repo root): players to avoid -> OptInput.banned
  rules.py             GameRules + non-API constants (HIT_COST, DEFCON_THRESHOLD, FT retention)
  state.py             build_state(): squad (slots; bought players take the sold player's slot),
                       captain/vice, purchase/selling prices, bank, FT replay with self-check,
                       chips; next_gw override for reconstructing a past deadline
  data/tables.py       current-season player_matches/team_matches from element-summaries
  data/features.py     prior-only form features + rest days (no lookahead, tested)
  data/priors.py       2025/26 team ratings from the vaastav mirror (by team code)
  data/ownership.py    top-10k effective ownership (league 314 + sampled picks)
  data/league.py       mini-league: standings (team names only), every manager's history,
                       chips and last-seen picks (League, fetch_league, league_eo); cached to
                       processed/league.json
  models/team_strength.py  Poisson on team xG + home adv, ridge toward last-season prior
  models/minutes.py    logistic P(start) (v2: flags, one-off misses, rivals as inputs; trained
                       on last season too); shrunk P(60|start), P(sub)
  data/minutes_data.py v2 training data: last season's matches (vaastav) + per-GW flag
                       snapshots (Core-Insights playerstats.csv); load() -> None falls back to v1
  models/xpts.py       component xPts + Monte Carlo (simulate: independent players;
                       simulate_joint: one score per match shared by everyone in it; both
                       draw saves, yellows and, with a BonusDraw, bonus from the draw's events);
                       fit_rates(train, prior=None) accepts the history prior (xg90/xa90/k90)
  pipeline.py          forecast(): per-fixture and per-GW xPts over the horizon; boot=rng
                       refits rates/team strength on resampled matches (re-runs)
  optimize/milp.py     HiGHS: squad/XI/captain/transfers, selling prices, bank, FT banking,
                       hits, 3/club, formation, WC/FH/BB/TC (fixed `chips` dict or exact joint
                       `chip_search`), alternatives(), exclude_squads (no-good cuts), Plan.gap
  engine.py            run(): options with Δ vs roll; HIT_HURDLE=1.0; CAPTAIN_HURDLE=1.0
                       (apply_captain_hurdle keeps the top-10k majority captain unless beaten
                       by 1 xPt); captaincy() simulation; team_risk() (each option's points
                       range and gain on the top-10k average), pairings(), risk_note()
  chips/holding.py     which chip set is in play (active_chips), how far to plan (horizon_end), blank/double
                       GWs (irregular_gws), the hold rule (hold_reasons) and the one-line advice (headline)
  chips/joint.py       CHIP_LABEL; plan_joint(): WC/BB/TC timed together by coordinate search over fixed-chip
                       solves, horizon GW19+4; marginal gain per chip per GW
  backtest/            team_strength.py, minutes.py, xpts.py (predictions(..., rate_prior_fn)),
                       team_risk.py (team-total range coverage + CRPS, shared score vs independent),
                       past_season.py (rebuild a finished season in engine format for full-season
                       backtests: season_tables(), team_prior_for())
  report/build.py      backtest gate + all dashboard datasets; saves the ledger entry
  models/league.py     mini-league race: form() (EB-shrunk level vs league, GW noise), race()
                       (P(top 4), P(win), per-rival gain/P(beat) per option; common random
                       numbers; RIVAL_ACTIVITY = +1.3), captain_race()
  report/league.py     league datasets + the league tie-break (league_pick)
  report/notes.py      the manager's per-GW note (store data/fpl/notes -> data/notes/)
  report/ledger.py     forward-test ledger (make_entry/save/load_all/review/summarise)
  report/postmortem.py post-gameweek review: every decision re-graded on actual points,
                       forecast error vs finishing luck per player (review_gw, best_xi, lessons)
  ui/dashboard.py      state datasets, TEAM_COLORS, card_fields(), DATASET_META, write_datasets()
                       + manifest.json
  ui/dashboard_page.html  dashboard page (copy of the store's files/index.html)
  ui/app.py            Streamlit what-if app
  history/             historical data layer (below)
  cli.py               doctor | fetch | state | build-tables | backtest-teams | plan | review |
                       dashboard-data | ui | history {fetch,build,publish,report}
scripts/dashboard_preview.py  local harness for the dashboard page (stub dash + d3), used by tests/ui
scripts/research/      history-prior research: build_events.py (neutral events -> data/research/ev.parquet),
                       tune_baseline.py (rate grid on 2024-25), season_backtest.py (2025-26 full season),
                       current_season_backtest.py (2026-27 GW4-9); outputs stay in gitignored data/research/
tests/                 offline suite (+ tests/history/), fixtures in tests/fixtures (GW9 state;
                       dashboard/ = one dashboard-data run); tests/ui = browser checks (-m ui)
.github/workflows/snapshot.yml   daily + pre-deadline snapshots to the data branch (needs main)
.github/workflows/ci.yml         ruff + offline pytest + dashboard browser checks on every push
ops/refresh_prompt.md  canonical prompt of the scheduled refresh tasks (daily and pre-deadline)
docs/HANDOFF.md        session handoff: decisions, status, next steps
```
Data flow:
1. API → snapshots → current-season tables;
2. history layer → career priors;
3. features → team strength → minutes → xPts → **gate**;
4. MILP + joint chips + EO;
5. datasets → dashboard, plus the ledger for grading.

## Stack
Python ≥ 3.12 with uv. httpx, pydantic v2, pandas + pyarrow, numpy, scipy, scikit-learn, highspy, typer + rich, streamlit, tabulate. Dev: pytest, respx, ruff.

## Historical data layer (`src/fpl/history/`)
**Sources** (coverage checked 2026-11-09; details in `data/history/COVERAGE.md`):

| Source | Module | Access | Covers | Gaps |
|---|---|---|---|---|
| vaastav/Fantasy-Premier-League | `sources/vaastav.py` | sparse, blob-filtered **git** clone (GitHub API/web blocked) | FPL per-GW 2016-17→2026-27 (`gws/merged_gw.csv`); `players_raw.csv` element→`code`; `fixtures.csv`/`teams.csv` 2019-20+; **Understat career files per player** in the 2021-22…2024-25 `understat/` folders (each file = full Understat career, 2014+, all leagues); `id_dict.csv` 2021-23 | 2019-21 `understat/` folders hold team files only; no Understat 2025-26+; mirror's 2026-27 lags (22 Oct) |
| olbauday/FPL-Core-Insights | `sources/core_insights.py` | sparse git clone | 2025-26, 2026-27: per-GW `matches.csv` (team xG, Elo), `playermatchstats.csv` (FotMob-style xG/xA, defensive actions); **By Tournament**: UCL, UEL, UECL, EFL Cup, Community Shield, Super Cup, friendlies. Native FPL `player_id`/`player_code` | 2024-25 uses another layout (not fetched). Elo full for 2025-26, sparse for 2026-27. `home_team`/`away_team` are team **codes**. Blank (not 0) xG/counts when none. Mixed-offset kickoff strings |
| Understat live | `sources/understat.py` | HTTPS, but serving a maintenance page ("We will come back soon") | normally 2014→now, 6 leagues | down: adapter reports unavailable; mirror used |
| ClubElo | `sources/clubelo.py` | **unreachable** (HTTP-only API, proxy HTTPS-only; site behind a Cloudflare challenge, not bypassed) | — | replaced by our Elo |

**Pipeline:** `fpl history fetch` → `fpl history build` → `fpl history publish`, orchestrated by `history/build.py`.
- **`normalize.fpl_gw`:** vaastav rows keyed by FPL `code`. The current season is replaced by our own tables (`normalize.current_season_fpl`).
- **`normalize.understat_match`:** career rows. The player's own club is inferred per player-season by the most frequent side, iterated for mid-season moves. The league comes from connected components of the match graph, labelled by anchor clubs.
- **`normalize.ci_tables`:** competition from the `tournament` column, deduped on `match_id`, blanks set to 0 when the player played.
- **`elo.run`:** our Elo (K 20, home 60, goal-difference multiplier, 20% season regression, each league its own pool, promoted teams = relegated mean). r = 0.92 against Core-Insights Elo for 2025-26 (380/380 matches).
- **`idmap.build`** (FPL `code` ↔ Understat id):
  1. `history/id_overrides.csv`;
  2. vaastav `id_dict.csv`;
  3. a candidate score of 0.35·name + 0.65·minutes agreement on the same dates (same club and season). Accept at ≥ 0.6 with a margin ≥ 0.15.

  Name scoring folds accents. Identical token sets, or a ≥ 2-token subset, score 1.0; a one-token subset scores 0.6; otherwise Jaccard. A code can't be claimed twice. Outputs: `id_map_review.csv` and `id_map_report.csv` (linked share of players and minutes per season).
- **`tables.player_match`:** one row per player per match, any competition.
  - PL rows merge FPL + Understat + Core-Insights on (code, date ±1 day) via `_merge_by_date`.
  - Separate rows for non-PL Understat leagues and for Core-Insights cups/Europe.

**Tables** (written to `data/history/*.parquet`; published to the data branch under `history/`):
- **`player_match`:**
  - keys: code, season ("2024-25"), date, competition, league, team, opponent, is_home, venue (`stadiums.csv` handles moves), team_elo_pre, opponent_elo_pre
  - involvement: minutes, started, position
  - per-source output: xg_fpl, xa_fpl, xg_us, npxg_us, xa_us, shots_us, key_passes_us, xgchain, xgbuildup, xg_ci, xa_ci, shots_ci, interceptions_ci, clearances_ci, blocks_ci, xgot_ci, minutes_us, minutes_ci
  - canonical picks: **xg / xa** (Understat > Core-Insights > FPL) and **xg_source**
  - goals and assists: goals, **assists_fpl** and **assists_official**, delta_assists_fpl_vs_official
  - FPL columns: fpl_points, bonus, bps, ICT, value, selected, transfers, cards, saves, cbi, tackles, recoveries, dc_count, xgc_fpl
  - **source_mask** (1 FPL, 2 Understat, 4 Core-Insights)
- **`player_season`:** per code × season × competition × team: apps, minutes, starts, goals, both assist definitions, xg, npxg, xa, shots, fpl_points, bonus, per-90s, delta_assists.
- **`team_season`:** PL: matches, goals for/against, xg_for/xg_against (FPL sums 2022+, Understat player sums 2021-22, Understat team files 2019-21), elo_start/end/mean.
- **`team_elo`:** team × match: elo_pre, opponent_elo_pre, is_home, league, season.
- Also: **`id_map`**, **`team_map`**, and source tables `fpl_gw`, `understat_match`, `ci_team_match`.

**Known source differences (both kept):**
- Understat xG runs higher than FPL/Opta. Conversion factors FPL/Understat: xG DEF 0.82, MID 0.83, FWD 0.79; xA 0.54–0.78.
- Core-Insights ≈ FPL (r = 0.996).
- FPL assists exceed official assists by about 23% on overlapping rows (8,261 vs 6,728).

## Judgment layer (`src/fpl/history/judgment/`)
- **`baseline.py`** (estimated, not assumed):
  - **Source scale:** `source_scales`, per position, so all events are on FPL's scale (`canonical_events`).
  - **League factors from movers:** `league_factors`. Shrunk ratio of PL per-90 to the other league's, with ≥ 900 minutes in adjacent seasons. Values: Bundesliga 0.82, La Liga 0.97, Ligue 1 0.85, Serie A 0.85, RFPL 0.90 (2 movers).
  - **Opponent adjustment:** `opponent_slope`, β = 0.75 for team xG per 400 Elo points. `neutral_events` divides each match by exp(β·gap/400).
  - **`baseline(ev, as_of, season, BaselineParams)`:**
    - career rate = recency-weighted (half-life `half_life_days`) over seasons before the current one, shrunk toward the position mean with `m0` pseudo-90s;
    - k = min(`kappa` · effective career 90s, `k_max`) × `team_change` (club changed) × `role_change` (FPL position changed);
    - posterior = (current events + k·career) / (current 90s + k); `career_weight` = k / (current 90s + k).
  - **`rate_backtest`** compares against `current_only` (the engine's present approach). Code defaults: hl 365, κ 0.5, k_max 20, m0 5, discounts 0.6. The 2024-25 rate grid (12 sets) favours **hl 365, κ 2.0, k_max 60** (xG deviance 0.1800 vs 0.2521 current-only, xA 0.1029 vs 0.1292). κ 2.0 is the grid edge, so tuning continues and the defaults are not changed yet (see HANDOFF).
- **`context.py`:** `ramp_up_curve`, minutes vs pre-absence norm by game back after an absence of ≥ 21 days and ≥ 2 matches, regulars only. League and team/role change are handled in `baseline`.
- **`splits.py`** (venue / opponent / is_home):
  - effect = log((O+0.5)/(E+0.5)), where E = own season rate × minutes × opponent factor.
  - Empirical-Bayes shrinkage with τ² across all splits.
  - **A signal requires all of:** n ≥ 6 matches and ≥ 450 minutes; posterior P(sign) ≥ 0.9; **Benjamini–Hochberg 10% on exact Poisson tail p-values** of O given E (via `scipy.special.gammainc`); and |shrunk Δ xPts| ≥ 0.3 for the upcoming fixture (`signals()`).
  - Tested: silent on pure noise. At 12 or 30 matches per split it finds common 4× effects at 0.98 or 0.91 precision. Rare effects shrink away by design.
- **`integrate.prior_fn(ev, season, element_to_code, params)`:** returns `fn(as_of)`, a DataFrame by element with xg90, xa90 (career rates) and k90, for `fit_rates(prior=…)`.
- **Adoption rule:** the history prior is used in production only if the xPts backtest improves MAE **and** Spearman on held-out 2025-26 (full season, via `backtest/past_season.py`) **and** on 2026-27 GW4+. **It is not wired into `pipeline.forecast` yet.**

## Engine design (current-season models)
- **Team strength:** ridge 100 toward the 2025/26 prior. It ties naive season averages late in the season and is far better early.
- **Minutes (v2, 5 Dec 2026):** logistic P(start) on recent starts/minutes plus `data/features.minutes_context`:
  - **Flags as inputs**, learned from history: Core-Insights' `By Gameweek/GW<n>/playerstats.csv` is the FPL bootstrap state saved until hours before the GW n+1 deadline (cumulative minutes match through GW n on 99.9% of rows), so GW n's file gives round n+1's flags. `flag_never` (status a, no chance; some files store 0 for none), `flag_cleared` (a, 100: a flag set and then cleared), `flag_doubt` (chance/100), `flag_out` (i/s/u/n with 0 or no chance). Flagged-out players get the flagged-out start rate (about 2%), because an additive logit let a fresh injury on an in-form starter keep 40%+.
  - **One-off misses:** `regular6` (start share of the 6 matches before the last), `missed_regular`, `congested_miss`, and their interactions with the flags. History: a regular who played 0 minutes last match starts next 60% of the time if his flag was cleared, 16% if never flagged (dropped), 17% if still flagged. v1 gave all of them about 0.3.
  - **Rivals for the place:** `rival_return` (same team and FPL position: the strongest teammate coming back, weighted by his start share when he plays), `deputy`, `displaced`, `displaced_edge` (deputy's per-90 value minus the rival's: xG × goal weight + xA × 3 + DefCon, shrunk to the position mean).
  - **Training:** current season plus 2025-26 (`extra`; per-player rates still from the current season only). The forecast uses live flags for the first GW and blends toward "injury/suspension/doubt flags cleared" for later GWs (0.5 per GW).
  - **Backtest:**

    | Season and rounds | Brier, v2 | Brier, v1 | Log loss, v2 | Log loss, v1 |
    |---|---|---|---|---|
    | 2026-27 GW4–13 | **0.113** | 0.125 | 0.363 | 0.404 |
    | 2025-26 GW6–38 | **0.111** | 0.122 | 0.359 | 0.392 |

    Slices, 2026-27 / 2025-26 (actual vs v2 vs v1):
    - regular missed last, flag cleared: 0.55 / 0.58 vs 0.58 / 0.62 vs 0.31 / 0.40;
    - flagged now: 0.17 / 0.17 vs 0.17 / 0.19.

    Deputies with a returning rival start about 64% of the time (v2 0.63–0.68, v1 0.67–0.69). The playing-better/worse split is small in the data, and v2 separates it only a little.
  - **xPts backtest, 2026-27 GW4–13 with v2:** MAE 1.62 (v1 1.67), Spearman 0.62 (0.58), better at every position.
  - **Fallback:** `minutes_data.load()` returns None if a source fails; the engine then uses v1 plus the flag multiplier, and `assumptions.model_version` says so.
  - **Known gaps:** FPL position is coarse (a returning centre-back counts as a rival for a full-back); cup and European minutes are not in the rows.
- **xPts components** (`models/xpts.py`):
  - appearance; goals = xG90 (shrunk) × E[min] × opponent factor;
  - assists; clean sheet = P(60) · exp(−λ_against);
  - goals conceded and saves as E[floor()] of Poisson;
  - DefCon = negative-binomial tail (k = 6) of CBIT/CBIRT per 90;
  - bonus = linear regression on components; cards.
- **xPts backtest:** the current figures are under Minutes v2 above (2026-27 GW4–13: MAE 1.62, Spearman 0.62). The first version (GW4–9) had MAE 1.70 vs 1.89 and Spearman 0.56 vs 0.48 against baselines, calibrated by decile, with GKP ranking the weak spot (0.41 vs 0.45). Live (graded GWs): model MAE 1.75 vs baseline 1.84.
- **MILP:** 6-GW solve about 2 s, decay 0.9, outfield bench weight 0.1, end value 1.5 per banked FT.
  - **Bench goalkeeper = auto-sub cover:** with `OptInput.p_start` (passed by `engine.run` and the chip planner), each (starting GK g, bench GK h) pair adds `(1 − p_start[g]) × xPts[h]` instead of the flat `gk_bench_weight` (0.02). A doubtful starter with a playing backup is valued properly, and a backup who never plays is worth nothing.
  - **Manager preferences** (`prefs.toml` at the repo root, `FPL_PREFS` overrides; `fpl/prefs.py`): `avoid` = FPL web names never bought (`OptInput.banned`, buy = 0; owned players are not force-sold), in the transfer options and the chip planner. `assumptions.avoided` lists them. Currently `avoid = ["Lammens", "Hincapie"]` (Lammens 5 Dec 2026; Hincapie 2 Jan 2027, rotation the minutes model misreads; both the manager's call).
  - **Options:** forced first-GW transfer counts plus no-good cuts on the **moves** (buys and sells, `exclude_first_gw_moves`), so the same purchase for a different sale is its own option (e.g. Dubravka → Lammens vs Raya → Lammens).
  - **Chip-aware horizon:** `report/build` runs the joint chip plan first and fixes its Bench Boost and Triple Captain weeks (within `PLAN_CHIP_WINDOW` = 8 GWs) into every option's solve, stretching the horizon to reach them. `assumptions.chips_in_plan` and `horizon_gws` record it. The Wildcard is not fixed into the transfer solves. **One decision:** when the chip plan plays the Wildcard this gameweek, `report/build.wildcard_decision` puts a "Play the Wildcard" row (option 0, `delta_basis` "wildcard": the chip plan's gain, undiscounted) at the head of `decision` as the recommendation, marks the former pick "Best without the Wildcard", and makes `lineup`, `option_lineups`, `captaincy` and the squad's `rec_role` the Wildcard team's (8 Dec 2026; the GW14 conflict between a transfer recommendation and a "play the Wildcard now" note can't recur).
- **Chips:** `report/build._chips` plans the chip set in play (`chips/holding.active_chips`): the first half's until the GW19 deadline, the second half's after it (added 1 Jan 2027; before that the engine planned set 1 only and would have shown no chip advice from GW20).
  - **Horizon** (`holding.horizon_end`): a deadline within `CHIP_LOOKAHEAD` (8) GWs is planned to its end plus `CHIP_TAIL_GWS` (4); a later one (set 2) is planned 8 GWs ahead.
  - **Hold rule** (`holding.hold_reasons`, judgment thresholds, not backtested): a chip that lasts past the horizon is played only if its best week is worth ≥ `HOLD_RATIO` (1.5) × its typical (median) week (Bench Boost, Triple Captain, Free Hit) or the Wildcard gains ≥ `WC_PLAY_MIN` (8) over the horizon; otherwise `chip_plan.hold` = Yes, `advice` = Hold with a `reason`. Set-1 chips are never held. Held chips are not fixed into the transfer solves (`planned_chips`), a held Wildcard gets no Wildcard section and no stability runs. Why: the first set-2 run (GW20–30, no blanks or doubles) found every week worth about the same (Bench Boost 11.8–13.9, Triple Captain 5.2–6.1, Wildcard ≤ 3.2), so placing chips would have turned noise into advice.
  - **Free Hit** is searched (`plan_joint(searched=…)`) only when the horizon holds a blank or double GW (`holding.irregular_gws`); otherwise a Hold row says so.
  - `chip_summary` gains `set`, `deadline_gw`, `headline`, `set_note`, `irregular_gws`, `held`, `hold_rule`; `chip_plan` gains `hold`, `advice`, `reason`; `assumptions.chip_hold_rule`.
  - `chips/joint.py` takes about 6–8 minutes per run on real data (a set-2 run over 11 GWs took 15 minutes, hence the 8-GW lookahead); `report/build._chips` solves it at `mip_gap` 0.001 (was 0.005, which let the Wildcard squad change between runs by up to ~2.7 xPts) and re-solves the chosen weeks exactly. Chip timing uses **no weekly discount** (`CHIP_DECAY = 1.0`): the 0.9 decay is for transfer decisions, and on a chip that can be held it biased every chip toward the current GW (it called a GW11 Triple Captain that was no better than GW15 and worse than GW16). Chip gains are undiscounted expected points; `assumptions.chip_decay` records it. The exact joint MILP (`OptInput.chip_search`) is correct on toys but has a 13% gap after 300 s at real size, so it isn't used.
- **Gate** (`report/build.model_health`): xPts must beat both baselines (`ppm`, `last3`) on MAE and Spearman, and P(start) must beat its baselines. A stronger report-only baseline, `xrate` (`backtest/xpts.xrate_baseline`: raw season xG/xA per 90 × recent minutes + appearance rates + the position's average other points per appearance), is shown too: on 2026-27 GW4–14 (4,850 predictions) the model's MAE is 1.62 vs 1.77 and Spearman 0.62 vs 0.51. On failure the manifest `remove` list takes model datasets off the dashboard.
- **Same-match correlation (team range):** xPts, the MILP and every recommendation use **expected** points, which add up whatever the correlation, so starting players on both sides of a match (a hedge) or a keeper and defender of one team (a stack) costs nothing on average. Correlation only changes the spread.
  - `models/xpts.simulate_joint` draws one score per match: each player's goals as in `simulate`, the team's other goals ~ Poisson(max(λ_for − Σ player rates, 0)), assists thinned from team goals, clean sheet = 60+ minutes and the opponent scored 0, goals conceded from the opponent's draw. Each player's mean matches `simulate` (test), and opposite sides come out negatively correlated (GKP v opposing FWD about −0.6, DEF about −0.4).
  - `engine.team_risk` gives every option's first-GW plan (captain and chip included, no auto-subs) its 10–90% range (`p10`, `p90`, plus `p10_independent`/`p90_independent`), `vs_top10k` (expected gain on the top-10k average, Σ EO%/100 × points over players with EO ≥ 1%) and `p_beat_top10k`. All options share the same draws.
  - **Saves, cards and bonus are drawn too** (1 Dec 2026). Saves ~ Poisson(`saves90` × minutes fraction) for starters, scoring floor(S/3). Under the Poisson model goals and saves split shots on target independently, so no link to the opponent's goals is needed. A yellow is drawn with probability `e_yellow` per draw. Bonus comes from `BonusDraw` (`fit_bonus_draw`: multinomial logistic regression of 0/1/2/3 on the `fit_bonus` features), sampled from each draw's own goals, assists, clean sheet, saves and DefCon, then rescaled per row (factor clipped to 0.5–2) so its mean equals `pts_bonus`. `Forecast.bonus_draw` carries it; `backtest/xpts.predictions(models=…)` refits it per round. With `bonus=None`, bonus enters at its mean. **Known gap:** the three-bonus-per-match limit is not modelled, so two players in one match can both draw 3.
  - **Backtest** (`backtest/team_risk.coverage`, in `model_health` as "Team range"): 300 xPts-weighted XIs per round, no outcomes used. GW4–12, 2,700 teams:

    | | Coverage, shared score | Coverage, independent | CRPS, shared score | CRPS, independent |
    |---|---|---|---|---|
    | Bonus, saves and cards at their means | 0.72 | 0.70 | 7.10 | 7.01 |
    | Drawn | **0.80** | 0.78 | 7.08 | 6.95 |

    The target coverage is 0.80. Drawing the three fixed the ranges being too narrow, but the shared score is still worse on CRPS in 7 of 9 rounds. `Gate.risk_ok` is false. The missing three-bonus-per-match cap is **not** the cause: a cap (rank within each match per draw) was built and tested on 7 Dec 2026 and changed CRPS from 7.017 to 7.025 (independent 6.82), so it was reverted. The cause is still open.
  - **Near-tie note** (`engine.risk_note`, `assumptions.risk_note`): only when `risk_ok`. Among options within `HIT_HURDLE` of the recommendation, it names one with a better chance of beating the top-10k average this week. It never changes the recommendation. Currently off (`assumptions.team_range` says so).
  - On the GW12 squad the pairings (Raya and Gabriel v Haaland, Van Hecke v Le Fée, Raya + Gabriel) nearly cancel: range 38–69 vs 37–68 independent (before drawing bonus, saves and cards). For GW13, with them drawn, the roll option's range is 33–71.
  - `engine.captaincy` uses the same draws (with `Forecast.bonus_draw`): for GW13, Haaland's p10–p90 is 2–13 with a 17% chance of 10+.

## Dashboard, refresh, ledger
- **Dashboard:** https://claude.ai/artifact/JU1PKMicRTv6Hbn9yng1PP ("HaramBall FPL", private), built on the claude.ai Dashboard type.
  - The page is `files/index.html` in its store; the repo copy is `src/fpl/ui/dashboard_page.html`.
  - Follow the type's one-writer rules: text in the HTML, values in `data-draw` elements with `data-source`/`data-field`.
  - After writing the page, read the `data/users/me` `check` document.
- **Sections and stable anchors** (deep link: `<dashboard url>#<anchor>`; the page reads `location.hash` and calls `dash.setLink` as the reader moves):
  - a **sticky section nav** (`.hb-nav`): one row of pills that scrolls sideways on phones; the active pill follows the scroll, and pills for hidden sections hide;
  - **model sections** (`data-model-section`, hidden if `decision` is missing): `#transfers` (This gameweek: options, each with a **Line-up** button that opens the `#option-xi` popup — a `<dialog>` via `showModal()`, a bottom sheet on phones, in-place fallback — showing that option's XI, captain, vice and bench on the same pitch cards as the Squad view, plus changes from your team, the coming GW's points range, the top-10k line and the same-match pairings; wide screens add "Next GW range" and "Beats top 10k" columns; a `data-risk-note` paragraph shows `assumptions.risk_note` when present; a "Top 4" column and a mini-league line (`data-league-only`) when the league datasets exist; the "Your call" note form (`data-notes-form`); `#captaincy`, `#lineup`), `#league` (`data-league-section`: race tiles, points-gap-to-you chart for you and the four nearest rivals, rivals table, players that swing the race, captain for the league), `#planner`, `#chips` (the chip set in play: headline, play/hold advice with reasons, blank/double GWs in range), `#wildcard` (`data-wc-section`, hidden without `wildcard_summary`: the joint chip plan's Wildcard week — headline, the 15 on static pitch cards with a "New" tag on buys, the squad table, and the plan week by week after it; when the Wildcard is "play now" a `data-wc-now` line in `#transfers` links to it), `#players`, `#fixtures`;
  - `#model-health`; `#track-record` (`data-review-section`);
  - `#team` (Your team now + key figures), `#price-watch`, `#squad`, `#chip-status` (chips table), `#ft-history` (free transfers by GW), `#about`;
  - old ids still work as aliases: `#this-gw`, `#chip-gain`, `#team-now`; `#squad-list` opens the squad's list view.
- **Squad section** (`#squad`):
  - a **Formation / List** toggle. Formation is the default, and the choice is stored in the page param `squad_view` (`dash/params` default `{"squad_view": "formation"}`), **never browser storage** (the Dashboard type forbids storage, cookies and network);
  - both views read the **same `squad` rows**; "Engine's pick" (Your team / Engine's pick toggle) redraws the pitch from `lineup` rows, which carry the same card fields;
  - Formation: GKP/DEF/MID/FWD rows from the actual starters (`formation-shape` shows e.g. 3-4-3), then the bench in auto-sub order;
  - each card: team-colour dot (`team_color`/`team_color2`, from `TEAM_COLORS` by team `code`; no FPL crests, kits or other assets), name with ellipsis, team, next-GW opponent(s) with our 1–5 fixture rating, next-GW xPts, C/V badge, availability flag; dashed outline plus a tag where the engine differs;
  - `#engine-diff` lists where the engine's pick differs (captain, vice, transfers, start/bench, bench order);
  - tapping a card or a list row opens the same `#player-detail` panel;
  - the "your team" lineup is the **latest GW's picks plus transfers already made** (the API hides pre-deadline line-up or captain changes; `my-team` needs auth).
- **Datasets:** state (`summary`, `squad`, `chips`, `ft_history`); model (`decision`, `captaincy`, `lineup`, `option_lineups`, `plan`, `chip_gain`, `chip_plan`, `chip_summary`, `wildcard_squad`, `wildcard_plan`, `wildcard_summary`, `players`, `fixtures_strength`, `model_health`, `calibration`, `assumptions`); track record (`review`, `review_summary`, `review_gw`, `review_decisions`, `review_players`).
  - **`squad` state fields:** slot, role, `is_new` (a transfer already made takes the sold player's slot), `armband` (from `ManagerState.captain`/`vice`), `team_color(2)`, `next_opp`, prices, availability, news, price status, `next_fixtures`.
  - **`squad` model fields** (merged in by `report/build.build(squad_rows=…)` only when the gate passes): `xpts_next`, `p_start`, `eo_top10k`, `next_diff`, `next5_diff`, `rec_role` (Captain / Vice-captain / Starting / Bench n / Sell) and `rec_swap`.
  - **`lineup`** also carries the card fields plus `is_new` and `replaces`.
  - **`decision`** also carries `p10`, `p90`, `p10_independent`, `p90_independent`, `vs_top10k`, `p_beat_top10k` (null without EO), `pairings` (text: who faces whom, who shares a clean sheet), `beat_share` and `tie`.
  - **Ties** (`report/build.beat_shares`, `mark_ties`, 7 Dec 2026): every option's first-GW-onward plan is re-scored on the `WC_RUNS` bootstrap forecasts (`plan_score`: same squads, XIs, captains and chips, only the xPts change). `beat_share` = share of re-runs in which the recommendation beats that option. Below `TIE_SHARE` (0.8) the option is a tie (`tie` text: "Tie (recommendation ahead in N% of re-runs)"; the recommended row says "Near-tie with N other option(s)"). Without re-runs (`--wc-runs 0`) a tie is |Δ − Δrec| ≤ `TIE_XPTS` (0.5). `assumptions.tie_rule` states which rule applied. Wildcard alternatives are ties when `cost` ≤ max(`TIE_XPTS`, `gap_pts`).
  - **Advice status** (`report/build.advice_status`): `assumptions.advice_status` is `final` only when `dashboard-data --final` is passed (the pre-deadline routine does), else `provisional`; also `run_kind`, `final_run_utc` (deadline − `FINAL_RUN_HOURS` = 3), `deadline_utc`, `generated_utc`, `next_gw`, `commit` (short git hash of the code that built it). The page shows a third state, **missed**, when the advice is provisional and `final_run_utc` passed more than 30 minutes ago (the pre-deadline run failed or was not booked).
  - **Chip timing is not backtested:** `model_health` carries a "Chip timing — Not backtested" row (`chip_timing_row`, never gates) and `assumptions.chip_timing` says so; the chip and Wildcard sections repeat it.
  - **`option_lineups`**: the same rows for **every** option in `decision` (key `option,element`; `option` matches `decision.option`, plus `option_label`, `recommended`), built by `report/build._xi_rows` from each `Option.plan.gws[0]`. The recommended option's rows equal `lineup`. `engine.apply_captain_hurdle` applies the captain hurdle to every option's first GW.
  - **`wildcard_*`** (`report/build._wildcard`, from the joint plan `_chips` already solves; empty when it has no Wildcard): `wildcard_squad` (key `element`, the Wildcard week's 15 as `_xi_rows` card rows plus `kept`, `price_m` = selling price if kept else current price, `next6_xpts`, `wc_gw`), `wildcard_plan` (key `gw`, the joint plan from the Wildcard week on: chip, moves, hits, captain, xPts, bank, Bench Boost bench), `wildcard_summary` (one row: week, `now`, gain and next-best week from `chip_plan`, squad cost, bank after, sold/bought/kept, captain, vice, TC/BB weeks, gap, `gap_pts`, `runs`, `beats_later`/`later_gw`, `core`, `tossups`), `wildcard_alternatives` (key `rank`: the next `WC_ALTERNATIVES` = 5 squads by no-good cuts, `cost` in xPts against the best, out/in with pick rates).
  - **Wildcard stability** (`report/build._wildcard_stability`, 5 Dec 2026, after the manager saw the "best" squad change between runs): the chosen chip weeks are re-solved exactly (`EXACT`: gap 0.05%, ≈ 0.3 xPts); `OptInput.exclude_squads` lists the next-best squads; `WC_RUNS` (= `dashboard-data --wc-runs`, default 10) bootstrap re-runs (`pipeline.forecast(boot=rng)`: player rates and bonus refitted on each player's matches resampled with replacement, team strength on each team's; minutes and flags unchanged; seeds 1..N) give each squad player's `pick_rate` → `stability` Core ≥ 0.8 / Likely ≥ 0.5 / Toss-up, and how often the Wildcard week beats the next-best free week. First study (GW14): the next five squads were all within 0.3 xPts over GW14–23 (inside solver precision), so individual picks are ties; see HANDOFF for the core/toss-up result.
  - **Fixture rating** (`report/build.fixture_ratings`): 1 easiest to 5 hardest, quintiles across all team fixtures in the horizon of team xG for (`attack_rating`, MID/FWD) or clean-sheet chance (`defence_rating`, GKP/DEF). `fixtures_strength` carries both.
- **Local preview and browser tests:**
  - `scripts/dashboard_preview.py --data DIR --d3 d3.min.js --out page.html` wraps the page in a stub of the type (`#dash-root`, theme tokens light/dark via `?theme=dark`, a stub `dash`, each script in its own scope, no drawing inside `hidden`);
  - `tests/ui/check_dashboard.js` (Playwright, Node) checks iPhone 13, 320px, a 400px pane and 1280px desktop, light and dark: no sideways scroll, sticky nav, pill landing and scroll-spy, deep links, formation counts, bench order, ellipsis, toggles plus param, identical detail from card and row, engine diff, and the gate-failed state;
  - run it with `FPL_D3=… uv run pytest -m ui` (`FPL_UI_SHOTS=DIR` saves screenshots). Fixture datasets: `tests/fixtures/dashboard/`.
- **Refresh routine** `trig_017HWLLYxFxVKABs973LRLWN` ("FPL dashboard refresh", daily 03:23 Europe/London, a fresh session each time). It:
  1. clones the repo;
  2. restores store `ledger/*` documents to `data/ledger/` and `data/fpl/notes/*` to `data/notes/`;
  3. runs `fpl dashboard-data`;
  4. uploads each manifest file, updates or creates `datasets/<id>`, and deletes the old assets;
  5. processes `remove`;
  6. saves `ledger/gwNN`;
  7. checks follow-up runs: **routine sessions have no `create_trigger` tool**, so they can't book runs. The summary says when no pre-deadline run is booked for a deadline within 7 days (only from a complete listing of the scheduled tasks; it once claimed GW15 was unbooked when it was), or when a review is pending (`manifest.review_pending`);
  8. leads its push summary with a newly graded (or newly final) gameweek review, then the coming gameweek's decision, then the mini-league race.
- **Pre-deadline refreshes are booked in advance from an interactive session** (one-shot routines "FPL pre-deadline refresh GW<n>", deadline − 3 h, the routine prompt plus "This run is a pre-deadline refresh."). GW12–GW19 were booked on 27 Nov 2026 and GW20–23 on 7 Dec 2026. **Book GW24 onwards** (deadline 2027-02-06 13:30 UTC) in January. Pre-deadline runs pass `--final`.
- **The routine prompt is versioned in `ops/refresh_prompt.md`.** Change it there first, then update every scheduled task (daily and each pre-deadline one) from an interactive session with `update_trigger`. Its follow-up check now warns 7 days ahead when the next deadline has no pre-deadline run.

  It prefers `main` once `main` contains `src/fpl/report/ledger.py`.
- **Ledger:**
  - The store keeps `ledger/gwNN` from GW10 (reconstructed with `build_state(next_gw=10)`) onwards. The last refresh before a deadline wins.
  - `wildcard` (since 7 Dec 2026, `report/build.ledger_wildcard`): the engine's Wildcard team when it said "play now"; the review grades it as "Engine's Wildcard team". The GW14 entry's `wildcard` was patched by hand with the 05:39 squad the manager acted on (its `source` field says so).
  - Entries (`report/ledger.make_entry`) hold the recommendation, every option's in/out **and its XI/captain/bench**, `chips_now` (chip-plan rows marked "play now"), our XI/captain, the template captain, and every player's predicted xPts and start chance. Entries before 23 Nov 2026 lack the option XIs and `chips_now`; the review rebuilds option teams from the predictions.
- **Post-gameweek review** (`report/postmortem.py`, `fpl review --gw N`):
  - **When:** `cli.review_status` grades a GW **provisionally** once every fixture is (provisionally) finished and `event-status` shows bonus added for every day. It is **final** once FPL sets `data_checked`. If the current GW has finished but bonus isn't added yet, `manifest.review_pending` holds its number, so the routine can book a later run.
  - **Inputs:** the ledger entry, `event/{gw}/live`, your picks (`entry/{id}/event/{gw}/picks`: XI, captain, chip, autosubs, bench points) and transfers.
  - **Decisions:** transfers (yours vs every option, each scored with the model's XI for that squad, plus running totals over 5 GWs); captain (yours, engine, top-10k template, best in XI); starting XI (yours vs the model's XI for your 15 vs the hindsight best, via `best_xi` + `autosub`); bench; chip (Triple Captain extra, Bench Boost bench, Wildcard/Free Hit vs your pre-deadline 15, Wildcard running to GW19); planner chip advice followed or not.
  - **Players:** forecast vs actual. `underlying_points` swaps goals and assists for xG and xA, so `actual − forecast = forecast error + finishing luck`. Labels: minutes, forecast, finishing luck, as expected.
  - **Datasets:** `review_gw` (one summary per GW + `headline`), `review_decisions` (key `gw,decision,option`), `review_players` (key `gw,element`). `review` rows gain `status`; `review_summary` gains the running lessons (`postmortem.lessons`).
  - **Dashboard:** `#gw-review` block at the top of Track record, with a gameweek picker.
  - **Your call** (8 Dec 2026): `review_gw` gains `followed_transfers`, `followed_captain` and, from the manager's note, `your_choice`/`your_note`; `review_summary` gains `transfer_overrides`/`transfer_override_net` and `captain_overrides`/`captain_override_net` (`postmortem.overrides`: actual points of your call minus the engine's, in the gameweeks you went your own way).
- **Manager notes** (`report/notes.py`): the "Your call for GW n" form in `#transfers` saves `{gw, choice, note, updated_utc}` to the store document `data/fpl/notes/gwNN` (`claude.use('db')`; editors write, everyone who can open the dashboard reads), shown on the page through the saved-rows dataset `notes` (`source: {kind: "store", path: "data/fpl/notes"}`). The routine restores them to `data/notes/` and never writes them.
- **Mini-league race** (`models/league.py`, `report/league.py`; 8 Dec 2026; **not backtested**):
  - Data: `data/league.fetch_league` (standings, every manager's `entry/{id}/history`, chips, and the picks of the latest gameweek whose deadline passed; rivals' picks are public only from a deadline on). Team names only, never managers' names. About 40 requests, cached to `processed/league.json` and reused offline or on failure.
  - This gameweek: your plan and every rival's last-seen XI (captain ×2, bench out) are scored on the same `simulate` draws, so shared players cancel exactly; your hits are charged. **`RIVAL_ACTIVITY` = +1.3**: measured in this league over GW11–14 (64 manager-gameweeks without a chip), the team a rival fielded scored 1.49 xPts (SE 0.29) more than the one they last fielded, under the ledger's pre-deadline forecasts, less 0.19 hit points.
  - Rest of season: each manager's level relative to the league's gameweek mean (points − hit cost), shrunk by empirical Bayes (`form`: shrink 0.43 at GW14, week-to-week sd 11.2), plus Normal noise × sqrt(GWs left). Each option's later gameweeks add its expected points relative to the recommendation (`shift`).
  - Outputs: `decision` gains `league_p_top4`, `league_p_win`, `league_exp_rank`, `league_pick`; datasets `league_summary`, `league_rivals`, `league_swing` (your weight minus the 6 nearest rivals' average × xPts), `league_captain` (`captain_race` over the 5 best starters), `league_history` (rank and total per GW). 20,000 draws, common random numbers across options.
  - **League tie-break:** among options tied with the recommendation (`tie`), `league_pick` is the one with the best P(top 4) if it beats the recommendation's by ≥ 0.5 points of percentage; the page names it. It never overrides a recommendation the model can separate.
  - At GW14: rank 2 of 18, 6 behind first, 35 clear of fifth; P(top 4) 0.76, P(win) 0.27. The captain changes P(top 4) by under one point of percentage.
  - Not modelled: rivals' chips (listed in the table), which players they buy, auto-subs.

## Data persistence (decided by the user)
- **The `data` branch is always ONE commit.** `fpl history publish` (`history/publish.py`):
  1. fetches the tip with `--depth 1` and reads its tree, keeping other writers' files;
  2. stages the given paths (default `history/`) and `.gitignore`;
  3. writes a parentless commit and pushes with `--force-with-lease` pinned to the fetched tip, with 3 retries.
- The snapshot workflow publishes `raw/`, `deadlines/` and `README.md` the same way.
- **Never commit raw dumps:** the branch `.gitignore` ignores `external/`, `processed/` and `ledger/`.
- **New sessions:**
  ```bash
  git fetch --depth 1 origin data
  git worktree add data FETCH_HEAD   # or -B data data FETCH_HEAD
  ```
  `FPL_DATA_DIR` defaults to `./data`. Rebuild raw sources with `fpl history fetch`.
- The data branch currently holds `raw/2026-11-06/`, `deadlines/gw10/`, `history/*.parquet` (about 20 MB), `COVERAGE.md`, `id_map_report.csv` and `id_map_review.csv`.

## How to run
```bash
uv sync
uv run fpl doctor                     # every endpoint; non-zero exit on failure
uv run fpl state                      # squad, prices, bank, FTs, chips, FT self-check
uv run fpl build-tables               # current-season tables -> data/processed/
uv run fpl plan [--horizon 6]         # terminal decision report
uv run fpl review --gw N              # post-gameweek review from data/ledger/gwNN.json
uv run fpl dashboard-data --out DIR [--no-refresh-tables] [--eo-sample 0] [--no-chips] [--wc-runs 10]
uv run fpl ui                         # Streamlit what-if app
uv run fpl history fetch              # raw sources -> data/external/ (git sparse clones)
uv run fpl history build              # -> data/history/*.parquet + COVERAGE.md (~1 min)
uv run fpl history publish            # data branch, single commit
uv run fpl history report             # print COVERAGE.md
```

## How to test
```bash
uv run pytest            # offline suite; live: uv run pytest -m live
FPL_D3=path/to/d3.min.js uv run pytest -m ui   # dashboard page in Chromium (Node playwright + d3@7.9.0)
uv run ruff check .
```
- CI (`.github/workflows/ci.yml`) runs all three on every push, with Playwright 1.63.0 and d3 7.9.0 from npm.
- `tests/fixtures/` is the GW9 state of entry 1020085 (personal fields stripped; the entry's public team name remains). `tests/fixtures/dashboard/` is one GW14 `dashboard-data` run, with the team name and rank replaced by placeholders.
- `tests/test_repo.py` fails if any source or test file is gitignored. An unanchored `data/` rule once hid `src/fpl/data`; the rule is now `/data/`.
- Every model ships with a backtest; every optimizer constraint ships with a toy test (`tests/test_milp.py`).

## Conventions and guardrails
- Money is integer £0.1m.
- Rules come from `GameRules`; never hardcode what the API exposes.
- Purchase prices exclude FH GW transfers. Affordability is selling prices + bank.
- The FT replay self-check must pass. A mismatch means a rule change or top-up: set `ft_overrides`, never silence it.
- Models produce distributions. Captaincy, TC, BB and EO need variance.
- **No lookahead.** Backtests refit before each round; history priors use only seasons before the target season, and only rows before `as_of`.
- After a deadline, unplayed fixtures appear in element-summary with 0 minutes; `data/tables.py` filters them.
- Be polite to APIs (throttled clients, snapshots reused). **No bot-check circumvention** (no spoofed browser user agents).

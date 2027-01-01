# HANDOFF: FPL decision engine (entry 1020085)

Last updated 2027-01-01 (second-half chip planning and the GW19 analysis; see §3, last entry). Read with `CLAUDE.md`, which describes the system; this file covers state, decisions and next steps.

- Code branch: `claude/fpl-engine-architecture-ldhmeh`, merged into `main` with the manager's approval (7-8 Dec 2026); the routine runs `main`.
- Data branch: `data`, one parentless commit (raw/2026-11-06, deadlines/gw10, history/*.parquet).
- Dashboard: https://claude.ai/artifact/JU1PKMicRTv6Hbn9yng1PP.
- Refresh routine: `trig_017HWLLYxFxVKABs973LRLWN`.

## 1. Start a new session
```bash
uv sync
git fetch --depth 1 origin data && git worktree add -B data data FETCH_HEAD   # ./data = data branch
uv run pytest -q && uv run ruff check .                                     # all pass, clean
uv run fpl history fetch      # only if you need raw sources (data/external/, ~minutes, git sparse clones)
uv run fpl history build      # rebuild data/history/*.parquet (~1 min) if code changed
```
`data/history/*.parquet` comes with the data branch, so most work needs no fetch. `data/processed/` (current-season tables) is rebuilt by `uv run fpl build-tables`, which needs the FPL API.

## 2. Decisions and why

### Decided by the user

| Decision | Reason / user's words |
|---|---|
| **Hybrid UI.** A claude.ai Dashboard artifact for the phone, plus a local Streamlit what-if app (`fpl ui`) | The user wanted a GUI over a CLI. The dashboard is readable on a phone; Streamlit handles the interactive what-ifs. |
| **Snapshots and processed tables live on the `data` branch, not `main`** | Keeps the code history clean. |
| **The `data` branch is always ONE commit.** Each refresh writes a parentless commit and force-pushes it with a lease; sessions fetch with `--depth 1` | "Use the data branch, but keep it to a single commit — amend and force-push on each refresh instead of stacking commits, and have sessions fetch it with --depth 1. Code history on main stays clean and the data branch never grows." Implemented in `src/fpl/history/publish.py`; the snapshot workflow uses the same path (`fpl history publish --path raw --path deadlines --path README.md`). |
| **ClubElo: our own Elo plus a ClubElo adapter** | ClubElo is unreachable (see §6). `history/elo.py` is primary; `sources/clubelo.py` cross-checks only when reachable. |
| **Understat: mirror now, live later** | understat.com serves a maintenance page. The vaastav mirror has per-player Understat career files; `sources/understat.py` detects the maintenance page and reports the source unavailable. |
| **No FBref, no Opta** | FBref has dropped its advanced stats; Opta isn't free. |
| **Never commit raw dumps**; only compact parquet plus fetch scripts | User rule. The data-branch `.gitignore` covers `external/`, `processed/` and `ledger/`. |
| **Show the plan before writing files** for large features | User rule for the history layer. Follow it for comparable work. |
| **The mini-league 464118 comes first: top 4 at the least** | "I want you to become good enough to win this league and I will accept no less than top 4 ... my priority is the mini league by all means" (8 Dec 2026). Top-10k EO stays as context. |
| **Merge into `main` when needed** | "You can merge into main if you need, i approve" (8 Dec 2026). |
| **No odds API key for now** | The manager declined the credential form for The Odds API (8 Dec 2026). Don't ask again unless they raise it. |

### Decided in-session (with reason)

| Decision | Reason |
|---|---|
| `HIT_HURDLE = 1.0` xPts (`engine.py`) | A −4 must beat rolling by a margin because of model noise. |
| `CAPTAIN_HURDLE = 1.0`: keep the top-10k majority captain unless another option beats him by ≥ 1 xPt | GW10: the raw model preferred Gabriel over Haaland by a sliver, which is noise against a near-universal Haaland EO. |
| Joint chips by coordinate search over fixed-chip MILP solves (`chips/joint.py`), not the exact joint MILP | `OptInput.chip_search` is correct on toy cases but had a 13% gap after 300 s at real size (weak relaxation). The coordinate search takes about 6 min, with every solve gap < 0.1%. |
| Dashboard view choice (Formation/List) kept in the page param `squad_view`, not localStorage | The Dashboard type forbids browser storage, cookies and network in page code. Whether params survive a reload is **unverified**; the fallback is the link `#squad-list` |
| Both squad views render the same `squad` rows; model fields merged into them by `report/build.build(squad_rows=…)` | The user asked that List and Formation never disagree. "Engine's pick" uses `lineup` rows with the same field names |
| Fixture difficulty = our own 1–5 quintile rating (`fixture_ratings`): attack = team xG for (MID/FWD), defence = clean-sheet chance (GKP/DEF) | No FPL FDR (CLAUDE.md rule). Quintiles are over all team fixtures in the 6-GW horizon |
| Team colours: a two-colour dot per club (`TEAM_COLORS` by team `code`) | The user asked for our own styling, with no FPL logos, kits or copied assets |
| Renamed anchors: `#this-gw`→`#transfers`, `#chip-gain`→`#chips`, `#chips`→`#chip-status`, `#transfers`→`#ft-history`, `#team-now`→`#team` | The user's examples (#transfers, #chips) should land on the decision sections. Old ids are aliased in the hash handler |
| Ledger stored in the artifact store (`ledger/gwNN`), restored by the routine | The container is ephemeral. The store survives, and `data/ledger/` is gitignored. |
| GW10 ledger entry reconstructed with `build_state(next_gw=10)` | The ledger started after the GW10 deadline. The reconstruction is the pre-deadline view: Barry for N.Jackson +2.09, C Haaland, VC Gabriel. |
| Element-summary rows: keep only finished or provisionally finished fixtures | After a deadline FPL lists that GW's fixtures with 0 minutes. This once corrupted minutes and form (fixed in `data/tables.py`, commit 56fac06). |
| `.gitignore` uses `/data/` (anchored) plus the `tests/test_repo.py` guard | An unanchored `data/` hid `src/fpl/data`. |
| Master player key = FPL `code`; Understat linked via `id_overrides.csv` → vaastav `id_dict.csv` → candidate scoring | `code` is stable across seasons and native in Core-Insights. |
| Name score: a one-token subset scores 0.6 (was 1.0) | Surname-only web names over-matched namesakes. |
| Canonical xG/xA: Understat > Core-Insights > FPL, all rescaled to FPL's scale per position (`baseline.source_scales`) | Understat xG runs about 20% higher than Opta/FPL. Mixing sources unscaled biases career rates. |
| League factors estimated from movers (`baseline.league_factors`), not assumed | The user asked for estimated, not assumed, adjustments. Only RFPL is thin (2 movers, shrunk). |
| Opponent adjustment by Elo slope β = 0.75 (`baseline.opponent_slope`, estimated) | History is put on a neutral-opponent basis; the forecast re-applies the fixture through the team model. |
| Split gate: BH on **exact Poisson tail p-values of the raw O vs E**, size from the **EB-shrunk** effect, se² = 1/(E + 0.5) | Three fixes in turn: the wrong se² formula; BH on shrunk z double-counted multiplicity; normal p-values were badly anti-conservative at small E. Now silent on noise; precision 0.98 at 12 matches per split and 0.91 at 30. |
| History prior is **not** in production until it passes the adoption gate (CLAUDE.md, Judgment layer) | Backtest gate rule: no model feeds the optimizer before it beats the baselines. |

## 3. Status

### Done and verified
- **Engine:**
  - all current-season models, the MILP and the engine, with toy tests for every constraint;
  - the gate in `report/build.model_health` (xPts GW4–9: MAE 1.70 vs 1.89, Spearman 0.56 vs 0.48; minutes Brier 0.124 vs 0.149).
- **Dashboard and ledger:**
  - the dashboard is live, refreshed daily by the routine; the ledger holds `ledger/gw10` and `ledger/gw11`;
  - `fpl review --gw N` works on fixtures.
- **History build** (`fpl history fetch && fpl history build`, ~1 min):
  - `player_match` has 303,031 rows; COVERAGE.md is on the data branch under `history/`;
  - ID map: 1,212/1,213 Understat players linked, ≥ 99.8% of PL minutes 2020-25, scorer-only links agree with id_dict 766/766;
  - our Elo vs Core-Insights Elo 2025-26: r = 0.921, Spearman 0.945, 380/380 matches.
- **Judgment estimates:**
  - source scales: xG DEF 0.822, MID 0.834, FWD 0.789, GKP 1.245; xA 0.539–0.777;
  - league factors: Bundesliga 0.823, La Liga 0.970, Ligue 1 0.847, Serie A 0.852, RFPL 0.902.
- **Rate-level backtest, 2024-25** (`rate_backtest`): the blend cuts deviance about 25–29% (xG) and 16–20% (xA) vs current-only.
- **Tuning grid finished** (12 sets: hl {365, 730} × κ {0.5, 1, 2} × k_max {20, 60}; `scripts/research/tune_baseline.py`). Score = blend/current deviance, xG + xA:

  | hl | κ | k_max | xG blend | xA blend | score |
  |---|---|---|---|---|---|
  | 365 | 2.0 | 60 | 0.17999 | 0.10288 | 1.5101 |
  | 365 | 2.0 | 20 | 0.18036 | 0.10284 | 1.5113 |
  | 365 | 1.0 | 60 | 0.18030 | 0.10331 | 1.5147 |
  | 365 | 0.5 | 20 (code default) | 0.18163 | 0.10435 | 1.5280 |

  Current-only: xG 0.25211, xA 0.12922. Higher κ keeps helping and κ 2.0 is the grid edge, so the optimum isn't bracketed yet. Earlier `tune.py` runs also covered hl 180 (worse).
- **Data branch:** a single commit, verified with `git rev-list --count origin/data` = 1 after `fpl history publish`.
- **Tests:** 72 offline tests pass; ruff is clean.

### Built but untested or not yet exercised
- **Snapshot workflow publish step** (`fpl history publish --path raw --path deadlines ...`): it has never run in Actions, because scheduled workflows run only from `main`, which isn't merged. `publish()` has been tested in one real local publish only.
- **`backtest/past_season.py`** (`season_tables`, `team_prior_for`) and `scripts/research/season_backtest.py`: written; the 2025-26 full-season run hasn't completed.
- **`context.ramp_up_curve`:** not run on real data, not used by any model.
- **`splits.signals()`:** the gate is tested on simulated data only. No signals dataset exists, and there's no `upcoming_attack_xpts` builder.
- **Live adapters:** `sources/understat.py` live paths (site down) and `sources/clubelo.py` (unreachable).
- **ID map after the name-score change:** the 0.6 one-token rule is unit-tested, but `fpl history build` hasn't been rerun since, so the published `id_map*.csv` may predate it.
- **Routine:** it has never run with the history layer; its prompt doesn't fetch `history/`.
- **History-prior plumbing:** `models/xpts.fit_rates(train, prior=...)` and `backtest/xpts.predictions(..., rate_prior_fn=...)` are wired and run, but `pipeline.forecast` doesn't use them.

### Dashboard nav + formation view (2026-11-09)
- **Done and verified:**
  - store page `files/index.html` written (version 6), from the repo copy `src/fpl/ui/dashboard_page.html`; `dash/params` set to `{squad_view: "formation"}`;
  - `uv run pytest -m ui` passes (Playwright via Node at 390/320/400/1280px, light and dark).
- **Not yet verified on the live dashboard:**
  - the type's `check` report: no `data/users/me` `check` document existed right after the write, because nobody had the page open. Read it after the user opens it;
  - whether `squad_view` survives a reload;
  - the real shell's scroll container: the sticky nav and scroll-spy were tested only in the local harness.
- **Live data:** the refresh routine must run once with this branch so `squad`/`lineup` carry the new fields. Until then cards show "—" for xPts, with no ratings, C/V badges or engine tags.

### Line-up popup for every transfer option (2026-11-21)
- **What it is:** each row of the options table (#transfers) has a Line-up button; the lede has "See the line-up". Both open `#option-xi` with that option's XI, captain and bench.
- **Data:** new dataset `option_lineups`. The captain hurdle now applies to every option's GW1 plan.
- **Verified:**
  - store page written (version 7);
  - `pytest -m ui` passes at 390/320/400/1280px, light and dark;
  - every option's popup matches its rows; the recommended one equals `lineup`.
- **Not verified:** `showModal()` inside the real dashboard shell; the page falls back to an in-place panel if it throws.

### Post-gameweek review (2026-11-23)
- **What:** `report/postmortem.py` re-grades every decision of a finished GW on actual points (see CLAUDE.md, "Post-gameweek review"). It's graded provisionally once bonus is added, so the GW11 review is due in the 24 Nov 03:23 UK refresh.
- **Verified:** on GW10 (final): you 59 (average 55), best possible 74, captaincy gap 9. The recommended Barry for N.Jackson move's model XI would have scored 69 against your 59.
- **Routine:** prompt updated 27 Nov 03:09 UTC with the user's approval. Step 3a notes the reviews already stored. Step 8 books "FPL post-gameweek review GW<n>" at 10:00 UK when `manifest.review_pending`. Step 9 leads the push summary with a newly graded or newly final gameweek.
- **GW11 review (final):** 44 points against an average of 35; best possible 54 (7 of the 10 lost to the captaincy: Haaland 2, Calvert-Lewin 9). Forecast error −0.2, finishing luck −10.5.
- **Chip planner:** `CHIP_DECAY = 1.0` since 21 Nov (see CLAUDE.md, Engine design, "Chips").

### Goalkeeper cover and chip-aware transfers (2026-11-27)
- **Prompted by the user:** why sell Raya (doubtful, 50%) rather than Dubravka (TOT backup, 0 minutes all season)?
- **Three gaps found and fixed:**
  - a bench GK was worth 2% of his xPts, with no auto-sub cover;
  - options were de-duplicated by purchases only, which hid "Dubravka → Lammens";
  - the transfer horizon (6 GWs) stopped before the GW18 Bench Boost.
- **Fixes:** see CLAUDE.md, Engine design, "MILP". Toy tests in `tests/test_milp.py`.

### Routine follow-ups (2026-11-27)
- **Finding:** routine sessions have no `create_trigger` tool. Step 8 of the daily refresh (booking the pre-deadline run and the post-GW review fallback) never worked from a routine.
- **Fix:**
  - pre-deadline one-shots for GW12–GW19 booked from this session (GW12 at 27 Nov 15:30 UTC … GW19 at 1 Jan 15:30 UTC);
  - step 8 now only reports a missing booking or a pending review.
- **Next:** book GW20+ before 5 Jan 2027.

### Same-match correlation (2026-11-27)
- **Prompted by the user:** do the xPts account for players facing each other (Van Hecke v Le Fée, Gabriel v Haaland)?
- **Answer:** expected points add up whatever the correlation, so picks are unaffected; correlation only changes the spread.
- **Built:** `simulate_joint` (one score per match), `engine.team_risk` (range and top-10k gain per option), a backtest in `model_health`, popup lines and wide-screen columns. Details: CLAUDE.md, Engine design, "Same-match correlation".
- **Result:** the shared score covers team totals slightly better (0.72 vs 0.70, target 0.80) but scores slightly worse on CRPS (7.11 vs 7.02), so the near-tie note stays off.
- **1 Dec: bonus, saves and cards now drawn.** Coverage is 0.80 for the shared score vs 0.78 independent, on target. CRPS is still 7.08 vs 6.95 (worse in 7 of 9 rounds), so the note stays off.
- **Next:** model the three-bonus-per-match limit, by ranking simulated BPS within each match (needs every player of the match in the rows). Then re-run the gate.

### Minutes model v2 (2026-12-05)
- **Prompted by the user:** Bogle (7 straight starts, missed one midweek game) dropped to 36% to start.
  - **The asks:** don't overreact to one missed game by a consistent starter; do worry about a deputy whose injured starter has just returned, unless the deputy is playing well.
- **Finding:** on average v1 wasn't overreacting. A regular with 0 minutes last match starts next only about 27–34% of the time, because most such misses are injuries. v1 just couldn't tell a cleared flag (60% start next) from a never-flagged drop (16%).
- **Built:**
  - `data/minutes_data.py`: last season's matches plus per-GW flag snapshots from Core-Insights, over HTTPS and cached;
  - `data/features.minutes_context`: flags, one-off misses, rivals for the place;
  - v2 in `models/minutes.py` and `pipeline.forecast(minutes_data=…)`;
  - `backtest/minutes.slices`, and a model-health row against v1.
  - Details: CLAUDE.md, Engine design, "Minutes (v2)".
- **Result:**
  - Brier 0.113 vs 0.125 (2026-27) and 0.111 vs 0.122 (2025-26);
  - xPts MAE 1.62 vs 1.67, Spearman 0.62 vs 0.58;
  - live: Bogle 0.36 → 0.78, Calafiori 0.26 → 0.64, Van Hecke 0.62 → 0.76.
- **Next:**
  - a finer position for the rivals feature (left/right/centre, e.g. from Core-Insights lineups);
  - cup and European minutes for rotation.

### Wildcard section and players to avoid (2026-12-05)
- **Prompted by the user:** "you still don't have a section showing me a proposed lineup for the wildcard on the page"; and "ideally I wouldn't like Lammens as the backup keeper when Man United are terrible at the moment".
- **Built:**
  - `report/build._wildcard`: the joint chip plan `_chips` already solves is no longer thrown away. Its Wildcard week becomes `wildcard_squad` (the 15 as pitch-card rows), `wildcard_plan` (week by week from the Wildcard on) and `wildcard_summary`. All three are model datasets (removed when the gate fails).
  - Page section `#wildcard` (nav pill "Wildcard"): headline, pitch (XI + bench in auto-sub order, "New" tags), squad table, plan table; a "Wildcard now" line under the This-gameweek options when it is "play now".
  - `prefs.toml` + `fpl/prefs.py`: `avoid = ["Lammens"]`, applied as `OptInput.banned` in the options and the chip planner; listed in `assumptions.avoided`.
- **Deviation from the plan:** the Wildcard cards are static, like the option popup's: the `#player-detail` panel is bound to the Squad section and its own players, so tapping a Wildcard card does nothing.
- **Next:** make the detail panel work for any player (it would need the `players` dataset rows rather than `squad`).

### Wildcard stability (2026-12-05)
- **Prompted by the user:** "each time you've re-run the wildcard you've given me different 'best' options… this seems very inconsistent to make a decision on."
- **Cause:**
  - inputs changed between runs (minutes v2, the keeper restriction, overnight data);
  - the chip planner's 0.5% tolerance (≈ 2.7 xPts) let the squad wander;
  - near-ties underneath.
- **Built:**
  - `OptInput.exclude_squads` (no-good cuts on a whole squad);
  - `pipeline.forecast(boot=rng)` (rates and team strength refitted on resampled matches);
  - `report/build._wildcard_stability`: an exact re-solve, 5 alternatives and `--wc-runs` re-runs. Pick rates and Core/Likely/Toss-up go on the `#wildcard` cards and table; a "How firm is this squad?" note and a "Close alternatives" table;
  - `_chips` gap 0.005 → 0.001.
- **Study** (20 re-runs, chips fixed at WC14/TC16/BB19; scratch `stab/` scripts, not in the repo):
  - WC14 beats WC15 in 20/20 runs (0.7–8.3 xPts, median ≈ 3.5).
  - Core: Gabriel 90%, Haaland 90%, Groß 80%, Barry 80%. Likely: Raya, Silva 70%; Gibbs-White 65%; Barnes 55%; De Cuyper 50%. Toss-ups: Hill, Isak 45%; Tavernier 25%; Rudoni 20%; Verbruggen 15%; Thomas 5%. McGinn and Calvert-Lewin 50% each.
  - The next 7 squads cost 0.03–0.28 xPts, inside the exact solve's ±0.3.
  - GW14 captain varies across runs (Haaland, B.Fernandes, Calvert-Lewin, Gabriel).
- **Next:**
  - apply the same pick-rate treatment to captaincy and to the weekly transfer options;
  - consider ranking by bootstrap mean objective rather than the point estimate.

### Audit fixes after the GW14 Wildcard (2026-12-07)
Context: the manager played the engine's GW14 Wildcard and scored 51; not playing it would have scored 57, and the engine's own Wildcard team 47 (`fpl review --gw 14`). An audit of the whole project followed. What changed:
- **Ties are measured, not guessed.** Each transfer option is re-scored on the bootstrap forecasts; an option the recommendation beats in fewer than 80% of re-runs is labelled a tie (`decision.beat_share`, `tie`; `assumptions.tie_rule`).
- **Final vs provisional advice.** Only the pre-deadline run (`dashboard-data --final`) marks advice final. The page says "provisional" before that, and "the final run has not published" when it is more than 30 minutes overdue.
- **Chip timing is labelled "Not backtested"** in Model health, the chip plan and the Wildcard section. It is the largest open gap (see §5).
- **The engine's Wildcard team is stored in the ledger and graded** in the review.
- **Bonus-cap hypothesis rejected** (built, tested, no CRPS gain, reverted). The team-range gate (`risk_ok`) still fails, cause unknown.
- **New report-only `xrate` baseline**: the model beats it (MAE 1.62 vs 1.77, Spearman 0.62 vs 0.51, GW4–14).
- **Operations:** CI workflow; routine prompt versioned in `ops/refresh_prompt.md` and applied to all scheduled tasks; GW20–23 pre-deadline runs booked; follow-up check warns 7 days ahead.
- **Clean-up:** `chips/planner.py` removed (`CHIP_LABEL` now in `chips/joint.py`); a dashboard grid bug fixed at its root (`.hb-card` tracks `minmax(0, 1fr)`).
- **Observed, not fixed:** team-strength clean-sheet Brier is slightly worse than naive on GW12–14 (0.181 vs 0.175; 60 matches).

**Open, in priority order:**
1. Chip and Wildcard timing backtest on 2025-26 via `backtest/past_season.py`, then gate chip advice on it.
2. Merge https://github.com/leopapadopoulos6/fpl-tool/pull/1 into `main` (the manager's call) so the snapshot workflow runs.
3. Resample minutes in the bootstrap (pick rates and ties are optimistic without it).
4. Free Hit in the joint planner before set 2 (GW20+).
5. A track record vs the top-10k average.
6. Book GW24+ pre-deadline runs in January.

### Mini-league race, your call, one decision (2026-12-08)
- **Mini-league race** (`data/league.py`, `models/league.py`, `report/league.py`, `#league`): P(top 4), P(win) and expected place per option; rivals table; points-gap chart; players that swing the race; captain by league odds. Rivals' pre-deadline moves are a measured +1.3 points (GW11-14, 64 manager-gameweeks). At GW14: 2nd of 18, P(top 4) 0.75, P(win) 0.26. **Not backtested.** The league only breaks ties (`league_pick`).
- **Your call:** a note form on the page saves `data/fpl/notes/gwNN`; the routine restores notes, and the review shows your call, whether transfers and captain followed the engine, and a running tally of your overrides (Wildcard/Free Hit weeks excluded; GW14 counts as followed, since the engine's Wildcard team was played).
- **One decision:** when the chip plan plays the Wildcard this gameweek it becomes option 0 and the recommendation (`wildcard_decision`), with line-up, captaincy and squad roles following it. First relevant at GW20 (set-2 Wildcard).
- Routine prompt: restores notes; adds the league to the summary; no "not booked" claim without a complete listing.

**Open, in priority order (replaces the list above):**
1. Chip and Wildcard timing backtest on 2025-26 (the GW20 Wildcard call depends on it).
2. Backtest the league race: replay GW8-14 with last-seen rivals and compare P(beat) with outcomes.
3. Rivals' chips in the race (FH/BB/TC left, by expected timing).
4. Team news: no reliable free predicted-line-up API found; the minutes model uses FPL flags only.
5. Book GW24+ pre-deadline runs in January.

### Triple Captain question and the promoted-team prior (2026-12-11)
The manager asked whether to play the set-1 Triple Captain in GW15 (Haaland v Chelsea) rather than the planned GW16 (v Hull), "as Chelsea concede a lot more goals than Hull".
- **Model:** Haaland 5.9 xPts v Chelsea, 6.4 v Hull (P(10+) 18% vs 21%). The 0.5 gap is inside the tie band, and chip timing is not backtested. Answer given: near coin flip, slight lean GW16.
- **Goals vs xG conceded:** Chelsea 1.71 GA/game but 1.53 xGA; Hull 1.00 GA but 1.46 xGA. On 40 PL team-seasons (2024-25 Understat sums, 2025-26 Core-Insights), first-14-game xGA predicts later GA (r 0.70), actual GA does not add to it (r 0.40 alone, coefficient ≈ 0 jointly), and the GA − xGA gap does not persist (slope ≈ 0). Script: none committed (scratch analysis).
- **Finding for the model:** on this season's data alone the two defences rate equal (City λ 1.70 v both). Hull's weaker rating comes entirely from the promoted-team prior (relegated-team mean, dfn −0.136), which ridge 100 barely moves after 14 games (−0.118). **Open:** backtest a lighter prior for promoted teams (e.g. a smaller ridge or a decaying prior weight for promoted sides) on 2025-26; adopt only if the team-strength backtest improves. The manager was offered this and has not answered.
- The manager's actual GW15 choice is not recorded here; check the GW15 review.

### Self-hosting direction (discussed 2026-12-15/16; nothing built, no decisions final)
The manager wants the tool self-hosted on their home lab, because finding this chat and the dashboard artifact among their other claude.ai chats is inconvenient. They said "No decisions made"; what follows is the agreed direction, to be confirmed before building.
- **Shape:** a **live** copy at home running `main`, with Claude sessions as the **test** side (new ideas, self-audits, competing test branches run in parallel and graded against live on real gameweeks before promotion). Promote by an approved release tag, not by auto-pulling `main`; no deploys in the 24 h before a deadline.
- **Both dashboards:** the manager wants the dashboard in **both** places: at home (live) and on claude.ai (to visualise tests). Agreed rule: the same page file in both; home is the single owner of accumulating state (forecast ledger, notes, league cache); the claude.ai copy becomes a clearly labelled TEST view fed by test-branch runs.
- **Wrapper:** the page needs a standalone shell outside claude.ai that supplies what the Dashboard type supplies (`dash.data`/draw/params/links, theme tokens light/dark, d3, and a notes save endpoint). `scripts/dashboard_preview.py` is a test stub of exactly this; the production version is new work.
- **UI branch:** the manager wants a branch for dashboard customisation that merges into `main` only when checks pass. Needs a written **data contract** (every dataset and field): CI checks the engine output matches it and the page reads only listed fields, plus the existing browser checks on fixture data and a real recent run.
- **Database:** recommended **PostgreSQL in its own LXC** (several writers: live plus parallel test branches; per-branch read-only roles on live data; network-reachable; pg_dump backups). Alternatives weighed: DuckDB (fast analytics, single writer), SQLite (simplest, single writer), parquet files (today). Start collecting soon: the API serves current state only, so as-of-deadline prices, flags, news, set-piece order, top-10k EO and rivals' teams exist only if saved. Every new ingredient still has to pass the backtest gate.
- **Storage estimate (measured):** history 20 MB (+3 MB/season); current tables, ledger, notes, reviews < 1 MB (+5 MB/season); one dashboard run 0.3 MB (~150 MB/season per branch); raw API snapshots 1–6 MB/day (~2.5 GB/season if all kept, ~250 MB if one per deadline); Python env 0.6 GB per checkout. A 32 GB container lasts years; 64 GB is generous.
- **Sizing:** `fpl plan` peaked at 542 MB RSS, 61 s on 4 cores. Suggested container: 4 cores, 4 GB RAM.
- **What-if app** (`fpl ui`, Streamlit): smoke-tested 2026-12-15, loads GW16 with no errors. Port 8501, health `/_stcore/health`; needs a daily `fpl build-tables` timer because it only builds tables when missing. Env: `FPL_TEAM_ID`, `FPL_LEAGUE_ID`, `FPL_DATA_DIR`; no secrets. Outbound only: fantasy.premierleague.com, raw.githubusercontent.com, github.com.
- **Access:** VPN-only, by IP first; no port forwards and no public DNS changes. Not public (no login; every action runs the solver; personal and league data). Not static hosting (the Python solver runs for minutes). An internal hostname on a `.dev` domain needs valid HTTPS (HSTS preload) via DNS-01: defer; the lab project owns that choice.
- **Notifications:** failure-only plus one pre-deadline line. A dead-man's switch (e.g. healthchecks.io) for runs that never report, and ntfy.sh (random topic, no personal data) or Pushover for "run/gate failed" and the final advice.
- **Boundary with the Home Network project:** the FPL repo states what the tool needs in a `docs/DEPLOY.md` contract (to be written); the manager's separate Home Network project decides how the lab provides it. Never put IPs, router steps or other lab specifics in this public repo; never have the lab project edit FPL code. Routine FPL changes need no lab involvement once the box upgrades itself from approved releases.
- **Privacy:** this repo and its `data` branch are public. Notes, rivals' team names and live outputs must go to private storage, not here.

### Moving to a dedicated FPL project (2026-12-16)
Recommended to the manager: do future FPL work in a new Claude Code project attached to this repo and the saved cloud environment **"FPL"** (allowed hosts: fantasy.premierleague.com, understat.com, clubelo.com, api.clubelo.com, github.com, raw.githubusercontent.com, codeload.github.com; env var `FPL_TEAM_ID`; no setup script). First message there: "Read CLAUDE.md and docs/HANDOFF.md, then continue." Nothing else moves: the scheduled refreshes (daily `trig_017HWLLYxFxVKABs973LRLWN`, pre-deadline GW16–23) and the dashboard artifact belong to the account, not to a session. The migration to the home lab is that project's first task, with the Home Network project handling the lab side. One project covers development, migration and maintenance; don't split them.

**Open, after the move:**
1. Confirm the self-hosting direction with the manager, then write `docs/DEPLOY.md` (the contract) and the data contract for datasets.
2. Database schema and collectors for as-of-deadline data (start early; it can't be backfilled).
3. Standalone dashboard wrapper with a notes endpoint; TEST label for the claude.ai copy.
4. Promoted-team prior backtest (above).
5. Items 1–5 of the 2026-12-08 list still stand.

### GW19 decisions and second-half chip planning (2027-01-01)
- **GW19 questions (no code):** João Pedro, Wirtz, Barnes, Isak, Thiago, Alysson and funding sales, all scored as scenarios with the Bench Boost fixed in GW19 and the mini-league race (rivals' real teams, Free Hit teams swapped back to GW17). The deciding input turned out to be **Barry's start chance**: minutes v2 gave him 0.61 after one 11-minute sub appearance in GW18 (he started GW1–17; Everton started no forward that day). At 0.61 the Isak plan led (+2.8); at 0.92 keeping Barry led and the Isak plan fell to −1.6. The manager judged him still the starter. Final advice: Jacquet → Hincapie, Rudoni → McGinn, Tavernier → Szoboszlai with the Bench Boost (top-4 56.0%).
  - Lesson for minutes v2: a single rest day for a nailed starter in a congested festive run costs him ~0.3 of start chance. `congested_miss` exists but did not catch an 11-minute sub appearance (not a 0-minute miss). Worth a slice in the minutes backtest.
- **Career finishing, measured:** on 997 past player-seasons, predicting goals as xG × (career G + a)/(career xG + a) beats xG alone out of sample, best at a ≈ 80 xG (Poisson deviance 0.796 vs 0.813, −2%). Finishing repeats, weakly: a career over-performance counts about halfway at 80 career xG. Effects over six GWs: Haaland +1.2, Barnes +0.6, Rogers +0.6, Calvert-Lewin −1.5 (1 of 10 seasons above xG). Not in the engine; a candidate for the xPts backtest gate (scripts were scratch, not committed). Gap: careers before a player's PL move are missing unless a vaastav Understat career file covers them (Barry, Thiago, Wirtz).
- **Second-half chip planning (committed):** `chips/holding.py` and `report/build._chips` plan set 2 from GW20 with an 8-GW lookahead, search the Free Hit only when a blank or double is in range, and **hold** chips whose best week does not stand out (see CLAUDE.md, Chips). First run (GW20–30 from the post-GW19 squad): nothing stands out, all four held. Dashboard `#chips` now shows the set in play, a one-line headline, Advice and Why-hold columns.

## 4. In progress: exactly where it stopped
1. **History-prior adoption gate.**
   - Current-season backtest, 2026-27 GW4–9, with code-default params (365, 0.5, 20), via `scripts/research/current_season_backtest.py`:
     - MAE 1.7044 → 1.7001 (better);
     - Spearman 0.5616 → 0.5613 (worse by 0.0003, so the gate **fails** on Spearman);
     - top-20 4.29 → 4.42; bias −0.047 → −0.072.
   - The tuned params (365, 2.0, 60) have **not** been tried at the xPts level.
   - The 2025-26 full-season run has **not** been done.
2. **Tuning:** the 12-set grid is done (above). Next, extend κ to {3, 5, 8} and k_max to {60, 120}.

## 5. Next steps, in order
1. **Rebuild cached events:**
   ```bash
   uv run python scripts/research/build_events.py
   ```
   This writes `data/research/ev.parquet`, ~15 MB, from `data/history/player_match.parquet`.
2. **Extend the grid:** edit the `grid` in `scripts/research/tune_baseline.py` to `(365,) × (2, 3, 5, 8) × (60, 120)`, run it, and pick by score.
3. **2025-26 full-season backtest**, best params, with and without the prior:
   ```bash
   uv run python scripts/research/season_backtest.py 365 <κ> <k_max>
   ```
   - Needs `data/external/vaastav` (`fpl history fetch`) and FPL API access for `GameRules`.
   - Reports overall, by position and by GW4–10 vs GW11–38.
   - Needed for the no-lookahead check: `prior_fn(ev, "2025-26", ...)` uses only seasons before 2025-26 and rows before `as_of`.
4. **Current-season backtest** with the same params:
   ```bash
   uv run python scripts/research/current_season_backtest.py 365 <κ> <k_max>
   ```
5. **Adoption gate:** MAE **and** Spearman must improve on both (3) and (4). If they pass:
   - set the `BaselineParams` defaults;
   - wire `integrate.prior_fn` into `pipeline.forecast` → `fit_rates(prior=...)`, behind a flag in `report/build.py`;
   - add with/without rows to the `model_health` dataset.

   If they fail, record it in `model_health`/`assumptions` and leave production unchanged.
6. **Rerun `uv run fpl history build`**, check `id_map_report.csv` (≥ 99% of PL minutes 2019-25) and `id_map_review.csv`, then `uv run fpl history publish`.
7. **Signals dataset:**
   - build `upcoming_attack_xpts` from `pipeline.forecast` (goal + assist xPts per fixture, keyed by code / venue / opponent / is_home);
   - run `split_effects` → `shrink_and_test` → `signals`;
   - add a dashboard section showing n, minutes, observed/expected and Δ xPts (CLAUDE.md output rule).
8. **Minutes model:**
   - add congestion features (Core-Insights cup/European minutes in the previous 3–7 days) and `ramp_up_curve` games-back;
   - keep each only if P(start) Brier improves (`backtest/minutes.py`).
9. **Routine prompt** (`update_trigger` on `trig_017HWLLYxFxVKABs973LRLWN`): make `git fetch --depth 1 origin data` and use `history/`, needed only once step 5 or 7 lands.
10. **Done (8 Dec 2026): merged to `main`.** Still to check: that a scheduled snapshot run has published and that `data` stays at one commit.
11. **Grade GW10** once `event-status` shows `bonus_added` and scores are locked: `uv run fpl review --gw 10`. The routine also does this.
12. **Retry the live adapters** (Understat, ClubElo) when reachable; they'd fill 2025-26+ Understat and give an external Elo check.

## 6. Known issues, data gaps, open questions
- **Model weaknesses:**
  - GKP ranking is the weak spot (Spearman 0.41 vs 0.45 baseline).
  - Chip plan is provisional: it depends on the horizon's xPts (to GW19+4), and late-horizon fixtures carry little signal.
- **Understat coverage:**
  - no Understat data for 2025-26+; recent seasons rely on Core-Insights and FPL xG;
  - pre-2021 Understat careers exist only for players who appear in a 2021-25 `understat/` folder; players who left the PL before 2021 have FPL-only history;
  - pre-PL careers of players who joined in 2025+ are missing.
- **Core-Insights:**
  - the 2024-25 layout differs and isn't fetched;
  - Elo is sparse for 2026-27 (we use our own);
  - cup and European rows have no opponent Elo, so they're unadjusted.
- **Elo:** non-PL pools are partial (only matches with a linked player), so non-PL Elo is less accurate.
- **Assists:** FPL assists exceed official by about 23% on overlapping rows. Both are kept (`assists_fpl`, `assists_official`); FPL scoring uses `assists_fpl`.
- **`team_season` xG:** comes from mixed sources by era (FPL sums 2022+, Understat player sums 2021-22, Understat team files 2019-21), so the level differs by era.
- **Config:** `FPL_TEAM_ID` wasn't set in the session environment that built the layer; config falls back to `FPL_ENTRY_ID`, then 1020085.
- **Open questions for the user:**
  - confirm the self-hosting direction (§3, last entries);
  - test a lighter promoted-team prior? (offered 2026-12-11, unanswered)

## 7. Environment constraints (cloud container)
- **Network:**
  - Egress goes through an HTTPS-CONNECT-only proxy. **Plain HTTP fails (405)**, so HTTP-only APIs are unusable.
  - **GitHub:**
    - github.com web pages (HTML) are blocked; the REST API works through `gh api`;
    - the git protocol (clone/fetch/push) and raw.githubusercontent.com work, so sources use sparse, blob-filtered git clones (`history/sources/gitsparse.py`);
    - GitHub actions in-session: the built-in GitHub MCP tools were retired (Dec 2026); use `gh api` REST (e.g. `gh api repos/{owner}/{repo}/commits/{sha}/check-runs`). `gh` porcelain (`gh pr`, `gh repo view`) fails because GraphQL is refused.
  - **understat.com:** reachable, but every URL (incl. robots.txt) returns the "We will come back soon" maintenance page.
  - **ClubElo:**
    - `api.clubelo.com` is HTTP-only (HTTPS fails: DNS or connection reset);
    - `clubelo.com` is behind a Cloudflare JS challenge. **Don't bypass it.**
  - **Other blocked sites:** premierleague.com, fantasyfootballscout.
  - **FPL API:** works. Use the throttled `FPLClient`; snapshots go to `data/raw/<date>`.
- **Policy:** requests with a spoofed browser user agent were denied as bot-check circumvention. Use the default client UA, never a browser UA.
- **Container:**
  - ephemeral: it restarts and loses `data/external`, `data/processed` and the scratchpad, so commit or push anything that matters;
  - 4 CPUs (the tuning grid runs with `Pool(4)`, about 2 min per parameter set);
  - scheduled GitHub workflows run only from the default branch (`main`).
- **Dashboard artifact rules:**
  - Dashboard type: text goes in the HTML; values go in `data-draw` elements fed by datasets.
  - After writing the page, read the store's `data/users/me` `check` document.
  - The routine is the single writer of datasets.

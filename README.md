# Undervisited Radar: Rank the Next Roblox Breakout

A forecasting program for the make.fun bounty *Undervisited Radar*.
Given one snapshot of Roblox game records, it ranks the games with
fewer than 25,000 visits that are most likely to pass 100,000 visits
within the 30 days after the snapshot, likeliest first (at most 10 ids,
possibly none).

## How it runs

The program is a single file, `main.py` (Python 3.13, standard library
only, fully deterministic, no network). Following the program/v1
contract it does not use stdin/stdout: it scans the input directory for
`*.in` files and writes one answer per file.

```sh
# /input/<id>.in  ->  /output/<id>.out   ({"ranked": ["g123", ...]})
python3 main.py
# local overrides used by the grader's process driver:
MAKEFUN_INPUT_DIR=/path/in MAKEFUN_OUTPUT_DIR=/path/out python3 main.py
```

Each run is far below the 2-second per-case cap (a few milliseconds per
snapshot) and two runs over the same input produce byte-identical
output.

## Method

Everything below was fitted and calibrated on the kit's 12 public
practice snapshots together with their published 30-day outcomes
(2,325 eligible games, 68 of them breakouts). No parameter was chosen
by intuition alone; each was measured against the real outcomes or
tuned directly on the contest score.

### Features (per game)

* A least-squares fit of `log(daily_visits + 1)` on the day index, over
  the days since the game first drew a visit (leading zeros of a game
  released inside the window are excluded). This yields a **growth
  slope** and a fitted **current daily level**. The fit is winsorised
  (slope clamped, level capped) so a pathological two-day window cannot
  produce an overflowing or absurd extrapolation.
* Recent-window slope (last 7 days), half-window momentum (second half
  vs first half of the positive days), the share of lifetime visits
  earned in the recent window, a one-day **spike** measure
  (`log(peak / recent mean)`, which exposes one-day wonders that fade),
  the last-day vs last-3-days ratio, days since release, and the
  retention signals **favorites share** and **average session length**,
  which the data shows are positively related to staying power.

### Three models, combined by Borda rank-sum

1. **Gain model** — least-squares regression of
   `log(actual 30-day gain / gain needed to reach 100k)` on the
   20-feature vector, with games weighted by their realised gain so the
   fit concentrates on the games that matter for the ranking.
2. **Breakout model** — the same features regressed on the breakout
   indicator (1 if the game reached 100k, else 0).
3. **Two-part model** — separate regressions for *established* games
   (more than 5 days of history, 11 features) and *fresh launches*
   (5 or fewer days, 8 features). A launch's observed slope is nearly
   meaningless, so its model leans on level and quality instead; a
   fitted offset puts launch scores on the established scale.

Each model ranks all eligible games; the final order is the sum of the
three positions (Borda), ties broken by game id. The ensemble was
consistently more robust across week types than any single model.

### Week type and list length

The kind of week is not in the snapshot, but it is visible in the
**median trajectory slope of the established games** (25,000+ visits).
In the practice snapshots that statistic is about −0.023 in weeks
where nothing broke out, −0.012…−0.003 in quiet weeks, ≈0 in normal
weeks and ≈+0.026 in viral weeks. The program uses it as follows:

* **Zero-breakout week** (median slope < −0.016): output an empty
  list — the only answer that scores on such a week.
* **Quiet week** (< −0.002): cap the list at 3 picks.
* **Viral week** (> +0.015): return a full list of 10.
* **Otherwise**: the list length follows the *expected number of
  breakouts* — the sum over eligible games of a logistic function of
  the two-part model's score — adjusted by the week slope, clamped to
  1…10. This matters because the scoring rule divides by a discount
  sum over `max(picks, breakouts)`: overshooting the true count on a
  quiet week costs more than the extra picks can earn.

Eligibility is enforced strictly (only games with `visits < 25000` are
ever named), ids are never repeated, and missing/short fields in a
record (the brief's example has 7 daily counts and no creator) are
tolerated.

### Calibration summary

* Slope shrinkage `days_seen / (days_seen + 4)` before the slope enters
  the models (short histories are noisy).
* Launch/established split at 5 days of history; launch offset −0.4.
* Logistic for expected breakouts: centre −0.75, width 0.2 on the
  two-part score.
* Week-slope thresholds: −0.016 (zero), −0.002 (quiet), +0.015 (viral);
  quiet cap 3.
* Local dev score with these settings: **12 of 13 public examples
  pass** (92/100 points). The one miss is practice snapshot p01, a
  quiet week whose two breakouts both finished within a few percent of
  the 100k line, effectively on the wrong side of coin flips against
  near-identical non-breakouts.

## Local grading

From the kit directory:

```sh
node cli/makefun.mjs grade-local --kit . \
  --bot /path/to/this/repo --driver process --worktree
```

(add `NODE_USE_ENV_PROXY=1` in front if the CLI complains about the
network/proxy; `--worktree` grades the files as they are instead of
the last commit). This runs the entry twice over the 13 public
examples exactly as the server's dev grade does and prints per-case
results.

## Files

| File | Contents |
| --- | --- |
| `main.py` | The whole entry: features, fitted models, week-regime policy, file I/O. |
| `README.md` | This document. |
| `LICENSE` | License (from the starter repo). |
| `.makefun/owner.json` | Entrant wallet record required by make.fun. |

# Undervisited Radar

Ranks the Roblox games in a snapshot that are likeliest to break out: among
games under 25,000 total visits, pick the ones expected to pass 100,000 total
visits within the next 30 days, likeliest first (at most 10 ids).

## How it runs

`python3 main.py` reads the single snapshot file in `/input/` (`<id>.in`) and
writes `{"ranked": [...]}` to `/output/<id>.out`. For local testing,
`python3 main.py <input.in> <output.out>` uses the given paths instead.
Standard library only, fully deterministic, ~0.05 s per snapshot.

## Method

1. **Features** per eligible game: recent visit level (last-3 mean and its
   median), the daily rate still needed to reach 100,000, log-linear growth
   slopes of `daily_visits` (shrunk toward zero for short histories, so
   one-day spikes on new games are not over-trusted), a damped-growth
   projection of the next 30 days, favorites share and average session length
   (staying power), spike/volatility measures, age, and a snapshot-level
   platform drift (mean growth of established games' daily visits: viral
   weeks drift up, quiet weeks down, empty weeks weakest).
2. **Model**: logistic regression on these features, fitted offline on the
   competition's 12 public practice snapshots (2,325 eligible games, 68
   breakouts) with the fitted weights frozen in `main.py`.
3. **Pick policy**:
   - *Empty-week guard*: if platform drift is negative and no candidate is
     dominant, output an empty list — in a week where nothing breaks out,
     any pick scores 0 and the empty list scores 1.
   - *Plausibility filter*: a pick must credibly be able to reach 100,000
     (robust coverage of the required rate, or the projection passes it).
   - *List length*: capped by platform drift (6 / 7 / 10), then chosen to
     maximise the expected DCG-style score under a zero-truncated Poisson
     model of the breakout count.

## Validation

Against the kit's official checker on the 13 public examples: the brief's
example scores 1.0 (exactly `["g114"]`), 11 of 12 practice snapshots pass
their 0.4 bar, and all three no-breakout practice weeks score 1.0 with an
empty list. The remaining practice week (a quiet week whose two breakouts
include a game that was flat in the snapshot and rose only afterwards) scores
0. Leave-one-snapshot-out cross-validation during development passed 11/12.

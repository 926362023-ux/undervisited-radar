"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot of game records per input file and writes a ranked
shortlist of the games under 25,000 visits that are most likely to pass
100,000 visits within the 30 days after the snapshot.

Method (fitted on the 12 public practice snapshots and their outcomes;
see README.md for the full story):

* Each game's daily-visit trajectory is summarised by an ordinary least
  squares fit of log(daily + 1) on the day index over the days since the
  game first drew a visit.  The fit gives a growth slope and an estimated
  current daily level.  Recent-window slope, half-window momentum, the
  share of lifetime visits earned recently, a one-day-spike measure and
  the retention signals (favorites share, average session length) join
  them as features.
* Three linear models, fitted by least squares on the practice data,
  score every eligible game: a gain model (gain-weighted regression of
  log(actual 30-day gain / gain needed)), a breakout model (regression
  on the breakout indicator) and a two-part model with separate weights
  for established games and for fresh launches (five or fewer days of
  history), whose early trajectory says little and whose quality signals
  say more.  The final order is the Borda (rank-sum) combination of the
  three models, which proved more robust than any single model.
* The week type is read off the median trajectory slope of the
  established games (25,000+ visits): strongly negative means a week
  where nothing breaks out, so the answer is an empty list; mildly
  negative means a quiet week, so the list is capped short; strongly
  positive means a viral week, so a full list of ten is returned.
  Otherwise the list length follows the expected number of breakouts,
  the sum of per-game breakout probabilities derived from the two-part
  model's score.

Pure standard library, fully deterministic, no randomness anywhere.
"""

import json
import math
import os

ELIGIBLE_MAX_VISITS = 25000
TARGET_VISITS = 100000
MAX_PICKS = 10

# Model weights fitted on the practice snapshots (feature order is the
# order built by _rich_features / _established_features /
# _launch_features below).
GAIN_WEIGHTS = [
    -6.993629, 0.859336, -4.037345, -9.389037, 0.326285,
    0.135162, 0.071433, -0.911796, 12.979937, 3.147021,
    -0.357845, -0.731500, -0.052670, 0.145248, 1.558476,
    0.075397, -0.237342, 0.209366, 0.400930, 0.666658,
]
BREAKOUT_WEIGHTS = [
    -0.254946, 0.039314, -2.591629, 0.852644, 0.060913,
    0.002931, 0.019290, -0.036893, 1.293485, 0.729784,
    -0.061311, 0.009487, -0.029660, 0.029814, -0.068379,
    0.027891, 0.004097, -0.007981, 0.390569, 0.077422,
]
ESTABLISHED_WEIGHTS = [
    -7.723232, 1.018221, -3.266265, -28.491383, 0.121025,
    0.054949, -0.054672, -0.699623, 14.613013, 4.374649,
    -0.376399,
]
LAUNCH_WEIGHTS = [
    -7.609543, 0.803925, 0.198071, 0.440739, 0.802421,
    -0.914514, 0.210534, -0.546275,
]
# Fresh launches are scored by their own model; this offset puts its
# scores on the same scale as the established model's (fitted so the
# combined ranking and the expected-breakout count are calibrated).
LAUNCH_OFFSET = -0.4
LAUNCH_MAX_DAYS = 5

# Week-regime thresholds on the median established-game slope, and the
# list-length calibration (see README.md).
ZERO_WEEK_SLOPE = -0.016
QUIET_WEEK_SLOPE = -0.002
VIRAL_WEEK_SLOPE = 0.015
QUIET_WEEK_CAP = 3
PROB_CENTER = -0.75
PROB_WIDTH = 0.2


def _regression(daily, first_day):
    """OLS fit of log(daily + 1) on day index from first_day onward.

    Returns (slope, fitted level on the last day).  With fewer than two
    days the slope is 0 and the level is the last day's count.
    """
    n = len(daily) - first_day
    if n < 2:
        return 0.0, float(daily[-1]) if daily else 0.0
    xs = range(first_day, len(daily))
    mean_x = sum(xs) / n
    mean_y = sum(math.log(daily[i] + 1) for i in xs) / n
    sxx = 0.0
    sxy = 0.0
    for i in xs:
        dx = i - mean_x
        sxx += dx * dx
        sxy += dx * (math.log(daily[i] + 1) - mean_y)
    slope = sxy / sxx if sxx > 0 else 0.0
    # Winsorise the fit: with only a handful of noisy days the OLS line
    # can extrapolate to absurd slopes and levels (a two-day game whose
    # count jumps a thousandfold, say).  Real trajectories in the data
    # stay far inside these bounds, so the clamp never binds there; it
    # only keeps a pathological window from producing an overflow or a
    # nonsense level that would swamp the fitted models.
    slope = max(-3.0, min(3.0, slope))
    intercept = mean_y - slope * mean_x
    level = math.exp(intercept + slope * (len(daily) - 1)) - 1.0
    return slope, min(level, 1e7)


def _trajectory(daily):
    """(slope, level, days_with_visits) over the days since release.

    Days before the first visit (leading zeros of a game released inside
    the window) are excluded from the fit.
    """
    first = None
    for i, value in enumerate(daily):
        if value > 0:
            first = i
            break
    if first is None:
        return 0.0, 0.0, 0
    slope, level = _regression(daily, first)
    return slope, level, len(daily) - first


def _median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _platform_slope(games):
    """Log-linear trend of the whole platform's daily visit totals."""
    width = 0
    for game in games:
        width = max(width, len(game.get("daily_visits") or []))
    if width < 3:
        return 0.0
    totals = [0.0] * width
    for game in games:
        for i, value in enumerate(game.get("daily_visits") or []):
            totals[i] += value
    mean_x = (width - 1) / 2.0
    mean_y = sum(math.log(t + 1.0) for t in totals) / width
    sxx = 0.0
    sxy = 0.0
    for i, total in enumerate(totals):
        dx = i - mean_x
        sxx += dx * dx
        sxy += dx * (math.log(total + 1.0) - mean_y)
    return sxy / sxx if sxx > 0 else 0.0


def _established_median_slope(games):
    """Median trajectory slope of the established (25k+) games.

    This is the week-type signal: in the practice snapshots it is about
    -0.023 in weeks where nothing broke out, about -0.01..0 in quiet
    weeks, about 0 in normal weeks and about +0.026 in viral weeks.
    """
    slopes = []
    for game in games:
        if (game.get("visits") or 0) >= ELIGIBLE_MAX_VISITS:
            slope, _, _ = _trajectory(game.get("daily_visits") or [])
            slopes.append(slope)
    return _median(slopes)


def _raw_features(game):
    """Trajectory and quality summary of one game (a plain dict)."""
    visits = game.get("visits") or 0
    daily = game.get("daily_visits") or []
    slope, level, days_seen = _trajectory(daily)
    recent_slope, _ = _regression(daily, max(0, len(daily) - 7)) if daily else (0.0, 0.0)
    last3 = sum(daily[-3:]) / len(daily[-3:]) if daily else 0.0
    last1 = daily[-1] if daily else 0
    peak = max(daily) if daily else 0
    favorites = game.get("favorites") or 0
    fav_share = favorites / visits if visits > 0 else 0.0
    session = game.get("avg_session_min") or 0.0
    age = game.get("days_since_release") or 1
    positives = [v for v in daily if v > 0]
    momentum = 0.0
    if len(positives) >= 4:
        half = len(positives) // 2
        first_mean = sum(positives[:half]) / half
        second_mean = sum(positives[half:]) / (len(positives) - half)
        momentum = math.log((second_mean + 1.0) / (first_mean + 1.0))
    return {
        "visits": visits,
        "slope": slope,
        "level": level,
        "days_seen": days_seen,
        "recent_slope": recent_slope,
        "last3": last3,
        "last1": last1,
        "fav_share": fav_share,
        "session": session,
        "age": age,
        "spike": math.log((peak + 1.0) / (last3 + 1.0)) if last3 > 0 else 0.0,
        "momentum": momentum,
    }


def _rich_features(raw, platform_slope):
    """The 20-feature vector shared by the gain and breakout models."""
    shrink = raw["days_seen"] / (raw["days_seen"] + 4.0)
    slope_shrunk = raw["slope"] * shrink
    log_level = math.log(raw["level"] + 1.0)
    fav10 = raw["fav_share"] * 10.0
    launch = 1.0 if raw["days_seen"] <= LAUNCH_MAX_DAYS else 0.0
    recent = (
        math.log((raw["last3"] + 1.0) / (raw["level"] + 1.0))
        if raw["level"] > 0
        else 0.0
    )
    share = (
        math.log(
            (raw["level"] * min(raw["days_seen"], 14) + 1.0)
            / (raw["visits"] + 1.0)
        )
        if raw["visits"] > 0
        else 0.0
    )
    last_ratio = (
        math.log((raw["last1"] + 1.0) / (raw["last3"] + 1.0))
        if raw["last3"] > 0
        else 0.0
    )
    return [
        1.0,
        log_level,
        slope_shrunk,
        slope_shrunk * slope_shrunk,
        fav10,
        raw["session"] / 10.0,
        math.log(raw["age"]) if raw["age"] > 0 else 0.0,
        raw["spike"],
        platform_slope * 10.0 * slope_shrunk,
        slope_shrunk * fav10,
        recent,
        raw["recent_slope"] * shrink,
        raw["momentum"],
        share,
        launch,
        launch * raw["session"] / 10.0,
        launch * log_level,
        launch * fav10,
        log_level * slope_shrunk,
        last_ratio,
    ]


def _established_features(raw, platform_slope):
    """The 11-feature vector of the two-part model's established part."""
    shrink = raw["days_seen"] / (raw["days_seen"] + 4.0)
    slope_shrunk = raw["slope"] * shrink
    recent = (
        math.log((raw["last3"] + 1.0) / (raw["level"] + 1.0))
        if raw["level"] > 0
        else 0.0
    )
    return [
        1.0,
        math.log(raw["level"] + 1.0),
        slope_shrunk,
        slope_shrunk * slope_shrunk,
        raw["fav_share"] * 10.0,
        raw["session"] / 10.0,
        math.log(raw["age"]) if raw["age"] > 0 else 0.0,
        raw["spike"],
        platform_slope * 10.0 * slope_shrunk,
        slope_shrunk * raw["fav_share"] * 10.0,
        recent,
    ]


def _launch_features(raw):
    """The 8-feature vector of the two-part model's launch part."""
    recent = (
        math.log((raw["last3"] + 1.0) / (raw["level"] + 1.0))
        if raw["level"] > 0
        else 0.0
    )
    return [
        1.0,
        math.log(raw["level"] + 1.0),
        raw["session"] / 10.0,
        raw["fav_share"] * 10.0,
        raw["slope"],
        recent,
        raw["days_seen"] / 5.0,
        raw["spike"],
    ]


def _dot(weights, features):
    return sum(w * x for w, x in zip(weights, features))


def _model_scores(raw, platform_slope):
    """(gain score, breakout score, two-part score) for one game."""
    rich = _rich_features(raw, platform_slope)
    gain = _dot(GAIN_WEIGHTS, rich)
    breakout = _dot(BREAKOUT_WEIGHTS, rich)
    if raw["days_seen"] <= LAUNCH_MAX_DAYS:
        two_part = _dot(LAUNCH_WEIGHTS, _launch_features(raw)) + LAUNCH_OFFSET
    else:
        two_part = _dot(ESTABLISHED_WEIGHTS, _established_features(raw, platform_slope))
    return gain, breakout, two_part


def _sigmoid(z):
    if z < -30.0:
        return 0.0
    if z > 30.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


def rank_snapshot(snapshot):
    """The ranked shortlist of eligible game ids for one snapshot."""
    games = snapshot.get("games") or []
    platform_slope = _platform_slope(games)
    week_slope = _established_median_slope(games)

    scored = []
    for game in games:
        visits = game.get("visits") or 0
        if visits >= ELIGIBLE_MAX_VISITS:
            continue
        game_id = game.get("id")
        if not isinstance(game_id, str):
            continue
        raw = _raw_features(game)
        scored.append((game_id, _model_scores(raw, platform_slope)))
    if not scored:
        return []

    # Borda combination: sum each game's positions in the three models'
    # orders (ties broken by id everywhere, so this is deterministic).
    rank_sum = {game_id: 0 for game_id, _ in scored}
    for model_index in range(3):
        order = sorted(
            scored, key=lambda item: (-item[1][model_index], item[0])
        )
        for position, (game_id, _) in enumerate(order):
            rank_sum[game_id] += position
    ranked = sorted(rank_sum, key=lambda game_id: (rank_sum[game_id], game_id))

    # A week where nothing breaks out: only an empty list scores.
    if week_slope < ZERO_WEEK_SLOPE:
        return []

    # Expected number of breakouts from the two-part model's scores.
    expected = sum(
        _sigmoid((scores[2] - PROB_CENTER) / PROB_WIDTH)
        for _, scores in scored
    )
    if week_slope < QUIET_WEEK_SLOPE:
        # Quiet week: few breakouts, keep the list short.
        count = max(1, min(QUIET_WEEK_CAP, round(1.1 * expected)))
    elif week_slope > VIRAL_WEEK_SLOPE:
        count = MAX_PICKS
    else:
        count = round(
            1.1 * expected
            + 2.0 * max(0.0, week_slope * 100.0)
            + 1.5 * min(0.0, week_slope * 100.0)
        )
        count = max(1, min(MAX_PICKS, count))
    return ranked[:count]


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(output_dir, exist_ok=True)
    for name in sorted(os.listdir(input_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(input_dir, name), "r", encoding="utf-8") as handle:
            snapshot = json.load(handle)
        picks = rank_snapshot(snapshot)
        out_path = os.path.join(output_dir, name[: -len(".in")] + ".out")
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main()

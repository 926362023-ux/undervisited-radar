#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games likeliest to break out.

Reads one snapshot of game records and writes a ranked list of at most 10
game ids: the games under 25,000 total visits expected to pass 100,000 total
visits within the 30 days after the snapshot, likeliest first.

Model: a logistic regression over trajectory/quality features (recent level,
shrunk log-linear growth slopes, a damped-growth projection of the next 30
days, favorites share, session length, spike measures) plus a snapshot-level
platform-drift feature. Weights were fitted offline on the competition's 12
public practice snapshots and are frozen below. On top of the probabilities
sits a pick policy: an empty-week guard (falling platform drift and no strong
candidate -> empty list), a plausibility filter (a pick must credibly be able
to reach 100,000 visits), a list-length cap that depends on platform drift,
and a list length chosen to maximise the expected DCG-style score under a
zero-truncated Poisson model of the breakout count.

Deterministic, standard library only, no network.
"""

import json
import math
import os
import sys

# --------------------------------------------------------------------------
# Frozen model parameters (fitted on the 12 public practice snapshots).
# Feature order is the order produced by game_features().
# --------------------------------------------------------------------------
WEIGHTS = [
    -4.9872, 0.9928, 0.1534, 0.9652, 0.4555, 0.2154, 0.3306, 0.4852,
    0.2268, -0.2585, -0.3843, 0.7656, 0.326, 0.2698, -1.3564, 0.1281,
    0.7115, -0.5358, 0.0581, 0.1625, -0.451, -0.2419,
]
MU = [
    4.7122, 8.0458, -3.3336, 0.0123, 0.011, 0.0979, 0.5247, 1.3899,
    3.6517, 0.74, 1.3694, 8.0603, -2.3904, 3.3282, 0.1189, 0.1659,
    -3.4773, 2.4668, 0.0262, 1.5384, -0.0005,
]
SG = [
    1.5461, 0.0715, 1.579, 0.0628, 0.1019, 0.7475, 0.2985, 0.7748,
    1.4809, 0.7916, 1.1923, 1.315, 1.4985, 6.3446, 0.141, 0.1646,
    1.6953, 0.5108, 0.1355, 3.032, 0.0833,
]

# Pick-policy constants (tuned by leave-one-snapshot-out cross-validation).
TAU = 0.02            # minimum predicted probability for a pick
EMPTY_DRIFT = -0.02   # platform drift below this suggests an empty week
EMPTY_PMAX = 0.6      # ... provided the best candidate is weaker than this
EMPTY_MIN_STRONG = 3  # ... and fewer than this many candidates have p >= 0.5
CAP_QUIET = 6         # max picks when platform drift < 0.10
CAP_MID = 7           # max picks when platform drift < 0.20
FILTER_COVER = -2.0   # plausibility: robust coverage must exceed this, or
FILTER_PROJ = 0.0     # the projected final total must exceed 100,000

# DCG weights 1/log2(rank+1) for ranks 1..10 and their prefix sums.
_DCG = [1.0 / math.log2(i + 1) for i in range(1, 11)]
_DCG_PREFIX = [0.0]
for _w in _DCG:
    _DCG_PREFIX.append(_DCG_PREFIX[-1] + _w)
_FACTORIAL = [float(math.factorial(b)) for b in range(16)]


# --------------------------------------------------------------------------
# Feature extraction
# --------------------------------------------------------------------------
def _seg_start(d):
    """Index of the first nonzero day (days before release are zero)."""
    s = 0
    while s < len(d) - 1 and d[s] == 0:
        s += 1
    return s


def _slope(xs, ys):
    m = len(xs)
    if m < 2:
        return 0.0
    mx = sum(xs) / m
    my = sum(ys) / m
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(m))
    den = sum((xs[i] - mx) ** 2 for i in range(m))
    return num / den if den else 0.0


def platform_features(games):
    """Mean log growth (second half vs first half of each game's visible
    history), over established games and over all games. Viral weeks drift
    up, quiet weeks drift down, empty weeks are weakest."""
    def drift(gs):
        vals = []
        for g in gs:
            d = g["daily_visits"]
            seg = d[_seg_start(d):]
            if len(seg) < 4:
                continue
            h = len(seg) // 2
            a = sum(seg[:h]) / h
            b = sum(seg[h:]) / (len(seg) - h)
            vals.append(math.log(b + 1) - math.log(a + 1))
        return sum(vals) / len(vals) if vals else 0.0

    established = [g for g in games if g["visits"] >= 25000]
    return drift(established), drift(games)


def game_features(g, drift_est, drift_all):
    d = g["daily_visits"]
    n = len(d)
    seg = d[_seg_start(d):]
    m = len(seg)
    ys = [math.log(v + 1) for v in seg]
    slope = _slope(list(range(m)), ys)
    k = min(7, m)
    slope7 = _slope(list(range(k)), ys[m - k:]) if k >= 2 else slope
    mean = sum(d) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in d) / n)
    last3 = sum(d[-3:]) / min(3, n)
    last7 = sum(d[-7:]) / min(7, n)
    first7 = sum(seg[:7]) / max(1, min(7, m))
    last1 = d[-1]
    need = (100000 - g["visits"]) / 30.0  # daily rate required to break out
    srt = sorted(seg)
    med = srt[m // 2] if m else 0
    mx = max(seg) if seg else 0
    last3_sorted = sorted(d[-3:])
    med3 = last3_sorted[1] if len(last3_sorted) >= 2 else last3
    # Slopes from short histories are noisy; shrink them toward zero.
    shrink = m / (m + 4.0)
    slope_s = slope * shrink
    slope7_s = slope7 * shrink
    # Project the next 30 days from the robust recent level with the shrunk
    # growth rate, capped and decaying: spikes do not persist.
    r = math.exp(max(-0.05, min(0.18, slope_s)))
    proj = 0.0
    mult = 1.0
    rr = r
    for _ in range(30):
        mult *= rr
        proj += med3 * mult
        rr = 1.0 + (rr - 1.0) * 0.96
    proj_final = g["visits"] + proj
    fav_ratio10 = (g["favorites"] / max(1, g["visits"])) * 10.0
    session10 = g["avg_session_min"] / 10.0
    quality = fav_ratio10 + session10
    slope_c = max(-0.35, min(0.35, slope_s))
    return [
        math.log(last3 + 1),                                    # 0
        math.log(need),                                         # 1
        math.log(last3 + 1) - math.log(need),                   # 2
        slope_c,                                                # 3
        max(-0.35, min(0.35, slope7_s)),                        # 4
        math.log(min(30.0, last7 / max(1.0, first7)) + 0.05),   # 5
        fav_ratio10,                                            # 6
        session10,                                              # 7
        math.log(g["days_since_release"] + 1),                  # 8
        (sd / mean) if mean else 0.0,                           # 9
        last1 / max(1.0, last7),                                # 10
        math.log(g["visits"] + 1),                              # 11
        math.log(proj_final + 1) - math.log(100000.0),          # 12
        mx / max(1.0, med + 1.0),                               # 13
        drift_est,                                              # 14
        drift_all,                                              # 15
        math.log(med3 + 1) - math.log(need),                    # 16
        math.log(m + 1),                                        # 17
        slope_c * quality,                                      # 18
        max(seg[-3:]) / max(1.0, med3 + 1.0) if m >= 3 else 1.0,  # 19
        slope7_s - slope_s,                                     # 20
    ]


def breakout_probability(x):
    z = WEIGHTS[0]
    for j in range(len(MU)):
        z += WEIGHTS[j + 1] * (x[j] - MU[j]) / SG[j]
    z = -30.0 if z < -30.0 else (30.0 if z > 30.0 else z)
    return 1.0 / (1.0 + math.exp(-z))


# --------------------------------------------------------------------------
# Pick policy
# --------------------------------------------------------------------------
def _expected_score(probs, k, lam):
    """Expected DCG score of taking the top k, conditional on at least one
    breakout, with the breakout count ~ zero-truncated Poisson(lam)."""
    if k == 0:
        return 0.0
    tot = 1.0 - math.exp(-lam)
    if tot <= 0.0:
        return 0.0
    num = sum(probs[i] * _DCG[i] for i in range(k))
    e = 0.0
    for b in range(1, 16):
        pb = math.exp(-lam) * lam ** b / _FACTORIAL[b] / tot
        if pb < 1e-9:
            continue
        e += pb * num / _DCG_PREFIX[max(k, min(b, 10))]
    return e


def choose_ranked(games):
    drift_est, drift_all = platform_features(games)
    cands = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        x = game_features(g, drift_est, drift_all)
        cands.append((g["id"], breakout_probability(x), x))
    cands.sort(key=lambda t: (-t[1], t[0]))
    if not cands:
        return []
    # Empty-week guard: in a week where nothing breaks out, any pick scores
    # zero and the empty list scores one. Such weeks show the weakest
    # platform drift and no dominant candidate.
    n_strong = sum(1 for _, p, _ in cands if p >= 0.5)
    if drift_est < EMPTY_DRIFT and cands[0][1] < EMPTY_PMAX and n_strong < EMPTY_MIN_STRONG:
        return []
    # Plausibility filter: a pick must credibly be able to reach 100,000.
    cands = [c for c in cands if c[2][16] > FILTER_COVER or c[2][12] > FILTER_PROJ]
    if not cands:
        return []
    if drift_est < 0.10:
        cap = CAP_QUIET
    elif drift_est < 0.20:
        cap = CAP_MID
    else:
        cap = 10
    cap = min(cap, len(cands))
    probs = [p for _, p, _ in cands]
    lam = sum(probs)
    best_k, best_e = 0, -1.0
    for k in range(0, cap + 1):
        if k > 0 and probs[k - 1] < TAU:
            break
        e = _expected_score(probs, k, lam)
        if e > best_e:
            best_e, best_k = e, k
    return [gid for gid, _, _ in cands[:best_k]]


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def answer_for_file(path):
    with open(path, "r", encoding="utf-8") as f:
        snap = json.load(f)
    return choose_ranked(snap["games"])


def main(argv):
    if len(argv) >= 3:
        ranked = answer_for_file(argv[1])
        with open(argv[2], "w", encoding="utf-8") as f:
            f.write(json.dumps({"ranked": ranked}) + "\n")
        return 0
    in_dir = "/input"
    out_dir = "/output"
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        ranked = answer_for_file(os.path.join(in_dir, name))
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

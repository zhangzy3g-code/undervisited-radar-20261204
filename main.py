"""Undervisited Radar: rank small Roblox games by breakout chance.

Reads every snapshot file in the input directory, scores each game under
25,000 visits with a logistic model fitted on the public practice weeks,
calibrates the week's probabilities against the platform-wide drift, and
chooses how many names to submit by simulating the contest's own payoff
over thousands of seeded draws. Pure standard library, deterministic.
"""

import json
import math
import os
import random
import sys

VISIT_CAP = 25000
TARGET = 100000
HORIZON_DAYS = 30

# Logistic model fitted offline on the 12 practice snapshots
# (2,325 eligible games, 68 breakouts; IRLS, L2 = 0.2 on standardised
# features, weights below already folded back to raw feature scale).
BIAS = -17.471788939667768
WEIGHTS = (
    0.38158019599805815,   # log required multiplier
    7.405534797213216,     # growth slope of log daily visits
    -4.77350728890873,     # slope squared (too-fast growth fades)
    0.7625358841188944,    # log favourite share
    0.7961362838546217,    # log average session minutes
    1.1078060133256307,    # log days since release
    -4.889780036968431,    # released more than 60 days ago
    0.7180984933524002,    # at most two nonzero days (fresh launch)
    -7.267726060525235,    # contains a one-day spike over 3x
    1.7189027026369057,    # log recent daily level
)

# Platform drift (median second-half / first-half daily-visits ratio of
# established games) mapped to the expected number of breakouts, from the
# practice weeks grouped by kind: dead, quiet, normal, viral.
DRIFT_ANCHORS = (
    (0.854582, 0.0),
    (0.940502, 2.333333),
    (1.00958, 5.333333),
    (1.219827, 15.0),
)

RANK_WEIGHTS = tuple(1.0 / math.log2(i + 2) for i in range(10))
SCORE_BARS = (0.2, 0.4, 0.6)
SIM_DRAWS = 4000
SIM_SEED = 987654321
POOL_SIZE = 40


def median_of(values):
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def platform_drift(games):
    """Median late/early daily-visits ratio over established games."""
    ratios = []
    for game in games:
        if game.get("visits", 0) >= VISIT_CAP:
            daily = game.get("daily_visits") or []
            half = len(daily) // 2
            early = sum(daily[:half])
            late = sum(daily[half:])
            if early > 0:
                ratios.append(late / early)
    if not ratios:
        return 1.0
    return median_of(ratios)


def expected_breakouts(drift):
    """Piecewise-linear read of the drift anchors, clamped at the ends."""
    if drift <= DRIFT_ANCHORS[0][0]:
        return DRIFT_ANCHORS[0][1]
    for (x0, y0), (x1, y1) in zip(DRIFT_ANCHORS, DRIFT_ANCHORS[1:]):
        if drift <= x1:
            return y0 + (y1 - y0) * (drift - x0) / (x1 - x0)
    return DRIFT_ANCHORS[-1][1]


def game_signals(game):
    """Ten raw signals describing one eligible game, in WEIGHTS order."""
    daily = [float(v) for v in (game.get("daily_visits") or [0])]
    live_days = [v for v in daily if v > 0]

    spiked = 0.0
    for prev, cur in zip(daily, daily[1:]):
        if prev > 0 and cur > 3.0 * prev:
            spiked = 1.0
            break

    recent_level = median_of(live_days[-3:]) if live_days else 0.0
    if recent_level <= 0:
        recent_level = 0.5

    window = daily[-7:]
    logs = [math.log1p(v) for v in window]
    steps = list(range(len(window)))
    mean_x = sum(steps) / len(steps)
    mean_y = sum(logs) / len(logs)
    denom = sum((x - mean_x) ** 2 for x in steps)
    if denom > 0:
        slope = sum((x - mean_x) * (y - mean_y)
                    for x, y in zip(steps, logs)) / denom
    else:
        slope = 0.0

    visits = game.get("visits", 0)
    required = (TARGET - visits) / (HORIZON_DAYS * recent_level)
    fav_share = game.get("favorites", 0) / max(visits, 1)
    session = min(game.get("avg_session_min", 0.0), 25.0)
    age = max(game.get("days_since_release", 1), 1)

    return (
        math.log(max(required, 1e-3)),
        slope,
        slope * slope,
        math.log(min(max(fav_share, 1e-4), 0.12)),
        math.log(max(session, 0.1)),
        math.log(age),
        1.0 if age > 60 else 0.0,
        1.0 if len(live_days) <= 2 else 0.0,
        spiked,
        math.log(recent_level),
    )


def breakout_odds(game):
    eta = BIAS
    for weight, signal in zip(WEIGHTS, game_signals(game)):
        eta += weight * signal
    if eta >= 0:
        return 1.0 / (1.0 + math.exp(-eta))
    exp_eta = math.exp(eta)
    return exp_eta / (1.0 + exp_eta)


def _points_for(hits, t_count, k):
    """Simulated payoff of submitting k names given one sampled truth."""
    if t_count == 0:
        return 5.0 if k == 0 else 0.0
    if k == 0:
        return 0.0
    gain = 0.0
    for rank in range(k):
        if rank in hits:
            gain += RANK_WEIGHTS[rank]
    span = max(k, min(t_count, 10))
    score = gain / sum(RANK_WEIGHTS[:span])
    cleared = sum(1.0 for bar in SCORE_BARS if score >= bar)
    return 6.0 * cleared / len(SCORE_BARS)


def _poisson_draw(rng, mean):
    """Knuth's algorithm; the seeded stream keeps this deterministic."""
    if mean <= 0:
        return 0
    limit = math.exp(-mean)
    count = 0
    product = 1.0
    while True:
        product *= rng.random()
        if product <= limit:
            return count
        count += 1


def choose_lineup(candidates):
    """Pick the prefix length with the best simulated expected payoff.

    The sampled truth counts breakouts across the whole snapshot: games
    outside the candidate pool can still break out and inflate the score
    denominator, so their combined probability mass enters each draw as a
    Poisson tail count that no submitted name can ever match.
    """
    pool = candidates[:POOL_SIZE]
    names = [name for name, _ in pool]
    odds = [chance for _, chance in pool]
    tail_mean = sum(chance for _, chance in candidates[POOL_SIZE:])
    rng = random.Random(SIM_SEED)
    totals = [0.0] * 11
    for _ in range(SIM_DRAWS):
        hits = set()
        for j, chance in enumerate(odds):
            if rng.random() < chance:
                hits.add(j)
        truth_size = len(hits) + _poisson_draw(rng, tail_mean)
        for k in range(11):
            totals[k] += _points_for(hits, truth_size, k)
    best_k = 0
    for k in range(1, 11):
        if totals[k] > totals[best_k]:
            best_k = k
    return names[:best_k]


def rank_snapshot(games):
    drift = platform_drift(games)
    scored = []
    for game in games:
        if game.get("visits", 0) < VISIT_CAP:
            scored.append((game["id"], breakout_odds(game)))
    scored.sort(key=lambda item: (-item[1], item[0]))
    total = sum(chance for _, chance in scored)
    want = expected_breakouts(drift)
    if total > 0:
        factor = want / total
        scored = [(name, min(chance * factor, 0.95))
                  for name, chance in scored]
    return choose_lineup(scored)


def solve_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as handle:
        snapshot = json.load(handle)
    picks = rank_snapshot(snapshot.get("games", []))
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump({"ranked": picks}, handle)
        handle.write("\n")


def main(argv):
    in_dir = argv[1] if len(argv) > 1 else "/input"
    out_dir = argv[2] if len(argv) > 2 else "/output"
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if name.endswith(".in"):
            solve_file(os.path.join(in_dir, name),
                       os.path.join(out_dir, name[:-3] + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

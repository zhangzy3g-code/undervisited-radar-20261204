#!/usr/bin/env python3
"""Undervisited Radar: rank small Roblox games by their chance of passing
100,000 total visits within 30 days of the snapshot.

For every snapshot file in the input directory the program writes a ranked
shortlist (at most 10 ids of games currently under 25,000 visits) to the
matching file in the output directory.

Method, in outline: each eligible game is described by trajectory features
taken from its last two weeks of daily visits (a spike-robust level and
growth rate, the growth those imply over the next month versus the gap the
game still has to close, quality signals from favorites and session
length, age, and a one-day-spike indicator), plus two week-level gauges
(the median second-half/first-half daily-visits ratio of established and
of eligible games).  A logistic model fitted on the twelve public
practice weeks turns the features into breakout probabilities; the
probabilities are then rebalanced so their total matches the number of
breakouts the week gauge implies for that kind of week, and the length
of the shortlist is chosen by a fixed-seed Monte Carlo that maximises
the expected contest score.  Standard library only, fully deterministic.
"""

import json
import math
import os
import random

# Logistic model fitted offline on the public practice snapshots.
# Feature order is the order produced by _features below.
_WEIGHTS = [
    0.926281, 0.699805, 0.772957, 0.566703, 0.581921, -0.568741, 0.2112,
    -0.84281, 0.570663, 0.380128, -0.711293, -0.286294, -0.350086,
    0.222155, -0.02857, -0.257767, -0.215224, -0.263797, 0.756604,
]
_BIAS = -5.817739
_CENTER = [
    -3.194137, 0.059468, 4.632662, 0.052467, 13.718151, 3.572775,
    0.127312, 0.648472, -0.003139, 0.058094, 3.413123, 0.085211,
    1.697971, 0.852258, 0.463693, 0.006763, -13.628007, 14.107397,
    13.932156,
]
_SCALE = [
    1.931228, 0.344282, 1.536071, 0.029847, 7.252476, 1.581743, 0.333322,
    0.798512, 0.133504, 0.141867, 1.567798, 0.079251, 2.884836, 0.287697,
    0.192698, 0.054403, 12.480332, 11.948132, 12.722032,
]

# Score discount of a correct pick by its rank (rank 1 first).
_DISCOUNT = [1.0 / math.log2(i + 2) for i in range(10)]
_DISCOUNT_SUM = []
_acc = 0.0
for _d in _DISCOUNT:
    _acc += _d
    _DISCOUNT_SUM.append(_acc)


def _tame_spikes(daily):
    """Copy of the daily series with each day capped at 3x the previous
    (already capped) day, so a single promotional spike cannot masquerade
    as sustained growth."""
    out = []
    prev = None
    for value in daily:
        if prev is not None and prev > 0:
            value = min(value, 3.0 * prev)
        out.append(value)
        prev = out[-1]
    return out


def _log_trend(daily):
    """Least-squares slope of log daily visits against day index, using
    only the days with visits."""
    pts = [(i, math.log(v)) for i, v in enumerate(daily) if v > 0]
    if len(pts) < 3:
        return 0.0
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    num = sum((p[0] - mx) * (p[1] - my) for p in pts)
    den = sum((p[0] - mx) ** 2 for p in pts)
    return num / den if den else 0.0


def _median_half_ratio(games, established):
    """Log of the median, over one side of the 25k line, of a game's
    second-half over first-half daily visits.  This is the week gauge:
    it sinks in a dead week and rises in a viral one."""
    ratios = []
    for g in games:
        if (g["visits"] >= 25000) != established:
            continue
        daily = g["daily_visits"]
        half = len(daily) // 2
        first = sum(daily[:half])
        second = sum(daily[half:])
        if first > 0:
            ratios.append(second / first)
    if not ratios:
        return 0.0
    ratios.sort()
    return math.log(ratios[len(ratios) // 2])


def _expected_breakouts(gauge):
    """How many breakouts a week with this gauge is expected to hold,
    following the four week kinds and their breakout ranges."""
    if gauge < math.log(0.89):
        return 0.0
    if gauge < math.log(0.99):
        return 3.0
    if gauge < math.log(1.10):
        return 6.0
    return 14.5


def _features(game, gauge_big, gauge_small):
    """Nineteen numbers describing one eligible game in its week."""
    raw = game["daily_visits"]
    daily = _tame_spikes(raw)
    nonzero = [v for v in raw if v > 0]
    n_nonzero = len(nonzero)

    # Shrunk growth: the fewer observed days, the less the raw trend is
    # trusted, and wild extrapolations are clipped.
    trend = _log_trend(daily) * 0.75 * n_nonzero / (n_nonzero + 2.0)
    trend = max(-0.08, min(0.22, trend))

    level = max(sum(daily[-3:]) / 3.0, 0.3)
    # Compound the shrunk trend over the coming month.
    month = 0.0
    running = level
    for _ in range(30):
        running *= math.exp(trend)
        month += running

    gap = max(100000.0 - game["visits"], 1.0)
    margin = math.log(max(month, 1.0) / gap)
    need = math.log(gap / 30.0 / level)

    middle = sorted(nonzero)[n_nonzero // 2] if nonzero else 0
    spike = math.log(max(raw) / middle) if middle > 0 else 0.0

    age = game["days_since_release"]
    young = 1.0 if age <= 4 else 0.0
    fav_share = game["favorites"] / max(game["visits"], 1)
    session = min(game["avg_session_min"], 30.0)
    opening = max(sum(daily[:3]) / 3.0, 0.3)

    ups = 0
    pairs = 0
    for before, after in zip(daily, daily[1:]):
        if before > 0:
            pairs += 1
            if after > before:
                ups += 1
    consistency = ups / pairs if pairs else 0.0

    return [
        margin,
        trend * 7.0,
        math.log(level),
        fav_share,
        session,
        math.log(max(age, 1)),
        young,
        spike,
        gauge_big,
        gauge_small,
        need,
        fav_share * session / 10.0,
        math.log(level / opening),
        n_nonzero / len(raw),
        consistency,
        max(0.0, 0.8 - need),
        margin * need,
        need * need,
        margin * margin,
    ]


def _probability(feats):
    total = _BIAS
    for w, x, c, s in zip(_WEIGHTS, feats, _CENTER, _SCALE):
        total += w * (x - c) / s
    total = max(-30.0, min(30.0, total))
    return 1.0 / (1.0 + math.exp(-total))


def _rebalance(probs, target):
    """Scale all probabilities so they add up to the week's expected
    breakout count, capping any single one."""
    if target <= 0:
        return [0.0] * len(probs)
    out = list(probs)
    for _ in range(3):
        total = sum(out)
        if total <= 0:
            break
        factor = target / total
        out = [min(0.92, p * factor) for p in out]
    return out


def _choose_shortlist(ids, probs, draws=800):
    """Order by probability, then pick the list length (0..10) with the
    best Monte-Carlo expected contest score under independent draws."""
    order = sorted(range(len(ids)), key=lambda i: -probs[i])
    ranked = [ids[i] for i in order]
    limit = min(10, len(ranked))
    rng = random.Random(987123)
    expectation = [0.0] * (limit + 1)
    for _ in range(draws):
        hits = set()
        for i, p in enumerate(probs):
            if rng.random() < p:
                hits.add(ids[i])
        n_hits = len(hits)
        if n_hits == 0:
            expectation[0] += 1.0
            continue
        gain = 0.0
        for k in range(1, limit + 1):
            if ranked[k - 1] in hits:
                gain += _DISCOUNT[k - 1]
            denom = _DISCOUNT_SUM[max(k, min(n_hits, 10)) - 1]
            expectation[k] += gain / denom
    best = max(range(limit + 1), key=lambda k: expectation[k])
    return ranked[:best]


def _solve(games):
    gauge_big = _median_half_ratio(games, True)
    gauge_small = _median_half_ratio(games, False)
    target = _expected_breakouts(gauge_big)
    if target <= 0:
        return []
    ids = []
    probs = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        ids.append(g["id"])
        probs.append(_probability(_features(g, gauge_big, gauge_small)))
    probs = _rebalance(probs, target)
    return _choose_shortlist(ids, probs)


def main():
    in_dir = os.environ.get("ZX_INPUT_DIR", "/input")
    out_dir = os.environ.get("ZX_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        picks = _solve(snapshot["games"])
        answer = json.dumps({"ranked": picks})
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
            fh.write(answer + "\n")


if __name__ == "__main__":
    main()

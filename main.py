#!/usr/bin/env python3
"""Undervisited Radar: rank the small Roblox games likeliest to break out.

Reads one snapshot from /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out.  Method: per-game spike-robust level/trend features feed a
logistic model fitted offline on the twelve public practice weeks; the
probabilities are then rescaled so their sum matches the breakout count the
week's platform drift implies, and the shortlist length is chosen by a
fixed-seed Monte-Carlo that maximises the expected contest points of the
list under the published scoring formula.  Standard library only, fully
deterministic.
"""

import json
import math
import os
import random
import statistics as st

# Logistic model fitted on the practice weeks (features standardised with
# MU/SD before the weights apply).
W = [-0.7106552640672147, 0.911245436123463, -0.3044884426005995,
     0.43588006408071606, 0.306801742154056, 0.21200601010960632,
     -0.4400870279602453, 0.04970991728435341, -0.814324419350041,
     0.6967866496792419, 0.7726207244297925]
BIAS = -5.261376231376639
MU = [3.3622358834302686, 0.011034460779336442, 0.019292002390456694,
      -3.1193704709344923, 2.443214551666773, 3.5727746340272715,
      0.37333333333333335, 0.056344086021505375, 0.10365591397849462,
      4.638976305309837, 1.005453228244942]
SD = [1.4931765876205128, 0.13845664688185244, 0.04795357685416701,
      0.5926221576467137, 0.5949319275784614, 1.581743115502804,
      0.4836895239257881, 0.23058497347378598, 0.30481365697057855,
      1.5504959175732622, 0.13813253373011178]

DISC = [1.0 / math.log2(i + 2) for i in range(10)]
CUMD = [0.0]
for _d in DISC:
    CUMD.append(CUMD[-1] + _d)
BARS = (0.2, 0.4, 0.6)


def spike_at(dv, i):
    """A day counts as a one-day spike when it jumps over 3x the day before."""
    return i > 0 and dv[i - 1] > 0 and dv[i] > 3.0 * dv[i - 1]


def level_and_slope(dv):
    """Recent level = median of the last up-to-3 nonzero, non-spike days;
    slope = log-linear fit over the last 7 such days."""
    cand = []
    for i in range(len(dv) - 1, -1, -1):
        if dv[i] > 0 and not spike_at(dv, i):
            cand.append(float(dv[i]))
        if len(cand) >= 3:
            break
    base = st.median(cand) if cand else 0.0
    pts = [(i, math.log(dv[i])) for i in range(max(0, len(dv) - 7), len(dv))
           if dv[i] > 0 and not spike_at(dv, i)]
    if len(pts) >= 2 and base > 0:
        n = len(pts)
        mx = sum(p[0] for p in pts) / n
        my = sum(p[1] for p in pts) / n
        den = sum((p[0] - mx) ** 2 for p in pts)
        slope = sum((p[0] - mx) * (p[1] - my) for p in pts) / den if den else 0.0
    else:
        slope = 0.0
    return base, slope


def features(g, drift):
    dv = g["daily_visits"]
    base, r = level_and_slope(dv)
    visits = g["visits"]
    need = (100000 - visits) / (30.0 * base) if base > 0 else 400.0
    fav = g["favorites"] / visits if visits > 0 else 0.0
    nz = sum(1 for v in dv if v > 0)
    spike = 1.0 if any(spike_at(dv, i) for i in range(len(dv))) else 0.0
    age = g["days_since_release"]
    return [
        math.log(min(max(need, 0.05), 400.0)),
        r,
        r * r,
        math.log(max(min(fav, 0.12), 0.0008)),
        math.log(min(max(g["avg_session_min"], 0.5), 25.0)),
        math.log(float(age)),
        1.0 if age > 60 else 0.0,
        1.0 if nz <= 2 else 0.0,
        spike,
        math.log(max(base, 1.0)),
        drift,
    ]


def platform_drift(games):
    """Median second-half / first-half daily-visits ratio of established
    (25k+) games: the week's kind shows in how the whole platform drifts."""
    ratios = []
    for g in games:
        if g["visits"] >= 25000:
            dv = g["daily_visits"]
            h = len(dv) // 2
            a = sum(dv[:h])
            b = sum(dv[h:])
            if a > 0:
                ratios.append(b / a)
    return st.median(ratios) if ratios else 1.0


def expected_breakouts(drift):
    """Practice weeks separate cleanly: no-breakout drifts 0.84-0.87, quiet
    0.92-0.97, normal 1.00-1.03, viral 1.20-1.25."""
    if drift < 0.89:
        return 0.0
    if drift < 0.985:
        return 2.4
    if drift < 1.115:
        return 5.3
    return 15.0


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def breakout_probs(games, drift):
    elig = [g for g in games if g["visits"] < 25000]
    ps = []
    for g in elig:
        x = features(g, drift)
        z = BIAS + sum(W[j] * (x[j] - MU[j]) / SD[j] for j in range(len(x)))
        ps.append(sigmoid(z))
    tot = sum(ps)
    tgt = expected_breakouts(drift)
    if tot > 0:
        s = tgt / tot
        ps = [min(p * s, 0.97) for p in ps]
    order = sorted(range(len(elig)), key=lambda i: (-ps[i], elig[i]["id"]))
    return elig, ps, order


def choose_picks(elig, ps, order, draws=2000):
    """Pick the list length 0..10 with the best Monte-Carlo expected points:
    a draw with no breakouts pays 5 only for the empty list, otherwise a
    week pays 6 x the share of the bars 0.2/0.4/0.6 the list's score
    reaches.  Breakouts outside the top-15 candidates are summarised by a
    Poisson tail count, which only feeds the score's denominator."""
    cand = order[:15]
    cp = [ps[i] for i in cand]
    tail = max(sum(ps) - sum(cp), 0.0)
    rng = random.Random(20261204)
    gain = [0.0] * 11
    for _ in range(draws):
        hits = [rng.random() < p for p in cp]
        lam = tail
        bound = math.exp(-lam)
        kpo = 0
        pp = 1.0
        while True:
            pp *= rng.random()
            if pp <= bound:
                break
            kpo += 1
        ttot = sum(hits) + kpo
        for k in range(11):
            if ttot == 0:
                gain[k] += 5.0 if k == 0 else 0.0
            else:
                num = sum(DISC[i] for i in range(k) if i < len(hits) and hits[i])
                sc = num / CUMD[max(k, min(ttot, 10))]
                gain[k] += 6.0 * sum(1.0 for bar in BARS if sc >= bar) / 3.0
    best = max(range(11), key=lambda k: gain[k])
    return [elig[i]["id"] for i in cand[:best]]


def main():
    names = [n for n in os.listdir("/input") if n.endswith(".in")]
    names.sort()
    stem = names[0][:-3]
    with open(os.path.join("/input", names[0]), encoding="utf-8") as fh:
        snap = json.load(fh)
    games = snap["games"]
    drift = platform_drift(games)
    elig, ps, order = breakout_probs(games, drift)
    picks = choose_picks(elig, ps, order)
    out = json.dumps({"ranked": picks})
    with open(os.path.join("/output", stem + ".out"), "w", encoding="utf-8") as fh:
        fh.write(out + "\n")


if __name__ == "__main__":
    main()

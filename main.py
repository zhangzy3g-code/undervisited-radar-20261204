"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON from /input/<id>.in and writes the ranked list of
up to 10 eligible game ids (visits < 25,000) most likely to pass 100,000
visits within 30 days to /output/<id>.out.

Method: per-game spike-robust features (recent level, log-linear growth
slope, required 30-day multiplier, favorites share, session length, age)
feed a logistic regression fitted on the 12 public practice weeks. The
platform-wide drift of established games classifies the week kind, the
probabilities are rescaled so their sum matches that kind's expected
breakout count, and a fixed-seed Monte-Carlo over the scoring formula
chooses how many picks (0-10) maximise the expected points.

Pure standard library; deterministic (fixed seed, stable tie-breaks).
"""

import json
import math
import os
import random
import sys

# Logistic model fitted on the practice weeks (IRLS, ridge 3.0 on
# standardised features; coefficients converted back to raw features).
BIAS = -20.957167412257
WEIGHTS = [0.665505801428, 6.824152398699, -4.312112254697, 0.876675948671,
           0.890548633731, 1.011804724779, -6.027930645003, 0.611945084937,
           -8.797246887830, 2.170243207705, 8.346370609265]

DISC = [1.0 / math.log2(i + 2) for i in range(10)]
BARS = (0.2, 0.4, 0.6)
MC_DRAWS = 2000
MC_SEED = 20261204


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def spike_mask(dv):
    """Day i (i >= 1) is a one-day spike when it jumps above 3x the day
    before; such days fade within days and are dropped from level/slope."""
    mask = [False] * len(dv)
    for i in range(1, len(dv)):
        if dv[i - 1] > 0 and dv[i] > 3 * dv[i - 1]:
            mask[i] = True
    return mask


def game_features(g, drift):
    dv = [float(x) for x in g["daily_visits"]]
    visits = float(g["visits"])
    mask = spike_mask(dv)
    # Recent level: median of the last up-to-3 nonzero, non-spike days.
    recent = []
    for i in range(len(dv) - 1, -1, -1):
        if dv[i] > 0 and not mask[i]:
            recent.append(dv[i])
            if len(recent) == 3:
                break
    base = median(recent) if recent else 0.0
    base_f = max(base, 0.5)
    # Required 30-day multiplier if the recent level just held.
    need = (100000.0 - visits) / (30.0 * base_f)
    # Growth slope: least squares of log1p visits on day index over the
    # last up-to-7 non-spike days.
    pts = [(i, math.log1p(dv[i])) for i in range(len(dv)) if not mask[i]]
    pts = pts[-7:]
    if len(pts) >= 2:
        mx = sum(p[0] for p in pts) / len(pts)
        my = sum(p[1] for p in pts) / len(pts)
        sxx = sum((p[0] - mx) ** 2 for p in pts)
        sxy = sum((p[0] - mx) * (p[1] - my) for p in pts)
        r = sxy / sxx if sxx > 0 else 0.0
    else:
        r = 0.0
    share = (float(g["favorites"]) / visits) if visits > 0 else 0.0
    share = min(max(share, 1e-3), 0.12)
    sess = min(max(float(g["avg_session_min"]), 0.1), 25.0)
    age = int(g["days_since_release"])
    nz = sum(1 for v in dv if v > 0)
    return [
        math.log(max(need, 1e-6)),
        r,
        r * r,
        math.log(share),
        math.log(sess),
        math.log(max(age, 1)),
        1.0 if age >= 60 else 0.0,
        1.0 if nz <= 2 else 0.0,
        1.0 if any(mask) else 0.0,
        math.log(base_f),
        math.log(drift),
    ]


def week_drift(games):
    """Median per-game second-half / first-half daily-visits ratio over
    established games (visits >= 25,000): the platform's drift."""
    ratios = []
    for g in games:
        if g["visits"] < 25000:
            continue
        dv = g["daily_visits"]
        h = len(dv) // 2
        first = sum(dv[:h])
        second = sum(dv[h:])
        if first > 0:
            ratios.append(second / first)
    return median(ratios) if ratios else 1.0


def kind_target(drift):
    """Expected breakout count for the week kind the drift implies.
    Thresholds sit midway between the practice weeks' drift clusters;
    targets are the practice means per kind."""
    if drift < 0.892:
        return 0.0
    if drift < 0.985:
        return 7.0 / 3.0
    if drift < 1.115:
        return 16.0 / 3.0
    return 15.0


def forecast(games):
    drift = week_drift(games)
    elig = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        x = game_features(g, drift)
        s = BIAS + sum(w * v for w, v in zip(WEIGHTS, x))
        p = 1.0 / (1.0 + math.exp(-s)) if s > -35 else 0.0
        elig.append((g["id"], p))
    target = kind_target(drift)
    total = sum(p for _, p in elig)
    if target <= 0.0 or total <= 0.0:
        return []
    scale = target / total
    elig = [(gid, min(p * scale, 0.99)) for gid, p in elig]
    elig.sort(key=lambda t: (-t[1], t[0]))
    picks = [gid for gid, _ in elig[:10]]
    probs = [p for _, p in elig]
    pos = {gid: i for i, (gid, _) in enumerate(elig)}
    pick_idx = [pos[g] for g in picks]
    # Monte-Carlo: draw breakout sets from the rescaled probabilities and
    # pick the list length with the best expected points (an empty week
    # pays 5 only for an empty list; a breakout week pays 6 spread over
    # the 0.2 / 0.4 / 0.6 bars).
    rng = random.Random(MC_SEED)
    payoff = [0.0] * 11
    denom = [0.0] * 11
    for k in range(1, 11):
        denom[k] = denom[k - 1] + DISC[k - 1]
    for _ in range(MC_DRAWS):
        tset = set()
        for i, p in enumerate(probs):
            if rng.random() < p:
                tset.add(i)
        nt = len(tset)
        if nt == 0:
            payoff[0] += 5.0
            continue
        gain = [0.0] * 11
        top = len(pick_idx)
        for k in range(1, top + 1):
            gain[k] = gain[k - 1] + (DISC[k - 1] if pick_idx[k - 1] in tset else 0.0)
        for k in range(top + 1, 11):
            gain[k] = gain[top]
        for k in range(1, 11):
            sc = gain[k] / denom[max(k, min(nt, 10))]
            payoff[k] += 6.0 * sum(1 for b in BARS if sc >= b) / 3.0
    best = max(range(len(picks) + 1), key=lambda k: (payoff[k], -k))
    return picks[:best]


def main():
    in_dir = os.environ.get("INPUT_DIR", "/input")
    out_dir = os.environ.get("OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            snap = json.load(f)
        picks = forecast(snap["games"])
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as f:
            f.write(json.dumps({"ranked": picks}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

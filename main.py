"""Undervisited Radar: rank the games most likely to pass 100,000 visits.

Reads each snapshot from /input/<id>.in, writes {"ranked": [...]} to
/output/<id>.out. Stdlib only, deterministic, no network.

Method (fitted on the 12 public practice snapshots):
  1. Per game, a spike-robust recent level ("base") and a log-linear growth
     slope over the last 7 days (a day >3x the previous day is a spike and
     is dropped from both). A logistic model turns the features into
     P(breakout): log required multiplier, slope, favorites share, session
     length, age, spike flag, base level, and the week's platform drift.
  2. Platform drift (median per-game second-half/first-half daily-visits
     ratio over established games) identifies the week kind; the
     probabilities are rescaled so their sum matches the drift-implied
     expected number of breakouts.
  3. The number of picks (0..10) is chosen by Monte-Carlo simulation
     (fixed seed) to maximise expected points under the bars 0.2/0.4/0.6
     (6 pts) and the no-breakout case (5 pts for an empty list).
"""

import json
import math
import os
import random

# Logistic-regression weights fitted on the 12 public practice weeks
# (2,325 eligible games, 68 breakouts). Feature order:
#   log_need, r, r^2, log_fav, log_sess, log_age, age>60, nz<=2, spike,
#   log_base, log_drift
_W = [-6.51756, -0.898501, 1.09659, -0.242347, 0.50803, 0.414341,
      0.392648, -0.902499, 0.064776, -1.294022, 1.034425, 0.945876]
_MU = [3.406808, 0.014044, 0.013194, -3.118582, 2.443215, 3.572775,
       0.373333, 0.056344, 0.07828, 4.638976, -0.003641]
_SD = [1.57977, 0.114004, 0.025799, 0.58849, 0.594932, 1.581743,
       0.48369, 0.230585, 0.268611, 1.550496, 0.133482]

# Expected breakouts as a function of platform drift (practice weeks:
# no-breakout 0.84-0.87, quiet 0.92-0.97, normal 1.00-1.03, viral 1.20-1.25).
_T_PTS = [(0.80, 0.0), (0.88, 0.0), (0.92, 2.5), (0.97, 2.7), (1.00, 5.0),
          (1.05, 5.5), (1.15, 12.0), (1.20, 15.0), (1.30, 15.0)]

_WTS = [1.0 / math.log2(i + 2) for i in range(10)]
_CUM = [sum(_WTS[:i + 1]) for i in range(10)]
_MC_DRAWS = 2000
_MC_SEED = 20261204


def _median(a):
    a = sorted(a)
    n = len(a)
    if n == 0:
        return 0.0
    return a[n // 2] if n % 2 else 0.5 * (a[n // 2 - 1] + a[n // 2])


def _linfit(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _features(g):
    """Spike-robust features for one game."""
    d = list(g["daily_visits"])
    visits = g["visits"]
    fav = g["favorites"] / visits if visits > 0 else 0.0
    sess = g["avg_session_min"]
    age = g["days_since_release"]
    tail = d[-7:]
    # A day more than 3x the previous nonzero day is a one-day spike.
    spike = False
    prev = None
    spike_idx = set()
    for i, x in enumerate(tail):
        if x > 0 and prev is not None and prev > 0 and x > 3.0 * prev:
            spike = True
            spike_idx.add(i)
        if x > 0:
            prev = x
    # Recent level: median of the last up-to-3 nonzero, non-spike days.
    nz_days = [x for i, x in enumerate(tail) if x > 0 and i not in spike_idx]
    if not nz_days:
        nz_days = [x for x in tail if x > 0]
    base = _median(nz_days[-3:]) if nz_days else 0.0
    # Growth slope: log-linear fit on nonzero, non-spike days of the tail.
    xs = [i for i, x in enumerate(tail) if x > 0 and i not in spike_idx]
    if len(xs) >= 3:
        r = _linfit(xs, [math.log(tail[i]) for i in xs])
    elif len(xs) == 2:
        r = (math.log(tail[xs[1]]) - math.log(tail[xs[0]])) / (xs[1] - xs[0])
    else:
        r = 0.0
    r = max(-0.2, min(0.35, r))
    nz = sum(1 for x in d if x > 0)
    head = 100000 - visits
    need = head / (30.0 * base) if base > 0 else 999.0
    return {
        "id": g["id"], "fav": min(fav, 0.12), "sess": min(sess, 25.0),
        "age": age, "base": base, "r": r, "nz": nz, "need": need,
        "spike": spike,
    }


def _week_drift(games):
    """Median per-game second-half/first-half daily-visits ratio.

    Established games (25k+ visits) only; neutral 1.0 when too few.
    """
    est = [g for g in games if g["visits"] >= 25000]
    if len(est) < 5:
        return 1.0
    ratios = []
    for g in est:
        d = g["daily_visits"]
        h = len(d) // 2
        if h < 2 or len(d) - h < 2:
            continue
        ratios.append(sum(d[h:]) / max(sum(d[:h]), 1))
    return _median(ratios) if ratios else 1.0


def _t_hat(drift):
    pts = _T_PTS
    if drift <= pts[0][0]:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= drift <= x1:
            return y0 + (y1 - y0) * (drift - x0) / (x1 - x0)
    return pts[-1][1]


def _prob(f, drift):
    x = [math.log(max(f["need"], 0.05)), f["r"], f["r"] * f["r"],
         math.log(max(f["fav"], 0.005)), math.log(max(f["sess"], 1.0)),
         math.log(max(f["age"], 1)), 1.0 if f["age"] > 60 else 0.0,
         1.0 if f["nz"] <= 2 else 0.0, 1.0 if f["spike"] else 0.0,
         math.log(max(f["base"], 1.0)), math.log(max(drift, 0.5))]
    z = _W[0]
    for w, m, s, v in zip(_W[1:], _MU, _SD, x):
        z += w * (v - m) / s
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _choose_k(probs):
    """Pick count 0..10 maximising expected points by fixed-seed simulation."""
    n = len(probs)
    rng = random.Random(_MC_SEED)
    top = probs[:10]
    # Expected points per k, accumulated over draws.
    tot = [0.0] * 11
    for _ in range(_MC_DRAWS):
        hits = 0
        gain = [0.0] * 11  # gain[k] = discounted gain of the first k picks
        run = 0.0
        for i, p in enumerate(probs):
            hit = rng.random() < p
            if hit:
                hits += 1
                if i < 10:
                    run += _WTS[i]
            if i < 10:
                gain[i + 1] = run
        t = hits
        for k in range(11):
            if k == 0:
                sc = 1.0 if t == 0 else 0.0
            else:
                sc = gain[k] / _CUM[max(k, min(t, 10)) - 1]
            if t == 0:
                pts = 5.0 if k == 0 else 0.0
            else:
                pts = 6.0 * ((sc >= 0.2) + (sc >= 0.4) + (sc >= 0.6)) / 3.0
            tot[k] += pts
    best_k, best_v = 0, -1.0
    for k in range(11):
        if tot[k] > best_v:
            best_k, best_v = k, tot[k]
    return best_k


def rank(snapshot):
    games = snapshot.get("games", [])
    drift = _week_drift(games)
    cands = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        # One malformed game must not sink the whole snapshot: skip it
        # instead of letting the error empty the pick list.
        try:
            f = _features(g)
            cands.append((f["id"], _prob(f, drift)))
        except Exception:
            continue
    if not cands:
        return []
    cands.sort(key=lambda c: -c[1])
    # Rescale so the expected number of breakouts matches the week kind.
    total = sum(p for _, p in cands)
    target = _t_hat(drift)
    if total > 0:
        f = target / total
        cands = [(i, min(p * f, 0.95)) for i, p in cands]
        cands.sort(key=lambda c: -c[1])
    k = _choose_k([p for _, p in cands])
    # A repeated id in the answer fails the whole test, so keep only the
    # first occurrence of each pick, in order.
    seen = set()
    picks = []
    for i, _ in cands[:k]:
        if i not in seen:
            seen.add(i)
            picks.append(i)
    return picks


def main():
    in_dir = "/input"
    out_dir = "/output"
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        cid = name[:-3]
        out_path = os.path.join(out_dir, cid + ".out")
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                snapshot = json.load(fh)
            picks = rank(snapshot)
        except Exception:
            picks = []
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}))


if __name__ == "__main__":
    main()

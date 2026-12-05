"""Undervisited Radar V4: rank games under 25k visits likely to pass 100k in 30 days.

Pipeline per snapshot:
  1. Platform drift from established (25k+) games and centered Theil-Sen residual
     decomposition (MAD, bounded odd last-day influence, two-day persistence).
  2. Empirical Bayes slope shrinkage toward age-conditioned priors via Sxx(m).
  3. Boundary-weighted damped-growth curve plus single compact tanh student
     distilled offline from the 5-net V3 teacher over 13 pruned features.
Deterministic, Python 3.13 standard library only, reads /input/*.in -> /output/*.out.
"""
import json
import math
import os
import sys

PRIORS = {True:(-0.0212,0.00819),False:(0.0131,0.00419)}
CURVE = [2.26,0.57,0.131,4.74,0.0412,0.48,-0.00616,0.00716,0.000634,-0.43,0.178,0.012]
MEAN = [4.66,0.0036,0.184,-0.0668,-0.00349,0.256,4.73,4.77,-0.516,3.57,0.111,0.00427,0.028]
SCALE = [1.5,0.0679,1.06,1.03,0.133,0.437,1.57,1.55,0.626,1.58,0.12,0.163,0.23]
W1 = [[-0.309,0.187,0.0216,-0.106,-0.0677,1.28,-0.0504,0.421,0.176,0.939,0.101,-0.0788,0.16],[-0.042,0.355,0.0249,-0.097,-0.244,0.447,0.0198,-0.0498,0.335,-0.145,-0.192,-0.134,-0.375],[0.0667,-0.211,-0.0478,-0.00441,0.06,0.394,-0.125,0.302,0.249,0.187,-0.106,-0.0554,0.0961],[-0.307,0.381,-0.0302,0.203,0.151,-0.0842,-0.296,0.43,-0.198,-0.0929,0.372,0.12,-0.0259],[-0.332,0.388,0.173,-0.00713,-0.299,-0.336,0.12,-0.299,0.936,0.0021,-0.122,-0.136,-0.296],[-0.154,-0.455,0.0197,-0.195,0.00506,0.343,0.115,0.163,-0.26,0.647,0.0106,-0.00713,0.152]]
B1 = [-0.193,-0.462,0.189,0.529,0.778,-0.463]
V = [-0.984,0.828,1.13,0.972,0.575,1.13]
C0 = -0.281
LIMIT = 25000
TARGET = 100000


def clip(x, lo, hi):
    return max(lo, min(hi, x))


def median(xs):
    s = sorted(xs)
    n = len(s)
    return (s[(n - 1) // 2] + s[n // 2]) / 2


def sigmoid(x):
    return 1 / (1 + math.exp(-clip(x, -50, 50)))


def num(x):
    x = float(x or 0)
    if not math.isfinite(x):
        raise ValueError("not finite")
    return x


def history(g):
    return [max(num(x), 0.0) for x in g["daily_visits"][-28:]]


def platform_drift(games):
    ratios = []
    for g in games:
        try:
            if num(g["visits"]) >= LIMIT and num(g["days_since_release"]) > 14:
                d = history(g)
                n = len(d) // 2
                if n >= 3:
                    ratios.append((sum(d[-n:]) + 1) / (sum(d[-2 * n:-n]) + 1))
        except (KeyError, TypeError, ValueError):
            continue
    return clip(median(ratios), 0.5, 2.0) if len(ratios) >= 5 else 1.0


def score_game(g, drift):
    d = history(g)
    age = max(num(g.get("days_since_release")), 1.0)
    a = d[-int(min(age, len(d))):]
    lg = [math.log1p(x) for x in a]
    visits = max(num(g["visits"]), 1.0)
    q = (math.log((max(num(g.get("favorites")), 0.0) + 8) / (visits + 200)) + 3.2) / 0.5
    z = (math.log(max(num(g.get("avg_session_min")), 0.5)) - 2.5) / 0.6
    dr = math.log(drift)
    yng = float(age < 14)

    w = lg[-10:]
    m = len(w)
    slopes = [(w[j] - w[i]) / (j - i) for i in range(m) for j in range(i + 1, m)]
    ts_raw = clip(median(slopes), -0.3, 0.3) if slopes else 0.0
    lev = median([y + ts_raw * (m - 1 - i) for i, y in enumerate(w)])
    if m <= 2:
        mad = psi_r = persist = 0.0
    else:
        res = [w[i] - (lev - ts_raw * (m - 1 - i)) for i in range(m)]
        mr = median(res)
        mad = median([abs(r - mr) for r in res])
        sr = max(1.4826 * mad, 0.08)
        psi_r = sr * clip(res[-1] / sr, -1.5, 1.5)
        persist = math.copysign(min(abs(res[-1]), abs(res[-2])), res[-1]) if res[-1] * res[-2] > 0 else 0.0

    dd = dr / 7.0
    mu, tau2 = PRIORS[age < 14]
    if m < 2:
        ts = clip(mu + dd, -0.3, 0.3)
    else:
        si2 = 0.5 * (1.4826 * mad) ** 2 + 0.03125 if m >= 3 else 0.0625
        wt = tau2 / (tau2 + si2 / (m * (m * m - 1.0) / 12.0))
        ts = clip(wt * (ts_raw - dd) + (1.0 - wt) * mu + dd, -0.3, 0.3)

    l1 = lg[-1]
    l7 = math.log1p(sum(a[-7:]) / len(a[-7:]))
    lastmax = l1 - math.log1p(max(a))
    feats = [lev, ts, q, z, dr, yng, l1, l7, lastmax, math.log(age), mad, psi_r, persist]

    p0, pq, pz, pd, g0, gs, gq, gz, gd, offset, last_w, gy = CURVE
    phi = sigmoid(p0 + pq * q + pz * z + pd * dr)
    gr = g0 + gs * ts + gq * q + gz * z + gd * dr + gy * yng
    reach, tot = 0.0, 0.0
    for day in range(1, 31):
        reach += phi ** day
        tot += math.exp(clip(gr * reach, -8, 8))
    curve = (1 - last_w) * lev + last_w * l1 + math.log(tot) + offset

    x = [clip((fv - m0) / s0, -4, 4) for fv, m0, s0 in zip(feats, MEAN, SCALE)]
    corr = C0 + sum(vh * math.tanh(bh + sum(wi * xi for wi, xi in zip(row, x))) for row, bh, vh in zip(W1, B1, V))
    need = math.log(max(TARGET - visits, 1))
    return sigmoid(1.983 * (curve + corr - need) - 0.023)


def rank(snapshot):
    games = [g for g in snapshot.get("games", []) if isinstance(g, dict)]
    drift = platform_drift(games)
    scored, seen = [], {}
    for g in games:
        try:
            gid = g["id"]
            if not isinstance(gid, str) or gid in seen or type(g["visits"]) not in (int, float) or not num(g["visits"]) < LIMIT:
                continue
            scored.append((-score_game(g, drift), gid))
            seen[gid] = True
        except (KeyError, TypeError, ValueError, ArithmeticError, IndexError):
            continue
    scored.sort()
    if not scored or (drift < 0.89 and -scored[0][0] < 0.6):
        return []
    if drift > 1.1:
        size = 10
    else:
        size = int(clip(sum(-p > 0.27 for p, _ in scored), 2, 6))
    return [gid for _, gid in scored[:size]]


def main(in_dir="/input", out_dir="/output"):
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        try:
            with open(os.path.join(in_dir, name), encoding="utf-8-sig") as fh:
                picks = rank(json.load(fh))
        except Exception:
            picks = []
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:3])

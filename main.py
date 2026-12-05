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
W1 = [[-0.295,-0.351,0.00782,0.137,0.26,-0.22,0.0877,0.126,0.0444,-0.267,0.104,-0.233,-0.0476],[-0.15,0.45,0.0562,-0.141,-0.377,0.0122,-0.132,0.033,0.409,-0.325,-0.158,-0.0534,-0.257],[0.0107,-0.278,0.0569,0.00993,0.0386,-0.0156,-0.19,0.107,-0.204,-0.28,0.0375,0.149,0.107],[0.18,-0.479,0.0257,-0.187,0.0632,0.394,-0.044,0.0293,-0.4,0.74,-0.00872,0.0539,0.34],[0.218,-0.377,-0.0338,-0.139,-0.0927,0.126,0.0472,-0.00666,0.128,0.137,-0.292,-0.02,-0.0364],[-0.158,0.295,-0.0682,-0.0481,-0.0658,0.147,-0.0743,0.429,-0.0904,0.792,0.0998,0.0264,0.105],[0.27,-0.234,-0.134,0.0834,0.0721,0.166,0.0358,-0.0173,-0.583,-0.579,-0.0275,0.0711,0.165],[0.268,-0.664,-0.114,0.0359,0.29,0.37,-0.309,0.396,-0.37,-0.118,-0.0308,0.148,0.148]]
B1 = [-0.275,0.00558,-0.589,1.25,1.24,0.281,-0.324,0.424]
V = [0.624,0.584,0.697,-1.03,1.02,0.818,-0.652,0.779]
C0 = -0.0398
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

W_DCG = [1.0 / math.log2(i + 2) for i in range(10)]
DEN = [0.0] + [sum(W_DCG[:n]) for n in range(1, 11)]


def bayes_top_k(probs_desc):
    """Exact Poisson-Binomial DP over active candidates (p >= 0.15) optimizing final utility."""
    k_max = min(10, len(probs_desc))
    ps = [p if p >= 0.15 else 0.0 for p in probs_desc[:18]]
    dp = [0.0] * 11
    dp[0] = 1.0
    for p in reversed(ps[k_max:]):
        q0 = 1.0 - p
        n10 = dp[10] + p * dp[9]
        for r in range(9, 0, -1):
            dp[r] = q0 * dp[r] + p * dp[r - 1]
        dp[0] = q0 * dp[0]
        dp[10] = n10
    suf = [None] * (k_max + 1)
    suf[k_max] = dp[:]
    for k in range(k_max - 1, -1, -1):
        p = ps[k]
        q0 = 1.0 - p
        nd = [q0 * dp[0]] + [q0 * dp[r] + p * dp[r - 1] for r in range(1, 10)] + [dp[10] + p * dp[9]]
        dp = nd
        suf[k] = dp[:]
    states = [(1.0, 0, 0.0)]
    best_k, best_u = 1, -1.0
    for k in range(1, k_max + 1):
        p = ps[k - 1]
        q0 = 1.0 - p
        wk = W_DCG[k - 1]
        ns = []
        if q0 > 0.0:
            ns.extend((pr * q0, mi, g) for pr, mi, g in states)
        if p > 0.0:
            ns.extend((pr * p, mi + 1, g + wk) for pr, mi, g in states)
        states = ns
        dpo = suf[k]
        cum = [[0.0] * 11 for _ in range(k + 1)]
        for mi in range(k + 1):
            mass = [0.0] * 11
            for r in range(11):
                nn = k if mi + r < k else (10 if mi + r > 10 else mi + r)
                mass[nn] += dpo[r]
            s = 0.0
            for nn in range(k, 11):
                s += mass[nn]
                cum[mi][nn] = s
        u = 0.0
        dk, d10 = DEN[k], DEN[10]
        for pr, mi, g in states:
            if g <= 0.0:
                continue
            sk, s10 = g / dk, g / d10
            for bar in (0.2, 0.4, 0.6):
                thr = bar - 1e-9
                if sk >= thr:
                    if s10 >= thr:
                        u += 2.0 * pr
                    else:
                        bn = k
                        for nn in range(k + 1, 11):
                            if g / DEN[nn] >= thr:
                                bn = nn
                            else:
                                break
                        u += 2.0 * pr * cum[mi][bn]
        if u > best_u + 1e-12:
            best_u, best_k = u, k
    return best_k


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
        size = bayes_top_k([-p for p, _ in scored])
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

"""Undervisited Radar V3: rank games under 25k visits likely to pass 100k in 30 days.

Pipeline per snapshot:
  1. Platform drift: median week-over-week ratio of established (25k+) games.
  2. Robust traffic decomposition: centered MAD of Theil-Sen residuals, bounded
     last-day residual influence, and two-day residual sign persistence.
  3. Empirical Bayes slope shrinkage: market-adjusted Theil-Sen slope shrunk
     toward an age-conditioned prior using OLS-proxy variance Sxx(m) + MAD.
  4. Boundary-weighted damped-growth curve plus 5-net tanh residual ensemble,
     fitted offline on the 12 public snapshots and validated via grouped LOSO.
Deterministic, Python 3.13 standard library only, fixed work per game.
Reads every /input/<id>.in and writes /output/<id>.out.
"""
import json
import math
import os
import sys

# Age-conditioned Empirical Bayes slope priors: (mu_prior, tau2_prior)
PRIORS = {True: (-0.02123, 0.008191), False: (0.01314, 0.004188)}

# Damped-growth curve: persistence (bias, favs, session, drift), daily growth
# (bias, slope, favs, session, drift), offset, last-day weight, young-game term
CURVE = [2.261, 0.5705, 0.1307, 4.743, 0.0412, 0.4798, -0.006155, 0.00716, 0.0006343, -0.4303, 0.178, 0.01199]

NAMES = (
    "lev ts q z drift young l1 l3 l7 lastmax maxshare wow up age lv peakago s7 spike mad psi_r persist"
).split()
MEAN = [4.658, 0.003596, 0.1841, -0.06685, -0.003489, 0.2563, 4.728, 4.75, 4.768, -0.516, 0.2059,
        0.1834, 0.4065, 3.573, 8.059, 5.463, 0.01527, 0.2167, 0.1107, 0.004273, 0.02802]
SCALE = [1.5, 0.06791, 1.064, 1.033, 0.1334, 0.4366, 1.571, 1.56, 1.55, 0.6263, 0.1832,
         0.6543, 0.2036, 1.582, 1.316, 4.712, 0.1501, 0.3988, 0.1195, 0.1631, 0.2302]

# Five 4-unit tanh residual nets: (input weights, hidden bias, output weights, output bias)
NETS = [
    ([[0.3564, 0.01028, -0.05706, -0.1829, -0.1065, -0.104, -0.2772, -0.09775, 0.4497, -0.1195, -0.1229, -0.1149, 0.04422, -0.5013, -0.09843, -0.1459, -0.2929, 0.03526, -0.268, 0.05796, -0.04227],
      [-0.1661, -0.2907, 0.05132, -0.2471, -0.1924, -0.8369, 0.02881, 0.3704, -0.1335, 1.13, -0.4439, -0.04035, 0.007489, 0.9087, -0.1559, -0.7118, -0.418, 0.5757, -0.1757, -0.28, 0.2118],
      [0.2206, -0.06254, 0.04519, -0.3083, -0.09454, -0.3879, 0.6339, -0.5995, 0.04979, -0.4675, -0.218, -0.2086, 0.04577, -0.5019, 0.01635, -0.1716, -0.3112, 2.589e-05, -0.2452, 0.08522, 0.08589],
      [-0.8325, -0.3667, 0.1392, 0.05687, 0.1926, -0.01361, -0.2766, 0.09537, 0.4458, 0.1645, 0.5637, -0.1985, -0.08948, 0.2671, 0.3443, 0.1632, 0.2148, -0.09366, 0.2615, 0.01904, 0.07117]],
     [0.8968, 0.8298, 0.4841, -1.036], [2.223, 0.5637, -1.07, 1.083], -0.3302),
    ([[0.4149, 0.282, 0.05794, 0.0754, 0.05052, 0.05223, 0.06885, -0.6014, 0.09539, 0.1476, 0.4781, 0.04493, -0.01537, 0.01969, -0.08593, 0.05197, 0.1228, -0.09266, 0.1006, 0.02255, -0.101],
      [-0.0869, 0.4561, 0.174, -0.1007, -0.4631, -0.4152, 0.4064, -0.2561, -0.03197, 0.1649, 0.1831, 0.6261, -0.1166, 1.182, -0.4842, -0.5504, -0.00841, -0.06466, -0.0448, -0.03776, 0.2085],
      [0.04104, -0.4467, -0.01135, -0.1741, 0.09446, 0.1535, -0.18, -0.4908, 0.3909, -0.9023, -0.1715, -0.3768, 0.09215, 0.1345, 0.2934, -0.09345, 0.03989, 0.104, 0.009229, 0.04783, 0.6811],
      [0.4901, -0.2548, -0.1527, 0.04319, 0.1435, 0.2844, 0.2282, -0.6081, -0.1523, -0.311, -0.2616, -0.3737, 0.08323, -0.9042, 0.3972, 0.4174, -0.1061, -0.1638, -0.08829, -0.006077, -0.1565]],
     [-0.4804, 0.3614, 1.835, -0.8193], [-1.621, -1.49, -1.499, -1.881], 0.0855),
    ([[0.1238, 0.177, -0.1998, -0.09186, -0.2833, 0.3822, -0.1712, 0.6133, 0.2209, 0.7449, -0.2981, 0.1792, 0.02388, 0.2824, -0.4798, -0.9618, -0.5563, 0.4786, -0.1802, -0.2715, 0.396],
      [0.6522, 0.07221, -0.1036, -0.09822, -0.2623, 0.5963, -0.3038, 0.5963, -0.4943, 0.4141, -0.4954, 0.6984, 0.005555, 0.3399, -0.3046, -0.8046, -0.3845, 0.2968, -0.1319, -0.1211, 0.1077],
      [0.1635, 0.4202, 0.005462, 0.1045, 0.02617, 0.4623, 0.6171, -1.298, 0.4049, -0.2524, 0.5714, -0.849, 0.1069, -0.2755, -0.09449, 0.3567, 0.5771, -0.1189, 0.05968, -0.05682, 0.1973],
      [0.1519, -0.4179, -0.02335, -0.08888, 0.2541, -0.6918, 0.1054, -0.6944, 0.5907, -0.27, 0.2747, -0.2901, -0.1556, 0.4543, 0.1791, 0.1036, -0.03578, -0.1016, 0.06102, 0.1389, 0.3467]],
     [0.2614, 0.1651, 0.3715, 1.121], [1.373, -1.849, -0.7919, -0.794], 0.6361),
    ([[-0.2772, 0.1915, 0.002575, 0.134, 0.08231, -0.1108, -0.2741, -0.1822, 0.2204, -0.2144, -0.3993, 0.2822, -0.07809, -0.2685, 0.2044, 0.1113, 0.3487, 0.1662, 0.2176, 0.1051, -0.2278],
      [0.3604, -0.1435, 0.03396, 0.1737, 0.1095, -0.0494, -0.5252, 0.7119, -0.7618, -0.3927, 0.1063, 0.5794, -0.1876, -0.1696, 0.1519, -0.08777, 0.04497, -0.1124, 0.1748, 0.1269, -0.1655],
      [0.2486, -0.1028, -0.2664, 0.3573, 0.4444, 0.339, 0.1332, 0.2964, 0.4166, -1.831, -0.3921, 0.3558, -0.2722, -0.2214, -0.2817, 0.203, -0.005408, -0.6964, 0.24, 0.3425, 0.4737],
      [-0.1134, -0.1224, 0.2807, 0.2291, 0.02282, 0.1183, -0.02928, 0.09463, -0.001751, -0.2228, 1.05, 0.2956, -0.2964, 0.4174, 0.2167, -0.7154, -0.3035, -0.5067, 0.2482, -0.1016, 0.8841]],
     [-1.043, -0.3353, -1.16, -0.2679], [-1.533, 1.634, -0.5533, -0.5784], -0.8566),
    ([[-0.3385, -0.3382, -0.3138, 0.178, 0.532, 0.6268, -0.307, 0.4834, 0.5485, -0.3571, -0.09643, -0.4766, 0.06969, -0.8877, 0.3211, 0.9088, -0.006971, -0.3564, 0.1513, 0.06527, 0.7282],
      [-0.3653, 0.1648, 0.2423, -0.08045, -0.1293, -0.4415, -0.09469, -0.04852, 0.2151, 0.4822, 0.289, -0.002825, -0.03861, 0.6266, -0.1662, -0.7062, 0.0007856, 0.42, -0.07509, -0.04054, -0.5831],
      [0.2742, -0.4262, 0.01601, -0.172, 0.06396, 0.005687, -0.1544, -0.4296, 0.07721, -0.8082, -0.08591, -0.2002, 0.1017, 0.1488, 0.221, -0.203, -0.05533, 0.007224, 0.003384, 0.07084, 0.5375],
      [0.3216, 0.3625, 0.08367, 0.1033, 0.06901, 0.07169, -0.08423, -0.4114, 0.1593, 0.2296, 0.6879, -0.1228, -0.05479, 0.1569, -0.08489, 0.0245, 0.1192, -0.05789, 0.05981, 0.03551, -0.1551]],
     [0.0002854, 0.3903, 1.588, -0.5171], [1.174, 1.566, -1.577, -1.432], 0.3355),
]

LIMIT = 25000
TARGET = 100000
CALIB = (1.983, -0.023)
ZERO_DRIFT = 0.89
ZERO_OVERRIDE = 0.6
VIRAL_DRIFT = 1.1
PICK_P = 0.27
MIN_PICKS, MAX_PICKS = 2, 6


def clip(x, lo, hi):
    return max(lo, min(hi, x))


def median(xs):
    s = sorted(xs)
    n = len(s)
    return (s[(n - 1) // 2] + s[n // 2]) / 2


def sigmoid(x):
    return 1 / (1 + math.exp(-clip(x, -50, 50)))


def num(x):
    """A finite number, or ValueError; a missing value counts as 0."""
    x = float(x or 0)
    if not math.isfinite(x):
        raise ValueError("not finite")
    return x


def history(game):
    """Daily visits as finite non-negative numbers, oldest first."""
    return [max(num(x), 0.0) for x in game["daily_visits"][-28:]]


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


def shrunk_slope(ts, m, mad, age, drift):
    """Shrink individual slope toward age-conditioned prior using OLS-proxy variance."""
    dd = math.log(drift) / 7.0
    mu, tau2 = PRIORS[age < 14]
    if m < 2:
        return clip(mu + dd, -0.3, 0.3)
    s_i2 = 0.5 * (1.4826 * mad) ** 2 + 0.5 * 0.0625 if m >= 3 else 0.0625
    v_i = s_i2 / (m * (m * m - 1.0) / 12.0)
    w = tau2 / (tau2 + v_i)
    return clip(w * (ts - dd) + (1.0 - w) * mu + dd, -0.3, 0.3)


def features(g, drift):
    d = history(g)
    age = max(num(g.get("days_since_release")), 1.0)
    a = d[-int(min(age, len(d))):]
    lg = [math.log1p(x) for x in a]
    n = len(a)

    def mean_log(k):
        return math.log1p(sum(a[-k:]) / len(a[-k:]))

    visits = max(num(g["visits"]), 1.0)
    fav_rate = (max(num(g.get("favorites")), 0.0) + 8) / (visits + 200)
    session = max(num(g.get("avg_session_min")), 0.5)

    w = lg[-10:]
    m = len(w)
    slopes = [(w[j] - w[i]) / (j - i) for i in range(m) for j in range(i + 1, m)]
    ts_raw = clip(median(slopes), -0.3, 0.3) if slopes else 0.0
    lev = median([y + ts_raw * (m - 1 - i) for i, y in enumerate(w)])

    if m <= 2:
        mad, psi_r, persist = 0.0, 0.0, 0.0
    else:
        res = [w[i] - (lev - ts_raw * (m - 1 - i)) for i in range(m)]
        med_r = median(res)
        mad = median([abs(r - med_r) for r in res])
        scale_r = max(1.4826 * mad, 0.08)
        psi_r = scale_r * clip(res[-1] / scale_r, -1.5, 1.5)
        persist = math.copysign(min(abs(res[-1]), abs(res[-2])), res[-1]) if res[-1] * res[-2] > 0 else 0.0

    ts = shrunk_slope(ts_raw, m, mad, age, drift)

    r = lg[-7:]
    mid, avg = (len(r) - 1) / 2, sum(r) / len(r)
    den = sum((i - mid) ** 2 for i in range(len(r)))
    s7 = sum((i - mid) * (y - avg) for i, y in enumerate(r)) / den if den else 0.0

    peak = max(a)
    top = sorted(a, reverse=True)
    before = math.log1p(sum(a[-14:-7]) / len(a[-14:-7])) if n > 7 else lg[0]
    return {
        "lev": lev, "ts": ts,
        "q": (math.log(fav_rate) + 3.2) / 0.5,
        "z": (math.log(session) - 2.5) / 0.6,
        "drift": math.log(drift),
        "young": float(age < 14),
        "l1": lg[-1], "l3": mean_log(3), "l7": mean_log(7),
        "lastmax": lg[-1] - math.log1p(peak),
        "maxshare": peak / max(sum(a), 1),
        "wow": clip(mean_log(7) - before, -3, 3),
        "up": sum(a[i] > a[i - 1] for i in range(max(1, n - 7), n)) / 7,
        "age": math.log(age),
        "lv": math.log(visits),
        "peakago": n - 1 - a.index(peak),
        "s7": clip(s7, -0.6, 0.6),
        "spike": math.log1p(top[0]) - math.log1p(top[1] if n > 1 else top[0]),
        "mad": mad, "psi_r": psi_r, "persist": persist,
    }


def curve_forecast(f):
    """Log of 30-day visits under growth that fades by a factor phi each day."""
    p0, pq, pz, pd, g0, gs, gq, gz, gd, offset, last_w, gy = CURVE
    phi = sigmoid(p0 + pq * f["q"] + pz * f["z"] + pd * f["drift"])
    g = g0 + gs * f["ts"] + gq * f["q"] + gz * f["z"] + gd * f["drift"] + gy * f["young"]
    reach, total = 0.0, 0.0
    for day in range(1, 31):
        reach += phi ** day
        total += math.exp(clip(g * reach, -8, 8))
    level = (1 - last_w) * f["lev"] + last_w * f["l1"]
    return level + math.log(total) + offset


def correction(f):
    x = [clip((f[k] - m) / s, -4, 4) for k, m, s in zip(NAMES, MEAN, SCALE)]
    out = 0.0
    for weights, bias, v, c in NETS:
        out += c + sum(vh * math.tanh(b + sum(wi * xi for wi, xi in zip(row, x)))
                       for row, b, vh in zip(weights, bias, v))
    return out / len(NETS)


def probability(g, drift):
    f = features(g, drift)
    need = math.log(max(TARGET - num(g["visits"]), 1))
    margin = curve_forecast(f) + correction(f) - need
    return sigmoid(CALIB[0] * margin + CALIB[1])


def rank(snapshot):
    games = [g for g in snapshot.get("games", []) if isinstance(g, dict)]
    drift = platform_drift(games)
    scored, seen = [], {}
    for g in games:
        try:
            gid = g["id"]
            if not isinstance(gid, str) or gid in seen or type(g["visits"]) not in (int, float) or not num(g["visits"]) < LIMIT:
                continue
            scored.append((-probability(g, drift), gid))
            seen[gid] = True
        except (KeyError, TypeError, ValueError, ArithmeticError, IndexError):
            continue
    scored.sort()
    if not scored:
        return []
    if drift < ZERO_DRIFT and -scored[0][0] < ZERO_OVERRIDE:
        return []
    if drift > VIRAL_DRIFT:
        size = 10
    else:
        size = int(clip(sum(-p > PICK_P for p, _ in scored), MIN_PICKS, MAX_PICKS))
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

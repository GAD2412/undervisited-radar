"""Rank games under 25k visits likely to pass 100k in 30 days: damped growth plus two small nets."""
import json
import math
import os
import sys

CURVE = [2.18, 0.213, 0.281, 4.88, 0.0387, 0.498, -0.00359, 0.000281, -0.0267, -0.362, 0.184, -0.0219]

NAMES = ("lev ts q z drift young l1 l3 l7 lastmax maxshare wow up age lv peakago s7 spike").split()
MEAN = [5.1, 0.00514, 0.0591, -0.0668, -0.00554, 0.166, 5.16, 5.19, 5.21,
        -0.517, 0.179, 0.159, 0.43, 4.39, 9.41, 5.93, 0.0114, 0.199]
SCALE = [1.58, 0.0842, 1.13, 1.02, 0.133, 0.372, 1.64, 1.64, 1.64,
         0.6, 0.162, 0.621, 0.187, 1.8, 2.28, 4.62, 0.141, 0.366]

NETS = [
    ([[-0.111, 0.215, -0.049, -0.122, -0.046, -0.677, 0.112, -0.203, 0.413, -0.388, 0.144, -0.442, -0.093, 0.107, -0.184, -0.009, -0.129, 0.027],
      [0.547, 0.257, 0.027, 0.088, -0.053, 0.083, 0.228, -0.192, -0.383, 0.169, 0.076, 0.142, 0.021, -0.221, -0.297, -0.02, -0.154, -0.128],
      [-0.354, 0.228, 0.014, 0.035, 0.055, -0.449, 0.238, -0.184, -0.036, 0.062, 0.218, -0.341, 0.058, 0.449, 0.267, -0.051, 0.171, 0.031],
      [-0.454, -0.015, -0.048, -0.095, -0.045, 0.722, 0.347, 0.109, 0.154, -0.629, -0.367, 0.278, -0.09, -0.47, 0.056, 0.246, 0.209, -0.152]],
     [0.85, 0.417, -0.349, -0.636], [-0.989, -1.081, -1.287, -1.22], 0.201),
    ([[-0.484, -0.353, -0.055, -0.058, 0.003, 0.241, -0.253, -0.106, 0.721, 0.185, 0.24, -0.157, -0.018, -0.188, 0.319, -0.08, -0.004, 0.045],
      [-0.228, -0.648, 0.008, 0, 0.118, -0.009, 0.182, 0.256, 0.302, -0.645, 0.907, 0.524, 0.021, -0.432, -0.592, 0.33, 0.074, -0.01],
      [-0.399, -0.168, -0.12, -0.123, -0.356, 0.129, 0.098, 0.308, 0.274, -0.268, 0.356, 0.859, -0.27, 0.053, 0.072, 0.042, 0.358, 0.34],
      [-0.025, -0.266, 0.077, 0.062, 0.024, -0.193, -0.193, 0.314, 0.188, -0.305, 0.269, 0.843, 0.003, -0.053, -0.431, 0.172, 0.226, 0.041]],
     [0.452, -0.616, -1.57, -0.306], [1.279, -0.677, -0.811, 1.369], -0.764),
]

LIMIT = 25000
TARGET = 100000
CALIB = (1.983, -0.023)
ZERO_DRIFT = 0.89
ZERO_OVERRIDE = 0.6
VIRAL_DRIFT = 1.1
QUIET_DRIFT = 0.985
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
    x = float(x or 0)
    if not math.isfinite(x):
        raise ValueError("not finite")
    return x


def history(game):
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
    slopes = [(w[j] - w[i]) / (j - i) for i in range(len(w)) for j in range(i + 1, len(w))]
    ts = clip(median(slopes), -0.3, 0.3) if slopes else 0.0
    lev = median([y + ts * (len(w) - 1 - i) for i, y in enumerate(w)])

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
    }


def curve_forecast(f):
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
    elif drift < QUIET_DRIFT:
        size = MIN_PICKS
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

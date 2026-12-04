"""Undervisited Radar: rank games under 25k visits likely to pass 100k in 30 days.

Pipeline per snapshot:
  1. Platform drift: median week-over-week ratio of the established (25k+) games.
  2. Forecast log of the next 30 days' visits: a damped-growth curve whose persistence
     depends on favourite rate, session length and drift, plus a small tanh-net correction.
  3. Turn forecast minus required traffic into a probability, rank, and cut the list.
Constants were fitted offline on the 12 public practice snapshots, with models
compared by leaving one whole snapshot out at a time.
Deterministic, standard library only, fixed work per game.
Reads every /input/<id>.in and writes /output/<id>.out.
"""
import json
import math
import os
import sys

# damped-growth curve: persistence (bias, favourites, session, drift), daily growth
# (bias, slope, favourites, session, drift), offset, last-day weight, young-game term
CURVE = [2.179, 0.213, 0.2811, 4.878, 0.03867, 0.498, -0.003593, 0.0002806, -0.02667, -0.3624, 0.1844, -0.02194]

NAMES = ("lev ts q z drift young l1 l3 l7 lastmax maxshare wow up age lv peakago s7 spike").split()
MEAN = [5.098, 0.00514, 0.0591, -0.06683, -0.005543, 0.1655, 5.159, 5.187, 5.21,
        -0.517, 0.1789, 0.1585, 0.4298, 4.394, 9.412, 5.934, 0.01144, 0.1994]
SCALE = [1.585, 0.08424, 1.13, 1.02, 0.1328, 0.3716, 1.643, 1.639, 1.636,
         0.6001, 0.1617, 0.6214, 0.1874, 1.799, 2.277, 4.622, 0.1405, 0.3665]

# two residual nets (4 tanh units each): (input weights, hidden bias, output weights, output bias)
NETS = [
    ([[-0.1109, 0.2146, -0.049, -0.1223, -0.0461, -0.6775, 0.1122, -0.2028, 0.4133, -0.3882, 0.1443, -0.4418, -0.093, 0.1072, -0.1845, -0.0086, -0.1286, 0.0268],
      [0.5471, 0.2568, 0.0272, 0.0885, -0.0534, 0.0829, 0.2278, -0.1916, -0.3827, 0.1688, 0.0758, 0.1422, 0.0206, -0.2207, -0.2974, -0.0201, -0.154, -0.1277],
      [-0.3536, 0.2275, 0.0137, 0.0345, 0.0554, -0.4494, 0.2377, -0.1841, -0.0361, 0.0622, 0.218, -0.3408, 0.0575, 0.4492, 0.2666, -0.0505, 0.171, 0.0306],
      [-0.4536, -0.0147, -0.048, -0.0949, -0.045, 0.7223, 0.3471, 0.1088, 0.1543, -0.6295, -0.3672, 0.2776, -0.0904, -0.4697, 0.056, 0.2462, 0.2088, -0.1522]],
     [0.8501, 0.4171, -0.3494, -0.6364], [-0.9893, -1.081, -1.287, -1.22], 0.201),
    ([[-0.4838, -0.3527, -0.0548, -0.0575, 0.003, 0.2413, -0.2526, -0.106, 0.7206, 0.1852, 0.2404, -0.1569, -0.0185, -0.1883, 0.3194, -0.0799, -0.0042, 0.0447],
      [-0.2276, -0.6485, 0.008, -0.0001, 0.1182, -0.0085, 0.1819, 0.2559, 0.3019, -0.6446, 0.9075, 0.5237, 0.021, -0.4318, -0.5919, 0.3302, 0.0745, -0.0099],
      [-0.3993, -0.1679, -0.1198, -0.1227, -0.3558, 0.1285, 0.098, 0.308, 0.2737, -0.2679, 0.3563, 0.8592, -0.2698, 0.0528, 0.0725, 0.0416, 0.3577, 0.3402],
      [-0.0254, -0.2663, 0.0768, 0.0616, 0.0238, -0.1926, -0.1932, 0.314, 0.1882, -0.3052, 0.2685, 0.8426, 0.0031, -0.0526, -0.4311, 0.1723, 0.2256, 0.0405]],
     [0.4524, -0.6155, -1.57, -0.3057], [1.279, -0.6767, -0.8112, 1.369], -0.7638),
]

LIMIT = 25000          # eligible below this
TARGET = 100000        # breakout at or above this after 30 days
CALIB = (1.983, -0.023)  # probability = logistic(a * margin + b)
ZERO_DRIFT = 0.89      # weaker platform than this, with no strong candidate: answer []
ZERO_OVERRIDE = 0.6    # a candidate this likely keeps the list non-empty
VIRAL_DRIFT = 1.1      # viral week: more than ten breakouts, fill all ten places
PICK_P = 0.27          # other weeks: list length follows candidates above this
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


def features(g, drift):
    d = history(g)
    age = max(num(g.get("days_since_release")), 1.0)
    a = d[-int(min(age, len(d))):]          # drop the zeros padded before release
    lg = [math.log1p(x) for x in a]
    n = len(a)

    def mean_log(k):
        return math.log1p(sum(a[-k:]) / len(a[-k:]))

    visits = max(num(g["visits"]), 1.0)
    fav_rate = (max(num(g.get("favorites")), 0.0) + 8) / (visits + 200)   # shrunk to 4%
    session = max(num(g.get("avg_session_min")), 0.5)

    # robust trend: Theil-Sen slope on the last ten days, level read at the last day
    w = lg[-10:]
    slopes = [(w[j] - w[i]) / (j - i) for i in range(len(w)) for j in range(i + 1, len(w))]
    ts = clip(median(slopes), -0.3, 0.3) if slopes else 0.0
    lev = median([y + ts * (len(w) - 1 - i) for i, y in enumerate(w)])

    # least-squares slope of the last week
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
    """log of 30-day visits under growth that fades by a factor phi each day."""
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
        except Exception:  # last resort: a valid empty answer, never a crash
            picks = []
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:3])

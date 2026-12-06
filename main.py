import json, os
from math import log

med = lambda xs: sorted(xs)[len(xs) // 2]

for fn in sorted(os.listdir("/input")):
    if not fn.endswith(".in"):
        continue
    games = json.load(open(f"/input/{fn}", encoding="utf-8-sig"))["games"]
    ratios = [
        (sum(g["daily_visits"][7:]) + 1) / (sum(g["daily_visits"][:7]) + 1)
        for g in games
        if g["visits"] >= 25000 and g["days_since_release"] > 14 and len(g["daily_visits"]) > 13
    ]
    lm = log(max(0.5, min(2, med(ratios)))) if len(ratios) > 4 else 0
    scored = []
    for g in games:
        v = g["visits"]
        if v >= 25000:
            continue
        w = [log(max(x, 0) + 1) for x in g["daily_visits"][-max(1, int(g["days_since_release"])) :][-10:]]
        m = len(w)
        if not m:
            continue
        ts = max(-0.3, min(0.3, med([(w[j] - w[i]) / (j - i) for i in range(m) for j in range(i + 1, m)]))) if m > 1 else 0
        p = [w[i] + ts * (m - 1 - i) for i in range(m)]
        lev = med(p)
        k = m**3 - m
        s = (k * ts + 21 * lm) / (k + 144)
        sc = (
            2.5 * lev
            - 1.5 * max(w)
            - log(1e5 - v)
            + 9.7 * s
            + 5.5 * lm
            - 2 * med([abs(x - lev) for x in p])
            + 8.6 * max(s, 0) * (log(max(g["avg_session_min"], 0.5)) - 2.5)
        )
        if sc > -3.9:
            scored.append((-sc, g["id"]))
    open(f"/output/{fn[:-3]}.out", "w").write(json.dumps([gid for _, gid in sorted(scored)[:10]]))

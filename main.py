import json, os
from math import log
from statistics import median as med

for fn in os.listdir("/input"):
    if not fn.endswith(".in"):
        continue
    gs = json.load(open(f"/input/{fn}", encoding="utf-8-sig"))["games"]
    rs = [(sum(g["daily_visits"][7:]) + 1) / (sum(g["daily_visits"][:7]) + 1) for g in gs if g["visits"] >= 25000 and g["days_since_release"] > 14]
    lm = log(med(rs)) if len(rs) > 4 else 0
    out = []
    for g in gs:
        v = g["visits"]
        if v < 25000:
            w = [log(x + 1) for x in g["daily_visits"][-g["days_since_release"] :][-10:]]
            m = len(w)
            ts = max(-0.3, min(0.3, med([(w[j] - w[i]) / (j - i) for i in range(m) for j in range(i + 1, m)]))) if m > 1 else 0
            ps = sorted(w[i] - ts * i for i in range(m))
            lev = med(ps) + ts * (m - 1)
            s = (m**3 * ts + 21 * lm) / (m**3 + 144)
            sc = 1.8 * lev - 0.8 * max(w) - log(1e5 - v) + 11.6 * s + 5.2 * lm - (ps[-1] - ps[0]) + 8.8 * max(s, 0) * (log(max(g["avg_session_min"], 0.5)) - 2.5)
            if sc > -4.1:
                out.append((-sc, g["id"]))
    open(f"/output/{fn[:-3]}.out", "w").write(json.dumps([gid for _, gid in sorted(out)[:10]]))

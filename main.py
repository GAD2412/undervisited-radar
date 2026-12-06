import glob, json
from math import log
from statistics import median

for p in glob.glob("/input/*.in"):
  gs = json.load(open(p, "rb"))["games"]
  rs = [(sum(g["daily_visits"][7:]) + 1) / (sum(g["daily_visits"][:7]) + 1) for g in gs if g["visits"] >= 25e3 and g["days_since_release"] > 14]
  lm = log(median(rs)) if len(rs) > 4 else 0
  out = []
  for g in gs:
    v = g["visits"]
    if v < 25e3:
      w = [log(x + 1) for x in g["daily_visits"][-g["days_since_release"]:][-10:]]
      m = len(w)
      ts = min(0.3, median((w[j] - w[i]) / (j - i) for i in range(m) for j in range(i + 1, m))) if m > 1 else 0
      ps = [w[i] - ts * i for i in range(m)]
      s = (m**3 * ts + 21 * lm) / (m**3 + 144)
      sc = 2 * (median(ps) + ts * (m - 1)) - max(w) - log(1e5 - v) + 12 * s + 6 * lm - max(ps) + min(ps) + 3.3 * max(s, 0) * log(max(g["avg_session_min"], 0.5)**2 * (g["favorites"] + 8) / 6 / (v + 200))
      if sc > -4.1:
        out.append((-sc, g["id"]))
  json.dump([i for _, i in sorted(out)[:10]], open(f"/output/{p[7:-3]}.out", "w"))

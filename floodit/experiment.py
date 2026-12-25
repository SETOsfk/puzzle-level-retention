"""Extra-steps and ad-frequency experiment in Flood-It!, from group totals (groups.csv). See PROTOCOL.md."""
import json, numpy as np, pandas as pd
from scipy import stats

d = pd.read_csv("groups.csv")
def trend(t, by, y):  # points per doubling of the dose, linear probability with robust variance
    g = t.groupby(by)[["n", y]].sum(); x = np.log2(g.index.to_numpy(float)); n, k = g.n.to_numpy(float), g[y].to_numpy(float)
    xc = x - (n * x).sum() / n.sum(); p = k / n; sxx = (n * xc**2).sum(); b = (k * xc).sum() / sxx
    a = k.sum() / n.sum(); f = a + b * xc
    s = np.sqrt((xc**2 * (k * (1 - f)**2 + (n - k) * f**2)).sum()) / sxx
    return dict(slope=100*b, lo=100*(b-1.96*s), hi=100*(b+1.96*s), p=2*stats.norm.sf(abs(b/s)),
                arms={int(i): dict(n=int(r.n), rate=round(100*r[y]/r.n, 1)) for i, r in g.iterrows()})
def diff(t, by, lo, hi, y):
    g = t.groupby(by)[["n", y]].sum(); p = g[y]/g.n; s = np.sqrt((p*(1-p)/g.n)[[lo, hi]].sum()); e = p[hi]-p[lo]
    return [round(100*v, 1) for v in (e, e-1.96*s, e+1.96*s)]
def srm(t, by): return float(stats.chisquare(t.groupby(by).n.sum()).pvalue)
def bal(t, by, y):
    g = t.groupby(by)[["n", y]].sum(); return float(stats.chi2_contingency(np.c_[g[y], g.n-g[y]])[1])
A = d[d.platform == "A"]; C = A[A.steps > 3]; I = d[d.platform == "I"]; IC = I[I.steps > 3]
out = dict(srm=dict(steps_all=srm(A, "steps"), steps_5_10_20=srm(C, "steps"), ads=srm(A, "ads")),
  balance={f"{b}_{y}": bal(t, b, y) for b, t in (("steps", C), ("ads", A)) for y in ("us", "tablet")},
  primary=dict(steps=trend(C, "steps", "ret"), ads=trend(A, "ads", "ret")),
  steps_20_vs_5=diff(C, "steps", 5, 20, "ret"), ads_16_vs_2=diff(A, "ads", 2, 16, "ret"),
  steps_20_vs_3=diff(A, "steps", 3, 20, "ret"), ios_steps=trend(IC, "steps", "ret"), ios_ads=trend(I, "ads", "ret"),
  secondary={f"{b}_{y}": {k: v for k, v in trend(t, b, y).items()} for b, t in (("steps", C), ("ads", A)) for y in ("ret1", "used", "removed", "played")})
p = [out["primary"][k]["p"] for k in ("steps", "ads")]; o = np.argsort(p)
h = {("steps", "ads")[o[0]]: min(1, 2*p[o[0]])}; h[("steps", "ads")[o[1]]] = max(min(1, p[o[1]]), *h.values()); out["holm"] = h
q = C[C.steps == 5]; pbar = q.ret.sum()/q.n.sum(); out["mde_5_vs_20"] = 100*2.8*np.sqrt(2*pbar*(1-pbar)/q.n.sum())
for by, t in (("steps", C), ("ads", A)):  # active days per player on days 1 to 7
    g = t.groupby(by)[["n", "days", "days2"]].sum(); m = g.days/g.n; se = np.sqrt((g.days2/g.n-m**2)/g.n)
    out[f"days_{by}"] = {int(k): [round(m[k], 2), round(m[k]-1.96*se[k], 2), round(m[k]+1.96*se[k], 2)] for k in m.index}
out["players"] = dict(android=int(A.n.sum()), android_5_10_20=int(C.n.sum()), ios=int(I.n.sum()))
assert out["players"]["android"] == 2632, out["players"]
json.dump(out, open("experiment.json", "w"), indent=1); print(json.dumps(out, indent=1))

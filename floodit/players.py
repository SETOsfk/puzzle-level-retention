"""Flood-It! player table: checks on the experiment, prediction of leaving, clustering. python3 players.py players.csv
See PROTOCOL.md. Risk for the interaction uses only facts known before play, because play comes after the extra steps."""
import json, sys, warnings
import numpy as np, pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import adjusted_rand_score, brier_score_loss, roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GridSearchCV, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
CUT, LAST = 81 * 24, 106 * 24  # 1 September; last start with 8 days of follow-up (hours since 12 June)
PLAY = "events seconds sessions q_start q_win q_fail q_reset p_start p_win p_fail retry small large extra no_more reward screens crashes last_min".split()

def load(path):
    d = pd.read_csv(path).fillna({"seconds": 0}); m = np.zeros((len(d), 28)); a = np.zeros((len(d), 28))
    for i, s in enumerate(d.days):
        for t in s.split(): k, g, on = map(int, t.split(":")); m[i, k], a[i, k] = g, on
    d["ret"] = a[:, 1:8].max(1).astype(int); d["leave"] = 1 - d.ret; d["games"] = d.q_start + d.p_start
    keep = (d.hour0 < LAST).to_numpy(); return d[keep].reset_index(drop=True), m[keep]
def base(d): return np.c_[d.us, d.organic, d.platform == "IOS", d.device == "tablet", pd.get_dummies(d.continent).reindex(columns=["Asia", "Europe", "Africa", "Oceania"], fill_value=0)].astype(float)
def feats(d): return np.c_[np.log1p(d[PLAY]), base(d)]
def boot(y, *ps, b=2000, seed=0):
    r = np.random.default_rng(seed); s = []
    for _ in range(b): i = r.integers(0, len(y), len(y)); s.append([roc_auc_score(y[i], p[i]) for p in ps])
    return np.array(s)
ci = lambda v: [round(float(q), 3) for q in np.percentile(v, [2.5, 97.5])]

def predict(d):
    tr, te = (d.hour0 < CUT).to_numpy(), (d.hour0 >= CUT).to_numpy(); X, y = feats(d), d.leave.to_numpy(); g = np.log1p(d[["games"]].to_numpy())
    one = LogisticRegression().fit(g[tr], y[tr]); lr = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=10, scoring="roc_auc")).fit(X[tr], y[tr])
    gb = GridSearchCV(HistGradientBoostingClassifier(max_iter=150, random_state=0), dict(learning_rate=[.03, .08], max_leaf_nodes=[4, 8, 16], l2_regularization=[1, 20]), scoring="roc_auc", n_jobs=4).fit(X[tr], y[tr])
    P = [m.predict_proba(x[te])[:, 1] for m, x in ((one, g), (lr, X), (gb, X))]; Y = y[te]; B = boot(Y, *P); names = ("games", "logistic", "boosting")
    imp = permutation_importance(gb, X[te], Y, scoring="roc_auc", n_repeats=20, random_state=0).importances_mean
    lab = PLAY + ["us", "organic", "ios", "tablet", "asia", "europe", "africa", "oceania"]; q = pd.qcut(P[1], 5, labels=False)
    return dict(train=int(tr.sum()), test=int(te.sum()), leave_rate=round(Y.mean(), 3),
        auc={n: [round(roc_auc_score(Y, p), 3), *ci(B[:, i])] for i, (n, p) in enumerate(zip(names, P))},
        gain_logistic_over_games=[round(float((B[:, 1]-B[:, 0]).mean()), 3), *ci(B[:, 1]-B[:, 0])], gain_boosting_over_logistic=[round(float((B[:, 2]-B[:, 1]).mean()), 3), *ci(B[:, 2]-B[:, 1])],
        brier=dict(model=round(brier_score_loss(Y, P[1]), 3), constant=round(brier_score_loss(Y, np.full(len(Y), y[tr].mean())), 3)),
        fifths=[dict(predicted=round(float(P[1][q == k].mean()), 3), actual=round(float(Y[q == k].mean()), 3), n=int((q == k).sum())) for k in range(5)],
        top=[[lab[i], round(float(imp[i]), 3)] for i in np.argsort(-imp)[:6]])

def check(d):
    a = d[(d.platform == "ANDROID") & d.ads.isin([2, 4, 8, 16]) & d.steps.notna()].copy(); c = a[a.steps > 3].copy(); out = dict(android=len(a), clean=len(c))
    for by, t in (("steps", c), ("ads", a)): out[f"start_time_p_{by}"] = float(stats.kruskal(*[v.hour0 for _, v in t.groupby(by)]).pvalue)
    x = base(c); c["risk"] = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression()), x, c.leave, cv=10, method="predict_proba")[:, 1]
    z = stats.zscore(c.risk); t = np.log2(c.steps) - np.log2(c.steps).mean(); M = np.c_[np.ones(len(c)), t, z, t*z]; y = c.ret.to_numpy(float)
    b = np.linalg.lstsq(M, y, rcond=None)[0]; e = y - M @ b; I = np.linalg.inv(M.T @ M); V = I @ (M.T * e**2) @ M @ I
    out["interaction"] = dict(points=100*b[3], p=float(2*stats.norm.sf(abs(b[3]/V[3, 3]**.5))), risk_auc=roc_auc_score(c.leave, c.risk))
    out["adjusted_steps"] = dict(points=100*b[1], p=float(2*stats.norm.sf(abs(b[1]/V[1, 1]**.5)))); return out

def fit_labels(name, x, k, seed):
    if name == "k-means": return KMeans(k, n_init=5, random_state=seed).fit_predict(x)
    if name == "mixture": return GaussianMixture(k, covariance_type="diag", n_init=2, reg_covar=1e-2, random_state=seed).fit_predict(x)
    if name == "Ward": return fcluster(linkage(x, "ward"), k, "maxclust") - 1
    r = np.random.default_rng(seed); n = len(x); S = np.zeros((n, n)); C = np.full((n, n), 1e-9)
    for b in range(30):
        i = r.choice(n, int(.8*n), False); l = KMeans(k, n_init=1, random_state=seed*100+b).fit_predict(x[i]); C[np.ix_(i, i)] += 1; S[np.ix_(i, i)] += l[:, None] == l
    D = 1 - S/C; np.fill_diagonal(D, 0); return fcluster(linkage(squareform(np.clip(D, 0, 1), checks=False), "average"), k, "maxclust") - 1
def stability(lab, n, reps=10, seed=0):  # do two overlapping 80 % samples group the shared players alike?
    r = np.random.default_rng(seed); s = []
    for q in range(reps):
        i, j = (np.sort(r.choice(n, int(.8*n), False)) for _ in "ab"); both, a, b = np.intersect1d(i, j, return_indices=True)
        s.append(adjusted_rand_score(lab(i, q)[a], lab(j, q+50)[b]))
    return float(np.mean(s))
def shuffle(x, r): return np.c_[tuple(r.permutation(c) for c in x.T)]

def cluster(d, n=900):
    p = d[d.games > 0].reset_index(drop=True); cols = [c for c in PLAY if c not in ("crashes", "reward", "no_more")]
    tr, te = p[p.hour0 < CUT], p[p.hour0 >= CUT]; sc = StandardScaler().fit(np.log1p(tr[cols])); r = np.random.default_rng(1)
    X = sc.transform(np.log1p(tr[cols])); T = sc.transform(np.log1p(te[cols])); s = X[r.choice(len(X), min(n, len(X)), False)]; out = dict(players=len(p), methods={})
    base_x = lambda t: np.c_[(g := np.log1p(t.games)), g**2, (h := np.log1p(t.seconds)), h**2]
    for m in ("k-means", "mixture", "Ward", "consensus"):
        tab = {}
        for k in range(2, 9):
            z = shuffle(s, r); tab[k] = [round(stability(lambda i, q: fit_labels(m, v[i], k, q), len(v)), 2) for v in (s, z)]
        k = max(tab, key=lambda v: tab[v][0] - tab[v][1]); L = fit_labels(m, s, k, 0); cen = np.array([s[L == u].mean(0) for u in np.unique(L)])
        near = lambda x: ((x[:, None] - cen)**2).sum(2).argmin(1); a, b = near(X), near(T); O = np.eye(len(cen))
        f = lambda e: make_pipeline(StandardScaler(), LogisticRegression(C=1)).fit(np.c_[base_x(tr), O[a]] if e else base_x(tr), tr.leave).predict_proba(np.c_[base_x(te), O[b]] if e else base_x(te))[:, 1]
        B = boot(te.leave.to_numpy(), f(0), f(1), b=1000)
        out["methods"][m] = dict(k=k, stability=tab[k][0], shapeless=tab[k][1], table=tab, gain=[round(float((B[:, 1]-B[:, 0]).mean()), 3), *ci(B[:, 1]-B[:, 0])],
            groups=[dict(share=round(float((b == u).mean()), 3), leave=round(float(te.leave[b == u].mean()), 3), leave_train=round(float(tr.leave[a == u].mean()), 3), games=float(te.games[b == u].median()), minutes=round(float(te.seconds[b == u].median()/60), 1), q_share=round(float((te.q_start/te.games)[b == u].mean()), 2), extra=round(float((te.extra[b == u] > 0).mean()), 2)) for u in range(len(cen))])
    return out

def dtw(x, w=2):
    n, T = x.shape; D = np.full((T+1, T+1, n, n), np.inf, np.float32); D[0, 0] = 0
    for i in range(1, T+1):
        for j in range(max(1, i-w), min(T, i+w)+1): D[i, j] = (x[:, None, i-1]-x[None, :, j-1])**2 + np.minimum(np.minimum(D[i-1, j], D[i, j-1]), D[i-1, j-1])
    return np.sqrt(D[T, T])
def paths(d, m, n=700):
    ok = ((d.hour0 < 100*24) & (d.ret == 1)).to_numpy(); x = np.log1p(m[ok][:, :14]); r = np.random.default_rng(2); x = x[r.choice(len(x), min(n, len(x)), False)]
    z = x.copy(); z[:, 1:] = np.array([r.permutation(v) for v in z[:, 1:]]); A, Z = dtw(x), dtw(z)
    lab = lambda D, k: lambda i, q: fcluster(linkage(squareform(D[np.ix_(i, i)], checks=False), "ward"), k, "maxclust")
    t = {k: [round(stability(lab(D, k), len(D), 20), 2) for D in (A, Z)] for k in range(2, 7)}; k = max(t, key=lambda v: t[v][0]-t[v][1])
    L = lab(A, k)(np.arange(len(A)), 0); return dict(players=int(ok.sum()), sample=len(x), k=k, table=t, groups=[dict(share=round(float((L == u).mean()), 3), games=[round(float(v), 1) for v in np.expm1(x[L == u]).mean(0)]) for u in np.unique(L)])

if __name__ == "__main__":
    d, m = load(sys.argv[1]); out = dict(players=len(d), returned=round(d.ret.mean(), 3), removed_day0=round(float((d.removed_day == 0).mean()), 3), experiment=check(d))
    assert out["experiment"]["android"] == 2632 and out["experiment"]["clean"] == 1899, out["experiment"]
    out["prediction"] = predict(d); print(json.dumps(out, indent=1), flush=True); out["clusters"] = cluster(d); out["paths"] = paths(d, m)
    json.dump(out, open("players.json", "w"), indent=1); print(json.dumps({k: out[k] for k in ("clusters", "paths")}))

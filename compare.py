"""Method comparison under PROTOCOL.md. Usage: python compare.py DATA_DIR results"""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.covariance import MinCovDet
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier, StackingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, LocalOutlierFactor
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from analyze import CLOSE_WIN, load
from depth import dtw_matrix, hazards, shrink, unusual_levels
from model import TENURE, logit
warnings.filterwarnings("ignore")
MAX_POS = 150          # levels with enough players in every fold


# ---------- A. levels ----------
def levels(con, seed=0):
    p = con.execute("SELECT user_id, min(pos) entry, max(pos) exit_, any_value(quit_seen) q FROM a JOIN players USING (user_id) GROUP BY 1 ORDER BY 1").df()
    f = con.execute(f"""SELECT pos, avg(1 - f_success) fail, avg(f_help) help, avg(f_duration) dur, avg((f_success = 0 AND f_reststep > 0)::INT) gave_up,
        avg((f_success = 1 AND f_reststep <= {CLOSE_WIN})::INT) close FROM a WHERE pos <= {MAX_POS} GROUP BY 1 ORDER BY 1""").df().set_index("pos")
    rng = np.random.default_rng(seed); fold = rng.integers(0, 5, len(p))
    def table(d):
        r = np.array([((d.entry <= l) & (d.exit_ >= l)).sum() for l in range(1, MAX_POS + 1)])
        q = np.array([((d.exit_ == l) & (d.q == 1)).sum() for l in range(1, MAX_POS + 1)])
        return r, q
    def pickers(r, q):
        h = q / np.maximum(r, 1)
        z = StandardScaler().fit_transform(np.c_[f.values, np.sqrt(h)])
        top = lambda s: np.argsort(-s)[:10]
        w = 7; roll = np.array([q[i:i + w].sum() / r[i:i + w].sum() for i in range(MAX_POS - w + 1)])
        i = roll.argmax()
        return {"raw rate": top(h), "empirical Bayes": top(shrink(q, r)["lo"]), "robust z": top(unusual_levels(h, r, f.fail.values)),
                "isolation forest": top(-IsolationForest(n_estimators=300, random_state=0).fit(z).score_samples(z)),
                "local outlier factor": top(-LocalOutlierFactor(20).fit(z).negative_outlier_factor_),
                "robust Mahalanobis": top(MinCovDet(random_state=0).fit(z).mahalanobis(z)), "scan window": np.arange(i, i + w)}
    acc, picks, tabs = {}, {}, []
    for k in range(5):
        r, q = table(p[fold != k]); rt, qt = table(p[fold == k]); tabs.append((rt, qt))
        for m, s in pickers(r, q).items():
            picks.setdefault(m, []).append(sorted(int(x) + 1 for x in s))
            acc.setdefault(m, []).append((qt[s].sum(), rt[s].sum(), np.delete(qt, s).sum(), np.delete(rt, s).sum()))
    out = {}
    for m, v in acc.items():
        q1, r1, q0, r0 = np.sum(v, 0)
        se = np.sqrt(1 / q1 + 1 / q0)          # one quit per player, so quits are independent counts
        lr = np.log((q1 / r1) / (q0 / r0))
        out[m] = {"ratio": np.exp(lr), "lo": np.exp(lr - 1.96 * se), "hi": np.exp(lr + 1.96 * se), "works": bool(lr - 1.96 * se > 0), "picks": picks[m]}
    # cross-fitted size of the best window against the seven levels on each side
    z1 = z0 = n1 = n0 = 0
    for (rt, qt), s in zip(tabs, picks["scan window"]):
        a, b = s[0] - 1, s[-1]; near = np.r_[max(a - 7, 0):a, b:b + 7]
        z1 += qt[a:b].sum(); n1 += rt[a:b].sum(); z0 += qt[near].sum(); n0 += rt[near].sum()
    lr, se = np.log((z1 / n1) / (z0 / n0)), np.sqrt(1 / z1 + 1 / z0)
    out["window vs neighbours"] = {"ratio": np.exp(lr), "lo": np.exp(lr - 1.96 * se), "hi": np.exp(lr + 1.96 * se), "rate_in": z1 / n1, "rate_near": z0 / n0}
    return out


# ---------- B. what precedes quitting ----------
def quitting(con, seed=0):
    d = con.execute(f"""SELECT user_id, row_number() OVER (PARTITION BY user_id ORDER BY rid) n, pos, date_diff('day', DATE '2020-02-01', time::DATE) AS dy,
          CASE WHEN f_success = 1 THEN 0 ELSE try_no END fails, (f_success = 0 AND f_reststep > 0)::INT gave_up,
          (f_success = 1 AND f_reststep <= {CLOSE_WIN})::INT close_win, f_help help, f_duration dur, (is_last AND quit_seen = 1)::INT quit
        FROM a JOIN players USING (user_id)""").df()
    d = d[d.dy < d.dy.max()].reset_index(drop=True)
    y = d.quit.values.astype(float)
    base = [np.ones(len(d))] + [(np.searchsorted(TENURE, d.n.values, "left") == k) * 1.0 for k in range(1, 7)] + [(d.dy == v).values * 1.0 for v in (1, 2)]
    base += [((d.pos - 1) // 10 == k).values * 1.0 for k in range(1, 10)] + [(d.pos > 100).values * 1.0]
    add = {"losing streak": [d.fails.between(1, 2).values * 1., d.fails.between(3, 5).values * 1., d.fails.between(6, 10).values * 1., (d.fails > 10).values * 1.],
           "gave up mid-level": [d.gave_up.values * 1.], "close win": [d.close_win.values * 1.], "help": [d.help.values * 1.]}
    fold = np.random.default_rng(seed).integers(0, 5, d.user_id.max() + 1)[d.user_id.values]
    uid = np.unique(d.user_id.values, return_inverse=True)[1]
    def loss(fit):
        l = np.empty(len(y))
        for k in range(5):
            p = np.clip(fit(fold != k, fold == k), 1e-9, 1 - 1e-9); t = fold == k
            l[t] = -(y[t] * np.log(p) + (1 - y[t]) * np.log(1 - p))
        return np.bincount(uid, l)
    def lin(cols):
        x = np.column_stack(cols)
        return loss(lambda tr, te: 1 / (1 + np.exp(-x[te] @ logit(x[tr], y[tr])[0])))
    raw = d[["n", "pos", "dy", "fails", "gave_up", "close_win", "help", "dur"]].values
    def gb(tr, te):
        # quits are 0.2% of attempts: keep all of them and 5% of the rest, then undo the sampling on the odds scale
        rng = np.random.default_rng(1); s = tr & ((y == 1) | (rng.random(len(y)) < 0.05))
        p = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=150, min_samples_leaf=200, random_state=0).fit(raw[s], y[s]).predict_proba(raw[te])[:, 1]
        o = p / (1 - p) * 0.05
        return o / (1 + o)
    res, cur, cols = {}, lin(base), list(base)
    full = None
    def gain(old, new):
        g = old - new; se = g.std() / np.sqrt(len(g)) * len(g)
        return {"log_lik_gain": g.sum(), "lo": g.sum() - 1.96 * se, "hi": g.sum() + 1.96 * se, "works": bool(g.sum() - 1.96 * se > 0)}
    for k, c in add.items():
        new = lin(cols + c); res[k] = gain(cur, new)
        if res[k]["works"]: cols, cur = cols + c, new
    res["boosted trees (vs best above)"] = gain(cur, loss(gb))
    return res


# ---------- C. player types ----------
FEATS = "pass_rate late_pass worst_streak gave_up help duration breaks pace steps_left".split()

def first30(con):
    f = con.execute("""WITH t AS (SELECT *, row_number() OVER (PARTITION BY user_id ORDER BY rid) i FROM a)
        SELECT user_id, avg(f_success) pass_rate, avg(CASE WHEN i > 20 THEN f_success END) late_pass, max(CASE WHEN f_success = 0 THEN try_no ELSE 0 END) worst_streak,
          avg((f_success = 0 AND f_reststep > 0)::INT) gave_up, avg(f_help) help, avg(f_duration) duration, sum((continued = 0)::INT) breaks,
          ln(1 + date_diff('minute', min(time), max(time))) pace, avg(CASE WHEN f_success = 1 THEN f_reststep END) steps_left,
          """ + ", ".join(f"avg(CASE WHEN i > {5*b} AND i <= {5*b+5} THEN f_success END) b{b}" for b in range(6)) + """
        FROM t WHERE i <= 30 GROUP BY 1 HAVING count(*) = 30 ORDER BY 1""").df().fillna(0)
    return f.merge(con.execute("SELECT user_id, label FROM players").df(), on="user_id")

def fcm(x, k, seed, m=1.5, iters=60):
    c = x[np.random.default_rng(seed).choice(len(x), k, False)]
    for _ in range(iters):
        d = ((x[:, None] - c) ** 2).sum(2) + 1e-9
        u = d ** (-1 / (m - 1)); u /= u.sum(1, keepdims=True)
        w = u ** m; c = (w.T @ x) / w.sum(0)[:, None]
    return u.argmax(1)

def consensus(x, k, seed, b=50, frac=0.8):
    """Monti et al.: cluster many random 80% subsets, count how often each pair lands together, cluster that matrix."""
    rng, n = np.random.default_rng(seed), len(x)
    together, both = np.zeros((n, n), np.float32), np.zeros((n, n), np.float32)
    for i in range(b):
        s = rng.choice(n, int(frac * n), False); lab = KMeans(k, n_init=3, random_state=i).fit_predict(x[s])
        o = np.zeros((n, k), np.float32); o[s, lab] = 1
        z = o.sum(1); together += o @ o.T; both += np.outer(z, z)
    m = np.where(both > 0, together / np.maximum(both, 1), 0); np.fill_diagonal(m, 1)
    off = m[np.triu_indices(n, 1)]
    return fcluster(linkage(1 - off, "average"), k, "maxclust"), float(((off > 0.1) & (off < 0.9)).mean())

def clusters(con, n=900, reps=12, seed=0):
    f = first30(con); rng = np.random.default_rng(seed)
    x = StandardScaler().fit_transform(f[FEATS]); s = f[[f"b{i}" for i in range(6)]].values
    null = rng.multivariate_normal(np.zeros(x.shape[1]), np.corrcoef(x.T), len(x))
    ns = np.clip(rng.multivariate_normal(s.mean(0), np.cov(s.T), len(s)), 0, 1).round(1)
    algo = {"k-means": lambda x, s, k, i: KMeans(k, n_init=5, random_state=i).fit_predict(x),
            "Gaussian mixture": lambda x, s, k, i: GaussianMixture(k, covariance_type="full", n_init=2, random_state=i, reg_covar=1e-3).fit_predict(x),
            "fuzzy c-means": lambda x, s, k, i: fcm(x, k, i), "Ward": lambda x, s, k, i: fcluster(linkage(x, "ward"), k, "maxclust"),
            "DTW + Ward": lambda x, s, k, i: fcluster(linkage(squareform(_z(dtw_matrix(s)), checks=False), "ward"), k, "maxclust"),
            "consensus clustering": lambda x, s, k, i: consensus(x, k, i, b=25)[0]}
    def stability(fn, x, s, k):
        r = []
        for i in range(reps):
            g = np.random.default_rng(100 + i); idx = g.choice(len(x), n, False)
            a, b = np.sort(idx[: int(.75 * n)]), np.sort(idx[n - int(.75 * n):])     # two subsets sharing half the players
            la, lb = fn(x[a], s[a], k, i), fn(x[b], s[b], k, i + 50); _, ia, ib = np.intersect1d(a, b, return_indices=True)
            r.append(adjusted_rand_score(la[ia], lb[ib]))
        return np.array(r)
    y, base = f.label.values, StandardScaler().fit_transform(np.c_[f.pass_rate, f.pass_rate ** 2, f.pace, f.pace ** 2])
    out = {"n_players": len(f)}
    big = rng.choice(len(x), 3000, False)
    for m, fn in algo.items():
        best = None
        for k in (2, 3, 4, 5):
            r, r0 = stability(fn, x, s, k), stability(fn, null, ns, k)
            row = {"k": k, "stability": r.mean(), "on_shapeless": r0.mean(), "p_vs_shapeless": stats.mannwhitneyu(r, r0, alternative="greater").pvalue}
            row["works"] = bool(r.mean() >= .75 and row["p_vs_shapeless"] < .05)
            if best is None or (row["works"], row["stability"]) > (best["works"], best["stability"]): best = row
            out.setdefault(m, {"all": []})["all"].append(row)
        c = fn(x[big], s[big], best["k"], 0); c = np.unique(c, return_inverse=True)[1]
        d = np.eye(c.max() + 1)[c][:, 1:]; o = np.ones((len(big), 1)); b0, b1 = np.c_[o, base[big]], np.c_[o, base[big], d]
        ll = lambda X: (lambda p: (y[big] * np.log(p) + (1 - y[big]) * np.log(1 - p)).sum())(1 / (1 + np.exp(-X @ logit(X, y[big].astype(float))[0])))
        best["loss_link_p"] = stats.chi2.sf(2 * (ll(b1) - ll(b0)), d.shape[1])
        best["sizes"] = np.bincount(c).tolist(); best["lost_rates"] = [y[big][c == j].mean() for j in range(c.max() + 1)]
        best["centres"] = [dict(zip(FEATS, f[FEATS].values[big][c == j].mean(0))) for j in range(c.max() + 1)]
        out[m]["best"] = best
    return out

def _z(d): np.fill_diagonal(d, 0); return d


# ---------- D. who will leave ----------
def full_log(con):
    return con.execute(f"""WITH t AS (SELECT o.*, coalesce(pos, 0) pos, lag(time) OVER (PARTITION BY user_id ORDER BY rid) pt, (SELECT max(time) FROM o) tm
            FROM o LEFT JOIN path USING (level_id))
        SELECT user_id, count(*) n, ln(count(*)) ln_n, avg(f_success) pass_rate, avg(f_help) help, avg(f_duration) dur, max(pos) max_pos,
          avg(CASE WHEN f_success = 1 THEN f_reststep END) steps, avg((f_success = 0 AND f_reststep > 0)::INT) gave_up, count(DISTINCT time::DATE) AS n_days,
          sum((time::DATE = DATE '2020-02-01')::INT) d1, sum((time::DATE = DATE '2020-02-02')::INT) d2, sum((time::DATE = DATE '2020-02-03')::INT) d3,
          sum((time::DATE = DATE '2020-02-04')::INT) d4, date_diff('minute', max(time), any_value(tm)) / 60.0 silent_h,
          sum((pt IS NULL OR date_diff('minute', pt, time) > 30)::INT) sessions, avg((pos = 0)::INT) side_share, arg_max(f_success, rid) last_ok,
          sum(f_duration) / 60 AS play_min FROM t GROUP BY 1""").df().fillna(0).set_index("user_id")

def zoo():
    S = StandardScaler
    base = {"logistic": make_pipeline(S(), LogisticRegression(max_iter=2000)),
            "elastic net": make_pipeline(S(), LogisticRegression(solver="saga", l1_ratio=.5, C=.1, max_iter=3000)),
            "splines": make_pipeline(S(), SplineTransformer(5, knots="quantile"), LogisticRegression(C=.1, max_iter=3000)),
            "naive Bayes": make_pipeline(S(), GaussianNB()), "nearest neighbours": make_pipeline(S(), KNeighborsClassifier(100)),
            "random forest": RandomForestClassifier(300, min_samples_leaf=15, n_jobs=-1, random_state=0),
            "extra trees": ExtraTreesClassifier(300, min_samples_leaf=15, n_jobs=-1, random_state=0),
            "boosting": HistGradientBoostingClassifier(max_depth=3, learning_rate=.05, max_iter=150, random_state=0),
            "neural net": make_pipeline(S(), MLPClassifier((32,), alpha=1, early_stopping=True, random_state=0))}
    base["stack"] = StackingClassifier([(k, base[k]) for k in ("splines", "random forest", "boosting")], LogisticRegression(), cv=5)
    return base

def leavers(con):
    tr, dv = (con.execute(f"SELECT user_id, label FROM {t}").df().set_index("user_id").label for t in ("train", "dev"))
    out, cv = {}, StratifiedKFold(5, shuffle=True, random_state=0)
    for name, f in (("after 30 attempts", first30(con).set_index("user_id")[FEATS]), ("after the four days", full_log(con))):
        i, j = f.index.intersection(tr.index), f.index.intersection(dv.index)
        scores = {k: cross_val_score(m, f.loc[i], tr[i], cv=cv, scoring="roc_auc") for k, m in zoo().items()}
        win = max(scores, key=lambda k: scores[k].mean())
        p = zoo()[win].fit(f.loc[i], tr[i]).predict_proba(f.loc[j])[:, 1]; y = dv[j].values
        rng = np.random.default_rng(0); bs = [roc_auc_score(y[b], p[b]) for b in (rng.integers(0, len(y), len(y)) for _ in range(1000))]
        q = pd.qcut(p, 10, labels=False)
        out[name] = {"cv_auc": {k: [v.mean(), v.std()] for k, v in scores.items()}, "winner": win, "n_dev": len(y), "dev_auc": roc_auc_score(y, p),
                     "lo": np.quantile(bs, .025), "hi": np.quantile(bs, .975), "calibration": [[p[q == k].mean(), y[q == k].mean()] for k in range(10)],
                     "variance_explained": np.corrcoef(p, y)[0, 1] ** 2}
    return out


# ---------- E. help ----------
def help_effect(con):
    d = con.execute("""WITH t AS (SELECT *, row_number() OVER w n, avg(f_success) OVER w pr, coalesce(avg(f_help) OVER (PARTITION BY user_id ORDER BY rid ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0) ph,
              avg((f_success = 0 AND f_reststep > 0)::INT) OVER w gu FROM a WINDOW w AS (PARTITION BY user_id ORDER BY rid)),
        e AS (SELECT *, row_number() OVER (PARTITION BY user_id ORDER BY rid) r FROM t WHERE try_no = 4)
        SELECT f_help t, label y, ln(n) n, pos, pr, ph, gu, date_diff('day', DATE '2020-02-01', time::DATE) dy2 FROM e JOIN players USING (user_id) WHERE r = 1""".replace(" dy2", " AS dy2")).df()
    t, y = d.t.values, d.y.values; x = StandardScaler().fit_transform(np.c_[d[["n", "pos", "pr", "ph", "gu", "dy2"]], d.n ** 2, d.pos ** 2])
    kf = StratifiedKFold(5, shuffle=True, random_state=0)
    e = np.clip(cross_val_predict(LogisticRegression(max_iter=2000), x, t, cv=kf, method="predict_proba")[:, 1], .01, .99)
    m1, m0 = np.empty(len(y)), np.empty(len(y))
    for a, b in kf.split(x, t):
        for v, m in ((1, m1), (0, m0)): m[b] = LogisticRegression(max_iter=2000).fit(x[a][t[a] == v], y[a][t[a] == v]).predict_proba(x[b])[:, 1]
    def est(psi): return {"diff": psi.mean(), "lo": psi.mean() - 1.96 * psi.std() / np.sqrt(len(psi)), "hi": psi.mean() + 1.96 * psi.std() / np.sqrt(len(psi)), "p": 2 * stats.norm.sf(abs(psi.mean()) / (psi.std() / np.sqrt(len(psi))))}
    se = np.sqrt(y[t == 1].var() / t.sum() + y[t == 0].var() / (1 - t).sum()); raw = y[t == 1].mean() - y[t == 0].mean()
    out = {"players": len(d), "helped": int(t.sum()), "lost_without_help": y[t == 0].mean(), "raw": {"diff": raw, "lo": raw - 1.96 * se, "hi": raw + 1.96 * se},
           "regression": {"diff": (m1 - m0).mean()}, "inverse weighting": est(t * y / e / np.mean(t / e) - (1 - t) * y / (1 - e) / np.mean((1 - t) / (1 - e))),
           "doubly robust": est(m1 - m0 + t * (y - m1) / e - (1 - t) * (y - m0) / (1 - e))}
    r = (y[t == 0].mean() + out["doubly robust"]["diff"]) / y[t == 0].mean(); r = max(r, 1 / r)
    out["e_value"] = r + np.sqrt(r * (r - 1))
    return out


PARTS = {"levels": levels, "quitting": quitting, "help": help_effect, "leavers": leavers, "clusters": clusters}

if __name__ == "__main__":
    # python compare.py DATA_DIR OUT_DIR part ...   (parts can run side by side)
    # python compare.py DATA_DIR OUT_DIR            (all parts, then the joint p-value adjustment)
    data, dest, parts = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
    if parts != ["adjust"]:
        con = load(data)
        for name in parts or PARTS:
            (dest / f"compare_{name}.json").write_text(json.dumps(PARTS[name](con), indent=1, default=float)); print(name, "done", flush=True)
    if not parts or parts == ["adjust"]:
        c, h = (json.loads((dest / f"compare_{k}.json").read_text()) for k in ("clusters", "help"))
        ps = {f"cluster/{k}": v["best"]["loss_link_p"] for k, v in c.items() if isinstance(v, dict)} | {"help/doubly robust": h["doubly robust"]["p"]}
        (dest / "compare_adjusted.json").write_text(json.dumps(dict(zip(ps, stats.false_discovery_control(list(ps.values())))), indent=1))

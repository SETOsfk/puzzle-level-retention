"""Second layer: which levels really lose players, once censoring, small samples and difficulty are accounted for?
Usage: python depth.py DATA_DIR depth.json"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform
from scipy.special import betaln
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score
from analyze import load

MIN_AT_RISK = 200
BLOCK, N_BLOCKS = 10, 6      # a trajectory is the pass rate in 6 blocks of 10 attempts
MAX_CLUSTER = 3000           # DTW compares every pair of players


def hazards(entry, exit_, event):
    """Discrete-time life table over levels. Players not seen to quit are right-censored at their last level."""
    lv = np.arange(entry.min(), exit_.max() + 1)
    risk = np.array([((entry <= l) & (exit_ >= l)).sum() for l in lv])
    quit_ = np.array([((exit_ == l) & event).sum() for l in lv])
    h = quit_ / np.maximum(risk, 1)
    return lv, risk, quit_, h, np.cumprod(1 - h)


def shrink(quit_, risk):
    """Empirical Bayes (beta-binomial): levels seen by few players are pulled towards the game's average."""
    def nll(p):
        a, b = np.exp(p)
        return -(betaln(a + quit_, b + risk - quit_) - betaln(a, b)).sum()
    m = quit_.sum() / risk.sum()
    a, b = np.exp(minimize(nll, np.log([m * 50, (1 - m) * 50]), method="Nelder-Mead").x)
    post = stats.beta(a + quit_, b + risk - quit_)
    return {"mean": post.mean(), "lo": post.ppf(0.025), "hi": post.ppf(0.975), "p_above_avg": post.sf(a / (a + b)), "average": a / (a + b)}


def step_change(quit_, risk, n_perm=2000, seed=0):
    """Most likely level where the quit rate shifts. The p-value shuffles levels, so ordinary level-to-level noise is allowed for."""
    def scan(q, r, edge=5):
        Q, R = np.cumsum(q)[:-1], np.cumsum(r)[:-1]
        full = lambda k, n: k * np.log(np.clip(k / n, 1e-12, 1)) + (n - k) * np.log(np.clip(1 - k / n, 1e-12, 1))
        g = 2 * (full(Q, R) + full(q.sum() - Q, r.sum() - R) - full(q.sum(), r.sum()))
        g[:edge - 1] = g[len(g) - edge + 1:] = -1
        return g
    g, rng = scan(quit_, risk), np.random.default_rng(seed)
    null = [scan(quit_[i], risk[i]).max() for i in (rng.permutation(len(risk)) for _ in range(n_perm))]
    k = int(g.argmax()) + 1
    return {"index": k, "before": quit_[:k].sum() / risk[:k].sum(), "after": quit_[k:].sum() / risk[k:].sum(),
            "p": (1 + sum(n >= g.max() for n in null)) / (1 + n_perm)}


def unusual_levels(h, risk, difficulty):
    """Levels that lose more players than their difficulty explains: robust z of the residual around a weighted line."""
    x, y = difficulty, np.log((h * risk + 0.5) / (risk - h * risk + 0.5))
    b = np.polyfit(x, y, 1, w=np.sqrt(np.maximum(h * risk, 0.5)))
    r = (y - np.polyval(b, x)) / np.sqrt(1 / (h * risk + 0.5) + 1 / (risk - h * risk + 0.5))
    return (r - np.median(r)) / (1.4826 * np.median(np.abs(r - np.median(r))))


def dtw_matrix(s, chunk=200):
    n, m = s.shape
    out = np.empty((n, n), np.float32)
    for i in range(0, n, chunk):
        a = s[i:i + chunk]
        d = np.full((m + 1, m + 1, len(a), n), np.inf, np.float32); d[0, 0] = 0
        for p in range(m):
            for q in range(m):
                d[p + 1, q + 1] = np.abs(a[:, p, None] - s[None, :, q]) + np.minimum(np.minimum(d[p, q + 1], d[p + 1, q]), d[p, q])
        out[i:i + chunk] = d[m, m]
    return (out + out.T) / 2


def trajectories(con, seed=0):
    """Groups players by how their play changes over time (DTW distance, Ward linkage)."""
    df = con.execute(f"""WITH t AS (SELECT user_id, f_success, row_number() OVER (PARTITION BY user_id ORDER BY rid) - 1 AS i FROM a)
        SELECT user_id, i // {BLOCK} AS block, avg(f_success) rate FROM t WHERE i < {BLOCK * N_BLOCKS} GROUP BY ALL""").df()
    s = df.pivot(index="user_id", columns="block", values="rate").dropna()
    n_att = con.execute("SELECT user_id, count(*) n FROM a GROUP BY 1").df().set_index("user_id").n
    lab = con.execute("SELECT user_id, label FROM players").df().set_index("user_id").label
    s = s[(n_att.reindex(s.index) >= BLOCK * N_BLOCKS) & s.index.isin(lab.index)]
    if len(s) > MAX_CLUSTER:
        s = s.sample(MAX_CLUSTER, random_state=seed)
    y, x = lab.reindex(s.index).values, s.values
    d = dtw_matrix(x); np.fill_diagonal(d, 0)
    z = linkage(squareform(d, checks=False), "ward")
    sil = {k: float(silhouette_score(d, fcluster(z, k, "maxclust"), metric="precomputed")) for k in range(2, 7)}
    k = max(sil, key=sil.get)
    c = fcluster(z, k, "maxclust")
    # does the shape of the trajectory say anything beyond the player's average pass rate?
    base = np.c_[x.mean(1), x.mean(1) ** 2]
    slope = x @ (np.arange(N_BLOCKS) - (N_BLOCKS - 1) / 2)
    ll = lambda f: -len(y) * _logloss(f, y)
    lr = 2 * (ll(np.c_[base, slope]) - ll(base))
    return {"n": len(s), "silhouette": sil, "k": k, "clusters": [{"size": int((c == j).sum()), "lost_rate": y[c == j].mean(),
            "path": x[c == j].mean(0).tolist()} for j in range(1, k + 1)],
            "cluster_vs_lost_p": stats.chi2_contingency(np.array([[(y[c == j] == v).sum() for v in (0, 1)] for j in range(1, k + 1)])).pvalue,
            "shape_beyond_average_p": stats.chi2.sf(lr, 1)}


def _logloss(x, y):
    x = (x - x.mean(0)) / x.std(0)
    p = LogisticRegression(C=1e6, max_iter=1000).fit(x, y).predict_proba(x)[:, 1]
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def run(data):
    con = load(data)
    p = con.execute("""SELECT user_id, min(pos) entry, max(pos) exit_, any_value(quit_seen) lost
        FROM a JOIN players USING (user_id) GROUP BY 1""").df()
    lv, risk, quit_, h, surv = hazards(p.entry.values, p.exit_.values, p.lost.values == 1)
    keep = risk >= MIN_AT_RISK
    lv, risk, quit_, h, surv = (v[keep] for v in (lv, risk, quit_, h, surv))
    f = con.execute("""SELECT pos, any_value(level_id) level_id, avg(1 - f_success) fail_rate, avg(f_help) help, avg(f_duration) dur, count(*) / count(DISTINCT user_id) tries
        FROM a GROUP BY 1""").df().set_index("pos").reindex(lv)
    ids = f.pop("level_id").values
    eb, z = shrink(quit_, risk), unusual_levels(h, risk, f.fail_rate.values)
    iso = IsolationForest(n_estimators=300, random_state=0).fit(f.values).score_samples(f.values)
    ch = step_change(quit_, risk); ch["pos"] = int(lv[ch.pop("index")])
    levels = [{"pos": int(l), "level_id": int(i_d), "at_risk": int(r), "quit": int(q), "hazard": a, "still_playing": s, "eb_mean": m, "eb_lo": lo, "eb_hi": hi,
               "p_above_avg": pa, "fail_rate": fr, "robust_z": rz, "isolation": i} for l, i_d, r, q, a, s, m, lo, hi, pa, fr, rz, i in
              zip(lv, ids, risk, quit_, h, surv, eb["mean"], eb["lo"], eb["hi"], eb["p_above_avg"], f.fail_rate, z, iso)]
    # the same life table with raw level ids, kept to show the artefact that the rebuilt path removes
    i = con.execute("""SELECT min(level_id) entry, max(level_id) exit_, any_value(quit_seen) lost FROM o JOIN players USING (user_id) GROUP BY user_id""").df()
    by_id = [{"id": int(l), "hazard": x} for l, x in zip(*[hazards(i.entry.values, i.exit_.values, i.lost.values == 1)[j] for j in (0, 3)]) if l <= 200]
    return {"by_id": by_id, "players": len(p), "average_hazard": eb["average"], "step_change": ch, "levels": levels, "trajectories": trajectories(con)}


if __name__ == "__main__":
    out = run(sys.argv[1])
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k not in ("levels", "by_id")}, indent=1, default=float))
    for r in sorted(out["levels"], key=lambda r: -r["eb_lo"])[:12]:
        print({k: round(v, 4) for k, v in r.items()})

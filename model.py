"""Third layer: do losing streaks drive players away, whom can we spot early, and how big must the test be?
Usage: python model.py DATA_DIR model.json"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from analyze import CLOSE_WIN, load, players_per_arm
from depth import hazards

LANDMARK = 30          # players are judged on their first 30 attempts only
TENURE = [10, 25, 50, 100, 200, 400]


def logit(x, y, iters=30):
    """Plain maximum-likelihood logistic regression; returns estimates and standard errors."""
    b = np.zeros(x.shape[1]); b[0] = np.log(y.mean() / (1 - y.mean()))
    for _ in range(iters):
        p = 1 / (1 + np.exp(-x @ b))
        h = (x * (p * (1 - p))[:, None]).T @ x
        step = np.linalg.solve(h, x.T @ (y - p)); b += step
        if np.abs(step).max() < 1e-9: break
    return b, np.sqrt(np.diag(np.linalg.inv(h)))


def quit_model(con):
    """Every attempt is a chance to quit. Comparing players at the same number of attempts removes the trap in the raw table:
    a player must stay for a long time to be able to collect a long losing streak."""
    d = con.execute(f"""SELECT row_number() OVER (PARTITION BY user_id ORDER BY rid) n, pos, date_diff('day', DATE '2020-02-01', time::DATE) AS dy,
          CASE WHEN f_success = 1 THEN 0 ELSE try_no END fails, (f_success = 0 AND f_reststep > 0)::INT gave_up,
          (f_success = 1 AND f_reststep <= {CLOSE_WIN})::INT close_win, f_help help, (is_last AND quit_seen = 1)::INT quit
        FROM a JOIN players USING (user_id)""").df()
    # nobody can be seen quitting in the last 24 hours, so those attempts carry no information
    d = d[d.dy < d.dy.max()]
    cols = {"1-2 fails in a row": d.fails.between(1, 2), "3-5": d.fails.between(3, 5), "6-10": d.fails.between(6, 10), "11+": d.fails > 10,
            "gave up mid-level": d.gave_up == 1, "close win": d.close_win == 1, "used help": d.help == 1}
    x = [np.ones(len(d))] + [v.values.astype(float) for v in cols.values()]
    x += [(np.searchsorted(TENURE, d.n.values, "left") == k).astype(float) for k in range(1, len(TENURE) + 1)]
    x += [(d.dy == v).values.astype(float) for v in sorted(d.dy.unique())[1:]]
    x += [((d.pos - 1) // 10 == k).values.astype(float) for k in range(1, 10)] + [(d.pos > 100).values.astype(float)]
    b, se = logit(np.column_stack(x), d.quit.values.astype(float))
    return {"attempts": len(d), "quits": int(d.quit.sum()),
            "odds_ratios": {k: {"or": np.exp(b[i]), "lo": np.exp(b[i] - 1.96 * se[i]), "hi": np.exp(b[i] + 1.96 * se[i])}
                            for i, k in enumerate(cols, 1)}}


def early_warning(con):
    f = con.execute(f"""WITH t AS (SELECT *, row_number() OVER (PARTITION BY user_id ORDER BY rid) i FROM a)
        SELECT user_id, count(*) n, avg(f_success) pass_rate, avg(CASE WHEN i > {LANDMARK - 10} THEN f_success END) late_pass,
          max(CASE WHEN f_success = 0 THEN try_no ELSE 0 END) worst_streak, avg((f_success = 0 AND f_reststep > 0)::INT) gave_up,
          avg(f_help) help, avg(f_duration) duration, max(pos) pos, sum((continued = 0)::INT) breaks,
          ln(1 + date_diff('minute', min(time), max(time))) pace, avg(CASE WHEN f_success = 1 THEN f_reststep END) steps_left
        FROM t WHERE i <= {LANDMARK} GROUP BY 1 HAVING count(*) = {LANDMARK}""").df().fillna(0).set_index("user_id")
    tr, dv = (con.execute(f"SELECT user_id, label FROM {t}").df().set_index("user_id").label for t in ("train", "dev"))
    cols = [c for c in f.columns if c != "n"]
    xt, xd = (f.loc[f.index.intersection(s.index), cols] for s in (tr, dv))
    yt, yd = tr.loc[xt.index].values, dv.loc[xd.index].values
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(xt, yt)
    gb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, random_state=0).fit(xt, yt)
    out, rng = {"train": len(yt), "dev": len(yd), "dev_lost_rate": yd.mean()}, np.random.default_rng(0)
    for k, m in (("logistic", lr), ("boosting", gb)):
        p = m.predict_proba(xd)[:, 1]
        bs = [roc_auc_score(yd[i], p[i]) for i in (rng.integers(0, len(yd), len(yd)) for _ in range(1000))]
        top = p >= np.quantile(p, 0.8)
        out[k] = {"auc": roc_auc_score(yd, p), "lo": np.quantile(bs, .025), "hi": np.quantile(bs, .975),
                  "lost_rate_top_fifth": yd[top].mean(), "variance_explained": np.corrcoef(p, yd)[0, 1] ** 2}
    out["coefficients"] = dict(zip(cols, lr[-1].coef_[0]))
    return out


def test_plan(con, first=14, last=20, width=7):
    """How much could smoothing levels first..last save? Compared with the quit rate of the levels on both sides."""
    p = con.execute("SELECT min(pos) entry, max(pos) exit_, any_value(quit_seen) q FROM a JOIN players USING (user_id) GROUP BY user_id").df()
    lv, risk, quit_, h, _ = hazards(p.entry.values, p.exit_.values, p.q.values == 1)
    near = ((lv >= first - width) & (lv < first)) | ((lv > last) & (lv <= last + width))
    zone = (lv >= first) & (lv <= last)
    side = quit_[near].sum() / risk[near].sum()
    extra = quit_[zone].sum() - side * risk[zone].sum()
    reach = int(risk[lv == first][0])
    lost = con.execute(f"SELECT avg(label) FROM players JOIN (SELECT user_id, max(pos) m FROM a GROUP BY 1) USING (user_id) WHERE m >= {first}").fetchone()[0]
    out = {"levels": [first, last], "reach": reach, "quits_in_zone": int(quit_[zone].sum()), "zone_rate": quit_[zone].sum() / risk[zone].sum(),
           "neighbour_rate": side, "extra_quits": extra, "best_case_drop": extra / reach, "lost_rate_of_reachers": lost}
    out["players_per_arm"] = {s: players_per_arm(lost, lost - v * extra / reach) for s, v in (("all of it", 1), ("half of it", .5))}
    # quitting inside the zone reacts to the change directly, so it needs far fewer players than next-week loss
    a, b = quit_[zone].sum() / reach, (quit_[zone].sum() - extra) / reach
    out["quit_in_zone"] = {"now": a, "at_neighbour_rate": b, "players_per_arm": {"all of it": players_per_arm(a, b), "half of it": players_per_arm(a, (a + b) / 2)}}
    out["kinds_of_quit"] = con.execute(f"""SELECT CASE WHEN pos BETWEEN {first} AND {last} THEN 'zone' ELSE 'neighbours' END part, sum(q * f_success) after_win,
          1000.0 * sum(q * f_success) / sum(f_success) per_1000_wins, sum(q * (1 - f_success)) after_fail, 1000.0 * sum(q * (1 - f_success)) / sum(1 - f_success) per_1000_fails
        FROM (SELECT *, (is_last AND quit_seen = 1)::INT q FROM a JOIN players USING (user_id)) WHERE pos BETWEEN {first - width} AND {last + width} GROUP BY 1""").df().to_dict("records")
    return out


if __name__ == "__main__":
    con = load(sys.argv[1])
    out = {"quit_model": quit_model(con), "early_warning": early_warning(con), "test_plan": test_plan(con)}
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))

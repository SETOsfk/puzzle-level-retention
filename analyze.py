"""Where do players of a step-limited puzzle game get stuck, and what should be tested?
Usage: python analyze.py DATA_DIR results.json   (DATA_DIR holds the five Kaggle CSV files)"""
import json, sys
from pathlib import Path
from statistics import NormalDist
import duckdb, numpy as np, pandas as pd

SESSION_GAP_MIN = 30   # a player who starts no attempt within 30 minutes has left the session
CLOSE_WIN = 0.10       # a win with at most 10% of the steps left
MIN_PLAYERS = 200      # levels reached by fewer labelled players are not ranked


def load(data):
    con = duckdb.connect()
    for t in ("level_seq", "level_meta", "train", "dev"):
        # exact duplicate rows (69,322 of 2.19 million) are logging noise; one player cannot end two attempts at once
        con.execute(f"CREATE TABLE {t} AS SELECT DISTINCT * FROM read_csv_auto('{Path(data) / (t + '.csv')}')")
    # label = did not log in on 7-13 Feb. The log ends on 4 Feb and 5-6 Feb are not in it, so a lost player who was still
    # playing on the last day may have quit on a level we never see. quit_seen keeps only the lost players already silent for 24 hours.
    con.execute("""CREATE TABLE players AS SELECT user_id, label,
          (label = 1 AND last_play <= (SELECT max(time) FROM level_seq) - to_hours(24))::INT quit_seen
        FROM (SELECT * FROM train UNION ALL SELECT * FROM dev) JOIN (SELECT user_id, max(time) last_play FROM level_seq GROUP BY 1) USING (user_id)""")
    con.execute("CREATE TABLE o AS SELECT *, row_number() OVER (ORDER BY user_id, time) rid FROM level_seq")
    con.register("path_df", main_path(con))
    con.execute("CREATE TABLE path AS SELECT * FROM path_df")
    # `time` is when the attempt ended (true for 99.97% of consecutive rows), so the pause runs until the next one's start.
    # Kept: main-path attempts up to the first pass of a level, except the last 30 minutes of the log, where we cannot see
    # whether the player went on. `pos` is the place on the path; is_last marks the player's last seen main-path attempt.
    con.execute("""
    CREATE TABLE a AS
    WITH g AS (SELECT *, date_diff('second', time, lead(time) OVER w) - lead(f_duration) OVER w AS gap_s
               FROM o WINDOW w AS (PARTITION BY user_id ORDER BY rid)),
    n AS (SELECT g.*, pos,
            coalesce(sum(f_success) OVER (PARTITION BY user_id, level_id ORDER BY rid
                     ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0) passed_before,
            row_number() OVER (PARTITION BY user_id, level_id ORDER BY rid) try_no,
            row_number() OVER (PARTITION BY user_id ORDER BY rid DESC) = 1 AS is_last
          FROM g JOIN path USING (level_id))
    SELECT *, coalesce(gap_s <= ?, false)::INT AS continued FROM n
    WHERE passed_before = 0 AND time <= (SELECT max(time) FROM level_seq) - to_minutes(30)""", [SESSION_GAP_MIN * 60])
    return con


def main_path(con, min_moves=30):
    """Level ids are NOT the order of play (116 sits between 60 and 61) and some ids belong to one-try side levels.
    The path is rebuilt from behaviour: start at level 1 and follow the move most players make after a pass."""
    m = con.execute("""SELECT level_id, nx, count(*) n FROM (SELECT level_id, f_success, lead(level_id) OVER (PARTITION BY user_id ORDER BY rid) nx FROM o)
        WHERE f_success = 1 AND nx IS NOT NULL AND nx <> level_id GROUP BY ALL HAVING count(*) >= ? ORDER BY level_id, n DESC, nx""", [min_moves]).df()
    nxt, path = m.drop_duplicates("level_id").set_index("level_id").nx.to_dict(), [1]
    while nxt.get(path[-1]) is not None and nxt[path[-1]] not in path:
        path.append(int(nxt[path[-1]]))
    return pd.DataFrame({"level_id": path, "pos": range(1, len(path) + 1)})


def fe_ols(y, x, groups, cluster, iters=50):
    """Slope of y on x after removing group averages (e.g. level and player); player-clustered 95% CI."""
    y, x = y.astype(float).copy(), x.astype(float).copy()
    gs = [np.unique(g, return_inverse=True)[1] for g in groups]
    for _ in range(iters if len(gs) > 1 else 1):
        for g in gs:
            n = np.bincount(g)
            y -= (np.bincount(g, y) / n)[g]
            x -= (np.bincount(g, x) / n)[g]
    b = (x @ y) / (x @ x)
    c = np.unique(cluster, return_inverse=True)[1]
    se = np.sqrt((np.bincount(c, x * (y - b * x)) ** 2).sum()) / (x @ x)
    return {"diff": b, "lo": b - 1.96 * se, "hi": b + 1.96 * se, "n": len(y)}


def players_per_arm(p0, p1, alpha=0.05, power=0.8):
    z = NormalDist().inv_cdf
    return int(np.ceil((z(1 - alpha / 2) + z(power)) ** 2 * (p0 * (1 - p0) + p1 * (1 - p1)) / (p0 - p1) ** 2))


def rows(con, sql, args=()):
    r = con.execute(sql, list(args))
    cols = [d[0] for d in r.description]
    return [dict(zip(cols, v)) for v in r.fetchall()]


def run(data):
    con, out = load(data), {}
    out["overview"] = rows(con, """SELECT count(*) attempts, count(DISTINCT user_id) players, count(DISTINCT level_id) levels,
        avg(f_success) pass_rate, avg(f_help) help_rate, min(time)::VARCHAR first, max(time)::VARCHAR last,
        (SELECT count(*) FROM players) labelled, (SELECT avg(label) FROM players) lost_rate FROM level_seq""")[0]
    # stuck_lost: the player's last seen attempt was on this level, it was not passed, and the player had quit (quit_seen)
    out["levels"] = rows(con, """
    WITH ul AS (SELECT user_id, level_id, any_value(pos) pos, count(*) tries, max(f_success) passed, max(f_help) helped,
                  max(CASE WHEN try_no = 1 THEN f_success END) first_try, bool_or(is_last) ended_here FROM a GROUP BY ALL)
    SELECT level_id, min(pos) pos, count(*) reached, avg(first_try) first_try_pass, avg(tries) avg_tries, avg(helped) help_share,
      sum((quit_seen = 1 AND ended_here AND passed = 0)::INT) stuck_lost, avg((quit_seen = 1 AND ended_here AND passed = 0)::INT) stuck_lost_rate
    FROM ul JOIN players USING (user_id) GROUP BY level_id HAVING count(*) >= ? ORDER BY min(pos)""", [MIN_PLAYERS])
    out["after_fail"] = rows(con, """SELECT least(try_no, 10) fails_in_a_row, count(*) n, avg(continued) continued
        FROM a WHERE f_success = 0 GROUP BY 1 ORDER BY 1""")
    out["after_win"] = rows(con, "SELECT count(*) n, avg(continued) continued FROM a WHERE f_success = 1")[0]
    out["lost_by_streak"] = rows(con, """WITH s AS (SELECT user_id, max(CASE WHEN f_success = 0 THEN try_no ELSE 0 END) worst,
          count(*) tries FROM a GROUP BY 1)
        SELECT CASE WHEN worst <= 2 THEN '0-2' WHEN worst <= 5 THEN '3-5' WHEN worst <= 10 THEN '6-10' ELSE '11+' END worst_streak,
          count(*) players, avg(label) lost_rate, avg(tries) avg_attempts FROM s JOIN players USING (user_id) GROUP BY 1 ORDER BY min(worst)""")

    w = con.execute("SELECT user_id, level_id, continued, (f_reststep <= ?)::INT close FROM a WHERE f_success = 1", [CLOSE_WIN]).df()
    f = con.execute("SELECT user_id, level_id, continued, (try_no >= 5)::INT late, f_help FROM a WHERE f_success = 0").df()
    out["close_win"] = {"share": w.close.mean(),
        "raw": fe_ols(w.continued.values, w.close.values, [np.zeros(len(w))], w.user_id.values),
        "same_level": fe_ols(w.continued.values, w.close.values, [w.level_id.values], w.user_id.values),
        "same_level_and_player": fe_ols(w.continued.values, w.close.values, [w.level_id.values, w.user_id.values], w.user_id.values)}
    out["fifth_fail"] = {
        "raw": fe_ols(f.continued.values, f.late.values, [np.zeros(len(f))], f.user_id.values),
        # no player averages here: a player's last failure is always late and always "left", which would fake an effect
        "same_level": fe_ols(f.continued.values, f.late.values, [f.level_id.values], f.user_id.values)}
    p0 = out["overview"]["lost_rate"]
    out["ab_test"] = [{"lost_rate_drop_points": d, "players_per_arm": players_per_arm(p0, p0 - d / 100)} for d in (1, 2, 3, 5)]
    return out


if __name__ == "__main__":
    out = run(sys.argv[1])
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "levels"}, indent=1, default=float))
    print("levels ranked by players lost while stuck:")
    for r in sorted(out["levels"], key=lambda r: -r["stuck_lost_rate"])[:15]:
        print(r)

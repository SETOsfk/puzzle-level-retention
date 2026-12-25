"""Puts the measured results into the page: python page/build_page.py"""
import json
from pathlib import Path
here = Path(__file__).parent; r = lambda n: json.loads((here.parent / "results" / f"{n}.json").read_text())
d, m, lv, cl, q, le, h, base = r("depth"), r("model"), r("compare_levels"), r("compare_clusters"), r("compare_quitting"), r("compare_leavers"), r("compare_help"), r("results")
p = m["test_plan"]
fx, fp = (json.loads((here.parent / "floodit" / f"{n}.json").read_text()) for n in ("experiment", "players"))
g3 = [733, 249]  # the 3-step group, all four ad settings (floodit/groups.csv)
arms = [[3, g3[0], 100 * g3[1] / g3[0]]] + [[int(k), v["n"], v["rate"]] for k, v in fx["primary"]["steps"]["arms"].items()]
R = lambda x, n=4: round(float(x), n)
km = sorted(fp["clusters"]["methods"]["k-means"]["groups"], key=lambda g: g["games"])
data = {"gift": [[k, n, R(r, 1), R(1.96 * (r * (100 - r) / n) ** .5, 1)] for k, n, r in arms],
        "risk": [R(100 * v["actual"], 0) for v in fp["prediction"]["fifths"]],
        "types": [[R(100 * g["share"], 0), g["games"], R(g["minutes"], 0), R(100 * g["leave"], 0)] for g in km],
        "path": [[l["pos"], R(100 * l["eb_mean"], 3), R(100 * l["eb_lo"], 3), R(100 * l["eb_hi"], 3), l["at_risk"], l["quit"], R(l["fail_rate"], 3), l["level_id"], R(l["still_playing"], 3)] for l in d["levels"] if l["pos"] <= 150],
        "byId": [[x["id"], R(100 * x["hazard"], 3)] for x in d["by_id"]], "avg": R(100 * d["average_hazard"], 3),
        "plan": {"now": p["quit_in_zone"]["now"], "neighbour": p["quit_in_zone"]["at_neighbour_rate"], "lost": p["lost_rate_of_reachers"], "drop": p["best_case_drop"]},
        "streak": [[x["worst_streak"], R(100 * x["lost_rate"], 1), x["players"]] for x in base["lost_by_streak"]],
        "odds": [[k, *[R(v[c], 2) for c in ("or", "lo", "hi")]] for k, v in m["quit_model"]["odds_ratios"].items()],
        "levels": {k: [R(v["ratio"], 2), R(v["lo"], 2), R(v["hi"], 2)] for k, v in lv.items()},
        "quitting": {k: [R(v["log_lik_gain"], 1), R(v["lo"], 1), R(v["hi"], 1)] for k, v in q.items()},
        "clusters": {k: [v["best"]["k"], R(v["best"]["stability"], 2), R(v["best"]["on_shapeless"], 2), bool(v["best"]["works"]), R(v["best"]["loss_link_p"], 2)] for k, v in cl.items() if isinstance(v, dict)},
        "auc30": {k: R(v[0], 3) for k, v in le["after 30 attempts"]["cv_auc"].items()}, "auc4": {k: R(v[0], 3) for k, v in le["after the four days"]["cv_auc"].items()},
        "help": {k: [R(100 * h[k][c], 1) for c in ("diff", "lo", "hi") if c in h[k]] for k in ("raw", "regression", "inverse weighting", "doubly robust")}}
(here / "index.html").write_text((here / "page.template.html").read_text().replace("/*DATA*/null", json.dumps(data, separators=(",", ":"))))

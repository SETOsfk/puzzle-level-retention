"""Simulated game with known answers: level 7 is the wall, and close wins keep players in the session (+10 points)."""
import tempfile
from pathlib import Path
import numpy as np, pandas as pd
from analyze import run, players_per_arm

rng = np.random.default_rng(1)
seq, lab = [], []
for u in range(1, 3001):
    t, level, tries, lost = pd.Timestamp("2020-02-01") + pd.Timedelta(hours=rng.uniform(0, 48)), 1, 0, 0
    while level <= 15:
        ok = rng.random() < (0.15 if level == 7 else 0.6)
        rest = rng.uniform(0.001, 0.5) if ok else 0
        seq.append((u, level, int(ok), 60, rest, 0, t)); tries += 1
        stay = 0.75 + 0.10 * (ok and rest <= 0.10)
        t += pd.Timedelta(minutes=2 if rng.random() < stay else 120)
        if ok: level, tries = level + 1, 0
        elif level == 7 and rng.random() < 0.10: lost = 1; break
    lab.append((u, lost))
seq = pd.DataFrame(seq, columns="user_id level_id f_success f_duration f_reststep f_help time".split())
last = seq.groupby("user_id").time.max()
lab = pd.DataFrame(lab, columns=["user_id", "label"])
with tempfile.TemporaryDirectory() as d:
    seq.to_csv(Path(d) / "level_seq.csv", index=False, sep="\t")
    lab[:2500].to_csv(Path(d) / "train.csv", index=False, sep="\t"); lab[2500:].to_csv(Path(d) / "dev.csv", index=False, sep="\t")
    pd.DataFrame({"level_id": range(1, 16)}).to_csv(Path(d) / "level_meta.csv", index=False)
    r = run(d)
worst = max(r["levels"], key=lambda x: x["stuck_lost_rate"])
seen = last.reindex(lab.user_id).values <= seq.time.max() - pd.Timedelta(hours=24)
assert worst["level_id"] == 7 and worst["stuck_lost"] == (lab.label.values * seen).sum() > 50
l7 = seq[seq.level_id == 7].groupby("user_id").size()
assert abs(worst["avg_tries"] - l7.mean()) < 1e-9
for k in ("same_level", "same_level_and_player"):
    c = r["close_win"][k]; assert c["lo"] < 0.10 * 14 / 15 < c["hi"], c   # nothing follows the last of 15 levels
c = r["fifth_fail"]["same_level"]; assert c["lo"] < 0 < c["hi"], c
assert abs(players_per_arm(0.10, 0.12) - 3841) <= 5   # textbook value
print("ok", r["close_win"], r["fifth_fail"])

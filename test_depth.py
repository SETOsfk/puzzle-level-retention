"""Known answers: planted step, planted wall, censoring, and DTW against a plain loop."""
import numpy as np
from depth import dtw_matrix, hazards, shrink, step_change, unusual_levels
rng = np.random.default_rng(2)

lv, risk, q, h, s = hazards(np.array([1, 1, 1, 2]), np.array([1, 2, 3, 3]), np.array([True, False, True, True]))
assert risk.tolist() == [3, 3, 2] and q.tolist() == [1, 0, 2]          # the player who came back is censored, not a quit

n_lv = 80; true = np.where(np.arange(n_lv) < 30, 0.004, 0.012); true[50] = 0.06
entry, exit_, ev = np.ones(20000, int), np.zeros(20000, int), np.zeros(20000, bool)
for i in range(20000):
    die = rng.random(n_lv) < true
    first = np.argmax(die) + 1 if die.any() else n_lv + 1
    cens = rng.integers(20, n_lv + 1)
    exit_[i], ev[i] = (first, True) if first <= cens else (cens, False)
lv, risk, q, h, s = hazards(entry, exit_, ev)
eb = shrink(q, risk)
assert ((eb["lo"] <= true) & (true <= eb["hi"])).mean() > 0.85         # intervals recover the true quit rates
assert eb["lo"].argmax() == 50                                          # the wall is ranked first
c = step_change(q, risk, 500); assert 27 <= c["index"] <= 33 and c["p"] < 0.01, c
flat = rng.binomial(risk, 0.01); assert step_change(flat, risk, 500)["p"] > 0.01
z = unusual_levels(h, risk, np.linspace(0.3, 0.6, n_lv) + rng.normal(0, .02, n_lv)); assert z.argmax() == 50 and z[50] > 3.5

def slow(a, b):
    D = np.full((len(a) + 1, len(b) + 1), np.inf); D[0, 0] = 0
    for i in range(len(a)):
        for j in range(len(b)): D[i + 1, j + 1] = abs(a[i] - b[j]) + min(D[i, j + 1], D[i + 1, j], D[i, j])
    return D[-1, -1]
x = rng.random((30, 6)); d = dtw_matrix(x, 7)
assert np.allclose(d, [[slow(a, b) for b in x] for a in x], atol=1e-5)
print("ok", c)

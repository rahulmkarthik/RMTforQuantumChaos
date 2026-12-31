"""Run the check in docs/fresh_data_check.md: uv run python scripts/fresh_data_check.py"""

import numpy as np

from rmt_dqkr.pipeline import build_dataset
from rmt_dqkr.reference import check_against_random_matrices

N, KICKS, START, SEED = 501, 60, 5000.0, 1
ALPHAS = (1e-8, 1e-2, 5e-3, 2e-2, 3e-2)

df = build_dataset(n=N, n_kicks=KICKS, k=START, alphas=ALPHAS)
t = check_against_random_matrices(df, ALPHAS, N, KICKS, seed=SEED)
for s in ("r", "cos"):
    se = np.hypot(t[f"rotor_se_{s}"], t[f"rmt_se_{s}"])
    t[f"gap_{s}_in_se"] = (t[f"rotor_mean_{s}"] - t[f"rmt_mean_{s}"]) / se
print(t.to_markdown(index=False, floatfmt=".4f", disable_numparse=[0]))
main = t.iloc[:2][["gap_r_in_se", "gap_cos_in_se"]].abs()
print("PASS" if (main < 3).all().all() else "FAIL")
for j, alpha in enumerate(ALPHAS):
    r = df[f"R_{j}"].to_numpy().reshape(KICKS, N)
    c = np.cos(df[f"T_{j}"].to_numpy()).reshape(KICKS, N)
    lag = [np.corrcoef(m[:-1], m[1:])[0, 1] for m in (np.nanmean(r, 1), np.nanmean(c, 1))]
    print(f"alpha {alpha:.0e}: neighbouring-kick correlation r {lag[0]:+.2f}, cos {lag[1]:+.2f}")

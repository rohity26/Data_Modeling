"""V2 of fit_ndu_beta1_new_registry.py: same beta0+beta1*N_DU formula for
mem_bytes/mem_pct, but fit on TOPOLOGY-LEVEL MEANS (n=3, df=1) instead of
pooling all rows (which manufactures a fake huge sample size and collapses
the residual to near-zero). Also computes, for each held-out topology, the
95% OLS prediction-interval half-width when extrapolating the 3-topology fit
to that held-out topology's own N_DU -- a statistically principled margin of
error (not swept against any test F1), used as an additional floor field.
cpu's beta1 is left exactly as the original (row-pooled, joint with traffic
covariate) since cpu was never the problem feature here and a 3-point/
3-parameter joint fit would have zero degrees of freedom.
Writes ndu_beta1_per_split_new_registry_v2.json with the original beta0/
beta1 fields PLUS "mem_bytes_floor" (bytes) and "mem_pct_floor" (percent).
"""
import numpy as np
from scipy import stats
import json

CLEAR = "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline"
BASE_DIR = f"{CLEAR}/CU_1_4_7_10_STRESS"
N_DU_MAP = {"cu1_du2": 1, "cu3_du6du7du8du9": 4, "cu0_7du": 7, "cu0_10du": 10}
ALL_TOPOS = list(N_DU_MAP)

with open(f"{CLEAR}/ndu_beta1_per_split_new_registry.json") as f:
    ORIGINAL = json.load(f)


def impute(arr, idx, eps=1e-6):
    arr = arr.copy()
    for t in range(1, len(arr)):
        g = arr[t, idx] < eps
        arr[t, idx] = np.where(g, arr[t - 1, idx], arr[t, idx])
    return arr


means = {}
for topo, n_du in N_DU_MAP.items():
    z = dict(np.load(f"{BASE_DIR}/{topo}_stress3/train.npz"))
    cu_raw = z["cu"].astype(np.float32)
    means[topo] = {"n_du": n_du, "mem_bytes": cu_raw[:, 2].mean(), "mem_pct": cu_raw[:, 1].mean()}


def topo_level_fit_and_floor(train_topos, held_out, feat, alpha=0.05):
    ndu = np.array([means[t]["n_du"] for t in train_topos], dtype=float)
    val = np.array([means[t][feat] for t in train_topos], dtype=float)
    n = len(ndu)
    xbar = ndu.mean()
    X = np.column_stack([np.ones(n), ndu])
    coef, *_ = np.linalg.lstsq(X, val, rcond=None)
    fitted = X @ coef
    resid = val - fitted
    df = n - 2
    s = np.sqrt((resid ** 2).sum() / df) if df > 0 else 0.0
    Sxx = ((ndu - xbar) ** 2).sum()
    x0 = means[held_out]["n_du"]
    se_pred = s * np.sqrt(1 + 1 / n + (x0 - xbar) ** 2 / Sxx) if Sxx > 0 else 0.0
    t_mult = stats.t.ppf(1 - alpha / 2, df) if df > 0 else 0.0
    half_width = t_mult * se_pred
    return float(coef[1]), float(half_width)  # beta1 (topology-level), 95% prediction half-width


results = {}
for held_out in ALL_TOPOS:
    train_topos = [t for t in ALL_TOPOS if t != held_out]
    beta1_mb_topolevel, floor_mb = topo_level_fit_and_floor(train_topos, held_out, "mem_bytes")
    beta1_pct_topolevel, floor_pct = topo_level_fit_and_floor(train_topos, held_out, "mem_pct")

    entry = dict(ORIGINAL[held_out])  # keep cpu beta1 (and original mem_pct/mem_bytes beta1) unchanged
    entry["mem_bytes_floor"] = floor_mb          # bytes, 95% prediction-interval half-width
    entry["mem_pct_floor"] = floor_pct           # percent, same
    entry["mem_bytes_beta1_topolevel"] = beta1_mb_topolevel   # for reference/sanity check vs row-pooled
    entry["mem_pct_beta1_topolevel"] = beta1_pct_topolevel
    results[held_out] = entry
    print(f"{held_out}: mem_bytes_floor={floor_mb/1048576:.4f}MB  mem_pct_floor={floor_pct:.5f}%  "
          f"(row-pooled beta1 mem_bytes={ORIGINAL[held_out]['mem_bytes']:.4g} vs topo-level={beta1_mb_topolevel:.4g})")

out_path = f"{CLEAR}/ndu_beta1_per_split_new_registry_v2.json"
with open(out_path, "w") as f:
    json.dump(results, f, indent=1)
print(f"\nsaved -> {out_path}")

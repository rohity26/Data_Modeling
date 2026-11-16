"""V2 of fit_ndu_beta1.py for the ORIGINAL registry (cu1_du2=1DU,
cu0_du0du1=2DU, cu2_du3du4du5=3DU, cu3_du6du7du8du9=4DU): same beta0+beta1*
N_DU point estimates (unchanged, taken from ndu_beta1_per_split.json) but
adds a statistically-derived mem_bytes/mem_pct scaler floor, same method as
fit_ndu_beta1_new_registry_v2.py -- topology-level means (n=3, df=1), 95%
OLS prediction-interval half-width when extrapolating to the held-out
topology's own N_DU. Not swept against any test F1.
"""
import numpy as np
from scipy import stats
import json

CLEAR = "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline"
BASE_DIR = f"{CLEAR}/CU_DL_UDP_STRESS"
N_DU_MAP = {"cu1_du2": 1, "cu0_du0du1": 2, "cu2_du3du4du5": 3, "cu3_du6du7du8du9": 4}
ALL_TOPOS = list(N_DU_MAP)

with open(f"{CLEAR}/ndu_beta1_per_split.json") as f:
    ORIGINAL = json.load(f)

means = {}
for topo, n_du in N_DU_MAP.items():
    z = dict(np.load(f"{BASE_DIR}/{topo}_stress3/train.npz"))
    cu_raw = z["cu"].astype(np.float32)
    means[topo] = {"n_du": n_du, "mem_bytes": cu_raw[:, 2].mean(), "mem_pct": cu_raw[:, 1].mean()}


def topo_level_floor(train_topos, held_out, feat, alpha=0.05):
    ndu = np.array([means[t]["n_du"] for t in train_topos], dtype=float)
    val = np.array([means[t][feat] for t in train_topos], dtype=float)
    n = len(ndu); xbar = ndu.mean()
    X = np.column_stack([np.ones(n), ndu])
    coef, *_ = np.linalg.lstsq(X, val, rcond=None)
    resid = val - X @ coef
    df = n - 2
    s = np.sqrt((resid ** 2).sum() / df) if df > 0 else 0.0
    Sxx = ((ndu - xbar) ** 2).sum()
    x0 = means[held_out]["n_du"]
    se_pred = s * np.sqrt(1 + 1/n + (x0-xbar)**2/Sxx) if Sxx > 0 else 0.0
    t_mult = stats.t.ppf(1 - alpha/2, df) if df > 0 else 0.0
    return float(t_mult * se_pred)


results = {}
for held_out in ALL_TOPOS:
    train_topos = [t for t in ALL_TOPOS if t != held_out]
    floor_mb = topo_level_floor(train_topos, held_out, "mem_bytes")
    floor_pct = topo_level_floor(train_topos, held_out, "mem_pct")
    entry = dict(ORIGINAL[held_out])
    entry["mem_bytes_floor"] = floor_mb
    entry["mem_pct_floor"] = floor_pct
    results[held_out] = entry
    print(f"{held_out}: mem_bytes_floor={floor_mb/1048576:.4f}MB  mem_pct_floor={floor_pct:.5f}%")

out_path = f"{CLEAR}/ndu_beta1_per_split_v2.json"
with open(out_path, "w") as f:
    json.dump(results, f, indent=1)
print(f"\nsaved -> {out_path}")

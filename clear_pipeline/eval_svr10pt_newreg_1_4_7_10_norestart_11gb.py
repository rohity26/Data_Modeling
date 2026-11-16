"""SVR-adaptive-alpha (10-point / original grid, same method as
eval_svr_adaptive_alpha_full.py / eval_svr10pt_4cu_norestart_11gb.py)
evaluated on the FRESH, user-collected NEW-registry (1/4/7/10-DU) test CSV
sets (fixed ~11Gb background traffic, no-restart collection), one set per
topology:

    cu1_du2           (1 DU)  -> data_input/test_csv_1cu1du_norestart_11gb
    cu3_du6du7du8du9  (4 DU)  -> data_input/test_csv_1cu4du_norestart_11gb
    cu0_7du           (7 DU)  -> data_input/test_csv_1cu7du_norestart_11gb
    cu0_10du          (10 DU) -> data_input/test_csv_1cu10du_norestart_11gb

Each of the 4 new-registry checkpoints (model_1_4_7_10_normcorrected/
normfix_model_ckpt_test_<held_out>.pt) is evaluated ONLY on its own
held-out topology. These new CSV collections all come from a single
physical CU rig relabeled srscu0/srsdu0..N-1 regardless of which training
topology it stands in for (confirmed in
eval_loo_newreg_1_4_7_10_norestart_11gb.py), so the CSV-side cu_id/du_ids/
pci_ids are generic-by-N_DU, not the training topology's own registry
identifiers. CU-level only (same scope as eval_svr_adaptive_alpha_full.py).
Fixed eps uses NDT with z in [2.5, 20]; alpha is either fixed at 0.05
("fixed" column) or the SVR-adaptive live alpha_t ("adaptive" column, 10
hand-picked (shift, alpha) training pairs -- the original/uncorrected grid).
"""
import sys, json
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline")
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/src")

import numpy as np
import pandas as pd
import torch
from sklearn.svm import SVR

import build_dataset_1_4_7_10 as bd_new
from preprocess import fit_bundle, transform_stream
from model_calibrated import CalibratedTopoAR, feat_norm_calibrated
from scoring import lift_score
import ndt_threshold as ndt

CLEAR = "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline"
DATA_DIR = f"{CLEAR}/data_input"
TRAIN_BASE_DIR = f"{CLEAR}/CU_1_4_7_10_STRESS"
CKPT_DIR = f"{CLEAR}/model_1_4_7_10_normcorrected"
OUT_JSON = f"{CLEAR}/eval_svr10pt_newreg_1_4_7_10_norestart_11gb_results.json"

Z_VALUES = np.arange(2.5, 20.01, 0.5)
BASE_ALPHA = 0.05
# ORIGINAL (10-point) grid -- same as eval_svr_adaptive_alpha_full.py
ALPHA_CANDIDATES = np.arange(0.05, 0.65, 0.05)
SHIFT_GRID = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0]
N_REPEATS_PER_LEVEL = 1
BLOCK_LEN = 250
QUIET_LEN = 300
ROLL_WINDOW = 64

CU_FEAT_SLICE = [0, 1, 2, 5, 6]
CU_IRATE_IDX = [0, 3, 4]
DU_IRATE_IDX = [0, 3, 4, 5]
DU_FEAT_SLICE = [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20,
                 26, 27, 28, 29, 30, 31, 32, 33, 35]
WINDOW_LEN = 64; COLD_START_K = WINDOW_LEN; CAL_FRAC = 0.2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
STYPE_NUM = {"CPU": 1, "MEM": 2, "NET": 3}
STRESS_ORDER = ["CPU", "MEM", "NET"]

ALL_NEW_TOPOS = ["cu1_du2", "cu3_du6du7du8du9", "cu0_7du", "cu0_10du"]
NEW_CSV_DIR_PER_TOPO = {
    "cu1_du2":          f"{DATA_DIR}/test_csv_1cu1du_norestart_11gb",
    "cu3_du6du7du8du9": f"{DATA_DIR}/test_csv_1cu4du_norestart_11gb",
    "cu0_7du":          f"{DATA_DIR}/test_csv_1cu7du_norestart_11gb",
    "cu0_10du":         f"{DATA_DIR}/test_csv_1cu10du_norestart_11gb",
}
NEW_CSV_TOPO_CFG = {
    held_out: {
        "cu_id": "srscu0",
        "du_ids": [f"srsdu{i}" for i in range(len(bd_new.TOPOLOGY_REGISTRY[held_out]["du_ids"]))],
        "pci_ids": list(range(1, len(bd_new.TOPOLOGY_REGISTRY[held_out]["du_ids"]) + 1)),
    }
    for held_out in ALL_NEW_TOPOS
}
with open(f"{CLEAR}/ndu_beta1_per_split_new_registry.json") as f:
    BETA1_PER_SPLIT = json.load(f)

CKPTS = []
for held_out in ALL_NEW_TOPOS:
    CKPTS.append({
        "key": held_out,
        "ckpt": f"{CKPT_DIR}/normfix_model_ckpt_test_{held_out}.pt",
        "train_topos": [t for t in ALL_NEW_TOPOS if t != held_out],
        "beta1": BETA1_PER_SPLIT[held_out],
        "csv_dir": NEW_CSV_DIR_PER_TOPO[held_out],
    })


def impute(arr, idx, eps=1e-6):
    arr = arr.copy()
    for t in range(1, len(arr)):
        if arr.ndim == 2:
            g = arr[t, idx] < eps; arr[t, idx] = np.where(g, arr[t - 1, idx], arr[t, idx])
        else:
            g = arr[t, :, idx] < eps; arr[t, :, idx] = np.where(g, arr[t - 1, :, idx], arr[t, :, idx])
    return arr


def make_slice_features(beta1):
    def slice_features(cu_raw, du_raw):
        cu = cu_raw.astype(np.float32).copy(); du = du_raw.astype(np.float32).copy()
        N_DU = du.shape[1]
        cu[:, 5] = cu[:, 5] / N_DU; cu[:, 6] = cu[:, 6] / N_DU
        cu = cu[:, CU_FEAT_SLICE]; du = du[:, :, DU_FEAT_SLICE]
        cu = impute(cu, CU_IRATE_IDX); du = impute(du, DU_IRATE_IDX)
        cu[:, 0] -= beta1["cpu"] * (N_DU - 1); cu[:, 1] -= beta1["mem_pct"] * (N_DU - 1); cu[:, 2] -= beta1["mem_bytes"] * (N_DU - 1)
        tx, rx = cu[:, 3:4], cu[:, 4:5]
        cu = np.concatenate([cu, tx - rx, tx / (rx + 1e-6)], axis=1)
        dtx, drx = du[:, :, 4:5], du[:, :, 5:6]
        du = np.concatenate([du, dtx - drx, dtx / (drx + 1e-6)], axis=2)
        return cu, du
    return slice_features


def load_npz(slice_features, base_dir, topo):
    z = dict(np.load(f"{base_dir}/{topo}_stress3/train.npz"))
    cu, du = slice_features(z["cu"], z["du"])
    return cu, du, z["block_id"].astype(np.int64)


def phase_infer(model, cu_s, du_s):
    model.eval()
    cu_t = torch.tensor(cu_s).unsqueeze(0).to(DEVICE); du_t = torch.tensor(du_s).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        cu_hat, du_hat = model(cu_t, du_t)
    return (cu_hat[0, :-1] - cu_t[0, 1:]).pow(2).cpu().numpy()


def metrics(pred, lbl):
    tp = int(((pred == 1) & (lbl == 1)).sum()); fp = int(((pred == 1) & (lbl == 0)).sum()); fn = int(((pred == 0) & (lbl == 1)).sum())
    p = tp / (tp + fp + 1e-9); r = tp / (tp + fn + 1e-9)
    return {"tp": tp, "fp": fp, "fn": fn, "f1": 2 * p * r / (p + r + 1e-9)}


def ewma_smooth_variable(x, alpha_arr):
    x = np.asarray(x, dtype=np.float64); alpha_arr = np.asarray(alpha_arr, dtype=np.float64)
    out = np.empty_like(x); out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = alpha_arr[i] * x[i] + (1 - alpha_arr[i]) * out[i - 1]
    return out


def simulate_and_train_svr(cu_scores_pool, rng):
    mu_c, sigma_c = float(cu_scores_pool.mean()), float(cu_scores_pool.std())
    n_pool = len(cu_scores_pool)
    block_start, block_end = QUIET_LEN, QUIET_LEN + BLOCK_LEN
    eps_here = mu_c + 3.0 * sigma_c
    train_pairs = []

    for shift_sigma in SHIFT_GRID:
        for _rep in range(N_REPEATS_PER_LEVEL):
            i0 = rng.integers(0, max(1, n_pool - (2 * QUIET_LEN + BLOCK_LEN)))
            quiet_before = cu_scores_pool[i0:i0 + QUIET_LEN]
            block_src = cu_scores_pool[i0 + QUIET_LEN:i0 + QUIET_LEN + BLOCK_LEN]
            shifted_block = block_src + shift_sigma * sigma_c
            quiet_after = cu_scores_pool[i0 + QUIET_LEN + BLOCK_LEN:i0 + 2 * QUIET_LEN + BLOCK_LEN]
            synth = pd.Series(np.concatenate([quiet_before, shifted_block, quiet_after]))

            best_alpha, best_delay, best_fp = ALPHA_CANDIDATES[0], BLOCK_LEN, 10 ** 9
            for alpha in ALPHA_CANDIDATES:
                smoothed = synth.ewm(alpha=alpha, adjust=False).mean().values
                flagged = smoothed > eps_here
                fp_count = int(flagged[:block_start].sum() + flagged[block_end:].sum())
                in_block = flagged[block_start:block_end]
                delay = int(np.argmax(in_block)) if in_block.any() else BLOCK_LEN
                if fp_count < best_fp or (fp_count == best_fp and delay < best_delay):
                    best_fp, best_delay, best_alpha = fp_count, delay, alpha
            train_pairs.append((shift_sigma, best_alpha))

    shifts = np.array([p[0] for p in train_pairs]).reshape(-1, 1)
    alphas = np.array([p[1] for p in train_pairs])
    svr = SVR(kernel="rbf", C=10, epsilon=0.01)
    svr.fit(shifts, alphas)
    return svr, mu_c, sigma_c, train_pairs


all_results = {}
rng = np.random.default_rng(42)
for ck in CKPTS:
    ck_name = ck["key"]
    csv_dir = ck["csv_dir"]
    print(f"\n{'='*90}\n{ck_name}\ncsv_dir={csv_dir}\n{'='*90}")
    slice_features = make_slice_features(ck["beta1"])
    ckpt = torch.load(ck["ckpt"], map_location="cpu")
    raw_streams = [dict(zip(["cu", "du", "block_id"], load_npz(slice_features, TRAIN_BASE_DIR, t))) for t in ck["train_topos"]]
    bundle = fit_bundle(raw_streams, [], [], version="v0")
    model = CalibratedTopoAR(cu_dim=ckpt["cu_dim"], du_dim=ckpt["du_dim"], embed_dim=ckpt["embed_dim"]).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])

    pooled_cu = []
    for t, raw in zip(ck["train_topos"], raw_streams):
        cu_s, du_s, _, _ = transform_stream(bundle, raw["cu"], raw["du"], raw["block_id"])
        n_total = len(cu_s); n_fit = n_total - int(round(CAL_FRAC * n_total))
        cu_sq = phase_infer(model, cu_s[n_fit:], du_s[n_fit:])
        pooled_cu.append(cu_sq[COLD_START_K:])
    cu_sqerr_pool = np.concatenate(pooled_cu, axis=0)
    cu_fn_pool = feat_norm_calibrated(cu_sqerr_pool)
    cu_scores_pool = lift_score(cu_sqerr_pool, cu_fn_pool)

    i = 0; per_topo_eps = {}
    for t, cu_sq in zip(ck["train_topos"], pooled_cu):
        n = len(cu_sq)
        pick = ndt.select_threshold(ndt.ewma_smooth(cu_scores_pool[i:i + n], alpha=BASE_ALPHA), z_values=Z_VALUES)
        per_topo_eps[t] = pick["eps"]; i += n
    eps_fixed = float(np.mean(list(per_topo_eps.values())))

    svr, mu_c, sigma_c, train_pairs = simulate_and_train_svr(cu_scores_pool, rng)
    print(f"  eps_fixed={eps_fixed:.2f}  mu_c={mu_c:.2f}  sigma_c={sigma_c:.2f}")
    print(f"  SVR training pairs (shift_sigma -> best_alpha): {train_pairs}")

    csv_topo_cfg = NEW_CSV_TOPO_CFG[ck_name]
    cu_id, du_ids, pci_ids = csv_topo_cfg["cu_id"], csv_topo_cfg["du_ids"], csv_topo_cfg["pci_ids"]

    ck_results = {"eps_fixed": eps_fixed, "mu_c": mu_c, "sigma_c": sigma_c, "train_pairs": train_pairs, "cu": {}}
    for stress in STRESS_ORDER:
        path = f"{csv_dir}/test_{cu_id}_{stress}_rep1.csv"
        df = pd.read_csv(path); cols = df.columns.tolist()
        cu_cols = bd_new.get_cu_columns(cu_id, cols)
        cu_raw = df[cu_cols].fillna(0.0).astype(np.float32).values
        du_raw_list = [df[bd_new.get_du_columns(d, p, cols)].fillna(0.0).astype(np.float32).values
                       for d, p in zip(du_ids, pci_ids)]
        du_raw = np.stack(du_raw_list, axis=1)
        lbl = df[f"{cu_id}_stressType"].fillna(0).astype(int).values
        cu_feat, du_feat = slice_features(cu_raw, du_raw)
        block_id = np.zeros(len(cu_feat), dtype=np.int64)
        cu_s, du_s, _, _ = transform_stream(bundle, cu_feat, du_feat, block_id)
        cu_sqerr = phase_infer(model, cu_s, du_s)
        start = COLD_START_K
        lbl_ev = (lbl[start + 1:] == STYPE_NUM[stress]).astype(int)
        scores = lift_score(cu_sqerr[start:], cu_fn_pool)

        n = len(scores)
        roll_mean = pd.Series(scores).rolling(ROLL_WINDOW, min_periods=1).mean().values
        shift_est = (roll_mean - mu_c) / (sigma_c + 1e-9)
        shift_est_clip = np.clip(shift_est, 0.0, SHIFT_GRID[-1])
        alpha_t = svr.predict(shift_est_clip.reshape(-1, 1))
        alpha_t = np.clip(alpha_t, 0.02, 0.6)

        smoothed_fixed = ndt.ewma_smooth(scores, alpha=BASE_ALPHA)
        m_fixed = metrics((smoothed_fixed > eps_fixed).astype(int), lbl_ev)

        smoothed_adapt = ewma_smooth_variable(scores, alpha_t)
        m_adapt = metrics((smoothed_adapt > eps_fixed).astype(int), lbl_ev)

        ck_results["cu"][stress] = {"fixed": m_fixed, "adaptive": m_adapt}
        print(f"    {stress}: fixed F1={m_fixed['f1']:.3f} (tp={m_fixed['tp']} fp={m_fixed['fp']} fn={m_fixed['fn']})  "
              f"adaptive F1={m_adapt['f1']:.3f} (tp={m_adapt['tp']} fp={m_adapt['fp']} fn={m_adapt['fn']})")

    all_results[ck_name] = ck_results

with open(OUT_JSON, "w") as f:
    json.dump(all_results, f, indent=1)
print(f"\nsaved -> {OUT_JSON}")
print("DONE")

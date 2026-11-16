"""Evaluate the NEW-registry cu0_7du checkpoint (trained on cu1_du2 +
cu3_du6du7du8du9 + cu0_10du) on the two "with restart" 7-DU test collections
-- data_input/test_csv_1cu7du (Oct 3) and data_input/test_csv_1cu7du_11gb_all
(Oct 10) -- CU-level AND DU-level (all 7 DUs). NO mem_bytes/mem_pct feat_norm
fix applied anywhere (widen factors = 1), per explicit user instruction.
Same dynamic-alpha (SVR) method as the rest of this dashboard's evaluations.
Read-only. Writes eval_restart_cu7du_nofix_results.json.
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
BETA1_FILE = f"{CLEAR}/ndu_beta1_per_split_new_registry.json"
OUT_JSON = f"{CLEAR}/eval_restart_cu7du_nofix_results.json"
LOG_FILE = f"{CLEAR}/eval_results_log.jsonl"

HELD_OUT = "cu0_7du"
ALL_NEW_TOPOS = ["cu1_du2", "cu3_du6du7du8du9", "cu0_7du", "cu0_10du"]
TRAIN_TOPOS = [t for t in ALL_NEW_TOPOS if t != HELD_OUT]
N_DU = 7

CSV_DIRS = {
    "test_csv_1cu7du (Oct 3, with restart)": f"{DATA_DIR}/test_csv_1cu7du",
    "test_csv_1cu7du_11gb_all (Oct 10, with restart, fixed 11Gb)": f"{DATA_DIR}/test_csv_1cu7du_11gb_all",
}

Z_VALUES = np.arange(2.5, 20.01, 0.5)
BASE_ALPHA = 0.05
ALPHA_CANDIDATES = np.arange(0.05, 0.65, 0.05)
SHIFT_GRID = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0]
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

# NO FIX -- explicit per user instruction.
MEM_BYTES_IDX = 2
MEM_PCT_IDX = 1
CU_MEM_BYTES_FEATNORM_WIDEN = 1
CU_MEM_PCT_FEATNORM_WIDEN = 1
DU_MEM_BYTES_FEATNORM_WIDEN = 1
DU_MEM_PCT_FEATNORM_WIDEN = 1

with open(BETA1_FILE) as f:
    BETA1_PER_SPLIT = json.load(f)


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
        n_du = du.shape[1]
        cu[:, 5] = cu[:, 5] / n_du; cu[:, 6] = cu[:, 6] / n_du
        cu = cu[:, CU_FEAT_SLICE]; du = du[:, :, DU_FEAT_SLICE]
        cu = impute(cu, CU_IRATE_IDX); du = impute(du, DU_IRATE_IDX)
        cu[:, 0] -= beta1["cpu"] * (n_du - 1); cu[:, 1] -= beta1["mem_pct"] * (n_du - 1); cu[:, 2] -= beta1["mem_bytes"] * (n_du - 1)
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
    return ((cu_hat[0, :-1] - cu_t[0, 1:]).pow(2).cpu().numpy(),
             (du_hat[0, :-1] - du_t[0, 1:]).pow(2).cpu().numpy())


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


def simulate_and_train_svr(scores_pool, rng):
    mu, sigma = float(scores_pool.mean()), float(scores_pool.std())
    n_pool = len(scores_pool)
    block_start, block_end = QUIET_LEN, QUIET_LEN + BLOCK_LEN
    eps_here = mu + 3.0 * sigma
    train_pairs = []
    for shift_sigma in SHIFT_GRID:
        i0 = rng.integers(0, max(1, n_pool - (2 * QUIET_LEN + BLOCK_LEN)))
        quiet_before = scores_pool[i0:i0 + QUIET_LEN]
        block_src = scores_pool[i0 + QUIET_LEN:i0 + QUIET_LEN + BLOCK_LEN]
        shifted_block = block_src + shift_sigma * sigma
        quiet_after = scores_pool[i0 + QUIET_LEN + BLOCK_LEN:i0 + 2 * QUIET_LEN + BLOCK_LEN]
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
    return svr, mu, sigma


def dynamic_alpha_f1(scores, lbl_ev, mu, sigma, svr, eps):
    roll_mean = pd.Series(scores).rolling(ROLL_WINDOW, min_periods=1).mean().values
    shift_est = np.clip((roll_mean - mu) / (sigma + 1e-9), 0.0, SHIFT_GRID[-1])
    alpha_t = np.clip(svr.predict(shift_est.reshape(-1, 1)), 0.02, 0.6)
    smoothed = ewma_smooth_variable(scores, alpha_t)
    return metrics((smoothed > eps).astype(int), lbl_ev)


print(f"\n{'='*90}\nckpt={HELD_OUT}  train_topos={TRAIN_TOPOS}  NO FIX (widen=1 everywhere)\n{'='*90}")
slice_features = make_slice_features(BETA1_PER_SPLIT[HELD_OUT])
ckpt = torch.load(f"{CKPT_DIR}/normfix_model_ckpt_test_{HELD_OUT}.pt", map_location="cpu")
raw_streams = [dict(zip(["cu", "du", "block_id"], load_npz(slice_features, TRAIN_BASE_DIR, t))) for t in TRAIN_TOPOS]
bundle = fit_bundle(raw_streams, [], [], version="v0")
model = CalibratedTopoAR(cu_dim=ckpt["cu_dim"], du_dim=ckpt["du_dim"], embed_dim=ckpt["embed_dim"]).to(DEVICE)
model.load_state_dict(ckpt["state_dict"])

# ---- calibrate CU + DU thresholds purely from TRAIN topology data ----
pooled_cu, pooled_du = [], []
for t, raw in zip(TRAIN_TOPOS, raw_streams):
    cu_s, du_s, _, _ = transform_stream(bundle, raw["cu"], raw["du"], raw["block_id"])
    n_total = len(cu_s); n_fit = n_total - int(round(CAL_FRAC * n_total))
    cu_sq, du_sq = phase_infer(model, cu_s[n_fit:], du_s[n_fit:])
    pooled_cu.append(cu_sq[COLD_START_K:])
    pooled_du.append(du_sq[COLD_START_K:].reshape(-1, du_sq.shape[-1]))

cu_sqerr_pool = np.concatenate(pooled_cu, axis=0)
cu_fn_pool = feat_norm_calibrated(cu_sqerr_pool)
cu_fn_pool[MEM_BYTES_IDX] *= CU_MEM_BYTES_FEATNORM_WIDEN
cu_fn_pool[MEM_PCT_IDX] *= CU_MEM_PCT_FEATNORM_WIDEN
cu_scores_pool = lift_score(cu_sqerr_pool, cu_fn_pool)

du_sqerr_pool = np.concatenate(pooled_du, axis=0)
du_fn_pool = feat_norm_calibrated(du_sqerr_pool)
du_fn_pool[MEM_BYTES_IDX] *= DU_MEM_BYTES_FEATNORM_WIDEN
du_fn_pool[MEM_PCT_IDX] *= DU_MEM_PCT_FEATNORM_WIDEN
du_scores_pool = lift_score(du_sqerr_pool, du_fn_pool)

i = 0; cu_per_topo_eps = {}
for t, cu_sq in zip(TRAIN_TOPOS, pooled_cu):
    n = len(cu_sq)
    pick = ndt.select_threshold(ndt.ewma_smooth(cu_scores_pool[i:i + n], alpha=BASE_ALPHA), z_values=Z_VALUES)
    cu_per_topo_eps[t] = pick["eps"]; i += n
cu_eps = float(np.mean(list(cu_per_topo_eps.values())))

du_per_topo_eps = {}
for t, du_sq in zip(TRAIN_TOPOS, pooled_du):
    du_fn_t = feat_norm_calibrated(du_sq)
    du_fn_t[MEM_BYTES_IDX] *= DU_MEM_BYTES_FEATNORM_WIDEN
    du_fn_t[MEM_PCT_IDX] *= DU_MEM_PCT_FEATNORM_WIDEN
    du_scores_t = lift_score(du_sq, du_fn_t)
    pick = ndt.select_threshold(ndt.ewma_smooth(du_scores_t, alpha=BASE_ALPHA), z_values=Z_VALUES)
    du_per_topo_eps[t] = pick["eps"]
du_eps = float(np.mean(list(du_per_topo_eps.values())))

cu_svr, cu_mu, cu_sigma = simulate_and_train_svr(cu_scores_pool, np.random.default_rng(42))
du_svr, du_mu, du_sigma = simulate_and_train_svr(du_scores_pool, np.random.default_rng(43))
print(f"  CU: eps={cu_eps:.2f} mu={cu_mu:.2f} sigma={cu_sigma:.2f}")
print(f"  DU: eps={du_eps:.2f} mu={du_mu:.2f} sigma={du_sigma:.2f}")

cu_id, du_ids, pci_ids = "srscu0", [f"srsdu{j}" for j in range(N_DU)], list(range(1, N_DU + 1))

all_results = {}
for csv_label, csv_dir in CSV_DIRS.items():
    print(f"\n{'-'*90}\n{csv_label}\n{'-'*90}")
    results = {"cu": {}, **{f"du{j}": {} for j in range(N_DU)}}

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
        cu_sqerr, _ = phase_infer(model, cu_s, du_s)
        start = COLD_START_K
        lbl_ev = (lbl[start + 1:] == STYPE_NUM[stress]).astype(int)
        scores = lift_score(cu_sqerr[start:], cu_fn_pool)
        m = dynamic_alpha_f1(scores, lbl_ev, cu_mu, cu_sigma, cu_svr, cu_eps)
        results["cu"][stress] = m
        print(f"  CU {stress}: F1={m['f1']:.3f} (tp={m['tp']} fp={m['fp']} fn={m['fn']})")

    for du_slot, du_id in enumerate(du_ids):
        du_key = f"du{du_slot}"
        for stress in STRESS_ORDER:
            path = f"{csv_dir}/test_{du_id}_{stress}_rep1.csv"
            df = pd.read_csv(path); cols = df.columns.tolist()
            cu_cols = bd_new.get_cu_columns(cu_id, cols)
            cu_raw = df[cu_cols].fillna(0.0).astype(np.float32).values
            du_raw_list = [df[bd_new.get_du_columns(d, p, cols)].fillna(0.0).astype(np.float32).values
                           for d, p in zip(du_ids, pci_ids)]
            du_raw = np.stack(du_raw_list, axis=1)
            lbl = df[f"{du_id}_stressType"].fillna(0).astype(int).values
            cu_feat, du_feat = slice_features(cu_raw, du_raw)
            block_id = np.zeros(len(cu_feat), dtype=np.int64)
            cu_s, du_s, _, _ = transform_stream(bundle, cu_feat, du_feat, block_id)
            _, du_sqerr = phase_infer(model, cu_s, du_s)
            start = COLD_START_K
            lbl_ev = (lbl[start + 1:] == STYPE_NUM[stress]).astype(int)
            my_idx = du_ids.index(du_id)
            scores = lift_score(du_sqerr[start:, my_idx, :], du_fn_pool)
            m = dynamic_alpha_f1(scores, lbl_ev, du_mu, du_sigma, du_svr, du_eps)
            results[du_key][stress] = m
        avg_f1 = {s: results[du_key][s]["f1"] for s in STRESS_ORDER}
        print(f"  {du_key.upper()}: " + ", ".join(f"{s}={avg_f1[s]:.3f}" for s in STRESS_ORDER))

    all_results[csv_label] = results

with open(OUT_JSON, "w") as f:
    json.dump(all_results, f, indent=1)
print(f"\nsaved -> {OUT_JSON}")

log_entry = {
    "ts": "2026-11-01T03:00:00",
    "script": "eval_restart_cu7du_nofix.py",
    "desc": "Evaluated the new-registry cu0_7du checkpoint (trained on cu1_du2+cu3_du6du7du8du9+cu0_10du) on "
            "the two 'with restart' 7-DU collections (data_input/test_csv_1cu7du, Oct 3; "
            "data_input/test_csv_1cu7du_11gb_all, Oct 10 fixed-11Gb), CU-level and all 7 DUs, dynamic-alpha "
            "SVR method, NO mem_bytes/mem_pct feat_norm fix applied anywhere (widen=1 everywhere) per explicit "
            "user instruction -- the user has ruled this widening approach unacceptable as a fix and wants raw, "
            "unmodified-feat_norm results for these with-restart collections.",
    "results_file": "eval_restart_cu7du_nofix_results.json",
    "results_summary": {label: {k: {s: round(v["f1"], 3) for s, v in r.items()} for k, r in res.items()}
                         for label, res in all_results.items()},
}
with open(LOG_FILE, "a") as f:
    f.write(json.dumps(log_entry) + "\n")
print(f"logged -> {LOG_FILE}")
print("DONE")

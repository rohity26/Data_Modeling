"""Ablation on the NEW varying-UE test CSVs (test_csv_varue_1cu{1,2,3,4}du_11gb):
isolate whether the collapse comes from the per-feature NORMALIZATION
(feat_norm_calibrated, which divides squared error by each feature's own
training-variance floor) or from the THRESHOLD METHOD, by crossing:

    normalization:  WITH (standard feat_norm_calibrated)  vs  WITHOUT (raw
                    squared error, feat_norm forced to 1.0 per feature)
    threshold:      EXISTING (frozen percentile: p99.9 CU / p99.5 DU on
                    raw/unsmoothed pooled calibration scores, no EWMA, no
                    alpha)  vs  CURRENT (NDT z-sweep eps, z in [2.5, 20],
                    fully dynamic SVR-adaptive alpha at scoring time --
                    the method used everywhere else on this data)

4 cells per checkpoint x stress: existing+norm, existing+raw,
current+norm, current+raw. Same 4 original-registry checkpoints, true LOO
(own held-out topology only). CU-level AND DU-level (per-DU, never
averaged). Read-only.
"""
import sys, json
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline")
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/src")

import numpy as np
import pandas as pd
import torch
from sklearn.svm import SVR

import build_dataset as bd_orig
from preprocess import fit_bundle, transform_stream
from model_calibrated import CalibratedTopoAR, feat_norm_calibrated
from scoring import lift_score
import ndt_threshold as ndt

CLEAR = "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline"
DATA_DIR = f"{CLEAR}/data_input"
TRAIN_BASE_DIR = f"{CLEAR}/CU_DL_UDP_STRESS"
CKPT_DIR = f"{CLEAR}/model_DLUDP_NET_normcorrected"
OUT_JSON = f"{CLEAR}/eval_varue_norm_ablation_results.json"

Z_VALUES = np.arange(2.5, 20.01, 0.5)
BASE_ALPHA = 0.05
ALPHA_CANDIDATES = np.arange(0.05, 0.65, 0.05)
SHIFT_GRID = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0]
BLOCK_LEN = 250; QUIET_LEN = 300; ROLL_WINDOW = 64

CU_FEAT_SLICE = [0, 1, 2, 5, 6]
CU_IRATE_IDX = [0, 3, 4]
DU_IRATE_IDX = [0, 3, 4, 5]
DU_FEAT_SLICE = [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20,
                 26, 27, 28, 29, 30, 31, 32, 33, 35]
WINDOW_LEN = 64; COLD_START_K = WINDOW_LEN; CAL_FRAC = 0.2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
STYPE_NUM = {"CPU": 1, "MEM": 2, "NET": 3}
STRESS_ORDER = ["CPU", "MEM", "NET"]

ALL_TOPOS = ["cu1_du2", "cu0_du0du1", "cu2_du3du4du5", "cu3_du6du7du8du9"]
NDU = {"cu1_du2": 1, "cu0_du0du1": 2, "cu2_du3du4du5": 3, "cu3_du6du7du8du9": 4}
CSV_DIR_PER_TOPO = {
    "cu1_du2":          f"{DATA_DIR}/test_csv_varue_1cu1du_11gb",
    "cu0_du0du1":       f"{DATA_DIR}/test_csv_varue_1cu2du_11gb",
    "cu2_du3du4du5":    f"{DATA_DIR}/test_csv_varue_1cu3du_11gb",
    "cu3_du6du7du8du9": f"{DATA_DIR}/test_csv_varue_1cu4du_11gb",
}
with open(f"{CLEAR}/ndu_beta1_per_split.json") as f:
    BETA1_PER_SPLIT = json.load(f)


def csv_cfg(topo):
    n = NDU[topo]
    return "srscu0", [f"srsdu{i}" for i in range(n)], list(range(1, n + 1)), CSV_DIR_PER_TOPO[topo]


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
    return metrics((smoothed > eps).astype(int), lbl_ev)["f1"]


def existing_f1(scores, lbl_ev, thr):
    return metrics((scores > thr).astype(int), lbl_ev)["f1"]


results = {"topos": ALL_TOPOS, "ndu": NDU,
           "cu": {s: {v: {} for v in ["existing_norm", "existing_raw", "current_norm", "current_raw"]} for s in STRESS_ORDER},
           "du_per_du": {s: {v: {} for v in ["existing_norm", "existing_raw", "current_norm", "current_raw"]} for s in STRESS_ORDER}}

for held_out in ALL_TOPOS:
    train_topos = [t for t in ALL_TOPOS if t != held_out]
    print(f"\n{'='*95}\nCheckpoint: {held_out}  (train={train_topos})\n{'='*95}")
    slice_features = make_slice_features(BETA1_PER_SPLIT[held_out])
    ckpt = torch.load(f"{CKPT_DIR}/normfix_model_ckpt_test_{held_out}.pt", map_location="cpu")
    raw_streams = [dict(zip(["cu", "du", "block_id"], load_npz(slice_features, TRAIN_BASE_DIR, t))) for t in train_topos]
    bundle = fit_bundle(raw_streams, [], [], version="v0")
    model = CalibratedTopoAR(cu_dim=ckpt["cu_dim"], du_dim=ckpt["du_dim"], embed_dim=ckpt["embed_dim"]).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])

    pooled_cu, pooled_du = [], []
    for t, raw in zip(train_topos, raw_streams):
        cu_s, du_s, _, _ = transform_stream(bundle, raw["cu"], raw["du"], raw["block_id"])
        n_total = len(cu_s); n_fit = n_total - int(round(CAL_FRAC * n_total))
        cu_sq, du_sq = phase_infer(model, cu_s[n_fit:], du_s[n_fit:])
        cu_sq = cu_sq[COLD_START_K:]
        du_sq = du_sq[COLD_START_K:].reshape(-1, du_sq.shape[-1])
        pooled_cu.append(cu_sq); pooled_du.append(du_sq)
    cu_sqerr_pool = np.concatenate(pooled_cu, axis=0)
    du_sqerr_pool = np.concatenate(pooled_du, axis=0)

    cu_id, du_ids, pci_ids, csv_dir = csv_cfg(held_out)

    for norm_mode in ["norm", "raw"]:
        if norm_mode == "norm":
            cu_fn_pool = feat_norm_calibrated(cu_sqerr_pool)
            du_fn_pool = feat_norm_calibrated(du_sqerr_pool)
        else:
            cu_fn_pool = np.ones(cu_sqerr_pool.shape[-1], dtype=np.float64)
            du_fn_pool = np.ones(du_sqerr_pool.shape[-1], dtype=np.float64)

        cu_scores_pool = lift_score(cu_sqerr_pool, cu_fn_pool)
        cu_existing_thr = float(np.percentile(cu_scores_pool, 99.9))
        i = 0; cu_per_topo_eps = {}
        for t, cu_sq in zip(train_topos, pooled_cu):
            n = len(cu_sq)
            pick = ndt.select_threshold(ndt.ewma_smooth(cu_scores_pool[i:i + n], alpha=BASE_ALPHA), z_values=Z_VALUES)
            cu_per_topo_eps[t] = pick["eps"]; i += n
        cu_eps = float(np.mean(list(cu_per_topo_eps.values())))

        du_scores_pool = lift_score(du_sqerr_pool, du_fn_pool)
        du_existing_thr = float(np.percentile(du_scores_pool, 99.5))
        du_per_topo_eps = {}
        for t, du_sq in zip(train_topos, pooled_du):
            du_fn_t = feat_norm_calibrated(du_sq) if norm_mode == "norm" else np.ones(du_sq.shape[-1], dtype=np.float64)
            du_scores_t = lift_score(du_sq, du_fn_t)
            pick = ndt.select_threshold(ndt.ewma_smooth(du_scores_t, alpha=BASE_ALPHA), z_values=Z_VALUES)
            du_per_topo_eps[t] = pick["eps"]
        du_eps = float(np.mean(list(du_per_topo_eps.values())))

        cu_svr, cu_mu, cu_sigma = simulate_and_train_svr(cu_scores_pool, np.random.default_rng(42))
        du_svr, du_mu, du_sigma = simulate_and_train_svr(du_scores_pool, np.random.default_rng(43))
        print(f"  [{norm_mode}] cu_existing_thr={cu_existing_thr:.3g} cu_eps={cu_eps:.3g} | du_existing_thr={du_existing_thr:.3g} du_eps={du_eps:.3g}")

        for stress in STRESS_ORDER:
            df = pd.read_csv(f"{csv_dir}/test_{cu_id}_{stress}_rep1.csv"); cols = df.columns.tolist()
            cu_cols = bd_orig.get_cu_columns(cu_id, cols)
            cu_raw = df[cu_cols].fillna(0.0).astype(np.float32).values
            du_raw_list = [df[bd_orig.get_du_columns(d, p, cols)].fillna(0.0).astype(np.float32).values
                           for d, p in zip(du_ids, pci_ids)]
            du_raw = np.stack(du_raw_list, axis=1)
            lbl = df[f"{cu_id}_stressType"].fillna(0).astype(int).values
            cu_feat, du_feat = slice_features(cu_raw, du_raw)
            block_id = np.zeros(len(cu_feat), dtype=np.int64)
            cu_s, du_s, _, _ = transform_stream(bundle, cu_feat, du_feat, block_id)
            cu_sqerr, _ = phase_infer(model, cu_s, du_s)
            start = COLD_START_K
            lbl_ev = (lbl[start + 1:] == STYPE_NUM[stress]).astype(int)
            cu_scores = lift_score(cu_sqerr[start:], cu_fn_pool)

            f1_existing = existing_f1(cu_scores, lbl_ev, cu_existing_thr)
            f1_current = dynamic_alpha_f1(cu_scores, lbl_ev, cu_mu, cu_sigma, cu_svr, cu_eps)
            results["cu"][stress][f"existing_{norm_mode}"][held_out] = f1_existing
            results["cu"][stress][f"current_{norm_mode}"][held_out] = f1_current

            for key in [f"existing_{norm_mode}", f"current_{norm_mode}"]:
                results["du_per_du"][stress][key].setdefault(held_out, {})
            for du_id in du_ids:
                dfd = pd.read_csv(f"{csv_dir}/test_{du_id}_{stress}_rep1.csv"); colsd = dfd.columns.tolist()
                cu_cols_d = bd_orig.get_cu_columns(cu_id, colsd)
                cu_raw_d = dfd[cu_cols_d].fillna(0.0).astype(np.float32).values
                du_raw_list_d = [dfd[bd_orig.get_du_columns(d, p, colsd)].fillna(0.0).astype(np.float32).values
                                 for d, p in zip(du_ids, pci_ids)]
                du_raw_d = np.stack(du_raw_list_d, axis=1)
                lbl_d = dfd[f"{du_id}_stressType"].fillna(0).astype(int).values
                cu_feat_d, du_feat_d = slice_features(cu_raw_d, du_raw_d)
                block_id_d = np.zeros(len(cu_feat_d), dtype=np.int64)
                cu_s_d, du_s_d, _, _ = transform_stream(bundle, cu_feat_d, du_feat_d, block_id_d)
                _, du_sqerr_d = phase_infer(model, cu_s_d, du_s_d)
                lbl_ev_d = (lbl_d[start + 1:] == STYPE_NUM[stress]).astype(int)
                my_idx = du_ids.index(du_id)
                du_scores_d = lift_score(du_sqerr_d[start:, my_idx, :], du_fn_pool)
                f1_du_existing = existing_f1(du_scores_d, lbl_ev_d, du_existing_thr)
                f1_du_current = dynamic_alpha_f1(du_scores_d, lbl_ev_d, du_mu, du_sigma, du_svr, du_eps)
                results["du_per_du"][stress][f"existing_{norm_mode}"][held_out][du_id] = f1_du_existing
                results["du_per_du"][stress][f"current_{norm_mode}"][held_out][du_id] = f1_du_current

            print(f"    {stress}: existing_{norm_mode}={f1_existing:.3f}  current_{norm_mode}={f1_current:.3f}   "
                  + "  ".join(f"du:{d}=ex{results['du_per_du'][stress][f'existing_{norm_mode}'][held_out][d]:.2f}/cu{results['du_per_du'][stress][f'current_{norm_mode}'][held_out][d]:.2f}" for d in du_ids))

with open(OUT_JSON, "w") as f:
    json.dump(results, f, indent=1)
print(f"\nsaved -> {OUT_JSON}")
print("DONE")

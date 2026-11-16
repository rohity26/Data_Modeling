"""Per-feature (isolated, no max-pool) self-calibrated F1 for the 5 named
cadvisor metrics -- cpu, mem_pct, mem_bytes, net_tx, net_rx -- requested as
a direct comparison against the blanket max-pooled score used everywhere
else on the dashboard.

Identical self-calibration method to eval_varue_selfcal_dynamic.py (same
pooled-NORMAL-phase calibration, same z-sweep z in [2.5,20], same 10-point
dynamic-alpha SVR) -- the ONLY change is that instead of max-pooling
(sqerr/feat_norm) across all features before thresholding, each named
metric's own (sqerr/feat_norm) column is thresholded in isolation. Each
metric is evaluated against its own corresponding stress type's label only
(cpu -> CPU, mem_pct & mem_bytes -> MEM, net_tx & net_rx -> NET) -- that is
the single meaningful F1 for that metric. CU + every DU, all 4 original-
registry topologies, true LOO. Read-only.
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
import ndt_threshold as ndt

CLEAR = "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline"
ROOT = "/home/cs26mtech02007/Rohit_data_modeling-2"
DATA_DIR = f"{CLEAR}/data_input"
TRAIN_BASE_DIR = f"{CLEAR}/CU_DL_UDP_STRESS"
CKPT_DIR = f"{CLEAR}/model_DLUDP_NET_normcorrected"
OUT_JSON = f"{CLEAR}/eval_varue_perfeature_results.json"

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
MAP_FILE_PER_TOPO = {
    "cu1_du2":          f"{ROOT}/ue_du_map_varue1du.json",
    "cu0_du0du1":       f"{ROOT}/ue_du_map_varue2du.json",
    "cu2_du3du4du5":    f"{ROOT}/ue_du_map_varue3du.json",
    "cu3_du6du7du8du9": f"{ROOT}/ue_du_map_varue4du.json",
}
with open(f"{CLEAR}/ndu_beta1_per_split.json") as f:
    BETA1_PER_SPLIT = json.load(f)


def load_du_pci_map(topo):
    with open(MAP_FILE_PER_TOPO[topo]) as f:
        m = json.load(f)
    du_pcis = {}
    for ue, info in m.items():
        du_pcis.setdefault(info["du"], []).append(info["pci"])
    for d in du_pcis:
        du_pcis[d] = sorted(du_pcis[d])
    du_ids = sorted(du_pcis.keys(), key=lambda d: int(d.replace("srsdu", "")))
    shares = {d: len(du_pcis[d]) for d in du_ids}
    return du_ids, du_pcis, shares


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


def build_raw_grouped(df, cu_id, du_ids, du_pcis):
    cols = df.columns.tolist()
    cu_cols = bd_orig.get_cu_columns(cu_id, cols)
    cu_raw = df[cu_cols].fillna(0.0).astype(np.float32).values
    du_raw_list = []
    for du_id in du_ids:
        pci_list = du_pcis[du_id]
        du_full_cols = bd_orig.get_du_columns(du_id, pci_list[0], cols)
        cad_cols = du_full_cols[:7]
        cad_vals = df[cad_cols].fillna(0.0).astype(np.float32).values
        ref_pci = pci_list[0]
        ref_cols = sorted([c for c in cols if c.startswith(f"PCI-{ref_pci}_")])
        suffixes = [c[len(f"PCI-{ref_pci}_"):] for c in ref_cols]
        summed = np.zeros((len(df), len(suffixes)), dtype=np.float32)
        for p in pci_list:
            p_cols = [f"PCI-{p}_{suf}" for suf in suffixes]
            summed += df[p_cols].fillna(0.0).astype(np.float32).values
        du_raw_list.append(np.concatenate([cad_vals, summed], axis=1))
    du_raw = np.stack(du_raw_list, axis=1)
    return cu_raw, du_raw

# Metric name -> column index in the FINAL sliced feature array (post
# CU_FEAT_SLICE/DU_FEAT_SLICE + derived tx-rx/tx/rx columns appended).
CU_METRIC_IDX = {"cpu": 0, "mem_pct": 1, "mem_bytes": 2, "net_tx": 3, "net_rx": 4}
DU_METRIC_IDX = {"cpu": 0, "mem_pct": 1, "mem_bytes": 2, "net_tx": 4, "net_rx": 5}
METRIC_STRESS = {"cpu": "CPU", "mem_pct": "MEM", "mem_bytes": "MEM", "net_tx": "NET", "net_rx": "NET"}
METRICS_ORDER = ["cpu", "mem_pct", "mem_bytes", "net_tx", "net_rx"]


def selfcal_and_score_single_feature(sqerr_normal_pool_col, fn_scalar, sqerr_full_col, lbl_ev, seed):
    scores_normal_pool = sqerr_normal_pool_col / fn_scalar
    eps = ndt.select_threshold(ndt.ewma_smooth(scores_normal_pool, alpha=BASE_ALPHA), z_values=Z_VALUES)["eps"]
    svr, mu, sigma = simulate_and_train_svr(scores_normal_pool, np.random.default_rng(seed))
    scores_full = sqerr_full_col / fn_scalar
    return dynamic_alpha_f1(scores_full, lbl_ev, mu, sigma, svr, eps)


results = {"topos": ALL_TOPOS, "ndu": NDU, "metrics": METRICS_ORDER,
           "cu": {m: {} for m in METRICS_ORDER}, "du_per_du": {m: {} for m in METRICS_ORDER}, "shares": {}}

for held_out in ALL_TOPOS:
    train_topos = [t for t in ALL_TOPOS if t != held_out]
    print(f"\n{'='*95}\nCheckpoint: {held_out}  (train={train_topos})\n{'='*95}")
    slice_features = make_slice_features(BETA1_PER_SPLIT[held_out])
    ckpt = torch.load(f"{CKPT_DIR}/normfix_model_ckpt_test_{held_out}.pt", map_location="cpu")
    raw_streams = [dict(zip(["cu", "du", "block_id"], load_npz(slice_features, TRAIN_BASE_DIR, t))) for t in train_topos]
    bundle = fit_bundle(raw_streams, [], [], version="v0")
    model = CalibratedTopoAR(cu_dim=ckpt["cu_dim"], du_dim=ckpt["du_dim"], embed_dim=ckpt["embed_dim"]).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])

    cu_id, csv_dir = "srscu0", CSV_DIR_PER_TOPO[held_out]
    du_ids, du_pcis, shares = load_du_pci_map(held_out)
    results["shares"][held_out] = shares
    start = COLD_START_K

    per_stress_cu, per_stress_du = {}, {}
    for stress in STRESS_ORDER:
        df = pd.read_csv(f"{csv_dir}/test_{cu_id}_{stress}_rep1.csv")
        cu_raw, du_raw = build_raw_grouped(df, cu_id, du_ids, du_pcis)
        lbl = df[f"{cu_id}_stressType"].fillna(0).astype(int).values
        phase = df["phase"].values
        cu_feat, du_feat = slice_features(cu_raw, du_raw)
        block_id = np.zeros(len(cu_feat), dtype=np.int64)
        cu_s, du_s, _, _ = transform_stream(bundle, cu_feat, du_feat, block_id)
        cu_sqerr, _ = phase_infer(model, cu_s, du_s)
        lbl_ev = (lbl[start + 1:] == STYPE_NUM[stress]).astype(int)
        phase_aligned = phase[start + 1:]
        per_stress_cu[stress] = {"sqerr": cu_sqerr[start:], "phase": phase_aligned, "lbl": lbl_ev}

        per_stress_du[stress] = {}
        for my_idx, du_id in enumerate(du_ids):
            dfd = pd.read_csv(f"{csv_dir}/test_{du_id}_{stress}_rep1.csv")
            cu_raw_d, du_raw_d = build_raw_grouped(dfd, cu_id, du_ids, du_pcis)
            lbl_d = dfd[f"{du_id}_stressType"].fillna(0).astype(int).values
            phase_d = dfd["phase"].values
            cu_feat_d, du_feat_d = slice_features(cu_raw_d, du_raw_d)
            block_id_d = np.zeros(len(cu_feat_d), dtype=np.int64)
            cu_s_d, du_s_d, _, _ = transform_stream(bundle, cu_feat_d, du_feat_d, block_id_d)
            _, du_sqerr_d = phase_infer(model, cu_s_d, du_s_d)
            lbl_ev_d = (lbl_d[start + 1:] == STYPE_NUM[stress]).astype(int)
            phase_aligned_d = phase_d[start + 1:]
            per_stress_du[stress][du_id] = {"sqerr": du_sqerr_d[start:, my_idx, :], "phase": phase_aligned_d, "lbl": lbl_ev_d}

    cu_sqerr_normal_pool = np.concatenate(
        [per_stress_cu[s]["sqerr"][per_stress_cu[s]["phase"] == "NORMAL"] for s in STRESS_ORDER], axis=0)
    cu_fn_self = feat_norm_calibrated(cu_sqerr_normal_pool)

    du_fn_self = {}
    du_sqerr_normal_pool_d = {}
    for du_id in du_ids:
        pool = np.concatenate(
            [per_stress_du[s][du_id]["sqerr"][per_stress_du[s][du_id]["phase"] == "NORMAL"] for s in STRESS_ORDER], axis=0)
        du_sqerr_normal_pool_d[du_id] = pool
        du_fn_self[du_id] = feat_norm_calibrated(pool)

    print(f"  CU per-feature F1 (own stress type):")
    for metric in METRICS_ORDER:
        idx = CU_METRIC_IDX[metric]; stress = METRIC_STRESS[metric]
        f1 = selfcal_and_score_single_feature(
            cu_sqerr_normal_pool[:, idx], cu_fn_self[idx],
            per_stress_cu[stress]["sqerr"][:, idx], per_stress_cu[stress]["lbl"], seed=100 + idx)
        results["cu"][metric][held_out] = f1
        print(f"    {metric:10s} (vs {stress}): F1={f1:.3f}")

        results["du_per_du"][metric].setdefault(held_out, {})
        du_line = []
        for du_id in du_ids:
            didx = DU_METRIC_IDX[metric]
            f1_du = selfcal_and_score_single_feature(
                du_sqerr_normal_pool_d[du_id][:, didx], du_fn_self[du_id][didx],
                per_stress_du[stress][du_id]["sqerr"][:, didx], per_stress_du[stress][du_id]["lbl"], seed=200 + didx)
            results["du_per_du"][metric][held_out][du_id] = f1_du
            du_line.append(f"{du_id}(share={shares[du_id]})={f1_du:.3f}")
        print(f"    {metric:10s} DUs: " + "  ".join(du_line))

with open(OUT_JSON, "w") as f:
    json.dump(results, f, indent=1)
print(f"\nsaved -> {OUT_JSON}")
print("DONE")

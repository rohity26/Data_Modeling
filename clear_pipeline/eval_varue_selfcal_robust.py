"""Option 1 (self-calibrated baseline), now with the dynamic-alpha SVR
method instead of fixed alpha=0.05.

A single file's own NORMAL segment (~500-600 rows) is too short for the
SVR's synthetic-shift training step (needs >=850 rows for
2*QUIET_LEN+BLOCK_LEN). So the NORMAL-phase rows are pooled across all 3
stress-type test files for the SAME topology/UE-configuration (CPU-test,
MEM-test, NET-test runs -- each a separate restart_full_stack() experiment
of the identical deployment) to get a single, larger self-calibration pool
(~1500-1800 rows) per topology. This still never touches any OTHER
topology/training data or any stress/ANOMALY-labeled rows -- it is the
same deployment's own normal behavior, just pooled across its 3 repeated
experiment runs instead of confined to one file.

feat_norm, eps (NDT z-sweep, z in [2.5, 20]), and the dynamic-alpha SVR are
all fit from this self-calibration pool, then used to score each of that
topology's 3 stress files in full (normal + stress rows). No mem_bytes
correction, no DU radio-field correction -- PCI-mapping fix only (a
correctness fix, not a normalization choice). Same 4 original-registry
checkpoints, true LOO. CU-level AND DU-level (per-DU, never averaged), all
3 stress types. Read-only.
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
ROOT = "/home/cs26mtech02007/Rohit_data_modeling-2"
DATA_DIR = f"{CLEAR}/data_input"
TRAIN_BASE_DIR = f"{CLEAR}/CU_DL_UDP_STRESS"
CKPT_DIR = f"{CLEAR}/model_DLUDP_NET_normcorrected"
OUT_JSON = f"{CLEAR}/eval_varue_selfcal_robust_results.json"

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


def robust_mu_sigma(x):
    """Median + MAD-scaled-to-sigma, resistant to a handful of outliers in the
    calibration window (unlike mean/std, which a few large points can drag
    far away from where most of the data actually sits)."""
    mu = float(np.median(x))
    mad = float(np.median(np.abs(np.asarray(x) - mu)))
    sigma = 1.4826 * mad  # consistent estimator of sigma under a roughly-normal assumption
    return mu, sigma


def select_threshold_robust(cal_scores, z_values):
    """Same z-sweep algorithm as ndt.select_threshold, but mu/sigma (both the
    overall and the below-threshold ones used to score each candidate z) are
    robust median/MAD estimates instead of mean/std."""
    e_s = np.asarray(cal_scores, dtype=np.float64)
    mu_all, sigma_all = robust_mu_sigma(e_s)
    best = None
    for z in z_values:
        eps = mu_all + z * sigma_all
        mask = e_s > eps
        n_flagged = int(mask.sum())
        if n_flagged == 0:
            continue
        below = e_s[~mask]
        mu_below, sigma_below = robust_mu_sigma(below)
        delta_mu = mu_all - mu_below
        delta_sigma = sigma_all - sigma_below
        n_runs = ndt._count_runs(mask)
        denom = n_flagged + n_runs ** 2
        if denom == 0:
            continue
        score = (delta_mu / (mu_all + 1e-12) + delta_sigma / (sigma_all + 1e-12)) / denom
        if best is None or score > best["score"]:
            best = {"z": float(z), "eps": float(eps), "score": float(score)}
    if best is None:
        z = float(z_values[-1])
        return {"z": z, "eps": float(mu_all + z * sigma_all), "score": 0.0}
    return best


def simulate_and_train_svr(scores_pool, rng):
    mu, sigma = robust_mu_sigma(scores_pool)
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


results = {"topos": ALL_TOPOS, "ndu": NDU, "cu": {s: {} for s in STRESS_ORDER}, "du_per_du": {s: {} for s in STRESS_ORDER}}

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
    start = COLD_START_K

    # Pass 1: run inference on all 3 stress files, keep aligned sqerr/phase/lbl per stress.
    per_stress_cu = {}
    per_stress_du = {}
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

    # Pass 2: pool NORMAL rows across all 3 stress files -> self-calibrate once per entity.
    cu_sqerr_normal_pool = np.concatenate(
        [per_stress_cu[s]["sqerr"][per_stress_cu[s]["phase"] == "NORMAL"] for s in STRESS_ORDER], axis=0)
    cu_fn_self = feat_norm_calibrated(cu_sqerr_normal_pool)
    cu_scores_normal_pool = lift_score(cu_sqerr_normal_pool, cu_fn_self)
    cu_eps_self = select_threshold_robust(ndt.ewma_smooth(cu_scores_normal_pool, alpha=BASE_ALPHA), z_values=Z_VALUES)["eps"]
    cu_svr_self, cu_mu_self, cu_sigma_self = simulate_and_train_svr(cu_scores_normal_pool, np.random.default_rng(42))
    print(f"  CU self-cal: n_normal_pool={len(cu_sqerr_normal_pool)} eps={cu_eps_self:.2f} mu={cu_mu_self:.2f} sigma={cu_sigma_self:.2f}")

    du_selfcal = {}
    for du_id in du_ids:
        du_sqerr_normal_pool = np.concatenate(
            [per_stress_du[s][du_id]["sqerr"][per_stress_du[s][du_id]["phase"] == "NORMAL"] for s in STRESS_ORDER], axis=0)
        du_fn_self = feat_norm_calibrated(du_sqerr_normal_pool)
        du_scores_normal_pool = lift_score(du_sqerr_normal_pool, du_fn_self)
        du_eps_self = select_threshold_robust(ndt.ewma_smooth(du_scores_normal_pool, alpha=BASE_ALPHA), z_values=Z_VALUES)["eps"]
        du_svr_self, du_mu_self, du_sigma_self = simulate_and_train_svr(du_scores_normal_pool, np.random.default_rng(43))
        du_selfcal[du_id] = {"fn": du_fn_self, "eps": du_eps_self, "svr": du_svr_self, "mu": du_mu_self, "sigma": du_sigma_self,
                             "n_normal": len(du_sqerr_normal_pool)}
        print(f"  DU {du_id} (share={shares[du_id]}) self-cal: n_normal_pool={len(du_sqerr_normal_pool)} "
              f"eps={du_eps_self:.2f} mu={du_mu_self:.2f} sigma={du_sigma_self:.2f}")

    # Pass 3: score each stress file's FULL sequence against the pooled self-cal baseline.
    for stress in STRESS_ORDER:
        cu_scores_full = lift_score(per_stress_cu[stress]["sqerr"], cu_fn_self)
        f1_cu = dynamic_alpha_f1(cu_scores_full, per_stress_cu[stress]["lbl"], cu_mu_self, cu_sigma_self, cu_svr_self, cu_eps_self)
        results["cu"][stress][held_out] = f1_cu

        results["du_per_du"][stress].setdefault(held_out, {})
        for du_id in du_ids:
            sc = du_selfcal[du_id]
            du_scores_full = lift_score(per_stress_du[stress][du_id]["sqerr"], sc["fn"])
            f1_du = dynamic_alpha_f1(du_scores_full, per_stress_du[stress][du_id]["lbl"], sc["mu"], sc["sigma"], sc["svr"], sc["eps"])
            results["du_per_du"][stress][held_out][du_id] = f1_du

        print(f"    {stress}: CU F1={f1_cu:.3f}  " + "  ".join(
            f"{d}(share={shares[d]})={results['du_per_du'][stress][held_out][d]:.3f}" for d in du_ids))

with open(OUT_JSON, "w") as f:
    json.dump(results, f, indent=1)
print(f"\nsaved -> {OUT_JSON}")
print("DONE")

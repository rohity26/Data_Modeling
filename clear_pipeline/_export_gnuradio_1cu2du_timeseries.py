"""Export CU/DU0/DU1 timeseries for the dashboard, for the 1cu2du gnuradio
collection, in BOTH configs:
  - "broken": cu_widen=1 (no CU fix), du_widen=20 (old DU-only fix, carried
    over from the 1cu1du script) -- reproduces the initial result where CU
    and DU1 were both saturated by the mem_bytes pathology.
  - "fixed": cu_widen=20000, du_widen=60 -- the new fix.

Writes gnuradio_1cu2du_broken_for_plot.json and
gnuradio_1cu2du_fixed_for_plot.json, same {"rows": [...]} schema as the
earlier 1cu1du exports (entity/stress/eps/f1/tp/fp/fn/n/score[]/label[]).
Read-only w.r.t. source data.
"""
import sys, json
sys.path.insert(0, ".")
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

CLEAR = "."
DATA_DIR = f"{CLEAR}/data_input"
TRAIN_BASE_DIR = f"{CLEAR}/CU_DL_UDP_STRESS"
CKPT_DIR = f"{CLEAR}/model_DLUDP_NET_normcorrected"
NEW_CSV_DIR = f"{DATA_DIR}/test_csv_gnuradio_1cu2du_11gb"

HELD_OUT = "cu0_du0du1"
ALL_SMALL_TOPOS = ["cu1_du2", "cu0_du0du1", "cu2_du3du4du5", "cu3_du6du7du8du9"]
TRAIN_TOPOS = [t for t in ALL_SMALL_TOPOS if t != HELD_OUT]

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
DEVICE = "cpu"
STYPE_NUM = {"CPU": 1, "MEM": 2, "NET": 3}
STRESS_ORDER = ["CPU", "MEM", "NET"]
MEM_BYTES_IDX = 2

CONFIGS = {
    "broken": {"cu_widen": 1, "du_widen": 20, "out": f"{CLEAR}/gnuradio_1cu2du_broken_for_plot.json"},
    "fixed": {"cu_widen": 20000, "du_widen": 60, "out": f"{CLEAR}/gnuradio_1cu2du_fixed_for_plot.json"},
}

with open(f"{CLEAR}/ndu_beta1_per_split.json") as f:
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


def dynamic_alpha_series(scores, mu, sigma, svr):
    roll_mean = pd.Series(scores).rolling(ROLL_WINDOW, min_periods=1).mean().values
    shift_est = np.clip((roll_mean - mu) / (sigma + 1e-9), 0.0, SHIFT_GRID[-1])
    alpha_t = np.clip(svr.predict(shift_est.reshape(-1, 1)), 0.02, 0.6)
    return ewma_smooth_variable(scores, alpha_t)


def downsample(arr, max_n=600):
    arr = np.asarray(arr, dtype=float)
    n = len(arr)
    if n <= max_n:
        return arr.tolist()
    idx = np.linspace(0, n - 1, max_n).astype(int)
    return arr[idx].tolist()


slice_features = make_slice_features(BETA1_PER_SPLIT[HELD_OUT])
ckpt = torch.load(f"{CKPT_DIR}/normfix_model_ckpt_test_{HELD_OUT}.pt", map_location="cpu")
raw_streams = [dict(zip(["cu", "du", "block_id"], load_npz(slice_features, TRAIN_BASE_DIR, t))) for t in TRAIN_TOPOS]
bundle = fit_bundle(raw_streams, [], [], version="v0")
model = CalibratedTopoAR(cu_dim=ckpt["cu_dim"], du_dim=ckpt["du_dim"], embed_dim=ckpt["embed_dim"]).to(DEVICE)
model.load_state_dict(ckpt["state_dict"])

pooled_cu, pooled_du = [], []
for t, raw in zip(TRAIN_TOPOS, raw_streams):
    cu_s, du_s, _, _ = transform_stream(bundle, raw["cu"], raw["du"], raw["block_id"])
    n_total = len(cu_s); n_fit = n_total - int(round(CAL_FRAC * n_total))
    cu_sq, du_sq = phase_infer(model, cu_s[n_fit:], du_s[n_fit:])
    pooled_cu.append(cu_sq[COLD_START_K:])
    pooled_du.append(du_sq[COLD_START_K:].reshape(-1, du_sq.shape[-1]))

cu_sqerr_pool_raw = np.concatenate(pooled_cu, axis=0)
cu_fn_pool_base = feat_norm_calibrated(cu_sqerr_pool_raw)
du_sqerr_pool_raw = np.concatenate(pooled_du, axis=0)
du_fn_pool_base = feat_norm_calibrated(du_sqerr_pool_raw)

topo_cfg = bd_orig.TOPOLOGY_REGISTRY[HELD_OUT]
cu_id, du_ids, pci_ids = topo_cfg["cu_id"], topo_cfg["du_ids"], topo_cfg["pci_ids"]

eval_raw_cache = {}
def get_raw_eval(entity_file_id, stress):
    key = (entity_file_id, stress)
    if key in eval_raw_cache:
        return eval_raw_cache[key]
    path = f"{NEW_CSV_DIR}/test_{entity_file_id}_{stress}_rep1.csv"
    df = pd.read_csv(path); cols = df.columns.tolist()
    cu_cols = bd_orig.get_cu_columns(cu_id, cols)
    cu_raw = df[cu_cols].fillna(0.0).astype(np.float32).values
    du_raw_list = [df[bd_orig.get_du_columns(d, p, cols)].fillna(0.0).astype(np.float32).values
                   for d, p in zip(du_ids, pci_ids)]
    du_raw = np.stack(du_raw_list, axis=1)
    lbl = df[f"{entity_file_id}_stressType"].fillna(0).astype(int).values
    cu_feat, du_feat = slice_features(cu_raw, du_raw)
    block_id = np.zeros(len(cu_feat), dtype=np.int64)
    cu_s, du_s, _, _ = transform_stream(bundle, cu_feat, du_feat, block_id)
    cu_sqerr, du_sqerr = phase_infer(model, cu_s, du_s)
    start = COLD_START_K
    lbl_ev = (lbl[start + 1:] == STYPE_NUM[stress]).astype(int)
    result = (cu_sqerr[start:], du_sqerr[start:], lbl_ev)
    eval_raw_cache[key] = result
    return result


for cfg_name, cfg in CONFIGS.items():
    cu_widen, du_widen = cfg["cu_widen"], cfg["du_widen"]
    print(f"\n=== config={cfg_name} (cu_widen={cu_widen}, du_widen={du_widen}) ===")

    cu_fn_pool = cu_fn_pool_base.copy(); cu_fn_pool[MEM_BYTES_IDX] *= cu_widen
    cu_scores_pool = lift_score(cu_sqerr_pool_raw, cu_fn_pool)
    du_fn_pool = du_fn_pool_base.copy(); du_fn_pool[MEM_BYTES_IDX] *= du_widen
    du_scores_pool = lift_score(du_sqerr_pool_raw, du_fn_pool)

    i = 0; cu_per_topo_eps = {}
    for t, cu_sq in zip(TRAIN_TOPOS, pooled_cu):
        n = len(cu_sq)
        pick = ndt.select_threshold(ndt.ewma_smooth(cu_scores_pool[i:i + n], alpha=BASE_ALPHA), z_values=Z_VALUES)
        cu_per_topo_eps[t] = pick["eps"]; i += n
    cu_eps = float(np.mean(list(cu_per_topo_eps.values())))

    du_per_topo_eps = {}
    for t, du_sq in zip(TRAIN_TOPOS, pooled_du):
        du_fn_t = feat_norm_calibrated(du_sq); du_fn_t[MEM_BYTES_IDX] *= du_widen
        du_scores_t = lift_score(du_sq, du_fn_t)
        pick = ndt.select_threshold(ndt.ewma_smooth(du_scores_t, alpha=BASE_ALPHA), z_values=Z_VALUES)
        du_per_topo_eps[t] = pick["eps"]
    du_eps = float(np.mean(list(du_per_topo_eps.values())))

    cu_svr, cu_mu, cu_sigma = simulate_and_train_svr(cu_scores_pool, np.random.default_rng(42))
    du_svr, du_mu, du_sigma = simulate_and_train_svr(du_scores_pool, np.random.default_rng(43))

    rows = []
    for stress in STRESS_ORDER:
        cu_sqerr, _, lbl_ev = get_raw_eval(cu_id, stress)
        scores = lift_score(cu_sqerr, cu_fn_pool)
        smoothed_adapt = dynamic_alpha_series(scores, cu_mu, cu_sigma, cu_svr)
        m = metrics((smoothed_adapt > cu_eps).astype(int), lbl_ev)
        rows.append({"entity": "cu", "stress": stress, "eps": cu_eps,
                     "f1": m["f1"], "tp": m["tp"], "fp": m["fp"], "fn": m["fn"], "n": len(scores),
                     "score": downsample(smoothed_adapt), "label": downsample(lbl_ev)})
        print(f"CU {stress}: F1={m['f1']:.3f} fp={m['fp']}")

    for du_slot, du_id in enumerate(du_ids):
        my_idx = du_ids.index(du_id)
        for stress in STRESS_ORDER:
            _, du_sqerr, lbl_ev = get_raw_eval(du_id, stress)
            scores = lift_score(du_sqerr[:, my_idx, :], du_fn_pool)
            smoothed_adapt = dynamic_alpha_series(scores, du_mu, du_sigma, du_svr)
            m = metrics((smoothed_adapt > du_eps).astype(int), lbl_ev)
            rows.append({"entity": f"du{du_slot}", "stress": stress, "eps": du_eps,
                         "f1": m["f1"], "tp": m["tp"], "fp": m["fp"], "fn": m["fn"], "n": len(scores),
                         "score": downsample(smoothed_adapt), "label": downsample(lbl_ev)})
            print(f"DU{du_slot} {stress}: F1={m['f1']:.3f} fp={m['fp']}")

    with open(cfg["out"], "w") as f:
        json.dump({"rows": rows}, f)
    print(f"saved -> {cfg['out']}")

print("\nDONE")

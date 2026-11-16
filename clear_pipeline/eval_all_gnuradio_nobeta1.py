"""Same ablation as eval_all_newreg_nobeta1.py (beta1 N_DU-correction REMOVED
entirely, applied consistently to both training-scaler-fit data and test
data) but for the ORIGINAL-registry gnuradio/varying-UE collections:
test_csv_gnuradio_1cu{1,2,3,4}du_11gb. ALL feat_norm widening factors also
set to 1 (disabled) -- this is the clean, no-patches-at-all baseline, same
spirit as the new-registry sweep. Evaluates CU + every collected DU for each
collection. Checkpoints loaded once and reused where shared (cu0_du0du1
backs both 1cu1du and 1cu2du).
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
OUT_JSON = f"{CLEAR}/eval_all_gnuradio_nobeta1_results.json"

ALL_SMALL_TOPOS = ["cu1_du2", "cu0_du0du1", "cu2_du3du4du5", "cu3_du6du7du8du9"]

# (collection_dir, held_out_checkpoint, cu_id, du_ids, pci_ids)
COLLECTIONS = [
    ("1cu1du", f"{DATA_DIR}/test_csv_gnuradio_1cu1du_11gb", "cu0_du0du1", "srscu0", ["srsdu0"], [1]),
    ("1cu2du", f"{DATA_DIR}/test_csv_gnuradio_1cu2du_11gb", "cu0_du0du1", "srscu0", ["srsdu0", "srsdu1"], [1, 2]),
    ("1cu3du", f"{DATA_DIR}/test_csv_gnuradio_1cu3du_11gb", "cu2_du3du4du5", "srscu0", ["srsdu0", "srsdu1", "srsdu2"], [1, 2, 3]),
    ("1cu4du", f"{DATA_DIR}/test_csv_gnuradio_1cu4du_11gb", "cu3_du6du7du8du9", "srscu0", ["srsdu0", "srsdu1", "srsdu2", "srsdu3"], [1, 2, 3, 4]),
]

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


def impute(arr, idx, eps=1e-6):
    arr = arr.copy()
    for t in range(1, len(arr)):
        if arr.ndim == 2:
            g = arr[t, idx] < eps; arr[t, idx] = np.where(g, arr[t - 1, idx], arr[t, idx])
        else:
            g = arr[t, :, idx] < eps; arr[t, :, idx] = np.where(g, arr[t - 1, :, idx], arr[t, :, idx])
    return arr


def slice_features_nobeta1(cu_raw, du_raw):
    cu = cu_raw.astype(np.float32).copy(); du = du_raw.astype(np.float32).copy()
    N_DU = du.shape[1]
    cu[:, 5] = cu[:, 5] / N_DU; cu[:, 6] = cu[:, 6] / N_DU
    cu = cu[:, CU_FEAT_SLICE]; du = du[:, :, DU_FEAT_SLICE]
    cu = impute(cu, CU_IRATE_IDX); du = impute(du, DU_IRATE_IDX)
    # beta1 N_DU-correction REMOVED entirely (ablation)
    tx, rx = cu[:, 3:4], cu[:, 4:5]
    cu = np.concatenate([cu, tx - rx, tx / (rx + 1e-6)], axis=1)
    dtx, drx = du[:, :, 4:5], du[:, :, 5:6]
    du = np.concatenate([du, dtx - drx, dtx / (drx + 1e-6)], axis=2)
    return cu, du


def load_npz(base_dir, topo):
    z = dict(np.load(f"{base_dir}/{topo}_stress3/train.npz"))
    cu, du = slice_features_nobeta1(z["cu"], z["du"])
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


ckpt_cache = {}

def get_ckpt_bundle(held_out):
    if held_out in ckpt_cache:
        return ckpt_cache[held_out]
    train_topos = [t for t in ALL_SMALL_TOPOS if t != held_out]
    ckpt = torch.load(f"{CKPT_DIR}/normfix_model_ckpt_test_{held_out}.pt", map_location="cpu")
    raw_streams = [dict(zip(["cu", "du", "block_id"], load_npz(TRAIN_BASE_DIR, t))) for t in train_topos]
    bundle = fit_bundle(raw_streams, [], [], version="v0")
    model = CalibratedTopoAR(cu_dim=ckpt["cu_dim"], du_dim=ckpt["du_dim"], embed_dim=ckpt["embed_dim"]).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])

    pooled_cu, pooled_du = [], []
    for t, raw in zip(train_topos, raw_streams):
        cu_s, du_s, _, _ = transform_stream(bundle, raw["cu"], raw["du"], raw["block_id"])
        n_total = len(cu_s); n_fit = n_total - int(round(CAL_FRAC * n_total))
        cu_sq, du_sq = phase_infer(model, cu_s[n_fit:], du_s[n_fit:])
        pooled_cu.append(cu_sq[COLD_START_K:])
        pooled_du.append(du_sq[COLD_START_K:].reshape(-1, du_sq.shape[-1]))

    cu_sqerr_pool = np.concatenate(pooled_cu, axis=0)
    cu_fn_pool = feat_norm_calibrated(cu_sqerr_pool)
    cu_scores_pool = lift_score(cu_sqerr_pool, cu_fn_pool)

    du_sqerr_pool = np.concatenate(pooled_du, axis=0)
    du_fn_pool = feat_norm_calibrated(du_sqerr_pool)
    du_scores_pool = lift_score(du_sqerr_pool, du_fn_pool)

    i = 0; cu_per_topo_eps = {}
    for t, cu_sq in zip(train_topos, pooled_cu):
        n = len(cu_sq)
        pick = ndt.select_threshold(ndt.ewma_smooth(cu_scores_pool[i:i + n], alpha=BASE_ALPHA), z_values=Z_VALUES)
        cu_per_topo_eps[t] = pick["eps"]; i += n
    cu_eps = float(np.mean(list(cu_per_topo_eps.values())))

    du_per_topo_eps = {}
    for t, du_sq in zip(train_topos, pooled_du):
        du_fn_t = feat_norm_calibrated(du_sq)
        du_scores_t = lift_score(du_sq, du_fn_t)
        pick = ndt.select_threshold(ndt.ewma_smooth(du_scores_t, alpha=BASE_ALPHA), z_values=Z_VALUES)
        du_per_topo_eps[t] = pick["eps"]
    du_eps = float(np.mean(list(du_per_topo_eps.values())))

    cu_svr, cu_mu, cu_sigma = simulate_and_train_svr(cu_scores_pool, np.random.default_rng(42))
    du_svr, du_mu, du_sigma = simulate_and_train_svr(du_scores_pool, np.random.default_rng(43))

    out = dict(bundle=bundle, model=model, cu_fn_pool=cu_fn_pool, du_fn_pool=du_fn_pool,
               cu_eps=cu_eps, cu_mu=cu_mu, cu_sigma=cu_sigma, cu_svr=cu_svr,
               du_eps=du_eps, du_mu=du_mu, du_sigma=du_sigma, du_svr=du_svr)
    ckpt_cache[held_out] = out
    print(f"  [{held_out}] cu_eps={cu_eps:.2f} du_eps={du_eps:.2f}")
    return out


results = {}
for name, csv_dir, held_out, cu_id, du_ids, pci_ids in COLLECTIONS:
    print(f"\n{'='*95}\n{name}  ckpt={held_out}  (beta1 REMOVED, no feat_norm widening)\n{'='*95}")
    c = get_ckpt_bundle(held_out)
    bundle, model = c["bundle"], c["model"]
    cu_fn_pool, du_fn_pool = c["cu_fn_pool"], c["du_fn_pool"]
    cu_eps, cu_mu, cu_sigma, cu_svr = c["cu_eps"], c["cu_mu"], c["cu_sigma"], c["cu_svr"]
    du_eps, du_mu, du_sigma, du_svr = c["du_eps"], c["du_mu"], c["du_sigma"], c["du_svr"]

    coll_result = {"cu": {}}
    for stress in STRESS_ORDER:
        path = f"{csv_dir}/test_{cu_id}_{stress}_rep1.csv"
        df = pd.read_csv(path); cols = df.columns.tolist()
        cu_cols = bd_orig.get_cu_columns(cu_id, cols)
        cu_raw = df[cu_cols].fillna(0.0).astype(np.float32).values
        du_raw = np.stack([df[bd_orig.get_du_columns(d, p, cols)].fillna(0.0).astype(np.float32).values
                            for d, p in zip(du_ids, pci_ids)], axis=1)
        lbl = df[f"{cu_id}_stressType"].fillna(0).astype(int).values
        cu_feat, du_feat = slice_features_nobeta1(cu_raw, du_raw)
        block_id = np.zeros(len(cu_feat), dtype=np.int64)
        cu_s, du_s, _, _ = transform_stream(bundle, cu_feat, du_feat, block_id)
        cu_sqerr, _ = phase_infer(model, cu_s, du_s)
        start = COLD_START_K
        lbl_ev = (lbl[start + 1:] == STYPE_NUM[stress]).astype(int)
        scores = lift_score(cu_sqerr[start:], cu_fn_pool)
        smoothed = dynamic_alpha_series(scores, cu_mu, cu_sigma, cu_svr)
        m = metrics((smoothed > cu_eps).astype(int), lbl_ev)
        coll_result["cu"][stress] = {"f1": m["f1"], "tp": m["tp"], "fp": m["fp"], "fn": m["fn"]}
        print(f"  CU {stress}: F1={m['f1']:.3f} (tp={m['tp']} fp={m['fp']} fn={m['fn']})")

    for du_slot, du_id in enumerate(du_ids):
        du_key = f"du{du_slot}"
        coll_result[du_key] = {}
        for stress in STRESS_ORDER:
            path = f"{csv_dir}/test_{du_id}_{stress}_rep1.csv"
            df = pd.read_csv(path); cols = df.columns.tolist()
            cu_cols = bd_orig.get_cu_columns(cu_id, cols)
            cu_raw = df[cu_cols].fillna(0.0).astype(np.float32).values
            du_raw = np.stack([df[bd_orig.get_du_columns(d, p, cols)].fillna(0.0).astype(np.float32).values
                                for d, p in zip(du_ids, pci_ids)], axis=1)
            lbl = df[f"{du_id}_stressType"].fillna(0).astype(int).values
            cu_feat, du_feat = slice_features_nobeta1(cu_raw, du_raw)
            block_id = np.zeros(len(cu_feat), dtype=np.int64)
            cu_s, du_s, _, _ = transform_stream(bundle, cu_feat, du_feat, block_id)
            _, du_sqerr = phase_infer(model, cu_s, du_s)
            start = COLD_START_K
            lbl_ev = (lbl[start + 1:] == STYPE_NUM[stress]).astype(int)
            my_idx = du_ids.index(du_id)
            scores = lift_score(du_sqerr[start:, my_idx, :], du_fn_pool)
            smoothed = dynamic_alpha_series(scores, du_mu, du_sigma, du_svr)
            m = metrics((smoothed > du_eps).astype(int), lbl_ev)
            coll_result[du_key][stress] = {"f1": m["f1"], "tp": m["tp"], "fp": m["fp"], "fn": m["fn"]}
            print(f"  {du_key.upper()} {stress}: F1={m['f1']:.3f} (tp={m['tp']} fp={m['fp']} fn={m['fn']})")

    results[name] = coll_result

with open(OUT_JSON, "w") as f:
    json.dump(results, f, indent=1)
print(f"\nsaved -> {OUT_JSON}")
print("DONE")

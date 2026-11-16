"""Sweep CU-side mem_bytes feat_norm widening factor for the "new registry"
(1/4/7/10-DU) model, same methodology/fix as the gnuradio CU fix this
session: widen ONLY the scoring-side feat_norm divisor for mem_bytes
(post-inference, never the model's input scaler), evaluated against all 4
topologies' own LOO-diagonal case (CPU/MEM/NET), fixed-eps F1 only (no SVR
adaptive, for speed). Read-only, prints a grid; does not write files.
"""
import sys, json
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline")
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/src")

import numpy as np
import pandas as pd
import torch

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

TOPOS = ["cu1_du2", "cu3_du6du7du8du9", "cu0_7du", "cu0_10du"]
NDU = {"cu1_du2": 1, "cu3_du6du7du8du9": 4, "cu0_7du": 7, "cu0_10du": 10}
CSV_DIR_PER_TOPO = {
    "cu1_du2": f"{DATA_DIR}/test_csv_1cu1du_norestart_11gb",
    "cu3_du6du7du8du9": f"{DATA_DIR}/test_csv_1cu4du_norestart_11gb",
    "cu0_7du": f"{DATA_DIR}/test_csv_1cu7du_norestart_11gb",
    "cu0_10du": f"{DATA_DIR}/test_csv_1cu10du_norestart_11gb",
}

Z_VALUES = np.arange(2.5, 20.01, 0.5)
BASE_ALPHA = 0.05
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
FACTORS = [1, 100, 500, 1000, 3000, 5000, 8000, 12000, 20000, 30000, 50000, 100000]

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


# precompute, per held-out topology: model, bundle, pooled cu sqerr (unwidened), raw eval sqerr per stress
PREP = {}
for held_out in TOPOS:
    train_topos = [t for t in TOPOS if t != held_out]
    slice_features = make_slice_features(BETA1_PER_SPLIT[held_out])
    ckpt = torch.load(f"{CKPT_DIR}/normfix_model_ckpt_test_{held_out}.pt", map_location="cpu")
    raw_streams = [dict(zip(["cu", "du", "block_id"], load_npz(slice_features, TRAIN_BASE_DIR, t))) for t in train_topos]
    bundle = fit_bundle(raw_streams, [], [], version="v0")
    model = CalibratedTopoAR(cu_dim=ckpt["cu_dim"], du_dim=ckpt["du_dim"], embed_dim=ckpt["embed_dim"]).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])

    pooled_cu = []
    for t, raw in zip(train_topos, raw_streams):
        cu_s, du_s, _, _ = transform_stream(bundle, raw["cu"], raw["du"], raw["block_id"])
        n_total = len(cu_s); n_fit = n_total - int(round(CAL_FRAC * n_total))
        cu_sq, _ = phase_infer(model, cu_s[n_fit:], du_s[n_fit:])
        pooled_cu.append(cu_sq[COLD_START_K:])
    cu_sqerr_pool_raw = np.concatenate(pooled_cu, axis=0)
    cu_fn_pool_base = feat_norm_calibrated(cu_sqerr_pool_raw)

    n = NDU[held_out]
    cu_id, du_ids, pci_ids, csv_dir = "srscu0", [f"srsdu{j}" for j in range(n)], list(range(1, n + 1)), CSV_DIR_PER_TOPO[held_out]
    eval_raw = {}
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
        eval_raw[stress] = (cu_sqerr[start:], lbl_ev)

    PREP[held_out] = {"pooled_cu": pooled_cu, "cu_sqerr_pool_raw": cu_sqerr_pool_raw,
                       "cu_fn_pool_base": cu_fn_pool_base, "eval_raw": eval_raw, "train_topos": train_topos}
    print(f"prepped {held_out}")

print()
for factor in FACTORS:
    line = f"factor={factor:>7}  "
    for held_out in TOPOS:
        p = PREP[held_out]
        cu_fn_pool = p["cu_fn_pool_base"].copy(); cu_fn_pool[MEM_BYTES_IDX] *= factor
        cu_scores_pool = lift_score(p["cu_sqerr_pool_raw"], cu_fn_pool)
        i = 0; per_topo_eps = {}
        for t, cu_sq in zip(p["train_topos"], p["pooled_cu"]):
            n = len(cu_sq)
            pick = ndt.select_threshold(ndt.ewma_smooth(cu_scores_pool[i:i + n], alpha=BASE_ALPHA), z_values=Z_VALUES)
            per_topo_eps[t] = pick["eps"]; i += n
        cu_eps = float(np.mean(list(per_topo_eps.values())))

        f1s = []
        for stress in STRESS_ORDER:
            cu_sqerr, lbl_ev = p["eval_raw"][stress]
            scores = lift_score(cu_sqerr, cu_fn_pool)
            smoothed = ndt.ewma_smooth(scores, alpha=BASE_ALPHA)
            m = metrics((smoothed > cu_eps).astype(int), lbl_ev)
            f1s.append(m["f1"])
        line += f"{held_out}:{'/'.join(f'{v:.2f}' for v in f1s)}  "
    print(line)

print("\nDONE")

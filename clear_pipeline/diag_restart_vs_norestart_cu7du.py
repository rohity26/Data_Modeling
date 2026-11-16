"""Why does cu0_7du's NORMAL-phase score sit above threshold on the
no-restart collection but not on either with-restart collection, even though
raw mem_bytes LEVEL looked similar across all three (per the earlier metric
plot)? Two questions:
  (A) Per-CU-feature attribution on NORMAL-phase rows only: mean(sqerr)/feat_norm
      per feature, for each collection -- confirms which feature is the
      outlier and by how much.
  (B) Is it really the LEVEL (mean raw value), or the step-to-step NOISE
      (first-difference variance) that differs? Compares both, against the
      training cal-split's own mem_bytes behaviour (what feat_norm was
      actually calibrated against).
Read-only, no fix applied (widen=1 everywhere, matches the just-run eval).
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
import ndt_threshold as ndt

CLEAR = "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline"
DATA_DIR = f"{CLEAR}/data_input"
TRAIN_BASE_DIR = f"{CLEAR}/CU_1_4_7_10_STRESS"
CKPT_DIR = f"{CLEAR}/model_1_4_7_10_normcorrected"
BETA1_FILE = f"{CLEAR}/ndu_beta1_per_split_new_registry.json"

HELD_OUT = "cu0_7du"
ALL_NEW_TOPOS = ["cu1_du2", "cu3_du6du7du8du9", "cu0_7du", "cu0_10du"]
TRAIN_TOPOS = [t for t in ALL_NEW_TOPOS if t != HELD_OUT]
N_DU = 7

CU_FEAT_SLICE = [0, 1, 2, 5, 6]
CU_IRATE_IDX = [0, 3, 4]
DU_IRATE_IDX = [0, 3, 4, 5]
DU_FEAT_SLICE = [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20,
                 26, 27, 28, 29, 30, 31, 32, 33, 35]
WINDOW_LEN = 64; COLD_START_K = WINDOW_LEN; CAL_FRAC = 0.2
DEVICE = "cpu"
CU_FEAT_NAMES = ["cpu", "mem_pct", "mem_bytes", "net_tx", "net_rx", "net_diff", "net_ratio"]

CSV_DIRS = {
    "restart: test_csv_1cu7du": f"{DATA_DIR}/test_csv_1cu7du",
    "restart: test_csv_1cu7du_11gb_all": f"{DATA_DIR}/test_csv_1cu7du_11gb_all",
    "NOrestart: test_csv_1cu7du_norestart_11gb": f"{DATA_DIR}/test_csv_1cu7du_norestart_11gb",
}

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


slice_features = make_slice_features(BETA1_PER_SPLIT[HELD_OUT])
ckpt = torch.load(f"{CKPT_DIR}/normfix_model_ckpt_test_{HELD_OUT}.pt", map_location="cpu")
raw_streams = [dict(zip(["cu", "du", "block_id"], load_npz(slice_features, TRAIN_BASE_DIR, t))) for t in TRAIN_TOPOS]
bundle = fit_bundle(raw_streams, [], [], version="v0")
model = CalibratedTopoAR(cu_dim=ckpt["cu_dim"], du_dim=ckpt["du_dim"], embed_dim=ckpt["embed_dim"]).to(DEVICE)
model.load_state_dict(ckpt["state_dict"])

# ---- training cal-split: feat_norm + the mem_bytes behaviour it was calibrated against ----
pooled_cu, pooled_cu_s = [], []
for t, raw in zip(TRAIN_TOPOS, raw_streams):
    cu_s, du_s, _, _ = transform_stream(bundle, raw["cu"], raw["du"], raw["block_id"])
    n_total = len(cu_s); n_fit = n_total - int(round(CAL_FRAC * n_total))
    cu_sq, _ = phase_infer(model, cu_s[n_fit:], du_s[n_fit:])
    pooled_cu.append(cu_sq[COLD_START_K:])
    pooled_cu_s.append(cu_s[n_fit:][COLD_START_K + 1:])  # scaled mem_bytes stream aligned to cu_sq
cu_sqerr_pool = np.concatenate(pooled_cu, axis=0)
cu_fn_pool = feat_norm_calibrated(cu_sqerr_pool)
cu_s_train_cal = np.concatenate(pooled_cu_s, axis=0)

print(f"feat_norm (CU, no fix): " + ", ".join(f"{n}={v:.4g}" for n, v in zip(CU_FEAT_NAMES, cu_fn_pool)))
mb_idx = 2
train_mb_scaled = cu_s_train_cal[:, mb_idx]
train_mb_diff = np.diff(train_mb_scaled)
print(f"\nTRAIN cal-split mem_bytes (SCALED, what feat_norm was calibrated against):")
print(f"  level:  mean={train_mb_scaled.mean():.4f}  std={train_mb_scaled.std():.4f}")
print(f"  step-to-step |diff|: mean={np.abs(train_mb_diff).mean():.5f}  std={train_mb_diff.std():.5f}  max={np.abs(train_mb_diff).max():.4f}")

cu_id, du_ids, pci_ids = "srscu0", [f"srsdu{j}" for j in range(N_DU)], list(range(1, N_DU + 1))

print(f"\n{'='*100}\nPer-feature NORMAL-phase attribution (CU, MEM-stress file) -- mean(sqerr)/feat_norm\n{'='*100}")
for label, csv_dir in CSV_DIRS.items():
    path = f"{csv_dir}/test_{cu_id}_MEM_rep1.csv"
    df = pd.read_csv(path); cols = df.columns.tolist()
    cu_cols = bd_new.get_cu_columns(cu_id, cols)
    cu_raw = df[cu_cols].fillna(0.0).astype(np.float32).values
    du_raw_list = [df[bd_new.get_du_columns(d, p, cols)].fillna(0.0).astype(np.float32).values
                   for d, p in zip(du_ids, pci_ids)]
    du_raw = np.stack(du_raw_list, axis=1)
    phase = df["phase"].values
    cu_feat, du_feat = slice_features(cu_raw, du_raw)
    block_id = np.zeros(len(cu_feat), dtype=np.int64)
    cu_s, du_s, _, _ = transform_stream(bundle, cu_feat, du_feat, block_id)
    cu_sqerr, _ = phase_infer(model, cu_s, du_s)
    start = COLD_START_K
    phase_ev = phase[start + 1:]
    normal_mask = (phase_ev == "NORMAL")

    sqerr_normal = cu_sqerr[start:][normal_mask]
    ratio = sqerr_normal.mean(axis=0) / cu_fn_pool
    top = CU_FEAT_NAMES[int(np.argmax(ratio))]
    print(f"\n{label}  (n_normal={normal_mask.sum()})")
    print("  " + ", ".join(f"{n}={r:.3f}x" for n, r in zip(CU_FEAT_NAMES, ratio)) + f"   <- top: {top}")

    # raw + scaled mem_bytes behaviour on these NORMAL rows
    mb_scaled_normal = cu_s[start:][1:][normal_mask][:, mb_idx] if len(cu_s[start:][1:]) == len(normal_mask) else None
    mb_raw_normal = cu_feat[start:][1:][normal_mask][:, mb_idx] if mb_scaled_normal is not None else None
    if mb_scaled_normal is not None:
        d = np.diff(mb_scaled_normal)
        print(f"  mem_bytes SCALED (normal rows): level mean={mb_scaled_normal.mean():.4f} std={mb_scaled_normal.std():.4f}"
              f"  |  step |diff| mean={np.abs(d).mean():.5f} std={d.std():.5f} max={np.abs(d).max():.4f}")
        print(f"  mem_bytes RAW GiB (normal rows): mean={mb_raw_normal.mean()/1073741824:.4f}  std={mb_raw_normal.std()/1073741824:.6f}")

print("\nDONE")

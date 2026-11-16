"""Sweep CU-side and DU-side mem_bytes feat_norm widening factors jointly,
evaluated against BOTH the 1cu1du gnuradio collection (DU0 only, CU previously
fine) and the new 1cu2du gnuradio collection (CU + DU0 + DU1, both CU and DU1
newly found broken by the same mem_bytes pathology). Uses fixed-eps F1 only
(no SVR adaptive, for speed) -- same eps/mu/sigma/model/bundle pipeline as
eval_gnuradio_1cu2du.py. Read-only, prints a grid; does not write files.
"""
import sys, json
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline")
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/src")

import numpy as np
import pandas as pd
import torch

import build_dataset as bd_orig
from preprocess import fit_bundle, transform_stream
from model_calibrated import CalibratedTopoAR, feat_norm_calibrated
from scoring import lift_score
import ndt_threshold as ndt

CLEAR = "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline"
DATA_DIR = f"{CLEAR}/data_input"
TRAIN_BASE_DIR = f"{CLEAR}/CU_DL_UDP_STRESS"
CKPT_DIR = f"{CLEAR}/model_DLUDP_NET_normcorrected"
DIR_1CU1DU = f"{DATA_DIR}/test_csv_gnuradio_1cu1du_11gb"
DIR_1CU2DU = f"{DATA_DIR}/test_csv_gnuradio_1cu2du_11gb"

HELD_OUT = "cu0_du0du1"
ALL_SMALL_TOPOS = ["cu1_du2", "cu0_du0du1", "cu2_du3du4du5", "cu3_du6du7du8du9"]
TRAIN_TOPOS = [t for t in ALL_SMALL_TOPOS if t != HELD_OUT]

BASE_ALPHA = 0.05
CU_FEAT_SLICE = [0, 1, 2, 5, 6]
CU_IRATE_IDX = [0, 3, 4]
DU_IRATE_IDX = [0, 3, 4, 5]
DU_FEAT_SLICE = [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20,
                 26, 27, 28, 29, 30, 31, 32, 33, 35]
WINDOW_LEN = 64; COLD_START_K = WINDOW_LEN; CAL_FRAC = 0.2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
STYPE_NUM = {"CPU": 1, "MEM": 2, "NET": 3}
STRESS_ORDER = ["CPU", "MEM", "NET"]
Z_VALUES = np.arange(2.5, 20.01, 0.5)
MEM_BYTES_IDX = 2

CU_FACTORS = [1, 20, 50, 100, 200, 500, 1000, 5000, 20000, 100000]
DU_FACTORS = [1, 20, 40, 60, 80, 100, 150, 200]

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

# cache raw eval data for every (dir, entity, stress) so we only run the model once
eval_cache = {}
def get_eval(csv_dir, entity_file_id, stress):
    key = (csv_dir, entity_file_id, stress)
    if key in eval_cache:
        return eval_cache[key]
    path = f"{csv_dir}/test_{entity_file_id}_{stress}_rep1.csv"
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
    eval_cache[key] = result
    return result


CU_EVAL_JOBS = [(DIR_1CU1DU, cu_id, s) for s in STRESS_ORDER] + [(DIR_1CU2DU, cu_id, s) for s in STRESS_ORDER]
DU0_EVAL_JOBS = [(DIR_1CU1DU, du_ids[0], s) for s in STRESS_ORDER] + [(DIR_1CU2DU, du_ids[0], s) for s in STRESS_ORDER]
DU1_EVAL_JOBS = [(DIR_1CU2DU, du_ids[1], s) for s in STRESS_ORDER]

print("=== CU factor sweep (DU untouched by construction) ===")
for cu_factor in CU_FACTORS:
    cu_fn = cu_fn_pool_base.copy(); cu_fn[MEM_BYTES_IDX] *= cu_factor
    cu_scores_pool = lift_score(cu_sqerr_pool_raw, cu_fn)
    i = 0; per_topo_eps = {}
    for t, cu_sq in zip(TRAIN_TOPOS, pooled_cu):
        n = len(cu_sq)
        pick = ndt.select_threshold(ndt.ewma_smooth(cu_scores_pool[i:i+n], alpha=BASE_ALPHA), z_values=Z_VALUES)
        per_topo_eps[t] = pick["eps"]; i += n
    cu_eps = float(np.mean(list(per_topo_eps.values())))

    line = f"[CU] factor={cu_factor:>7}  eps={cu_eps:8.2f}  "
    for csv_dir, entity, stress in CU_EVAL_JOBS:
        cu_sqerr, _, lbl_ev = get_eval(csv_dir, entity, stress)
        scores = lift_score(cu_sqerr, cu_fn)
        smoothed = ndt.ewma_smooth(scores, alpha=BASE_ALPHA)
        m = metrics((smoothed > cu_eps).astype(int), lbl_ev)
        tag = "1du" if csv_dir == DIR_1CU1DU else "2du"
        line += f"{tag}-{stress}:F1={m['f1']:.3f}(fp={m['fp']}) "
    print(line)

print("\n=== DU factor sweep (shared across DU0+DU1; CU untouched by construction) ===")
for du_factor in DU_FACTORS:
    du_fn = du_fn_pool_base.copy(); du_fn[MEM_BYTES_IDX] *= du_factor
    du_scores_pool = lift_score(du_sqerr_pool_raw, du_fn)
    du_per_topo_eps = {}
    for t, du_sq in zip(TRAIN_TOPOS, pooled_du):
        du_fn_t = feat_norm_calibrated(du_sq); du_fn_t[MEM_BYTES_IDX] *= du_factor
        du_scores_t = lift_score(du_sq, du_fn_t)
        pick = ndt.select_threshold(ndt.ewma_smooth(du_scores_t, alpha=BASE_ALPHA), z_values=Z_VALUES)
        du_per_topo_eps[t] = pick["eps"]
    du_eps = float(np.mean(list(du_per_topo_eps.values())))

    line = f"[DU] factor={du_factor:>7}  eps={du_eps:8.2f}  "
    my_idx0 = du_ids.index(du_ids[0]); my_idx1 = du_ids.index(du_ids[1])
    for csv_dir, entity, stress in DU0_EVAL_JOBS:
        _, du_sqerr, lbl_ev = get_eval(csv_dir, entity, stress)
        scores = lift_score(du_sqerr[:, my_idx0, :], du_fn)
        smoothed = ndt.ewma_smooth(scores, alpha=BASE_ALPHA)
        m = metrics((smoothed > du_eps).astype(int), lbl_ev)
        tag = "1du" if csv_dir == DIR_1CU1DU else "2du"
        line += f"{tag}-DU0-{stress}:F1={m['f1']:.3f}(fp={m['fp']}) "
    for csv_dir, entity, stress in DU1_EVAL_JOBS:
        _, du_sqerr, lbl_ev = get_eval(csv_dir, entity, stress)
        scores = lift_score(du_sqerr[:, my_idx1, :], du_fn)
        smoothed = ndt.ewma_smooth(scores, alpha=BASE_ALPHA)
        m = metrics((smoothed > du_eps).astype(int), lbl_ev)
        line += f"DU1-{stress}:F1={m['f1']:.3f}(fp={m['fp']}) "
    print(line)

print("\nDONE")

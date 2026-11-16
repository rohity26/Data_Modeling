"""Feature-attribution diagnostic for eval_broker_1cu1du.py: for CU and DU0,
find which single engineered feature (after CU_FEAT_SLICE/DU_FEAT_SLICE +
derived tx-rx,tx/rx) is the argmax of the per-feature ratio sqerr/feat_norm
(exactly what lift_score max-pools over) at each timestep -- separately for
(a) true-positive timesteps (label==stress, correctly flagged or not) and
(b) false-positive timesteps during NORMAL phase that got flagged anomalous.
This pinpoints which metric is driving (or failing to drive) detection.

Read-only, reuses the exact same pipeline/thresholds as eval_broker_1cu1du.py.
"""
import sys, json
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline")
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/src")

import numpy as np
import pandas as pd
import torch
from collections import Counter

import build_dataset as bd_orig
from preprocess import fit_bundle, transform_stream
from model_calibrated import CalibratedTopoAR, feat_norm_calibrated
import ndt_threshold as ndt

CLEAR = "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline"
DATA_DIR = f"{CLEAR}/data_input"
TRAIN_BASE_DIR = f"{CLEAR}/CU_DL_UDP_STRESS"
CKPT_DIR = f"{CLEAR}/model_DLUDP_NET_normcorrected"
NEW_CSV_DIR = f"{DATA_DIR}/test_csv_gnuradio_1cu1du_11gb"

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

CU_NAMES = ["cpu", "mem_pct", "mem_bytes", "net_tx", "net_rx", "net_tx-rx", "net_tx/rx"]
DU_NAMES = ["cpu", "mem_pct", "mem_bytes", "fs_writes", "net_tx", "net_rx",
            "radio6", "radio7", "radio8", "radio9", "radio10", "radio11", "radio12",
            "radio13", "radio15", "radio16", "radio17", "radio18", "radio19",
            "radio25", "radio26", "radio27", "radio28", "radio29", "radio30", "radio31",
            "radio32", "radio34", "net_tx-rx", "net_tx/rx"]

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

cu_sqerr_pool = np.concatenate(pooled_cu, axis=0)
cu_fn_pool = feat_norm_calibrated(cu_sqerr_pool)
du_sqerr_pool = np.concatenate(pooled_du, axis=0)
du_fn_pool = feat_norm_calibrated(du_sqerr_pool)

topo_cfg = bd_orig.TOPOLOGY_REGISTRY[HELD_OUT]
cu_id, du_ids, pci_ids = topo_cfg["cu_id"], topo_cfg["du_ids"], topo_cfg["pci_ids"]
du0_id = du_ids[0]


def load_eval(entity_file_id, stress):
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
    return cu_sqerr[start:], du_sqerr[start:], lbl_ev


def attrib(sqerr, fn_pool, names, lbl_ev, eps, label):
    ratio = sqerr / fn_pool  # per-feature lift ratio
    score = ratio.max(axis=-1)
    argmax_idx = ratio.argmax(axis=-1)
    flagged = score > eps

    tp_mask = (lbl_ev == 1)
    fp_mask = (lbl_ev == 0) & flagged
    print(f"  [{label}] n={len(score)} stress_rows={tp_mask.sum()} flagged_total={flagged.sum()} "
          f"tp={int((flagged & tp_mask).sum())} fp={int(fp_mask.sum())} fn={int((~flagged & tp_mask).sum())}")
    if tp_mask.sum() > 0:
        c = Counter(argmax_idx[tp_mask])
        top = c.most_common(3)
        print(f"    argmax feature during STRESS rows: " + ", ".join(f"{names[i]}={n}/{tp_mask.sum()}" for i, n in top))
    if fp_mask.sum() > 0:
        c = Counter(argmax_idx[fp_mask])
        top = c.most_common(3)
        print(f"    argmax feature during FALSE-POSITIVE rows: " + ", ".join(f"{names[i]}={n}/{fp_mask.sum()}" for i, n in top))
    elif ((lbl_ev == 0)).sum() > 0 and flagged[lbl_ev == 0].sum() == 0:
        print("    no false positives on normal rows")


# need eps values (recompute same as eval_broker_1cu1du.py, z up to 30)
from scoring import lift_score
Z_VALUES = np.arange(2.5, 30.01, 0.5)
i = 0; cu_per_topo_eps = {}
for t, cu_sq in zip(TRAIN_TOPOS, pooled_cu):
    n = len(cu_sq)
    cu_scores_pool_t = lift_score(cu_sqerr_pool[i:i+n], cu_fn_pool)
    pick = ndt.select_threshold(ndt.ewma_smooth(cu_scores_pool_t, alpha=BASE_ALPHA), z_values=Z_VALUES)
    cu_per_topo_eps[t] = pick["eps"]; i += n
cu_eps = float(np.mean(list(cu_per_topo_eps.values())))

du_per_topo_eps = {}
for t, du_sq in zip(TRAIN_TOPOS, pooled_du):
    du_fn_t = feat_norm_calibrated(du_sq)
    du_scores_t = lift_score(du_sq, du_fn_t)
    pick = ndt.select_threshold(ndt.ewma_smooth(du_scores_t, alpha=BASE_ALPHA), z_values=Z_VALUES)
    du_per_topo_eps[t] = pick["eps"]
du_eps = float(np.mean(list(du_per_topo_eps.values())))

print(f"cu_eps={cu_eps:.2f}  du_eps={du_eps:.2f}\n")

print("=== CU (srscu0) ===")
for stress in STRESS_ORDER:
    cu_sqerr, _, lbl_ev = load_eval(cu_id, stress)
    attrib(cu_sqerr, cu_fn_pool, CU_NAMES, lbl_ev, cu_eps, f"CU {stress}")

print("\n=== DU0 (srsdu0) ===")
my_idx = du_ids.index(du0_id)
for stress in STRESS_ORDER:
    _, du_sqerr, lbl_ev = load_eval(du0_id, stress)
    attrib(du_sqerr[:, my_idx, :], du_fn_pool, DU_NAMES, lbl_ev, du_eps, f"DU0 {stress}")

print("\nDONE")

"""Generate score-vs-threshold time series (CU + every DU, all 3 stress types)
for the 4 original-registry checkpoints, true LOO (own held-out topology
only), on BOTH test collections:
  - "original": data_input/test_csv_dl_udp_2iface  (the project's original
    test set, used before the norestart collection existed)
  - "norestart": data_input/test_csv_4cu_norestart_11gb (fixed ~11Gb
    background traffic, no-restart collection)

Existing threshold = frozen percentile (p99.9 CU / p99.5 DU) on raw,
unsmoothed pooled calibration scores. NDT eps = z-sweep (z in [2.5, 20]) on
EWMA(alpha=0.05)-smoothed pooled calibration scores -- same conventions used
throughout this project. Both thresholds plotted as reference lines; the
raw score series itself is what's charted (log scale in the UI).

Read-only. Writes gen_metric_plot_data_results.json.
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
OUT_JSON = f"{CLEAR}/gen_metric_plot_data_results.json"

Z_VALUES = np.arange(2.5, 20.01, 0.5)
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

ALL_TOPOS = ["cu1_du2", "cu0_du0du1", "cu2_du3du4du5", "cu3_du6du7du8du9"]
NDU = {"cu1_du2": 1, "cu0_du0du1": 2, "cu2_du3du4du5": 3, "cu3_du6du7du8du9": 4}
TEST_DIRS = {
    "original":  f"{DATA_DIR}/test_csv_dl_udp_2iface",
    "norestart": f"{DATA_DIR}/test_csv_4cu_norestart_11gb",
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


def round_list(arr, nd=3):
    return [round(float(x), nd) for x in arr]


all_results = {}

for held_out in ALL_TOPOS:
    train_topos = [t for t in ALL_TOPOS if t != held_out]
    print(f"\n{'='*90}\nCheckpoint: {held_out}  (train={train_topos})\n{'='*90}")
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
    cu_fn_pool = feat_norm_calibrated(cu_sqerr_pool)
    cu_scores_pool = lift_score(cu_sqerr_pool, cu_fn_pool)
    cu_existing_thr = float(np.percentile(cu_scores_pool, 99.9))
    i = 0; cu_per_topo_eps = {}
    for t, cu_sq in zip(train_topos, pooled_cu):
        n = len(cu_sq)
        pick = ndt.select_threshold(ndt.ewma_smooth(cu_scores_pool[i:i + n], alpha=BASE_ALPHA), z_values=Z_VALUES)
        cu_per_topo_eps[t] = pick["eps"]; i += n
    cu_eps = float(np.mean(list(cu_per_topo_eps.values())))

    du_sqerr_pool = np.concatenate(pooled_du, axis=0)
    du_fn_pool = feat_norm_calibrated(du_sqerr_pool)
    du_scores_pool = lift_score(du_sqerr_pool, du_fn_pool)
    du_existing_thr = float(np.percentile(du_scores_pool, 99.5))
    du_per_topo_eps = {}
    for t, du_sq in zip(train_topos, pooled_du):
        du_fn_t = feat_norm_calibrated(du_sq)
        du_scores_t = lift_score(du_sq, du_fn_t)
        pick = ndt.select_threshold(ndt.ewma_smooth(du_scores_t, alpha=BASE_ALPHA), z_values=Z_VALUES)
        du_per_topo_eps[t] = pick["eps"]
    du_eps = float(np.mean(list(du_per_topo_eps.values())))

    topo_cfg = bd_orig.TOPOLOGY_REGISTRY[held_out]
    cu_id, du_ids, pci_ids = topo_cfg["cu_id"], topo_cfg["du_ids"], topo_cfg["pci_ids"]
    print(f"  cu_existing_thr={cu_existing_thr:.2f} cu_eps={cu_eps:.2f} | du_existing_thr={du_existing_thr:.2f} du_eps={du_eps:.2f}")

    topo_result = {
        "ndu": NDU[held_out], "du_ids": du_ids,
        "thresholds": {"cu_existing_thr": cu_existing_thr, "cu_eps": cu_eps,
                        "du_existing_thr": du_existing_thr, "du_eps": du_eps},
        "datasets": {},
    }

    for ds_name, csv_dir in TEST_DIRS.items():
        ds_entry = {"cu": {}, "du": {}}

        def score_cu(stress_name):
            path = f"{csv_dir}/test_{cu_id}_{stress_name}_rep1.csv"
            df = pd.read_csv(path); cols = df.columns.tolist()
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
            lbl_ev = (lbl[start + 1:] == STYPE_NUM[stress_name]).astype(int)
            scores = lift_score(cu_sqerr[start:], cu_fn_pool)
            return np.array(scores), lbl_ev

        def score_all_dus(stress_name):
            per_du = {}
            for du_id in du_ids:
                path = f"{csv_dir}/test_{du_id}_{stress_name}_rep1.csv"
                df = pd.read_csv(path); cols = df.columns.tolist()
                cu_cols = bd_orig.get_cu_columns(cu_id, cols)
                cu_raw = df[cu_cols].fillna(0.0).astype(np.float32).values
                du_raw_list = [df[bd_orig.get_du_columns(d, p, cols)].fillna(0.0).astype(np.float32).values
                               for d, p in zip(du_ids, pci_ids)]
                du_raw = np.stack(du_raw_list, axis=1)
                my_idx = du_ids.index(du_id)
                lbl = df[f"{du_id}_stressType"].fillna(0).astype(int).values
                cu_feat, du_feat = slice_features(cu_raw, du_raw)
                block_id = np.zeros(len(cu_feat), dtype=np.int64)
                cu_s, du_s, _, _ = transform_stream(bundle, cu_feat, du_feat, block_id)
                _, du_sqerr = phase_infer(model, cu_s, du_s)
                start = COLD_START_K
                lbl_ev = (lbl[start + 1:] == STYPE_NUM[stress_name]).astype(int)
                scores = lift_score(du_sqerr[start:, my_idx, :], du_fn_pool)
                per_du[du_id] = (np.array(scores), lbl_ev)
            return per_du

        for stress in STRESS_ORDER:
            scores, lbl = score_cu(stress)
            ds_entry["cu"][stress] = {"score": round_list(scores), "lbl": [int(x) for x in lbl]}
            per_du = score_all_dus(stress)
            ds_entry["du"].setdefault(stress, {})
            for du_id, (sc, lb) in per_du.items():
                ds_entry["du"][stress][du_id] = {"score": round_list(sc), "lbl": [int(x) for x in lb]}
            print(f"    [{ds_name}] {stress}: n_cu={len(scores)}  n_du_each=" +
                  ",".join(f"{len(v[0])}" for v in per_du.values()))

        topo_result["datasets"][ds_name] = ds_entry

    all_results[held_out] = topo_result

with open(OUT_JSON, "w") as f:
    json.dump(all_results, f)
print(f"\nsaved -> {OUT_JSON}")
print("DONE")

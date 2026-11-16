"""Option 1 test: SELF-calibrated scoring instead of a frozen baseline
inherited from the 3 training topologies.

For each test file (one stress type, one topology), the model's own
~600s NORMAL-phase segment (phase=="NORMAL") is used to compute feat_norm
and the NDT eps threshold FRESH, from that file alone -- not pooled from
training topologies at all. The same file's full sequence (normal + stress)
is then scored against that self-derived baseline. This directly tests
whether a deployment-adaptive baseline, rather than a correction patch,
fixes the varying-UE collapse -- including for multi-UE DUs, with NO
mem_bytes correction and NO DU radio-field correction applied anywhere.

The PCI-mapping fix (reading each DU's own real PCI set) is still applied,
since that's a correctness fix, not a normalization choice.

Simplification: the calibration window here (~500-600 rows) is far shorter
than the tens-of-thousands-of-rows pool used for the SVR-dynamic-alpha
method elsewhere in this project, which needs >=850 rows to construct its
synthetic shift blocks. So this test uses fixed alpha=0.05 EWMA (the base
NDT method), not the dynamic-alpha SVR -- isolating the question "does a
self-calibrated baseline fix this" from "does dynamic-alpha smoothing fix
this" (already answered: no, it doesn't, on its own).

Same 4 original-registry checkpoints, true LOO (own held-out topology
only). CU-level AND DU-level (per-DU, never averaged), all 3 stress types.
Read-only.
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
ROOT = "/home/cs26mtech02007/Rohit_data_modeling-2"
DATA_DIR = f"{CLEAR}/data_input"
TRAIN_BASE_DIR = f"{CLEAR}/CU_DL_UDP_STRESS"
CKPT_DIR = f"{CLEAR}/model_DLUDP_NET_normcorrected"
OUT_JSON = f"{CLEAR}/eval_varue_selfcal_results.json"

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


def selfcal_f1(sqerr, phase_aligned, lbl_ev):
    """sqerr: (N, dim) full-sequence raw squared error for one entity.
    phase_aligned: (N,) 'NORMAL'/'ANOMALY' strings, same alignment as sqerr.
    lbl_ev: (N,) 0/1 ground truth for this stress type."""
    normal_mask = phase_aligned == "NORMAL"
    feat_norm_self = feat_norm_calibrated(sqerr[normal_mask])
    scores_full = lift_score(sqerr, feat_norm_self)
    scores_normal = scores_full[normal_mask]
    smoothed_normal = ndt.ewma_smooth(scores_normal, alpha=BASE_ALPHA)
    pick = ndt.select_threshold(smoothed_normal, z_values=Z_VALUES)
    eps_self = pick["eps"]
    smoothed_full = ndt.ewma_smooth(scores_full, alpha=BASE_ALPHA)
    pred = (smoothed_full > eps_self).astype(int)
    f1 = metrics(pred, lbl_ev)["f1"]
    return f1, eps_self, float(scores_normal.mean()), float(scores_normal.std()), int(normal_mask.sum())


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

    for stress in STRESS_ORDER:
        df = pd.read_csv(f"{csv_dir}/test_{cu_id}_{stress}_rep1.csv")
        cu_raw, du_raw = build_raw_grouped(df, cu_id, du_ids, du_pcis)
        lbl = df[f"{cu_id}_stressType"].fillna(0).astype(int).values
        phase = df["phase"].values
        cu_feat, du_feat = slice_features(cu_raw, du_raw)
        block_id = np.zeros(len(cu_feat), dtype=np.int64)
        cu_s, du_s, _, _ = transform_stream(bundle, cu_feat, du_feat, block_id)
        cu_sqerr, _ = phase_infer(model, cu_s, du_s)
        start = COLD_START_K
        lbl_ev = (lbl[start + 1:] == STYPE_NUM[stress]).astype(int)
        phase_aligned = phase[start + 1:]
        cu_sqerr_aligned = cu_sqerr[start:]
        f1_cu, eps_cu, mu_cu, sigma_cu, n_normal = selfcal_f1(cu_sqerr_aligned, phase_aligned, lbl_ev)
        results["cu"][stress][held_out] = f1_cu

        results["du_per_du"][stress].setdefault(held_out, {})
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
            du_sqerr_d_aligned = du_sqerr_d[start:, my_idx, :]
            f1_du, eps_du, mu_du, sigma_du, n_normal_d = selfcal_f1(du_sqerr_d_aligned, phase_aligned_d, lbl_ev_d)
            results["du_per_du"][stress][held_out][du_id] = f1_du

        print(f"  {stress}: CU F1={f1_cu:.3f} (eps_self={eps_cu:.2f} mu={mu_cu:.2f} sigma={sigma_cu:.2f} n_normal={n_normal})  "
              + "  ".join(f"{d}(share={shares[d]})={results['du_per_du'][stress][held_out][d]:.3f}" for d in du_ids))

with open(OUT_JSON, "w") as f:
    json.dump(results, f, indent=1)
print(f"\nsaved -> {OUT_JSON}")
print("DONE")

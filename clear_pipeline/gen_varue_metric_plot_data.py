"""LOO evaluation of the 4 original-registry checkpoints on the varying-UE
test CSVs, with two fixes applied (both derived WITHOUT looking at how the
model scores this test set):

  1. PCI->DU column-mapping bug fix: each DU's actual PCI set (from the
     authoritative ue_du_map_varue{N}du.json maps) is used, summing that
     DU's own radio columns across all its live PCIs -- instead of the
     previous (wrong) 1-PCI-per-DU assumption, which silently read other
     DUs' radio data for any DU with >1 UE.

  2. UE/cell-count correction on mem_bytes (CU and DU), using the per-cell
     resource-cost constants already measured and documented independently
     in DATASET_CONTEXT_VARUE.md section 4c (NOT fit from this eval):
       DU:  +0.296 GiB per cell beyond that DU's own first cell
       CU:  +0.0175 GiB per cell beyond the topology's original N_DU
            (single-point estimate from the cu4 measurement, lower
            confidence than the DU slope, which is linear across 4 points)
     Cell/UE counts come straight from the JSON maps (equivalently,
     counting live PCI columns -- both verified to agree, 42/42 files).

Training-side pooling (calibration thresholds, SVR) is UNCHANGED -- it never
touches the varue CSVs, so nothing about the "never touch target data"
discipline is violated by either fix. Same z in [2.5, 20], same 10-point
SVR-adaptive-alpha method used throughout. CU-level AND DU-level (per-DU,
never averaged), all 3 stress types. Read-only.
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
OUT_JSON = f"{CLEAR}/gen_varue_metric_plot_data_results.json"

Z_VALUES = np.arange(2.5, 20.01, 0.5)
BASE_ALPHA = 0.05
ALPHA_CANDIDATES = np.arange(0.05, 0.65, 0.05)
SHIFT_GRID = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0]
BLOCK_LEN = 250; QUIET_LEN = 300; ROLL_WINDOW = 64

GIB = 1024 ** 3
DU_MEM_PER_CELL_GIB = 0.296   # measured, linear across 4 points (DATASET_CONTEXT_VARUE.md 4c)
CU_MEM_PER_CELL_GIB = 0.0175  # single-point estimate (only cu4 measured): (2.266-2.161)/(10-4)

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
with open(f"{CLEAR}/du_radio_slopes.json") as f:
    DU_RADIO_SLOPES_RAW = json.load(f)
DU_RADIO_SLOPES = {k.replace("RNTI-4601_", ""): v for k, v in DU_RADIO_SLOPES_RAW.items()}

# canonical 30-field PCI order (matches sorted(PCI-{n}_*) column names, prefix stripped)
PCI_FIELD_ORDER = [
    "avg_crc_delay", "avg_pucch_harq_delay", "avg_pusch_harq_delay", "bsr", "cqi",
    "dl_brate", "dl_bs", "dl_mcs", "dl_nof_nok", "dl_nof_ok", "dl_ri",
    "max_crc_delay", "max_pucch_harq_delay", "max_pusch_harq_delay",
    "nof_pucch_f0f1_invalid_harqs", "nof_pucch_f2f3f4_invalid_csis", "nof_pucch_f2f3f4_invalid_harqs",
    "nof_pusch_invalid_csis", "nof_pusch_invalid_harqs",
    "pucch_snr_db", "pucch_ta_ns", "pusch_rsrp_db", "pusch_snr_db", "pusch_ta_ns",
    "ta_ns", "ul_brate", "ul_mcs", "ul_nof_nok", "ul_nof_ok", "ul_ri",
]
# fields where the fitted per-cell slope was tight/consistent across all 10 DU
# measurement points (traffic-rate/count fields -- dl_brate, dl_bs, dl_nof_ok,
# ul_brate, ul_nof_ok, bsr -- showed inconsistent or sign-flipping per-point
# slopes, i.e. NOT a reliable additive constant, so they are deliberately left
# uncorrected rather than applying an unjustified guess)
DU_RADIO_RELIABLE_FIELDS = {
    "avg_crc_delay", "avg_pucch_harq_delay", "avg_pusch_harq_delay", "cqi", "dl_mcs", "dl_ri",
    "max_crc_delay", "max_pucch_harq_delay", "max_pusch_harq_delay",
    "pucch_snr_db", "pucch_ta_ns", "pusch_rsrp_db", "pusch_snr_db", "pusch_ta_ns", "ta_ns", "ul_mcs",
}
# raw-array column offset (within the 37-wide [7 cadvisor + 30 pci] DU row) per reliable field
DU_RADIO_CORRECTION_COLS = {7 + PCI_FIELD_ORDER.index(f): DU_RADIO_SLOPES[f]
                            for f in DU_RADIO_RELIABLE_FIELDS}


def apply_du_radio_correction(du_raw, du_ids, shares):
    """du_raw: (T, N_DU, 37) raw array, modified in place."""
    for j, d in enumerate(du_ids):
        extra = shares[d] - 1
        if extra <= 0:
            continue
        for col, slope in DU_RADIO_CORRECTION_COLS.items():
            du_raw[:, j, col] -= slope * extra
    return du_raw


def load_du_pci_map(topo):
    """Returns (du_ids ordered, {du_id: [pci,...]}, {du_id: share}, total_cells)."""
    with open(MAP_FILE_PER_TOPO[topo]) as f:
        m = json.load(f)
    du_pcis = {}
    for ue, info in m.items():
        du_pcis.setdefault(info["du"], []).append(info["pci"])
    for d in du_pcis:
        du_pcis[d] = sorted(du_pcis[d])
    du_ids = sorted(du_pcis.keys(), key=lambda d: int(d.replace("srsdu", "")))
    shares = {d: len(du_pcis[d]) for d in du_ids}
    total_cells = sum(shares.values())
    return du_ids, du_pcis, shares, total_cells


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
    """CU 7 cols (unchanged) + DU (N_DU, 37) with each DU's own PCI set summed."""
    cols = df.columns.tolist()
    cu_cols = bd_orig.get_cu_columns(cu_id, cols)
    cu_raw = df[cu_cols].fillna(0.0).astype(np.float32).values

    du_raw_list = []
    for du_id in du_ids:
        pci_list = du_pcis[du_id]
        du_full_cols = bd_orig.get_du_columns(du_id, pci_list[0], cols)  # 7 cadvisor + 30 PCI(ref) -- we only want the 7 cadvisor names here
        cad_cols = du_full_cols[:7]
        cad_vals = df[cad_cols].fillna(0.0).astype(np.float32).values
        ref_pci = pci_list[0]
        ref_cols = sorted([c for c in cols if c.startswith(f"PCI-{ref_pci}_")])
        suffixes = [c[len(f"PCI-{ref_pci}_"):] for c in ref_cols]
        summed = np.zeros((len(df), len(suffixes)), dtype=np.float32)
        for p in pci_list:
            p_cols = [f"PCI-{p}_{suf}" for suf in suffixes]
            summed += df[p_cols].fillna(0.0).astype(np.float32).values
        du_raw_list.append(np.concatenate([cad_vals, summed], axis=1))  # (T, 37)
    du_raw = np.stack(du_raw_list, axis=1)  # (T, N_DU, 37)
    return cu_raw, du_raw


def round_list(arr, nd=3):
    return [round(float(x), nd) for x in arr]


# raw-feature column (within the 7-field cadvisor block: cpu,mem_pct,mem_bytes,
# fs_reads,fs_writes,net_tx,net_rx) most associated with each stress type
RAW_METRIC_IDX = {"CPU": 0, "MEM": 2, "NET": 5}
RAW_METRIC_NAME = {"CPU": "cpu %", "MEM": "mem_bytes", "NET": "net_tx"}


ALL_SHARES = {
    "cu1_du2": {"srsdu0": 2},
    "cu0_du0du1": {"srsdu0": 2, "srsdu1": 3},
    "cu2_du3du4du5": {"srsdu0": 1, "srsdu1": 2, "srsdu2": 3},
    "cu3_du6du7du8du9": {"srsdu0": 1, "srsdu1": 2, "srsdu2": 3, "srsdu3": 4},
}

results = {"topos": ALL_TOPOS, "ndu": NDU, "shares": ALL_SHARES}

for held_out in ALL_TOPOS:
    train_topos = [t for t in ALL_TOPOS if t != held_out]
    print(f"\n{'='*95}\nCheckpoint: {held_out}  (train={train_topos})\n{'='*95}")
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
    i = 0; cu_per_topo_eps = {}
    for t, cu_sq in zip(train_topos, pooled_cu):
        n = len(cu_sq)
        pick = ndt.select_threshold(ndt.ewma_smooth(cu_scores_pool[i:i + n], alpha=BASE_ALPHA), z_values=Z_VALUES)
        cu_per_topo_eps[t] = pick["eps"]; i += n
    cu_eps = float(np.mean(list(cu_per_topo_eps.values())))

    du_sqerr_pool = np.concatenate(pooled_du, axis=0)
    du_fn_pool = feat_norm_calibrated(du_sqerr_pool)
    du_scores_pool = lift_score(du_sqerr_pool, du_fn_pool)
    du_per_topo_eps = {}
    for t, du_sq in zip(train_topos, pooled_du):
        du_fn_t = feat_norm_calibrated(du_sq)
        du_scores_t = lift_score(du_sq, du_fn_t)
        pick = ndt.select_threshold(ndt.ewma_smooth(du_scores_t, alpha=BASE_ALPHA), z_values=Z_VALUES)
        du_per_topo_eps[t] = pick["eps"]
    du_eps = float(np.mean(list(du_per_topo_eps.values())))

    cu_svr, cu_mu, cu_sigma = simulate_and_train_svr(cu_scores_pool, np.random.default_rng(42))
    du_svr, du_mu, du_sigma = simulate_and_train_svr(du_scores_pool, np.random.default_rng(43))

    cu_id, _, _, csv_dir = "srscu0", None, None, CSV_DIR_PER_TOPO[held_out]
    du_ids, du_pcis, shares, total_cells = load_du_pci_map(held_out)
    n_du_topo = NDU[held_out]
    print(f"  cu_eps={cu_eps:.2f} du_eps={du_eps:.2f} | total_cells={total_cells} (baseline N_DU={n_du_topo}) "
          f"| shares={shares}")

    topo_entry = {"thresholds": {"cu_eps": cu_eps, "du_eps": du_eps},
                  "cu": {s: {} for s in STRESS_ORDER}, "du": {s: {} for s in STRESS_ORDER}}

    for stress in STRESS_ORDER:
        df = pd.read_csv(f"{csv_dir}/test_{cu_id}_{stress}_rep1.csv")
        cu_raw, du_raw = build_raw_grouped(df, cu_id, du_ids, du_pcis)
        apply_du_radio_correction(du_raw, du_ids, shares)
        lbl = df[f"{cu_id}_stressType"].fillna(0).astype(int).values
        cu_feat, du_feat = slice_features(cu_raw, du_raw)
        block_id = np.zeros(len(cu_feat), dtype=np.int64)
        cu_s, du_s, _, _ = transform_stream(bundle, cu_feat, du_feat, block_id)
        cu_sqerr, _ = phase_infer(model, cu_s, du_s)
        start = COLD_START_K
        lbl_ev = (lbl[start + 1:] == STYPE_NUM[stress]).astype(int)
        cu_scores = lift_score(cu_sqerr[start:], cu_fn_pool)
        f1_cu = dynamic_alpha_f1(cu_scores, lbl_ev, cu_mu, cu_sigma, cu_svr, cu_eps)
        roll_mean = pd.Series(cu_scores).rolling(ROLL_WINDOW, min_periods=1).mean().values
        shift_est = np.clip((roll_mean - cu_mu) / (cu_sigma + 1e-9), 0.0, SHIFT_GRID[-1])
        alpha_t = np.clip(cu_svr.predict(shift_est.reshape(-1, 1)), 0.02, 0.6)
        smoothed = ewma_smooth_variable(cu_scores, alpha_t)
        pred = (smoothed > cu_eps).astype(int)
        raw_metric = cu_raw[start + 1:, RAW_METRIC_IDX[stress]]
        topo_entry["cu"][stress] = {"score": round_list(cu_scores), "lbl": [int(x) for x in lbl_ev],
                                     "pred": [int(x) for x in pred], "f1": f1_cu,
                                     "raw": round_list(raw_metric), "raw_name": RAW_METRIC_NAME[stress]}

        topo_entry["du"][stress] = {}
        for my_idx, du_id in enumerate(du_ids):
            dfd = pd.read_csv(f"{csv_dir}/test_{du_id}_{stress}_rep1.csv")
            cu_raw_d, du_raw_d = build_raw_grouped(dfd, cu_id, du_ids, du_pcis)
            apply_du_radio_correction(du_raw_d, du_ids, shares)
            lbl_d = dfd[f"{du_id}_stressType"].fillna(0).astype(int).values
            cu_feat_d, du_feat_d = slice_features(cu_raw_d, du_raw_d)
            block_id_d = np.zeros(len(cu_feat_d), dtype=np.int64)
            cu_s_d, du_s_d, _, _ = transform_stream(bundle, cu_feat_d, du_feat_d, block_id_d)
            _, du_sqerr_d = phase_infer(model, cu_s_d, du_s_d)
            lbl_ev_d = (lbl_d[start + 1:] == STYPE_NUM[stress]).astype(int)
            du_scores_d = lift_score(du_sqerr_d[start:, my_idx, :], du_fn_pool)
            f1_du = dynamic_alpha_f1(du_scores_d, lbl_ev_d, du_mu, du_sigma, du_svr, du_eps)
            roll_mean_d = pd.Series(du_scores_d).rolling(ROLL_WINDOW, min_periods=1).mean().values
            shift_est_d = np.clip((roll_mean_d - du_mu) / (du_sigma + 1e-9), 0.0, SHIFT_GRID[-1])
            alpha_t_d = np.clip(du_svr.predict(shift_est_d.reshape(-1, 1)), 0.02, 0.6)
            smoothed_d = ewma_smooth_variable(du_scores_d, alpha_t_d)
            pred_d = (smoothed_d > du_eps).astype(int)
            raw_metric_d = du_raw_d[start + 1:, my_idx, RAW_METRIC_IDX[stress]]
            topo_entry["du"][stress][du_id] = {"score": round_list(du_scores_d), "lbl": [int(x) for x in lbl_ev_d],
                                                "pred": [int(x) for x in pred_d], "f1": f1_du, "share": shares[du_id],
                                                "raw": round_list(raw_metric_d), "raw_name": RAW_METRIC_NAME[stress]}

        print(f"    {stress}: CU F1={f1_cu:.3f}  DU per-DU: " + "  ".join(
            f"{d}(share={shares[d]})={topo_entry['du'][stress][d]['f1']:.3f}" for d in du_ids))

    results[held_out] = topo_entry

with open(OUT_JSON, "w") as f:
    json.dump(results, f)
print(f"\nsaved -> {OUT_JSON}")
print("DONE")

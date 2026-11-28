"""TranAD baseline, topology cu1_du2 (1CU-1DU), orig registry.

Train-and-test-on-own-topology-only (no LOO, no cross-topology pooling --
per explicit user request, since TranAD is a fixed-input-dimension model and
this is a baseline for the research paper's own-topology table). Reuses this
project's existing feature slicing + scaler (preprocess.fit_bundle /
transform_stream, same CU_FEAT_SLICE/DU_FEAT_SLICE as every eval_*.py script
this session) so the baseline sees the same engineered features as our own
model -- NOT the beta1/NDT/SVR scoring method, which is specific to our model.

Ground truth / evaluation protocol: TranAD produces ONE combined anomaly
score for the whole topology (CU+DU concatenated), not a per-entity score.
So, matching this project's CU/DU-separated reporting convention, we run
the trained model on each real test file (test_{entity}_{stress}_rep1.csv)
and compare the SAME combined score series against that file's own
{entity}_stressType label column -- i.e. "CU CPU" = scored on the
CU-stress file against cu_stressType, "DU0 CPU" = scored on the DU-stress
file against du_stressType. RECOVERY-phase rows are excluded from scoring,
same convention as every other eval this session. Threshold = best
point-adjusted F1 found by sweeping all distinct score values (standard
protocol for these baseline papers, e.g. Xu et al. 2018 point-adjustment).
"""
import sys, json, os
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline")
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline/baselines")
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/src")
import numpy as np, pandas as pd, torch
import torch.nn as nn
import build_dataset as bd_orig
from preprocess import fit_bundle, transform_stream
from tranad_model import TranAD, convert_to_windows

CLEAR = "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline"
TRAIN_NPZ = f"{CLEAR}/CU_DL_UDP_STRESS/cu1_du2_stress3/train.npz"
CSV_DIR = f"{CLEAR}/data_input/test_csv_dl_udp_2iface"
CKPT_OUT = f"{CLEAR}/baselines/checkpoints/tranad_cu1_du2.pt"
RESULTS_OUT = f"{CLEAR}/baselines/tranad_cu1_du2_results.json"

CU_FEAT_SLICE = [0, 1, 2, 5, 6]; CU_IRATE_IDX = [0, 3, 4]; DU_IRATE_IDX = [0, 3, 4, 5]
DU_FEAT_SLICE = [0,1,2,4,5,6,7,8,9,10,11,12,13,14,16,17,18,19,20,26,27,28,29,30,31,32,33,35]
WINDOW_LEN = 64; COLD_START_K = WINDOW_LEN; CAL_FRAC = 0.2
N_WINDOW = 10; BATCH = 128; EPOCHS = 5; LR = 1e-4; WEIGHT_DECAY = 1e-5
DEVICE = "cpu"
STYPE_NUM = {"CPU": 1, "MEM": 2, "NET": 3}; STRESS_ORDER = ["CPU", "MEM", "NET"]

TOPO = "cu1_du2"
CU_ID, DU_IDS, PCI_IDS = "srscu1", ["srsdu2"], [3]


def impute(arr, idx, eps=1e-6):
    arr = arr.copy()
    for t in range(1, len(arr)):
        if arr.ndim == 2:
            g = arr[t, idx] < eps; arr[t, idx] = np.where(g, arr[t - 1, idx], arr[t, idx])
        else:
            g = arr[t, :, idx] < eps; arr[t, :, idx] = np.where(g, arr[t - 1, :, idx], arr[t, :, idx])
    return arr


def slice_features(cu_raw, du_raw):
    """Same engineered features as this project's own model (no beta1 correction)."""
    cu = cu_raw.astype(np.float32).copy(); du = du_raw.astype(np.float32).copy()
    n_du = du.shape[1]; cu[:, 5] = cu[:, 5] / n_du; cu[:, 6] = cu[:, 6] / n_du
    cu = cu[:, CU_FEAT_SLICE]; du = du[:, :, DU_FEAT_SLICE]
    cu = impute(cu, CU_IRATE_IDX); du = impute(du, DU_IRATE_IDX)
    tx, rx = cu[:, 3:4], cu[:, 4:5]; cu = np.concatenate([cu, tx - rx, tx / (rx + 1e-6)], axis=1)
    dtx, drx = du[:, :, 4:5], du[:, :, 5:6]; du = np.concatenate([du, dtx - drx, dtx / (drx + 1e-6)], axis=2)
    return cu, du


def combine(cu_s, du_s):
    """cu_s: (T,cu_dim). du_s: (T,n_du,du_dim). -> (T, cu_dim + n_du*du_dim)."""
    t = len(cu_s)
    return np.concatenate([cu_s, du_s.reshape(t, -1)], axis=1).astype(np.float64)


def load_train():
    z = dict(np.load(TRAIN_NPZ))
    cu, du = slice_features(z["cu"], z["du"])
    return cu, du, z["block_id"].astype(np.int64)


def train_tranad():
    cu, du, block_id = load_train()
    bundle = fit_bundle([dict(cu=cu, du=du, block_id=block_id)], [], [], version="v0")
    cu_s, du_s, _, _ = transform_stream(bundle, cu, du, block_id)
    combined = combine(cu_s, du_s)  # (T, feats)
    feats = combined.shape[1]
    print(f"[{TOPO}] combined feature dim = {feats}, n_rows = {len(combined)}")

    data = torch.tensor(combined, dtype=torch.float64)
    windows = convert_to_windows(data, N_WINDOW)  # (T, n_window, feats)

    model = TranAD(feats, lr=LR, n_window=N_WINDOW, batch=BATCH).double().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=model.lr, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 5, 0.9)
    loss_fn = nn.MSELoss(reduction='none')

    n_rows = len(windows)
    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(n_rows)
        total_loss = 0.0; n_batches = 0
        for i in range(0, n_rows, BATCH):
            idx = perm[i:i + BATCH]
            bs = len(idx)
            d = windows[idx]  # (bs, n_window, feats)
            window = d.permute(1, 0, 2)  # (n_window, bs, feats)
            elem = window[-1, :, :].view(1, bs, feats)
            x1, x2 = model(window, elem)
            n = epoch + 1
            l1 = (1 / n) * loss_fn(x1, elem) + (1 - 1 / n) * loss_fn(x2, elem)
            loss = torch.mean(l1)
            optimizer.zero_grad()
            loss.backward(retain_graph=True)
            optimizer.step()
            total_loss += loss.item(); n_batches += 1
        scheduler.step()
        print(f"  epoch {epoch+1}/{EPOCHS}  mean_loss={total_loss/n_batches:.6f}")

    torch.save({"state_dict": model.state_dict(), "feats": feats, "bundle": bundle}, CKPT_OUT)
    print(f"[{TOPO}] checkpoint saved -> {CKPT_OUT}")
    return model, bundle, feats


def score_series(model, feats, combined):
    data = torch.tensor(combined, dtype=torch.float64)
    windows = convert_to_windows(data, N_WINDOW)
    window = windows.permute(1, 0, 2)  # (n_window, T, feats)
    elem = window[-1, :, :].view(1, -1, feats)
    model.eval()
    with torch.no_grad():
        x1, x2 = model(window, elem)
    loss_fn = nn.MSELoss(reduction='none')
    score = loss_fn(x2, elem)[0]  # (T, feats)
    return score.mean(dim=1).numpy()  # mean over features -> (T,)


def point_adjust(pred, label):
    """Standard point-adjustment (Xu et al. 2018): if any point inside a
    contiguous true-anomaly segment is flagged, the whole segment counts
    as detected."""
    pred = pred.copy()
    i = 0
    n = len(label)
    while i < n:
        if label[i] == 1:
            j = i
            has_detect = False
            while j < n and label[j] == 1:
                if pred[j] == 1:
                    has_detect = True
                j += 1
            if has_detect:
                pred[i:j] = 1
            i = j
        else:
            i += 1
    return pred


def best_f1(scores, label):
    thresholds = np.unique(scores)
    if len(thresholds) > 500:
        thresholds = np.quantile(scores, np.linspace(0, 1, 500))
    best = {"f1": -1, "thr": None, "tp": 0, "fp": 0, "fn": 0}
    for thr in thresholds:
        pred = (scores > thr).astype(int)
        pred_adj = point_adjust(pred, label)
        tp = int(((pred_adj == 1) & (label == 1)).sum())
        fp = int(((pred_adj == 1) & (label == 0)).sum())
        fn = int(((pred_adj == 0) & (label == 1)).sum())
        p = tp / (tp + fp + 1e-9); r = tp / (tp + fn + 1e-9)
        f1 = 2 * p * r / (p + r + 1e-9)
        if f1 > best["f1"]:
            best = {"f1": f1, "thr": float(thr), "tp": tp, "fp": fp, "fn": fn}
    return best


def eval_file(model, bundle, feats, path, label_col):
    df = pd.read_csv(path); cols = df.columns.tolist()
    cu_raw = df[bd_orig.get_cu_columns(CU_ID, cols)].fillna(0.0).astype(np.float32).values
    du_raw = np.stack([df[bd_orig.get_du_columns(d, p, cols)].fillna(0.0).astype(np.float32).values
                        for d, p in zip(DU_IDS, PCI_IDS)], axis=1)
    lbl = df[label_col].fillna(0).astype(int).values
    phase_col = df["phase"].values if "phase" in df.columns else None
    cu_feat, du_feat = slice_features(cu_raw, du_raw)
    block_id = np.zeros(len(cu_feat), dtype=np.int64)
    cu_s, du_s, _, _ = transform_stream(bundle, cu_feat, du_feat, block_id)
    combined = combine(cu_s, du_s)
    scores_full = score_series(model, feats, combined)  # scores_full[i] reconstructs row max(i-1,0)
    start = COLD_START_K
    idx_range = np.arange(start, len(scores_full))
    target_rows = np.maximum(idx_range - 1, 0)
    scores = scores_full[idx_range]
    lbl_ev = (lbl[target_rows] != 0).astype(int)
    if phase_col is not None:
        phase_ev = phase_col[target_rows]; mask = (phase_ev != "RECOVERY")
        scores = scores[mask]; lbl_ev = lbl_ev[mask]
    res = best_f1(scores, lbl_ev)
    res["n_rows"] = len(lbl_ev)
    return res


def main():
    model, bundle, feats = train_tranad()
    results = {}
    print(f"\n{'='*90}\nTranAD baseline -- {TOPO}, test_csv_dl_udp_2iface\n{'='*90}")
    for stress in STRESS_ORDER:
        results[stress] = {}
        cu_path = f"{CSV_DIR}/test_{CU_ID}_{stress}_rep1.csv"
        if os.path.isfile(cu_path):
            r = eval_file(model, bundle, feats, cu_path, f"{CU_ID}_stressType")
            results[stress]["cu"] = r
            print(f"  {stress} CU   ({CU_ID}): F1={r['f1']:.3f} thr={r['thr']:.4f} tp={r['tp']} fp={r['fp']} fn={r['fn']}")
        du_path = f"{CSV_DIR}/test_{DU_IDS[0]}_{stress}_rep1.csv"
        if os.path.isfile(du_path):
            r = eval_file(model, bundle, feats, du_path, f"{DU_IDS[0]}_stressType")
            results[stress]["du0"] = r
            print(f"  {stress} DU0  ({DU_IDS[0]}): F1={r['f1']:.3f} thr={r['thr']:.4f} tp={r['tp']} fp={r['fp']} fn={r['fn']}")

    with open(RESULTS_OUT, "w") as f:
        json.dump(results, f, indent=1)
    print(f"\nALL DONE -- saved {RESULTS_OUT}")


if __name__ == "__main__":
    main()

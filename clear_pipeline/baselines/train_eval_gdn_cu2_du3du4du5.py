"""GDN baseline, topology cu2_du3du4du5 (1CU-1DU), orig registry.

Train-and-test-on-own-topology-only (no LOO), same protocol family as the
TranAD baselines in this folder: reuses this project's own engineered
features (CU_FEAT_SLICE/DU_FEAT_SLICE + fit_bundle scaler, no beta1/NDT/SVR
-- that's our own method, not a baseline's). Each scalar engineered feature
channel (CU's + every DU's) becomes one GDN graph "node" / sensor.

Training follows the official repo defaults: slide_win=15, slide_stride=5,
dim=64, topk=20, out_layer_num=1, out_layer_inter_dim=256, batch=128,
Adam lr=1e-3 (no weight decay), MSE next-value loss, up to 100 epochs with
early stopping (patience=15 on a random contiguous 10% validation block).

Evaluation: for consistency with the other baselines in this project's
table, we reuse the SAME point-adjusted best-F1 threshold-sweep protocol
(same code as train_eval_tranad_*.py) rather than GDN's own val-max
threshold, so every baseline in the table is scored under one identical
evaluation protocol -- only the anomaly-scoring method differs between
them. Per-node error normalization (median/IQR from that test file's own
errors) + trailing 4-step smoothing + max-over-nodes aggregation all match
the official repo's evaluate.py exactly.
"""
import sys, json, os, random, math
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline")
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline/baselines")
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/src")
import numpy as np, pandas as pd, torch
import torch.nn as nn
import build_dataset as bd_orig
from preprocess import fit_bundle, transform_stream
from gdn_model import GDN

CLEAR = "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline"
TRAIN_NPZ = f"{CLEAR}/CU_DL_UDP_STRESS/cu2_du3du4du5_stress3/train.npz"
CSV_DIR = f"{CLEAR}/data_input/test_csv_dl_udp_2iface"
CKPT_OUT = f"{CLEAR}/baselines/checkpoints/gdn_cu2_du3du4du5.pt"
RESULTS_OUT = f"{CLEAR}/baselines/gdn_cu2_du3du4du5_results.json"

CU_FEAT_SLICE = [0, 1, 2, 5, 6]; CU_IRATE_IDX = [0, 3, 4]; DU_IRATE_IDX = [0, 3, 4, 5]
DU_FEAT_SLICE = [0,1,2,4,5,6,7,8,9,10,11,12,13,14,16,17,18,19,20,26,27,28,29,30,31,32,33,35]
COLD_START_K = 64
SLIDE_WIN = 15; SLIDE_STRIDE = 5; DIM = 64; TOPK = 20
OUT_LAYER_NUM = 1; OUT_LAYER_INTER_DIM = 256
BATCH = 128; LR = 1e-3; WEIGHT_DECAY = 0.0; MAX_EPOCHS = 100; EARLY_STOP_PATIENCE = 15
VAL_RATIO = 0.1; SEED = 0
DEVICE = "cpu"
STYPE_NUM = {"CPU": 1, "MEM": 2, "NET": 3}; STRESS_ORDER = ["CPU", "MEM", "NET"]

TOPO = "cu2_du3du4du5"
_cfg = None  # filled in main() from bd_orig.TOPOLOGY_REGISTRY
CU_ID, DU_IDS, PCI_IDS = None, None, None

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)


def impute(arr, idx, eps=1e-6):
    arr = arr.copy()
    for t in range(1, len(arr)):
        if arr.ndim == 2:
            g = arr[t, idx] < eps; arr[t, idx] = np.where(g, arr[t - 1, idx], arr[t, idx])
        else:
            g = arr[t, :, idx] < eps; arr[t, :, idx] = np.where(g, arr[t - 1, :, idx], arr[t, :, idx])
    return arr


def slice_features(cu_raw, du_raw):
    cu = cu_raw.astype(np.float32).copy(); du = du_raw.astype(np.float32).copy()
    n_du = du.shape[1]; cu[:, 5] = cu[:, 5] / n_du; cu[:, 6] = cu[:, 6] / n_du
    cu = cu[:, CU_FEAT_SLICE]; du = du[:, :, DU_FEAT_SLICE]
    cu = impute(cu, CU_IRATE_IDX); du = impute(du, DU_IRATE_IDX)
    tx, rx = cu[:, 3:4], cu[:, 4:5]; cu = np.concatenate([cu, tx - rx, tx / (rx + 1e-6)], axis=1)
    dtx, drx = du[:, :, 4:5], du[:, :, 5:6]; du = np.concatenate([du, dtx - drx, dtx / (drx + 1e-6)], axis=2)
    return cu, du


def combine(cu_s, du_s):
    t = len(cu_s)
    return np.concatenate([cu_s, du_s.reshape(t, -1)], axis=1).astype(np.float64)


def load_train():
    z = dict(np.load(TRAIN_NPZ))
    cu, du = slice_features(z["cu"], z["du"])
    return cu, du, z["block_id"].astype(np.int64)


def make_windows(data_TxN, slide_win, stride):
    data = data_TxN.T  # (N, T)
    N, T = data.shape
    xs, ys, target_rows = [], [], []
    for i in range(slide_win, T, stride):
        xs.append(data[:, i - slide_win:i])
        ys.append(data[:, i])
        target_rows.append(i)
    X = np.stack(xs).astype(np.float64)  # (L, N, slide_win)
    Y = np.stack(ys).astype(np.float64)  # (L, N)
    return X, Y, np.array(target_rows)


def run_batches(model, X, Y, batch=BATCH, train=False, optimizer=None, loss_fn=None):
    n = len(X)
    idx_order = np.random.permutation(n) if train else np.arange(n)
    total_loss = 0.0; n_batches = 0
    preds = [] if not train else None
    for i in range(0, n, batch):
        idx = idx_order[i:i + batch]
        xb = torch.tensor(X[idx], dtype=torch.float64)
        yb = torch.tensor(Y[idx], dtype=torch.float64)
        if train:
            model.train()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total_loss += loss.item(); n_batches += 1
        else:
            model.eval()
            with torch.no_grad():
                pred = model(xb)
            preds.append(pred.numpy())
    if train:
        return total_loss / max(n_batches, 1)
    else:
        out = np.concatenate(preds, axis=0)
        # unpermute back to original order
        inv = np.empty_like(idx_order); inv[idx_order] = np.arange(n)
        return out[inv]


def train_gdn():
    cu, du, block_id = load_train()
    bundle = fit_bundle([dict(cu=cu, du=du, block_id=block_id)], [], [], version="v0")
    cu_s, du_s, _, _ = transform_stream(bundle, cu, du, block_id)
    combined = combine(cu_s, du_s)
    node_num = combined.shape[1]
    print(f"[{TOPO}] node_num (feats) = {node_num}, n_rows = {len(combined)}")

    X, Y, _ = make_windows(combined, SLIDE_WIN, SLIDE_STRIDE)
    L = len(X)
    val_use_len = int(L * VAL_RATIO)
    train_use_len = int(L * (1 - VAL_RATIO))
    val_start = random.randrange(max(train_use_len, 1))
    val_idx = np.arange(val_start, val_start + val_use_len)
    all_idx = np.arange(L)
    train_idx = np.setdiff1d(all_idx, val_idx)
    X_train, Y_train = X[train_idx], Y[train_idx]
    X_val, Y_val = X[val_idx], Y[val_idx]
    print(f"[{TOPO}] windows: total={L} train={len(X_train)} val={len(X_val)}")

    model = GDN(node_num, dim=DIM, out_layer_inter_dim=OUT_LAYER_INTER_DIM,
                input_dim=SLIDE_WIN, out_layer_num=OUT_LAYER_NUM, topk=TOPK).double().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.MSELoss(reduction='mean')

    best_val_loss = float("inf"); patience_count = 0; best_state = None
    for epoch in range(MAX_EPOCHS):
        train_loss = run_batches(model, X_train, Y_train, train=True, optimizer=optimizer, loss_fn=loss_fn)
        val_pred = run_batches(model, X_val, Y_val, train=False)
        val_loss = float(np.mean((val_pred - Y_val) ** 2))
        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss; patience_count = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_count += 1
        print(f"  epoch {epoch+1}/{MAX_EPOCHS}  train_mse={train_loss:.6f}  val_mse={val_loss:.6f}  "
              f"{'(best)' if improved else f'(no improve {patience_count}/{EARLY_STOP_PATIENCE})'}")
        if patience_count >= EARLY_STOP_PATIENCE:
            print(f"  early stopping at epoch {epoch+1}")
            break

    model.load_state_dict(best_state)
    torch.save({"state_dict": model.state_dict(), "node_num": node_num, "bundle": bundle}, CKPT_OUT)
    print(f"[{TOPO}] checkpoint saved -> {CKPT_OUT} (best_val_mse={best_val_loss:.6f})")

    # val errors (for reference / own-model's 'val' threshold, kept for completeness)
    val_pred = run_batches(model, X_val, Y_val, train=False)
    val_err = np.abs(val_pred - Y_val)  # (L_val, N)
    return model, bundle, node_num, val_err


def point_adjust(pred, label):
    pred = pred.copy()
    i = 0; n = len(label)
    while i < n:
        if label[i] == 1:
            j = i; has_detect = False
            while j < n and label[j] == 1:
                if pred[j] == 1: has_detect = True
                j += 1
            if has_detect: pred[i:j] = 1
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


def err_median_iqr(err):
    """err: (L, N). Returns (median[N], iqr[N])."""
    med = np.median(err, axis=0)
    q75, q25 = np.percentile(err, 75, axis=0), np.percentile(err, 25, axis=0)
    return med, q75 - q25


def smooth_trailing4(x):
    """x: (L, N). smoothed[i] = mean(x[i-3:i+1]) for i>=3, else 0."""
    out = np.zeros_like(x)
    for i in range(3, len(x)):
        out[i] = x[i - 3:i + 1].mean(axis=0)
    return out


def eval_file(model, bundle, node_num, path, label_col):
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

    X_test, Y_test, target_rows = make_windows(combined, SLIDE_WIN, stride=1)
    pred_test = run_batches(model, X_test, Y_test, train=False)
    err_test = np.abs(pred_test - Y_test)  # (L_test, N)

    med, iqr = err_median_iqr(err_test)
    raw_score = (err_test - med) / (np.abs(iqr) + 1e-2)  # (L_test, N)
    smoothed = smooth_trailing4(raw_score)
    agg_score = smoothed.max(axis=1)  # (L_test,) -- max over nodes (topk=1, matches repo)

    keep = target_rows >= COLD_START_K
    agg_score = agg_score[keep]; rows = target_rows[keep]
    lbl_ev = (lbl[rows] != 0).astype(int)
    if phase_col is not None:
        phase_ev = phase_col[rows]; mask = (phase_ev != "RECOVERY")
        agg_score = agg_score[mask]; lbl_ev = lbl_ev[mask]
    res = best_f1(agg_score, lbl_ev)
    res["n_rows"] = len(lbl_ev)
    return res


def main():
    global CU_ID, DU_IDS, PCI_IDS
    cfg = bd_orig.TOPOLOGY_REGISTRY[TOPO]
    CU_ID, DU_IDS, PCI_IDS = cfg["cu_id"], cfg["du_ids"], cfg["pci_ids"]
    print(f"[{TOPO}] cu_id={CU_ID} du_ids={DU_IDS} pci_ids={PCI_IDS}")

    model, bundle, node_num, val_err = train_gdn()
    results = {}
    print(f"\n{'='*90}\nGDN baseline -- {TOPO}, test_csv_dl_udp_2iface\n{'='*90}")
    for stress in STRESS_ORDER:
        results[stress] = {}
        cu_path = f"{CSV_DIR}/test_{CU_ID}_{stress}_rep1.csv"
        if os.path.isfile(cu_path):
            r = eval_file(model, bundle, node_num, cu_path, f"{CU_ID}_stressType")
            results[stress]["cu"] = r
            print(f"  {stress} CU   ({CU_ID}): F1={r['f1']:.3f} thr={r['thr']:.4f} tp={r['tp']} fp={r['fp']} fn={r['fn']}")
        for du_slot, du_id in enumerate(DU_IDS):
            du_path = f"{CSV_DIR}/test_{du_id}_{stress}_rep1.csv"
            if os.path.isfile(du_path):
                r = eval_file(model, bundle, node_num, du_path, f"{du_id}_stressType")
                results[stress][f"du{du_slot}"] = r
                print(f"  {stress} DU{du_slot} ({du_id}): F1={r['f1']:.3f} thr={r['thr']:.4f} tp={r['tp']} fp={r['fp']} fn={r['fn']}")

    with open(RESULTS_OUT, "w") as f:
        json.dump(results, f, indent=1)
    print(f"\nALL DONE -- saved {RESULTS_OUT}")


if __name__ == "__main__":
    main()

"""GDN baseline, official recipe end to end (d-ailin/GDN, verified against main.py/train.py/evaluate.py/util/data.py).
Usage: python train_eval_gdn_native.py <topology>

Preprocessing: the repo applies no scaling in code (its datasets ship pre-scaled), so the only adaptation is per-feature min-max
to [0,1] with TRAIN min/max (same for test); features are our engineered raw features (slice_features), not Topaz's robust scaler.
Training (repo main.py defaults): slide_win 15, train stride 5 / test stride 1, dim 64, topk 20, out_layer_num 1, inter dim 256,
batch 128, Adam lr 1e-3 (decay 0), MSE, up to 100 epochs, early stop patience 15 on a random contiguous 10% validation block.
Evaluation (repo evaluate.py): per-sensor error, (err-median)/(|IQR|+1e-2) with median/IQR from the SCORED set (test for test,
validation for normal scores), trailing 4-step mean smoothing, score = max over sensors (main.py hardcodes topk=1).
 'val'  report: threshold = max of validation normal scores (paper's stated rule), point-wise F1, no point-adjust.
 'best' report: repo default in run.sh = oracle 400-step threshold search on the test labels (reported separately, labeled oracle).
Dataset-format adaptations only: first 64 rows skipped, RECOVERY rows excluded, label = any stress (!=0).
"""
import sys, json, os, random
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline")
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline/baselines")
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/src")
import numpy as np, pandas as pd, torch, torch.nn as nn
from scipy.stats import rankdata
import build_dataset as bd_orig
from gdn_model import GDN
from train_eval_tranad_cu0_du0du1 import slice_features

CLEAR = "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline"
CSV_DIR = f"{CLEAR}/data_input/test_csv_dl_udp_2iface"
COLD_START_K = 64; STRESS_ORDER = ["CPU", "MEM", "NET"]
SLIDE_WIN = 15; SLIDE_STRIDE = 5; DIM = 64; TOPK = 20; OUT_LAYER_NUM = 1; OUT_LAYER_INTER_DIM = 256
BATCH = 128; LR = 1e-3; MAX_EPOCHS = 100; PATIENCE = 15; VAL_RATIO = 0.1; SEED = 0
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)


def feats_of(cu_raw, du_raw):
    cu, du = slice_features(cu_raw, du_raw)
    return np.concatenate([cu, du.reshape(len(cu), -1)], axis=1).astype(np.float64)


def minmax(a, lo, hi): return (a - lo) / (hi - lo + 1e-4)


def make_windows(data_TxN, stride):
    d = data_TxN.T; N, T = d.shape
    rows = list(range(SLIDE_WIN, T, stride))
    X = np.stack([d[:, i - SLIDE_WIN:i] for i in rows]); Y = np.stack([d[:, i] for i in rows])
    return X, Y, np.array(rows)


def predict(model, X, batch=BATCH):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(model(torch.tensor(X[i:i + batch], dtype=torch.float64)).numpy())
    return np.concatenate(out)


def train(topo, tr_norm):
    node_num = tr_norm.shape[1]
    X, Y, _ = make_windows(tr_norm, SLIDE_STRIDE); L = len(X)
    val_len = int(L * VAL_RATIO); train_len = int(L * (1 - VAL_RATIO))
    vs = random.randrange(train_len); val_idx = np.arange(vs, vs + val_len)
    tr_idx = np.setdiff1d(np.arange(L), val_idx)
    Xtr, Ytr, Xv, Yv = X[tr_idx], Y[tr_idx], X[val_idx], Y[val_idx]
    print(f"[{topo}] nodes={node_num} windows total={L} train={len(Xtr)} val={len(Xv)}", flush=True)
    model = GDN(node_num, dim=DIM, out_layer_inter_dim=OUT_LAYER_INTER_DIM, input_dim=SLIDE_WIN,
                out_layer_num=OUT_LAYER_NUM, topk=TOPK).double()
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=0.0); mse = nn.MSELoss()
    best, cnt, best_state = float("inf"), 0, None
    for ep in range(MAX_EPOCHS):
        model.train(); perm = np.random.permutation(len(Xtr)); tot = 0.0; nb = 0
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            loss = mse(model(torch.tensor(Xtr[idx], dtype=torch.float64)), torch.tensor(Ytr[idx], dtype=torch.float64))
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item(); nb += 1
        vl = float(np.mean((predict(model, Xv) - Yv) ** 2))
        if vl < best: best, cnt = vl, 0; best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else: cnt += 1
        if (ep + 1) % 10 == 0 or cnt == 0 and ep < 3: print(f"  epoch {ep+1} train={tot/nb:.6f} val={vl:.6f} best={best:.6f}", flush=True)
        if cnt >= PATIENCE: print(f"  early stop at epoch {ep+1}", flush=True); break
    model.load_state_dict(best_state)
    return model, Xv, Yv


def err_scores(pred, gt):
    err = np.abs(pred - gt)
    med = np.median(err, axis=0)
    iqr = np.percentile(err, 75, axis=0) - np.percentile(err, 25, axis=0)
    sc = (err - med) / (np.abs(iqr) + 1e-2)
    sm = np.zeros_like(sc)
    for i in range(3, len(sc)): sm[i] = sc[i - 3:i + 1].mean(axis=0)
    return sm  # (L, N)


def f1pw(pred, lab):
    tp = int(((pred == 1) & (lab == 1)).sum()); fp = int(((pred == 1) & (lab == 0)).sum()); fn = int(((pred == 0) & (lab == 1)).sum())
    p = tp / (tp + fp + 1e-9); r = tp / (tp + fn + 1e-9)
    return {"f1": 2 * p * r / (p + r + 1e-9), "p": p, "r": r, "tp": tp, "fp": fp, "fn": fn}


def best_oracle(scores, lab, th_steps=400):
    th_vals = np.arange(th_steps) / th_steps; ranks = rankdata(scores, method="ordinal"); best = None
    for t in th_vals:
        pred = (ranks > t * len(scores)).astype(int); r = f1pw(pred, lab)
        if best is None or r["f1"] > best["f1"]: best = r
    return best


def eval_file(cu_id, du_ids, pci_ids, model, lo, hi, thr_val, path, label_col):
    df = pd.read_csv(path); cols = df.columns.tolist()
    cu_raw = df[bd_orig.get_cu_columns(cu_id, cols)].fillna(0.0).astype(np.float32).values
    du_raw = np.stack([df[bd_orig.get_du_columns(d, p, cols)].fillna(0.0).astype(np.float32).values
                       for d, p in zip(du_ids, pci_ids)], axis=1)
    lbl = df[label_col].fillna(0).astype(int).values
    ph = df["phase"].values if "phase" in df.columns else None
    X, Y, rows = make_windows(minmax(feats_of(cu_raw, du_raw), lo, hi), 1)
    sc = err_scores(predict(model, X), Y).max(axis=1)        # topk=1
    keep = rows >= COLD_START_K; sc, rows = sc[keep], rows[keep]
    l = (lbl[rows] != 0).astype(int)
    if ph is not None:
        m = ph[rows] != "RECOVERY"; sc, l = sc[m], l[m]
    r_val = f1pw((sc > thr_val).astype(int), l); r_best = best_oracle(sc, l)
    return {"val": r_val, "best_oracle": r_best, "f1_val": r_val["f1"], "f1_best_oracle": r_best["f1"],
            "val_threshold": float(thr_val), "n_rows": len(l)}


def main():
    topo = sys.argv[1]; cfg = bd_orig.TOPOLOGY_REGISTRY[topo]
    cu_id, du_ids, pci_ids = cfg["cu_id"], cfg["du_ids"], cfg["pci_ids"]
    z = dict(np.load(f"{CLEAR}/CU_DL_UDP_STRESS/{topo}_stress3/train.npz"))
    tr = feats_of(z["cu"], z["du"]); lo, hi = tr.min(0), tr.max(0)
    model, Xv, Yv = train(topo, minmax(tr, lo, hi))
    thr_val = float(np.max(err_scores(predict(model, Xv), Yv)))   # max of validation normal scores (all sensors)
    print(f"[{topo}] validation-max threshold = {thr_val:.4f}", flush=True)
    torch.save({"state_dict": model.state_dict(), "lo": lo, "hi": hi, "thr_val": thr_val, "node_num": tr.shape[1]},
               f"{CLEAR}/baselines/checkpoints/gdn_native_{topo}.pt")
    res = {}
    for st in STRESS_ORDER:
        res[st] = {}
        for key, ent, lc in [("cu", cu_id, f"{cu_id}_stressType")] + [(f"du{k}", d, f"{d}_stressType") for k, d in enumerate(du_ids)]:
            p = f"{CSV_DIR}/test_{ent}_{st}_rep1.csv"
            if not os.path.isfile(p): continue
            r = eval_file(cu_id, du_ids, pci_ids, model, lo, hi, thr_val, p, lc); res[st][key] = r
            print(f"  {st} {key:4s}: F1_val={r['f1_val']:.3f} F1_best(oracle)={r['f1_best_oracle']:.3f}", flush=True)
    out = f"{CLEAR}/baselines/gdn_native_{topo}_results.json"
    json.dump(res, open(out, "w"), indent=1); print(f"ALL DONE -- saved {out}", flush=True)


if __name__ == "__main__":
    main()

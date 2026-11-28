"""TranAD baseline, official recipe end to end (imperial-qore/TranAD).
Usage: python train_eval_tranad_native.py <topology>

Preprocessing: repo's normalize3 -> per-feature min-max to [0,1] using TRAIN min/max, test normalised with the same train min/max
(the model ends in a Sigmoid, so [0,1] data is required). Raw engineered features only (slice_features: impute + tx-rx, tx/rx),
NOT Topaz's robust scaler. Training: repo recipe (AdamW lr 1e-4, wd 1e-5, StepLR(5,0.9), 5 epochs, window 10, batch 128,
two-phase loss). Evaluation: official POT on train scores + OmniAnomaly point-adjust (see rescore_tranad_native.py).
"""
import sys, json, os
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline")
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline/baselines")
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/src")
import numpy as np, pandas as pd, torch, torch.nn as nn
import build_dataset as bd_orig
from tranad_model import TranAD, convert_to_windows
from train_eval_tranad_cu0_du0du1 import slice_features, point_adjust
from rescore_tranad_native import pot_threshold, window_scores, prf, COLD_START_K, STRESS_ORDER, CSV_DIR, CLEAR, N_WINDOW

BATCH = 128; EPOCHS = 5; LR = 1e-4; WD = 1e-5
torch.manual_seed(0); np.random.seed(0)


def feats_of(cu_raw, du_raw):
    cu, du = slice_features(cu_raw, du_raw)
    return np.concatenate([cu, du.reshape(len(cu), -1)], axis=1).astype(np.float64)


def minmax(a, lo, hi): return (a - lo) / (hi - lo + 1e-4)


def train(topo):
    z = dict(np.load(f"{CLEAR}/CU_DL_UDP_STRESS/{topo}_stress3/train.npz"))
    tr = feats_of(z["cu"], z["du"]); lo, hi = tr.min(0), tr.max(0)
    data = torch.tensor(minmax(tr, lo, hi), dtype=torch.float64); feats = data.shape[1]
    print(f"[{topo}] feats={feats} rows={len(data)}", flush=True)
    windows = convert_to_windows(data, N_WINDOW)
    model = TranAD(feats, lr=LR, n_window=N_WINDOW, batch=BATCH).double()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.StepLR(opt, 5, 0.9); lf = nn.MSELoss(reduction="none")
    n_rows = len(windows)
    for ep in range(EPOCHS):
        model.train(); perm = torch.randperm(n_rows); tot = 0.0; nb = 0
        for i in range(0, n_rows, BATCH):
            idx = perm[i:i + BATCH]; bs = len(idx)
            w = windows[idx].permute(1, 0, 2); elem = w[-1, :, :].view(1, bs, feats)
            x1, x2 = model(w, elem); n = ep + 1
            loss = torch.mean((1 / n) * lf(x1, elem) + (1 - 1 / n) * lf(x2, elem))
            opt.zero_grad(); loss.backward(retain_graph=True); opt.step(); tot += loss.item(); nb += 1
        sch.step(); print(f"  epoch {ep+1}/{EPOCHS} mean_loss={tot/nb:.6f}", flush=True)
    torch.save({"state_dict": model.state_dict(), "feats": feats, "lo": lo, "hi": hi},
               f"{CLEAR}/baselines/checkpoints/tranad_native_{topo}.pt")
    return model, lo, hi, minmax(tr, lo, hi)


def eval_file(cu_id, du_ids, pci_ids, model, lo, hi, thr, path, label_col):
    df = pd.read_csv(path); cols = df.columns.tolist()
    cu_raw = df[bd_orig.get_cu_columns(cu_id, cols)].fillna(0.0).astype(np.float32).values
    du_raw = np.stack([df[bd_orig.get_du_columns(d, p, cols)].fillna(0.0).astype(np.float32).values
                       for d, p in zip(du_ids, pci_ids)], axis=1)
    lbl = df[label_col].fillna(0).astype(int).values
    ph = df["phase"].values if "phase" in df.columns else None
    sc_full = window_scores(model, minmax(feats_of(cu_raw, du_raw), lo, hi))
    idx = np.arange(COLD_START_K, len(sc_full)); rows = np.maximum(idx - 1, 0)
    sc = sc_full[idx]; l = (lbl[rows] != 0).astype(int)
    pot_th = thr(sc); pred = (sc > pot_th).astype(int)
    if ph is not None:
        m = ph[rows] != "RECOVERY"; sc, l, pred = sc[m], l[m], pred[m]
    r_pw = prf(pred, l); r_pa = prf(point_adjust(pred, l), l)
    return {"pot_threshold": pot_th, "f1_pointadjusted": r_pa["f1"], "f1_pointwise": r_pw["f1"],
            "pa": r_pa, "pw": r_pw, "n_rows": len(l)}


def main():
    topo = sys.argv[1]; cfg = bd_orig.TOPOLOGY_REGISTRY[topo]
    cu_id, du_ids, pci_ids = cfg["cu_id"], cfg["du_ids"], cfg["pci_ids"]
    model, lo, hi, tr_norm = train(topo)
    train_scores = window_scores(model, tr_norm)
    print(f"[{topo}] train scores mean={train_scores.mean():.6f} p99={np.quantile(train_scores,0.99):.6f} p99.9={np.quantile(train_scores,0.999):.6f}", flush=True)
    thr = lambda s: pot_threshold(train_scores, s)
    res = {}
    for st in STRESS_ORDER:
        res[st] = {}
        for key, ent, lc in [("cu", cu_id, f"{cu_id}_stressType")] + [(f"du{k}", d, f"{d}_stressType") for k, d in enumerate(du_ids)]:
            p = f"{CSV_DIR}/test_{ent}_{st}_rep1.csv"
            if not os.path.isfile(p): continue
            r = eval_file(cu_id, du_ids, pci_ids, model, lo, hi, thr, p, lc); res[st][key] = r
            print(f"  {st} {key:4s}: F1_PA={r['f1_pointadjusted']:.3f} F1_pointwise={r['f1_pointwise']:.3f} thr={r['pot_threshold']:.5f}", flush=True)
    out = f"{CLEAR}/baselines/tranad_native2_{topo}_results.json"
    json.dump(res, open(out, "w"), indent=1); print(f"ALL DONE -- saved {out}", flush=True)


if __name__ == "__main__":
    main()

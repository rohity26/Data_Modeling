"""MAD-GAN, repo recipe (LiDan456/MAD-GANs), PyTorch port. Usage: python train_eval_madgan_native.py <topology>
Preprocessing as repo: per-feature min-max to [-1,1] on TRAIN, then PCA (15 comps) fit on TRAIN, comps rescaled to [-1,1] (tanh output).
Training/scoring as repo (seq 30, step 10, 100 epochs, DR-score lam 0.8, z inversion). Last 10% of train windows are held out of GAN training.
Thresholds (no test labels): 'tau05' = repo's fixed tau 0.5; 'val' = max DR score on the held-out normal train windows.
Metric: point-wise F1 (repo computes plain precision/recall/F1). First 64 rows skipped, RECOVERY excluded, label = any stress.
"""
import sys, json, os
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline")
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline/baselines")
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/src")
import numpy as np, pandas as pd, torch, torch.nn as nn
import build_dataset as bd_orig
from sklearn.decomposition import PCA
from train_eval_tranad_cu0_du0du1 import slice_features

CLEAR = "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline"
CSV_DIR = f"{CLEAR}/data_input/test_csv_dl_udp_2iface"
COLD_START_K = 64
SEQ_LEN = 30; SEQ_STEP = 10; LATENT = 15; HID = 100; BATCH = 64; EPOCHS = 100
D_LR = 0.1; D_ROUNDS = 1; G_ROUNDS = 3; LAM = 0.8
INV_LR = 0.1; INV_TOL = 0.1; MAX_INV_ITER = 300; NPCA = 15
STRESS_ORDER = ["CPU", "MEM", "NET"]
torch.manual_seed(0); np.random.seed(0)


class Gen(nn.Module):
    def __init__(s, feats):
        super().__init__(); s.rnn = nn.LSTM(LATENT, HID, batch_first=True); s.out = nn.Linear(HID, feats)
    def forward(s, z): return torch.tanh(s.out(s.rnn(z)[0]))


class Dis(nn.Module):
    def __init__(s, feats):
        super().__init__(); s.rnn = nn.LSTM(feats, HID, batch_first=True); s.out = nn.Linear(HID, 1)
    def forward(s, x): return s.out(s.rnn(x)[0]).squeeze(-1)  # logits [B,T]


def make_windows(x, step):
    starts = list(range(0, len(x) - SEQ_LEN + 1, step))
    if starts[-1] != len(x) - SEQ_LEN: starts.append(len(x) - SEQ_LEN)
    return np.stack([x[s:s + SEQ_LEN] for s in starts]), np.array(starts)


def feats_of(cu_raw, du_raw):
    cu, du = slice_features(cu_raw, du_raw)
    return np.concatenate([cu, du.reshape(len(cu), -1)], axis=1).astype(np.float64)


def f1pw(pred, lab):
    tp = int(((pred == 1) & (lab == 1)).sum()); fp = int(((pred == 1) & (lab == 0)).sum()); fn = int(((pred == 0) & (lab == 1)).sum())
    p = tp / (tp + fp + 1e-9); r = tp / (tp + fn + 1e-9)
    return {"f1": 2 * p * r / (p + r + 1e-9), "p": p, "r": r, "tp": tp, "fp": fp, "fn": fn}


def to_minus1_1(c, lo, hi):
    return 2 * (c - lo) / np.maximum(hi - lo, 1e-9) - 1


def train(topo, cfg):
    z = dict(np.load(f"{CLEAR}/CU_DL_UDP_STRESS/{topo}_stress3/train.npz"))
    raw = feats_of(z["cu"], z["du"]); mlo, mhi = raw.min(0), raw.max(0)
    pca = PCA(n_components=NPCA).fit(to_minus1_1(raw, mlo, mhi))
    pc = pca.transform(to_minus1_1(raw, mlo, mhi)); lo, hi = pc.min(0), pc.max(0)
    comb = to_minus1_1(pc, lo, hi).astype(np.float32)
    bundle = (mlo, mhi, pca)
    allw, _ = make_windows(comb, SEQ_STEP); nv = max(int(len(allw) * 0.1), 1)
    wins, heldout = allw[:-nv], allw[-nv:]
    feats = comb.shape[1]; N = len(wins)
    print(f"[{topo}] feats={feats} rows={len(comb)} windows={N}", flush=True)
    G, D = Gen(feats), Dis(feats)
    oG = torch.optim.Adam(G.parameters()); oD = torch.optim.SGD(D.parameters(), lr=D_LR)
    bce = nn.BCEWithLogitsLoss(); X = torch.tensor(wins)
    for ep in range(EPOCHS):
        perm = torch.randperm(N); dl = gl = 0.0; nb = 0
        for i in range(0, max(N - BATCH, 1), BATCH):
            for _ in range(D_ROUNDS):
                xr = X[perm[i:i + BATCH]]; zz = torch.randn(len(xr), SEQ_LEN, LATENT)
                lr_, lf_ = D(xr), D(G(zz).detach())
                ld = bce(lr_, torch.ones_like(lr_)) + bce(lf_, torch.zeros_like(lf_))
                oD.zero_grad(); ld.backward(); oD.step()
            for _ in range(G_ROUNDS):
                lf_ = D(G(torch.randn(len(xr), SEQ_LEN, LATENT)))
                lg = bce(lf_, torch.ones_like(lf_)); oG.zero_grad(); lg.backward(); oG.step()
            dl += ld.item(); gl += lg.item(); nb += 1
        if (ep + 1) % 20 == 0: print(f"  epoch {ep+1}/{EPOCHS} D={dl/nb:.4f} G={gl/nb:.4f}", flush=True)
    for p in G.parameters(): p.requires_grad_(False)
    for p in D.parameters(): p.requires_grad_(False)
    idx = np.random.randint(0, N, size=(500, 2))
    sigma = float(np.median(np.sqrt(((wins[idx[:, 0]] - wins[idx[:, 1]]) ** 2).reshape(500, -1).sum(1)))) + 1e-6
    print(f"[{topo}] inversion sigma={sigma:.3f}", flush=True)
    return G, D, bundle, lo, hi, feats, sigma, heldout


def score_windows(G, D, wins, sigma):
    T = torch.tensor(wins); n = len(T)
    Z = torch.randn(n, SEQ_LEN, LATENT, requires_grad=True)
    opt = torch.optim.RMSprop([Z], lr=INV_LR); active = torch.ones(n, dtype=torch.bool)
    for it in range(MAX_INV_ITER):
        d2 = ((G(Z) - T) ** 2).reshape(n, -1).sum(1)
        err = 1 - torch.exp(-d2 / (2 * sigma ** 2))
        active = active & (err.detach() > INV_TOL)
        if not active.any(): break
        opt.zero_grad(); (err * active.float()).sum().backward(); opt.step()
    with torch.no_grad():
        R = (G(Z) - T).abs().mean(-1)                # [n,T]
        Dl = 1 - torch.sigmoid(D(T))                 # [n,T]
        return (1 - LAM) * R.numpy() + LAM * Dl.numpy()



def oracle_f1(sc, l, steps=400):
    """GDN-repo style oracle: 400 thresholds over sorted scores, best point-wise F1 using test labels (upper bound only)."""
    s = np.sort(sc); best = {"f1": -1.0}
    for i in range(steps):
        thr = s[min(int(len(s) * i / steps), len(s) - 1)]
        r = f1pw((sc > thr).astype(int), l)
        if r["f1"] > best["f1"]: best = dict(r); best["thr"] = float(thr)
    return best

def eval_file(topo, cu_id, du_ids, pci_ids, model, thr_val, path, label_col):
    G, D, bundle, lo, hi, feats, sigma, _ = model; mlo, mhi, pca = bundle
    df = pd.read_csv(path); cols = df.columns.tolist()
    cu_raw = df[bd_orig.get_cu_columns(cu_id, cols)].fillna(0.0).astype(np.float32).values
    du_raw = np.stack([df[bd_orig.get_du_columns(d, p, cols)].fillna(0.0).astype(np.float32).values
                       for d, p in zip(du_ids, pci_ids)], axis=1)
    lbl = df[label_col].fillna(0).astype(int).values
    ph = df["phase"].values if "phase" in df.columns else None
    comb = to_minus1_1(pca.transform(to_minus1_1(feats_of(cu_raw, du_raw), mlo, mhi)), lo, hi).astype(np.float32)
    wins, starts = make_windows(comb, SEQ_STEP)
    ws = score_windows(G, D, wins, sigma)
    tot = np.zeros(len(comb)); cnt = np.zeros(len(comb))
    for w, s_ in zip(ws, starts): tot[s_:s_ + SEQ_LEN] += w; cnt[s_:s_ + SEQ_LEN] += 1
    sc = (tot / np.maximum(cnt, 1))[COLD_START_K:]
    l = (lbl[COLD_START_K:] != 0).astype(int)
    if ph is not None:
        m = ph[COLD_START_K:] != "RECOVERY"; sc, l = sc[m], l[m]
    r5 = f1pw((sc > 0.5).astype(int), l); rv = f1pw((sc > thr_val).astype(int), l)
    ro = oracle_f1(sc, l)
    return {"tau05": r5, "val": rv, "oracle": ro, "f1_tau05": r5["f1"], "f1_val": rv["f1"], "f1_oracle": ro["f1"], "val_threshold": float(thr_val), "n_rows": len(l)}


def main():
    topo = sys.argv[1]; cfg = bd_orig.TOPOLOGY_REGISTRY[topo]
    cu_id, du_ids, pci_ids = cfg["cu_id"], cfg["du_ids"], cfg["pci_ids"]
    model = train(topo, cfg); res = {}
    hs = score_windows(model[0], model[1], model[7], model[6])
    thr_val = float(hs.max()); print(f"[{topo}] held-out max DR score (val threshold) = {thr_val:.4f}", flush=True)
    print(f"\n{'='*80}\nMAD-GAN baseline -- {topo}\n{'='*80}", flush=True)
    for st in STRESS_ORDER:
        res[st] = {}
        p = f"{CSV_DIR}/test_{cu_id}_{st}_rep1.csv"
        if os.path.isfile(p):
            r = eval_file(topo, cu_id, du_ids, pci_ids, model, thr_val, p, f"{cu_id}_stressType"); res[st]["cu"] = r
            print(f"  {st} CU : F1_val={r['f1_val']:.3f} F1_tau0.5={r['f1_tau05']:.3f}", flush=True)
        for k, d in enumerate(du_ids):
            p = f"{CSV_DIR}/test_{d}_{st}_rep1.csv"
            if os.path.isfile(p):
                r = eval_file(topo, cu_id, du_ids, pci_ids, model, thr_val, p, f"{d}_stressType"); res[st][f"du{k}"] = r
                print(f"  {st} DU{k}: F1_val={r['f1_val']:.3f} F1_tau0.5={r['f1_tau05']:.3f}", flush=True)
    out = f"{CLEAR}/baselines/madgan_native_{topo}_results.json"
    json.dump(res, open(out, "w"), indent=1); print(f"ALL DONE -- saved {out}", flush=True)


if __name__ == "__main__":
    main()

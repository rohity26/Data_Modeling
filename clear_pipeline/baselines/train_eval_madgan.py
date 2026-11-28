"""MAD-GAN baseline (LiDan456/MAD-GANs, arXiv:1901.04997), PyTorch port.
Usage: python train_eval_madgan.py <topology>   (orig registry: cu1_du2 | cu0_du0du1 | cu2_du3du4du5)

Per repo: G = LSTM(100)+Linear+tanh on z[B,30,15]; D = LSTM(100)+Linear+sigmoid per timestep;
D loss = BCE(real,1)+BCE(fake,0), G loss = BCE(D(G(z)),1); D: SGD lr 0.1, G: Adam (default lr);
1 D step then 3 G steps per iteration; seq_length 30, seq_step 10.
Scoring: invert G per test window (z optimised with RMSProp lr 0.1 on 1-RBF-similarity, stop at
err<=0.1), score = 0.2*|G(z)-x| + 0.8*(1-D(x)), overlapping windows averaged per timestep.
Deviations: no PCA (fixed full feature vector like TranAD/GDN), inversion capped at MAX_INV_ITER,
threshold = best point-adjusted F1 sweep (same protocol as TranAD/GDN baselines, not repo's fixed 0.5).
"""
import sys, json, os
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline")
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline/baselines")
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/src")
import numpy as np, pandas as pd, torch, torch.nn as nn
import build_dataset as bd_orig
from preprocess import fit_bundle, transform_stream
from train_eval_tranad_cu0_du0du1 import slice_features, combine, best_f1

CLEAR = "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline"
CSV_DIR = f"{CLEAR}/data_input/test_csv_dl_udp_2iface"
COLD_START_K = 64
SEQ_LEN = 30; SEQ_STEP = 10; LATENT = 15; HID = 100; BATCH = 64; EPOCHS = 100
D_LR = 0.1; D_ROUNDS = 1; G_ROUNDS = 3; LAM = 0.8
INV_LR = 0.1; INV_TOL = 0.1; MAX_INV_ITER = 300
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


def to_minus1_1(c, lo, hi):
    return 2 * (c - lo) / np.maximum(hi - lo, 1e-9) - 1


def train(topo, cfg):
    z = dict(np.load(f"{CLEAR}/CU_DL_UDP_STRESS/{topo}_stress3/train.npz"))
    cu, du = slice_features(z["cu"], z["du"]); bid = z["block_id"].astype(np.int64)
    bundle = fit_bundle([dict(cu=cu, du=du, block_id=bid)], [], [], version="v0")
    cu_s, du_s, _, _ = transform_stream(bundle, cu, du, bid)
    comb = combine(cu_s, du_s).astype(np.float32)
    lo, hi = comb.min(0), comb.max(0)
    wins, _ = make_windows(to_minus1_1(comb, lo, hi).astype(np.float32), SEQ_STEP)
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
    return G, D, bundle, lo, hi, feats, sigma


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


def eval_file(topo, cu_id, du_ids, pci_ids, model, path, label_col):
    G, D, bundle, lo, hi, feats, sigma = model
    df = pd.read_csv(path); cols = df.columns.tolist()
    cu_raw = df[bd_orig.get_cu_columns(cu_id, cols)].fillna(0.0).astype(np.float32).values
    du_raw = np.stack([df[bd_orig.get_du_columns(d, p, cols)].fillna(0.0).astype(np.float32).values
                       for d, p in zip(du_ids, pci_ids)], axis=1)
    lbl = df[label_col].fillna(0).astype(int).values
    ph = df["phase"].values if "phase" in df.columns else None
    cu_f, du_f = slice_features(cu_raw, du_raw)
    cu_s, du_s, _, _ = transform_stream(bundle, cu_f, du_f, np.zeros(len(cu_f), dtype=np.int64))
    comb = to_minus1_1(combine(cu_s, du_s).astype(np.float32), lo, hi).astype(np.float32)
    wins, starts = make_windows(comb, SEQ_STEP)
    ws = score_windows(G, D, wins, sigma)
    tot = np.zeros(len(comb)); cnt = np.zeros(len(comb))
    for w, s in zip(ws, starts): tot[s:s + SEQ_LEN] += w; cnt[s:s + SEQ_LEN] += 1
    sc = (tot / np.maximum(cnt, 1))[COLD_START_K:]
    l = (lbl[COLD_START_K:] != 0).astype(int)
    if ph is not None:
        m = ph[COLD_START_K:] != "RECOVERY"; sc, l = sc[m], l[m]
    r = best_f1(sc, l); r["n_rows"] = len(l); return r


def main():
    topo = sys.argv[1]; cfg = bd_orig.TOPOLOGY_REGISTRY[topo]
    cu_id, du_ids, pci_ids = cfg["cu_id"], cfg["du_ids"], cfg["pci_ids"]
    model = train(topo, cfg); res = {}
    print(f"\n{'='*80}\nMAD-GAN baseline -- {topo}\n{'='*80}", flush=True)
    for st in STRESS_ORDER:
        res[st] = {}
        p = f"{CSV_DIR}/test_{cu_id}_{st}_rep1.csv"
        if os.path.isfile(p):
            r = eval_file(topo, cu_id, du_ids, pci_ids, model, p, f"{cu_id}_stressType"); res[st]["cu"] = r
            print(f"  {st} CU : F1={r['f1']:.3f} tp={r['tp']} fp={r['fp']} fn={r['fn']}", flush=True)
        for k, d in enumerate(du_ids):
            p = f"{CSV_DIR}/test_{d}_{st}_rep1.csv"
            if os.path.isfile(p):
                r = eval_file(topo, cu_id, du_ids, pci_ids, model, p, f"{d}_stressType"); res[st][f"du{k}"] = r
                print(f"  {st} DU{k}: F1={r['f1']:.3f} tp={r['tp']} fp={r['fp']} fn={r['fn']}", flush=True)
    out = f"{CLEAR}/baselines/madgan_{topo}_results.json"
    json.dump(res, open(out, "w"), indent=1); print(f"ALL DONE -- saved {out}", flush=True)


if __name__ == "__main__":
    main()

"""VAE-LSTM, repo recipe (lin-shuyu/VAE-LSTM-for-anomaly-detection), PyTorch port. Usage: python train_eval_vaelstm_native.py <topology>
Architecture/training/scoring as in the repo (l_win 48, code 6, sigma 0.1, LSTM l_seq 12; score = LSTM-reconstruction error).
Preprocessing: z-score with TRAIN mean/std (repo standardises its series), engineered raw features, not Topaz's scaler.
Last 10% of the train stream is held out of VAE/LSTM training; threshold (no test labels, README says "from validation histogram"):
 'val' = max score on the held-out normal stream. Metric: point-wise F1. First 64 rows skipped, RECOVERY excluded, label = any stress.
Deviations: multivariate Conv over time, VAE epochs reduced to 30.
"""
import sys, json, os
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline")
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline/baselines")
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/src")
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
import build_dataset as bd_orig
from train_eval_tranad_cu0_du0du1 import slice_features


def feats_of(cu_raw, du_raw):
    cu, du = slice_features(cu_raw, du_raw)
    return np.concatenate([cu, du.reshape(len(cu), -1)], axis=1).astype(np.float64)


def f1pw(pred, lab):
    tp = int(((pred == 1) & (lab == 1)).sum()); fp = int(((pred == 1) & (lab == 0)).sum()); fn = int(((pred == 0) & (lab == 1)).sum())
    p = tp / (tp + fp + 1e-9); r = tp / (tp + fn + 1e-9)
    return {"f1": 2 * p * r / (p + r + 1e-9), "p": p, "r": r, "tp": tp, "fp": fp, "fn": fn}

CLEAR = "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline"
CSV_DIR = f"{CLEAR}/data_input/test_csv_dl_udp_2iface"
COLD_START_K = 64
L_WIN = 48; L_SEQ = 12; CODE = 6; SIGMA2 = 0.1 ** 2
BATCH = 32; VAE_EPOCHS = 30; VAE_LR = 4e-4; LSTM_EPOCHS = 20; LSTM_LR = 2e-4
STRESS_ORDER = ["CPU", "MEM", "NET"]
torch.manual_seed(0); np.random.seed(0)


def d2s(x):  # (B,C,L) -> (B,C//2,2L)
    B, C, L = x.shape
    return x.permute(0, 2, 1).reshape(B, L, 2, C // 2).reshape(B, 2 * L, C // 2).permute(0, 2, 1)


class VAE(nn.Module):
    def __init__(s, nf):
        super().__init__()
        a = lambda: nn.LeakyReLU(0.2)
        s.enc = nn.Sequential(nn.Conv1d(nf, 32, 3, 2, 1), a(), nn.Conv1d(32, 64, 3, 2, 1), a(),
                              nn.Conv1d(64, 128, 3, 2, 1), a(), nn.Conv1d(128, 512, 6), a())
        s.fc = nn.Sequential(nn.Linear(512, CODE * 4), a())
        s.mean = nn.Linear(CODE * 4, CODE); s.std = nn.Linear(CODE * 4, CODE)
        s.d0 = nn.Sequential(nn.Linear(CODE, 512), a()); s.d1 = nn.Conv1d(512, 768, 1)
        chans = [256, 128, 64, 32]
        s.dc = nn.ModuleList([nn.Conv1d(c, c, 3, 1, 1) for c in chans])
        s.out = nn.Conv1d(16, nf, 5, 1, 2); s.a = a()

    def encode(s, x):  # x (B,L,F)
        h = s.fc(s.enc(x.permute(0, 2, 1)).squeeze(-1))
        return s.mean(h), F.relu(s.std(h)) + 1e-2

    def decode(s, z):
        h = s.d1(s.d0(z).unsqueeze(-1))               # (B,768,1)
        h = h.reshape(-1, 3, 256).permute(0, 2, 1)    # (B,256,3)
        for c in s.dc: h = d2s(s.a(c(h)))             # 3->6->12->24->48, ch 256->16
        return s.out(h).permute(0, 2, 1)              # (B,48,F)

    def forward(s, x):
        m, sd = s.encode(x); z = m + sd * torch.randn_like(sd)
        return s.decode(z), m, sd


def windows_stride1(x):
    return np.lib.stride_tricks.sliding_window_view(x, L_WIN, axis=0).transpose(0, 2, 1)  # (N,48,F)


def lstm_sequences(codes_fn, x):
    """For offsets 0..47: non-overlapping 48-windows chunked into 12-window sequences."""
    seqs = []
    for k in range(L_WIN):
        n = (len(x) - k) // L_WIN
        if n < L_SEQ: continue
        w = np.stack([x[k + i * L_WIN: k + (i + 1) * L_WIN] for i in range(n)])
        for j in range(0, n - L_SEQ + 1, L_SEQ): seqs.append(w[j:j + L_SEQ])
    return np.stack(seqs)  # (S,12,48,F)


class LSTMNet(nn.Module):
    def __init__(s):
        super().__init__()
        s.l1 = nn.LSTM(CODE, 64, batch_first=True); s.l2 = nn.LSTM(64, 64, batch_first=True)
        s.l3 = nn.LSTM(64, CODE, batch_first=True)
    def forward(s, e): return s.l3(s.l2(s.l1(e)[0])[0])[0]


def vae_loss(x, xh, m, sd):
    kl = 0.5 * ((m ** 2).sum(1) + (sd ** 2).sum(1) - torch.log(sd ** 2).sum(1) - CODE).mean()
    rec = ((x - xh) ** 2).reshape(len(x), -1).sum(1).mean() / (2 * SIGMA2)
    return 0.5 * rec + kl


def train(topo):
    z = dict(np.load(f"{CLEAR}/CU_DL_UDP_STRESS/{topo}_stress3/train.npz"))
    raw = feats_of(z["cu"], z["du"]); mu, sdv = raw.mean(0), raw.std(0) + 1e-6
    full = ((raw - mu) / sdv).astype(np.float32); nh = int(len(full) * 0.1)
    comb, heldout = full[:-nh], full[-nh:]; nf = comb.shape[1]; bundle = (mu, sdv)
    W = torch.tensor(np.ascontiguousarray(windows_stride1(comb))); N = len(W)
    nv = int(0.9 * N); perm0 = torch.randperm(N); tr_idx, va_idx = perm0[:nv], perm0[nv:]
    print(f"[{topo}] feats={nf} rows={len(comb)} vae_windows={N}", flush=True)
    vae = VAE(nf); opt = torch.optim.Adam(vae.parameters(), lr=VAE_LR, betas=(0.9, 0.95))
    for ep in range(VAE_EPOCHS):
        for g in opt.param_groups: g["lr"] = VAE_LR * (0.98 ** ep)
        vae.train(); p = tr_idx[torch.randperm(nv)]; tot = 0.0; nb = 0
        for i in range(0, nv - BATCH + 1, BATCH):
            x = W[p[i:i + BATCH]]; xh, m, sd = vae(x); loss = vae_loss(x, xh, m, sd)
            opt.zero_grad(); loss.backward()
            for q in vae.parameters():
                if q.grad is not None: q.grad.clamp_(-1, 1)
            opt.step(); tot += loss.item(); nb += 1
        if (ep + 1) % 5 == 0:
            vae.eval()
            with torch.no_grad():
                xv = W[va_idx[:2000]]; xh, m, sd = vae(xv); vl = vae_loss(xv, xh, m, sd).item()
            print(f"  vae epoch {ep+1}/{VAE_EPOCHS} train={tot/nb:.1f} val={vl:.1f}", flush=True)
    vae.eval()
    for q in vae.parameters(): q.requires_grad_(False)
    S = lstm_sequences(None, comb); print(f"[{topo}] lstm sequences={S.shape}", flush=True)
    with torch.no_grad():
        E = torch.cat([vae.encode(torch.tensor(S[i:i + 256]).reshape(-1, L_WIN, nf))[0].reshape(-1, L_SEQ, CODE)
                       for i in range(0, len(S), 256)])
    lstm = LSTMNet(); o2 = torch.optim.Adam(lstm.parameters(), lr=LSTM_LR)
    for ep in range(LSTM_EPOCHS):
        p = torch.randperm(len(E)); tot = 0.0; nb = 0
        for i in range(0, len(E) - BATCH + 1, BATCH):
            e = E[p[i:i + BATCH]]; loss = F.mse_loss(lstm(e[:, :-1]), e[:, 1:])
            o2.zero_grad(); loss.backward(); o2.step(); tot += loss.item(); nb += 1
        if (ep + 1) % 5 == 0: print(f"  lstm epoch {ep+1}/{LSTM_EPOCHS} mse={tot/max(nb,1):.5f}", flush=True)
    lstm.eval()
    return vae, lstm, bundle, nf, heldout


def score_stream(vae, lstm, comb, nf):
    T = len(comb); tot = np.zeros(T); cnt = np.zeros(T)
    for k in range(L_WIN):
        n = (T - k) // L_WIN
        if n < 2: continue
        w = torch.tensor(np.stack([comb[k + i * L_WIN: k + (i + 1) * L_WIN] for i in range(n)]))  # (n,48,F)
        with torch.no_grad():
            code = vae.encode(w)[0]
            # sliding sequences of up to L_SEQ windows, predict windows 1.. from preceding ones
            for j in range(0, n, L_SEQ - 1):
                seg = code[j:j + L_SEQ]
                if len(seg) < 2: continue
                pred = lstm(seg[:-1].unsqueeze(0))[0]
                rec = vae.decode(pred)                       # (len-1,48,F)
                err = ((rec - w[j + 1:j + len(seg)]) ** 2).mean(-1).numpy()  # (len-1,48)
                for q in range(len(seg) - 1):
                    s0 = k + (j + 1 + q) * L_WIN; tot[s0:s0 + L_WIN] += err[q]; cnt[s0:s0 + L_WIN] += 1
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)



def oracle_f1(sc, l, steps=400):
    """GDN-repo style oracle: 400 thresholds over sorted scores, best point-wise F1 using test labels (upper bound only)."""
    s = np.sort(sc); best = {"f1": -1.0}
    for i in range(steps):
        thr = s[min(int(len(s) * i / steps), len(s) - 1)]
        r = f1pw((sc > thr).astype(int), l)
        if r["f1"] > best["f1"]: best = dict(r); best["thr"] = float(thr)
    return best

def eval_file(cu_id, du_ids, pci_ids, model, thr_val, path, label_col, thr_p99=None):
    vae, lstm, bundle, nf, _ = model
    df = pd.read_csv(path); cols = df.columns.tolist()
    cu_raw = df[bd_orig.get_cu_columns(cu_id, cols)].fillna(0.0).astype(np.float32).values
    du_raw = np.stack([df[bd_orig.get_du_columns(d, p, cols)].fillna(0.0).astype(np.float32).values
                       for d, p in zip(du_ids, pci_ids)], axis=1)
    lbl = df[label_col].fillna(0).astype(int).values
    ph = df["phase"].values if "phase" in df.columns else None
    comb = ((feats_of(cu_raw, du_raw) - bundle[0]) / bundle[1]).astype(np.float32)
    sc = score_stream(vae, lstm, comb, nf)
    first = np.where(~np.isnan(sc))[0][0]
    sc = np.where(np.isnan(sc), np.nanmin(sc), sc)
    s0 = max(COLD_START_K, first)
    sc, l = sc[s0:], (lbl[s0:] != 0).astype(int)
    if ph is not None:
        m = ph[s0:] != "RECOVERY"; sc, l = sc[m], l[m]
    r = f1pw((sc > thr_val).astype(int), l); r["f1_val"] = r["f1"]; r["val_threshold"] = float(thr_val); r["n_rows"] = len(l)
    ro = oracle_f1(sc, l); r["oracle"] = ro; r["f1_oracle"] = ro["f1"]
    rp = f1pw((sc > thr_p99).astype(int), l); r["f1_valp99"] = rp["f1"]; r["valp99_threshold"] = float(thr_p99)
    return r


def main():
    topo = sys.argv[1]; cfg = bd_orig.TOPOLOGY_REGISTRY[topo]
    cu_id, du_ids, pci_ids = cfg["cu_id"], cfg["du_ids"], cfg["pci_ids"]
    model = train(topo); res = {}
    hs = score_stream(model[0], model[1], model[4], model[3]); thr_val = float(np.nanmax(hs)); thr_p99 = float(np.nanpercentile(hs, 99))
    print(f"[{topo}] held-out max score (val threshold) = {thr_val:.5f}", flush=True)
    print(f"\n{'='*80}\nVAE-LSTM baseline -- {topo}\n{'='*80}", flush=True)
    for st in STRESS_ORDER:
        res[st] = {}
        p = f"{CSV_DIR}/test_{cu_id}_{st}_rep1.csv"
        if os.path.isfile(p):
            r = eval_file(cu_id, du_ids, pci_ids, model, thr_val, p, f"{cu_id}_stressType", thr_p99); res[st]["cu"] = r
            print(f"  {st} CU : F1_val={r['f1_val']:.3f}", flush=True)
        for k, d in enumerate(du_ids):
            p = f"{CSV_DIR}/test_{d}_{st}_rep1.csv"
            if os.path.isfile(p):
                r = eval_file(cu_id, du_ids, pci_ids, model, thr_val, p, f"{d}_stressType", thr_p99); res[st][f"du{k}"] = r
                print(f"  {st} DU{k}: F1_val={r['f1_val']:.3f}", flush=True)
    out = f"{CLEAR}/baselines/vaelstm_native_{topo}_results.json"
    json.dump(res, open(out, "w"), indent=1); print(f"ALL DONE -- saved {out}", flush=True)


if __name__ == "__main__":
    main()

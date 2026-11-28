"""SpotLight far-edge detector (JVGAN = JointVAE) trained on OUR data, repo recipe. Usage: python train_eval_spotlight_native.py <topology>
Only the detection stage is used (PyTorch-VAE). CSDI (MRPI) and causalnex (root cause) are skipped: we do detection, not RCA.
From the repo (PyTorch-VAE): model = models/joint_vae.py JointVAE (3x64x64 input, latent 512, categorical 40, alpha 10, temp 0.5),
  configs/joint_vae.yaml (Adam lr 1e-3, ExponentialLR 0.95/epoch, kld_weight 2.5e-4, batch 64, 100 epochs),
  input = non-overlapping 64-row windows, features padded to 64 columns, replicated over 3 channels (dataset.MyDataset),
  features scaled by per-feature max of training data (maxmat),
  scoring (gen_mask_to_cloud.py) = 150 dropout reconstructions; residual = max(|x-recon|, |x-meanfix(x,sample_i)|), zeroed where samples
  fall on both sides of x; row flagged if residual > per-KPI threshold.
Deviations (documented): features>64 are split in chunks of 64 columns, one JVGAN per chunk; repo hand-set thresholds (2/3/0.1 in raw units)
  are replaced by a label-free per-feature threshold = max residual on held-out normal train windows (last 10%); plain PyTorch loop
  instead of Lightning (not installed). Entity row is flagged if ANY of its features exceeds its threshold.
Metric: point-wise F1, first 64 rows skipped, RECOVERY excluded, label = any stress (same as other baselines).
"""
import sys, os, json, types, importlib
REPO = "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline/baselines/spotlight_repo/src_extract/SpotLight-internal/PyTorch-VAE"
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline")
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline/baselines")
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/src")
import numpy as np, pandas as pd, torch
import build_dataset as bd_orig
from train_eval_tranad_cu0_du0du1 import slice_features
# load repo's JointVAE without importing models/__init__ (needs torchvision, not installed)
_pkg = types.ModuleType("models"); _pkg.__path__ = [f"{REPO}/models"]; sys.modules["models"] = _pkg
_pkg.BaseVAE = importlib.import_module("models.base").BaseVAE
JointVAE = importlib.import_module("models.joint_vae").JointVAE
sys.path.insert(0, REPO)
from metrics import meanfix  # repo's own

CLEAR = "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline"
CSV_DIR = f"{CLEAR}/data_input/test_csv_dl_udp_2iface"
COLD_START_K = 64; WIN = 64; EPOCHS = int(os.environ.get("SL_EPOCHS", 100)); BATCH = 64; LR = 1e-3; GAMMA = 0.95; KLD_W = 0.00025; NSAMP = int(os.environ.get("SL_NSAMP", 150))
MP = dict(in_channels=3, latent_dim=512, categorical_dim=40, latent_min_capacity=0.0, latent_max_capacity=20.0, latent_gamma=10.,
          latent_num_iter=25000, categorical_min_capacity=0.0, categorical_max_capacity=20.0, categorical_gamma=10.,
          categorical_num_iter=25000, temperature=0.5, anneal_rate=0.00003, anneal_interval=100, alpha=10.0)
STRESS_ORDER = ["CPU", "MEM", "NET"]
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0); np.random.seed(0)


def feats_of(cu_raw, du_raw):
    cu, du = slice_features(cu_raw, du_raw)
    return np.concatenate([cu, du.reshape(len(cu), -1)], axis=1).astype(np.float64), cu.shape[1], du.shape[2]


def f1pw(pred, lab):
    tp = int(((pred == 1) & (lab == 1)).sum()); fp = int(((pred == 1) & (lab == 0)).sum()); fn = int(((pred == 0) & (lab == 1)).sum())
    p = tp / (tp + fp + 1e-9); r = tp / (tp + fn + 1e-9)
    return {"f1": 2 * p * r / (p + r + 1e-9), "p": p, "r": r, "tp": tp, "fp": fp, "fn": fn}


def to_windows(x):
    """x [L,F<=64] -> [n,3,64,64]; last window re-anchored at the tail so every row is covered. Returns tensor and start rows."""
    L = len(x); starts = list(range(0, L - WIN + 1, WIN))
    if starts[-1] != L - WIN: starts.append(L - WIN)
    w = np.zeros((len(starts), WIN, 64), np.float32)
    for i, s in enumerate(starts): w[i, :, :x.shape[1]] = x[s:s + WIN]
    return torch.tensor(w).unsqueeze(1).repeat(1, 3, 1, 1), starts


def train_chunk(Xw, tag):
    m = JointVAE(**dict(MP, hidden_dims=None)).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=LR, weight_decay=0.0)
    sch = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=GAMMA)
    N = len(Xw)
    for ep in range(EPOCHS):
        m.train(); perm = torch.randperm(N); tot = 0.0; nb = 0
        for bi, i in enumerate(range(0, N, BATCH)):
            xb = Xw[perm[i:i + BATCH]].to(DEV)
            if len(xb) < 2: continue
            out = m(xb); loss = m.loss_function(*out, M_N=KLD_W, optimizer_idx=0, batch_idx=bi)["loss"]
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item(); nb += 1
        sch.step()
        if (ep + 1) % 20 == 0: print(f"  [{tag}] epoch {ep+1}/{EPOCHS} loss={tot/max(nb,1):.5f}", flush=True)
    m.eval(); return m


@torch.no_grad()
def residual(m, x, starts, nf):
    """Repo scoring rule for one chunk. x [L,nf] scaled series; returns residual [L,nf]."""
    W, _ = to_windows(x); W = W.to(DEV)
    rec = m.generate(W).cpu().numpy()[:, 0, :, :nf]; L = len(x)
    def stitch(a):  # windows -> series (later windows overwrite overlap, as tail window is re-anchored)
        out = np.zeros((L, nf), np.float64)
        for i, s in enumerate(starts): out[s:s + WIN] = a[i]
        return out
    real = x.astype(np.float64); res = np.abs(real - stitch(rec)); larger = np.zeros((L, nf), bool); smaller = np.zeros((L, nf), bool)
    for _ in range(NSAMP):
        smp = stitch(m.generate(W, evaldrop=True).cpu().numpy()[:, 0, :, :nf])
        for f in range(nf):
            fx = meanfix(real[:, f], smp[:, f].copy()); d = real[:, f] - fx
            larger[:, f] |= d > 0; smaller[:, f] |= d < 0
            res[:, f] = np.maximum(res[:, f], np.abs(d))
    return res * ((larger.astype(int) + smaller.astype(int)) < 2)


def chunks(F): return [(a, min(a + 64, F)) for a in range(0, F, 64)]


def res_all(models, scale, X):
    Xs = X / scale; out = np.zeros_like(Xs)
    for (a, b), m in zip(chunks(X.shape[1]), models):
        _, st = to_windows(Xs[:, a:b]); out[:, a:b] = residual(m, Xs[:, a:b], st, b - a)
    return out


def main():
    topo = sys.argv[1]; cfg = bd_orig.TOPOLOGY_REGISTRY[topo]
    cu_id, du_ids, pci_ids = cfg["cu_id"], cfg["du_ids"], cfg["pci_ids"]
    z = dict(np.load(f"{CLEAR}/CU_DL_UDP_STRESS/{topo}_stress3/train.npz"))
    X, fcu, fdu = feats_of(z["cu"], z["du"]); F = X.shape[1]
    scale = np.maximum(np.abs(X).max(0), 1e-9)  # repo: divide by per-feature max of training data
    Xs = X / scale; nwin = len(Xs) // WIN; nv = max(int(nwin * 0.1), 1)
    cut = (nwin - nv) * WIN; Xtr, Xho = Xs[:cut], Xs[cut:nwin * WIN]
    print(f"[{topo}] feats={F} (cu {fcu}, du {fdu} each) rows={len(Xs)} train_win={nwin-nv} heldout_win={nv} chunks={chunks(F)} dev={DEV}", flush=True)
    models = []
    for (a, b) in chunks(F):
        Xw, _ = to_windows(Xtr[:, a:b]); models.append(train_chunk(Xw, f"{topo} cols {a}:{b}"))
    torch.save({"state": [m.state_dict() for m in models], "scale": scale}, f"{CLEAR}/baselines/checkpoints/spotlight_native_{topo}.pt")
    ho = np.zeros_like(Xho)
    for (a, b), m in zip(chunks(F), models):
        _, st = to_windows(Xho[:, a:b]); ho[:, a:b] = residual(m, Xho[:, a:b], st, b - a)
    thr_max = ho.max(0); thr_p999 = np.percentile(ho, 99.9, axis=0)
    ent = {"cu": slice(0, fcu)}; ent.update({f"du{k}": slice(fcu + k * fdu, fcu + (k + 1) * fdu) for k in range(len(du_ids))})
    print(f"[{topo}] thresholds: held-out max median={np.median(thr_max):.4f}", flush=True)
    res = {}
    for st in STRESS_ORDER:
        res[st] = {}
        for key, e in [("cu", cu_id)] + [(f"du{k}", d) for k, d in enumerate(du_ids)]:
            p = f"{CSV_DIR}/test_{e}_{st}_rep1.csv"
            if not os.path.isfile(p): continue
            df = pd.read_csv(p); cols = df.columns.tolist()
            cu_raw = df[bd_orig.get_cu_columns(cu_id, cols)].fillna(0.0).astype(np.float32).values
            du_raw = np.stack([df[bd_orig.get_du_columns(d, pc, cols)].fillna(0.0).astype(np.float32).values
                               for d, pc in zip(du_ids, pci_ids)], axis=1)
            lbl = df[f"{e}_stressType"].fillna(0).astype(int).values
            Xt, _, _ = feats_of(cu_raw, du_raw); R = res_all(models, scale, Xt)
            sl = ent[key]
            l = (lbl[COLD_START_K:] != 0).astype(int); keep = np.ones(len(l), bool)
            if "phase" in df.columns: keep = df["phase"].values[COLD_START_K:] != "RECOVERY"
            out = {"n_rows": int(keep.sum())}
            for name, thr in [("val", thr_max), ("p999", thr_p999)]:
                pred = (R[:, sl] > thr[sl]).any(1).astype(int)[COLD_START_K:]
                r = f1pw(pred[keep], l[keep]); out[name] = r; out[f"f1_{name}"] = r["f1"]
            res[st][key] = out
            print(f"  {st} {key}: F1_val={out['f1_val']:.3f} (tp={out['val']['tp']} fp={out['val']['fp']} fn={out['val']['fn']}) F1_p999={out['f1_p999']:.3f}", flush=True)
    outp = f"{CLEAR}/baselines/spotlight_native_{topo}_results.json"
    json.dump(res, open(outp, "w"), indent=1); print(f"ALL DONE -- saved {outp}", flush=True)


if __name__ == "__main__":
    main()

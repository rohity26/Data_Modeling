"""SpotLight JVGAN + MRPI on test_csv_cu1234du_vartraffic_CPU_MEM_NET_FLAP (1cuNdu CU file, registry-named DU files) (CPU/MEM/NET/FLAP, generic srscu0/srsdu* names).
Reuses the JVGAN and CSDI checkpoints trained for the DL-UDP evaluation; no training. Copy of train_eval_spotlight_mrpi.py with the test dir, stress list and output file changed.
"""
"""SpotLight = JVGAN (far-edge detector) + MRPI (cloud verifier, CSDI imputation). Stage 1 (JVGAN) is the existing checkpoint from
train_eval_spotlight_native.py (reused, not retrained). This script adds stage 2 (MRPI) trained on OUR normal data and re-evaluates.
Usage: python train_eval_spotlight_mrpi.py <topology>      (train on the topology's normal data, evaluate on the same topology's test CSVs)
MRPI follows the repo's CSDI/ code (main_model.CSDI_OranPlatform, config/base.yaml: 4 layers, 64 channels, 50 diffusion steps, 300 epochs,
  batch 32, Adam lr 1e-3, random-mask training, windows of 48 rows x 64 KPI columns, per-KPI mean/std normalisation, nsample 20, 1%-99%
  quantile band of imputed samples).
Verification rule (repo exe_mrpi_*.py + mrpi_processing.py get_*_error): JVGAN-flagged points are the masked/imputed points; every other
  point is given. A flagged point is CONFIRMED if its real value lies outside the [q01, q99] band of the 20 imputed samples, otherwise it is
  rejected as a false alarm. An entity row is flagged if any of its KPIs has a confirmed point.
Deviations: the repo additionally compares the imputation error at the flagged position vs a shifted position (offset 0 vs 10/20, factor 1.1)
  and runs it per KPI group (radio/platform) to pick root-cause KPIs; this is KPI attribution (RCA side), not used here. One CSDI per
  64-column chunk (same chunking as the JVGAN stage). Metric/labels/thresholds identical to train_eval_spotlight_native.py (held-out-max
  threshold, point-wise F1, first 64 rows skipped, RECOVERY excluded, label = any stress)."""
import sys, os, json, time, yaml
CLEAR = "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline"
CSDI_DIR = f"{CLEAR}/baselines/spotlight_repo/src_extract/SpotLight-internal/CSDI"
sys.path.insert(0, f"{CLEAR}/baselines")
import numpy as np, pandas as pd, torch
import train_eval_spotlight_native as sl
sys.path.insert(0, CSDI_DIR)
from main_model import CSDI_OranPlatform
bd_orig = sl.bd_orig; DEV = sl.DEV
CWIN = 48; NS = int(os.environ.get("MRPI_NSAMP", 20)); CEPOCHS = int(os.environ.get("MRPI_EPOCHS", 300))
cfg = yaml.safe_load(open(f"{CSDI_DIR}/config/base.yaml")); cfg["model"]["is_unconditional"] = False; cfg["model"]["test_missing_ratio"] = 0.1
cfg["train"]["epochs"] = CEPOCHS


def cwindows(L):
    s = list(range(0, L - CWIN + 1, CWIN))
    if s[-1] != L - CWIN: s.append(L - CWIN)
    return s


class WinDS(torch.utils.data.Dataset):
    def __init__(self, W, M): self.W, self.M = W.astype(np.float32), M.astype(np.float32)
    def __len__(self): return len(self.W)
    def __getitem__(self, i): return {"observed_data": self.W[i], "observed_mask": self.M[i], "gt_mask": self.M[i], "timepoints": np.arange(CWIN)}


def make_windows(Xn):  # Xn [L,nf] normalised -> W [n,48,64], M [n,48,64]
    s = cwindows(len(Xn)); nf = Xn.shape[1]
    W = np.zeros((len(s), CWIN, 64), np.float32); M = np.zeros_like(W)
    for i, a in enumerate(s): W[i, :, :nf] = Xn[a:a + CWIN]; M[i, :, :nf] = 1
    return W, M, s


def train_csdi(Xn, tag):
    W, M, _ = make_windows(Xn)
    model = CSDI_OranPlatform(cfg, DEV, target_dim=64).to(DEV)
    loader = torch.utils.data.DataLoader(WinDS(W, M), batch_size=cfg["train"]["batch_size"], shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"], weight_decay=1e-6)
    p1, p2 = int(0.75 * CEPOCHS), int(0.9 * CEPOCHS)
    sch = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[p1, p2], gamma=0.1); t0 = time.time()
    for ep in range(CEPOCHS):
        model.train(); tot = 0.0; nb = 0
        for b in loader:
            opt.zero_grad(); loss = model(b); loss.backward(); opt.step(); tot += loss.item(); nb += 1
        sch.step()
        if (ep + 1) % 10 == 0 or ep == 0: print(f"  [{tag}] CSDI epoch {ep+1}/{CEPOCHS} loss={tot/nb:.5f} elapsed={time.time()-t0:.0f}s", flush=True)
    model.eval(); return model


@torch.no_grad()
def confirm(model, Xn, flag):
    """Xn [L,nf] normalised, flag [L,nf] bool (JVGAN-flagged). Returns confirmed [L,nf] bool."""
    L, nf = Xn.shape; W, M, st = make_windows(Xn); conf = np.zeros((L, nf), bool)
    F = np.zeros((len(st), CWIN, 64), np.float32)
    for i, a in enumerate(st): F[i, :, :nf] = flag[a:a + CWIN]
    todo = [i for i in range(len(st)) if F[i].any()]
    for j in range(0, len(todo), 16):
        ids = todo[j:j + 16]
        cond = torch.tensor(M[ids] * (1 - F[ids]))
        batch = {"observed_data": torch.tensor(W[ids]), "observed_mask": torch.tensor(M[ids]), "gt_mask": cond, "timepoints": torch.arange(CWIN).repeat(len(ids), 1)}
        smp = model.evaluate(batch, NS)[0]                       # [B,NS,K,L]
        lo = torch.quantile(smp, 0.01, dim=1); hi = torch.quantile(smp, 0.99, dim=1)   # [B,K,L]
        tgt = torch.tensor(W[ids]).to(DEV).permute(0, 2, 1)
        out = ((tgt < lo) | (tgt > hi)).permute(0, 2, 1).cpu().numpy()                  # [B,L,K]
        for k, i in enumerate(ids): conf[st[i]:st[i] + CWIN] = out[k][:, :nf] & flag[st[i]:st[i] + CWIN].astype(bool)
    return conf


def main():
    topo = sys.argv[1]
    N = {"cu1_du2": 1, "cu0_du0du1": 2, "cu2_du3du4du5": 3}[topo]
    sl.STRESS_ORDER = ["CPU", "MEM", "NET", "FLAP"]; sl.CSV_DIR = f"{CLEAR}/data_input/test_csv_cu1234du_vartraffic_CPU_MEM_NET_FLAP"
    reg = bd_orig.TOPOLOGY_REGISTRY[topo]
    n_du = len(bd_orig.TOPOLOGY_REGISTRY[topo]["du_ids"])
    # vartraffic files use generic names srscu0 / srsdu0..N-1 regardless of the checkpoint's own ids
    cu_id, du_ids, pci_ids = "srscu0", [f"srsdu{i}" for i in range(n_du)], list(range(1, n_du + 1)); gen_du, gen_pci = list(du_ids), list(pci_ids)
    z = dict(np.load(f"{CLEAR}/CU_DL_UDP_STRESS/{topo}_stress3/train.npz"))
    X, fcu, fdu = sl.feats_of(z["cu"], z["du"]); F = X.shape[1]; ch = sl.chunks(F)
    ck = torch.load(f"{CLEAR}/baselines/checkpoints/spotlight_native_{topo}.pt", weights_only=False)
    scale = ck["scale"]; Xs = X / scale; nwin = len(Xs) // sl.WIN; nv = max(int(nwin * 0.1), 1); cut = (nwin - nv) * sl.WIN
    Xho = Xs[cut:nwin * sl.WIN]
    jv = []
    for (a, b), st in zip(ch, ck["state"]):
        m = sl.JointVAE(**dict(sl.MP, hidden_dims=None)).to(DEV); m.load_state_dict(st); m.eval(); jv.append(m)
    ho = np.zeros_like(Xho)
    for (a, b), m in zip(ch, jv):
        _, s = sl.to_windows(Xho[:, a:b]); ho[:, a:b] = sl.residual(m, Xho[:, a:b], s, b - a)
    thr = ho.max(0)
    mean = X[:cut].mean(0); std = X[:cut].std(0); std[std <= 0] = 1.0
    print(f"[{topo}] feats={F} chunks={ch} JVGAN stage reused from checkpoint; held-out-max thr median={np.median(thr):.4f}", flush=True)
    csdi = []
    for i, (a, b) in enumerate(ch):
        p = f"{CLEAR}/baselines/checkpoints/csdi_mrpi_{topo}_chunk{i}.pt"
        if os.path.isfile(p):
            m = CSDI_OranPlatform(cfg, DEV, target_dim=64).to(DEV); m.load_state_dict(torch.load(p)); m.eval(); print(f"  loaded {p}", flush=True)
        else:
            m = train_csdi(((X[:cut] - mean) / std)[:, a:b], f"{topo} cols {a}:{b}"); torch.save(m.state_dict(), p)
        csdi.append(m)
    ent = {"cu": slice(0, fcu)}; ent.update({f"du{k}": slice(fcu + k * fdu, fcu + (k + 1) * fdu) for k in range(len(du_ids))})
    res = {}
    for st in sl.STRESS_ORDER:
        res[st] = {}
        tg = [("cu", "srscu0", gen_du, gen_pci, f"{sl.CSV_DIR}/test_1cu{N}du_srscu0_{st}_rep1.csv", "srscu0")]
        tg += [(f"du{k}", reg["cu_id"], reg["du_ids"], reg["pci_ids"], f"{sl.CSV_DIR}/test_{d}_{st}_rep1.csv", d) for k, d in enumerate(reg["du_ids"])]
        for key, cu_id, du_ids, pci_ids, p, e in tg:
            if not os.path.isfile(p): continue
            df = pd.read_csv(p); cols = df.columns.tolist()
            cu_raw = df[bd_orig.get_cu_columns(cu_id, cols)].fillna(0.0).astype(np.float32).values
            du_raw = np.stack([df[bd_orig.get_du_columns(d, pc, cols)].fillna(0.0).astype(np.float32).values for d, pc in zip(du_ids, pci_ids)], axis=1)
            lbl = df[f"{e}_stressType"].fillna(0).astype(int).values
            Xt, _, _ = sl.feats_of(cu_raw, du_raw); R = sl.res_all(jv, scale, Xt); flag = R > thr
            Xn = (Xt - mean) / std; conf = np.zeros_like(flag)
            t0 = time.time()
            for (a, b), m in zip(ch, csdi): conf[:, a:b] = confirm(m, Xn[:, a:b], flag[:, a:b])
            sle = ent[key]; K = sl.COLD_START_K
            l = (lbl[K:] != 0).astype(int); keep = np.ones(len(l), bool)
            if "phase" in df.columns: keep = df["phase"].values[K:] != "RECOVERY"
            pj = flag[:, sle].any(1).astype(int)[K:]; pm = conf[:, sle].any(1).astype(int)[K:]
            rj, rm = sl.f1pw(pj[keep], l[keep]), sl.f1pw(pm[keep], l[keep])
            res[st][key] = {"n_rows": int(keep.sum()), "jvgan": rj, "jvgan_mrpi": rm}
            print(f"  {st} {key}: JVGAN F1={rj['f1']:.3f} (tp={rj['tp']} fp={rj['fp']} fn={rj['fn']})  ->  +MRPI F1={rm['f1']:.3f} (tp={rm['tp']} fp={rm['fp']} fn={rm['fn']})  [{time.time()-t0:.0f}s]", flush=True)
    outp = f"{CLEAR}/baselines/spotlight_mrpi_vt1234_{topo}_results.json"
    json.dump(res, open(outp, "w"), indent=1); print(f"ALL DONE -- saved {outp}", flush=True)


if __name__ == "__main__":
    main()

"""ABLATION 2 (fully shared encoder): retrain LOO cu1-cu4 on CU_DL_UDP_STRESS (downlink only), original registry.
Model: FullySharedTopoAR (src/model_ablation_A2_fully_shared.py, unchanged) -- one shared encoder, K/V and decoder for CU and DUs.
Normalization stays ON (beta1 N_DU correction + /N_DU on CU tx/rx); all 7 CU / 30 DU features; same hyperparameters as the full model.
The class natively handles a 6-feature CU; to keep all 7 CU features the script overrides model.cu_idx at runtime to [0,1,2,4,5,28,29]
(CU cpu,mem_pct,mem_bytes,tx,rx,tx-rx,tx/rx -> DU slots). Reload a checkpoint the same way (override cu_idx BEFORE load_state_dict).
Output: model_ABL2_sharedEnc_DLUDP/. Logs: ablation2_training_log.jsonl, ablation2_training_summary.json
Run: nohup python3 -u retrain_loo_abl2_shared.py > retrain_loo_abl2_shared.log 2>&1 &
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from preprocess import fit_bundle, transform_stream
from model_calibrated import CalibratedTopoAR, feat_norm_calibrated
from dataset import TopologySequenceDataset, MultiTopologyBatchSampler, collate_windows
from scoring import lift_score
from fit_ndu_beta1 import fit_betas
from model_ablation_A2_fully_shared import FullySharedTopoAR
import json, datetime

# =============================================================================
# CONFIG -- identical to run_experiment_cpu_corrected.py except CKPT_DIR and
# the live-fit beta1 (see module docstring).
# =============================================================================
BASE_DIR = Path("CU_DL_UDP_STRESS")
NDU = {"cu1_du2": 1, "cu0_du0du1": 2, "cu2_du3du4du5": 3, "cu3_du6du7du8du9": 4}
LABEL = {"cu1_du2": "cu1", "cu0_du0du1": "cu2", "cu2_du3du4du5": "cu3", "cu3_du6du7du8du9": "cu4"}

# User-specified LOO order: train-on-{cu1,cu2,cu3}->held_out cu4, then
# train-on-{cu2,cu3,cu4}->held_out cu1, etc.
HELD_OUT_ORDER = ["cu3_du6du7du8du9", "cu1_du2", "cu0_du0du1", "cu2_du3du4du5"]

CKPT_DIR = Path("model_ABL2_sharedEnc_DLUDP")
CKPT_PREFIX = "normfix_"

CU_FEAT_SLICE = [0, 1, 2, 5, 6]
DU_FEAT_SLICE = [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20,
                 26, 27, 28, 29, 30, 31, 32, 33, 35]
CU_IRATE_IDX = [0, 3, 4]
DU_IRATE_IDX = [0, 3, 4, 5]
IMPUTE = True

PREPROCESS_VERSION = "v0"
CU_ZV_IDX, DU_ZV_IDX = [], []

EMBED_DIM, WINDOW_LEN, BATCH_SIZE = 32, 64, 256
EPOCHS, PATIENCE, LR = 150, 5, 5e-4
VAL_FRAC, CAL_FRAC, SEED = 0.1, 0.2, 42
COLD_START_K = WINDOW_LEN
CU_THRESHOLD_PCT = DU_THRESHOLD_PCT = 99.9

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TRAIN_ONLY = not (BASE_DIR / f"cu1_du2_stress3" / "test.npz").exists()

# =============================================================================
# HELPERS (unchanged from run_experiment_cpu_corrected.py)
# =============================================================================

def load_npz(topo, split):
    p = BASE_DIR / f"{topo}_stress3" / f"{split}.npz"
    assert p.exists(), f"File not found: {p}"
    return dict(np.load(p))

def impute_cpu_glitch(arr, irate_idx, eps=1e-6):
    arr = arr.copy()
    for t in range(1, len(arr)):
        if arr.ndim == 2:
            glitch = arr[t, irate_idx] < eps
            arr[t, irate_idx] = np.where(glitch, arr[t - 1, irate_idx], arr[t, irate_idx])
        else:
            glitch = arr[t, :, irate_idx] < eps
            arr[t, :, irate_idx] = np.where(glitch, arr[t - 1, :, irate_idx], arr[t, :, irate_idx])
    return arr

def make_slice_features(beta1):
    """beta1: dict with 'cpu','mem_pct','mem_bytes' -- fit live per split via fit_betas()."""
    def slice_features(z):
        cu = z["cu"].astype(np.float32)
        du = z["du"].astype(np.float32)
        N_DU = du.shape[1]
        cu[:, 5] = cu[:, 5] / N_DU
        cu[:, 6] = cu[:, 6] / N_DU
        cu = cu[:, CU_FEAT_SLICE]
        du = du[:, :, DU_FEAT_SLICE]
        if IMPUTE:
            cu = impute_cpu_glitch(cu, CU_IRATE_IDX)
            du = impute_cpu_glitch(du, DU_IRATE_IDX)
        # beta1 N_DU-correction (cpu/mem_pct/mem_bytes only, CU-only, anchored at N_DU=1)
        cu[:, 0] = cu[:, 0] - beta1["cpu"] * (N_DU - 1)
        cu[:, 1] = cu[:, 1] - beta1["mem_pct"] * (N_DU - 1)
        cu[:, 2] = cu[:, 2] - beta1["mem_bytes"] * (N_DU - 1)
        _tx, _rx = cu[:, 3:4], cu[:, 4:5]
        cu = np.concatenate([cu, _tx - _rx, _tx / (_rx + 1e-6)], axis=1)
        _du_tx, _du_rx = du[:, :, 4:5], du[:, :, 5:6]
        du = np.concatenate([du, _du_tx - _du_rx, _du_tx / (_du_rx + 1e-6)], axis=2)
        block_id = z["block_id"].astype(np.int64)
        return cu, du, block_id
    return slice_features

def phase_preprocess(train_zs, train_topos, slice_features):
    raw_streams = []
    for z in train_zs:
        cu, du, bid = slice_features(z)
        raw_streams.append({"cu": cu, "du": du, "block_id": bid})
    bundle = fit_bundle(raw_streams, CU_ZV_IDX, DU_ZV_IDX, version=PREPROCESS_VERSION)
    streams = []
    for i, raw in enumerate(raw_streams):
        cu_s, du_s, _, kept_bid = transform_stream(bundle, raw["cu"], raw["du"], raw["block_id"])
        print(f"  topo[{i}] {train_topos[i]:18s}  cu_s {cu_s.shape}  du_s {du_s.shape}  "
              f"(mu={cu_s.mean():+.3f}, sigma={cu_s.std():.3f})", flush=True)
        streams.append((cu_s, du_s, kept_bid))
    return bundle, streams

def phase_train(fit_streams, train_topos, model_ckpt):
    cu_dim = fit_streams[0][0].shape[1]
    du_dim = fit_streams[0][1].shape[2]
    train_subsets, val_subsets, train_lens, val_lens = [], [], [], []
    rng = np.random.RandomState(SEED)
    for i, (cu_s, du_s, bid) in enumerate(fit_streams):
        ds = TopologySequenceDataset(cu_s, du_s, bid, window_len=WINDOW_LEN, stride=1)
        n = len(ds)
        perm = rng.permutation(n)
        n_val = max(1, int(round(VAL_FRAC * n)))
        val_idx, train_idx = perm[:n_val], perm[n_val:]
        train_subsets.append(torch.utils.data.Subset(ds, train_idx))
        val_subsets.append(torch.utils.data.Subset(ds, val_idx))
        train_lens.append(len(train_idx)); val_lens.append(len(val_idx))
        print(f"  topo[{i}] {train_topos[i]:18s} N_DU={du_s.shape[1]}  windows={n}  "
              f"(train={len(train_idx)}, val={len(val_idx)})", flush=True)

    train_concat = torch.utils.data.ConcatDataset(train_subsets)
    val_concat = torch.utils.data.ConcatDataset(val_subsets)
    train_loader = DataLoader(train_concat,
        batch_sampler=MultiTopologyBatchSampler(train_lens, BATCH_SIZE, shuffle=True, seed=SEED),
        collate_fn=collate_windows)
    val_loader = DataLoader(val_concat,
        batch_sampler=MultiTopologyBatchSampler(val_lens, BATCH_SIZE, shuffle=False, seed=SEED),
        collate_fn=collate_windows)

    torch.manual_seed(SEED)
    model = FullySharedTopoAR(cu_dim=cu_dim, du_dim=du_dim, embed_dim=EMBED_DIM).to(DEVICE)
    assert cu_dim == 7 and du_dim == 30
    model.cu_idx = torch.tensor([0, 1, 2, 4, 5, du_dim - 2, du_dim - 1], dtype=torch.long, device=DEVICE)  # 7 CU features -> DU slots
    optim = torch.optim.Adam(model.parameters(), lr=LR)

    best_val_loss, patience_count, best_state = float("inf"), 0, None
    t0 = time.time(); last_epoch = 0; best_epoch = 0; stop_reason = "max_epochs"
    for epoch in range(1, EPOCHS + 1):
        model.train(); tr_loss = 0.0
        for batch in train_loader:
            cu_b = batch["cu"].to(DEVICE); du_b = batch["du"].to(DEVICE)
            cu_hat, du_hat = model(cu_b, du_b)
            loss = (((cu_hat[:, :-1] - cu_b[:, 1:]) ** 2).mean() +
                    ((du_hat[:, :-1] - du_b[:, 1:]) ** 2).mean())
            optim.zero_grad(); loss.backward(); optim.step()
            tr_loss += loss.item()

        model.eval(); val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                cu_b = batch["cu"].to(DEVICE); du_b = batch["du"].to(DEVICE)
                cu_hat, du_hat = model(cu_b, du_b)
                val_loss += (((cu_hat[:, :-1] - cu_b[:, 1:]) ** 2).mean() +
                             ((du_hat[:, :-1] - du_b[:, 1:]) ** 2).mean()).item()
        val_loss /= max(len(val_loader), 1)
        last_epoch = epoch

        if epoch % 5 == 0 or epoch == 1:
            print(f"  epoch {epoch:3d}/{EPOCHS}  tr={tr_loss/len(train_loader):.5f}  "
                  f"val={val_loss:.5f}  best={best_val_loss:.5f}  patience={patience_count}/{PATIENCE}  "
                  f"elapsed={time.time()-t0:.0f}s", flush=True)

        if val_loss < best_val_loss - 1e-5:
            best_val_loss, patience_count = val_loss, 0; best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                stop_reason = "early_stop"
                print(f"  Early stop at epoch {epoch}  (best_val={best_val_loss:.5f})", flush=True)
                break

    model.load_state_dict(best_state)
    n_train_rows = sum(len(f[0]) for f in fit_streams)
    torch.save({"state_dict": best_state, "cu_dim": cu_dim, "du_dim": du_dim,
                "embed_dim": EMBED_DIM, "cal_frac": CAL_FRAC, "n_train_rows": n_train_rows,
                "topos": list(train_topos), "preprocess": PREPROCESS_VERSION}, model_ckpt)
    print(f"  Model saved -> {model_ckpt}  (train time {time.time()-t0:.0f}s)", flush=True)
    return model, dict(epochs_run=last_epoch, best_epoch=best_epoch, best_val_loss=float(best_val_loss), stop_reason=stop_reason, train_seconds=time.time()-t0)

def phase_infer(model, cu_s, du_s):
    model.eval()
    cu_t = torch.tensor(cu_s).unsqueeze(0).to(DEVICE)
    du_t = torch.tensor(du_s).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        cu_hat, du_hat = model(cu_t, du_t)
    cu_sqerr = (cu_hat[0, :-1] - cu_t[0, 1:]).pow(2).cpu().numpy()
    du_sqerr = (du_hat[0, :-1] - du_t[0, 1:]).pow(2).cpu().numpy()
    return cu_sqerr, du_sqerr

def run_one(train_topos, test_topo, split_idx, n_splits):
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    model_ckpt = CKPT_DIR / f"{CKPT_PREFIX}model_ckpt_test_{test_topo}.pt"

    print(f"\n{'='*90}", flush=True)
    print(f"  LOO SPLIT {split_idx}/{n_splits}:  held_out={LABEL[test_topo]} ({test_topo})   "
          f"train=[{', '.join(LABEL[t] for t in train_topos)}]", flush=True)
    print(f"{'='*90}", flush=True)

    t_split = time.time()
    train_pairs = [(t, NDU[t]) for t in train_topos]
    print(f"\n[0] Fitting beta1 N_DU-correction live from {train_topos} (fit_ndu_beta1.fit_betas) ...", flush=True)
    beta1 = fit_betas(train_pairs, verbose=True)
    print(f"  -> beta1 = {beta1}", flush=True)
    slice_features = make_slice_features(beta1)

    print(f"\n[1] Loading {len(train_topos)} train topologies, fitting {PREPROCESS_VERSION} scaler ...", flush=True)
    train_zs = [load_npz(t, "train") for t in train_topos]
    bundle, train_streams = phase_preprocess(train_zs, train_topos, slice_features)

    print(f"\n[2] Per-topology fit/cal split (cal_frac={CAL_FRAC}) ...", flush=True)
    fit_streams, cal_streams = [], []
    for i, (cu_s, du_s, kept_bid) in enumerate(train_streams):
        n_total = len(cu_s)
        n_cal = int(round(CAL_FRAC * n_total))
        n_fit = n_total - n_cal
        fit_streams.append((cu_s[:n_fit], du_s[:n_fit], kept_bid[:n_fit]))
        cal_streams.append((cu_s[n_fit:], du_s[n_fit:]))
        print(f"  topo[{i}] {train_topos[i]:18s} total={n_total}  fit={n_fit}  cal={n_cal}", flush=True)

    print(f"\n[3] Training CalibratedTopoAR on {len(train_topos)} topologies "
          f"(cu_dim={fit_streams[0][0].shape[1]}, du_dim={fit_streams[0][1].shape[2]}, embed={EMBED_DIM}) ...", flush=True)
    model, tinfo = phase_train(fit_streams, train_topos, model_ckpt)

    print(f"\n[4] Inference on held-out CAL streams (pooled for calibration) ...", flush=True)
    cu_sqerr_pool, du_sqerr_pool = [], []
    for i, (cu_s_cal, du_s_cal) in enumerate(cal_streams):
        cu_sq, du_sq = phase_infer(model, cu_s_cal, du_s_cal)
        cu_sqerr_pool.append(cu_sq[COLD_START_K:])
        du_sqerr_pool.append(du_sq[COLD_START_K:].reshape(-1, du_sq.shape[-1]))
    cu_sqerr_n = np.concatenate(cu_sqerr_pool, axis=0)
    du_sqerr_flt = np.concatenate(du_sqerr_pool, axis=0)

    print(f"\n[5] Calibrating thresholds on pooled cal stream ...", flush=True)
    cu_fn = feat_norm_calibrated(cu_sqerr_n)
    du_fn = feat_norm_calibrated(du_sqerr_flt)
    cu_thr = float(np.percentile(lift_score(cu_sqerr_n, cu_fn), CU_THRESHOLD_PCT))
    du_thr = float(np.percentile(lift_score(du_sqerr_flt, du_fn), DU_THRESHOLD_PCT))
    print(f"  CU threshold (p{CU_THRESHOLD_PCT}): {cu_thr:.4f}   DU threshold (p{DU_THRESHOLD_PCT}): {du_thr:.4f}", flush=True)

    print(f"\n[DONE] split {split_idx}/{n_splits} (held_out={LABEL[test_topo]}) complete. "
          f"Checkpoint: {model_ckpt}", flush=True)
    rec = dict(ts=datetime.datetime.now().isoformat(timespec="seconds"), ablation="A2_fully_shared_encoder", held_out=LABEL[test_topo], held_out_topo=test_topo,
               train=[LABEL[t] for t in train_topos], split_total_seconds=time.time()-t_split, ckpt=str(model_ckpt), **tinfo)
    open("ablation2_training_log.jsonl","a").write(json.dumps(rec)+"\n")
    return {"held_out": test_topo, "tinfo": tinfo, "train_topos": train_topos, "beta1": beta1,
            "ckpt": str(model_ckpt), "cu_thr": cu_thr, "du_thr": du_thr}

def main():
    print(f"RETRAIN LOO cu1,cu2,cu3,cu4 WITH BETA1 -- device={DEVICE}  "
          f"out_dir={CKPT_DIR}  TRAIN_ONLY={TRAIN_ONLY}", flush=True)
    all_topos = list(NDU.keys())
    summary = []
    t_start = time.time()
    for idx, held_out in enumerate(HELD_OUT_ORDER, start=1):
        train_topos = [t for t in all_topos if t != held_out]
        r = run_one(train_topos, held_out, idx, len(HELD_OUT_ORDER))
        summary.append(r)

    print(f"\n\n{'='*90}", flush=True)
    print(f"  ALL {len(HELD_OUT_ORDER)} LOO SPLITS DONE  (total elapsed {time.time()-t_start:.0f}s)", flush=True)
    print(f"{'='*90}", flush=True)
    tot=time.time()-t_start
    json.dump(dict(ablation="A2_fully_shared_encoder", total_seconds=tot, total_hours=tot/3600, splits=[dict(held_out=LABEL[r["held_out"]], **r["tinfo"]) for r in summary]), open("ablation2_training_summary.json","w"), indent=1)
    for r in summary:
        print(f"  held_out={LABEL[r['held_out']]:4s} ({r['held_out']:18s})  "
              f"trained_on=[{', '.join(LABEL[t] for t in r['train_topos'])}]  "
              f"beta1={ {k: round(v,6) for k,v in r['beta1'].items()} }  "
              f"cu_thr={r['cu_thr']:.2f}  du_thr={r['du_thr']:.2f}  ckpt={r['ckpt']}", flush=True)

if __name__ == "__main__":
    main()

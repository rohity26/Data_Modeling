"""TranAD re-scored with the OFFICIAL TranAD evaluation (imperial-qore/TranAD main.py + src/pot.py + src/spot.py).
Usage: python rescore_tranad_native.py <topology>

Official protocol reproduced:
 - score per timestep = mean over features of MSE(O2, last window row)   (lossFinal = mean(loss, axis=1))
 - train scores (same function on the train windows) -> POT initialisation; threshold never sees test labels
 - pot_eval: SPOT(q), initialize(level=lms) (lms *= 0.999 on failure), run(dynamic=False),
             pot_th = mean(thresholds) * lm[1]
 - prediction = score > pot_th, then OmniAnomaly point-adjust, P/R/F1 on that (repo headline metric)
Dataset-format adaptations only: SPOT params (q=1e-4 per paper; level 0.999 / multiplier 1 = repo's generic 'synthetic'/'WADI' entry,
as the repo has no entry for our dataset), RECOVERY rows excluded and first 64 rows skipped like every other eval here,
labels: any stress (!=0) as in the repo's labelsFinal. Point-wise F1 (no adjust) is reported alongside.
"""
import sys, json, os
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline")
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline/baselines")
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/src")
import numpy as np, pandas as pd, torch, torch.nn as nn
from math import log, floor
from scipy.optimize import minimize
import build_dataset as bd_orig
from preprocess import transform_stream
from tranad_model import TranAD, convert_to_windows
from train_eval_tranad_cu0_du0du1 import slice_features, combine, point_adjust

CLEAR = "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline"
CSV_DIR = f"{CLEAR}/data_input/test_csv_dl_udp_2iface"
N_WINDOW = 10; COLD_START_K = 64; STRESS_ORDER = ["CPU", "MEM", "NET"]
POT_Q = 1e-4; POT_LEVEL = 0.999; POT_MULT = 1.0


# ---------------- SPOT (numpy port of src/spot.py, static path as used by pot_eval) ----------------
def _u(s): return 1 + np.log(s).mean()
def _v(s): return np.mean(1 / s)
def _w(Y, t): s = 1 + t * Y; return _u(s) * _v(s) - 1
def _jac_w(Y, t):
    s = 1 + t * Y; us, vs = _u(s), _v(s)
    return us * ((1 / t) * (-vs + np.mean(1 / s ** 2))) + vs * ((1 / t) * (1 - vs))

def _roots(fun, jac, bounds, npoints):
    step = (bounds[1] - bounds[0]) / (npoints + 1)
    if step == 0: bounds, step = (0, 1e-4), 1e-5
    X0 = np.arange(bounds[0] + step, bounds[1], step)
    def obj(X):
        g = 0.0; j = np.zeros(X.shape)
        for i, x in enumerate(X):
            fx = fun(x); g += fx ** 2; j[i] = 2 * fx * jac(x)
        return g, j
    opt = minimize(obj, X0, method="L-BFGS-B", jac=True, bounds=[(bounds[0], bounds[1])] * len(X0))
    return np.unique(np.round(opt.x, 5))

def _loglik(Y, gamma, sigma):
    n = Y.size
    if gamma != 0: return -n * log(sigma) - (1 + 1 / gamma) * np.log(1 + (gamma / sigma) * Y).sum()
    return -n * (1 + log(Y.mean()))   # correct exponential sign (repo's gamma=0 branch has the opposite sign)

def grimshaw(peaks, epsilon=1e-8, n_points=10):
    Ym, YM, Ymean = peaks.min(), peaks.max(), peaks.mean()
    a = -1 / YM
    if abs(a) < 2 * epsilon: epsilon = abs(a) / n_points
    a = a + epsilon
    b = 2 * (Ymean - Ym) / (Ymean * Ym); c = 2 * (Ymean - Ym) / (Ym ** 2)
    left = _roots(lambda t: _w(peaks, t), lambda t: _jac_w(peaks, t), (a + epsilon, -epsilon), n_points)
    right = _roots(lambda t: _w(peaks, t), lambda t: _jac_w(peaks, t), (b, c), n_points)
    zeros = np.concatenate((left, right))
    g_best, s_best, ll_best = 0, Ymean, _loglik(peaks, 0, Ymean)
    for z in zeros:
        gamma = _u(1 + z * peaks) - 1; sigma = gamma / z; ll = _loglik(peaks, gamma, sigma)
        if ll > ll_best: g_best, s_best, ll_best = gamma, sigma, ll
    return g_best, s_best

def pot_threshold(init_score, score, q=POT_Q, level=POT_LEVEL, mult=POT_MULT):
    lms = level
    while True:
        try:
            lv = lms - floor(lms); n_init = init_score.size
            S = np.sort(init_score); init_thr = S[int(lv * n_init)]
            peaks = init_score[init_score > init_thr] - init_thr
            g, s = grimshaw(peaks)
            r = n_init * q / peaks.size
            ext = init_thr + (s / g) * (pow(r, -g) - 1) if g != 0 else init_thr - s * log(r)
            break
        except Exception:
            lms = lms * 0.999
    ths = []
    for x in score:                       # run(dynamic=False) as modified in TranAD's spot.py
        if x > init_thr: ext = init_thr
        ths.append(ext)
    return float(np.mean(ths) * mult)


# ---------------- scoring ----------------
def window_scores(model, combined):
    data = torch.tensor(combined, dtype=torch.float64)
    windows = convert_to_windows(data, N_WINDOW)
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(windows), 4096):
            w = windows[i:i + 4096].permute(1, 0, 2)
            elem = w[-1, :, :].view(1, -1, w.shape[2])
            x1, x2 = model(w, elem)
            out.append(nn.MSELoss(reduction="none")(x2, elem)[0].mean(dim=1).numpy())
    return np.concatenate(out)   # entry i reconstructs row max(i-1,0)


def prf(pred, lab):
    tp = int(((pred == 1) & (lab == 1)).sum()); fp = int(((pred == 1) & (lab == 0)).sum()); fn = int(((pred == 0) & (lab == 1)).sum())
    p = tp / (tp + fp + 1e-9); r = tp / (tp + fn + 1e-9)
    return {"f1": 2 * p * r / (p + r + 1e-9), "p": p, "r": r, "tp": tp, "fp": fp, "fn": fn}


def eval_file(cu_id, du_ids, pci_ids, model, bundle, thr, path, label_col):
    df = pd.read_csv(path); cols = df.columns.tolist()
    cu_raw = df[bd_orig.get_cu_columns(cu_id, cols)].fillna(0.0).astype(np.float32).values
    du_raw = np.stack([df[bd_orig.get_du_columns(d, p, cols)].fillna(0.0).astype(np.float32).values
                       for d, p in zip(du_ids, pci_ids)], axis=1)
    lbl = df[label_col].fillna(0).astype(int).values
    ph = df["phase"].values if "phase" in df.columns else None
    cu_f, du_f = slice_features(cu_raw, du_raw)
    cu_s, du_s, _, _ = transform_stream(bundle, cu_f, du_f, np.zeros(len(cu_f), dtype=np.int64))
    sc_full = window_scores(model, combine(cu_s, du_s))
    idx = np.arange(COLD_START_K, len(sc_full)); rows = np.maximum(idx - 1, 0)
    sc = sc_full[idx]; l = (lbl[rows] != 0).astype(int)
    pot_th = thr(sc)                      # POT over the test score stream, init from TRAIN scores (labels unused)
    pred = (sc > pot_th).astype(int)
    if ph is not None:
        m = ph[rows] != "RECOVERY"; sc, l, pred = sc[m], l[m], pred[m]
    r_pw = prf(pred, l); r_pa = prf(point_adjust(pred, l), l)
    return {"pot_threshold": pot_th, "f1_pointadjusted": r_pa["f1"], "f1_pointwise": r_pw["f1"],
            "pa": r_pa, "pw": r_pw, "n_rows": len(l)}


def main():
    topo = sys.argv[1]; cfg = bd_orig.TOPOLOGY_REGISTRY[topo]
    cu_id, du_ids, pci_ids = cfg["cu_id"], cfg["du_ids"], cfg["pci_ids"]
    ck = torch.load(f"{CLEAR}/baselines/checkpoints/tranad_{topo}.pt", map_location="cpu", weights_only=False)
    feats, bundle = ck["feats"], ck["bundle"]
    model = TranAD(feats, lr=1e-4, n_window=N_WINDOW, batch=128).double(); model.load_state_dict(ck["state_dict"])
    z = dict(np.load(f"{CLEAR}/CU_DL_UDP_STRESS/{topo}_stress3/train.npz"))
    cu, du = slice_features(z["cu"], z["du"]); bid = z["block_id"].astype(np.int64)
    cu_s, du_s, _, _ = transform_stream(bundle, cu, du, bid)
    train_scores = window_scores(model, combine(cu_s, du_s))
    print(f"[{topo}] train scores n={len(train_scores)} mean={train_scores.mean():.5f} p99.9={np.quantile(train_scores,0.999):.5f}", flush=True)
    thr = lambda s: pot_threshold(train_scores, s)
    res = {}
    for st in STRESS_ORDER:
        res[st] = {}
        ents = [("cu", cu_id, f"{cu_id}_stressType")] + [(f"du{k}", d, f"{d}_stressType") for k, d in enumerate(du_ids)]
        for key, ent, lc in ents:
            p = f"{CSV_DIR}/test_{ent}_{st}_rep1.csv"
            if not os.path.isfile(p): continue
            r = eval_file(cu_id, du_ids, pci_ids, model, bundle, thr, p, lc); res[st][key] = r
            print(f"  {st} {key:4s}: F1_PA={r['f1_pointadjusted']:.3f} F1_pointwise={r['f1_pointwise']:.3f} thr={r['pot_threshold']:.5f}", flush=True)
    out = f"{CLEAR}/baselines/tranad_native_{topo}_results.json"
    json.dump(res, open(out, "w"), indent=1); print(f"ALL DONE -- saved {out}", flush=True)


if __name__ == "__main__":
    main()

"""TOPAZ decoupled attention dimension d_a (EMBED_DIM=32, DecoupledAttnTopoAR, beta1+N_DU norm ON) 6-topology LOO eval. usage: python eval_full_da_6topo_loo_vartraffic.py <d_a: 16|8> cu1 cu2 cu3  (held-out labels to score). Original docstring: ABLATION 5 on 6 topologies LOO eval: each model scored on its OWN held-out topology only.
base: Ablation 1 / Ablation 2 eval on the VARYING-TRAFFIC collections (CPU/MEM/NET/FLAP), NDT + SVR dynamic alpha.
usage: python eval_vartraffic_abl.py {1|2}
Models: 4 LOO ckpts (cu1,4,7,10). Targets scored by every model: cu1,cu4,cu7,cu10 (LOO on its own held-out one) and cu2,cu3 (big->small).
Test folders: cu7 -> test_csv_cu7du_vartraffic_CPU_MEM_NET_FLAP; cu10 -> test_csv_cu10du_vartraffic_CPU_MEM_NET_FLAP;
cu1,cu2,cu3,cu4 -> test_csv_cu1234du_vartraffic_CPU_MEM_NET_FLAP (CU files test_1cu{N}du_srscu0_*, DU files test_srsdu{K}_* with original-registry ids)."""
import sys, json, os
ABL = 2  # ABL=2 -> normalization ON (beta1 + /N_DU); model is CalibratedTopoAR (full Topaz)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))
import numpy as np, pandas as pd, torch
from sklearn.svm import SVR
import build_dataset as bd_orig
import build_dataset_1_4_7_10 as bd_new
from preprocess import fit_bundle, transform_stream
from model_calibrated import CalibratedTopoAR, feat_norm_calibrated
from model_da import DecoupledAttnTopoAR
from model_ablation_A5_no_hidden_layernorm import NoHiddenLNTopoAR
from model_ablation_A3_meanpool_no_attention import MeanPoolTopoAR
from scoring import lift_score
import ndt_threshold as ndt

DATA_DIR = f"{HERE}/data_input"; 
DA = int(sys.argv[1]); sys.argv = [sys.argv[0]] + sys.argv[2:]
CKPT_DIR = f"{HERE}/model_6TOPO_LOO_beta1norm_da{DA}"
BASE_DIRS = {"cu1_du2":"CU_DL_UDP_STRESS","cu0_du0du1":"CU_DL_UDP_STRESS","cu2_du3du4du5":"CU_DL_UDP_STRESS","cu3_du6du7du8du9":"CU_DL_UDP_STRESS","cu0_7du":"CU_1_4_7_10_STRESS","cu0_10du":"CU_1_4_7_10_STRESS"}
OUT_JSON = f"{HERE}/eval_full_da{DA}_6topo_loo_vartraffic_results.json"
Z_VALUES = np.arange(2.5, 20.01, 0.5); BASE_ALPHA = 0.05
ALPHA_CANDIDATES = np.arange(0.05, 0.65, 0.05); SHIFT_GRID = [0.0,0.5,1.0,1.5,2.0,3.0,4.0,5.0,7.0,10.0]
BLOCK_LEN, QUIET_LEN, ROLL_WINDOW = 250, 300, 64
CU_FEAT_SLICE = [0,1,2,5,6]
DU_FEAT_SLICE = [0,1,2,4,5,6,7,8,9,10,11,12,13,14,16,17,18,19,20,26,27,28,29,30,31,32,33,35]
CU_IRATE_IDX = [0,3,4]; DU_IRATE_IDX = [0,3,4,5]
CAL_FRAC = 0.2; COLD_START_K = 64
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
STYPE_NUM = {"CPU":1,"MEM":2,"NET":3,"FLAP":4}; STRESS_ORDER = ["CPU","MEM","NET","FLAP"]
TOPOS = ["cu1_du2","cu0_du0du1","cu2_du3du4du5","cu3_du6du7du8du9","cu0_7du","cu0_10du"]
LABEL = {"cu1_du2":"cu1","cu0_du0du1":"cu2","cu2_du3du4du5":"cu3","cu3_du6du7du8du9":"cu4","cu0_7du":"cu7","cu0_10du":"cu10"}
BETA1 = {}
V1234 = "test_csv_cu1234du_vartraffic_CPU_MEM_NET_FLAP"
def generic(n): return {"cu_id":"srscu0","du_ids":[f"srsdu{i}" for i in range(n)],"pci":list(range(1,n+1)),"bd":bd_new}
def named(topo): c = bd_orig.TOPOLOGY_REGISTRY[topo]; return {"cu_id":c["cu_id"],"du_ids":c["du_ids"],"pci":c["pci_ids"],"bd":bd_orig}
# target: name, n_du, cu_file(stress), cu_cfg (generic ids for the CU file), du_cfg (ids for DU files), du_file(du_id, stress)
TARGETS = {
 "cu1":  {"n":1, "dir":V1234, "cu_file":lambda s:f"test_1cu1du_srscu0_{s}_rep1.csv", "cu_cfg":generic(1),  "du_cfg":named("cu1_du2"),         "du_file":lambda d,s:f"test_{d}_{s}_rep1.csv"},
 "cu2":  {"n":2, "dir":V1234, "cu_file":lambda s:f"test_1cu2du_srscu0_{s}_rep1.csv", "cu_cfg":generic(2),  "du_cfg":named("cu0_du0du1"),        "du_file":lambda d,s:f"test_{d}_{s}_rep1.csv"},
 "cu3":  {"n":3, "dir":V1234, "cu_file":lambda s:f"test_1cu3du_srscu0_{s}_rep1.csv", "cu_cfg":generic(3),  "du_cfg":named("cu2_du3du4du5"),    "du_file":lambda d,s:f"test_{d}_{s}_rep1.csv"},
 "cu4":  {"n":4, "dir":V1234, "cu_file":lambda s:f"test_1cu4du_srscu0_{s}_rep1.csv", "cu_cfg":generic(4),  "du_cfg":named("cu3_du6du7du8du9"), "du_file":lambda d,s:f"test_{d}_{s}_rep1.csv"},
 "cu7":  {"n":7, "dir":"test_csv_cu7du_vartraffic_CPU_MEM_NET_FLAP",  "cu_file":lambda s:f"test_srscu0_{s}_rep1.csv", "cu_cfg":generic(7),  "du_cfg":generic(7),  "du_file":lambda d,s:f"test_{d}_{s}_rep1.csv"},
 "cu10": {"n":10,"dir":"test_csv_cu10du_vartraffic_CPU_MEM_NET_FLAP", "cu_file":lambda s:f"test_srscu0_{s}_rep1.csv", "cu_cfg":generic(10), "du_cfg":generic(10), "du_file":lambda d,s:f"test_{d}_{s}_rep1.csv"},
}


def impute(arr, idx, eps=1e-6):
    arr = arr.copy()
    for t in range(1, len(arr)):
        if arr.ndim == 2:
            g = arr[t, idx] < eps; arr[t, idx] = np.where(g, arr[t-1, idx], arr[t, idx])
        else:
            g = arr[t, :, idx] < eps; arr[t, :, idx] = np.where(g, arr[t-1, :, idx], arr[t, :, idx])
    return arr

def slice_features(cu_raw, du_raw):
    cu = cu_raw.astype(np.float32).copy(); du = du_raw.astype(np.float32).copy()
    N_DU = du.shape[1]
    if ABL in (2, 3): cu[:, 5] = cu[:, 5] / N_DU; cu[:, 6] = cu[:, 6] / N_DU
    cu = cu[:, CU_FEAT_SLICE]; du = du[:, :, DU_FEAT_SLICE]
    cu = impute(cu, CU_IRATE_IDX); du = impute(du, DU_IRATE_IDX)
    if ABL in (2, 3):
        cu[:, 0] -= BETA1["cpu"] * (N_DU - 1); cu[:, 1] -= BETA1["mem_pct"] * (N_DU - 1); cu[:, 2] -= BETA1["mem_bytes"] * (N_DU - 1)
    tx, rx = cu[:,3:4], cu[:,4:5]; cu = np.concatenate([cu, tx-rx, tx/(rx+1e-6)], axis=1)
    dtx, drx = du[:,:,4:5], du[:,:,5:6]; du = np.concatenate([du, dtx-drx, dtx/(drx+1e-6)], axis=2)
    return cu, du

def infer(model, cu_s, du_s):
    model.eval()
    cu_t = torch.tensor(cu_s).unsqueeze(0).to(DEVICE); du_t = torch.tensor(du_s).unsqueeze(0).to(DEVICE)
    with torch.no_grad(): cu_hat, du_hat = model(cu_t, du_t)
    return (cu_hat[0,:-1]-cu_t[0,1:]).pow(2).cpu().numpy(), (du_hat[0,:-1]-du_t[0,1:]).pow(2).cpu().numpy()

def metrics(pred, lbl):
    tp=int(((pred==1)&(lbl==1)).sum()); fp=int(((pred==1)&(lbl==0)).sum()); fn=int(((pred==0)&(lbl==1)).sum())
    p=tp/(tp+fp+1e-9); r=tp/(tp+fn+1e-9); return {"tp":tp,"fp":fp,"fn":fn,"f1":2*p*r/(p+r+1e-9)}

def ewma_var(x, a):
    out=np.empty_like(x,dtype=np.float64); out[0]=x[0]
    for i in range(1,len(x)): out[i]=a[i]*x[i]+(1-a[i])*out[i-1]
    return out

def train_svr(pool, rng, eps_here):
    mu, sg = float(pool.mean()), float(pool.std()); pairs=[]
    for sh in SHIFT_GRID:
        i0 = rng.integers(0, max(1, len(pool)-(2*QUIET_LEN+BLOCK_LEN)))
        qb=pool[i0:i0+QUIET_LEN]; bl=pool[i0+QUIET_LEN:i0+QUIET_LEN+BLOCK_LEN]+sh*sg
        qa=pool[i0+QUIET_LEN+BLOCK_LEN:i0+2*QUIET_LEN+BLOCK_LEN]
        synth=pd.Series(np.concatenate([qb,bl,qa])); best=(10**9,BLOCK_LEN,ALPHA_CANDIDATES[0])
        for a in ALPHA_CANDIDATES:
            fl = synth.ewm(alpha=a,adjust=False).mean().values > eps_here
            fp=int(fl[:QUIET_LEN].sum()+fl[QUIET_LEN+BLOCK_LEN:].sum()); ib=fl[QUIET_LEN:QUIET_LEN+BLOCK_LEN]
            d=int(np.argmax(ib)) if ib.any() else BLOCK_LEN
            if fp<best[0] or (fp==best[0] and d<best[1]): best=(fp,d,a)
        pairs.append((sh,best[2]))
    svr=SVR(kernel="rbf",C=10,epsilon=0.01); svr.fit(np.array([p[0] for p in pairs]).reshape(-1,1), np.array([p[1] for p in pairs]))
    return svr, mu, sg

def both(scores, lbl, mask, eps, svr, mu, sg):
    mf = metrics((ndt.ewma_smooth(scores, alpha=BASE_ALPHA) > eps).astype(int)[mask], lbl[mask])
    rm = pd.Series(scores).rolling(ROLL_WINDOW, min_periods=1).mean().values
    sh = np.clip((rm-mu)/(sg+1e-9), 0, SHIFT_GRID[-1]); a = np.clip(svr.predict(sh.reshape(-1,1)), 0.02, 0.6)
    ma = metrics((ewma_var(scores, a) > eps).astype(int)[mask], lbl[mask])
    return {"fixed": mf, "adaptive": ma}

SEL = sys.argv[1:] or [LABEL[t] for t in TOPOS]
res = {}; rng = np.random.default_rng(42)
for held in [t for t in TOPOS if LABEL[t] in SEL]:
    train_topos = [t for t in TOPOS if t != held]
    print(f"\n{'='*90}\nABL{ABL} model held_out={LABEL[held]}  train={[LABEL[t] for t in train_topos]}\n{'='*90}", flush=True)
    ckpt = torch.load(f"{CKPT_DIR}/normfix_model_ckpt_test_{held}.pt", map_location="cpu")
    BETA1.clear(); BETA1.update(json.loads(open(f"{HERE}/train_log_6topo_da{DA}_{LABEL[held]}.jsonl").read().strip().splitlines()[-1])["beta1"]); print("  beta1", BETA1, flush=True)
    raw = []
    for t in train_topos:
        z = dict(np.load(f"{HERE}/{BASE_DIRS[t]}/{t}_stress3/train.npz")); cu, du = slice_features(z["cu"], z["du"])
        raw.append({"cu":cu,"du":du,"block_id":z["block_id"].astype(np.int64)})
    bundle = fit_bundle(raw, [], [], version="v0")
    assert ckpt["embed_dim"] == 32 and ckpt["attn_dim"] == DA
    model = DecoupledAttnTopoAR(cu_dim=ckpt["cu_dim"], du_dim=ckpt["du_dim"], embed_dim=ckpt["embed_dim"], attn_dim=ckpt["attn_dim"]).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    pcu, pdu = [], []
    for r_ in raw:
        cu_s, du_s, _, _ = transform_stream(bundle, r_["cu"], r_["du"], r_["block_id"])
        n_fit = len(cu_s) - int(round(CAL_FRAC*len(cu_s)))
        a, b = infer(model, cu_s[n_fit:], du_s[n_fit:])
        pcu.append(a[COLD_START_K:]); pdu.append(b[COLD_START_K:].reshape(-1, b.shape[-1]))
    cu_pool = np.concatenate(pcu); cu_fn = feat_norm_calibrated(cu_pool); cu_sc = lift_score(cu_pool, cu_fn)
    du_pool = np.concatenate(pdu); du_fn = feat_norm_calibrated(du_pool); du_sc = lift_score(du_pool, du_fn)
    def mean_eps(pools, fn_global=None):
        e=[]
        for p in pools:
            s = lift_score(p, feat_norm_calibrated(p)) if fn_global is None else lift_score(p, fn_global)
            e.append(ndt.select_threshold(ndt.ewma_smooth(s, alpha=BASE_ALPHA), z_values=Z_VALUES)["eps"])
        return float(np.mean(e))
    cu_eps = mean_eps(pcu, cu_fn); du_eps = mean_eps(pdu)
    cu_svr = train_svr(cu_sc, rng, cu_eps); du_svr = train_svr(du_sc, rng, du_eps)
    print(f"  cu_eps={cu_eps:.2f}  du_eps={du_eps:.2f}", flush=True)
    res[held] = {"cu_eps":cu_eps,"du_eps":du_eps,"targets":{}}
    for tname in [LABEL[held]]:
        T = TARGETS[tname]; n = T["n"]; D = f"{DATA_DIR}/{T['dir']}"
        def run(path, cfg, ent):
            df = pd.read_csv(path); cols = df.columns.tolist(); bd = cfg["bd"]
            cu_raw = df[bd.get_cu_columns(cfg["cu_id"], cols)].fillna(0.0).astype(np.float32).values
            du_raw = np.stack([df[bd.get_du_columns(d,p,cols)].fillna(0.0).astype(np.float32).values for d,p in zip(cfg["du_ids"],cfg["pci"])], axis=1)
            lbl = df[f"{ent}_stressType"].fillna(0).astype(int).values
            ph = df["phase"].values if "phase" in df.columns else np.array(["x"]*len(df))
            cu_f, du_f = slice_features(cu_raw, du_raw)
            cu_s, du_s, _, _ = transform_stream(bundle, cu_f, du_f, np.zeros(len(cu_f), dtype=np.int64))
            a, b = infer(model, cu_s, du_s)
            return a, b, lbl[COLD_START_K+1:], (ph[COLD_START_K+1:] != "RECOVERY")
        out = {"cu":{}, "du":{}}
        for st in STRESS_ORDER:
            a, _, lbl, mask = run(f"{D}/{T['cu_file'](st)}", T["cu_cfg"], T["cu_cfg"]["cu_id"])
            out["cu"][st] = both(lift_score(a[COLD_START_K:], cu_fn), (lbl==STYPE_NUM[st]).astype(int), mask, cu_eps, *cu_svr)
            out["du"][st] = {}
            for k, d in enumerate(T["du_cfg"]["du_ids"]):
                _, b, lbl, mask = run(f"{D}/{T['du_file'](d, st)}", T["du_cfg"], d)
                out["du"][st][d] = both(lift_score(b[COLD_START_K:, k, :], du_fn), (lbl==STYPE_NUM[st]).astype(int), mask, du_eps, *du_svr)
        res[held]["targets"][tname] = out
        print(f"  -> {tname}({n}DU) CU adaptive " + " ".join(f"{s}={out['cu'][s]['adaptive']['f1']:.3f}" for s in STRESS_ORDER) +
              " | DU avg " + " ".join(f"{s}={np.mean([v['adaptive']['f1'] for v in out['du'][s].values()]):.3f}" for s in STRESS_ORDER), flush=True)
    json.dump(res, open(OUT_JSON,"w"), indent=1)
json.dump(res, open(OUT_JSON,"w"), indent=1); print("saved", OUT_JSON); print("DONE")

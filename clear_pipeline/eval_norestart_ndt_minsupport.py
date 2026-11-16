"""Same as eval_norestart_evt.py (LOO orig, LOO new, small->big, big->small,
no-beta1, no-restart CSVs only) but EVT is reverted -- back to NDT's
mu+z*sigma -- with ONE experimental change to select_threshold: a candidate z
is only eligible if it flags at least MIN_FLAGGED points in the training
calibration pool. Diagnostic (diag_z_picked.py) showed the failing NET cells'
eps was anchored on z candidates that flagged just 1-4 points out of ~28,700
pure-normal calibration rows -- i.e. NDT was chasing a single freak noise
spike per training topology, not characterizing real normal variation. This
guard rules those candidates out. NOT from a specific paper -- an ad-hoc
patch justified only by this project's own diagnostic, analogous to the
generic "minimum exceedance count" hygiene already used in our own EVT
fallback (Nt<10 -> percentile fallback), but not a named published method.
"""
import sys, json, os
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline")
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/src")
import numpy as np, pandas as pd, torch
from sklearn.svm import SVR
import build_dataset as bd_orig
import build_dataset_1_4_7_10 as bd_new
from preprocess import fit_bundle, transform_stream
from model_calibrated import CalibratedTopoAR, feat_norm_calibrated
from scoring import lift_score
import ndt_threshold as ndt

MIN_FLAGGED = int(sys.argv[1]) if len(sys.argv) > 1 else 20

def select_threshold_minsupport(cal_scores, z_values, min_flagged=MIN_FLAGGED):
    e_s = np.asarray(cal_scores, dtype=np.float64)
    mu_all = float(e_s.mean()); sigma_all = float(e_s.std())
    best = None
    for z in z_values:
        eps = mu_all + z * sigma_all
        mask = e_s > eps
        n_flagged = int(mask.sum())
        if n_flagged < min_flagged:
            continue
        below = e_s[~mask]
        mu_below = float(below.mean()); sigma_below = float(below.std())
        delta_mu = mu_all - mu_below; delta_sigma = sigma_all - sigma_below
        n_runs = ndt._count_runs(mask)
        denom = n_flagged + n_runs ** 2
        if denom == 0:
            continue
        score = (delta_mu / (mu_all + 1e-12) + delta_sigma / (sigma_all + 1e-12)) / denom
        if best is None or score > best["score"]:
            best = {"z": float(z), "eps": float(eps), "score": float(score),
                    "n_flagged": n_flagged, "n_runs": n_runs}
    if best is None:
        z = float(z_values[0]); eps = mu_all + z * sigma_all
        return {"z": z, "eps": float(eps), "score": 0.0,
                "n_flagged": int((e_s > eps).sum()), "n_runs": 0}
    return best

CLEAR = "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline"
DATA_DIR = f"{CLEAR}/data_input"
Z_VALUES = np.arange(2.5, 20.01, 0.5); BASE_ALPHA = 0.05
ALPHA_CANDIDATES = np.arange(0.05, 0.65, 0.05)
SHIFT_GRID = [0.0,0.5,1.0,1.5,2.0,3.0,4.0,5.0,7.0,10.0]
BLOCK_LEN=250; QUIET_LEN=300; ROLL_WINDOW=64
CU_FEAT_SLICE=[0,1,2,5,6]; CU_IRATE_IDX=[0,3,4]; DU_IRATE_IDX=[0,3,4,5]
DU_FEAT_SLICE=[0,1,2,4,5,6,7,8,9,10,11,12,13,14,16,17,18,19,20,26,27,28,29,30,31,32,33,35]
WINDOW_LEN=64; COLD_START_K=WINDOW_LEN; CAL_FRAC=0.2; DEVICE="cpu"
STYPE_NUM={"CPU":1,"MEM":2,"NET":3}; STRESS_ORDER=["CPU","MEM","NET"]

def impute(arr, idx, eps=1e-6):
    arr=arr.copy()
    for t in range(1,len(arr)):
        if arr.ndim==2:
            g=arr[t,idx]<eps; arr[t,idx]=np.where(g,arr[t-1,idx],arr[t,idx])
        else:
            g=arr[t,:,idx]<eps; arr[t,:,idx]=np.where(g,arr[t-1,:,idx],arr[t,:,idx])
    return arr

def slice_features_nobeta1(cu_raw, du_raw):
    cu=cu_raw.astype(np.float32).copy(); du=du_raw.astype(np.float32).copy()
    N_DU=du.shape[1]; cu[:,5]=cu[:,5]/N_DU; cu[:,6]=cu[:,6]/N_DU
    cu=cu[:,CU_FEAT_SLICE]; du=du[:,:,DU_FEAT_SLICE]
    cu=impute(cu,CU_IRATE_IDX); du=impute(du,DU_IRATE_IDX)
    tx,rx=cu[:,3:4],cu[:,4:5]; cu=np.concatenate([cu,tx-rx,tx/(rx+1e-6)],axis=1)
    dtx,drx=du[:,:,4:5],du[:,:,5:6]; du=np.concatenate([du,dtx-drx,dtx/(drx+1e-6)],axis=2)
    return cu, du

def load_npz(base_dir, topo):
    z=dict(np.load(f"{base_dir}/{topo}_stress3/train.npz"))
    cu,du=slice_features_nobeta1(z["cu"],z["du"]); return cu,du,z["block_id"].astype(np.int64)

def phase_infer(model, cu_s, du_s):
    model.eval()
    cu_t=torch.tensor(cu_s).unsqueeze(0).to(DEVICE); du_t=torch.tensor(du_s).unsqueeze(0).to(DEVICE)
    with torch.no_grad(): cu_hat,du_hat=model(cu_t,du_t)
    return ((cu_hat[0,:-1]-cu_t[0,1:]).pow(2).cpu().numpy(), (du_hat[0,:-1]-du_t[0,1:]).pow(2).cpu().numpy())

def metrics(pred, lbl):
    tp=int(((pred==1)&(lbl==1)).sum()); fp=int(((pred==1)&(lbl==0)).sum()); fn=int(((pred==0)&(lbl==1)).sum())
    p=tp/(tp+fp+1e-9); r=tp/(tp+fn+1e-9)
    return {"tp":tp,"fp":fp,"fn":fn,"f1":2*p*r/(p+r+1e-9)}

def ewma_smooth_variable(x, alpha_arr):
    x=np.asarray(x,dtype=np.float64); alpha_arr=np.asarray(alpha_arr,dtype=np.float64)
    out=np.empty_like(x); out[0]=x[0]
    for i in range(1,len(x)): out[i]=alpha_arr[i]*x[i]+(1-alpha_arr[i])*out[i-1]
    return out

def simulate_and_train_svr(scores_pool, rng):
    mu,sigma=float(scores_pool.mean()), float(scores_pool.std())
    n_pool=len(scores_pool); block_start,block_end=QUIET_LEN,QUIET_LEN+BLOCK_LEN
    eps_here=mu+3.0*sigma; train_pairs=[]
    for shift_sigma in SHIFT_GRID:
        i0=rng.integers(0,max(1,n_pool-(2*QUIET_LEN+BLOCK_LEN)))
        quiet_before=scores_pool[i0:i0+QUIET_LEN]; block_src=scores_pool[i0+QUIET_LEN:i0+QUIET_LEN+BLOCK_LEN]
        shifted_block=block_src+shift_sigma*sigma; quiet_after=scores_pool[i0+QUIET_LEN+BLOCK_LEN:i0+2*QUIET_LEN+BLOCK_LEN]
        synth=pd.Series(np.concatenate([quiet_before,shifted_block,quiet_after]))
        best_alpha,best_delay,best_fp=ALPHA_CANDIDATES[0],BLOCK_LEN,10**9
        for alpha in ALPHA_CANDIDATES:
            smoothed=synth.ewm(alpha=alpha,adjust=False).mean().values
            flagged=smoothed>eps_here
            fp_count=int(flagged[:block_start].sum()+flagged[block_end:].sum())
            in_block=flagged[block_start:block_end]
            delay=int(np.argmax(in_block)) if in_block.any() else BLOCK_LEN
            if fp_count<best_fp or (fp_count==best_fp and delay<best_delay):
                best_fp,best_delay,best_alpha=fp_count,delay,alpha
        train_pairs.append((shift_sigma,best_alpha))
    shifts=np.array([p[0] for p in train_pairs]).reshape(-1,1); alphas=np.array([p[1] for p in train_pairs])
    svr=SVR(kernel="rbf",C=10,epsilon=0.01); svr.fit(shifts,alphas)
    return svr,mu,sigma

def dynamic_alpha_series(scores, mu, sigma, svr):
    roll_mean=pd.Series(scores).rolling(ROLL_WINDOW,min_periods=1).mean().values
    shift_est=np.clip((roll_mean-mu)/(sigma+1e-9),0.0,SHIFT_GRID[-1])
    alpha_t=np.clip(svr.predict(shift_est.reshape(-1,1)),0.02,0.6)
    return ewma_smooth_variable(scores, alpha_t)

def build_ckpt(ckpt_dir, train_base, all_topos, held_out):
    train_topos = [t for t in all_topos if t != held_out]
    ckpt = torch.load(f"{ckpt_dir}/normfix_model_ckpt_test_{held_out}.pt", map_location="cpu")
    raw_streams = [dict(zip(["cu","du","block_id"], load_npz(train_base, t))) for t in train_topos]
    bundle = fit_bundle(raw_streams, [], [], version="v0")
    model = CalibratedTopoAR(cu_dim=ckpt["cu_dim"], du_dim=ckpt["du_dim"], embed_dim=ckpt["embed_dim"]).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    pooled_cu, pooled_du = [], []
    for t, raw in zip(train_topos, raw_streams):
        cu_s, du_s, _, _ = transform_stream(bundle, raw["cu"], raw["du"], raw["block_id"])
        n_total=len(cu_s); n_fit=n_total-int(round(CAL_FRAC*n_total))
        cu_sq, du_sq = phase_infer(model, cu_s[n_fit:], du_s[n_fit:])
        pooled_cu.append(cu_sq[COLD_START_K:]); pooled_du.append(du_sq[COLD_START_K:].reshape(-1,du_sq.shape[-1]))
    cu_fn_pool = feat_norm_calibrated(np.concatenate(pooled_cu,axis=0))
    du_fn_pool = feat_norm_calibrated(np.concatenate(pooled_du,axis=0))
    cu_scores_pool = lift_score(np.concatenate(pooled_cu,axis=0), cu_fn_pool)
    du_scores_pool = lift_score(np.concatenate(pooled_du,axis=0), du_fn_pool)
    i=0; cu_eps_d={}
    for t,cu_sq in zip(train_topos,pooled_cu):
        n=len(cu_sq); pick=select_threshold_minsupport(ndt.ewma_smooth(cu_scores_pool[i:i+n],alpha=BASE_ALPHA),z_values=Z_VALUES)
        cu_eps_d[t]=pick["eps"]; i+=n
    cu_eps=float(np.mean(list(cu_eps_d.values())))
    du_eps_d={}
    for t,du_sq in zip(train_topos,pooled_du):
        scores_t = lift_score(du_sq, du_fn_pool)
        pick = select_threshold_minsupport(ndt.ewma_smooth(scores_t,alpha=BASE_ALPHA),z_values=Z_VALUES)
        du_eps_d[t]=pick["eps"]
    du_eps=float(np.mean(list(du_eps_d.values())))
    cu_svr,cu_mu,cu_sigma = simulate_and_train_svr(cu_scores_pool, np.random.default_rng(42))
    du_svr,du_mu,du_sigma = simulate_and_train_svr(du_scores_pool, np.random.default_rng(43))
    return dict(bundle=bundle, model=model, cu_fn_pool=cu_fn_pool, du_fn_pool=du_fn_pool,
                cu_eps=cu_eps, cu_mu=cu_mu, cu_sigma=cu_sigma, cu_svr=cu_svr,
                du_eps=du_eps, du_mu=du_mu, du_sigma=du_sigma, du_svr=du_svr)

def eval_target(ck, bd_mod, csv_dir, cu_id, du_ids, pci_ids, n_du_score):
    out = {"cu": {}}
    for stress in STRESS_ORDER:
        path = f"{csv_dir}/test_{cu_id}_{stress}_rep1.csv"
        if not os.path.isfile(path): continue
        df = pd.read_csv(path); cols = df.columns.tolist()
        cu_cols = bd_mod.get_cu_columns(cu_id, cols)
        cu_raw = df[cu_cols].fillna(0.0).astype(np.float32).values
        du_raw = np.stack([df[bd_mod.get_du_columns(d,p,cols)].fillna(0.0).astype(np.float32).values for d,p in zip(du_ids,pci_ids)], axis=1)
        lbl = df[f"{cu_id}_stressType"].fillna(0).astype(int).values
        phase_col = df["phase"].values if "phase" in df.columns else None
        cu_feat, du_feat = slice_features_nobeta1(cu_raw, du_raw)
        block_id = np.zeros(len(cu_feat), dtype=np.int64)
        cu_s, du_s, _, _ = transform_stream(ck["bundle"], cu_feat, du_feat, block_id)
        cu_sqerr, _ = phase_infer(ck["model"], cu_s, du_s)
        start = COLD_START_K
        lbl_ev = (lbl[start+1:]==STYPE_NUM[stress]).astype(int)
        scores = lift_score(cu_sqerr[start:], ck["cu_fn_pool"])
        smoothed = dynamic_alpha_series(scores, ck["cu_mu"], ck["cu_sigma"], ck["cu_svr"])
        pred = (smoothed>ck["cu_eps"]).astype(int)
        if phase_col is not None:
            phase_ev = phase_col[start+1:]; mask = (phase_ev != "RECOVERY")
            m = metrics(pred[mask], lbl_ev[mask])
        else:
            m = metrics(pred, lbl_ev)
        out["cu"][stress] = {"f1":m["f1"],"tp":m["tp"],"fp":m["fp"],"fn":m["fn"]}
    for du_slot in range(n_du_score):
        du_id = du_ids[du_slot]; du_key = f"du{du_slot}"; out[du_key] = {}
        for stress in STRESS_ORDER:
            path = f"{csv_dir}/test_{du_id}_{stress}_rep1.csv"
            if not os.path.isfile(path): continue
            df = pd.read_csv(path); cols = df.columns.tolist()
            cu_cols = bd_mod.get_cu_columns(cu_id, cols)
            cu_raw = df[cu_cols].fillna(0.0).astype(np.float32).values
            du_raw = np.stack([df[bd_mod.get_du_columns(d,p,cols)].fillna(0.0).astype(np.float32).values for d,p in zip(du_ids,pci_ids)], axis=1)
            lbl = df[f"{du_id}_stressType"].fillna(0).astype(int).values
            phase_col = df["phase"].values if "phase" in df.columns else None
            cu_feat, du_feat = slice_features_nobeta1(cu_raw, du_raw)
            block_id = np.zeros(len(cu_feat), dtype=np.int64)
            cu_s, du_s, _, _ = transform_stream(ck["bundle"], cu_feat, du_feat, block_id)
            _, du_sqerr = phase_infer(ck["model"], cu_s, du_s)
            start = COLD_START_K
            lbl_ev = (lbl[start+1:]==STYPE_NUM[stress]).astype(int)
            phase_ev = phase_col[start+1:] if phase_col is not None else None
            scores = lift_score(du_sqerr[start:,du_slot,:], ck["du_fn_pool"])
            smoothed = dynamic_alpha_series(scores, ck["du_mu"], ck["du_sigma"], ck["du_svr"])
            pred = (smoothed>ck["du_eps"]).astype(int)
            if phase_ev is not None:
                mask = (phase_ev != "RECOVERY"); m = metrics(pred[mask], lbl_ev[mask])
            else:
                m = metrics(pred, lbl_ev)
            out[du_key][stress] = {"f1":m["f1"],"tp":m["tp"],"fp":m["fp"],"fn":m["fn"]}
    return out

ORIG_CKPT=f"{CLEAR}/model_DLUDP_NET_normcorrected"; ORIG_TRAIN=f"{CLEAR}/CU_DL_UDP_STRESS"
ORIG_TOPOS=["cu1_du2","cu0_du0du1","cu2_du3du4du5","cu3_du6du7du8du9"]
ORIG_NDU={"cu1_du2":1,"cu0_du0du1":2,"cu2_du3du4du5":3,"cu3_du6du7du8du9":4}
ORIG_CSV = f"{DATA_DIR}/test_csv_4cu_norestart_11gb"

NEW_CKPT=f"{CLEAR}/model_1_4_7_10_normcorrected"; NEW_TRAIN=f"{CLEAR}/CU_1_4_7_10_STRESS"
NEW_TOPOS=["cu1_du2","cu3_du6du7du8du9","cu0_7du","cu0_10du"]
NEW_NDU={"cu1_du2":1,"cu3_du6du7du8du9":4,"cu0_7du":7,"cu0_10du":10}
NEW_SUF={"cu1_du2":"1","cu3_du6du7du8du9":"4","cu0_7du":"7","cu0_10du":"10"}

def orig_topo_du(held_out):
    cfg = bd_orig.TOPOLOGY_REGISTRY[held_out]
    return cfg["cu_id"], cfg["du_ids"], cfg["pci_ids"]

results = {"LOO_orig": {}, "LOO_new": {}, "small_to_big": {}, "big_to_small": {}}
LABEL_ORIG = {"cu1_du2":"cu1","cu0_du0du1":"cu2","cu2_du3du4du5":"cu3","cu3_du6du7du8du9":"cu4"}

print(f"\n{'='*90}\n1) LOO -- original registry (cu1,cu2,cu3,cu4), no-restart, min-support NDT (MIN_FLAGGED={MIN_FLAGGED})\n{'='*90}")
for held_out in ORIG_TOPOS:
    ck = build_ckpt(ORIG_CKPT, ORIG_TRAIN, ORIG_TOPOS, held_out)
    cu_id, du_ids, pci_ids = orig_topo_du(held_out)
    n = ORIG_NDU[held_out]
    r = eval_target(ck, bd_orig, ORIG_CSV, cu_id, du_ids, pci_ids, n_du_score=n)
    results["LOO_orig"][held_out] = r
    print(f"  {LABEL_ORIG[held_out]} ({held_out}, n_du={n}) cu_eps={ck['cu_eps']:.2f}:")
    for k,v in r.items():
        print(f"    {k}: " + ", ".join(f"{s}={v[s]['f1']:.3f}" for s in STRESS_ORDER if s in v))

print(f"\n{'='*90}\n2) LOO -- new registry (cu1,cu4,cu7,cu10), no-restart, min-support NDT\n{'='*90}")
for held_out in NEW_TOPOS:
    n = NEW_NDU[held_out]; suf = NEW_SUF[held_out]
    csv_dir = f"{DATA_DIR}/test_csv_1cu{suf}du_norestart_11gb"
    ck = build_ckpt(NEW_CKPT, NEW_TRAIN, NEW_TOPOS, held_out)
    cu_id, du_ids, pci_ids = "srscu0", [f"srsdu{j}" for j in range(n)], list(range(1,n+1))
    r = eval_target(ck, bd_new, csv_dir, cu_id, du_ids, pci_ids, n_du_score=n)
    results["LOO_new"][held_out] = r
    print(f"  cu{suf} ({held_out}, n_du={n}) cu_eps={ck['cu_eps']:.2f}:")
    for k,v in r.items():
        print(f"    {k}: " + ", ".join(f"{s}={v[s]['f1']:.3f}" for s in STRESS_ORDER if s in v))

print(f"\n{'='*90}\n3) Small -> Big: orig-registry min-support-NDT checkpoints -> cu7/cu10 no-restart (ALL target DUs)\n{'='*90}")
BIG_TARGETS = [("cu7", f"{DATA_DIR}/test_csv_1cu7du_norestart_11gb", 7), ("cu10", f"{DATA_DIR}/test_csv_1cu10du_norestart_11gb", 10)]
for held_out in ORIG_TOPOS:
    ck = build_ckpt(ORIG_CKPT, ORIG_TRAIN, ORIG_TOPOS, held_out)
    results["small_to_big"][held_out] = {}
    print(f"  ckpt={LABEL_ORIG[held_out]} ({held_out}) cu_eps={ck['cu_eps']:.2f}:")
    for name, csv_dir, n in BIG_TARGETS:
        cu_id, du_ids, pci_ids = "srscu0", [f"srsdu{j}" for j in range(n)], list(range(1,n+1))
        r = eval_target(ck, bd_new, csv_dir, cu_id, du_ids, pci_ids, n_du_score=n)
        results["small_to_big"][held_out][name] = r
        for k,v in r.items():
            print(f"    -> {name} {k}: " + ", ".join(f"{s}={v[s]['f1']:.3f}" for s in STRESS_ORDER if s in v))

print(f"\n{'='*90}\n4) Big -> Small: new-registry min-support-NDT checkpoints -> cu1-cu4 no-restart (up to min(ckpt n_du, target n_du))\n{'='*90}")
SMALL_ENTITIES = [
    ("cu1", "srscu1", ["srsdu2"], [3]),
    ("cu2", "srscu0", ["srsdu0","srsdu1"], [1,2]),
    ("cu3", "srscu2", ["srsdu3","srsdu4","srsdu5"], [4,5,6]),
    ("cu4", "srscu3", ["srsdu6","srsdu7","srsdu8","srsdu9"], [7,8,9,10]),
]
for held_out in NEW_TOPOS:
    n_own = NEW_NDU[held_out]; suf = NEW_SUF[held_out]
    ck = build_ckpt(NEW_CKPT, NEW_TRAIN, NEW_TOPOS, held_out)
    results["big_to_small"][held_out] = {}
    print(f"  ckpt=cu{suf} ({held_out}, n_du={n_own}) cu_eps={ck['cu_eps']:.2f}:")
    for label, cu_id, du_ids, pci_ids in SMALL_ENTITIES:
        n_score = min(n_own, len(du_ids))
        r = eval_target(ck, bd_orig, ORIG_CSV, cu_id, du_ids, pci_ids, n_du_score=n_score)
        results["big_to_small"][held_out][label] = r
        for k,v in r.items():
            print(f"    -> {label} {k}: " + ", ".join(f"{s}={v[s]['f1']:.3f}" for s in STRESS_ORDER if s in v))

with open(f"{CLEAR}/eval_norestart_ndt_minsupport_results_mf{MIN_FLAGGED}.json","w") as f:
    json.dump(results, f, indent=1)
print(f"\nALL DONE -- saved eval_norestart_ndt_minsupport_results.json (MIN_FLAGGED={MIN_FLAGGED})")

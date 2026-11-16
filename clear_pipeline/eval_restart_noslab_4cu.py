"""NEW collection: test_csv_4cu_restart_noslab_11gb (restart-between-files,
original registry cu1-cu4, 11GB fixed traffic). Plain NDT, NO beta1, NO
mem_bytes detrend -- this is a clean restart collection so neither correction
should be needed (mirrors the no-beta1 pattern already established for other
restart collections this session).

Structure:
  1) LOO -- original registry (cu1,cu2,cu3,cu4) on the NEW restart_noslab CSV.
  2) Small -> Big: orig-registry (cu1-4) checkpoints -> cu7/cu10 RESTART CSVs
     (test_csv_1cu{7,10}du_11gb_all -- no restart_noslab equivalent exists for
     cu7/cu10, so the existing clean restart collection is used instead).
  3) Big -> Small: new-registry (cu1,4,7,10) checkpoints -> orig-registry
     cu1-4 targets, scored on the NEW restart_noslab CSV.
"""
import sys, json, os
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline")
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/src")
import numpy as np, pandas as pd, torch
import build_dataset as bd_orig
import build_dataset_1_4_7_10 as bd_new
from preprocess import fit_bundle, transform_stream
from model_calibrated import CalibratedTopoAR, feat_norm_calibrated
from scoring import lift_score
import ndt_threshold as ndt

CLEAR = "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline"
DATA_DIR = f"{CLEAR}/data_input"
Z_VALUES = np.arange(2.5, 20.01, 0.5); BASE_ALPHA = 0.05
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
    cu_t=torch.tensor(cu_s).unsqueeze(0); du_t=torch.tensor(du_s).unsqueeze(0)
    with torch.no_grad(): cu_hat,du_hat=model(cu_t,du_t)
    return ((cu_hat[0,:-1]-cu_t[0,1:]).pow(2).numpy(), (du_hat[0,:-1]-du_t[0,1:]).pow(2).numpy())

def metrics(pred, lbl):
    tp=int(((pred==1)&(lbl==1)).sum()); fp=int(((pred==1)&(lbl==0)).sum()); fn=int(((pred==0)&(lbl==1)).sum())
    p=tp/(tp+fp+1e-9); r=tp/(tp+fn+1e-9)
    return {"tp":tp,"fp":fp,"fn":fn,"f1":2*p*r/(p+r+1e-9)}

def build_ckpt(ckpt_dir, train_base, all_topos, held_out):
    train_topos=[t for t in all_topos if t!=held_out]
    ckpt=torch.load(f"{ckpt_dir}/normfix_model_ckpt_test_{held_out}.pt", map_location="cpu")
    raw_streams=[dict(zip(["cu","du","block_id"], load_npz(train_base,t))) for t in train_topos]
    bundle=fit_bundle(raw_streams,[],[],version="v0")
    model=CalibratedTopoAR(cu_dim=ckpt["cu_dim"],du_dim=ckpt["du_dim"],embed_dim=ckpt["embed_dim"])
    model.load_state_dict(ckpt["state_dict"])
    pooled_cu, pooled_du = [], []
    for t,raw in zip(train_topos,raw_streams):
        cu_s,du_s,_,_=transform_stream(bundle,raw["cu"],raw["du"],raw["block_id"])
        n=len(cu_s); n_fit=n-int(round(CAL_FRAC*n))
        cu_sq,du_sq=phase_infer(model,cu_s[n_fit:],du_s[n_fit:])
        pooled_cu.append(cu_sq[COLD_START_K:]); pooled_du.append(du_sq[COLD_START_K:].reshape(-1,du_sq.shape[-1]))
    cu_fn=feat_norm_calibrated(np.concatenate(pooled_cu,axis=0))
    du_fn=feat_norm_calibrated(np.concatenate(pooled_du,axis=0))
    cu_scores_pool=lift_score(np.concatenate(pooled_cu,axis=0), cu_fn)
    i=0; cu_eps_d={}
    for t,cu_sq in zip(train_topos,pooled_cu):
        n=len(cu_sq); pick=ndt.select_threshold(ndt.ewma_smooth(cu_scores_pool[i:i+n],alpha=BASE_ALPHA),z_values=Z_VALUES)
        cu_eps_d[t]=pick["eps"]; i+=n
    cu_eps=float(np.mean(list(cu_eps_d.values())))
    du_eps_d={}
    for t,du_sq in zip(train_topos,pooled_du):
        scores_t=lift_score(du_sq, du_fn)
        pick=ndt.select_threshold(ndt.ewma_smooth(scores_t,alpha=BASE_ALPHA),z_values=Z_VALUES)
        du_eps_d[t]=pick["eps"]
    du_eps=float(np.mean(list(du_eps_d.values())))
    return dict(bundle=bundle, model=model, cu_fn=cu_fn, du_fn=du_fn, cu_eps=cu_eps, du_eps=du_eps)

def eval_target(ck, bd_mod, csv_dir, cu_id, du_ids, pci_ids, n_du_score):
    out = {"cu": {}}
    for stress in STRESS_ORDER:
        path = f"{csv_dir}/test_{cu_id}_{stress}_rep1.csv"
        if not os.path.isfile(path): continue
        df = pd.read_csv(path); cols = df.columns.tolist()
        cu_raw = df[bd_mod.get_cu_columns(cu_id, cols)].fillna(0.0).astype(np.float32).values
        du_raw = np.stack([df[bd_mod.get_du_columns(d,p,cols)].fillna(0.0).astype(np.float32).values for d,p in zip(du_ids,pci_ids)], axis=1)
        lbl = df[f"{cu_id}_stressType"].fillna(0).astype(int).values
        phase_col = df["phase"].values if "phase" in df.columns else None
        cu_feat, du_feat = slice_features_nobeta1(cu_raw, du_raw)
        block_id = np.zeros(len(cu_feat), dtype=np.int64)
        cu_s, du_s, _, _ = transform_stream(ck["bundle"], cu_feat, du_feat, block_id)
        cu_sqerr, _ = phase_infer(ck["model"], cu_s, du_s)
        start = COLD_START_K
        lbl_ev = (lbl[start+1:]==STYPE_NUM[stress]).astype(int)
        scores = lift_score(cu_sqerr[start:], ck["cu_fn"])
        smoothed = ndt.ewma_smooth(scores, alpha=BASE_ALPHA)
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
            cu_raw = df[bd_mod.get_cu_columns(cu_id, cols)].fillna(0.0).astype(np.float32).values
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
            scores = lift_score(du_sqerr[start:,du_slot,:], ck["du_fn"])
            smoothed = ndt.ewma_smooth(scores, alpha=BASE_ALPHA)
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
RESTART_NOSLAB_CSV = f"{DATA_DIR}/test_csv_4cu_restart_noslab_11gb"
LABEL_ORIG = {"cu1_du2":"cu1","cu0_du0du1":"cu2","cu2_du3du4du5":"cu3","cu3_du6du7du8du9":"cu4"}

NEW_CKPT=f"{CLEAR}/model_1_4_7_10_normcorrected"; NEW_TRAIN=f"{CLEAR}/CU_1_4_7_10_STRESS"
NEW_TOPOS=["cu1_du2","cu3_du6du7du8du9","cu0_7du","cu0_10du"]
NEW_NDU={"cu1_du2":1,"cu3_du6du7du8du9":4,"cu0_7du":7,"cu0_10du":10}
NEW_SUF={"cu1_du2":"1","cu3_du6du7du8du9":"4","cu0_7du":"7","cu0_10du":"10"}

def orig_topo_du(held_out):
    cfg = bd_orig.TOPOLOGY_REGISTRY[held_out]
    return cfg["cu_id"], cfg["du_ids"], cfg["pci_ids"]

results = {"LOO_orig": {}, "small_to_big": {}, "big_to_small": {}}

print(f"\n{'='*90}\n1) LOO -- original registry (cu1,cu2,cu3,cu4) on NEW restart_noslab CSV, no-beta1, no-detrend\n{'='*90}")
for held_out in ORIG_TOPOS:
    ck = build_ckpt(ORIG_CKPT, ORIG_TRAIN, ORIG_TOPOS, held_out)
    cu_id, du_ids, pci_ids = orig_topo_du(held_out)
    n = ORIG_NDU[held_out]
    r = eval_target(ck, bd_orig, RESTART_NOSLAB_CSV, cu_id, du_ids, pci_ids, n_du_score=n)
    results["LOO_orig"][held_out] = r
    print(f"  {LABEL_ORIG[held_out]} ({held_out}, n_du={n}) cu_eps={ck['cu_eps']:.2f} du_eps={ck['du_eps']:.2f}:")
    for k,v in r.items():
        print(f"    {k}: " + ", ".join(f"{s}={v[s]['f1']:.3f}" for s in STRESS_ORDER if s in v))

print(f"\n{'='*90}\n2) Small -> Big: orig-registry (cu1-4) checkpoints -> cu7/cu10 RESTART csvs (test_csv_1cu{{7,10}}du_11gb_all)\n{'='*90}")
BIG_TARGETS = [("cu7", f"{DATA_DIR}/test_csv_1cu7du_11gb_all", 7), ("cu10", f"{DATA_DIR}/test_csv_1cu10du_11gb_all", 10)]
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

print(f"\n{'='*90}\n3) Big -> Small: new-registry (cu1,4,7,10) checkpoints -> orig-registry cu1-4 targets on NEW restart_noslab CSV\n{'='*90}")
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
        r = eval_target(ck, bd_orig, RESTART_NOSLAB_CSV, cu_id, du_ids, pci_ids, n_du_score=n_score)
        results["big_to_small"][held_out][label] = r
        for k,v in r.items():
            print(f"    -> {label} {k}: " + ", ".join(f"{s}={v[s]['f1']:.3f}" for s in STRESS_ORDER if s in v))

with open(f"{CLEAR}/eval_restart_noslab_4cu_results.json","w") as f:
    json.dump(results, f, indent=1)
print("\nALL DONE -- saved eval_restart_noslab_4cu_results.json")

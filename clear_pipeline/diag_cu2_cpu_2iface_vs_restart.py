"""Compare the SAME held-out checkpoint (cu2 / cu0_du0du1, model_DLUDP_NET_beta1norm_retrain)
scored on its CPU file from TWO different test collections:
  - test_csv_4cu_restart_noslab_11gb  -> F1=0.438 (collapsed, fp=601/600 normal rows flagged)
  - test_csv_dl_udp_2iface            -> F1=0.994 (clean)
Same method both times (beta1+NDT+SVR, via build_ckpt from eval_retrain_beta1norm_loo_smalltobig.py).
Goal: find what's actually different about the two csv's own data for this one entity,
since the earlier claim "this is a pure topology-baseline generalization gap" predicts
BOTH csvs should fail identically -- they don't, so something file-specific explains it.
"""
import sys
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline")
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/src")
import numpy as np, pandas as pd
import build_dataset as bd_orig
from preprocess import transform_stream
from scoring import lift_score
from eval_retrain_beta1norm_loo_smalltobig import (
    make_slice_features_beta1, phase_infer, build_ckpt, dynamic_alpha_series,
    RETRAIN_CKPT, ORIG_TRAIN, ORIG_TOPOS, BETA1_PER_SPLIT, LABEL_ORIG,
    STYPE_NUM, COLD_START_K, DATA_DIR,
)

CU_FEAT_NAMES = ["cpu","mem_pct","mem_bytes","net_tx","net_rx","net_tx-rx","net_tx/rx"]
HELD_OUT = "cu0_du0du1"
CSVS = {
    "restart_noslab (F1=0.438)": f"{DATA_DIR}/test_csv_4cu_restart_noslab_11gb",
    "dl_udp_2iface (F1=0.994)":  f"{DATA_DIR}/test_csv_dl_udp_2iface",
}

beta1 = BETA1_PER_SPLIT[HELD_OUT]
slice_features = make_slice_features_beta1(beta1)
ck = build_ckpt(RETRAIN_CKPT, ORIG_TRAIN, ORIG_TOPOS, HELD_OUT, slice_features)
cfg = bd_orig.TOPOLOGY_REGISTRY[HELD_OUT]
cu_id, du_ids, pci_ids = cfg["cu_id"], cfg["du_ids"], cfg["pci_ids"]
print(f"cu_eps={ck['cu_eps']:.3f} cu_mu={ck['cu_mu']:.3f} cu_sigma={ck['cu_sigma']:.3f}")
print(f"feat_norm (fn_pool): " + ", ".join(f"{n}={v:.4g}" for n,v in zip(CU_FEAT_NAMES, ck["cu_fn_pool"])))

for label, csv_dir in CSVS.items():
    path = f"{csv_dir}/test_{cu_id}_CPU_rep1.csv"
    df = pd.read_csv(path); cols = df.columns.tolist()
    cu_raw = df[bd_orig.get_cu_columns(cu_id, cols)].fillna(0.0).astype(np.float32).values
    du_raw = np.stack([df[bd_orig.get_du_columns(d,p,cols)].fillna(0.0).astype(np.float32).values for d,p in zip(du_ids,pci_ids)], axis=1)
    lbl = df[f"{cu_id}_stressType"].fillna(0).astype(int).values
    phase_col = df["phase"].values if "phase" in df.columns else None
    cu_feat, du_feat = slice_features(cu_raw, du_raw)
    block_id = np.zeros(len(cu_feat), dtype=np.int64)
    cu_s, du_s, _, _ = transform_stream(ck["bundle"], cu_feat, du_feat, block_id)
    cu_sqerr, _ = phase_infer(ck["model"], cu_s, du_s)
    start = COLD_START_K
    lbl_ev = (lbl[start+1:]==STYPE_NUM["CPU"]).astype(int)
    phase_ev = phase_col[start+1:] if phase_col is not None else None
    sqerr = cu_sqerr[start:]
    fn_pool = ck["cu_fn_pool"]
    lift = sqerr / fn_pool[None,:]
    scores = lift_score(sqerr, fn_pool)
    smoothed = dynamic_alpha_series(scores, ck["cu_mu"], ck["cu_sigma"], ck["cu_svr"])
    pred = (smoothed>ck["cu_eps"]).astype(int)
    mask = (phase_ev != "RECOVERY") if phase_ev is not None else np.ones(len(pred),dtype=bool)
    tp = (pred==1)&(lbl_ev==1)&mask; fp = (pred==1)&(lbl_ev==0)&mask; fn = (pred==0)&(lbl_ev==1)&mask

    print(f"\n=== {label} === path={path}")
    print(f"  rows={len(df)} eval_rows={mask.sum()} tp={tp.sum()} fp={fp.sum()} fn={fn.sum()}")
    # cold-start window: scores right after cold-start cutoff (first 40 eval rows)
    print(f"  cu_s (scaled, post cold-start) first-10-rows per feature (NORMAL):")
    for i in range(min(10, cu_s.shape[0]-start-1)):
        row = cu_s[start+1+i]
        print(f"    t={i}: " + ", ".join(f"{n}={row[j]:.2f}" for j,n in enumerate(CU_FEAT_NAMES)))
    normal_lift = lift[lbl_ev==0]
    print(f"  ALL-normal-rows mean lift per feature: " + ", ".join(f"{n}={v:.2f}" for n,v in zip(CU_FEAT_NAMES, normal_lift.mean(axis=0))))
    print(f"  ALL-normal-rows p99 lift per feature:  " + ", ".join(f"{n}={v:.2f}" for n,v in zip(CU_FEAT_NAMES, np.percentile(normal_lift,99,axis=0))))
    print(f"  ALL-normal-rows max lift per feature:  " + ", ".join(f"{n}={v:.2f}" for n,v in zip(CU_FEAT_NAMES, normal_lift.max(axis=0))))
    if fp.sum()>0:
        fp_lift = lift[fp]
        argmax_counts = np.bincount(fp_lift.argmax(axis=1), minlength=len(CU_FEAT_NAMES))
        print(f"  FP argmax-feature histogram: " + ", ".join(f"{n}={c}" for n,c in zip(CU_FEAT_NAMES, argmax_counts)))

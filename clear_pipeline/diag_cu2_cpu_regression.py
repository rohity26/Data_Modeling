"""Diagnose the cu2 (cu0_du0du1) CU-level CPU F1 regression found in
eval_retrain_beta1norm_loo_smalltobig.py (F1=0.438, tp=234, fp=601, fn=0 --
perfect recall, but the score crosses eps on far too many NORMAL rows).
Per-feature attribution: for every row flagged a false positive, which raw
CU feature (post slice/beta1-correction) has the largest lift ratio
(sqerr/feat_norm)? Compare cu2's own CPU file against cu1/cu3/cu4's CPU
files (all clean, F1 0.88-0.97) scored by their OWN checkpoint, same method,
to see what's different about cu2 specifically.
"""
import sys, json
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline")
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/src")
import numpy as np, pandas as pd, torch
import build_dataset as bd_orig
from preprocess import fit_bundle, transform_stream
from model_calibrated import CalibratedTopoAR, feat_norm_calibrated
from scoring import lift_score
import ndt_threshold as ndt
from eval_retrain_beta1norm_loo_smalltobig import (
    make_slice_features_beta1, load_npz, phase_infer, build_ckpt,
    RETRAIN_CKPT, ORIG_TRAIN, ORIG_TOPOS, BETA1_PER_SPLIT, LABEL_ORIG,
    STRESS_ORDER, STYPE_NUM, COLD_START_K, DATA_DIR,
)

CU_FEAT_NAMES = ["cpu","mem_pct","mem_bytes","net_tx","net_rx","net_tx-rx","net_tx/rx"]
RESTART_NOSLAB_CSV = f"{DATA_DIR}/test_csv_4cu_restart_noslab_11gb"

def orig_topo_du(held_out):
    cfg = bd_orig.TOPOLOGY_REGISTRY[held_out]
    return cfg["cu_id"], cfg["du_ids"], cfg["pci_ids"]

def diag_one(held_out, stress="CPU"):
    beta1 = BETA1_PER_SPLIT[held_out]
    slice_features = make_slice_features_beta1(beta1)
    ck = build_ckpt(RETRAIN_CKPT, ORIG_TRAIN, ORIG_TOPOS, held_out, slice_features)
    cu_id, du_ids, pci_ids = orig_topo_du(held_out)

    path = f"{RESTART_NOSLAB_CSV}/test_{cu_id}_{stress}_rep1.csv"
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
    lbl_ev = (lbl[start+1:]==STYPE_NUM[stress]).astype(int)
    phase_ev = phase_col[start+1:] if phase_col is not None else None
    sqerr = cu_sqerr[start:]
    fn_pool = ck["cu_fn_pool"]
    lift = sqerr / fn_pool[None,:]
    scores = lift_score(sqerr, fn_pool)
    from eval_retrain_beta1norm_loo_smalltobig import dynamic_alpha_series
    smoothed = dynamic_alpha_series(scores, ck["cu_mu"], ck["cu_sigma"], ck["cu_svr"])
    pred = (smoothed>ck["cu_eps"]).astype(int)
    mask = (phase_ev != "RECOVERY") if phase_ev is not None else np.ones(len(pred),dtype=bool)

    tp = (pred==1)&(lbl_ev==1)&mask; fp = (pred==1)&(lbl_ev==0)&mask; fn = (pred==0)&(lbl_ev==1)&mask
    print(f"\n=== {LABEL_ORIG[held_out]} ({held_out}) {stress} file ===")
    print(f"  cu_eps={ck['cu_eps']:.3f} cu_mu={ck['cu_mu']:.3f} cu_sigma={ck['cu_sigma']:.3f}")
    print(f"  feat_norm (fn_pool): " + ", ".join(f"{n}={v:.4g}" for n,v in zip(CU_FEAT_NAMES, fn_pool)))
    print(f"  n_rows={mask.sum()} tp={tp.sum()} fp={fp.sum()} fn={fn.sum()}")
    print(f"  score percentiles (ALL rows): p50={np.percentile(scores,50):.2f} p90={np.percentile(scores,90):.2f} p99={np.percentile(scores,99):.2f} max={scores.max():.2f}")
    print(f"  score percentiles (NORMAL rows only, lbl==0): p50={np.percentile(scores[lbl_ev==0],50):.2f} p90={np.percentile(scores[lbl_ev==0],90):.2f} p99={np.percentile(scores[lbl_ev==0],99):.2f} max={scores[lbl_ev==0].max():.2f}")
    print(f"  smoothed score percentiles (NORMAL rows only): p50={np.percentile(smoothed[lbl_ev==0],50):.2f} p90={np.percentile(smoothed[lbl_ev==0],90):.2f} p99={np.percentile(smoothed[lbl_ev==0],99):.2f} max={smoothed[lbl_ev==0].max():.2f}")

    if fp.sum()>0:
        fp_lift = lift[fp]
        argmax_counts = np.bincount(fp_lift.argmax(axis=1), minlength=len(CU_FEAT_NAMES))
        print(f"  FP argmax-feature histogram: " + ", ".join(f"{n}={c}" for n,c in zip(CU_FEAT_NAMES, argmax_counts)))
        print(f"  FP mean lift per feature: " + ", ".join(f"{n}={v:.2f}" for n,v in zip(CU_FEAT_NAMES, fp_lift.mean(axis=0))))
    # normal-row lift stats regardless of fp/tp (post-threshold), for context
    normal_lift = lift[lbl_ev==0]
    print(f"  ALL-normal-rows mean lift per feature: " + ", ".join(f"{n}={v:.2f}" for n,v in zip(CU_FEAT_NAMES, normal_lift.mean(axis=0))))
    print(f"  ALL-normal-rows p99 lift per feature:  " + ", ".join(f"{n}={v:.2f}" for n,v in zip(CU_FEAT_NAMES, np.percentile(normal_lift,99,axis=0))))
    return dict(scores=scores, smoothed=smoothed, lbl=lbl_ev, mask=mask, eps=ck["cu_eps"], lift=lift)

if __name__ == "__main__":
    for ho in ORIG_TOPOS:
        diag_one(ho, "CPU")

"""Generate full-resolution score/threshold traces for the two vartraffic
OLD-model evaluations (1cu2du, 1cu1du) for a threshold-plot dashboard.
Reuses the exact scoring path from eval_vartraffic_1cu2du_4stress.py /
eval_vartraffic_1cu1du_4stress.py (imported, not re-derived).
"""
import sys, json, importlib
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline")
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/src")
import numpy as np, pandas as pd, os
from preprocess import transform_stream
from scoring import lift_score

CLEAR = "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline"

ev2 = importlib.import_module("eval_vartraffic_1cu2du_4stress")
ev1 = importlib.import_module("eval_vartraffic_1cu1du_4stress")

def metrics_f1(pred, lbl):
    tp=int(((pred==1)&(lbl==1)).sum()); fp=int(((pred==1)&(lbl==0)).sum()); fn=int(((pred==0)&(lbl==1)).sum())
    p=tp/(tp+fp+1e-9); r=tp/(tp+fn+1e-9)
    return float(2*p*r/(p+r+1e-9))

def trace_cu(ck, bd_mod, csv_dir, cu_id, du_ids, pci_ids, stress, STYPE_NUM, STRESS_ORDER, COLD_START_K):
    path = f"{csv_dir}/test_{cu_id}_{stress}_rep1.csv"
    if not os.path.isfile(path): return None
    df = pd.read_csv(path); cols = df.columns.tolist()
    cu_raw = df[bd_mod.get_cu_columns(cu_id, cols)].fillna(0.0).astype(np.float32).values
    du_raw = np.stack([df[bd_mod.get_du_columns(d,p,cols)].fillna(0.0).astype(np.float32).values for d,p in zip(du_ids,pci_ids)], axis=1)
    lbl = df[f"{cu_id}_stressType"].fillna(0).astype(int).values
    phase_col = df["phase"].values if "phase" in df.columns else None
    sf = ck["slice_features"]
    cu_feat, du_feat = sf(cu_raw, du_raw)
    block_id = np.zeros(len(cu_feat), dtype=np.int64)
    cu_s, du_s, _, _ = transform_stream(ck["bundle"], cu_feat, du_feat, block_id)
    cu_sqerr, _ = phase_infer_mod.phase_infer(ck["model"], cu_s, du_s)
    start = COLD_START_K
    lbl_ev = (lbl[start+1:]==STYPE_NUM[stress]).astype(int)
    scores = lift_score(cu_sqerr[start:], ck["cu_fn_pool"])
    smoothed = phase_infer_mod.dynamic_alpha_series(scores, ck["cu_mu"], ck["cu_sigma"], ck["cu_svr"])
    pred = (smoothed>ck["cu_eps"]).astype(int)
    phase_ev = phase_col[start+1:].tolist() if phase_col is not None else None
    f1 = metrics_f1(pred, lbl_ev)
    return {"score": scores.tolist(), "smoothed": smoothed.tolist(), "eps": float(ck["cu_eps"]),
            "label": lbl_ev.tolist(), "phase": phase_ev, "f1": f1}

def trace_du(ck, bd_mod, csv_dir, cu_id, du_ids, pci_ids, du_slot, stress, STYPE_NUM, STRESS_ORDER, COLD_START_K):
    du_id = du_ids[du_slot]
    path = f"{csv_dir}/test_{du_id}_{stress}_rep1.csv"
    if not os.path.isfile(path): return None
    df = pd.read_csv(path); cols = df.columns.tolist()
    cu_raw = df[bd_mod.get_cu_columns(cu_id, cols)].fillna(0.0).astype(np.float32).values
    du_raw = np.stack([df[bd_mod.get_du_columns(d,p,cols)].fillna(0.0).astype(np.float32).values for d,p in zip(du_ids,pci_ids)], axis=1)
    lbl = df[f"{du_id}_stressType"].fillna(0).astype(int).values
    phase_col = df["phase"].values if "phase" in df.columns else None
    sf = ck["slice_features"]
    cu_feat, du_feat = sf(cu_raw, du_raw)
    block_id = np.zeros(len(cu_feat), dtype=np.int64)
    cu_s, du_s, _, _ = transform_stream(ck["bundle"], cu_feat, du_feat, block_id)
    _, du_sqerr = phase_infer_mod.phase_infer(ck["model"], cu_s, du_s)
    start = COLD_START_K
    lbl_ev = (lbl[start+1:]==STYPE_NUM[stress]).astype(int)
    phase_ev = phase_col[start+1:].tolist() if phase_col is not None else None
    scores = lift_score(du_sqerr[start:,du_slot,:], ck["du_fn_pool"])
    smoothed = phase_infer_mod.dynamic_alpha_series(scores, ck["du_mu"], ck["du_sigma"], ck["du_svr"])
    pred = (smoothed>ck["du_eps"]).astype(int)
    f1 = metrics_f1(pred, lbl_ev)
    return {"score": scores.tolist(), "smoothed": smoothed.tolist(), "eps": float(ck["du_eps"]),
            "label": lbl_ev.tolist(), "phase": phase_ev, "f1": f1}

# use ev2's module-level phase_infer/dynamic_alpha_series (identical code in both files)
phase_infer_mod = ev2

out = {"1cu2du": {}, "1cu1du": {"orig": {}, "new": {}}}

print("=== 1cu2du: building orig-registry checkpoint (cu0_du0du1 held out) ===")
beta1 = ev2.BETA1_ORIG[ev2.HELD_OUT]
sf2 = ev2.make_slice_features_beta1(beta1)
ck2 = ev2.build_ckpt(ev2.ORIG_CKPT, ev2.CU_DL_TRAIN, ev2.ORIG_TOPOS, ev2.HELD_OUT, sf2)
cu_id2, du_ids2, pci_ids2 = ev2.topo_du(ev2.bd_orig, ev2.HELD_OUT)

for entity_key, du_slot in [("CU", None), ("DU0", 0), ("DU1", 1)]:
    out["1cu2du"][entity_key] = {}
    for stress in ev2.STRESS_ORDER:
        if du_slot is None:
            r = trace_cu(ck2, ev2.bd_orig, ev2.CSV_VARTRAFFIC, cu_id2, du_ids2, pci_ids2, stress, ev2.STYPE_NUM, ev2.STRESS_ORDER, ev2.COLD_START_K)
        else:
            r = trace_du(ck2, ev2.bd_orig, ev2.CSV_VARTRAFFIC, cu_id2, du_ids2, pci_ids2, du_slot, stress, ev2.STYPE_NUM, ev2.STRESS_ORDER, ev2.COLD_START_K)
        out["1cu2du"][entity_key][stress] = r
        print(f"  {entity_key} {stress}: f1={r['f1']:.3f} n={len(r['score'])}")

print("\n=== 1cu1du: building orig-registry checkpoint (cu1_du2 held out, trained cu2,3,4) ===")
beta1o = ev1.BETA1_ORIG[ev1.HELD_OUT]
sfo = ev1.make_slice_features_beta1(beta1o)
cko = ev1.build_ckpt(ev1.ORIG_CKPT, ev1.CU_DL_TRAIN, ev1.ORIG_TOPOS, ev1.HELD_OUT, sfo)
cu_id1, du_ids1, pci_ids1 = ev1.GENERIC_CU_ID, ev1.GENERIC_DU_IDS, ev1.GENERIC_PCI_IDS

for entity_key, du_slot in [("CU", None), ("DU0", 0)]:
    out["1cu1du"]["orig"][entity_key] = {}
    for stress in ev1.STRESS_ORDER:
        if du_slot is None:
            r = trace_cu(cko, ev1.bd_orig, ev1.CSV_VARTRAFFIC, cu_id1, du_ids1, pci_ids1, stress, ev1.STYPE_NUM, ev1.STRESS_ORDER, ev1.COLD_START_K)
        else:
            r = trace_du(cko, ev1.bd_orig, ev1.CSV_VARTRAFFIC, cu_id1, du_ids1, pci_ids1, du_slot, stress, ev1.STYPE_NUM, ev1.STRESS_ORDER, ev1.COLD_START_K)
        out["1cu1du"]["orig"][entity_key][stress] = r
        print(f"  {entity_key} {stress}: f1={r['f1']:.3f} n={len(r['score'])}")

print("\n=== 1cu1du: building new-registry checkpoint (cu1_du2 held out, trained cu4,7,10) ===")
beta1n = ev1.BETA1_NEW[ev1.HELD_OUT]
sfn = ev1.make_slice_features_beta1(beta1n)
ckn = ev1.build_ckpt(ev1.NEW_CKPT, ev1.CU_NEW_TRAIN, ev1.NEW_TOPOS, ev1.HELD_OUT, sfn)
cu_id1n, du_ids1n, pci_ids1n = ev1.GENERIC_CU_ID, ev1.GENERIC_DU_IDS, ev1.GENERIC_PCI_IDS

for entity_key, du_slot in [("CU", None), ("DU0", 0)]:
    out["1cu1du"]["new"][entity_key] = {}
    for stress in ev1.STRESS_ORDER:
        if du_slot is None:
            r = trace_cu(ckn, ev1.bd_new, ev1.CSV_VARTRAFFIC, cu_id1n, du_ids1n, pci_ids1n, stress, ev1.STYPE_NUM, ev1.STRESS_ORDER, ev1.COLD_START_K)
        else:
            r = trace_du(ckn, ev1.bd_new, ev1.CSV_VARTRAFFIC, cu_id1n, du_ids1n, pci_ids1n, du_slot, stress, ev1.STYPE_NUM, ev1.STRESS_ORDER, ev1.COLD_START_K)
        out["1cu1du"]["new"][entity_key][stress] = r
        print(f"  {entity_key} {stress}: f1={r['f1']:.3f} n={len(r['score'])}")

with open(f"{CLEAR}/vartraffic_threshold_plot_data.json", "w") as f:
    json.dump(out, f)
print("\nSAVED vartraffic_threshold_plot_data.json")

"""Apples-to-apples old-vs-new comparison: run the IDENTICAL beta1+NDT+SVR
method (import from eval_retrain_beta1norm_loo_smalltobig.py) on the OLD
checkpoint directory (model_DLUDP_NET_normcorrected, eval-time-beta1-only)
for all 4 LOO splits, so it can be diffed directly against the already-saved
eval_retrain_beta1norm_loo_smalltobig_results.json (NEW, beta1-baked-in
retrain). Only the checkpoint directory differs.
"""
import sys, json
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline")
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/src")
import build_dataset as bd_orig
from eval_retrain_beta1norm_loo_smalltobig import (
    make_slice_features_beta1, build_ckpt, eval_target,
    ORIG_TRAIN, ORIG_TOPOS, ORIG_NDU, BETA1_PER_SPLIT, LABEL_ORIG,
    STRESS_ORDER, DATA_DIR, CLEAR,
)

OLD_CKPT = f"{CLEAR}/model_DLUDP_NET_normcorrected"
RESTART_NOSLAB_CSV = f"{DATA_DIR}/test_csv_4cu_restart_noslab_11gb"
BIG_TARGETS = [("cu7", f"{DATA_DIR}/test_csv_1cu7du_11gb_all", 7), ("cu10", f"{DATA_DIR}/test_csv_1cu10du_11gb_all", 10)]

def orig_topo_du(held_out):
    cfg = bd_orig.TOPOLOGY_REGISTRY[held_out]
    return cfg["cu_id"], cfg["du_ids"], cfg["pci_ids"]

results = {"LOO_orig_old_beta1": {}}
print(f"\n{'='*95}\nLOO -- OLD checkpoints (model_DLUDP_NET_normcorrected), own held-out topology, RESTART_NOSLAB csv, beta1+NDT+SVR\n{'='*95}")
for held_out in ORIG_TOPOS:
    beta1 = BETA1_PER_SPLIT[held_out]
    slice_features = make_slice_features_beta1(beta1)
    ck = build_ckpt(OLD_CKPT, ORIG_TRAIN, ORIG_TOPOS, held_out, slice_features)
    cu_id, du_ids, pci_ids = orig_topo_du(held_out)
    n = ORIG_NDU[held_out]
    r = eval_target(ck, bd_orig, RESTART_NOSLAB_CSV, cu_id, du_ids, pci_ids, n_du_score=n)
    results["LOO_orig_old_beta1"][held_out] = r
    print(f"  {LABEL_ORIG[held_out]} ({held_out}, n_du={n}) cu_eps={ck['cu_eps']:.2f} du_eps={ck['du_eps']:.2f}:")
    for k,v in r.items():
        print(f"    {k}: " + ", ".join(f"{s}={v[s]['f1']:.3f}" for s in STRESS_ORDER if s in v))

with open(f"{CLEAR}/eval_old_vs_new_beta1norm_loo_results.json","w") as f:
    json.dump(results, f, indent=1)
print("\nALL DONE -- saved eval_old_vs_new_beta1norm_loo_results.json")

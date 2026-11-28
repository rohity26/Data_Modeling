"""Re-score saved GDN-native checkpoints with an extra label-free threshold: validation 99th percentile.
Reproduces the exact seeded validation split of train_eval_gdn_native.py (no retraining).
Output: gdn_native_p99_<topo>_results.json  (f1_valp99 plus the stored val/oracle for comparison)."""
import sys, os, json, random
import numpy as np, torch
import train_eval_gdn_native as G

topo = sys.argv[1]; cfg = G.bd_orig.TOPOLOGY_REGISTRY[topo]
cu_id, du_ids, pci_ids = cfg["cu_id"], cfg["du_ids"], cfg["pci_ids"]
ck = torch.load(f"{G.CLEAR}/baselines/checkpoints/gdn_native_{topo}.pt", weights_only=False)
lo, hi = ck["lo"], ck["hi"]
z = dict(np.load(f"{G.CLEAR}/CU_DL_UDP_STRESS/{topo}_stress3/train.npz"))
tr = G.feats_of(z["cu"], z["du"]); node_num = tr.shape[1]
random.seed(G.SEED); np.random.seed(G.SEED); torch.manual_seed(G.SEED)
X, Y, _ = G.make_windows(G.minmax(tr, lo, hi), G.SLIDE_STRIDE); L = len(X)
val_len = int(L * G.VAL_RATIO); train_len = int(L * (1 - G.VAL_RATIO))
vs = random.randrange(train_len); vi = np.arange(vs, vs + val_len)
model = G.GDN(node_num, dim=G.DIM, out_layer_inter_dim=G.OUT_LAYER_INTER_DIM, input_dim=G.SLIDE_WIN,
              out_layer_num=G.OUT_LAYER_NUM, topk=G.TOPK).double()
model.load_state_dict(ck["state_dict"])
vsc = G.err_scores(G.predict(model, X[vi]), Y[vi])
thr_max = float(np.max(vsc)); thr_p99 = float(np.percentile(vsc.max(axis=1) if vsc.ndim > 1 else vsc, 99))
print(f"[{topo}] stored thr_val={ck['thr_val']:.4f} recomputed max={thr_max:.4f} p99={thr_p99:.4f}", flush=True)
res = {}
for st in G.STRESS_ORDER:
    res[st] = {}
    for key, ent in [("cu", cu_id)] + [(f"du{k}", d) for k, d in enumerate(du_ids)]:
        p = f"{G.CSV_DIR}/test_{ent}_{st}_rep1.csv"
        if not os.path.isfile(p): continue
        r = G.eval_file(cu_id, du_ids, pci_ids, model, lo, hi, thr_p99, p, f"{ent}_stressType")
        res[st][key] = {"valp99": r["val"], "f1_valp99": r["f1_val"], "valp99_threshold": thr_p99, "n_rows": r["n_rows"]}
        print(f"  {st} {key}: F1_valp99={r['f1_val']:.3f} tp={r['val']['tp']} fp={r['val']['fp']} fn={r['val']['fn']}", flush=True)
json.dump(res, open(f"{G.CLEAR}/baselines/gdn_native_p99_{topo}_results.json", "w"), indent=1)

"""Re-evaluate the saved 'native' baselines (no retraining) on the VARYING-TRAFFIC test folders.
Usage: python eval_baselines_vartraffic.py <tranad|gdn|madgan|vaelstm> <topo>   topo in cu1_du2, cu0_du0du1, cu2_du3du4du5
Test data: data_input/test_csv_cu1234du_vartraffic_CPU_MEM_NET_FLAP (1cuNdu CU file + registry-named DU files), CPU/MEM/NET/FLAP.
Checkpoints, thresholds and metrics are exactly those of the DL-UDP native evaluations (only CSV_DIR, stress list and entity names change)."""
import sys, os, json, random
for _p in ("clear_pipeline/baselines","clear_pipeline","src"): sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/"+_p)
import numpy as np, torch
kind, topo = sys.argv[1], sys.argv[2]
N = {"cu1_du2": 1, "cu0_du0du1": 2, "cu2_du3du4du5": 3}[topo]
STRESS = ["CPU", "MEM", "NET", "FLAP"]
import build_dataset as bd_orig
n_du = len(bd_orig.TOPOLOGY_REGISTRY[topo]["du_ids"])
reg = bd_orig.TOPOLOGY_REGISTRY[topo]
CLEAR = "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline"
DIR = f"{CLEAR}/data_input/test_csv_cu1234du_vartraffic_CPU_MEM_NET_FLAP"
# CU target: per-topology CU file with generic names (srscu0, srsdu0..N-1, pci 1..N)  -- same as eval_6topo_loo_vartraffic.py
# DU targets: shared DU files named by the registry ids (srsdu2 / srsdu0,1 / srsdu3,4,5) with the registry cu/du/pci ids
targets = [("cu", "srscu0", [f"srsdu{i}" for i in range(n_du)], list(range(1, n_du + 1)), lambda st: f"{DIR}/test_1cu{N}du_srscu0_{st}_rep1.csv", "srscu0_stressType")]
targets += [(f"du{k}", reg["cu_id"], reg["du_ids"], reg["pci_ids"], (lambda st, d=d: f"{DIR}/test_{d}_{st}_rep1.csv"), f"{d}_stressType") for k, d in enumerate(reg["du_ids"])]
torch.manual_seed(0); np.random.seed(0); random.seed(0)
res = {}
if kind == "tranad":
    import train_eval_tranad_native as M
    ck = torch.load(f"{CLEAR}/baselines/checkpoints/tranad_native_{topo}.pt", map_location="cpu", weights_only=False)
    lo, hi = ck["lo"], ck["hi"]
    model = M.TranAD(ck["feats"], lr=M.LR, n_window=M.N_WINDOW, batch=M.BATCH).double(); model.load_state_dict(ck["state_dict"])
    z = dict(np.load(f"{CLEAR}/CU_DL_UDP_STRESS/{topo}_stress3/train.npz"))
    tr = M.feats_of(z["cu"], z["du"]); train_scores = M.window_scores(model, M.minmax(tr, lo, hi))
    thr = lambda s: M.pot_threshold(train_scores, s)
    ev = lambda p, lc, cu_id, du_ids, pci_ids: M.eval_file(cu_id, du_ids, pci_ids, model, lo, hi, thr, p, lc)
    show = lambda r: f"F1_PA={r['f1_pointadjusted']:.3f} F1_pw={r['f1_pointwise']:.3f}"
elif kind == "gdn":
    import train_eval_gdn_native as M
    ck = torch.load(f"{CLEAR}/baselines/checkpoints/gdn_native_{topo}.pt", weights_only=False)
    model = M.GDN(ck["node_num"], dim=M.DIM, out_layer_inter_dim=M.OUT_LAYER_INTER_DIM, input_dim=M.SLIDE_WIN,
                  out_layer_num=M.OUT_LAYER_NUM, topk=M.TOPK).double(); model.load_state_dict(ck["state_dict"])
    ev = lambda p, lc, cu_id, du_ids, pci_ids: M.eval_file(cu_id, du_ids, pci_ids, model, ck["lo"], ck["hi"], ck["thr_val"], p, lc)
    show = lambda r: f"F1_val={r['f1_val']:.3f} F1_oracle={r['f1_best_oracle']:.3f}"
elif kind == "madgan":
    import __main__, train_eval_madgan_native as M
    for n in ("Gen", "Dis"): setattr(__main__, n, getattr(M, n))
    model = torch.load(f"{CLEAR}/baselines/checkpoints/madgan_native_{topo}.pt", weights_only=False)
    model[0].eval(); model[1].eval()
    thr_val = float(M.score_windows(model[0], model[1], model[7], model[6]).max())
    ev = lambda p, lc, cu_id, du_ids, pci_ids: M.eval_file(topo, cu_id, du_ids, pci_ids, model, thr_val, p, lc)
    show = lambda r: f"F1_val={r['f1_val']:.3f} F1_oracle={r['f1_oracle']:.3f}"
elif kind == "vaelstm":
    import __main__, train_eval_vaelstm_native as M
    model = torch.load(f"{CLEAR}/baselines/checkpoints/vaelstm_native_{topo}.pt", weights_only=False)
    for n in dir(M):
        if isinstance(getattr(M, n), type) and not hasattr(__main__, n): setattr(__main__, n, getattr(M, n))
    hs = M.score_stream(model[0], model[1], model[4], model[3]); thr_val = float(np.nanmax(hs)); thr_p99 = float(np.nanpercentile(hs, 99))
    ev = lambda p, lc, cu_id, du_ids, pci_ids: M.eval_file(cu_id, du_ids, pci_ids, model, thr_val, p, lc, thr_p99)
    show = lambda r: f"F1_val={r['f1_val']:.3f} F1_oracle={r['f1_oracle']:.3f}"
print(f"[{kind} {topo}] test dir {DIR}", flush=True)
for st in STRESS:
    res[st] = {}
    for key, cu_id, du_ids, pci_ids, pf, lc in targets:
        p = pf(st)
        if not os.path.isfile(p): print("  MISSING", p, flush=True); continue
        r = ev(p, lc, cu_id, du_ids, pci_ids); res[st][key] = r; print(f"  {st} {key:4s}: {show(r)}", flush=True)
out = f"{CLEAR}/baselines/{kind}_native_vt1234_{topo}_results.json"
json.dump(res, open(out, "w"), indent=1); print(f"ALL DONE -- saved {out}", flush=True)

"""Run a native baseline on the port-flap collection (FLAP stress, test_csv_portflap_11gb_marked).
usage: python flap_runner.py {tranad,gdn,madgan,vaelstm} <topo>
TranAD and GDN reuse the checkpoints saved by their DL-UDP runs (no retraining).
MAD-GAN and VAE-LSTM saved no checkpoint, so they are retrained with the original seed/recipe.
Each native script's own main()/eval code is used unchanged; only test dir, stress list and output name change.
Output: baselines/flap_{name}_{topo}_results.json"""
import sys, os, json, builtins
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
name, topo = sys.argv[1], sys.argv[2]
CLEAR = "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline"
FLAPDIR = f"{CLEAR}/data_input/test_csv_portflap_11gb_marked"
OUT = f"{CLEAR}/baselines/flap_{name}_{topo}_results.json"
mods = {"tranad": "train_eval_tranad_native", "gdn": "train_eval_gdn_native",
        "madgan": "train_eval_madgan_native", "vaelstm": "train_eval_vaelstm_native"}
import importlib; mod = importlib.import_module(mods[name])
mod.CSV_DIR = FLAPDIR; mod.STRESS_ORDER = ["FLAP"]
sys.argv = [sys.argv[0], topo]
def _open(p, m="r", *a, **k):
    if "w" in m and str(p).endswith("_results.json"): p = OUT
    return builtins.open(p, m, *a, **k)
mod.open = _open
import numpy as np, torch
import build_dataset as bd_orig
if name == "tranad":
    ck = torch.load(f"{CLEAR}/baselines/checkpoints/tranad_native_{topo}.pt", map_location="cpu", weights_only=False)
    def train(t):
        z = dict(np.load(f"{CLEAR}/CU_DL_UDP_STRESS/{t}_stress3/train.npz")); tr = mod.feats_of(z["cu"], z["du"])
        m = mod.TranAD(ck["feats"], lr=mod.LR, n_window=mod.N_WINDOW, batch=mod.BATCH).double(); m.load_state_dict(ck["state_dict"]); m.eval()
        return m, ck["lo"], ck["hi"], mod.minmax(tr, ck["lo"], ck["hi"])
    mod.train = train; mod.main()
elif name == "gdn":
    ck = torch.load(f"{CLEAR}/baselines/checkpoints/gdn_native_{topo}.pt", map_location="cpu", weights_only=False)
    cfg = bd_orig.TOPOLOGY_REGISTRY[topo]; cu_id, du_ids, pci_ids = cfg["cu_id"], cfg["du_ids"], cfg["pci_ids"]
    model = mod.GDN(ck["node_num"], dim=mod.DIM, out_layer_inter_dim=mod.OUT_LAYER_INTER_DIM, input_dim=mod.SLIDE_WIN,
                    out_layer_num=mod.OUT_LAYER_NUM, topk=mod.TOPK).double(); model.load_state_dict(ck["state_dict"]); model.eval()
    res = {"FLAP": {}}
    for key, ent in [("cu", cu_id)] + [(f"du{k}", d) for k, d in enumerate(du_ids)]:
        p = f"{FLAPDIR}/test_{ent}_FLAP_rep1.csv"
        if not os.path.isfile(p): continue
        r = mod.eval_file(cu_id, du_ids, pci_ids, model, ck["lo"], ck["hi"], ck["thr_val"], p, f"{ent}_stressType"); res["FLAP"][key] = r
        print(f"  FLAP {key}: F1_val={r['f1_val']:.3f} F1_best(oracle)={r['f1_best_oracle']:.3f}", flush=True)
    json.dump(res, open(OUT, "w"), indent=1); print("saved", OUT)
else:
    _orig_train = mod.train
    def train_and_save(*a, **k):
        out = _orig_train(*a, **k)
        torch.save(out, f"{CLEAR}/baselines/checkpoints/{name}_native_{topo}.pt")
        print("saved trained model ->", f"checkpoints/{name}_native_{topo}.pt", flush=True)
        return out
    mod.train = train_and_save; mod.main()

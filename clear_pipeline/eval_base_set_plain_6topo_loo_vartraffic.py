"""BASELINE eval (DeepSets / SetTransformer), 6-topology LOO, varying-traffic CPU/MEM/NET/FLAP, CU and DU separately.
Models trained WITH beta1 + /N_DU (user decision 2026-12-02: keep normalization for baselines); the same beta1 (from
the training log) + /N_DU is applied to the test data.
Scoring uses NONE of our scoring method: no NDT, no EWMA, no SVR dynamic alpha, no feat_norm.
  score[row]  = plain mean squared next-step prediction error over that entity's features (scaled space)
  threshold   = MAX score over the NORMAL calibration rows (last 20% of each of the 5 training topologies, cold start 64
                dropped), pooled per entity type (one CU threshold, one DU threshold pooled over all DUs)
  prediction  = score > threshold ; point-wise F1 vs stressType label, RECOVERY rows excluded, first 64 test rows dropped.
Usage: python eval_base_set_plain_6topo_loo_vartraffic.py <deepsets|settrans>"""
import os, sys, json
CLEAR_HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(CLEAR_HERE)
BASE = sys.argv[1]; assert BASE in ("deepsets", "settrans")
THR = sys.argv[2] if len(sys.argv) > 2 else "max"
NONORM = len(sys.argv) > 3 and sys.argv[3] == "nonorm"   # models trained WITHOUT beta1 and /N_DU   # "max" (default) or "p99" of the normal calibration scores
_src = open("eval_vartraffic_1cu3du_1cu4du.py").read().split("CU_DL_TRAIN=")[0]
_src = _src.replace("/home/cs26mtech02007/Rohit_data_modeling-2", os.path.dirname(CLEAR_HERE))
exec(_src)
from model_setbaselines import DeepSetsBaseline, SetTransformerBaseline
Model = {"deepsets": DeepSetsBaseline, "settrans": SetTransformerBaseline}[BASE]
CK = f"{CLEAR}/" + {"deepsets": "model_BASE_DeepSets_6TOPO", "settrans": "model_BASE_SetTrans_6TOPO"}[BASE]
if NONORM: CK = CK.replace("_6TOPO", "_noNorm_6TOPO")
BETA1 = {json.loads(l)["held_out_topo"]: json.loads(l)["beta1"] for l in open(f"baseline_{BASE}{'_noNorm' if NONORM else ''}_6topo_training_log.jsonl")}
TRAIN = f"{CLEAR}/CU_6TOPO_DL"
TOPOS = ["cu1_du2","cu0_du0du1","cu2_du3du4du5","cu3_du6du7du8du9","cu0_7du","cu0_10du"]
LAB = {"cu1_du2":"cu1","cu0_du0du1":"cu2","cu2_du3du4du5":"cu3","cu3_du6du7du8du9":"cu4","cu0_7du":"cu7","cu0_10du":"cu10"}
NDU = {"cu1_du2":1,"cu0_du0du1":2,"cu2_du3du4du5":3,"cu3_du6du7du8du9":4,"cu0_7du":7,"cu0_10du":10}
D1234 = f"{DATA_DIR}/test_csv_cu1234du_vartraffic_CPU_MEM_NET_FLAP"
DBIG = {"cu0_7du": f"{DATA_DIR}/test_csv_cu7du_vartraffic_CPU_MEM_NET_FLAP", "cu0_10du": f"{DATA_DIR}/test_csv_cu10du_vartraffic_CPU_MEM_NET_FLAP"}


def make_slice_features_nonorm():
    """Same as training in retrain_loo_baseline_set_nonorm_6topo.py: NO /N_DU, NO beta1."""
    def slice_features(cu_raw, du_raw):
        cu = cu_raw.astype(np.float32).copy(); du = du_raw.astype(np.float32).copy()
        cu = cu[:, CU_FEAT_SLICE]; du = du[:, :, DU_FEAT_SLICE]
        cu = impute(cu, CU_IRATE_IDX); du = impute(du, DU_IRATE_IDX)
        tx, rx = cu[:, 3:4], cu[:, 4:5]; cu = np.concatenate([cu, tx - rx, tx / (rx + 1e-6)], axis=1)
        dtx, drx = du[:, :, 4:5], du[:, :, 5:6]; du = np.concatenate([du, dtx - drx, dtx / (drx + 1e-6)], axis=2)
        return cu, du
    return slice_features


def build(held, sf):
    train_topos = [t for t in TOPOS if t != held]
    ck = torch.load(f"{CK}/normfix_model_ckpt_test_{held}.pt", map_location="cpu")
    raw = [dict(zip(["cu", "du", "block_id"], load_npz(sf, TRAIN, t))) for t in train_topos]
    bundle = fit_bundle(raw, [], [], version="v0")
    model = Model(cu_dim=ck["cu_dim"], du_dim=ck["du_dim"], embed_dim=ck["embed_dim"]).to(DEVICE)
    model.load_state_dict(ck["state_dict"])
    cu_sc, du_sc = [], []
    for r in raw:
        cu_s, du_s, _, _ = transform_stream(bundle, r["cu"], r["du"], r["block_id"])
        n_fit = len(cu_s) - int(round(CAL_FRAC * len(cu_s)))
        cq, dq = phase_infer(model, cu_s[n_fit:], du_s[n_fit:])
        cu_sc.append(cq[COLD_START_K:].mean(-1))
        du_sc.append(dq[COLD_START_K:].mean(-1).ravel())
    cu_sc = np.concatenate(cu_sc); du_sc = np.concatenate(du_sc)
    return dict(bundle=bundle, model=model, sf=sf, cu_thr=float(cu_sc.max() if THR == "max" else np.percentile(cu_sc, float(THR[1:]))),
                du_thr=float(du_sc.max() if THR == "max" else np.percentile(du_sc, float(THR[1:]))),
                cal_cu_p99=float(np.percentile(cu_sc, 99)), cal_du_p99=float(np.percentile(du_sc, 99)))


def score_file(ck, path, cu_id, du_ids, pci_ids, ent, slot, stress):
    df = pd.read_csv(path); cols = df.columns.tolist()
    cu_raw = df[bd_orig.get_cu_columns(cu_id, cols)].fillna(0.0).astype(np.float32).values
    du_raw = np.stack([df[bd_orig.get_du_columns(d, p, cols)].fillna(0.0).astype(np.float32).values
                       for d, p in zip(du_ids, pci_ids)], axis=1)
    lbl = df[f"{ent}_stressType"].fillna(0).astype(int).values
    cu_f, du_f = ck["sf"](cu_raw, du_raw)
    cu_s, du_s, _, _ = transform_stream(ck["bundle"], cu_f, du_f, np.zeros(len(cu_f), dtype=np.int64))
    cq, dq = phase_infer(ck["model"], cu_s, du_s)
    s = COLD_START_K
    sc = cq[s:].mean(-1) if slot is None else dq[s:, slot, :].mean(-1)
    thr = ck["cu_thr"] if slot is None else ck["du_thr"]
    pred = (sc > thr).astype(int)
    y = (lbl[s + 1:] == STYPE_NUM[stress]).astype(int)
    mask = (df["phase"].values[s + 1:] != "RECOVERY") if "phase" in df.columns else np.ones(len(y), bool)
    m = metrics(pred[mask], y[mask]); m["n_rows"] = int(mask.sum())
    return m


def score_entity(ck, file_prefix, cu_id, du_ids, pci_ids, ent, slot):
    out = {}
    for st in STRESS_ORDER:
        p = f"{file_prefix}_{st}_rep1.csv"
        if os.path.isfile(p):
            out[st] = score_file(ck, p, cu_id, du_ids, pci_ids, ent, slot, st)
    return out


out_path = f"{CLEAR}/eval_base_{BASE}{'_noNorm' if NONORM else ''}_plain_6topo_loo_vartraffic_results.json" if THR == "max" else f"{CLEAR}/eval_base_{BASE}{'_noNorm' if NONORM else ''}_plain_{THR}_6topo_loo_vartraffic_results.json"
res = {"method": "plain MSE score, threshold = max over normal calibration rows (5 training topologies), "
                 "no NDT/EWMA/SVR/feat_norm; beta1 + /N_DU ON", "threshold": THR, "models": CK, "loo": {}}
for held in TOPOS:
    lab, n = LAB[held], NDU[held]
    ck = build(held, make_slice_features_nonorm() if NONORM else make_slice_features_beta1(BETA1[held]))
    print(f"{lab}-held  cu_thr={ck['cu_thr']:.4f} (cal p99 {ck['cal_cu_p99']:.4f})  "
          f"du_thr={ck['du_thr']:.4f} (cal p99 {ck['cal_du_p99']:.4f})", flush=True)
    r = {}
    if held in DBIG:
        g = [f"srsdu{i}" for i in range(n)]; pci = list(range(1, n + 1)); D = DBIG[held]
        r["cu"] = score_entity(ck, f"{D}/test_srscu0", "srscu0", g, pci, "srscu0", None)
        for k in range(n):
            r[f"du{k}"] = score_entity(ck, f"{D}/test_srsdu{k}", "srscu0", g, pci, f"srsdu{k}", k)
    else:
        # cu1-4: CU file uses generic ids (test_1cu{N}du_srscu0_*), DU files use the orig-registry ids (test_srsdu{K}_*)
        g = [f"srsdu{i}" for i in range(n)]; pci = list(range(1, n + 1))
        r["cu"] = score_entity(ck, f"{D1234}/test_1cu{n}du_srscu0", "srscu0", g, pci, "srscu0", None)
        reg = bd_orig.TOPOLOGY_REGISTRY[held]
        for k, d in enumerate(reg["du_ids"]):
            r[f"du{k}"] = score_entity(ck, f"{D1234}/test_{d}", reg["cu_id"], reg["du_ids"], reg["pci_ids"], d, k)
    r["cu_thr"], r["du_thr"], r["beta1"] = ck["cu_thr"], ck["du_thr"], BETA1[held]
    res["loo"][lab] = r
    for k, v in r.items():
        if isinstance(v, dict) and k != "beta1":
            print(f"   {k:5s}", {s: round(x["f1"], 3) for s, x in v.items()}, flush=True)
    json.dump(res, open(out_path, "w"), indent=1)
print("ALL DONE", flush=True)

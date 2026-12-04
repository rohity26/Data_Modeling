"""Existing trained 'native' baselines (no retraining, same ÷N_DU feature normalization as before) scored with the TOPAZ evaluation method:
per-row baseline anomaly score -> NDT threshold (z 2.5-20 step .5, calibrated on EWMA(alpha=.05) of normal calibration scores) -> SVR dynamic-alpha EWMA
on the test stream -> point-wise F1, first 64 rows dropped, RECOVERY rows excluded.  Calibration scores = the baseline's own score on the last 10% of the topology's
train.npz (held-out normal tail for GDN/MAD-GAN/VAE-LSTM; TranAD trained on all of it).
Usage: python eval_baselines_topaz_method.py <tranad|gdn|madgan|vaelstm> <topo>   topo in cu1_du2, cu0_du0du1, cu2_du3du4du5"""
import sys, os, json, random
CLEAR = "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline"
for _p in ("clear_pipeline/baselines", "clear_pipeline", "src"): sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/" + _p)
exec(open(f"{CLEAR}/eval_vartraffic_1cu3du_1cu4du.py").read().split("CU_DL_TRAIN=")[0])   # NDT / SVR / dynamic-alpha / metrics helpers (unchanged)
kind, topo = sys.argv[1], sys.argv[2]
N = {"cu1_du2": 1, "cu0_du0du1": 2, "cu2_du3du4du5": 3}[topo]
reg = bd_orig.TOPOLOGY_REGISTRY[topo]; n_du = len(reg["du_ids"])
DIR = f"{CLEAR}/data_input/test_csv_cu1234du_vartraffic_CPU_MEM_NET_FLAP"
targets = [("cu", "srscu0", [f"srsdu{i}" for i in range(n_du)], list(range(1, n_du + 1)), lambda st: f"{DIR}/test_1cu{N}du_srscu0_{st}_rep1.csv", "srscu0_stressType")]
targets += [(f"du{k}", reg["cu_id"], reg["du_ids"], reg["pci_ids"], (lambda st, d=d: f"{DIR}/test_{d}_{st}_rep1.csv"), f"{d}_stressType") for k, d in enumerate(reg["du_ids"])]
torch.manual_seed(0); np.random.seed(0); random.seed(0)
CK = f"{CLEAR}/baselines/checkpoints"
if kind == "tranad":
    import train_eval_tranad_native as M
    ck = torch.load(f"{CK}/tranad_native_{topo}.pt", map_location="cpu", weights_only=False); lo, hi = ck["lo"], ck["hi"]
    model = M.TranAD(ck["feats"], lr=M.LR, n_window=M.N_WINDOW, batch=M.BATCH).double(); model.load_state_dict(ck["state_dict"])
    def score_rows(cu_raw, du_raw):
        sc_full = M.window_scores(model, M.minmax(M.feats_of(cu_raw, du_raw), lo, hi))
        idx = np.arange(M.COLD_START_K, len(sc_full)); return sc_full[idx], np.maximum(idx - 1, 0)
elif kind == "gdn":
    import train_eval_gdn_native as M
    ck = torch.load(f"{CK}/gdn_native_{topo}.pt", weights_only=False); lo, hi = ck["lo"], ck["hi"]
    model = M.GDN(ck["node_num"], dim=M.DIM, out_layer_inter_dim=M.OUT_LAYER_INTER_DIM, input_dim=M.SLIDE_WIN, out_layer_num=M.OUT_LAYER_NUM, topk=M.TOPK).double(); model.load_state_dict(ck["state_dict"])
    def score_rows(cu_raw, du_raw):
        X, Y, rows = M.make_windows(M.minmax(M.feats_of(cu_raw, du_raw), lo, hi), 1)
        sc = M.err_scores(M.predict(model, X), Y).max(axis=1); keep = rows >= M.COLD_START_K; return sc[keep], rows[keep]
elif kind == "madgan":
    import __main__, train_eval_madgan_native as M
    for n in ("Gen", "Dis"): setattr(__main__, n, getattr(M, n))
    mm = torch.load(f"{CK}/madgan_native_{topo}.pt", weights_only=False); mm[0].eval(); mm[1].eval()
    G, D, (mlo, mhi, pca), lo, hi, _f, sigma, _ = mm
    def score_rows(cu_raw, du_raw):
        comb = M.to_minus1_1(pca.transform(M.to_minus1_1(M.feats_of(cu_raw, du_raw), mlo, mhi)), lo, hi).astype(np.float32)
        wins, starts = M.make_windows(comb, M.SEQ_STEP); ws = M.score_windows(G, D, wins, sigma)
        tot = np.zeros(len(comb)); cnt = np.zeros(len(comb))
        for w, s_ in zip(ws, starts): tot[s_:s_ + M.SEQ_LEN] += w; cnt[s_:s_ + M.SEQ_LEN] += 1
        return (tot / np.maximum(cnt, 1))[M.COLD_START_K:], np.arange(len(comb))[M.COLD_START_K:]
elif kind == "vaelstm":
    import __main__, train_eval_vaelstm_native as M
    mm = torch.load(f"{CK}/vaelstm_native_{topo}.pt", weights_only=False)
    for n in dir(M):
        if isinstance(getattr(M, n), type) and not hasattr(__main__, n): setattr(__main__, n, getattr(M, n))
    vae, lstm, bundle, nf, _ = mm
    def score_rows(cu_raw, du_raw):
        comb = ((M.feats_of(cu_raw, du_raw) - bundle[0]) / bundle[1]).astype(np.float32)
        sc = M.score_stream(vae, lstm, comb, nf); first = np.where(~np.isnan(sc))[0][0]; sc = np.where(np.isnan(sc), np.nanmin(sc), sc)
        s0 = max(M.COLD_START_K, first); return sc[s0:], np.arange(s0, len(sc))
# ---- calibration (Topaz): NDT eps on EWMA(.05) of normal scores, SVR on the raw normal-score pool
z = dict(np.load(f"{CLEAR}/CU_DL_UDP_STRESS/{topo}_stress3/train.npz")); s = int(len(z["cu"]) * 0.9)
cal, _ = score_rows(z["cu"][s:], z["du"][s:]); cal = np.asarray(cal, dtype=np.float64)
eps = float(ndt.select_threshold(ndt.ewma_smooth(cal, alpha=BASE_ALPHA), z_values=Z_VALUES)["eps"])
svr, mu, sigma = simulate_and_train_svr(cal, np.random.default_rng(42))
print(f"[{kind} {topo}] calib rows={len(cal)} mu={mu:.5g} sigma={sigma:.5g} eps={eps:.5g}", flush=True)
res = {"_calib": {"n": len(cal), "mu": mu, "sigma": sigma, "eps": eps}}
for st in STRESS_ORDER:
    res[st] = {}
    for key, cu_id, du_ids, pci_ids, pf, lc in targets:
        p = pf(st)
        if not os.path.isfile(p): print("  MISSING", p, flush=True); continue
        df = pd.read_csv(p); cols = df.columns.tolist()
        cu_raw = df[bd_orig.get_cu_columns(cu_id, cols)].fillna(0.0).astype(np.float32).values
        du_raw = np.stack([df[bd_orig.get_du_columns(d, q, cols)].fillna(0.0).astype(np.float32).values for d, q in zip(du_ids, pci_ids)], axis=1)
        lbl = df[lc].fillna(0).astype(int).values; ph = df["phase"].values if "phase" in df.columns else None
        sc, rows = score_rows(cu_raw, du_raw)
        pred = (dynamic_alpha_series(np.asarray(sc, dtype=np.float64), mu, sigma, svr) > eps).astype(int); l = (lbl[rows] != 0).astype(int)
        if ph is not None: m = ph[rows] != "RECOVERY"; pred, l = pred[m], l[m]
        r = metrics(pred, l); r["n_rows"] = len(l); res[st][key] = r
        print(f"  {st} {key:4s}: F1={r['f1']:.3f} tp={r['tp']} fp={r['fp']} fn={r['fn']}", flush=True)
out = f"{CLEAR}/baselines/{kind}_topaz_eval_vt1234_{topo}_results.json"
json.dump(res, open(out, "w"), indent=1); print(f"ALL DONE -- saved {out}", flush=True)

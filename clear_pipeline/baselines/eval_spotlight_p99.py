"""SpotLight JVGAN stage (existing trained checkpoint, no retraining, same ÷N_DU feature normalization) scored with a LABEL-FREE 99th-percentile threshold (percentile of the lift-score row scores on the held-out normal windows; no smoothing; JVGAN only, no MRPI).
Row score of an entity = Topaz lift score on the JVGAN per-feature residuals: max_k residual_k / feat_norm_k, feat_norm = mean residual on the held-out normal windows
(Topaz feat_norm_calibrated). Then NDT threshold (z 2.5-20 on EWMA(.05) of normal scores) + SVR dynamic-alpha EWMA, point-wise F1, cold start 64, RECOVERY excluded.
CU entity: its own calibration. DU entities: calibration pooled over the DUs (one feat_norm, SVR on the pooled scores, eps = mean of per-DU NDT picks), as Topaz does.
MRPI/CSDI verification is NOT applied (it only filters flagged points, it does not produce a score).
Usage: python eval_spotlight_topaz_method.py <topo>"""
import sys, os, json, random
CLEAR = "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline"
for _p in ("clear_pipeline/baselines", "clear_pipeline", "src"): sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/" + _p)
exec(open(f"{CLEAR}/eval_vartraffic_1cu3du_1cu4du.py").read().split("CU_DL_TRAIN=")[0])
import train_eval_spotlight_native as sl
topo = sys.argv[1]; N = {"cu1_du2": 1, "cu0_du0du1": 2, "cu2_du3du4du5": 3}[topo]
reg = bd_orig.TOPOLOGY_REGISTRY[topo]; n_du = len(reg["du_ids"]); DIRV = f"{CLEAR}/data_input/test_csv_cu1234du_vartraffic_CPU_MEM_NET_FLAP"
torch.manual_seed(0); np.random.seed(0); random.seed(0)
z = dict(np.load(f"{CLEAR}/CU_DL_UDP_STRESS/{topo}_stress3/train.npz"))
X, fcu, fdu = sl.feats_of(z["cu"], z["du"]); F = X.shape[1]; ch = sl.chunks(F)
ck = torch.load(f"{CLEAR}/baselines/checkpoints/spotlight_native_{topo}.pt", weights_only=False); scale = ck["scale"]
Xs = X / scale; nwin = len(Xs) // sl.WIN; nv = max(int(nwin * 0.1), 1); cut = (nwin - nv) * sl.WIN; Xho = Xs[cut:nwin * sl.WIN]
jv = []
for (a, b), st in zip(ch, ck["state"]):
    m = sl.JointVAE(**dict(sl.MP, hidden_dims=None)).to(sl.DEV); m.load_state_dict(st); m.eval(); jv.append(m)
ho = np.zeros_like(Xho)
for (a, b), m in zip(ch, jv):
    _, s = sl.to_windows(Xho[:, a:b]); ho[:, a:b] = sl.residual(m, Xho[:, a:b], s, b - a)
ent = {"cu": slice(0, fcu)}; ent.update({f"du{k}": slice(fcu + k * fdu, fcu + (k + 1) * fdu) for k in range(n_du)})
def calib(blocks):   # blocks: list of [n,f] held-out residual arrays sharing the same feature layout
    pool = np.concatenate(blocks, axis=0); fn = feat_norm_calibrated(pool); sc = [lift_score(b, fn) for b in blocks]
    eps = float(np.mean([ndt.select_threshold(ndt.ewma_smooth(s, alpha=BASE_ALPHA), z_values=Z_VALUES)["eps"] for s in sc]))
    allsc = np.concatenate(sc); svr, mu, sigma = simulate_and_train_svr(allsc, np.random.default_rng(42))
    return dict(fn=fn, eps=eps, svr=svr, mu=mu, sigma=sigma, thr=float(np.percentile(allsc, 99)))
C = {"cu": calib([ho[:, ent["cu"]]])}
Cdu = calib([ho[:, ent[f"du{k}"]] for k in range(n_du)])
for k in range(n_du): C[f"du{k}"] = Cdu
print(f"[spotlight {topo}] held-out rows={len(ho)} cu_eps={C['cu']['eps']:.4g} du_eps={Cdu['eps']:.4g}", flush=True)
res = {}
for st in STRESS_ORDER:
    res[st] = {}
    tg = [("cu", "srscu0", [f"srsdu{i}" for i in range(n_du)], list(range(1, n_du + 1)), f"{DIRV}/test_1cu{N}du_srscu0_{st}_rep1.csv", "srscu0")]
    tg += [(f"du{k}", reg["cu_id"], reg["du_ids"], reg["pci_ids"], f"{DIRV}/test_{d}_{st}_rep1.csv", d) for k, d in enumerate(reg["du_ids"])]
    for key, cu_id, du_ids, pci_ids, p, e in tg:
        if not os.path.isfile(p): print("  MISSING", p, flush=True); continue
        df = pd.read_csv(p); cols = df.columns.tolist()
        cu_raw = df[bd_orig.get_cu_columns(cu_id, cols)].fillna(0.0).astype(np.float32).values
        du_raw = np.stack([df[bd_orig.get_du_columns(d, pc, cols)].fillna(0.0).astype(np.float32).values for d, pc in zip(du_ids, pci_ids)], axis=1)
        lbl = df[f"{e}_stressType"].fillna(0).astype(int).values
        Xt, _, _ = sl.feats_of(cu_raw, du_raw); R = np.nan_to_num(sl.res_all(jv, scale, Xt), nan=0.0, posinf=0.0, neginf=0.0)  # NaN never flags in the native rule either
        c = C[key]; K = sl.COLD_START_K
        sc = lift_score(R[:, ent[key]], c["fn"])[K:]
        pred = (np.asarray(sc, dtype=np.float64) > c["thr"]).astype(int)
        l = (lbl[K:] != 0).astype(int)
        if "phase" in df.columns: m = df["phase"].values[K:] != "RECOVERY"; pred, l = pred[m], l[m]
        r = metrics(pred, l); r["n_rows"] = len(l); res[st][key] = r
        print(f"  {st} {key:4s}: F1={r['f1']:.3f} tp={r['tp']} fp={r['fp']} fn={r['fn']}", flush=True)
out = f"{CLEAR}/baselines/spotlight_p99_vt1234_{topo}_results.json"
json.dump(res, open(out, "w"), indent=1); print(f"ALL DONE -- saved {out}", flush=True)

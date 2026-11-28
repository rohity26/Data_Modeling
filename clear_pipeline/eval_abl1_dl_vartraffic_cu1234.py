"""Ablation 1 (no beta1, no /N_DU) -- cu1-4 downlink-only models (model_ABL1_noNorm_DLUDP).
Part 1 LOO on test_csv_cu1234du_vartraffic_CPU_MEM_NET_FLAP: CU via test_1cu{N}du_srscu0_* (generic srscu0, srsdu0..N-1, PCI 1..N),
       DU via test_srsdu{K}_* with the orig-registry DU ids. Part 2 small->big: each LOO model on cu7 and cu10 vartraffic folders.
Same NDT + SVR dynamic-alpha stack as eval_vartraffic_1cu3du_1cu4du.py; only slice_features differs (normalization removed)."""
import os, json
os.chdir("/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline")
exec(open("eval_vartraffic_1cu3du_1cu4du.py").read().split("CU_DL_TRAIN=")[0])
def make_slice_features_abl1():
    def slice_features(cu_raw, du_raw):
        cu=cu_raw.astype(np.float32).copy(); du=du_raw.astype(np.float32).copy()
        cu=cu[:,CU_FEAT_SLICE]; du=du[:,:,DU_FEAT_SLICE]
        cu=impute(cu,CU_IRATE_IDX); du=impute(du,DU_IRATE_IDX)
        tx,rx=cu[:,3:4],cu[:,4:5]; cu=np.concatenate([cu,tx-rx,tx/(rx+1e-6)],axis=1)
        dtx,drx=du[:,:,4:5],du[:,:,5:6]; du=np.concatenate([du,dtx-drx,dtx/(drx+1e-6)],axis=2)
        return cu, du
    return slice_features
TRAIN=f"{CLEAR}/CU_DL_UDP_STRESS"; CK=f"{CLEAR}/model_ABL1_noNorm_DLUDP"
TOPOS=["cu1_du2","cu0_du0du1","cu2_du3du4du5","cu3_du6du7du8du9"]
LAB={"cu1_du2":"cu1","cu0_du0du1":"cu2","cu2_du3du4du5":"cu3","cu3_du6du7du8du9":"cu4"}; NDU={"cu1_du2":1,"cu0_du0du1":2,"cu2_du3du4du5":3,"cu3_du6du7du8du9":4}
D1234=f"{DATA_DIR}/test_csv_cu1234du_vartraffic_CPU_MEM_NET_FLAP"
SC="/tmp/claude-1017/-home-cs26mtech02007-Rohit-data-modeling-2/34e95e6b-da16-4cd1-9ef3-a03b8c94f775/scratchpad/"
LINK={}
for n in (1,2,3,4):
    d=f"{SC}abl1_links/cu{n}"; os.makedirs(d,exist_ok=True)
    for st in STRESS_ORDER:
        s=f"{D1234}/test_1cu{n}du_srscu0_{st}_rep1.csv"; t=f"{d}/test_srscu0_{st}_rep1.csv"
        if os.path.lexists(t): os.remove(t)
        os.symlink(s,t)
    LINK[n]=d
T={"cu7":(f"{DATA_DIR}/test_csv_cu7du_vartraffic_CPU_MEM_NET_FLAP",7),"cu10":(f"{DATA_DIR}/test_csv_cu10du_vartraffic_CPU_MEM_NET_FLAP",10)}
sf=make_slice_features_abl1(); res={"loo_cu":{},"loo_du":{},"s2b":{}}; out=SC+"abl1_cu1234_res.json"
for held in TOPOS:
    lab=LAB[held]; ck=build_ckpt(CK,TRAIN,TOPOS,held,sf)
    print(f"{lab}-held cu_eps={ck['cu_eps']:.2f} du_eps={ck['du_eps']:.2f}",flush=True)
    n=NDU[held]
    r=eval_target(ck,bd_orig,LINK[n],"srscu0",[f"srsdu{i}" for i in range(n)],list(range(1,n+1)),n_du_score=0)
    res["loo_cu"][lab]=r["cu"]; print(" LOO CU",{s:round(v["f1"],3) for s,v in r["cu"].items()},flush=True)
    reg=bd_orig.TOPOLOGY_REGISTRY[held]
    r=eval_target(ck,bd_orig,D1234,reg["cu_id"],reg["du_ids"],reg["pci_ids"],n_du_score=len(reg["du_ids"]))
    res["loo_du"][lab]={k:v for k,v in r.items() if k!="cu"}
    for k,v in res["loo_du"][lab].items(): print(f" LOO DU {k}",{s:round(x["f1"],3) for s,x in v.items()},flush=True)
    res["s2b"][lab]={}
    for tn,(dd,nn) in T.items():
        r=eval_target(ck,bd_orig,dd,"srscu0",[f"srsdu{i}" for i in range(nn)],list(range(1,nn+1)),n_du_score=nn)
        res["s2b"][lab][tn]=r; print(f" S2B {lab}->{tn} CU",{s:round(v["f1"],3) for s,v in r["cu"].items()},flush=True)
    json.dump(res,open(out,"w"),indent=1)
print("ALL DONE",flush=True)

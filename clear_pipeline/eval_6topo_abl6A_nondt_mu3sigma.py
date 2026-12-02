"""ABLATION 6 (option A): NDT replaced by a fixed rule eps = mu + 3*sigma of the EWMA(0.05)-smoothed calibration scores (per training topology, then averaged,
same as NDT averaging). SVR dynamic alpha KEPT. Re-scoring only, full-model checkpoints.
6-topology LOO (cu1,2,3,4,7,10), full model (beta1 + /N_DU), downlink-only training (model_6TOPO_LOO_beta1norm).
Evaluates each available held-out model on its own held-out topology, varying-traffic test data, 4 stresses (CPU/MEM/NET/FLAP),
NDT + SVR dynamic alpha, same code path as eval_vartraffic_1cu3du_1cu4du.py. beta1 is re-fit per split from the 5 training topologies
(same method as retrain_loo_6topo_beta1.py::fit_betas_newreg). cu1-held is skipped while it is still training.
Usage: python3 -u eval_6topo_loo_vartraffic.py cu10 cu2 cu7 cu4 cu3"""
import os, sys, json
os.chdir("/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline")
exec(open("eval_vartraffic_1cu3du_1cu4du.py").read().split("CU_DL_TRAIN=")[0])
import datetime
K_SIGMA=3.0
def _fixed_select(cal_scores, z_values=None):
    e=np.asarray(cal_scores,dtype=np.float64); return {"z":K_SIGMA,"eps":float(e.mean()+K_SIGMA*e.std())}
ndt.select_threshold=_fixed_select
TRAIN=f"{CLEAR}/CU_6TOPO_DL"; CK=f"{CLEAR}/model_6TOPO_LOO_beta1norm"
NDUM={"cu1_du2":1,"cu0_du0du1":2,"cu2_du3du4du5":3,"cu3_du6du7du8du9":4,"cu0_7du":7,"cu0_10du":10}
LAB={"cu1_du2":"cu1","cu0_du0du1":"cu2","cu2_du3du4du5":"cu3","cu3_du6du7du8du9":"cu4","cu0_7du":"cu7","cu0_10du":"cu10"}
L2T={v:k for k,v in LAB.items()}; ALL=list(NDUM.keys())
def impute_b(arr, idx, eps=1e-6):
    arr=arr.copy()
    for t in range(1,len(arr)):
        g=arr[t,idx]<eps; arr[t,idx]=np.where(g,arr[t-1,idx],arr[t,idx])
    return arr
def fit_betas6(pairs):
    mp,mb,nd,cpu,tx,nc=[],[],[],[],[],[]
    for topo,n in pairs:
        z=dict(np.load(f"{TRAIN}/{topo}_stress3/train.npz")); c=z["cu"].astype(np.float32); m=len(c)
        mp.append(c[:,1]); mb.append(c[:,2]); nd.append(np.full(m,n,dtype=np.float32))
        ci=impute_b(c,[0,3,4]); cpu.append(ci[:,0]); tx.append(ci[:,5]); nc.append(np.full(m,n,dtype=np.float32))
    nd=np.concatenate(nd); X=np.column_stack([np.ones_like(nd),nd]); b={}
    for name,rows in [("mem_pct",mp),("mem_bytes",mb)]:
        b[name]=float(np.linalg.lstsq(X,np.concatenate(rows),rcond=None)[0][1])
    nc=np.concatenate(nc); Xj=np.column_stack([np.ones_like(nc),nc,np.concatenate(tx)])
    b["cpu"]=float(np.linalg.lstsq(Xj,np.concatenate(cpu),rcond=None)[0][1]); return b
SC="/tmp/claude-1017/-home-cs26mtech02007-Rohit-data-modeling-2/34e95e6b-da16-4cd1-9ef3-a03b8c94f775/scratchpad/"
D1234=f"{DATA_DIR}/test_csv_cu1234du_vartraffic_CPU_MEM_NET_FLAP"
LINK={n:f"{SC}abl1_links/cu{n}" for n in (1,2,3,4)}
for n in (1,2,3,4):
    os.makedirs(LINK[n],exist_ok=True)
    for st in STRESS_ORDER:
        s=f"{D1234}/test_1cu{n}du_srscu0_{st}_rep1.csv"; t=f"{LINK[n]}/test_srscu0_{st}_rep1.csv"
        if os.path.lexists(t): os.remove(t)
        os.symlink(s,t)
BIG={"cu7":(f"{DATA_DIR}/test_csv_cu7du_vartraffic_CPU_MEM_NET_FLAP",7),"cu10":(f"{DATA_DIR}/test_csv_cu10du_vartraffic_CPU_MEM_NET_FLAP",10)}
labs=sys.argv[1:]; res={"cu":{},"du":{},"beta1":{},"thr":{}}; out="eval_6topo_abl6A_nondt_mu3sigma_results.json"
if os.path.exists(out): res=json.load(open(out))
for lab in labs:
    held=L2T[lab]; n=NDUM[held]; tr=[t for t in ALL if t!=held]
    b=fit_betas6([(t,NDUM[t]) for t in tr]); res["beta1"][lab]=b
    ck=build_ckpt(CK,TRAIN,ALL,held,make_slice_features_beta1(b))
    res["thr"][lab]={"cu_eps":ck["cu_eps"],"du_eps":ck["du_eps"]}
    print(f"{lab}-held beta1={ {k:round(v,6) for k,v in b.items()} } cu_eps={ck['cu_eps']:.2f} du_eps={ck['du_eps']:.2f}",flush=True)
    if lab in BIG:
        dd,nn=BIG[lab]
        r=eval_target(ck,bd_orig,dd,"srscu0",[f"srsdu{i}" for i in range(nn)],list(range(1,nn+1)),n_du_score=nn)
        res["cu"][lab]=r["cu"]; res["du"][lab]={k:v for k,v in r.items() if k!="cu"}
    else:
        r=eval_target(ck,bd_orig,LINK[n],"srscu0",[f"srsdu{i}" for i in range(n)],list(range(1,n+1)),n_du_score=0)
        res["cu"][lab]=r["cu"]
        reg=bd_orig.TOPOLOGY_REGISTRY[held]
        r=eval_target(ck,bd_orig,D1234,reg["cu_id"],reg["du_ids"],reg["pci_ids"],n_du_score=len(reg["du_ids"]))
        res["du"][lab]={k:v for k,v in r.items() if k!="cu"}
    print(" CU",{s:round(v["f1"],3) for s,v in res["cu"][lab].items()},flush=True)
    for k,v in res["du"][lab].items(): print(f" {k}",{s:round(x["f1"],3) for s,x in v.items()},flush=True)
    json.dump(res,open(out,"w"),indent=1)
print("ALL DONE",flush=True)

"""Build train.npz for the NEW-registry topologies (cu1_du2, cu3_du6du7du8du9, cu0_7du, cu0_10du = "cu1,4,7,10")
from the uplink+downlink (bidirectional) 50h normal CSVs. Same feature layout as build_dataset_1_4_7_10.py (CU 7 raw cols,
DU 7 cadvisor + 30 PCI) EXCEPT net_tx / net_rx for CU and DU are the SUM over both interfaces (eth0 + eth2), exactly as
build_train_4cu_bidir.py did for cu1,2,3,4.
Sources: cu1_du2 & cu3_du6du7du8du9 <- train_normal_4cu_fh_bidir_50h.csv; cu0_7du <- train_normal_1cu7du_fh_bidir_50h.csv;
cu0_10du <- train_normal_1cu10du_fh_bidir_50h.csv.  Output: CU_1_4_7_10_BIDIR_STRESS/<topo>_stress3/train.npz (new dir)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import build_dataset_1_4_7_10 as bd
OUT = "CU_1_4_7_10_BIDIR_STRESS"
SRC = {"cu1_du2": "data_input/train_normal_4cu_fh_bidir_50h.csv",
       "cu3_du6du7du8du9": "data_input/train_normal_4cu_fh_bidir_50h.csv",
       "cu0_7du": "data_input/train_normal_1cu7du_fh_bidir_50h.csv",
       "cu0_10du": "data_input/train_normal_1cu10du_fh_bidir_50h.csv"}

def eth2(hdr, ent, d):
    m = [c for c in hdr if f'name="{ent}"' in c and 'instance="cadvisor:8080"' in c and f"container_network_{d}_bytes_total" in c and 'interface="eth2"' in c]
    assert len(m) == 1, (ent, d, m); return m[0]

for csv in sorted(set(SRC.values())):
    topos = [t for t, c in SRC.items() if c == csv]
    hdr = pd.read_csv(csv, nrows=0).columns.tolist()
    plan = {}
    for topo in topos:
        cfg = bd.TOPOLOGY_REGISTRY[topo]; cu = cfg["cu_id"]
        cu_cols = bd.get_cu_columns(cu, hdr)
        cu_cols[5] = bd._find_cadvisor_col(cu, hdr, "container_network_transmit_bytes_total", 'interface="eth0"', None)
        cu_cols[6] = bd._find_cadvisor_col(cu, hdr, "container_network_receive_bytes_total", 'interface="eth0"', None)
        cu_x = (eth2(hdr, cu, "transmit"), eth2(hdr, cu, "receive"))
        dus = [(bd.get_du_columns(d, p, hdr), (eth2(hdr, d, "transmit"), eth2(hdr, d, "receive")))
               for d, p in zip(cfg["du_ids"], cfg["pci_ids"])]
        plan[topo] = (cu_cols, cu_x, dus)
    need = sorted({c for cc, cx, dus in plan.values() for c in cc + list(cx) + [c for cols, x in dus for c in cols + list(x)]})
    print(f"{csv}: reading {len(need)} columns ...", flush=True)
    df = pd.read_csv(csv, usecols=need).fillna(0.0); print("rows", len(df), flush=True)
    for topo, (cu_cols, cu_x, dus) in plan.items():
        cu = df[cu_cols].astype(np.float32).values.copy()
        cu[:, 5] += df[cu_x[0]].astype(np.float32).values; cu[:, 6] += df[cu_x[1]].astype(np.float32).values
        du_list = []
        for cols, x in dus:
            a = df[cols].astype(np.float32).values.copy()
            a[:, 5] += df[x[0]].astype(np.float32).values; a[:, 6] += df[x[1]].astype(np.float32).values
            du_list.append(a)
        du = np.stack(du_list, axis=1); bid = np.zeros(len(cu), dtype=np.int64)
        d = f"{OUT}/{topo}_stress3"; os.makedirs(d, exist_ok=True)
        np.savez(f"{d}/train.npz", cu=cu, du=du, block_id=bid)
        print(f"{topo}: cu{cu.shape} du{du.shape}  CU tx mean={cu[:,5].mean():.0f} rx mean={cu[:,6].mean():.0f}  DU0 tx mean={du[:,0,5].mean():.0f}", flush=True)
    del df

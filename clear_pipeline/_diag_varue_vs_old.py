"""Diagnostic: compare raw feature distributions between the NEW varying-UE
test CSVs (test_csv_varue_1cu{1,2,3,4}du_11gb) and the EXISTING/original
norestart test CSVs (test_csv_4cu_norestart_11gb) for the same 4 topologies,
CU-level, all 3 stress types. Read-only, prints a comparison table.
"""
import sys
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline")
import numpy as np
import pandas as pd
import build_dataset as bd_orig

DATA_DIR = "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline/data_input"
OLD_DIR = f"{DATA_DIR}/test_csv_4cu_norestart_11gb"
NEW_DIR_PER_TOPO = {
    "cu1_du2":          f"{DATA_DIR}/test_csv_varue_1cu1du_11gb",
    "cu0_du0du1":       f"{DATA_DIR}/test_csv_varue_1cu2du_11gb",
    "cu2_du3du4du5":    f"{DATA_DIR}/test_csv_varue_1cu3du_11gb",
    "cu3_du6du7du8du9": f"{DATA_DIR}/test_csv_varue_1cu4du_11gb",
}
NDU = {"cu1_du2": 1, "cu0_du0du1": 2, "cu2_du3du4du5": 3, "cu3_du6du7du8du9": 4}
STRESS_ORDER = ["CPU", "MEM", "NET"]


def cu_stats(csv_dir, cu_id, du_ids, pci_ids, stress):
    df = pd.read_csv(f"{csv_dir}/test_{cu_id}_{stress}_rep1.csv")
    cols = df.columns.tolist()
    cu_cols = bd_orig.get_cu_columns(cu_id, cols)
    cu_raw = df[cu_cols].fillna(0.0).astype(np.float64).values
    lbl = df[f"{cu_id}_stressType"].fillna(0).astype(int).values
    names = ["cpu%", "mem_pct%", "mem_bytes", "fs_reads", "fs_writes", "net_tx", "net_rx"]
    out = {"n_rows": len(df), "n_cols": len(cols), "pos_rate": float((lbl != 0).mean())}
    for i, name in enumerate(names):
        v = cu_raw[:, i]
        out[name] = (float(v.min()), float(v.mean()), float(v.max()))
    return out


for topo in ["cu1_du2", "cu0_du0du1", "cu2_du3du4du5", "cu3_du6du7du8du9"]:
    n = NDU[topo]
    new_cu_id, new_du_ids, new_pci = "srscu0", [f"srsdu{i}" for i in range(n)], list(range(1, n + 1))
    old_cfg = bd_orig.TOPOLOGY_REGISTRY[topo]
    old_cu_id, old_du_ids, old_pci = old_cfg["cu_id"], old_cfg["du_ids"], old_cfg["pci_ids"]

    print(f"\n{'='*100}\n{topo}  (N_DU={n})\n{'='*100}")
    for stress in STRESS_ORDER:
        old_s = cu_stats(OLD_DIR, old_cu_id, old_du_ids, old_pci, stress)
        new_s = cu_stats(NEW_DIR_PER_TOPO[topo], new_cu_id, new_du_ids, new_pci, stress)
        print(f"\n  -- {stress} --")
        print(f"    rows: old={old_s['n_rows']}  new={new_s['n_rows']}   "
              f"cols: old={old_s['n_cols']}  new={new_s['n_cols']}   "
              f"pos_rate: old={old_s['pos_rate']:.3f}  new={new_s['pos_rate']:.3f}")
        for name in ["cpu%", "mem_pct%", "mem_bytes", "fs_reads", "fs_writes", "net_tx", "net_rx"]:
            o = old_s[name]; nn = new_s[name]
            pct_change = (nn[1] - o[1]) / (abs(o[1]) + 1e-9) * 100
            print(f"    {name:10s}  old[min/mean/max]={o[0]:.3g}/{o[1]:.3g}/{o[2]:.3g}   "
                  f"new[min/mean/max]={nn[0]:.3g}/{nn[1]:.3g}/{nn[2]:.3g}   mean_delta={pct_change:+.1f}%")

print("\nDONE")

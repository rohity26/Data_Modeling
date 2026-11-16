"""Export raw CU metric time series (restart vs no-restart) for cu7 and
cu10 (new registry), for a comparison metrics-plot artifact. Pure CSV column
reads, no model/scoring. Concatenates each collection's CPU->MEM->NET files
back to back (own-file order), so the two collections are NOT time-aligned
row-for-row (different lengths/restart overhead) -- this is a raw-character
comparison, not a paired time series. Read-only.
Writes restart_vs_norestart_cu_metrics.json.
"""
import sys, json
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline")
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/src")

import numpy as np
import pandas as pd

import build_dataset_1_4_7_10 as bd_new

CLEAR = "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline"
DATA_DIR = f"{CLEAR}/data_input"
OUT_JSON = f"{CLEAR}/restart_vs_norestart_cu_metrics.json"

STRESS_ORDER = ["CPU", "MEM", "NET"]
METRICS_ORDER = ["cpu", "mem_pct", "mem_bytes", "net_tx", "net_rx"]
CU_ID = "srscu0"

TOPOS = {
    "cu0_7du": {
        "ndu": 7,
        "restart": f"{DATA_DIR}/test_csv_1cu7du_11gb_all",
        "norestart": f"{DATA_DIR}/test_csv_1cu7du_norestart_11gb",
    },
    "cu0_10du": {
        "ndu": 10,
        "restart": f"{DATA_DIR}/test_csv_1cu10du_11gb_all",
        "norestart": f"{DATA_DIR}/test_csv_1cu10du_norestart_11gb",
    },
}


def load_collection(csv_dir):
    """Concatenate CPU->MEM->NET files; return per-metric arrays + phase + file boundaries."""
    series = {m: [] for m in METRICS_ORDER}
    phase_all = []
    boundaries = [0]
    for stress in STRESS_ORDER:
        df = pd.read_csv(f"{csv_dir}/test_{CU_ID}_{stress}_rep1.csv")
        cols = df.columns.tolist()
        cu_cols = bd_new.get_cu_columns(CU_ID, cols)  # [cpu, mem_pct, mem_bytes, fs_reads, fs_writes, net_tx, net_rx]
        idx_map = {"cpu": 0, "mem_pct": 1, "mem_bytes": 2, "net_tx": 5, "net_rx": 6}
        for m in METRICS_ORDER:
            col = cu_cols[idx_map[m]]
            vals = df[col].fillna(0.0).astype(float).values
            series[m].append(vals)
        phase_all.append(df["phase"].values)
        boundaries.append(boundaries[-1] + len(df))
    out = {m: np.concatenate(series[m]).tolist() for m in METRICS_ORDER}
    out["phase"] = np.concatenate(phase_all).tolist()
    out["boundaries"] = boundaries  # [0, len(CPU), len(CPU)+len(MEM), len(CPU)+len(MEM)+len(NET)]
    return out


result = {"topos": {}}
for topo, cfg in TOPOS.items():
    print(f"{topo} (N_DU={cfg['ndu']})")
    restart = load_collection(cfg["restart"])
    norestart = load_collection(cfg["norestart"])
    result["topos"][topo] = {"ndu": cfg["ndu"], "restart": restart, "norestart": norestart}
    for m in METRICS_ORDER:
        r = np.array(restart[m]); n = np.array(norestart[m])
        print(f"  {m}: restart n={len(r)} mean={r.mean():.4g}  |  norestart n={len(n)} mean={n.mean():.4g}")

with open(OUT_JSON, "w") as f:
    json.dump(result, f)
print(f"saved -> {OUT_JSON}")

"""Export RAW CU metric time series (no model, no scoring) for every CU
topology in both registries, all 3 stress-type files each, from the
combined-CSV "norestart" collection -- for the new "CU metric plots"
dashboard section. Full resolution (no downsampling), full test duration.

Metrics: cpu, mem_pct, mem_bytes, net_tx+net_rx (one combined chart),
net_diff (tx-rx), net_ratio (tx/rx) -- 7 raw signals, 6 chart groups.
Read-only. Writes cu_rawmetrics_norestart.json ({"rows": [...]}).
"""
import sys, json
sys.path.insert(0, "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline")

import numpy as np
import pandas as pd

import build_dataset as bd_orig
import build_dataset_1_4_7_10 as bd_new

CLEAR = "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline"
DATA_DIR = f"{CLEAR}/data_input"
OUT_JSON = f"{CLEAR}/cu_rawmetrics_norestart.json"

STYPE_NUM = {"CPU": 1, "MEM": 2, "NET": 3}
STRESS_ORDER = ["CPU", "MEM", "NET"]

REGISTRIES = [
    {
        "key": "orig", "bd": bd_orig,
        "topos": ["cu1_du2", "cu0_du0du1", "cu2_du3du4du5", "cu3_du6du7du8du9"],
        "ndu": {"cu1_du2": 1, "cu0_du0du1": 2, "cu2_du3du4du5": 3, "cu3_du6du7du8du9": 4},
        "csv_mode": "shared", "csv_dir": f"{DATA_DIR}/test_csv_4cu_norestart_11gb",
    },
    {
        "key": "new", "bd": bd_new,
        "topos": ["cu1_du2", "cu3_du6du7du8du9", "cu0_7du", "cu0_10du"],
        "ndu": {"cu1_du2": 1, "cu3_du6du7du8du9": 4, "cu0_7du": 7, "cu0_10du": 10},
        "csv_mode": "per_topo_generic",
        "csv_dir_per_topo": {
            "cu1_du2": f"{DATA_DIR}/test_csv_1cu1du_norestart_11gb",
            "cu3_du6du7du8du9": f"{DATA_DIR}/test_csv_1cu4du_norestart_11gb",
            "cu0_7du": f"{DATA_DIR}/test_csv_1cu7du_norestart_11gb",
            "cu0_10du": f"{DATA_DIR}/test_csv_1cu10du_norestart_11gb",
        },
    },
]


def target_csv_cfg(reg, topo):
    if reg["csv_mode"] == "shared":
        cfg = reg["bd"].TOPOLOGY_REGISTRY[topo]
        return cfg["cu_id"], reg["csv_dir"]
    return "srscu0", reg["csv_dir_per_topo"][topo]


rows = []
for reg in REGISTRIES:
    for topo in reg["topos"]:
        cu_id, csv_dir = target_csv_cfg(reg, topo)
        for stress in STRESS_ORDER:
            path = f"{csv_dir}/test_{cu_id}_{stress}_rep1.csv"
            df = pd.read_csv(path)
            cols = df.columns.tolist()
            cu_cols = reg["bd"].get_cu_columns(cu_id, cols)
            cu_raw = df[cu_cols].fillna(0.0).astype(np.float64).values
            lbl = df[f"{cu_id}_stressType"].fillna(0).astype(int).values
            label = (lbl == STYPE_NUM[stress]).astype(int)

            cpu = cu_raw[:, 0]; mem_pct = cu_raw[:, 1]; mem_bytes = cu_raw[:, 2]
            net_tx = cu_raw[:, 5]; net_rx = cu_raw[:, 6]
            net_diff = net_tx - net_rx
            net_ratio = net_tx / (net_rx + 1e-6)

            rows.append({
                "registry": reg["key"], "topo": topo, "ndu": reg["ndu"][topo], "stress": stress,
                "n": len(cpu), "label": label.tolist(),
                "cpu": cpu.tolist(), "mem_pct": mem_pct.tolist(), "mem_bytes": mem_bytes.tolist(),
                "net_tx": net_tx.tolist(), "net_rx": net_rx.tolist(),
                "net_diff": net_diff.tolist(), "net_ratio": net_ratio.tolist(),
            })
            print(f"{reg['key']} {topo} {stress}: n={len(cpu)}")

with open(OUT_JSON, "w") as f:
    json.dump({"rows": rows}, f)
print(f"\nsaved -> {OUT_JSON}")
print("DONE")

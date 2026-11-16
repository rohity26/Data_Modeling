"""Raw metric VALUE comparison (not model F1) between the 1-UE/DU collection
and the varying-UE collection, for the 5 named cadvisor metrics -- cpu,
mem_pct, mem_bytes, net_tx, net_rx -- CU and every DU, all 4 original-
registry topologies.

For each entity x metric: "normal" = mean raw value pooled across all 3
stress-type test files' phase=="NORMAL" rows (same self-cal pooling
convention used elsewhere); "stress" = mean raw value on that metric's own
corresponding stress-type file's stress-labeled rows only (cpu->CPU-test,
mem_pct/mem_bytes->MEM-test, net_tx/net_rx->NET-test). No model, no
scoring -- literal CSV column means. Read-only.
"""
import json
import numpy as np
import pandas as pd

import build_dataset as bd_orig

CLEAR = "/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline"
ROOT = "/home/cs26mtech02007/Rohit_data_modeling-2"
DATA_DIR = f"{CLEAR}/data_input"
OUT_JSON = f"{CLEAR}/compute_rawvalue_comparison_results.json"

STYPE_NUM = {"CPU": 1, "MEM": 2, "NET": 3}
STRESS_ORDER = ["CPU", "MEM", "NET"]
METRIC_STRESS = {"cpu": "CPU", "mem_pct": "MEM", "mem_bytes": "MEM", "net_tx": "NET", "net_rx": "NET"}
METRICS_ORDER = ["cpu", "mem_pct", "mem_bytes", "net_tx", "net_rx"]
CADVISOR_IDX = {"cpu": 0, "mem_pct": 1, "mem_bytes": 2, "net_tx": 5, "net_rx": 6}

ALL_TOPOS = ["cu1_du2", "cu0_du0du1", "cu2_du3du4du5", "cu3_du6du7du8du9"]
NDU = {"cu1_du2": 1, "cu0_du0du1": 2, "cu2_du3du4du5": 3, "cu3_du6du7du8du9": 4}

CSV_1UE_DIR = f"{DATA_DIR}/test_csv_4cu_norestart_11gb"
CSV_VARUE_DIR_PER_TOPO = {
    "cu1_du2":          f"{DATA_DIR}/test_csv_gnuradio_1cu1du_11gb",
    "cu0_du0du1":       f"{DATA_DIR}/test_csv_gnuradio_1cu2du_11gb",
    "cu2_du3du4du5":    f"{DATA_DIR}/test_csv_gnuradio_1cu3du_11gb",
    "cu3_du6du7du8du9": f"{DATA_DIR}/test_csv_gnuradio_1cu4du_11gb",
}
MAP_FILE_PER_TOPO = {
    "cu1_du2":          f"{ROOT}/ue_du_map_varue1du.json",
    "cu0_du0du1":       f"{ROOT}/ue_du_map_varue2du.json",
    "cu2_du3du4du5":    f"{ROOT}/ue_du_map_varue3du.json",
    "cu3_du6du7du8du9": f"{ROOT}/ue_du_map_varue4du.json",
}


def load_du_pci_map(topo):
    with open(MAP_FILE_PER_TOPO[topo]) as f:
        m = json.load(f)
    du_pcis = {}
    for ue, info in m.items():
        du_pcis.setdefault(info["du"], []).append(info["pci"])
    for d in du_pcis:
        du_pcis[d] = sorted(du_pcis[d])
    du_ids = sorted(du_pcis.keys(), key=lambda d: int(d.replace("srsdu", "")))
    shares = {d: len(du_pcis[d]) for d in du_ids}
    return du_ids, du_pcis, shares


def entity_metric_stats(csv_dir, cu_id_file, du_id_file, pci_ref, cols_getter, suffix=""):
    """Returns {metric: {"normal": mean, "stress": mean}} for ONE entity (CU or one DU),
    reading test_{entity_file}_{stress}_rep1.csv for each of the 3 stress types."""
    normal_pool = {m: [] for m in METRICS_ORDER}
    stress_vals = {m: None for m in METRICS_ORDER}
    for stress in STRESS_ORDER:
        path = f"{csv_dir}/test_{cu_id_file if du_id_file is None else du_id_file}_{stress}_rep1.csv"
        df = pd.read_csv(path)
        cols = df.columns.tolist()
        raw_cols = cols_getter(cols)
        label_col = f"{(du_id_file if du_id_file is not None else cu_id_file)}_stressType"
        lbl = df[label_col].fillna(0).astype(int).values
        phase = df["phase"].values
        normal_mask = (phase == "NORMAL")
        for metric in METRICS_ORDER:
            col = raw_cols[CADVISOR_IDX[metric]]
            vals = df[col].fillna(0.0).astype(float).values
            normal_pool[metric].append(vals[normal_mask])
            if METRIC_STRESS[metric] == stress:
                stress_mask = (lbl == STYPE_NUM[stress])
                stress_vals[metric] = float(vals[stress_mask].mean()) if stress_mask.any() else None
    out = {}
    for metric in METRICS_ORDER:
        npool = np.concatenate(normal_pool[metric]) if normal_pool[metric] else np.array([])
        out[metric] = {"normal": float(npool.mean()) if len(npool) else None, "stress": stress_vals[metric]}
    return out


results = {"topos": ALL_TOPOS, "ndu": NDU, "metrics": METRICS_ORDER,
           "cu": {"1ue": {}, "varue": {}}, "du_per_du": {"1ue": {}, "varue": {}}, "shares": {}}

for topo in ALL_TOPOS:
    print(f"\n{'='*90}\n{topo}\n{'='*90}")
    # ---- 1 UE/DU (baseline) ----
    topo_cfg = bd_orig.TOPOLOGY_REGISTRY[topo]
    cu_id, du_ids_1ue, pci_ids_1ue = topo_cfg["cu_id"], topo_cfg["du_ids"], topo_cfg["pci_ids"]

    cu_stats_1ue = entity_metric_stats(
        CSV_1UE_DIR, cu_id, None, None,
        lambda cols: bd_orig.get_cu_columns(cu_id, cols))
    results["cu"]["1ue"][topo] = cu_stats_1ue
    print("  1UE  CU:", {m: (round(v["normal"], 4) if v["normal"] is not None else None,
                              round(v["stress"], 4) if v["stress"] is not None else None) for m, v in cu_stats_1ue.items()})

    results["du_per_du"]["1ue"].setdefault(topo, {})
    for du_id, pci in zip(du_ids_1ue, pci_ids_1ue):
        du_stats = entity_metric_stats(
            CSV_1UE_DIR, cu_id, du_id, pci,
            lambda cols, du_id=du_id, pci=pci: bd_orig.get_du_columns(du_id, pci, cols))
        results["du_per_du"]["1ue"][topo][du_id] = du_stats
        print(f"  1UE  {du_id}:", {m: (round(v["normal"], 4) if v["normal"] is not None else None,
                                         round(v["stress"], 4) if v["stress"] is not None else None) for m, v in du_stats.items()})

    # ---- Varying UE ----
    du_ids_var, du_pcis_var, shares = load_du_pci_map(topo)
    results["shares"][topo] = shares
    var_dir = CSV_VARUE_DIR_PER_TOPO[topo]
    cu_id_var = "srscu0"

    cu_stats_var = entity_metric_stats(
        var_dir, cu_id_var, None, None,
        lambda cols: bd_orig.get_cu_columns(cu_id_var, cols))
    results["cu"]["varue"][topo] = cu_stats_var
    print("  VAR  CU:", {m: (round(v["normal"], 4) if v["normal"] is not None else None,
                              round(v["stress"], 4) if v["stress"] is not None else None) for m, v in cu_stats_var.items()})

    results["du_per_du"]["varue"].setdefault(topo, {})
    for du_id in du_ids_var:
        ref_pci = du_pcis_var[du_id][0]
        du_stats = entity_metric_stats(
            var_dir, cu_id_var, du_id, ref_pci,
            lambda cols, du_id=du_id, ref_pci=ref_pci: bd_orig.get_du_columns(du_id, ref_pci, cols))
        results["du_per_du"]["varue"][topo][du_id] = du_stats
        print(f"  VAR  {du_id}(share={shares[du_id]}):", {m: (round(v["normal"], 4) if v["normal"] is not None else None,
                                                                round(v["stress"], 4) if v["stress"] is not None else None) for m, v in du_stats.items()})

with open(OUT_JSON, "w") as f:
    json.dump(results, f, indent=1)
print(f"\nsaved -> {OUT_JSON}")
print("DONE")

"""Re-fit per-cell correction slopes for the 22 DU radio-layer fields,
this time restricting both the OLD (1-cell baseline) and NEW (summed over
real cell count) time-averages to phase=="NORMAL" rows only -- removes the
stress-period mixing that made the 6 traffic-rate fields look noisy/
sign-flipping in the first (whole-file) fit. Same sum-across-PCIs step as
before; only the time-averaging window changes. Raw CSV values only, never
the model's scores. Read-only diagnostic.
"""
import sys, json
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
MAP_FILE_PER_TOPO = {
    "cu1_du2":          "/home/cs26mtech02007/Rohit_data_modeling-2/ue_du_map_varue1du.json",
    "cu0_du0du1":       "/home/cs26mtech02007/Rohit_data_modeling-2/ue_du_map_varue2du.json",
    "cu2_du3du4du5":    "/home/cs26mtech02007/Rohit_data_modeling-2/ue_du_map_varue3du.json",
    "cu3_du6du7du8du9": "/home/cs26mtech02007/Rohit_data_modeling-2/ue_du_map_varue4du.json",
}
ALL_TOPOS = ["cu1_du2", "cu0_du0du1", "cu2_du3du4du5", "cu3_du6du7du8du9"]
USED_PCI_POS = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 19, 20, 21, 22, 23, 24, 25, 26, 28]
NOISY_FIELDS = {"RNTI-4601_bsr", "RNTI-4601_dl_brate", "RNTI-4601_dl_bs",
                "RNTI-4601_dl_nof_ok", "RNTI-4601_ul_brate", "RNTI-4601_ul_nof_ok"}


def load_du_map(topo):
    with open(MAP_FILE_PER_TOPO[topo]) as f:
        m = json.load(f)
    du_pcis = {}
    for ue, info in m.items():
        du_pcis.setdefault(info["du"], []).append(info["pci"])
    for d in du_pcis:
        du_pcis[d] = sorted(du_pcis[d])
    du_ids = sorted(du_pcis.keys(), key=lambda d: int(d.replace("srsdu", "")))
    return du_ids, du_pcis


def field_names_for_pci(pci, cols):
    ref_cols = sorted([c for c in cols if c.startswith(f"PCI-{pci}_")])
    return [c[len(f"PCI-{pci}_"):] for c in ref_cols], ref_cols


def old_du_mean_normal(topo, du_idx, stress="CPU"):
    cfg = bd_orig.TOPOLOGY_REGISTRY[topo]
    old_du_id = cfg["du_ids"][du_idx]
    old_pci = cfg["pci_ids"][du_idx]
    df = pd.read_csv(f"{OLD_DIR}/test_{old_du_id}_{stress}_rep1.csv")
    df = df[df["phase"] == "NORMAL"]
    cols = df.columns.tolist()
    suffixes, ref_cols = field_names_for_pci(old_pci, cols)
    vals = df[ref_cols].astype(np.float64).values.mean(axis=0)
    return dict(zip(suffixes, vals)), len(df)


def new_du_mean_normal(topo, du_id, pci_list, stress="CPU"):
    csv_dir = NEW_DIR_PER_TOPO[topo]
    df = pd.read_csv(f"{csv_dir}/test_{du_id}_{stress}_rep1.csv")
    df = df[df["phase"] == "NORMAL"]
    cols = df.columns.tolist()
    suffixes, _ = field_names_for_pci(pci_list[0], cols)
    acc = np.zeros((len(df), len(suffixes)))
    for p in pci_list:
        p_cols = [f"PCI-{p}_{suf}" for suf in suffixes]
        acc += df[p_cols].astype(np.float64).values
    means = acc.mean(axis=0)
    return dict(zip(suffixes, means)), len(df)


rows = []
for topo in ALL_TOPOS:
    new_du_ids, du_pcis = load_du_map(topo)
    for j, new_du_id in enumerate(new_du_ids):
        pci_list = du_pcis[new_du_id]
        share = len(pci_list)
        old_vals, n_old = old_du_mean_normal(topo, j)
        new_vals, n_new = new_du_mean_normal(topo, new_du_id, pci_list)
        rows.append({"topo": topo, "du_idx": j, "new_du_id": new_du_id, "share": share,
                      "old": old_vals, "new": new_vals, "n_old": n_old, "n_new": n_new})
        print(f"{topo:20s} du_idx={j} ({new_du_id}) share={share}  n_old_normal={n_old} n_new_normal={n_new}")

field_names = sorted(rows[0]["old"].keys())
print(f"\nRe-fit (NORMAL-phase only) for the 6 previously-noisy fields:\n")

slopes = {}
for pos in USED_PCI_POS:
    fname = field_names[pos]
    if fname not in NOISY_FIELDS:
        continue
    extras = np.array([r["share"] - 1 for r in rows], dtype=float)
    deltas = np.array([r["new"][fname] - r["old"][fname] for r in rows], dtype=float)
    mask_nonzero = extras > 0
    per_point_slopes = deltas[mask_nonzero] / extras[mask_nonzero]
    X = np.column_stack([np.ones(mask_nonzero.sum()), extras[mask_nonzero]])
    beta, *_ = np.linalg.lstsq(X, deltas[mask_nonzero], rcond=None)
    slope = beta[1]
    slopes[fname] = float(slope)
    cv = float(np.std(per_point_slopes) / (np.mean(per_point_slopes) + 1e-9))
    sign_consistent = bool(np.all(per_point_slopes > 0) or np.all(per_point_slopes < 0))
    print(f"{fname:20s} slope={slope:14.4f}  CV={cv:+.2f}  sign_consistent={sign_consistent}")
    per_du = [(r["topo"][:8], r["du_idx"], r["share"], (r["new"][fname]-r["old"][fname])/(r["share"]-1) if r["share"]>1 else None) for r in rows]
    print("   per-point:", "  ".join(f"{t}/du{d}(s{s})={'%.3g'%v if v is not None else 'anchor'}" for t,d,s,v in per_du))

with open("/home/cs26mtech02007/Rohit_data_modeling-2/clear_pipeline/du_radio_slopes_normal_only.json", "w") as f:
    json.dump(slopes, f, indent=1)
print("\nsaved -> du_radio_slopes_normal_only.json")
print("DONE")

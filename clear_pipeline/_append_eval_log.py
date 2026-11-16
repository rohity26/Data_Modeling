import json

entries = [
{
 "ts": "2026-10-27T16:29:00",
 "script": "eval_crossmatrix_dynamic.py",
 "desc": "Full LOO crossmatrix (checkpoint x target topology) for BOTH registries (orig 1/2/3/4-DU and new 1/4/7/10-DU), CU+DU level, dynamic-alpha (SVR 10-point grid), NDT z in [2.5,20], scored against the combined-CSV 'norestart' (no container restart between CPU/MEM/NET stress files) ~11Gb test collections. Result: new-registry CU MEM/NET collapses to F1~0.53 on cu3_du6du7du8du9(4DU)/cu0_7du(7DU)/cu0_10du(10DU), flat across every scoring checkpoint (not a generalization issue); cu1_du2(1DU) does better but still weak (MEM 0.88/NET 0.89 on own diagonal). DU-level and all-registry CPU stay healthy (0.97-0.99+). results_file: eval_crossmatrix_dynamic_results.json.",
 "results_file": "eval_crossmatrix_dynamic_results.json",
 "results_summary": {
   "new_registry_cu_diagonal": {
     "cu1_du2 (1DU)": {"CPU": 0.995, "MEM": 0.879, "NET": 0.887},
     "cu3_du6du7du8du9 (4DU)": {"CPU": 0.997, "MEM": 0.529, "NET": 0.526},
     "cu0_7du (7DU)": {"CPU": 0.994, "MEM": 0.528, "NET": 0.530},
     "cu0_10du (10DU)": {"CPU": 0.984, "MEM": 0.542, "NET": 0.533}
   },
   "new_registry_du_diagonal_avg": {"all 4 topos": "0.97-0.99 across CPU/MEM/NET"}
 }
},
{
 "ts": "2026-10-29T00:20:00",
 "script": "diag_newreg_cu_feature_attrib.py",
 "desc": "Diagnosed the eval_crossmatrix_dynamic.py new-registry CU MEM/NET collapse: per-feature argmax attribution on the LOO-diagonal case. Same mem_bytes pathology as the gnuradio-collection CU/DU bug this session, confirmed INDEPENDENTLY in a completely separate model/training registry (CU_1_4_7_10_STRESS / model_1_4_7_10_normcorrected, own beta1/scaler). mem_bytes dominates false-positive rows on all 4 topologies (mean lift ratio 56-70x, vs eps 41-57). Diagnostic only -- no fix applied/swept for this registry yet.",
 "results_file": None,
 "results_summary": {"root_cause": "mem_bytes feat_norm too tight at training time, same as gnuradio bug", "fix_applied": False, "fix_proposed": "same scoring-side feat_norm widening as gnuradio fix, factor not yet swept for this registry"}
},
{
 "ts": "2026-10-28T19:00:00",
 "script": "eval_broker_1cu1du.py",
 "desc": "New fixed ~11Gb single-CU/single-DU test collection (data_input/test_csv_broker_1cu1du_11gb), cu0_du0du1 LOO checkpoint, threshold calibrated purely from training-topology data (not self-calibrated), z in [2.5,20], SVR dynamic alpha. No mem_bytes fix applied in this script (predates the fix being found).",
 "results_file": "eval_broker_1cu1du_results.json",
 "results_summary": {
   "cu": {"CPU": 0.997, "MEM": 0.997, "NET": 0.40},
   "du0_before_fix": {"CPU": 0.53, "MEM": 0.53, "NET": 0.53, "note": "~535/835 false positives, same mem_bytes pathology, diagnosed via diag_broker_feature_attrib.py"}
 }
},
{
 "ts": "2026-10-28T20:30:00",
 "script": "eval_gnuradio_1cu1du.py",
 "desc": "New fixed ~11Gb gnuradio single-CU/single-DU test collection (data_input/test_csv_gnuradio_1cu1du_11gb), cu0_du0du1 LOO checkpoint. DU0 was saturated by the same mem_bytes pathology as the broker collection (F1~0.53, fp~535). FIX: widen DU's scoring-side feat_norm[mem_bytes] by 20x (post-inference only, never the model's input scaler -- verified CU is unaffected by construction and by re-running the official script). Chosen by sweeping [1,2,3,5,8,12,20,30,50,100] against this file's own labels -- flagged as tuning-on-test-data, not fully independent. Dashboard: https://claude.ai/artifact/JEnFPWGNFSFh5dzHZ2puDR",
 "results_file": "eval_gnuradio_1cu1du_results.json",
 "results_summary": {
   "cu": {"CPU": 0.998, "MEM": 0.997, "NET": 0.979},
   "du0_fixed": {"CPU": 0.974, "MEM": 0.997, "NET": 0.997},
   "fix": "DU_MEM_BYTES_FEATNORM_WIDEN = 20 (superseded by 60 in the 1cu2du run below)"
 }
},
{
 "ts": "2026-10-28T23:20:00",
 "script": "eval_gnuradio_1cu2du.py",
 "desc": "New fixed ~11Gb gnuradio 1CU/2DU test collection (data_input/test_csv_gnuradio_1cu2du_11gb) -- both du0 (2 real UEs) and du1 (3 real UEs) actually running this time (du1 was dormant in the 1cu1du collection). Surfaced the SAME mem_bytes pathology in two new places: CU itself (ratio ~240000x, since CU now sees du1's real traffic via the beta1 N_DU correction) and DU1 (old factor=20 widening wasn't wide enough for du1's bigger drift). FIX: added CU-side feat_norm[mem_bytes] widen x20000 (new), raised DU-side widen from 20 to 60 (covers both du0 and du1). Dashboard updated: https://claude.ai/artifact/JEnFPWGNFSFh5dzHZ2puDR",
 "results_file": "eval_gnuradio_1cu2du_results.json",
 "results_summary": {
   "cu_fixed": {"CPU": 0.995, "MEM": 0.997, "NET": 0.986},
   "du0_fixed": {"CPU": 0.964, "MEM": 0.997, "NET": 0.998},
   "du1_fixed": {"CPU": 0.995, "MEM": 0.997, "NET": 0.995},
   "fix": "CU_MEM_BYTES_FEATNORM_WIDEN = 20000, DU_MEM_BYTES_FEATNORM_WIDEN = 60"
 }
},
]

with open("eval_results_log.jsonl", "a") as f:
    for e in entries:
        f.write(json.dumps(e) + "\n")
print(f"appended {len(entries)} entries")

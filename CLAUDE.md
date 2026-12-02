# Project: O-RAN/Topaz CU-NET/CPU/MEM anomaly detection

**Read this first in any new session.** It is the durable index — it points at
the files that hold the actual facts (code, logs, dashboards) rather than
duplicating them, so it won't go stale as fast as a wall of prose would.

User: cs26mtech02007@iith.ac.in. GitHub: `rohity26/Data_Modeling`.

## Where things live

- Main work dir: `clear_pipeline/` (almost everything happens here).
- `src/` — shared modules (`preprocess.py`, `model_calibrated.py`, `model.py`,
  `scoring.py`, `ndt_threshold.py`, `build_dataset.py`,
  `build_dataset_1_4_7_10.py`). **Convention: never modify these, only import
  from them.** All per-checkpoint fixes live in the `eval_*.py` scripts
  instead (see below).
- `clear_pipeline/eval_results_log.jsonl` — **append-only history of every
  evaluation run.** Check this before starting new evaluation work (to avoid
  redoing something already done), and append an entry after every eval
  (`ts`, `script`, `desc`, `results`/`results_file`/`results_summary`). This
  is the single most important file for reconstructing "what have we already
  found."
- `eval_gnuradio_1cu{1,2,3,4}du.py`, `eval_broker_1cu1du.py` — one script per
  test collection/checkpoint. Each has the current best-known fix (feat_norm
  widening factors) **baked in as constants at the top** — read the script
  itself for the authoritative current fix, don't trust a chat summary.
- Dashboards (Claude Artifacts, user-owned, private):
  - `https://claude.ai/artifact/9is3dqwJXpFqEc39DUhsGv` — "New-registry CU
    mem_bytes failure" (orig vs new registry CU/DU heatmaps, raw metric
    plots).
  - `https://claude.ai/artifact/JEnFPWGNFSFh5dzHZ2puDR` — "Gnuradio
    1CU1DU/2DU/3DU/4DU evaluation" (per-checkpoint collapse + fix story,
    heatmaps, threshold plots).
- `DATASET_CONTEXT_VARUE.md` (repo root) — detailed provenance/schema doc for
  the "varying UEs per DU" test collection (the `test_csv_gnuradio_*` dirs
  are this dataset — same data, "gnuradio" is just this session's working
  name for it). Explains the **cell-count-scales-CPU/MEM artifact** that is
  the real mechanism behind most of the collapses found so far — read §4c
  before assuming a collapse is a pure threshold bug.

## Core architecture facts (don't re-derive by re-reading code every time)

- Model: joint multi-key attention over CU + all DUs in **one forward pass**
  (`cu_hat, du_hat = model(cu_t, du_t)`). Changing one entity's model *input*
  can corrupt another entity's prediction — this is why every fix so far
  touches only the post-inference scoring-side `feat_norm` divisor, never the
  model or its input scaler.
- Scoring formula:
  - `sqerr[row,feat] = (pred - actual)**2`
  - `feat_norm[feat] = max(mean_over_calib_normal_rows(sqerr[feat]), floor)`
    where `floor = max(0.1 * median(feat_norm), 1e-6)`
    (`src/model_calibrated.py: feat_norm_calibrated`)
  - `anomaly_score[row] = max_over_feat( sqerr[row,feat] / feat_norm[feat] )`
    (`src/scoring.py: lift_score`)
  - Threshold `eps = mu + z*sigma` from NDT calibration
    (`ndt_threshold.py: select_threshold`), swept `z in [2.5, 20]` step 0.5.
  - A "widen feat_norm[X] by factor F" fix = **multiply the divisor by F**,
    which *shrinks* that feature's contribution to the max-pool (it does NOT
    multiply the anomaly score up).
- Constants: `WINDOW_LEN=64`, `COLD_START_K=64`, `CAL_FRAC=0.2`,
  `Z_VALUES=np.arange(2.5,20.01,0.5)`, `BASE_ALPHA=0.05`.
- Feature order: CU = cpu(0), mem_pct(1), mem_bytes(2), net_tx(3), net_rx(4),
  net_tx-rx(5,derived), net_tx/rx(6,derived). DU = cpu(0), mem_pct(1),
  mem_bytes(2), fs_writes(3), net_tx(4), net_rx(5), 22 radio fields(6-27),
  net_tx-rx(28,derived), net_tx/rx(29,derived).
- Two topology registries exist — **don't mix them up**:
  - *Original* (`build_dataset.py`): `cu1_du2`(1DU), `cu0_du0du1`(2DU),
    `cu2_du3du4du5`(3DU), `cu3_du6du7du8du9`(4DU). Uses named cu/du ids
    (srscu1/2/3, srsdu2-9).
  - *New* (`build_dataset_1_4_7_10.py`): `cu1_du2`(1DU), `cu3_du6du7du8du9`
    (4DU), `cu0_7du`(7DU), `cu0_10du`(10DU). Uses generic srscu0/srsdu0..N-1.
  - Gnuradio/varying-UE collections use **generic** srscu0/srsdu0..N-1 naming
    regardless of which registry's checkpoint is being evaluated against
    them — the checkpoint's own `cu_id`/`du_ids` get overridden to match.

## Found-so-far pattern (see eval_results_log.jsonl for exact numbers)

Every checkpoint tried against a gnuradio/varying-UE/broker test collection
has shown the same shape of failure: CU and/or some DUs collapse to
F1≈0.53 (near-chance) on MEM/NET due to one or two mem-related features
(`mem_bytes`, sometimes also `mem_pct`) whose test-time value sits only
slightly outside the training distribution but **wildly outside the model's
learned tolerance** (because that tolerance/`feat_norm` was pathologically
tiny on near-constant training features). Widening that feature's
`feat_norm` by an empirically-swept factor fixes it, checkpoint by
checkpoint — factors differ per checkpoint/entity (see each `eval_*.py`'s
constants).

**Status as of 2026-11-01: the feat_norm-widening approach is REJECTED by
the user as not an acceptable fix** — it's a patch/diagnostic only, never
present it as a solution. Root cause for the CU `mem_bytes` collapse on
no-restart collections (cu7/cu10 new-registry, confirmed independently by
the person running the testbed/collection, cross-checked numerically and
agreed):
- The `mem_bytes` column is `container_memory_usage_bytes - container_memory_cache`
  (cache-subtracted by construction) — it is **anonymous/RSS memory, not
  page cache**. (Earlier "no restart = no cache reset" framing was WRONG —
  corrected here.)
- **CPU stress specifically** leaves a small (~1.2 MB) permanent anonymous-memory
  residue (glibc/heap growth srsRAN never returns to the OS) that persists
  for many hours until the container is restarted. MEM stress (`stress-ng
  --vm-bytes`) leaves a much larger (~10 MB) residue that fully clears
  within the few-minute inter-file gap. NET stress leaves ~nothing.
- Collection run order is stress-major (all CPU files, then all MEM, then
  all NET) and restart-free within a topology's 3 files — so each entity's
  **CPU file is collected before any CPU-stress residue exists**, while its
  MEM/NET files are collected *after*, inheriting the CPU residue. This is
  why CPU detection is always clean (F1≈0.99) and MEM/NET collapse
  (F1≈0.53) on no-restart collections — it's a collection-order artifact,
  not an inherent asymmetry in detectability. (Falsifiable: reversing file
  order should move the failure onto CPU instead.)
- The model's `mem_bytes` tolerance (`feat_norm`) and input-scaler IQR were
  both calibrated on training data where this residue never appears (IQR ≈
  0.228 MB), so even this small, real, physically-tiny residue reads as
  ~47x the model's tolerance and ~6.8 scaled-IQR-units away from anything
  trained on — confirmed directly from the frozen checkpoint's own
  predictions (model keeps predicting ~2.5 scaled units while actual sits
  at ~6.3-8.0, for hundreds of consecutive NORMAL rows).
- Verified this reproduces on a **second, independent, freshly-collected**
  CU-recovery dataset (`test_csv_cu_recovery_1cu10du_11gb`) — same ~1.2-1.3MB
  step-up pattern, not a one-off.
- Restart-between-files collections (`test_csv_1cu{7,10}du_11gb_all`) never
  show this because the container is torn down and rebuilt before each
  file, so the residue never accumulates — confirmed via direct F1 (0.978-0.998
  across CU+all DUs, no fix needed at all) and via raw `mem_bytes` staying
  flat across CPU/MEM/NET files (unlike the ~1.2MB step-up in no-restart).
- **Known collection-parameter difference to account for before re-testing
  CU NET**: the newer cu_recovery collections use a higher NET-loss
  injection (~4.4-4.8%) than the older norestart collections (~2.5%) —
  produces a 24% tx drop vs 2.4% at cu10. CU NET detection may score very
  differently (possibly much better) on the newer collections for this
  reason alone, independent of the mem_bytes issue.
- **Falsifiable prediction CONFIRMED (2026-11-01)**: user collected 4 new
  no-restart collections with the stress file order reversed
  (`test_csv_cu_reorder_1cu{1,4,7,10}du_11gb` — confirmed via each file's own
  Timestamp column to have been collected NET -> MEM -> CPU, the mirror of
  the usual CPU -> MEM -> NET order; filenames are still CPU/MEM/NET-labelled
  as always). Evaluated with no fix, no detrending
  (`eval_cu_reorder_nofix.py`): the failure **moved onto CPU** (now collected
  last) — F1 drops to 0.53-0.76 across all 4 topologies — while MEM and NET
  (now collected first/second) **recovered** to F1 0.98-1.00. This is the
  mirror image of the original-order result (CPU clean ~0.98-0.99, MEM/NET
  collapsed ~0.53). Strong, independent, pre-registered-prediction
  confirmation that this is a pure **collection-order artifact**: whichever
  stress type's file is collected LAST inherits the accumulated
  anonymous-memory residue from the stress(es) run before it and collapses,
  regardless of which stress type it is. Logged ts 2026-11-01T06:00:00.
- **Candidate fix found and tested (2026-11-01, NOT YET CONFIRMED ACCEPTED
  by user as final)**: instead of widening `feat_norm` (REJECTED, see above),
  subtract a **flat common offset of 1.2 MB** from the raw `mem_bytes` column
  of the MEM and NET stress files only (CPU files untouched), same value for
  every topology (not a per-topology measured offset — user explicitly asked
  for one shared constant). Tested with NO feat_norm widening anywhere on all
  4 new-registry topologies' no-restart collections
  (`eval_detrend_mem_bytes_norestart.py`): MEM/NET F1 jumps from ~0.53-0.88 up
  to 0.97-0.995, matching CPU's own quality, with 0-6 false positives.
  This is a direct correction of the measured confound rather than a
  tolerance hack, but it's still an empirically-derived constant — whether
  this satisfies the user's objection to the feat_norm-widening approach has
  not yet been explicitly discussed/confirmed with them.
- **Not yet solved**: whether the testbed/collection side should instead fix
  this upstream (restart between files, randomize file order, or an explicit
  allocator-trim step after CPU stress) rather than correcting it
  downstream in the eval pipeline — open question raised to the person
  running the testbed, response not yet received as of this writing.

**1CU4DU checkpoint (`cu3_du6du7du8du9`, 4-DU)**: initial broken result
established (CU + DU1/DU2/DU3 collapse, DU0 already clean) and plotted to
the dashboard, but **no fix/sweep has been run yet** — do the feature
attribution first (check `mem_pct` as well as `mem_bytes`, per the 1CU3DU
precedent) before sweeping.

## Working conventions

- Check `eval_results_log.jsonl` before starting new eval work; append after.
- Never modify `src/`; put fixes/constants in the `eval_*.py` script instead.
- User has given standing blanket approval for all tool calls/commands in
  this project — don't ask for permission or narrate "waiting for approval"
  check-ins. Still pause for genuinely destructive/irreversible git ops or
  real ambiguity about *what* to build.
- Only commit to git when the user explicitly asks.

## ABLATION STUDY (paper: github.com/rohity26/Topaz topaz-pl.pdf §VI-E) — DOWNLINK-ONLY data

Context (set 2026-11-28): the ablation uses the **downlink-only** training sets
(`CU_DL_UDP_STRESS` for cu1-4, `CU_1_4_7_10_STRESS` for cu1,4,7,10), NOT the bidir
(UL+DL) sets. Every variant is retrained from scratch in LOO, same hyperparameters
(EMBED 32, WINDOW 64, BATCH 256, EPOCHS 150, PATIENCE 5, LR 5e-4, VAL 0.1, CAL 0.2, SEED 42).
Planned ablations (current vs removed):
1. **Normalization** — current: beta1 N_DU correction on CU cpu/mem_pct/mem_bytes + /N_DU on CU tx/rx. Removed: both. (DUs have no N-dependent normalization, nothing to remove there.)
2. Fully shared encoder (one encoder for CU+DU)   3. Mean pooling instead of learned attention
4. Stateless MLP instead of LSTM   5. No LayerNorm on hidden state
6. Fixed alpha (0.05) EWMA instead of SVR dynamic alpha (re-scoring only, no retrain)
(No d_a sweep, no calibration-cleaning ablation — user removed those.)

**Ablation 1 scripts** (copies of `retrain_loo_cu1234_beta1.py` / `retrain_loo_newreg_beta1.py`
with beta1 + /N_DU removed; never modify `src/`):
- cu1-4:      `retrain_loo_abl1_nonorm.py`  -> `model_ABL1_noNorm_DLUDP/`
- cu1,4,7,10: `retrain_loo_abl1_nonorm_1_4_7_10.py` -> `model_ABL1_noNorm_1_4_7_10/`
Run from `clear_pipeline/`:  `nohup python3 -u <script> > <script>.log 2>&1 &`
Tracking (required): each split appends a line to `ablation1[_1_4_7_10]_training_log.jsonl`
(epochs_run, best_epoch, stop_reason, train_seconds, split_total_seconds); the
`..._training_summary.json` holds the total time over all 4 LOO models. Report
total time + epoch each model stopped at. Append to `eval_results_log.jsonl` too.
Epochs are slow (~330 s/epoch on the first GPU) and the loss starts huge (~2e4)
because raw CU aggregates are unnormalized — expected for this ablation.
Required file layout on a new machine: `<root>/src/` and `<root>/clear_pipeline/`
(scripts import `../src`). Evaluate afterwards with the same eval_* LOO style
(thresholds NDT + dynamic alpha), then compare against the beta1norm models.
Note: `src/` already contains `model_ablation_A1..A6_*.py` variants (A1 no topology norm, A2 fully shared / no type sharing, A3 meanpool, A4 stateless MLP, A5 no hidden LayerNorm, A6 open-loop only) — reuse these for ablations 2-5 (import only; don't modify). Ablation-1 training on cu1,4,7,10 is meant to be run on a second GPU server (copy `src/`, `CLAUDE.md`, `clear_pipeline/retrain_loo_abl1_nonorm_1_4_7_10.py`, `clear_pipeline/CU_1_4_7_10_STRESS/`; the cu1-4 run was started on the first server and writes `model_ABL1_noNorm_DLUDP/`).

**Ablation 2 (fully shared encoder), cu1-4 downlink:** `retrain_loo_abl2_shared.py` -> `model_ABL2_sharedEnc_DLUDP/`, logs `ablation2_training_log.jsonl` + `ablation2_training_summary.json`. Uses `FullySharedTopoAR` unchanged; the script overrides `model.cu_idx=[0,1,2,4,5,28,29]` so CU keeps all 7 features (DU 30). Any eval must set `model.cu_idx` that way BEFORE `load_state_dict`. Normalization ON. Eval uses the same metrics/heatmaps as Ablation 1 (F1, NDT + SVR dynamic alpha, vartraffic test sets).

## 6-TOPOLOGY LOO TRAINING (cu1,cu2,cu3,cu4,cu7,cu10) -- 3 GPU servers, 2 models each (set 2026-11-30)

Goal: evaluate the FULL model (beta1 N_DU correction on CU cpu/mem_pct/mem_bytes + /N_DU on CU tx-rx and tx/rx --
ALL normalization ON) in LOO over 6 topologies: each model trains on the other 5 and is held out on 1. Downlink-only
training data (FLAP is test-only; training sets contain CPU/MEM/NET stress). Hyperparameters unchanged: EMBED 32,
WINDOW 64, BATCH 256, EPOCHS 150, PATIENCE 5, LR 5e-4, VAL 0.1, CAL 0.2, SEED 42. Ablation study is ON HOLD (Ablation 2 stopped).
(Ablation 2 checkpoints for cu4/cu1 held-out remain in model_ABL2_sharedEnc_DLUDP/ -- unrelated, ignore.)

Script (all servers, identical): `clear_pipeline/retrain_loo_6topo_beta1.py <held-out labels in order>`
(copy of retrain_loo_newreg_beta1.py; labels cu1 cu2 cu3 cu4 cu7 cu10; never modify src/).
Data dir `clear_pipeline/CU_6TOPO_DL/` = 6 symlinked topology folders (cu1-4 -> CU_DL_UDP_STRESS, cu7/cu10 -> CU_1_4_7_10_STRESS).
Recreate it on a new machine (from clear_pipeline/) if missing or if the symlinks broke in transfer:
  mkdir -p CU_6TOPO_DL && cd CU_6TOPO_DL && for t in cu1_du2 cu0_du0du1 cu2_du3du4du5 cu3_du6du7du8du9; do ln -sfn ../CU_DL_UDP_STRESS/${t}_stress3 ${t}_stress3; done; for t in cu0_7du cu0_10du; do ln -sfn ../CU_1_4_7_10_STRESS/${t}_stress3 ${t}_stress3; done
Required layout: <root>/src/ and <root>/clear_pipeline/ (scripts import ../src). Output: clear_pipeline/model_6TOPO_LOO_beta1norm/normfix_model_ckpt_test_<topo>.pt

SERVER ASSIGNMENT (each server runs its 2 models sequentially):
- Server A (the original machine, already running):  `python3 -u retrain_loo_6topo_beta1.py cu10 cu1`
- Server B:  `python3 -u retrain_loo_6topo_beta1.py cu7 cu2`
- **Server C (THIS machine if you are reading this on the third server):**
  `cd clear_pipeline && nohup python3 -u retrain_loo_6topo_beta1.py cu4 cu3 > retrain_loo_6topo_serverC.log 2>&1 &`
  i.e. first held-out cu4 (train cu1,cu2,cu3,cu7,cu10), then held-out cu3 (train cu1,cu2,cu4,cu7,cu10).
  -> START THIS TRAINING when the user asks; check CU_6TOPO_DL exists first; do not start anything else.

Tracking (required, already built into the script): per-epoch lines in the .log; at model completion the log prints
`##### TRAINING COMPLETE | finished=... | stop_reason | epochs_run | best_epoch | best_val_loss | train_time #####`;
also one line per model appended to `clear_pipeline/train_log_6topo_<cuX>.jsonl` (epochs_run, best_epoch, stop_reason,
train_seconds, split_total_seconds, ts, host, beta1, thresholds). Epoch ~584 s on server A (5 topologies, larger cu7/cu10 data);
expect ~55-60 epochs, ~9-10 h per model, ~20 h per server. Report epochs + exact times per model on STATUS.
After training: copy the 6 checkpoints (~90 KB each) back to server A; evaluation (NDT + SVR dynamic alpha, point-wise F1,
CPU/MEM/NET/FLAP, vartraffic test folders, CU and DU heatmaps as a NEW artifact link) is done on server A. Log everything in
eval_results_log.jsonl. Open question not yet confirmed by user: vartraffic-only test data vs also restart folders.

**Ablation 3 (mean pooling), 6-topology LOO (cu1,2,3,4,7,10), downlink-only:** `retrain_loo_abl3_meanpool_6topo.py` (copy of `retrain_loo_6topo_beta1.py` with `MeanPoolTopoAR` from `src/model_ablation_A3_meanpool_no_attention.py`, unchanged; beta1 + /N_DU kept) -> `model_ABL3_meanpool_6TOPO/`, logs `ablation3_training_log.jsonl` + `ablation3_training_summary.json`. All 6 models run on ONE server, one at a time, order cu1 cu2 cu3 cu4 cu7 cu10 (started 2026-11-30). Evaluate afterwards like the 6-topology full model (`eval_6topo_loo_vartraffic.py`, with `MeanPoolTopoAR` and the A3 ckpt dir); same heatmap format, NEW artifact link.

**Ablation 3 -- SPLIT ACROSS SERVERS (set 2026-12-01):** cu1,cu2,cu3 done on server A, cu4 running on A (a watcher kills A's process after cu4, so A never starts cu7/cu10).
- **Server B (cu7 held out):** `cd clear_pipeline && nohup python3 -u retrain_loo_abl3_meanpool_6topo.py cu7 > retrain_loo_abl3_serverB.log 2>&1 &`
- **Server C (cu10 held out):** `cd clear_pipeline && nohup python3 -u retrain_loo_abl3_meanpool_6topo.py cu10 > retrain_loo_abl3_serverC.log 2>&1 &`
Needs on each server: `<root>/src/`, `clear_pipeline/retrain_loo_abl3_meanpool_6topo.py`, and `clear_pipeline/CU_6TOPO_DL/` (+ the real data in `CU_DL_UDP_STRESS/` and `CU_1_4_7_10_STRESS/`; recreate symlinks with the command in the 6-TOPOLOGY section if broken). Do not change anything else; hyperparameters/normalization are unchanged (beta1 + /N_DU kept, downlink-only). Output: `model_ABL3_meanpool_6TOPO/normfix_model_ckpt_test_<topo>.pt` (cu7 -> cu0_7du, cu10 -> cu0_10du); one line is appended to `ablation3_training_log.jsonl` (epochs_run, best_epoch, train_seconds). The `ablation3_training_summary.json` written there covers only that one model (ignore it). When finished, copy the .pt back to server A into `model_ABL3_meanpool_6TOPO/` and tell the user epochs + exact training time. START ONLY WHEN THE USER ASKS; do nothing else.

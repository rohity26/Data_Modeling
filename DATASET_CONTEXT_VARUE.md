# Exp 3 — Variable UEs-per-DU dataset (`test_csv_varue_*`)

Collected 2026-10-25 21:17 UTC → 2026-10-26 12:57 UTC (15 h 40 m) on `softran3`.
Orchestrator `experimental_phase0/run_varue_sweep.sh`, pid 2295452.
**42 CSV files, 164 MB, 874 columns each, 1 Hz sampling.**

---

## 1. Why this dataset exists

Exp 1 and Exp 2 ran exactly **one UE per DU**. A reviewer objected that a cell
serving a single UE is not representative — a real cell serves many UEs in its
range. This dataset varies **how many UEs share a DU** while holding the
**per-DU offered load constant**, so UE count is the only variable.

The question it answers: *does the anomaly signature at the CU/DU change when
the same load is carried by 1 UE versus 4 UEs?*

---

## 2. Topologies

Four independent single-CU topologies, run **strictly sequentially** with a full
teardown between them (never concurrent).

| dir | DUs | UEs per DU | total UEs | PCIs | experiments |
|---|---|---|---|---|---|
| `test_csv_varue_1cu1du_11gb` | 1 | du0:2 | 2 | 1–2 | 6 |
| `test_csv_varue_1cu2du_11gb` | 2 | du0:2 du1:3 | 5 | 1–5 | 9 |
| `test_csv_varue_1cu3du_11gb` | 3 | du0:1 du1:2 du2:3 | 6 | 1–6 | 12 |
| `test_csv_varue_1cu4du_11gb` | 4 | du0:1 du1:2 du2:3 du3:4 | 10 | 1–10 | 15 |

Note cu1/cu2 start at 2 UEs, not 1; the 1-UE case is covered by cu3/cu4's du0.
cu4 uses exactly 10 PCIs — the pinned schema's hard limit.

Experiments per topology = `(1 CU + N DU) × 3 stress types`.

---

## 3. Traffic model — **read this before normalising anything**

`TRAFFIC_FIXED_GB=11.0` is a **budget in gigabits per 900 s window**, not a rate,
and **not** the delivered load. It is converted once per experiment and held
fixed for the whole run (the rate never changes — see §7 `traffic_transition`).

```
11.0 Gb / 900 s / 10  =  1.2222 Mbps     <- per-DU load, FIXED in every topology
```

The divisor is pinned at **10**, never the actual DU count. It comes from the
original 4-CU stack which had 10 DUs (1+2+3+4) sharing the window. Keeping it
pinned is what makes Exp 1, 2 and 3 comparable: **every DU in every topology of
every experiment sees exactly 1.2222 Mbps.**

Each DU's 1.2222 Mbps is then split **equally** among the UEs on that DU:

| UEs on DU (`share`) | per-UE rate | per subflow (÷4) |
|---|---|---|
| 1 | 1.2222 Mbps | 0.30555 |
| 2 | 0.6111 | 0.15278 |
| 3 | 0.4074 | 0.10185 |
| 4 | 0.3056 | 0.07639 |

**The split happens at the core, not at the DU.** iperf clients run inside
`open5gs_5gc` and are started at the already-divided rate; the DU only forwards.
Implementation: `test_traffic_varue.py:73`

```python
def ue_rate(ue, p_per_du):
    return p_per_du / UE_DU_MAP.get(ue, {}).get("share", 1)
```

`share` is read per-UE from `ue_du_map_varue{1,2,3,4}du.json`:

```json
{"srsue0": {"du": "srsdu0", "slot": 0, "pci": 1, "share": 2}, ...}
```

**These four JSON files are the authoritative UE→DU→PCI mapping. Load them in
preprocessing** — they are the only place the grouping is recorded; the CSV
columns are keyed by PCI alone and carry no DU membership.

### Resulting CU aggregates

| topology | CU aggregate | matches |
|---|---|---|
| cu1 | 1.2222 Mbps | Exp 2 `1CU+1DU` |
| cu2 | 2.4444 | — |
| cu3 | 3.6667 | — |
| cu4 | 4.8889 | Exp 2 `1CU+4DU` |

cu1 and cu4 are **directly comparable to Exp 2** at the CU level: same aggregate,
same per-DU load, different UE counts. That is the controlled comparison.

### Direction

**Downlink only.** iperf UDP clients in the core → servers bound to each UE's
`tun_srsue` address. Path is `core → CU eth0 → F1 → DU → UE`, which is exactly
where NET stress is injected. A ~64 B/2 s uplink ping per UE keeps RRC alive
without registering on uplink counters. Each UE is split into **4 subflows**
(`SUBFLOWS=4`) to keep rate transitions bounded.

### Per-UE identification

Routing is by **destination IP**, unique per UE (`10.45.1.2`–`10.45.1.19` from
`subscriber_db_varue.csv`). Chain: IMSI → key → IP → PDU session → GTP TEID →
F1 bearer → PCI/RNTI. The DU never inspects IP; packets arrive already inside a
per-UE F1 bearer.

---

## 4. **Critical architectural caveat for the writeup**

srsRAN's ZMQ radio is **strictly point-to-point** (`radio_zmq_rx_channel.cpp:28`
→ `VALID_SOCKET_TYPES = {ZMQ_REQ}`). Multiple UEs **cannot share one cell**.

So "N UEs per DU" is implemented as **N cells per DU**, one UE each:

```
srsdu3  ->  cell PCI-7  -> srsue6
            cell PCI-8  -> srsue7
            cell PCI-9  -> srsue8
            cell PCI-10 -> srsue9
```

**What you may claim:** "a DU serving 1–4 UEs", i.e. fronthaul/F1/DU-processing
contention scaling with UE count.
**What you may NOT claim:** intra-cell PRB contention or MAC scheduler
competition between UEs. Each cell still schedules exactly one UE. Only a
GNU Radio broker would give true intra-cell multiplexing.

---

## 4b. **MEASURED: what is and is not comparable to Exp 2**

Verified empirically, `Exp2 1cu4du` vs `Exp3 cu4`, NET experiment, NORMAL phase.

### Aggregate load — identical, as designed

```
CU eth0 tx      Exp2  696,296 B/s
                Exp3  696,722 B/s      0.06 % apart
```

Offered load confirmed from `traffic_varue4du.log`: subflow rates 0.3055 /
0.1528 / 0.1018 / 0.0764 Mbps for share 1/2/3/4. Every DU receives 1.2222 Mbps
in both experiments. **The design goal held.**

### Per-cell radio metrics — do NOT split with the traffic

`dl_brate` has a large **fixed per-cell floor** (control, broadcast, padding)
that dominates at these low user rates:

| | cell `dl_brate` | user traffic on that cell |
|---|---|---|
| Exp2 PCI1–4 | ~1.60 Mbps | 1.2222 |
| Exp3 PCI1 (du0, 1 UE) | 1.849 | 1.2222 |
| Exp3 PCI2–3 (du1, 2 UEs) | ~1.39 | 0.6111 |
| Exp3 PCI4–6 (du2, 3 UEs) | ~1.44 | 0.4074 |
| Exp3 PCI7–10 (du3, 4 UEs) | ~1.49 | 0.3056 |

A cell carrying 0.3 Mbps reports nearly the same `dl_brate` as one carrying
1.22 Mbps. Consequently **per-DU radio totals scale with cell count, not load**:

| DU | cells | Σ `dl_brate` | Σ `dl_nof_ok` | user load |
|---|---|---|---|---|
| du0 | 1 | 1.85 Mbps | 83 | 1.2222 |
| du1 | 2 | 2.79 | 116 | 1.2222 |
| du2 | 3 | 4.32 | 182 | 1.2222 |
| du3 | 4 | 5.97 | 260 | 1.2222 |

**Interpretation:** the DU is *not* in the same state at equal payload. N cells
means N PHY chains, N schedulers, ~3× the radio-layer activity for the same
bytes. That difference is the phenomenon under study, not an artifact.

### DU container `eth0` is dominated by ZMQ baseband samples

DU `eth0` RX sits at ~136–180 MB/s — five orders of magnitude above the 1.2 Mbps
of user traffic, because it carries ZMQ IQ sample transport to the UEs. It does
not scale cleanly with cell count (du0 136, du1 180, du2 175, du3 170 MB/s).
**Treat DU container NET features as dominated by simulation transport, not user
traffic.** CU `eth0` is the clean signal; that is where NET stress is injected.

No PHY underruns: zero `late` / `underflow` / `overflow` lines in all four DU
logs.

### Comparability summary

| feature group | Exp2 ↔ Exp3 |
|---|---|
| CU container network (`eth0`) | **comparable** |
| CU CPU / MEM | **comparable** (box unchanged) |
| DU CPU / MEM | **NOT** comparable (3/3 → 6/6 box, §5) |
| DU container network | not meaningful (ZMQ-dominated) |
| per-PCI radio (`dl_brate`, `dl_nof_ok`, `dl_bs`, …) | **NOT** comparable — per-cell floor |
| aggregate offered load | identical by construction |

---

## 4c. **CPU/MEM scale with CELL COUNT — and why naive z-scoring explodes**

Measured `Exp2 1cu4du` vs `Exp3 cu4`, NORMAL phase. Network is unchanged (§4b);
CPU and memory are **not**, and this is the dominant modelling hazard.

| entity | cells | mem Exp2 | mem Exp3 | Δ | cpu Exp2 | cpu Exp3 | Δ |
|---|---|---|---|---|---|---|---|
| srscu0 | – | 2.161 GiB | 2.266 | +4.8 % | 12.8 % | 16.3 | +26.8 % |
| srsdu0 | 1 | 2.339 | 2.336 | −0.1 % | 153.2 | 164.2 | +7.2 % |
| srsdu1 | 2 | 2.339 | 2.633 | +12.6 % | 151.8 | 179.5 | +18.3 % |
| srsdu2 | 3 | 2.339 | 2.928 | +25.2 % | 155.5 | 184.0 | +18.3 % |
| srsdu3 | 4 | 2.339 | 3.224 | +37.9 % | 154.1 | 192.9 | +25.2 % |

Memory is **linear in cell count at +0.296 GiB per cell** (deltas 0.297 / 0.295 /
0.296), matching the +0.29 GiB/cell measured during setup. CPU adds ≈ +10 % of a
core per cell.

**Mechanism: per-CELL PHY instantiation, not per-UE bearer state.** Each UE has
its own cell (ZMQ is point-to-point, §4), so every added UE also adds a full PHY
chain, scheduler instance and ZMQ socket. Cell count and UE count are the same
number in this dataset, so the two are statistically indistinguishable here —
but the writeup should attribute it to cell instantiation.

### The z-score trap

In Exp 2 the DU memory feature was effectively a **constant**:

```
Exp2 DU mem, 36,000 NORMAL rows:  mean 2.3383 GiB   sd 0.0010 GiB   CV 0.04 %
```

σ ≈ 1 MiB. Normalising Exp 3 against that training distribution gives:

```
1 cell  ->    -2.4 sigma
2 cells ->  +307.7 sigma
3 cells ->  +615.8 sigma
4 cells ->  +924.8 sigma
```

A model trained on Exp 1/2 and z-scored on those statistics will saturate on
every multi-cell DU, with the smoothed score sitting hundreds of σ above any
reachable threshold. **This is a normalisation-denominator artifact, not a
detection failure and not a collection error** — no amount of retraining the
α-adaptation SVR can recover it, because the score never comes near ε.

### Recommended handling

1. Normalise CPU/MEM against **each DU's own in-topology NORMAL baseline**, not a
   global training mean. Stress detection needs the *excursion*; Exp 2's own MEM
   result was already expressed as a ratio (×1.20).
2. Failing that, apply a **variance floor** to σ (e.g. ≥ 1 % of the mean) so a
   0.04 %-CV feature cannot emit 900 σ.
3. Carry **cells-per-DU as an explicit feature** (from the JSON maps, §3) so the
   model can condition on it instead of treating it as anomaly.
4. Remember the DU container cap changed 3 GiB → 6 GiB (§5): `srsdu3` at
   3.224 GiB exceeds the old cap, so this shift could not have been avoided by
   re-collecting under the old box.

---

## 5. Experiment structure

**Full `restart_full_stack()` before every one of the 42 experiments** (unlike
Exp 2's no-restart format). Each experiment:

```
warmup  300 s   no data collected
NORMAL  600 s   phase = NORMAL
STRESS  300 s   phase = ANOMALY
```

Stress types (`STRESS_TYPES=1,2,3`): **CPU, MEM, NET**, one target entity each.

| stress | injection |
|---|---|
| CPU | `stress-ng --cpu 4 --cpu-load 85–95` |
| MEM | `stress-ng --vm-bytes 435–486M` |
| NET | `tc netem loss`, `NET_LOSS_BASE_CU=1.6 NET_LOSS_SCALE_CU=1.0` → ~2.5 % on CU `eth0` |

File naming: `test_{entity}_{CPU|MEM|NET}_rep1.csv`, entity ∈ `srscu0`,
`srsdu0..srsdu{N-1}`.

### Resource boxes — **affects cross-experiment comparability**

| container | Exp 1/2 | Exp 3 |
|---|---|---|
| CU | 3 cores / 3 GiB | 3 cores / 3 GiB (unchanged) |
| **DU** | **3 cores / 3 GiB** | **6 cores / 6 GiB** |

The DU box was raised because a 4-cell DU was OOM-killed at 3 GiB (each extra
cell costs ≈ +0.42 cores, +0.29 GiB on top of 226 % / 2.325 GiB for one cell).

**Consequence:** DU **CPU and MEM** stress ratios in Exp 3 are *not* directly
comparable to Exp 1/2 — the denominator (idle baseline against a bigger cap)
changed. **NET / `net_ratio` is unaffected** and remains the valid
cross-experiment metric. CU metrics are comparable throughout (box unchanged).

---

## 6. Schema — 874 columns

> The header contains Prometheus query strings with **quoted commas**. A naive
> `split(",")` on the header gives 1626 and is wrong. Use a real CSV parser.

| group | count | form |
|---|---|---|
| `Timestamp` | 1 | `YYYY-MM-DD HH:MM:SS.fff` |
| per-PCI radio | 300 | `PCI-{1..10}_RNTI-4601_{field}` × 30 fields |
| Prometheus/cAdvisor | 569 | raw PromQL strings as column names |
| per-entity stress | 28 | `{srscu0..3,srsdu0..9}_stressType`, `_stepStress` |
| labels | 4 | `phase`, `rrc_release_detected`, `any_stress_active`, `traffic_transition` |

The 30 per-PCI radio fields:

```
avg_crc_delay  avg_pucch_harq_delay  avg_pusch_harq_delay  bsr  cqi
dl_brate  dl_bs  dl_mcs  dl_nof_nok  dl_nof_ok  dl_ri
max_crc_delay  max_pucch_harq_delay  max_pusch_harq_delay
nof_pucch_f0f1_invalid_harqs  nof_pucch_f2f3f4_invalid_csis
nof_pucch_f2f3f4_invalid_harqs  nof_pusch_invalid_csis  nof_pusch_invalid_harqs
pucch_snr_db  pucch_ta_ns  pusch_rsrp_db  pusch_snr_db  pusch_ta_ns
ta_ns  ul_brate  ul_mcs  ul_nof_nok  ul_nof_ok  ul_ri
```

### `RNTI-4601` in column names is a LABEL, not a filter

RNTIs are allocated **per DU**, so a DU's 2nd/3rd/4th cell gets 0x4602/3/4. The
scrapper was changed for this run (`RNTI_FILTER=any`) to accept whatever RNTI a
PCI reports, while **keeping the column name pinned at `RNTI-4601`** so the
874-column schema is unchanged. So `PCI-8_RNTI-4601_cqi` actually holds PCI-8's
real UE, whose RNTI on the wire was 0x4602. Treat PCI as the UE key; ignore the
RNTI token entirely.

### Dead PCI columns

PCIs above a topology's range are present but **all zero/empty** — they are
schema padding, not missing data:

| dir | live | all-zero padding |
|---|---|---|
| cu1 | PCI 1–2 | 3–10 |
| cu2 | PCI 1–5 | 6–10 |
| cu3 | PCI 1–6 | 7–10 |
| cu4 | PCI 1–10 | none |

Likewise the Prometheus columns reference `srscu1..3` and `srsdu4..9`, which do
not exist in any Exp 3 topology — also inert padding. **Drop these before
training** or they contribute 0-variance features.

---

## 7. Label columns

| column | values | meaning |
|---|---|---|
| `phase` | `NORMAL` / `ANOMALY` | **primary ground truth** — use this |
| `any_stress_active` | 0 / 1 | derived from injector state |
| `{entity}_stressType` | 0 / 1 / 2 / 3 | 0=none, 1=CPU, 2=MEM, 3=NET — identifies **which** entity is faulted |
| `{entity}_stepStress` | 0 / intensity | injected intensity (e.g. 89) |
| `rrc_release_detected` | 0 | **0 in all 42 files** — zero variance, drop |
| `traffic_transition` | 0 | **0 in all 42 files** — rate was pinned, drop |

`{entity}_stressType` is what gives you the **multi-class / localisation label**:
non-zero on exactly the faulted entity, zero elsewhere.

### Known boundary skew — 18/42 files

`phase` and `any_stress_active` disagree on **1–2 rows** at the stress on/off
boundary (a sub-second race between the injector returning and the sampler
tick). Affected: all 10 NET files (2 rows each) and 5 cu4 CPU/MEM files (1 row).

**Recommended handling:** trust `phase`, or drop ±2 rows around each transition.
Do not treat it as label noise to learn from.

---

## 8. Data integrity

```
42/42 files written
42 stack restarts = 42 experiments
42/42 PCI checks passed on attempt 1, 0 retries
0 errors, 0 tracebacks, 0 FAULT-DROP, 0 RRC releases
0 spurious traffic_transition rows
all live PCIs carry real (non-zero) data in every file
```

### Row counts and sampling interval

| dir | rows/file | NORMAL / ANOMALY | mean Δt | max Δt |
|---|---|---|---|---|
| cu1 | 900 | 600 / 300 | 1.001 s | 1.062 |
| cu2 | 900 | 600 / 300 | 1.001 s | 1.058 |
| cu3 | 900 | 600 / 300 | 1.001 s | 1.088 |
| cu4 | **824–875** | ~565 / ~287 | **1.058 s** | **1.429** |

**Non-uniform Δt in cu4** — 10 cells slow the scrape loop, so the nominal 1 Hz
drifts to ~1.06 s and files fall short of 900 rows. This is the same effect seen
in Exp 2's 7-DU and 10-DU sets. **Do not assume a fixed 1 s step.** Either
resample on `Timestamp` or compute rates from actual Δt. The shortest file is
`cu4/test_srsdu3_NET_rep1.csv` at 824 rows (536 NORMAL / 288 ANOMALY); its
phases are intact, it simply has fewer samples.

---

## 9. Preprocessing checklist

1. Parse with a real CSV reader — never `header.split(",")`.
2. Load `ue_du_map_varue{N}du.json` to recover UE→DU grouping; PCI is the join key.
3. Drop padding: PCIs above the topology's range, `srscu1..3`, `srsdu4..9` columns.
4. Drop zero-variance labels `rrc_release_detected`, `traffic_transition`.
5. Use `phase` as ground truth; use `{entity}_stressType` for fault localisation.
6. Drop ±2 rows at phase boundaries (see §7 skew).
7. Use actual Δt from `Timestamp`; do not assume 1 Hz (see §8).
8. Add a **UEs-per-DU feature** from the map — this is the whole point of the dataset.
9. If combining with Exp 1/2: NET features are comparable, **DU CPU/MEM are not** (§5).

---

## 10. Provenance

| | |
|---|---|
| orchestrator | `experimental_phase0/run_varue_sweep.sh` |
| bring-up | `experimental_phase0/start_setup_varue.sh` |
| collector | `experimental_phase0/scrapper_prometheus_backup.py` (`RNTI_FILTER` added) |
| traffic | `experimental_phase0/test_traffic_varue.py` (DU-aware split) |
| UE→DU maps | `data_fs_plane/ue_du_map_varue{1,2,3,4}du.json` |
| DU configs | `RAN/du_varue{1,2,3,4}du_{0..3}.conf` (multi-cell `cells:` array) |
| UE configs | `UE/ue_varue_du{0-3}_s{0-3}.conf` |
| subscribers | `RAN/srsRAN_Project/docker/open5gs/subscriber_db_varue.csv` (18 entries) |
| compose | `docker-compose-{cu,du,ue}-varue*.yaml` |
| logs | `data_fs_plane/sweep_varue.log`, `scrapper_varue{N}du.log`, `traffic_varue{N}du.log` |
| schema source | `data_fs_plane/train_normal_dl_udp_50h.csv` |

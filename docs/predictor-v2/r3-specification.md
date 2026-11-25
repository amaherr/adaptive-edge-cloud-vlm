# Predictor r3: predeclared specification (G3 on the G2 v3 campaign)

**Frozen 25 November 2026 (gate S1), before any G2 v3 measurement exists.** This document fixes the r3 inputs, models, fitting, training review, validation, G3 gate, model choice and the live inputs of G5. Its SHA-256 is recorded in the protocol's [amendment A3](../protocols/g2-v3-protocol.md) and in the [phase 5 record](../../results/g2v3-configuration-space-20261125/README.md). Nothing here may change after it is frozen. A later attempt is a new, separately frozen revision (r4) on data that r3 has not scored.

Background:
- [G2 v3 protocol](../protocols/g2-v3-protocol.md): sections 4 (factors), 7 (design), 12.4 (prediction and selection), amendments A1–A3;
- [r2 specification](r2-specification.md): the pilot predictor that r3 extends. Its rules apply wherever this document does not replace them;
- the configuration space: [`scheduler/configuration.py`](../../src/adaptive_vlm/scheduler/configuration.py).

**What r3 adds to r2:**

| Term | r2 (pilot) | r3 |
| --- | --- | --- |
| Configurations | five, with `prompt_first` | five: `edge/full`, `cloud/raw_image`, the bf16 split, the `bf16_zstd` split, the int8 split |
| Cloud load | C0, C2 | C0, C2, C3, Q (tenant load) |
| Network | cold connection: handshake plus slow start from W₀ | warm connection: no handshake, transfer from a warm window W (section 4.1) |
| Coding | inside the client residual | its own term K: serialization plus int8 quantization or codec encoding |
| Request bytes | one median per configuration | one median per configuration and crop class, so the `bf16_zstd` size can follow the image |
| Crop count | *k* in the edge and cloud terms | the same, over the G2 v3 manifest's 2-crop and multi-crop requests |

## 1. Data and isolation

**Source.** The G2 v3 main campaign (protocol section 7), all sub-blocks that pass the section 8 validity gates. The phase 8 pilot's measurements are never fitted.

**Partitions.** The training (T01–T14), validation (V01–V06) and evaluation (E01–E06) cells, by condition, with every load state and task they were measured in.
- **Training:** the only data any fit, choice or review below uses.
- **Validation:** the inputs are written without outcomes. The outcomes are sealed (mode 000) with their SHA-256 recorded before any fit, and opened once, in section 7.
- **Evaluation:** neither profiled nor opened until the G4 specification and the selector are frozen (phase 10, protocol section 12.4).

The partitions are derived by the campaign's profile and partition commands from the frozen campaign commit. Their hashes are recorded in the r3 record before the first fit.

**Pilot pooling (protocol section 12.4).** The pilot's compute terms (E and S below) may be pooled with G2 v3 training only if this check passes. It runs on training data only, before any r3 fit:
- **Pilot data:** the G2 v2+ campaign's r2 training partition, `partitions/training.jsonl`, SHA-256 `59fec5b16c544b1e6c97b0aeba48f5b2118663ab4a72dffeffa599135f861aa0` ([r2 specification](r2-specification.md) section 1).
- **Shared groups:** every E and S fitting group of section 4.1 that both datasets contain, restricted to the configurations measured in both (`edge/full`, `cloud/raw_image`, the bf16 split, the int8 split) and to the load levels in both (L0, L1; C0, C2), split by crop class (2-crop: *k* = 2; multi-crop: *k* ≥ 3). A group counts only if both datasets have at least 10 request-cells in it.
- **Statistic:** in each shared group, the median of the request-cell stage medians (`edge_total_ms` for E, `server_processing_ms` for S) in each dataset.
- **Rule:** the check passes if every shared group's G2 v3 statistic is within 5% of the pilot's, |v3 − pilot| ≤ 0.05 · pilot, and there are at least 8 shared groups. It is one decision for all compute terms: on a pass, every shared group's E and S terms are fitted on the pooled request-cells of both datasets; on a fail, or with fewer than 8 shared groups, r3 uses G2 v3 training only. The network, coding and residual terms always use G2 v3 training only.
- The check's table and decision are part of the training review (section 6).

## 2. Unit of analysis

As in r2:
- **Unit:** a request-cell, one request ID in one cell (condition × edge load × cloud load × task).
- **Target:** the median of the successful repetitions' `observed_end_to_end_ms` (two in G2 v3). Stage targets are medians the same way.
- Every fit, error and ranking uses request-cells; repetitions are not independent units.

## 3. Inputs

Every input is known before the request starts.

| Input | Source | Used by |
| --- | --- | --- |
| Configuration (five) | candidate | all |
| Task (`short`, `long`) | task bucket | all |
| Crop count *k* | image width and height through the pinned tiling rule (`models.moondream.geometry.crop_count`) | component, additive |
| Crop class | 2-crop (*k* = 2) or multi-crop (*k* ≥ 3) | request bytes |
| Image bytes | task features | component, additive (cloud request size) |
| Edge load (L0, L1) | the input snapshot's level (G3, G4); the sensed level (G5) | component, additive |
| Cloud load (C0, C2, C3, Q) | the input snapshot's level (G3, G4); the sensed level (G5) | component, additive |
| Uplink goodput (bit/s), echo RTT (ms) | the pre-sub-block probe (G3, G4); the latest periodic probe (G5) | component, additive |

**Declared but unused:**
- The server queue length and `server_queue_at_arrival`. One client sends one request at a time, so the queue is 0 by design; a nonzero value is reported as a validity finding, never fitted.
- The congestion window, slow-start threshold and smoothed RTT read before sending (amendment A1 rule 2). They are read after the edge stage, so they are not known when the configuration is chosen.
- Prompt tokens, downlink goodput, the pre-request edge NVML snapshot and the previous response's cloud state, for r2's reasons.

## 4. Models

Three models are fitted on the training partition (plus the pooled pilot compute terms, section 1). All durations are in ms.

### 4.1 `r3_component` (primary)

Prediction = **E** + **K** + **S** + **N** + **R**, so the components sum exactly to the total.

| Component | Training target (profile `fields`) | Form |
| --- | --- | --- |
| **E**, edge stage | `edge_total_ms` | `edge/full`: a + b·*k* per (task, edge load). Splits: a + b·*k* per edge load, pooled over the three split configurations and both tasks: the vision stage sees neither the payload nor the prompt. Cloud: 0. |
| **K**, edge coding | `serialization_ms` + `codec_encode_ms` (0 when null with reason `uncoded_bf16_payload`) | Splits: the median per (configuration, edge load). Edge and cloud: 0. |
| **S**, server | `server_processing_ms` (it includes tensor decoding, dequantization and codec decoding) | Cloud: a + b·*k* per (task, cloud load). Splits: the median per (configuration, task, cloud load). Edge: 0. |
| **N**, network | `transport_residual_ms` = exchange − server | a_c + b_c · Φ_w(S_c, B, RTT; W), per remote configuration c. Edge: 0. |
| **R**, client residual | `observed_end_to_end_ms` − `edge_total_ms` − K − `network_exchange_ms` (edge: `observed_end_to_end_ms` − `edge_total_ms`) | the median per (configuration, edge load) |

**The warm network term Φ_w.** Every connection is opened and warmed before the sub-block's first measured attempt and stays open (amendment A1), so there is no handshake. Φ_w is one RTT for the request's last byte and the response, plus the transfer of S_c bytes:
- the transfer uses r2's `slow_start_transfer_ms` with the initial window W: rounds of max(RTT, round bytes ÷ B) while the window is below the bandwidth-delay product, the window doubling each round, then the rest at the link rate;
- W = ∞ means the transfer is S_c ÷ B;
- B is the measured uplink goodput in bytes per ms.

**W** is one value shared by all remote configurations, chosen on training from {64, 128, 256, 512, 1,024, 2,048, 4,096} KiB and ∞. The choice minimises the sum over remote configurations of the squared relative error of N on the training request-cells, with a_c and b_c refitted for every candidate. Ties go to the smaller window.

**Request bytes S_c:**
- cloud: the image bytes plus the training median of (`request_wire_bytes` − image bytes);
- splits: the training median of `request_wire_bytes` per (configuration, crop class). The bf16 and int8 payloads have a fixed size; the `bf16_zstd` size depends on the tensor.

**Fitting:**
- **a + b·*k* terms:** ordinary least squares on the request-cell stage medians. If the fitted b is negative, b = 0 and a is the median.
- **a_c, b_c:** ordinary least squares with b_c ≥ 0. If the unconstrained b_c is negative, b_c = 0 and a_c is the mean.
- **Median terms:** medians of the request-cell stage medians.

**Rationale.**
- **Loads:** the pilot found that cloud load acts on the server stage only and edge load on the edge stages only; C3 and Q are cloud loads by construction (protocol section 4.3), so they enter S only, as levels.
- **Decode:** a C3 or Q slowdown lengthens decoding, which the per-(task, cloud load) server terms absorb. Answer length is never an input.
- **Coding:** coding happens on the edge after the vision stage, so its time is per configuration. The edge load can slow the CPU work, so K is fitted per edge load.
- **Warm links:** on a warm connection with `tcp_slow_start_after_idle = 0` the window carries over between requests, so the handshake and most slow-start rounds of r2's Φ disappear. Choosing W on training lets the data decide how much window remains.

### 4.2 `r3_additive` (simple baseline)

Ordinary least squares on the request-cell `observed_end_to_end_ms`, per (configuration, task):

T = θ₀ + θ₁·1[L1] + θ₂·1[C2] + θ₃·1[C3] + θ₄·1[Q] + θ₅·*k* + θ₆·RTT + θ₇·(8 · S_c ÷ B)

- `edge/full` has no network terms (θ₆ = θ₇ = 0).
- Terms without variation in a group are dropped (for example θ₄ for the long task, which never runs at Q).
- No constraints.

### 4.3 `constant_median` (ranking baseline)

For each (configuration, task), the median of the training request-cell latencies. It is never selectable.

## 5. Coverage and feasibility

**Prediction labels**, as in r2:
- **`unsupported`** (invalid; counts against coverage): a missing or non-finite input; an unknown configuration or task; a (configuration, task, load level) combination absent from training, such as the long task at Q or at L1/C3.
- **`physics_extrapolation`** (valid, reported separately): a measured uplink or RTT outside the training range of the pre-sub-block probes, or *k* outside the training range.
- **`interpolation`** (valid): everything else.

**Feasibility.** All five configurations are feasible for every supported input. The edge model is resident; int8 passed gate Q1 (phase 4) and must pass its phase 6 confirmation (amendment A2 rule 8). An unsafe feasibility choice is a validation attempt that failed for a configuration declared feasible.

## 6. Training review (before validation)

On the training partition only, reported with the frozen candidate:
- **The pooling check** of section 1: every shared group's two statistics, the decision, and the data the compute terms were fitted on.
- **Grouped 5-fold CV** by request ID (seed 1707), with r2's fold assignment: out-of-fold median APE, P90 APE, MAE and bias per model and configuration.
- **Leave-one-condition-out:** 14 folds, T01–T14, each with all its load states and tasks.
- **Breakdowns:** the grouped-CV errors by cloud load level (C0, C2, C3, Q), task and crop class.
- **Interval:** per configuration, prediction × (1 ± q), with q the 95th percentile of the out-of-fold absolute percentage error. Its validation coverage is reported, not gated.
- **Training rule:** an implausible sign that had to be clamped (a negative network scale or crop slope) is reported. If the primary model's grouped-CV P90 APE exceeds 30% for any configuration, `r3_additive` replaces it as the candidate before validation. There is no other change or retuning.

## 7. Validation (single pass)

The r2 procedure (r2 section 7), unchanged:
1. The fitted calibrations are written and hashed, the training review is completed, and the candidate is committed with its sealed predictions for every validation unit × five configurations, made from the validation inputs only.
2. Only then are the validation targets unsealed, verified against their recorded hash and read once.
3. The decision is written; a second validation run is refused if a decision file exists.

**Observed values and ranking** as in r2, with the configuration order `edge/full`, `cloud/raw_image`, bf16 split, `bf16_zstd` split, int8 split breaking exact ties. Top-1 agreement is reported against the oracle over all five configurations (lossy) and over the four lossless ones (lossless), as protocol section 12.2 defines them.

**Breakdowns:** by condition (V01–V06), load state (including C3 and Q), task, crop class and coverage label.

## 8. G3 gate and model choice

**A model passes G3 if all of these hold:**
1. For each of the five configurations: median APE ≤ 15% and P90 APE ≤ 30%, with short and long units pooled.
2. Coverage is 100%: every validation unit has a valid prediction for every configuration.
3. Top-1 agreement over all five configurations is at least the `constant_median` agreement on the same units.
4. There are 0 unsafe feasibility choices.

**Model choice:** `r3_component` (or `r3_additive`, if section 6's training rule made it the candidate) is selected if it passes; otherwise `r3_additive` if it passes, as the predeclared fallback; otherwise G3 fails and no model is selected. The constant median is never selected. On a pass, a freeze marker records the selected calibration's SHA-256, the decision's SHA-256 and the source commit. No model is refitted after validation; G4 uses the frozen model.

## 9. Live inputs (G5)

G5 runs the frozen r3 model on sensed inputs, never on the experiment's labels ([sensing](../../src/adaptive_vlm/scheduler/sensing.py)). The sensing configuration is fixed on training data before any G5 trace runs:
- **Edge load:** the pilot's edge probe and the amendment A4 rule, recalibrated on the G2 v3 hosts in phase 8.
- **Cloud load, C2:** a threshold on the previous response's cloud GPU power, the midpoint of the C0 attempts' 95th percentile and the C2 attempts' 5th percentile.
- **C3:** a rule on the same reading, checked first: the midpoint of the C2 attempts' 95th percentile and the C3 attempts' 5th percentile.
- **Q:** a rule checked after C3 and before the C2 power rule, on one of `gpu_memory_used_mib`, `gpu_compute_processes` or `gpu_utilization_percent`. Its threshold is the midpoint of the C0 attempts' 95th percentile and the Q attempts' 5th percentile. The reading chosen is the one whose threshold misclassifies the fewest training attempts among C0 and Q, with ties broken in that order.
- Where two levels' readings overlap (a lower level's 95th percentile at or above the higher level's 5th percentile), the midpoint is still used, and the training misclassification rate is reported.
- **Network:** the latest periodic probe's uplink goodput and echo RTT.

The thresholds, the chosen Q reading and their training misclassification rates are written to the sensing file, whose SHA-256 every G5 plan records.

## 10. Outputs

The r3 record holds:
- the partition hashes and the pooling check;
- the calibrations (JSON, with training-row hashes);
- the training review;
- the sealed predictions and their hash;
- the validation report and the decision;
- the freeze marker (pass only);
- the G5 sensing file;
- `SHA256SUMS`.

**r3-final** is refitted on all G2 v3 data, with the same procedure and choices, only after G4 and G5 are complete. It is the deployment artifact and is never used for a reported number.

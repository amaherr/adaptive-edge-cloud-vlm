# G2 v3 post-hoc analysis plan

**Written 2 December 2026, after the main run's final analysis and before any analysis below was run.** This plan is committed first; the results are computed afterwards, in one pass, by `scripts/analysis/g2v3_posthoc.py`, and recorded under `results/g2v3-posthoc-<date>/`.

**Status of these analyses.** They are **post-hoc and exploratory.** The [G2 v3 protocol](g2-v3-protocol.md), its amendments and the [G4](../predictor-v2/g4-r3-specification.md) and r3 specifications define the preregistered results. Nothing here changes those results, a gate or a success criterion; this plan only adds evidence around them. The evaluation cells were opened by G4, so analyses that judge selection on them are labelled post-hoc. Where a rule below needs a threshold or a lookup table, it is learned from the training cells only, never from the evaluation cells.

**Common definitions:**
- **Request-cell:** one request in one cell, with the median of its two repetitions per configuration (the r3 unit, `prediction/r3/units.py`).
- **Oracle:** for each request-cell, the configuration with the lowest observed latency among the five (lossy oracle) or the four lossless ones (lossless oracle), as in G4.
- **Regret:** a policy's observed latency for the request-cell minus the oracle's; relative regret divides by the oracle's latency.
- **Bootstrap:** confidence intervals resample request IDs (clusters), seed 1707, 2,000 resamples, as in G4.
- **Data:**
  - **training units:** `fit/training_units.jsonl` of the r3 workspace;
  - **validation units:** the validation inputs and the sealed targets;
  - **evaluation units:** built from the evaluation profiles exactly as `run_g4_r3.py evaluate` builds them;
  - **G5 rows:** from the G5 campaign through `prediction/r3/g5.py`;
  - **attempt rows:** from the main campaign through `g2v3_final_analysis.py`.

## PH1. Baseline policies

**Question.** Does the r3 predictor beat simpler ways of choosing?

**Policies**, each choosing one of the five configurations per evaluation request-cell:

| Policy | Rule | Learned from |
| --- | --- | --- |
| `always_<configuration>` | One configuration everywhere (five policies) | — |
| `best_static` | `cloud/raw_image`, frozen by G4 | validation |
| `scenario_rule` | The protocol's declared scenarios as rules, checked in order: WC (cloud load C0 and uplink ≥ 15 Mb/s) → cloud; WE (C2 or C3, L0, short task, and uplink ≤ 15 Mb/s or RTT ≥ 100 ms) → edge; WS2 (long task, L0/C3, uplink ≥ 100 Mb/s) → int8 split; otherwise cloud. Lossless variant: WS2 → bf16 split | protocol section 5, written before any main-run data |
| `state_table` | For each (task, edge load, cloud load, crop class), the configuration with the lowest median request-cell latency; blind to the network | training |
| `network_rule` | A load-blind, profile-once rule in the style of classic partitioning work: for each configuration, the median non-network time (edge, coding, server, residual) at L0/C0 for its task and crop class, plus `8 × request bytes ÷ uplink + RTT`; lowest wins | training (L0/C0 units only) |
| `r3_additive`, `constant_median` | The frozen G3 candidate models used as selectors | training (frozen at G3) |
| `r3_component` | The frozen r3 selector (must reproduce G4 exactly) | training (frozen at G3) |

**Metrics.** Per policy, on all complete evaluation request-cells:
- mean latency;
- mean regret (ms) with its bootstrap CI;
- median and p90 relative regret;
- top-1 agreement with the oracle;
- median relative regret per load state.

For each baseline, the paired difference in mean latency against `r3_component`, with its bootstrap CI. Both the lossy and the lossless oracles.

**Reporting rule.** r3 is reported as better than a baseline only when the paired CI excludes zero in r3's favour; otherwise as not distinguishable.

## PH2. Workload-mix sensitivity

**Question.** How does the adaptive gain depend on how much of the time the cloud is loaded?

**Data.** Evaluation request-cells of the short task at E03 and E04, the only evaluation conditions measured in all seven load states (L0/C0, L1/C0, L0/C2, L1/C2, L0/C3, L1/C3, L1/Q).

**Method.**
- **Expected latency:** for a mixture `w` over the seven states, the expected latency of a policy is `Σ_s w_s × (mean latency of the policy over the request-cells of state s)`.
- **Mixture family A:** a share `p` of the time under cloud load, split evenly over the five loaded states; `1 − p` split evenly over L0/C0 and L1/C0; `p` from 0 to 1 in steps of 0.05.
- **Mixture family B:** moderate load only, with `p` split evenly over L0/C2 and L1/C2.
- **Policies:** `r3_component`; `r3_component` plus the median sensing and selection overhead measured in G5 (21.48 ms) on every request; always-cloud; and the best single static configuration for that mixture, picked in hindsight, which is a conservative comparison.
- **Long task:** the same calculation at E03 and E04 over L0/C0, L0/C2 and L0/C3.

**Outputs.**
- the gain of the adaptive policy (with overhead) over always-cloud and over the hindsight-best static, as a function of `p`;
- the break-even `p` at which the gain turns positive;
- the gain at the load mix of the G5 traces.

## PH3. Quality of the int8 split's long answers

**Question.** Are the lossy split's long-task wins legitimate, given that int8 changes 12 of the 40 long answers?

**Data.** Every successful long-task attempt of the main campaign (one answer per request and configuration, already verified constant within each configuration).

**Metrics**, per request, int8 against the lossless answer (all four lossless configurations agree):
- exact identity;
- word-level Levenshtein distance;
- ROUGE-L F1 on lowercased words;
- the difference in length in words;
- the index of the first differing word.

**Rubric.** Each differing pair gets one class: **A** same meaning; **B** same content, a minor detail or phrasing changed; **C** a factual detail changed (object, colour, count, action or position); **D** wrong or garbled. The rater is the assistant that wrote this plan. All pairs and classes are published in the record so that a human can re-rate them.

**Reporting rule.** If no pair is classed C or D, the int8 split's long-task wins are reported without qualification. Otherwise the thesis claims lossy wins only for the short task, where answers are identical, and reports the long-task int8 wins together with the number of answers whose content changed.

## PH4. Cloud capacity under multiple clients

**Question.** What does the split's lower cloud GPU time mean for a shared cloud?

**Data.** Measured cloud server time (`server_total_ms`) of every successful attempt at cloud load C0, per configuration, task and crop class (all splits; descriptive).

**Method.** A model, labelled as such:
- **Service:** each remote configuration is a single-server queue (batch size one, as measured) with Poisson arrivals.
- **Moments:** service-time mean `E[S]` and second moment `E[S²]` from the measured server times, mixing two-crop and multi-crop 50/50 as in the manifest.
- **Capacity:** `1 / E[S]` requests per second.
- **Waiting:** the Pollaczek–Khinchine mean wait `λ E[S²] / (2 (1 − λ E[S]))`.
- **Client time:** the median of end-to-end latency minus server time at T11 (1,000 Mb/s, 5 ms) and at T08 (200 Mb/s, 5 ms), per configuration.
- **Total:** mean latency against arrival rate for always-cloud and each split.

**Outputs:**
- capacity per configuration and task;
- mean latency against `λ`;
- the arrival rate above which each split's mean latency falls below always-cloud's, per task and link.

## PH5. Predictor ablations

**Question.** Which parts of `r3_component` matter?

**Method.** Refit on the training units, changing one thing at a time:

| Variant | Change |
| --- | --- |
| `full` | None; the refit must reproduce the frozen calibration's terms |
| `no_crop` | Edge and server lines replaced by the group median (no crop-count slope) |
| `window_inf` | Network window fixed at infinity: transfer = bytes ÷ goodput, plus RTT |
| `window_cold` | Network window fixed at 14,600 bytes (a cold TCP initial window) |
| `load_blind_cloud` | Server terms pooled over cloud loads C0, C2, C3 and Q |
| `load_blind_edge` | Edge terms pooled over edge loads L0 and L1 |

**Metrics:**
- **Validation request-cells:** P90 absolute percentage error per configuration, and top-1 ranking agreement, as in G3.
- **Evaluation request-cells:** median and mean relative regret and mean regret (ms) as a selector, as in G4.

Each variant is reported against `full`.

## PH6. Tolerance to prediction error

**Question.** How accurate must prediction be for selection to stay near the oracle?

**Method.**
- **Noise:** multiply each `r3_component` prediction of each evaluation request-cell by `exp(σ z)`, with `z` standard normal and independent per request-cell and configuration.
- **Grid:** `σ` ∈ {0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0}, 200 draws per `σ`, seed 1707.
- **Per draw:** select the lowest noisy prediction, then compute the regret metrics.
- **Reference:** r3's own error spread on the same request-cells, as the standard deviation of `log(predicted / observed)` per configuration.

**Outputs:**
- per `σ`, the median over draws of median relative regret, mean regret and top-1 agreement, with the 5th–95th percentile band;
- the smallest `σ` at which median relative regret exceeds the G4 limit of 5%.

## PH7. Cost of sensing errors (G5)

**Question.** How much of the live policy's regret comes from sensing, how much from prediction, and how much from running the request?

**Decomposition**, per G5 request:

| Term | Definition | Meaning |
| --- | --- | --- |
| `R` | adaptive latency − oracle | Total regret |
| `R_predict` | fixed latency of the choice with the true load labels − oracle | Prediction error |
| `R_sense` | fixed latency of the actual choice − fixed latency of the true-label choice | Cost of the sensed labels |
| `R_run` | adaptive latency − fixed latency of the actual choice | Overhead and run-to-run variation |

`R = R_predict + R_sense + R_run`.

**Outputs:**
- the mean of each term, with its bootstrap CI;
- the share of requests whose sensed edge or cloud label differs from the true one;
- sensed-against-true confusion matrices;
- each term by load state and by segment.

## PH8. Extrapolation of the network model

**Question.** Does r3's physics-based network term carry beyond the link conditions it was fitted on?

**Method.** Refit `r3_component` on the training units without:

| Variant | Left out of training | Tested on |
| --- | --- | --- |
| (a) | The fast links T10 (500 Mb/s) and T11 (1,000 Mb/s) | E04 (750 Mb/s, 5 ms) |
| (b) | The long-RTT links T12, T13 and T14 (100–150 ms) | E05 (150 Mb/s, 100 ms) and E06 (100 Mb/s, 150 ms) |

**Metrics**, on the test cells:
- absolute percentage error per configuration;
- selection regret;

each against the full model on the same cells.

## PH9. The analytical win-condition model

**Question.** Does the additive model behind the scenarios (protocol section 5) explain the measured winners?

**Method.** For every cell and crop class (316), the additive estimate for each configuration is the sum of its stage medians (edge, coding, server, transport, residual) over the cell's request-cells.

**Outputs:**
- the share of cells where the option (edge, cloud or split) with the lowest additive estimate is the measured winner of the lossy oracle (`cells.json`), overall and by load state;
- the cells where they disagree, with both margins.

## PH10. Statistical robustness

**Question.** Are the main results stable across repetitions and segments?

**Outputs:**
- **(a) Repetition agreement:** per cell and crop class, the winning option computed from repetition 0 alone and from repetition 1 alone; their agreement rate, overall and split by whether the full-data winner is outright.
- **(b) G5 per segment:** the mean adaptive-minus-always-cloud difference with its bootstrap CI; the share of segments where the adaptive policy is faster; the same by trace.
- **(c) Pairing:** the correlation of request-cell latency between the two repetitions, per configuration.

## Record

Results go to `results/g2v3-posthoc-<date>/`:
- one JSON file per analysis;
- a README that reports every analysis, including those that do not favour the system;
- figures for PH2, PH4 and PH6;
- `SHA256SUMS`.

A deviation from this plan is listed in that README with its reason.

# G2 v3 post-hoc analyses (2 December 2026)

Ten exploratory analyses around the main run's preregistered results, run once from the [post-hoc plan](../../docs/protocols/g2-v3-posthoc-plan.md), which was committed (`45c7108`) before any of them ran. **None changes a G2 v3 result, gate or success criterion.** Every analysis is reported here, including those that do not favour the system. The single deviation from the plan is listed at the end.

## Summary

| # | Question | Answer |
| --- | --- | --- |
| PH1 | Does the r3 predictor beat simpler ways of choosing? | **Not on these evaluation cells.** A network-blind lookup table learned on training data matches it, and the simpler `r3_additive` model is 0.7 ms better. Every policy blind to cloud load is no better than always-cloud. **What matters is sensing the load state, not the fine latency model** |
| PH2 | Does the gain depend on how often the cloud is loaded? | Yes. Overhead included, adaptation pays once the cloud is loaded **15% of the time** (with C3 among the loads). With moderate load (C2) only, break-even comes at **82%**. At the G5 traces' mix (69% loaded) the expected gain is 163 ms (measured live: 176 ms) |
| PH3 | Are the int8 split's long-task wins legitimate? | **Only with a qualification.** Of the 12 long answers int8 changes, 6 change a factual detail (rubric class C) in the author's rating with the images (8 in the assistant's text-only rating). Against the image, int8 introduced an error the lossless answer did not have in 1 of the 40 long answers. Per the plan's rule, lossy wins are claimed without qualification for the short task only |
| PH4 | What does the split save at system level? | One cloud GPU serves about **10 split requests per second against 4.7 cloud requests** (short task, model). Above **3.3–3.8 requests per second** per GPU the split is faster than always-cloud even without background load |
| PH5 | Which parts of r3 matter? | Cloud-load terms most (without them, regret ×24 to 65 ms), then crop count, then edge load and the warm-window network model. Its fitted window was already unlimited, so "bytes ÷ rate" is the model as fitted |
| PH6 | How accurate must prediction be? | Selection tolerates about **3× r3's own error** before mean relative regret reaches 5%; the median stays under the G4 limit up to σ ≈ 0.75 (r3's own: 0.06) |
| PH7 | Where does the live policy's regret come from? | Of 24.7 ms mean regret, **23.0 ms is execution** (the decision overhead and run-to-run variation), 1.6 ms prediction and 0.2 ms sensing. 2 of 1,050 load labels were wrong |
| PH8 | Does the network model extrapolate? | Yes for fast links (no change on 750 Mb/s). Without long-RTT training links the split's error roughly doubles (P90 4% → 9–10%) but selection is unaffected |
| PH9 | Does the analytical model explain the winners? | Yes: the sum of stage medians names the measured winner in **313 of 316 cells** (299 of 300 outright cells) |
| PH10 | Are the results stable? | Yes: the two repetitions name the same winner in 98.4% of cells (99.3% of outright cells), with latency correlations ≥ 0.998 between repetitions; in G5 the adaptive policy is faster than always-cloud at 16 of 22 segment positions; at the 6 slower ones the cloud is already the best choice and the policy pays its ~21 ms decision overhead |

## PH1. Baseline policies ([ph1_baselines.json](ph1_baselines.json))

660 complete evaluation request-cells, lossy oracle. `r3_component` reproduces the G4 record exactly (mean regret 2.66 ms).

| Policy | Mean latency (ms) | Mean regret (ms, 95% CI) | Top-1 | Against r3 (ms, 95% CI) |
| --- | ---: | --- | ---: | --- |
| `r3_component` (G4) | 706.2 | 2.7 (1.5–4.2) | 92.7% | — |
| `r3_additive` | 705.5 | 1.9 (0.9–3.5) | 96.4% | **−0.7 (−1.0 to −0.4)**: better |
| `state_table` (load, task, crop class; network-blind) | 707.0 | 3.4 (1.8–5.5) | 93.6% | +0.7 (−0.6 to +2.5): not distinguishable |
| `scenario_rule` (the protocol's declared scenarios) | 756.0 | 52.4 (43.9–61.0) | 77.0% | +49.7 (+40.9 to +58.4) |
| `always_cloud` = `best_static` | 767.8 | 64.2 (53.1–77.0) | 72.7% | +61.6 (+50.1 to +74.6) |
| `network_rule` (load-blind, profile once) | 767.8 | 64.2 | 72.7% | +61.6: chooses the cloud everywhere |
| `constant_median` | 767.8 | 64.2 | 72.7% | +61.6: chooses the cloud everywhere |
| `always_int8` | 1,026.9 | 323.3 | 9.7% | +320.7 |
| `always_bf16_zstd`, `always_bf16`, `always_edge` | 1,108–1,259 | 404–555 | 0–18% | +402 to +553 |

The lossless oracle gives the same picture (`r3_additive` −0.5 ms, CI −1.1 to +0.2; `state_table` +0.7 ms, CI −0.4 to +2.0).

**What this means.** On the evaluation cells, a policy needs to know the cloud's load (and, for the edge, the task and image class); after that, a fine-grained latency model adds nothing measurable. The scenario rule misses the C3 cells on fast links, where the declared scenarios name no winner. The load-blind network rule and the constant model never leave the cloud, because the cloud is fastest when unloaded. The predictor's value lies in generalising to unseen combinations of link and load, which these evaluation cells, picked from the same factor levels, test only partly.

## PH2. Workload-mix sensitivity ([ph2_workload_mix.json](ph2_workload_mix.json), [figure](ph2_workload_mix.svg))

![Adaptive gain against the share of time under cloud load](ph2_workload_mix.svg)

Short task at E03 and E04 (all seven load states, 40 request-cells each), the G5 overhead of 21.48 ms added to every adaptive request.

| Mix | Break-even share of time under load | Gain at 100% load |
| --- | ---: | ---: |
| Short task, all five loaded states (C2, C3, Q) | 14.7% | +124.6 ms |
| Short task, moderate load only (C2) | 82.2% | +4.6 ms |
| Long task (C2 and C3) | 14.6% | +125.9 ms against always-cloud; +8.2 ms against always-int8, the best static at full load |
| The G5 traces' short-task mix (69% loaded) | — | +163.5 ms |

- **Best static:** always-cloud is the best static configuration at every short-task mix, so the gain against it is also the gain against the best static policy.
- **Moderate load alone:** with C2 only, the adaptive policy barely earns back its overhead. Its value comes from heavy load (C3), where the cloud becomes the slowest option.

## PH3. Quality of the int8 split's long answers ([ph3_int8_long_answers.json](ph3_int8_long_answers.json), [ratings](ph3_ratings.json))

- **Overall:** 28 of 40 long answers are identical. The 12 that differ keep a mean ROUGE-L F1 of 0.78 against the lossless answer and diverge at a median of word 20.
- **Rubric classes:** 4 are **B** (same content, different wording) and 8 are **C** (a factual detail changed); none is D.
- **The C changes:**
  - a licence plate ("FX61 GZC" becomes "FX61553");
  - a sign ("EAST BUS" becomes "EAST MILK");
  - a shirt colour (gray becomes black);
  - bread (a bun becomes a bagel);
  - kite and bird colours;
  - added details (stripes; a wet street and a taxi).
- **Rater:** the assistant that wrote the plan, comparing texts without viewing the images. Every pair is in the JSON for a human re-rating.

**Consequence (the plan's rule):**
- **Lossy split wins:** claimed without qualification only for the short task, where int8's answers are identical to lossless in all 80 requests.
- **Long-task int8 wins:** reported as faster at a quality cost (8 of 40 answers with a changed factual detail).
- **Lossless split wins:** unaffected, and they include the long task.

### Human re-rating with the images (3 December 2026)

The thesis author re-rated the 12 differing pairs with the same rubric, looking at each image, in a sheet that hid the assistant's classes until the rating was finished ([ph3_human_ratings.json](ph3_human_ratings.json)). For each pair the author also judged, against the image, which answer is right where the two differ.

| | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| Assistant, text only | 0 | 4 | 8 | 0 |
| Author, with the images | 2 | 4 | 6 | 0 |

- **Agreement:** the two ratings agree on 9 of 12 pairs. The three differences are all milder in the author's rating (C to A, B to A, C to B).
- **Against the image:**
  - both answers are acceptable in 9 pairs;
  - int8 is right and lossless wrong in 1 (`vqa-v2-val2014-393093004-long`);
  - lossless is right and int8 wrong in 1 (`vqa-v2-val2014-577866000-long`, the "EAST BUS" sign read as "EAST MILK");
  - both are wrong in 1 (`vqa-v2-val2014-499388006-long`, the licence plate).
- **Consequence:** six pairs remain class C, so the plan's rule is unchanged: lossy split wins are claimed without qualification for the short task only. The author's rating is the record's rating from now on; the assistant's is kept for comparison.

## PH4. Cloud capacity under multiple clients ([ph4_capacity.json](ph4_capacity.json), [figure](ph4_capacity.svg))

![Mean latency against arrival rate](ph4_capacity.svg)

A model (M/G/1 per configuration, Poisson arrivals, batch size one), fed with measured server times at cloud load C0, two-crop and multi-crop mixed 50/50:

| Task | Cloud capacity (req/s per GPU) | Split capacity (req/s per GPU) | Split faster than cloud above |
| --- | ---: | ---: | --- |
| Short | 4.7 | 9.7–10.2 | 3.3–3.4 req/s at 1 Gb/s; 3.6–3.8 req/s at 200 Mb/s |
| Long | 1.4 | 1.7 | 0.87–0.90 req/s at 1 Gb/s |

On the short task the split needs 46–49% of the cloud's GPU time per request, so a shared GPU serves about twice as many split clients. This queueing effect was out of scope for the protocol (section 4.3, one client) and is a model, not a measurement.

## PH5. Predictor ablations ([ph5_ablations.json](ph5_ablations.json))

The refit on the training units reproduces the frozen calibration's terms exactly.

| Variant | Validation P90 error per configuration | Validation top-1 | Evaluation mean regret | Evaluation top-1 |
| --- | --- | ---: | ---: | ---: |
| `full` (r3 as frozen) | 3.8–11.7% | 96.2% | 2.7 ms | 92.7% |
| `no_crop` | 38–63% | 83.6% | 16.3 ms | 81.7% |
| `window_inf` (bytes ÷ rate + RTT) | identical to `full`: r3's fitted window was already unlimited | 96.2% | 2.7 ms | 92.7% |
| `window_cold` (14.6 KB window) | splits 48–53%, cloud 17% | 86.7% | 4.7 ms | 85.2% |
| `load_blind_cloud` | cloud 184%, splits 48–63% | 72.7% | **65.2 ms** | 74.2% |
| `load_blind_edge` | edge 40% | 87.1% | 9.2 ms | 87.9% |

Median relative regret stays at 0.0% for every variant: most request-cells are won by a wide margin.

## PH6. Tolerance to prediction error ([ph6_error_tolerance.json](ph6_error_tolerance.json), [figure](ph6_error_tolerance.svg))

![Selection regret against added prediction noise](ph6_error_tolerance.svg)

r3's own error spread on these request-cells is 0.058 (standard deviation of log predicted ÷ observed; 0.035–0.092 per configuration).

| Added noise σ | 0 | 0.05 | 0.1 | 0.2 | 0.3 | 0.5 | 0.75 | 1.0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean regret (ms) | 2.7 | 7.1 | 15.5 | 41.6 | 69.9 | 126.6 | 184.1 | 224.1 |
| Mean relative regret | 0.3% | 0.7% | 1.6% | 5.0% | 10.1% | 23.6% | 39.0% | 50.1% |
| Median relative regret | 0% | 0% | 0% | 0% | 0% | 0% | 4.9% | 11.4% |
| Top-1 agreement | 92.7% | 85.6% | 80.3% | 71.2% | 63.6% | 52.1% | 42.5% | 36.5% |

The median relative regret first exceeds the 5% G4 limit at σ = 1.0.

## PH7. Cost of sensing errors in G5 ([ph7_sensing.json](ph7_sensing.json))

1,050 complete G5 requests.

| Term | Mean (ms, 95% CI) |
| --- | --- |
| Total regret `R` | 24.7 (23.6–25.9) |
| Prediction `R_predict` | 1.6 (0.9–2.4) |
| Sensing `R_sense` | 0.2 (0.0–0.5) |
| Execution `R_run` (overhead, run-to-run variation) | 23.0 (22.4–23.6) |

- **Labels:** the edge label was always right. The cloud label was wrong in 2 requests (C0 sensed as C2, 0.19%).
- **By load state:** regret is highest at L1/C2 (42.4 ms: 10.5 ms prediction, 31.9 ms execution), where the loaded edge also slows the decision itself.

## PH8. Extrapolation of the network model ([ph8_extrapolation.json](ph8_extrapolation.json))

| Left out of training | Tested on | P90 error, held-out model | P90 error, full model | Mean regret, held-out → full |
| --- | --- | --- | --- | --- |
| T10, T11 (500 and 1,000 Mb/s) | E04 (750 Mb/s) | 8.0–13.0% | 7.6–13.0% | 4.1 → 4.1 ms |
| T12–T14 (100–150 ms RTT) | E05, E06 | splits 8.9–10.3%, cloud 6.7% | splits 4.1–4.9%, cloud 6.7% | 1.8 → 3.0 ms |

Without the long-RTT links the refit picks a 1 MiB window instead of an unlimited one, and the split's errors double, yet selection is unchanged: the margins between options exceed the added error.

## PH9. The analytical win-condition model ([ph9_analytical_model.json](ph9_analytical_model.json))

The sum of stage medians (edge, coding, server, transport, residual) names the measured winning option in **313 of 316 cells** (99.1%) and in 299 of the 300 outright cells. The three disagreements:

| Cell | Measured winner | Additive model's winner |
| --- | --- | --- |
| T04 long L0/C3, multi-crop | cloud, outright by 12.5 ms | split, by 2.9 ms |
| T11 L1/C3, two-crop | split, not outright | edge, by 0.3 ms |
| V05 L0/C2, multi-crop | edge, not outright | cloud |

The additive model behind the declared scenarios holds; SC3's failure (scenario WE) came from declaring the scenario over both crop classes, not from the model.

## PH10. Statistical robustness ([ph10_robustness.json](ph10_robustness.json))

- **Repetitions:** the winning option from repetition 0 alone equals that from repetition 1 alone in 311 of 316 cells (98.4%):
  - 298 of 300 outright cells;
  - 13 of 16 non-outright cells.
- **Repetition correlation:** request-cell latency between the two repetitions correlates at r = 0.998–0.9996 per configuration (4,520 pairs each).
- **G5 segments:** across the 22 segment positions (each run in three repetitions):
  - the adaptive policy is faster than always-cloud on average at 16, with the CI excluding zero at 13;
  - it is slower with the CI excluding zero at 6, by 20.7–40.9 ms. Four have no cloud load (`cloud-s0`, `cloud-s4`, `mixed-s0`, `mixed-s5`), one is L1/C2 (`mixed-s2`, the largest at 40.9 ms) and one is the slowest link of the rate trace (`rate-s0`, 20 Mb/s under C3). In each the cloud is already the best choice, and the adaptive policy pays its decision overhead.
- **By trace** (mean of segment means):

  | Trace | Adaptive minus always-cloud |
  | --- | ---: |
  | task | −383 ms |
  | rate | −154 ms |
  | mixed | −130 ms |
  | cloud | −98 ms |

## Deviations from the plan

**Wording of the plan.** After the run, one adjective in PH8's question was replaced by "physics-based", because the repository term check (gate X1) forbids the original word. Nothing else in the plan changed; the frozen version is commit `45c7108`, and `inputs.json` records the hash of the edited plan.

**PH4, the long task's client time.** The plan names T11 and T08 for the client-side time. The long task was measured at T04, T06, T10 and T11 only, so it has no T08 cells; its capacity curve uses T11 alone. The short task uses both, as planned.

## How it was made

```bash
.venv/bin/python scripts/analysis/g2v3_posthoc.py \
  --campaign artifacts/g2v3-main/campaign --g5-campaign artifacts/g5v3/campaign \
  --workspace <r3 workspace> --output results/g2v3-posthoc-20261202
```

**Inputs** (hashes in [inputs.json](inputs.json)):
- the main and G5 campaign mirrors;
- from the r3 workspace: the training units, the validation inputs with the sealed targets, the evaluation profiles and the task features (all in the archive's derived tarball);
- the committed G3 candidate calibrations, the G4 decisions and the G5 analysis.

**PH3 ratings:** [ph3_ratings.json](ph3_ratings.json) is read when present. It was written after a first pass had produced the pairs, and the final outputs come from one complete rerun.

**Determinism:** every random draw is seeded (1707), so a rerun reproduces every file byte for byte.

| File | Content |
| --- | --- |
| `ph1_baselines.json` … `ph10_robustness.json` | One per analysis |
| `ph3_ratings.json` | The rubric classes and reasons |
| `ph2_workload_mix.svg`, `ph4_capacity.svg`, `ph6_error_tolerance.svg` | Figures (light and dark), each with its CSV |
| `inputs.json` | Plan, calibration and G4 hashes, and the output list |
| [SHA256SUMS](SHA256SUMS) | Checksums |

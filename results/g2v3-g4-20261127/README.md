# G4 on G2 v3: the frozen r3 selector on the evaluation cells (27 November 2026)

**G4 passed.** The frozen `r3_component` selector's median relative regret is **0.0% in every load state** (limit 5%, SC4). Its mean regret is 2.7 ms against the measured oracle, and it is 61.6 ms faster per request than the best static policy (always-cloud). **SC1 and SC2 pass. SC3 fails** on one of four scenarios: in WE the edge is the oracle choice in 58.75% of attempt pairs, against a 60% threshold.

Rules: [G4 r3 specification](../../docs/predictor-v2/g4-r3-specification.md), frozen as [g4_specification.json](g4_specification.json) (SHA-256 `95bcaad4…548f`, commit `6668728`) before any evaluation cell was profiled. Model: `r3_component`, frozen at G3 ([r3 record](../g2v3-r3-20261127/README.md)).

## Order of operations

1. **`ae6c4d0`:** G4 document, code, tests and [best_static.json](best_static.json). Best static is `cloud/raw_image`, the lowest median over the validation cells (698 ms, against 1,003 ms for int8 and 1,007 ms for the edge).
2. **`6668728`:** the frozen specification. It pins the calibration, the G3 decision, the selection code, the manifest selection record and best static.
3. **Evaluation profiles:** `derive_g2v2_tables.py profiles --splits evaluation --unseal-evaluation` profiled the 72 evaluation sub-blocks (E01–E06). It ran from the `g2v3-freeze` extract through the same path-mapping wrapper as G3 ([evaluation_profiles_index.json](evaluation_profiles_index.json)).
4. **One `run_g4_r3.py evaluate` pass** at 17:40:39 UTC, from commit `6668728`: [evaluation.json](evaluation.json), [evaluation_cells.json](evaluation_cells.json), [decisions.jsonl.gz](decisions.jsonl.gz) (uncompressed SHA-256 `98180a57…0a43e`).

## G4 gate

| Condition | Result |
| --- | --- |
| Median relative regret ≤ 5% in every load state (SC4) | **0.0%** in all seven: L0/C0, L1/C0, L0/C2, L1/C2, L0/C3, L1/C3, L1/Q |
| At least 10 complete blocks | **36 of 36** (660 of 660 request-cells complete) |
| Network holdout | Scored conditions E01–E06 only |
| Safety | 0 decisions with no feasible candidate, 0 unsafe selections, 0 extrapolated predictions selected |
| Consistency | Every decision equals its `predicted_oracle` |

## Selector against the oracle and the baselines

660 complete request-cells. The lossy oracle uses all five configurations; the lossless selector is scored against the lossless oracle.

| Policy | Top-1 | Median relative regret | P90 relative regret | Mean regret, ms (95% CI) | Mean latency, ms |
| --- | ---: | ---: | ---: | --- | ---: |
| **Selector (five)** | **92.7%** | **0.0%** | **0.0%** | **2.7 (1.5 to 4.2)** | **706.2** |
| Lossless selector (four) | 95.5% | 0.0% | 0.0% | 2.0 (0.9 to 3.6) | 707.7 |
| Best static = always-cloud | 72.7% | 0.0% | 29.1% | 64.2 (53.1 to 77.0) | 767.8 |
| Always-int8 | 9.7% | 55.5% | 218.0% | 323.3 (273.1 to 365.9) | 1,026.9 |
| Always-`bf16_zstd` | 0.0% | 66.9% | 280.9% | 404.5 (352.8 to 448.7) | 1,108.1 |
| Always-bf16 | 0.0% | 80.3% | 342.8% | 480.2 (425.0 to 525.1) | 1,183.7 |
| Always-edge | 17.6% | 70.7% | 365.1% | 555.3 (477.3 to 656.2) | 1,258.8 |

**Choices:**
- **Oracle:** cloud 480, edge 116, int8 64.
- **Selector:** cloud 450, edge 120, int8 90.
- **Lossless oracle:** cloud 480, edge 119, bf16 37, `bf16_zstd` 24.
- **Lossless selector:** cloud 470, edge 130, bf16 45, `bf16_zstd` 15.

**Selector minus each baseline** (mean ms per request-cell, 95% CI):

| Baseline | Difference |
| --- | --- |
| Always-cloud (best static) | −61.6 (−74.6 to −50.1) |
| Always-int8 | −320.7 |
| Always-`bf16_zstd` | −401.9 |
| Always-bf16 | −477.5 |
| Always-edge | −552.6 |

Every CI excludes zero.

**By load state (selector):**

| Load state | Request-cells | Top-1 | P90 relative regret | Mean regret, ms | Lossless top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| L0/C0 | 140 | 100% | 0.0% | 0.0 | 100% |
| L1/C0 | 120 | 100% | 0.0% | 0.0 | 100% |
| L0/C2 | 140 | 90.0% | 0.0% | 3.1 | 92.1% |
| L1/C2 | 120 | 83.3% | 1.5% | 2.5 | 98.3% |
| L0/C3 | 60 | 100% | 0.0% | 0.0 | 95.0% |
| L1/C3 | 40 | 65.0% | 6.1% | 25.5 | 65.0% |
| L1/Q | 40 | 100% | 0.0% | 0.0 | 100% |

- **By crop class:** multi-crop has top-1 96.1% and mean regret 2.8 ms; two-crop has 89.4% and 2.5 ms.
- **The weakest load state is L1/C3.** These are the contested short-task cells of N4, where the median regret is still 0.0%.

## Scenario criteria (protocol section 12.3; reported, not gating G4)

**SC1: pass.** Outright cell wins (cell × crop class, paired margin CI above zero): edge 10, cloud 50 and split 8 distinct cells; the threshold is 2 each.

**SC2: pass.** 8 lossless and 8 lossy (int8) outright split wins:

| Cell | Lossless winner, margin (CI) | int8 margin over the runner-up (CI) |
| --- | --- | --- |
| E04 (750 Mb/s) long L0/C3, two-crop | bf16 +332 (328–335) | +346 (343–348) |
| E04 long L0/C3, multi-crop | bf16 +198 (196–201) | +212 (208–216) |
| E03 (175 Mb/s) long L0/C3, two-crop | `bf16_zstd` +253 (244–254) | +294 (293–302) |
| E03 long L0/C3, multi-crop | `bf16_zstd` +107 (105–110) | +156 (151–159) |
| E04 long L0/C2, two-crop | bf16 +101 (95–105) | +114 (110–117) |
| E03 long L0/C2, two-crop | `bf16_zstd` +23 (19–30) | +62 (60–66) |
| E04 short L1/C2, two-crop | bf16 +30 (23–32) | +42 (39–47) |
| E04 short L0/C2, two-crop | bf16 +28 (16–61) over the edge | +42 (29–71) over the edge |

Margins are in ms over the runner-up of another option. The compressed split (`bf16_zstd`) wins at 175 Mb/s and the plain bf16 split at 750 Mb/s, which matches prediction N7's threshold of about 395 Mb/s.

**SC3: fail (3 of 4 scenarios pass).** This is the share of (request ID, repetition) pairs whose oracle choice is the scenario's option:

| Scenario | Evaluation cells | Oracle | Pairs | Option share |
| --- | --- | --- | ---: | ---: |
| WC, cloud | Every C0 cell, 14 cells | Lossy | 520 | **100%** |
| WE, edge | E05 and E06 at L0/C2, short | Lossy | 80 | **58.75%** (edge 47, cloud 32, int8 1) |
| WS1, lossless split | E04 long L0/C3 | Lossless | 20 | **100%** (bf16 14, `bf16_zstd` 6) |
| WS2, split | E03 and E04 long L0/C3 | Lossy | 40 | **100%** (int8 39, `bf16_zstd` 1) |

- **Why WE falls short:** in WE the edge wins both two-crop cells outright: E05 by 126 ms (87–129) and E06 by 196 ms (175–216). On multi-crop, the cloud wins E05 outright by 53 ms (31–97), and E06 is within noise at 16 ms (−15 to 58).
- **The pattern was known:** the test run had already measured that the cloud wins multi-crop cells at C2. The scenario-design (W1) record declared WE over both crop classes. The criterion is reported as failed. Per SC7, nothing is re-declared after the outcome.

## Not in this record

- **Quality (SC6):** comes from the existing evidence. Lossless configurations are token-identical (gate L1, references with 0 mismatches), and int8 passed Q1 and its pooled confirmation. Evaluation-ID VQA accuracy was not rescored here.
- **SC5 and gate G5r3:** belong to G5.

## Files

| File | Content |
| --- | --- |
| [g4_specification.json](g4_specification.json) | The frozen specification |
| [best_static.json](best_static.json) | Best static from the validation cells |
| [evaluation.json](evaluation.json) | Gate, policies, paired differences, breakdowns, safety and SC1–SC3 |
| [evaluation_cells.json](evaluation_cells.json) | Every evaluation cell × crop class in both oracles: winner, runner-up, medians and paired margin with CI |
| [decisions.jsonl.gz](decisions.jsonl.gz) | Every request-cell: inputs, both selectors' predictions and choices, observed latencies and regret |
| [evaluation_profiles_index.json](evaluation_profiles_index.json) | Hashes of the 72 evaluation profiles |
| [SHA256SUMS](SHA256SUMS) | Checksums |

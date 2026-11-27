# G4 on G2 v3: the frozen r3 selector against the measured oracle (predeclared)

**Written 27 November 2026, after G3 and before any evaluation cell (E01–E06) was profiled or opened.**
- **Machine-readable copy:** `results/g2v3-g4-20261127/g4_specification.json`. It pins by SHA-256 every input and the selection code, and its own SHA-256 is recorded in the freeze commit.
- **Evaluation:** `scripts/prediction/run_g4_r3.py evaluate` runs once. It refuses to run if the specification, the code or the calibration differ from what was frozen, or if an evaluation already exists.

**Background:**
- G3 passed and froze `r3_component`: calibration `78328d22…7e5d`, [r3 record](../../results/g2v3-r3-20261127/README.md).
- The [G2 v3 protocol](../protocols/g2-v3-protocol.md) fixes the G4 target in section 12.3 (SC4: median relative regret of at most 5% in every load state, on evaluation cells) and the breakdowns in section 12.4 (per load state and crop class, lossless and lossy oracles separately).
- This document follows the [r2 G4 specification](g4-specification.md) wherever it does not say otherwise. No choice below uses evaluation data.

## Selector

**Decision function:** `scheduler.selector.select` with an explicit candidate set, unchanged:
- **Exclusions:** unavailable, unhealthy and invalid predictions are excluded with a reason.
- **Choice:** the lowest predicted total wins, and the configuration order breaks exact ties: `edge/full`, `cloud/raw_image`, bf16 split, `bf16_zstd` split, int8 split.
- **No outcomes:** no measured outcome enters a decision.

**Prediction:** the frozen `r3_component` total for each configuration, from the request-cell's pre-execution inputs (r3 specification section 3). The network inputs are the pre-sub-block probe.

**Candidate sets:**
- **Primary:** all five configurations. int8 passed Q1 and its phase 6 confirmation (A2 rule 8, A7).
- **Secondary (reported):** the four lossless configurations.

**Constraints:** none. There is no SLA. There is no quality floor beyond Q1 admission. There is no memory budget: the edge model is resident, and no campaign attempt ran out of memory.

## Units, oracle and blocks

- **Unit:** a request-cell, as in G3. Its observed latency per configuration is the median of the successful repetitions. A request-cell is **complete** only if every configuration succeeded in every repetition.
- **Measured oracle:** the configuration with the lowest observed latency, with the same tie order.
  - The **lossy oracle** uses all five configurations and scores the primary selector.
  - The **lossless oracle** uses the four lossless ones and scores the secondary selector.
  - Oracles are used only afterwards, to score decisions.
- **Block:** a cell, meaning one condition × edge load × cloud load × task, measured on the same request IDs by all five configurations. A block is complete if all its request-cells are.
- **Network holdout:** E01–E06 are conditions that neither fitting (T01–T14) nor model choice (V01–V06) used. The evaluator checks that every scored condition is in E and none is in T or V.

## Baselines

- **Static policies:** always-edge, always-cloud, always-bf16, always-`bf16_zstd` and always-int8.
- **Best static:** the configuration with the lowest median request-cell latency over the **validation** cells, with configuration order breaking ties. It is computed from the G3 validation targets, which G3 has already opened, and written to `best_static.json` before the freeze.

## Metrics

For the selector, the lossless selector and every baseline, over complete request-cells:
- **Top-1 agreement:** agreement with the oracle.
- **Regret:** absolute (ms) and relative (% of the oracle latency):
  - the median, P90, mean and maximum;
  - the mean with a cluster-bootstrap 95% CI over request IDs (seed 1707, 2,000 resamples).
- **Paired comparison:** the selector's latency minus each baseline's, as a mean with the same bootstrap.
- **Breakdowns (protocol section 12.4):**
  - selector and lossless selector by load state, by crop class and by load state × crop class;
  - by condition and by cell.
  - Crop class is the r3 input (2-crop: *k* = 2; multi-crop: *k* ≥ 3).

## Scenario criteria evaluated in the same pass (protocol section 12.3)

The evaluation cells are opened once, so SC1–SC3 are scored from the same profiles and reported with G4. They do not gate G4.
- **SC1 and SC2:** the cell winners of protocol section 12.2 on the evaluation cells (`evaluation.cell_winners.evaluate_cells`: per cell × crop class, paired margins, cluster bootstrap seed 1707). Crop classes come from the manifest's selection record, as for gate WR.
  - SC1 passes if edge and cloud each win at least two cells outright in the lossless oracle, and the split wins at least two distinct cells outright in either oracle.
  - SC2 passes if at least one split win is lossless (lossless oracle) and at least one is lossy (an int8 win in the lossy oracle).
- **SC3:** the scenarios that phase 2 kept (W1 record):

  | ID | Option | Evaluation cells |
  | --- | --- | --- |
  | WC | Cloud | C0 at ≥ 15 Mb/s, L0 or L1, short or long |
  | WE | Edge | C2 or C3, L0, short task, at ≤ 15 Mb/s or ≥ 100 ms added RTT |
  | WS1 | Split | Long task, L0/C3, ≥ 500 Mb/s |
  | WS2 | Split | Long task, L0/C3, ≥ 100 Mb/s |

  - WS1 is judged in the lossless oracle; WC, WE and WS2 in the lossy oracle.
  - For each (request ID, repetition) pair of a scenario's cells where every configuration of that oracle succeeded, the oracle choice is the fastest configuration.
  - SC3 passes if, in every kept scenario that has evaluation cells, the scenario's option is the choice in at least 60% of those pairs.
  - A scenario without evaluation cells is reported as not applicable.

## G4 gate

The primary selector (five configurations, lossy oracle) passes G4 if all of these hold:
1. **Median relative regret ≤ 5% in every load state** (SC4), over complete request-cells. The overall median is reported too.
2. **At least 10 complete blocks.**
3. **Network holdout:** every scored condition is in E01–E06.
4. **Safety:** 0 decisions with no feasible candidate, and 0 selections of a configuration that failed an attempt.
5. **Consistency:** every decision equals the minimum over its own logged feasible predictions (`predicted_oracle`).

**What a pass and a fail mean:**
- **A pass** shows that the frozen r3 predictor and selector come within 5% of the measured oracle in every load state, on networks and requests they never saw. Live adaptive selection is G5.
- **A failure** is reported as such. There is no refitting and no retuning after the evaluation pass.

## Order of operations

1. Commit the G4 code, its tests, this document and `best_static.json`.
2. Run `run_g4_r3.py freeze` to write `g4_specification.json`, which records that commit and the code hashes, and commit it. This is the freeze.
3. Derive the evaluation profiles with `derive_g2v2_tables.py profiles --splits evaluation --unseal-evaluation`. As for G3, run it from the `git archive g2v3-freeze` extract through the path-mapping wrapper.
4. Run `run_g4_r3.py evaluate` once.

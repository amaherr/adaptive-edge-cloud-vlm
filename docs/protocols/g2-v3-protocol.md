# G2 v3 protocol: where each execution option wins

**Status: frozen (24 November 2026) at tag `g2v3-protocol`, before any G2 v3 code, data or measurement.** The tag message records this document's SHA-256. Changes are allowed only as dated amendments at the end of this document, written before the data they affect is collected.

G2 v3 is a new protocol, not an amendment of the [G2 v2 protocol](g2-v2-protocol.md). The G2 v2+ campaign on AWS (43,200 measured attempts, with G3, G4 and G5 on top) is its **pilot study**. Its sealed records stay on `main` at commit `58d9674` and under the tags `g2v2plus-campaign`, `g3-passed`, `g4-passed`, `g5-passed` and `final-analysis`. They are cited from there and are not part of this branch's tree.

## 1. Research question

On one pinned vision–language model and one edge/cloud hardware pair, are there **declared, realistic operating scenarios** in which each of the three execution options is the fastest:

- **edge**: the whole model on the edge;
- **cloud**: the image is sent and the whole model runs on the cloud;
- **split**: vision on the edge, the projected visual tensor sent, the language model on the cloud;

and does a per-request adaptive policy choose correctly among them?

The pilot answered the first half only partly. The cloud won 48 of 54 training cells and the edge 6. The split never won: its edge vision stage is slow, and its 1.49–2.99 MB payload travelled on a new, cold TCP connection per request. G2 v3 adds the factors under which the pilot's measured stage times predict a split win (section 5), and declares in advance where each option should lose (section 6).

## 2. Fixed system contract

| Item | Value |
| --- | --- |
| Model | Moondream2, revision `9a7d4024050840e001defacec2b00727e89149e6`, artifact SHA-256 pinned in [moondream2.yaml](../../configs/model/moondream2.yaml) |
| Precision and decoding | BF16 on both GPUs; greedy; `max_new_tokens` 32; batch size 1 |
| Edge | AWS `g6f.2xlarge`: ¼ NVIDIA L4 vGPU (`NVIDIA L4-6Q`, 6,144 MiB), resident weights |
| Cloud | AWS `g6.xlarge`: NVIDIA L4 (23,034 MiB) |
| Placement | One availability zone in `us-east-1`, on-demand instances, one image digest on both hosts |
| Shaping | Classified `tc netem` on experiment traffic only (peer address, ports 5050–5052), on both hosts' egress; added RTT split evenly |
| Transport | Framed TCP with a protocol version bump: **persistent, pre-warmed connections** for every configuration (section 4.1) |
| Correctness | Heterogeneous-GPU correctness, protocol ID `heterogeneous-v3`: every lossless configuration must produce the same tokens as the same GPU's full-model reference (section 9) |

## 3. Requests

### 3.1 Manifest

- **Source:** VQA v2 val2014 questions and annotations (the same pinned files as the pilot), and the official COCO images, verified as JPEG.
- **Candidate order:** section 4.1 of the [G2 v2 protocol](g2-v2-protocol.md) (sort question IDs, shuffle with `random.Random(seed)`, skip excluded questions or images, repeated images and questions without exactly ten annotations), with seed **`6421`**.
- **Excluded:** every question and image in any manifest under `data/manifests/` at commit `58d9674`, so no G2 v3 request was measured or scored before.
- **Crop class:** from the pinned tiling ([geometry.py](../../src/adaptive_vlm/models/moondream/geometry.py)): **2-crop** when either image side, after the 112-pixel margin, is at most 266 pixels (equivalently, at most 378 pixels before it); **multi-crop** otherwise.
- **Size and strata:** 80 short-task requests, 40 two-crop and 40 multi-crop. Walk the candidate order and take the first 40 of each class. If the first 800 candidates cannot fill both classes, import fails; the count can only change by amendment.
- **Location and names:** `data/manifests/vqa_v2_g2v3/`, revision `vqa-v2-val2014-g2v3`, request IDs `vqa-v2-val2014-<question_id>`.

### 3.2 Splits

Within each crop class, request IDs are shuffled with seed **`6421`** and assigned to training, validation and evaluation in that order:

| Split | Short-task IDs | 2-crop / multi-crop | Long-task IDs | 2-crop / multi-crop |
| --- | ---: | ---: | ---: | ---: |
| Training | 40 | 20 / 20 | 20 | 10 / 10 |
| Validation | 20 | 10 / 10 | 10 | 5 / 5 |
| Evaluation (protected) | 20 | 10 / 10 | 10 | 5 / 5 |

Long-task IDs are the first half of each split's short-task IDs per crop class, in the split's shuffled order, with `-long` appended. A request ID is measured only under its own split's conditions.

### 3.3 Prompts (provenance re-established)

The pilot's short prompt (P1, `{question} Answer with a single word or phrase.`) and long prompt (E1, `Describe this image in detail.`) were chosen by predeclared rules on evidence that is not part of this branch. G2 v3 re-runs both rules unchanged on a **new 200-question calibration set**, built by the section 3.1 method with seed **`2612`**, excluding the G2 v3 manifest and every question and image the section 3.1 exclusion covers.

- **Short task:** candidates P0–P3 and the selection rule of the pilot's section 3.4 (best eligible official accuracy *A**, near-best within 1.0 pp, fewest 32-token cap hits, then lowest mean output tokens, then lowest ID; floor *A** ≥ 50.0%; P0 is reference only). The primary score lowercases answers before export; the unchanged score is reported alongside.
- **Long task:** candidates E1–E3 and the rule of the pilot's section 3.5 (eligible with no failure and at least 24.0 mean output tokens; most cap hits, then higher mean output tokens, then lowest ID).
- **Device:** the rules use answers and token counts, not latency, so they may run on any CUDA GPU with the pinned model environment. The device is recorded; it is not a reported testbed.
- **Outcome:** if the rules select P1 and E1, the pilot prompts carry over. If they select others, the selected templates are used and the change is recorded. If a rule selects nothing, an amendment is needed before the manifest is frozen.

## 4. Factors

### 4.1 Configurations

All configurations use persistent connections, opened and warmed before the first measured attempt of a sub-block and kept for the whole sub-block. The warm-up policy (keep-alive transfers, socket options, congestion control) is identical for every configuration and recorded in the plan.

| Configuration | Lossless | Wire payload | Option |
| --- | --- | --- | --- |
| `edge/full` | Yes | None | Edge |
| `cloud/raw_image` | Yes | The JPEG (89–165 KB in the pilot) | Cloud |
| `cloud/jpeg_lossy` | No, gated | A re-encoded JPEG; fairness control for the lossy splits | Cloud |
| `distributed/projected/synchronous` | Yes | bf16 tensor, 2.99 MB | Split |
| `distributed/projected/bf16_zstd` | Yes | bf16, byte-plane split + zstd; size measured in phase 3 | Split |
| `distributed/projected/int8` | No, gated | int8 tensor, 1.49 MB | Split |
| Best compact codec | No, gated | At most 150 KB | Split |
| Second compact codec (optional) | No, gated | At most 150 KB; only if two codecs pass Q1 | Split |

`distributed/projected/prompt_first` is retired: in the pilot it never differed measurably from the synchronous split. int8 passed the pilot's quality rule but is not lossless; it counts as a lossy, quality-gated configuration.

### 4.2 Network conditions (26)

Rate in Mb/s / added RTT in ms. Validation and evaluation conditions lie inside the training ranges.

| Split | IDs | Conditions |
| --- | --- | --- |
| Training (14) | T01–T14 | 5/20, 15/20, 25/20, 45/20, 80/20, 150/20, 300/20, 100/5, 200/5, 500/5, 1000/5, 45/100, 100/100, 25/150 |
| Validation (6) | V01–V06 | 10/20, 60/20, 120/5, 400/5, 80/100, 50/150 |
| Evaluation (6) | E01–E06 | 20/20, 35/20, 175/5, 750/5, 150/100, 100/150 |

A condition passes the pilot's live checks: iperf3 receiver rate within ±20% of the target in both directions, echo RTT within max(5 ms, 20%) of the unshaped baseline plus the added RTT, and zero netem drops before and after each sub-block. Rates of 300 Mb/s and above are verified in the phase 6 preflight; if the pair cannot sustain 1,000 Mb/s within ±20%, the highest verified rate replaces it (and 750 Mb/s by the same rule), fixed before the pilot.

### 4.3 Load states

| Level | Definition |
| --- | --- |
| L0 | No edge load |
| L1 | The pilot's edge load: in-process generator, 256 MiB working set, 1 ms busy / 10 ms idle, 8 MiB kernels ([aws_levels_v1.json](../../configs/edge_load/aws_levels_v1.json)) |
| C0 | No cloud load |
| C2 | The pilot's heavy cloud load: 512 MiB worker, 20 ms busy / 0 ms idle ([levels_v1.json](../../configs/cloud_load/levels_v1.json)); about 3.3× the unloaded cloud server time |
| C3 | A heavier cloud load, **defined by a system target only**: added cloud penalty twice C2's, so the short-task `cloud/raw_image` server-time median is **5.0–6.0×** the C0 median |
| Q | Tenant load: real Moondream tenant processes sharing the cloud GPU without batching, at a declared utilization of **50 ± 5%** NVML GPU utilization over 60 s with no other load |

**C3 calibration** (phase 8, on the cloud, unshaped, edge idle, 20 short-task calibration requests per candidate): candidates in this order: (a) one worker, 1,024 MiB, 20/0 ms; (b) two 512 MiB workers, 20/0 ms each; (c) one worker, 2,048 MiB, 20/0 ms. C3 is the first candidate whose median is inside the band. If none is, an amendment is needed before any C3 data is collected. C3 is never re-chosen because of which configuration wins.

**Q calibration** (phase 8, same setup): the tenant count (1 or 2) and think time are chosen to meet the utilization target, smallest tenant count first. Q is crossed with L1 only (section 7).

A FIFO queue gives every configuration the same wait and cannot by itself make the split win a single request. Multi-client queueing (an M/G/1 estimate puts always-cloud at 615 ms at 3.0 req/s and 1,012 ms at 3.5 req/s, against about 650–660 ms for always-split) is out of scope for G2 v3 and belongs to an optional multi-client G5 run.

### 4.4 Tasks

- **Short:** the selected short prompt; official VQA scoring.
- **Long:** the selected long prompt; 32-token answers; timed only.

## 5. Win scenarios (positive predictions)

Each margin is predicted from the pilot's stage medians with an additive win-condition model. The split beats the cloud if and only if the edge vision time plus the split's extra transfer time is less than the cloud server time it saves. The split beats the edge if and only if the split's transfer time plus its cloud server time is less than the edge's time after vision. These are predictions, frozen now; the measured winners decide.

| ID | Option | Scenario | Predicted margin over the runner-up | Basis |
| --- | --- | --- | --- | --- |
| WC | Cloud | C0, any link ≥ 15 Mb/s, L0 or L1, short or long | 252–1,016 ms | Measured in the pilot: 48 of 54 training cells |
| WE | Edge | C2 or C3, L0, short task, link ≤ 15 Mb/s or added RTT ≥ 100 ms | 164–380 ms at C2; about 500 ms at C3 | Measured at C2; extrapolated at C3 |
| WS1 | Split, lossless (bf16, warm) | Long task, L0/C3, ≥ 500 Mb/s | About 190 ms on multi-crop; more on 2-crop | Pilot long-task medians and measured load slopes |
| WS2 | Split, lossy (int8) | Long task, L0/C3, ≥ 100 Mb/s | About 135 ms on multi-crop | Same |
| WS3 | Split, lossy (int8) | Long task, 2-crop, C2, ≥ 100 Mb/s | About 70 ms | 130 ms compute advantage against about 60 ms extra transfer |
| WS4 | Split, lossy (codec ≤ 150 KB) | Short task, 2-crop, L1/C2, ≥ 80 Mb/s | About 55 ms | What-if on 212 of 288 pilot requests; needs a codec that passes Q1 |
| WS5 | Split, lossless (bf16, warm) | Short task, 2-crop, L1/C2, ≥ 500 Mb/s | 17–40 ms | What-if; thin margin |

Phase 2 keeps a scenario in the declared set only if its predicted margin is at least **3× the predictor's P90 error and at least 50 ms** (section 10). WS5 is expected to fail that rule and is kept as a contested scenario judged by regret, not by winner.

## 6. Boundary and negative predictions

| ID | Prediction | Basis |
| --- | --- | --- |
| N1 | The split never wins a multi-crop cell at C0, at any link up to 1 Gb/s | Its compute is 368 ms behind the cloud's at L0/C0 |
| N2 | The edge never wins a long-task cell | Edge long task 3.4–5.1 s; cloud at L0/C3 about 3.0 s (decode assumed to slow from 17 to about 47 ms/token); smallest margin about 400 ms |
| N3 | The edge wins every short-task L0/C3 cell | Edge about 1,000 ms against about 1,500 ms cloud and ≥ 1,250 ms split |
| N4 | L1/C3 short-task cells are contested (margins under 100 ms) | Edge, cloud and split all near 1.4–1.5 s; judged by regret |
| N5 | C3 adds about twice C2's cloud penalty, the split pays about half of the cloud's, and the edge is unchanged within ±20 ms | Pilot load effects: +606 / +305 ms at C2 |
| N6 | On warm links, int8 beats the bf16 split by the payload saved ÷ rate, within 10% | Pilot: within 5% on cold links |
| N7 | `bf16_zstd` beats bf16 only below the threshold rate where coding time is less than bytes saved ÷ rate | Threshold computed in phase 3, before the pilot |

If a split scenario fails in the main run after passing the pilot gate, it is reported as is: per-request overheads (serialization, codec, connection) then vary more than the additive model assumes.

## 7. Main campaign design

### 7.1 Blocks

| Block | Load states | Conditions | Requests per condition (training / validation / evaluation) |
| --- | --- | --- | --- |
| Short, core | L0/C0, L0/C2, L1/C0, L1/C2 | All 26 | 40 / 20 / 20 |
| Short, extended | L0/C3, L1/C3, L1/Q | T02, T04, T06, T09, T10, T11; V03, V04; E03, E04 | 40 / 20 / 20 |
| Long | L0/C0, L0/C2, L0/C3 | T04, T06, T10, T11; V03, V04; E03, E04 | 20 / 10 / 10 |

A **cell** is one condition × load state × task × crop class. Each request runs every configuration back to back in a per-request seeded order, for **two repetitions** (0 and 1), as in the pilot.

### 7.2 Size (seven configurations)

| Block | Calculation | Measured attempts |
| --- | --- | ---: |
| Short, core | (14×40 + 6×20 + 6×20) × 4 loads × 7 × 2 | 44,800 |
| Short, extended | (6×40 + 2×20 + 2×20) × 3 loads × 7 × 2 | 13,440 |
| Long | (4×20 + 2×10 + 2×10) × 3 loads × 7 × 2 | 5,040 |
| **Total** | | **63,280** |

An eighth configuration adds about 9,000 attempts. At the pilot's pace (43,200 attempts in 22–23 h), the main run is about 35–38 h of instance time.

### 7.3 Order

- Sub-blocks: one cell's requests for one repetition. The sub-block order is shuffled with seed **`8231`**, with the pilot's constraint that a cell's two sub-blocks are never adjacent.
- Within a sub-block: one excluded warm-up per configuration; the split's request IDs in a per-sub-block seeded order; for each request, every configuration in a per-request seeded order.

## 8. Validity gates

A sub-block is valid only if:

1. it passes the section 4.2 network checks before and after, with zero netem drops;
2. the `heterogeneous-v3` reference was verified at campaign preflight;
3. every planned attempt has a record, with at most 1% failed attempts and fewer than three consecutive failures;
4. at L0, the edge never runs out of memory and NVML used memory stays below the limit recorded at the freeze;
5. at L1, the edge-load generator was verified running at the first and last request snapshots;
6. **cloud load:** in a C2 or C3 sub-block, every cloud-bound response reports the worker alive with a heartbeat younger than 5 s; in any other sub-block, none does;
7. **tenant load:** in a Q sub-block, every tenant is alive and the achieved utilization over the sub-block is within the section 4.3 band; in any other sub-block, no tenant runs;
8. **rate:** at 300 Mb/s and above the achieved iperf3 rate is within ±20% of the target, as at every rate;
9. **warm transport:** every measured attempt of a remote configuration ran on an already-open, warmed connection.

An invalid sub-block is rerun whole. A dataset with an invalid sub-block left is not G2 v3.

## 9. Quality

- **Lossless:** every lossless configuration is token-identical to the same GPU's full-model reference (`heterogeneous-v3`), checked on every row.
- **Lossy (gate Q1):** on the validation request set and the section 3.3 calibration questions, a lossy configuration is admitted only if:
  1. official VQA accuracy is within 1.0 pp of lossless, scored both unchanged and lowercased;
  2. at least 95% of answers are identical to lossless after stripping whitespace and case-folding;
  3. a compact codec's payload is at most 150 KB.
- The selector may choose a lossy configuration only if Q1 admitted it. Lossless and lossy oracles are reported separately.

## 10. Scenario selection and gates before the main run

| Gate | Phase | Passes when |
| --- | --- | --- |
| P0 | 0 | This protocol is committed, hashed and tagged `g2v3-protocol` |
| X1 | 1 | The repository check of section 14 passes; CI is green (ruff, strict mypy, ≥ 80% coverage); the r2 and oracle tests pass with the moved helpers |
| W1 | 2 | The win-region simulator reproduces at least 95% of the pilot's measured cell winners on E01–E05; every option, the split included, has a scenario with a predicted margin ≥ 3× the predictor's P90 error and ≥ 50 ms |
| L1 | 3 | Every lossless configuration is token-identical to the full model; warm 3 MB transfers beat cold ones at 20 ms RTT |
| Q1 | 4 | Section 9 |
| S1 | 5 | The r3 predictor specification is hashed and frozen before any fit |
| C1 | 6 | Every load generator passes its liveness check; rates are within ±20% up to the highest declared rate; the section 3.3 rules are executed and the manifest is frozen |
| R1 | 7 | A mixed loopback rehearsal with every configuration, codec and load generator completes with 0 correctness mismatches (engineering check, never reported as a testbed) |
| WR | 8 | Section 11 |

**Decision after W1.** If no split scenario reaches the margin rule, the scenarios are redesigned before more code is written, by amendment.

## 11. Pilot and win-region gate (WR)

- Calibrate C3 and Q to their section 4.3 targets.
- Measure every declared scenario: 2–3 cells each × 20 requests × 2 repetitions × all configurations (about 3,000–4,000 attempts), on training request IDs only.
- **Gate WR:** edge, cloud and split each win at least one pilot cell, with a paired 95% CI on the margin over the runner-up that excludes zero (section 12.2). The target is one lossless and one lossy split win.
- **One adjustment round.** If the split fails WR, one predeclared adjustment is allowed, within these ranges only, in this order: rate up to the highest verified rate (at most 1 Gb/s); C3 up to the top of its band (6.0×); long task in place of short. The affected scenarios are then re-measured once.
- Then the grid is frozen in `configs/campaigns/` and tagged `g2v3-freeze`. If the split still fails, the main run goes ahead and the negative result is reported.
- Pilot data are never pooled with main-campaign data, except the predeclared equivalence check of section 12.4.

## 12. Analysis plan

### 12.1 Latency

For each cell and configuration: median, p90 and the bootstrap 95% CI of the median end-to-end latency, resampling request IDs (seed **`1707`**, 2,000 resamples).

### 12.2 Winners and margins

- **Option of a configuration:** section 4.1.
- **Cell winner:** the configuration with the lowest median. The **runner-up** is the best configuration of a *different option*.
- **Paired margin:** for each (request ID, repetition), the runner-up's latency minus the winner's. The margin is the median of these differences; its 95% CI comes from a cluster bootstrap over request IDs (seed `1707`, 2,000 resamples).
- **Outright win:** the CI's lower bound is above zero.
- **Lossless and lossy:** the lossless oracle uses lossless configurations only. The lossy oracle uses every admitted configuration, `cloud/jpeg_lossy` included. A lossless split win is a win in the lossless oracle; a lossy split win is a win by a lossy split configuration in the lossy oracle.

### 12.3 Success criteria

| ID | Criterion |
| --- | --- |
| SC1 | Edge, cloud and split each win at least **two evaluation cells outright** |
| SC2 | At least one split win is lossless and at least one is lossy |
| SC3 | In each option's declared scenario cells (section 5), that option is the per-request oracle choice in at least **60%** of attempts |
| SC4 | G4: median relative regret of at most **5%** in every load state, on evaluation cells |
| SC5 | G5: the adaptive policy beats the best static policy with a 95% CI that excludes zero, and selects all three options during the traces |
| SC6 | Quality: lossless configurations are token-identical to the full model; every lossy configuration used passed Q1 |
| SC7 | No outcome tuning: scenarios are defined by system targets (rate, RTT, load slowdown, task, crop class), declared here, and never changed after seeing which option wins, except by the one section 11 adjustment round |

Every criterion is reported whether it passes or fails.

### 12.4 Prediction and selection

- **Isolation:** anything fitted uses training cells only. Validation cells are opened once, for G3. Evaluation cells stay sealed until the selector is frozen, for G4.
- **G3 (r3):** fitted on G2 v3 training data only, under a specification frozen at gate S1 with terms for crop count, codec bytes and time, warm network, C3 and tenant load. The pilot's compute terms may be pooled only if a predeclared equivalence check on shared cells passes (stage medians within 5%).
- **G4:** per load state and crop class, with lossless and lossy oracles reported separately.
- **G5:** live traces through all three win regions: cloud-load steps C0 → C2 → C3, task switches short ↔ long, rate ramps up to the highest verified rate, and image streams that change crop class. Gate G5r3 is SC4 and SC5 together.
- **r3-final** is refitted on all G2 v3 data as the deployment artifact and is not used for any reported number.

### 12.5 Reporting

Crossover maps with all three win regions, per crop class and task; bytes on the wire and cloud GPU time per configuration; lossless and lossy wins separately; every N prediction with its measured outcome.

## 13. Budget and stop rule

- **Ceiling:** USD 150 for all G2 v3 AWS work (pilot, main campaign, G5), with alerts at USD 60, 100 and 130 and a Budgets action that **stops both instances at USD 140**. The pair cost about USD 1.28/h on demand in the pilot; the main run is about USD 50 of instance time.
- **Pace check:** after the pilot, the main campaign's time is projected from the pilot's measured time per sub-block. If it exceeds **45 h**, the L1/Q block is cut first (about 4,500 attempts; every win scenario stays), then the projection is repeated. A further cut needs an amendment.
- **Hard stop:** if the stop action fires, or the campaign exceeds 50 h of instance time, collection stops at the last valid sub-block. A partial grid is not G2 v3: it is reported as incomplete, with the sub-blocks it holds.

## 14. Repository check (gate X1)

The branch holds no trace of the earlier, non-AWS testbed. The check runs over every tracked file (`git ls-files`) with the case-insensitive pattern:

```text
physical|RTX 3050|2070|laptop|WDDM|WSL
```

It is implemented as a test, so CI enforces it on every push. A match is allowed only under this list:

1. **This document,** which defines the check, and the test that implements it.
2. **Data content:** inside JSON and JSONL files, string values under the keys `question`, `prompt`, `references`, `answer`, `answers`, `multiple_choice_answer`, `output_text` and `text`. VQA questions and answers are about the images ("Is this a desktop, or laptop computer?") and are never edited.
3. **Numbers:** `2070` that is part of a longer number or digest, that is, adjacent to a digit, a letter or a decimal point.
4. **The pilot manifest, until gate C1:** the tokens `physical_vqa_v2` (its directory and file stem) and `vqa-v2-val2014-physical-v2` (its revision). Gate C1 removes that manifest, its configs and these two allowances, since the G2 v3 manifest supersedes it.

Nothing else is allowed. Git history and existing tags are not rewritten or deleted: tags and archive hashes on `main` depend on them.

## Amendments

### A1: warm-up policy, N7 threshold and the L1 transfer check (24 November 2026, phase 3, before any G2 v3 measurement)

1. **Warm-up policy** (section 4.1), the same for every configuration:
   - protocol version 2: each configuration keeps its own persistent connection(s) for the whole sub-block (`ConnectionPool`);
   - a new connection sends one 1 MiB warm-up transfer before its first request, and is opened during the sub-block's excluded warm-up attempt, so no measured attempt opens a connection;
   - `TCP_NODELAY` and `SO_KEEPALIVE` on every client connection;
   - `net.ipv4.tcp_slow_start_after_idle = 0` on both hosts. With the Linux default of 1, a connection idle for longer than its retransmission timeout restarts slow start when it next sends, and in the interleaved order each configuration is idle for seconds between its requests. The restart happens at the moment of sending, so the congestion window read before a request cannot reveal it. The setting is therefore checked at campaign preflight (gate C1) and recorded in the plan;
   - no change to the initial congestion or receive window, and the kernel's default congestion control (`cubic`); `initcwnd`, `initrwnd` and BBR are not used.
2. **Gate 9 evidence** (section 8): every measured attempt of a remote configuration records `network_connection_reused` (it must be true) and, on Linux, the congestion window, slow-start threshold, smoothed RTT and RTO read before sending.
3. **N7 threshold.** `bf16-planes-zstd-v1` at zstd level 3 codes the 120 pilot short-task tensors to a median of 2,122,614 bytes (ratio 0.711, all bit-exact), saving 863,370 bytes, with 9.5 ms to encode and 2.7 ms to decode on the development host. The development-host threshold is **564 Mb/s**: `bf16_zstd` is predicted to beat the bf16 split below it. The codec times are measured again on the campaign hosts in the phase 8 pilot, before the grid is frozen, and N7 is evaluated against the threshold recomputed from those times.
4. **Gate L1 transfer check.** "Warm 3 MB transfers beat cold ones at 20 ms RTT" needs netem, which the development host cannot run without an interactive password. The check (`scripts/network/warm_transfer_check.py --netem-delay-ms 10`) runs in the phase 7 loopback rehearsal or, at the latest, on the AWS pair before any phase 8 pilot measurement. Gate L1 is complete only when it passes.

### A2: lossy codec candidates and the phase 4 quality screen (24 November 2026, before any lossy codec was implemented or run)

1. **Tensor layout.** The 729 projected tokens are a row-major 27 × 27 grid, and the language model's attention mask fixes the image prefix at 1 + 729 positions. A codec that sends fewer tokens must therefore restore 729 on the cloud: pooled tokens are replicated back to the cells they cover.
2. **Building blocks.**
   - `pca<k>`: projection onto the top `k` principal components (of 512 stored) of the projected features, then reconstruction. Mean and basis are fitted once, in float32, on the 60 pilot short-task training images (43,740 vectors). They are stored in the repository and bound by SHA-256.
   - `pool196`: 2 × 2 average pooling of the 27 × 27 grid with ceiling at the edges (14 × 14 = 196 tokens).
   - `int8`: per-row symmetric with one fp16 scale per row (the pilot's int8). `int4`: per-group symmetric, groups of 32 values along each row, one fp16 scale per group.
   - `zstd`: lossless zstd (level 3) over the coded bytes. It does not change quality and is applied only where a candidate's size requires it.
3. **Compact candidates** (at most 150,000 bytes for every request, zstd included where named): `pca128-int8`, `pca256-int4`, `pca256-int8-zstd`, `pca512-int4-zstd`, `pool196-pca512-int8`, `pool196-pca256-int8`.
4. **Diagnostics, never admitted as compact:** `int8` (the pilot's), `int4`, `pool196`, `pca256`, `pca512`. They show what each building block costs on its own.
5. **`cloud/jpeg_lossy` candidates:** the image re-encoded with Pillow at JPEG quality 75, 50 and 30, same pixel size, sent through the unchanged cloud path. The control is the lowest quality that passes the quality criteria.
6. **Screen data.** The pilot's 200-question calibration set with prompt P1 (`data/manifests/prompt_calibration/p1.jsonl`). It is disjoint from the PCA fitting images and, by section 3.1, from every G2 v3 request. Each answer is scored with the pinned official evaluator (GT-Vision-Lab/VQA `a013f00`, PyPy 2.7), unchanged and lowercased, against lossless on the same device.
7. **Selection rule.** A candidate passes if:
   - its official VQA accuracy is within 1.0 pp of lossless, unchanged and lowercased;
   - at least 95% of its answers are identical to lossless after stripping whitespace and case-folding;
   - for a compact candidate, every coded payload is at most 150,000 bytes.

   Passing compact candidates are ranked by median payload size, then by identical-answer share. The first is the "best phase 4 codec" and the second the optional eighth configuration (section 4.1). If none passes, the compact scenario WS4 is dropped, and the int8 and lossless long-task scenarios carry the split.
8. **Confirmation.** Section 9's gate Q1 is applied again to the kept codecs and the JPEG control on the G2 v3 calibration set and validation requests, once phase 6 has built them. A codec that fails there is dropped before the phase 8 pilot.

### A3: configuration space, sensing and the r3 freeze (25 November 2026, phase 5, before any G2 v3 measurement)

1. **Configuration space.** Gate Q1 admitted no compact codec and no `cloud/jpeg_lossy` quality ([phase 4 record](../../results/g2v3-lossy-codecs-20261124/README.md)), so by A2 rules 5 and 7 the main campaign has five configurations (section 4.1): `edge/full`, `cloud/raw_image`, `distributed/projected/synchronous`, `distributed/projected/bf16_zstd` and `distributed/projected/int8`. Each carries its quality floor in the configuration registry: the first four are lossless (token-identical to the full model); int8 is gated by the A2 rule (within 1.0 pp official VQA, at least 95% identical answers) and must pass its A2 rule 8 confirmation. `distributed/projected/prompt_first` has no execution path any more; its ID is kept only so the pilot predictor can read pilot records.
2. **Size** (section 7.2 with five configurations): 32,000 short-core, 9,600 short-extended and 3,600 long attempts, **45,200** in all. Section 7.2's estimate of 35–38 h for seven configurations scales to about 25–27 h of instance time.
3. **Sensing** (section 12.4, G5). The cloud server reports `queue_length` (model requests waiting or in service) with every health response and every inference response, and its GPU sample adds `gpu_compute_processes`. The sensor exposes the queue length, the compute-process count and the GPU's used memory, and accepts ordered level rules for C3 and Q, checked before the C2 power rule. Their thresholds are fixed on training data by r3 section 9. One client sends one request at a time, so every measured attempt's `server_queue_at_arrival` is expected to be 0; a nonzero value is reported with its sub-block.
4. **Profile fields.** Every profile row adds `codec_encode_ms` and `codec_decode_ms` (int8 quantization or codec coding, and its inverse on the server) and `server_queue_at_arrival`.
5. **Gate S1.** The r3 specification, [docs/predictor-v2/r3-specification.md](../predictor-v2/r3-specification.md), is frozen with SHA-256 `d6b93b8a10c79982fd6ba1b869cce2044502bf316a34ec07a039d89719596660`.

### A4: loads, fast links, requests and gate C1 (25 November 2026, phase 6, before any G2 v3 measurement)

1. **C3 candidates** (section 4.3) are in [levels_v3.json](../../configs/cloud_load/levels_v3.json) in their declared order. Candidate (b) runs two identical workers; each writes its own heartbeat, and in rule 6 of section 8 "the worker alive" means every worker alive. C3 becomes a level only when phase 8 copies the first candidate inside the band into the file.
2. **Tenant load Q** (section 4.3):
   - **Tenants:** each is a separate process holding the pinned Moondream2 on the cloud GPU. It serves requests through the cloud's raw-image path, one at a time, never batched, and waits a think time between them.
   - **Tenant requests:** the tenants cycle through the section 3.3 calibration questions with the selected short prompt, so they never touch a measured request.
   - **Calibration** (phase 8, as section 4.3 declares): the tenant count is 1, then 2. For each count, the think time is the one that brings the 60 s NVML utilization, with no other load, into the 50 ± 5% band. Search ranges are in [levels_v3.json](../../configs/tenant_load/levels_v3.json).
   - **Rule 7 per sub-block:** during a sub-block, the inference server's own requests also count in NVML utilization, so utilization over the whole sub-block cannot isolate the tenants. A Q sub-block therefore checks utilization once the tenants run and before its benchmark starts: the mean NVML utilization over the level's 60 s window, with nothing else on the GPU, must be inside the band. During the sub-block, every cloud-bound response must report every tenant alive, with a heartbeat younger than 5 s. In any other sub-block, no response may report a live tenant.
3. **Fast links** (section 4.2): every declared rate from 300 Mb/s up (300, 400, 500, 750 and 1,000 Mb/s) is shaped once at campaign preflight with 5 ms added RTT and checked with the section 4.2 live checks. A failing rate stops the preflight. Its replacement by the highest verified rate is made in the grid and recorded before the pilot, never by the supervisor.
4. **Warm-link setting** (A1 rule 1): campaign preflight reads `net.ipv4.tcp_slow_start_after_idle` on both hosts and refuses to start unless both are 0.
5. **Grid:** [aws_grid_g2v3.json](../../configs/profiles/aws_grid_g2v3.json) declares the section 7 design: 26 conditions, 316 sub-blocks and 45,200 measured attempts with five configurations. Phase 8 calibrates C3 and Q into it, and it is frozen in `configs/campaigns/` after gate WR.
6. **Manifest executed** (section 3.1). The candidate order (seed `6421`, 800 candidates) excludes the 420 questions and images of the 13 VQA manifests under `data/manifests/` at `58d9674`, read through `git show`. Walking it filled both strata from the first **279 candidates**: 40 two-crop and 40 multi-crop requests (37 with 9 crops, 3 with 10). The images came from the official COCO bucket and were verified as JPEG.
   - [vqa_v2_g2v3.jsonl](../../data/manifests/vqa_v2_g2v3/vqa_v2_g2v3.jsonl): 80 requests, prompt P1, revision `vqa-v2-val2014-g2v3`, SHA-256 `3aff15c4fcdf2d500b6fcad4929c580d6c452d2b812ba3678fd4353eeac79c6d`.
   - [vqa_v2_g2v3_long.jsonl](../../data/manifests/vqa_v2_g2v3/vqa_v2_g2v3_long.jsonl): 40 requests, prompt E1, SHA-256 `5ae00f2d76e7198f9c3f72cf2f2f1181801f6cb04d98821cf65489716e5d6b33`.
   - **Splits** (section 3.2): [vqa_split_v3.json](../../configs/evaluation/vqa_split_v3.json) holds 40/20/20 requests, half 2-crop in every split (SHA-256 `a6d88cf8…2019`). [vqa_split_v3_long.json](../../configs/evaluation/vqa_split_v3_long.json) holds 20/10/10, with 10/5/5 of them 2-crop (SHA-256 `a09f04a5…df1d`).
   - **Model contract:** unchanged (`e7ef0180…94aa1`). The campaign configs are [aws_vqa_v3.yaml](../../configs/experiments/aws_vqa_v3.yaml) and [aws_vqa_v3_long.yaml](../../configs/experiments/aws_vqa_v3_long.yaml), with protocol version 2.
7. **Prompt rules executed** (section 3.3). The calibration set has 200 questions (seed `2612`), excluding the same manifests and the 80 G2 v3 requests.
   - **Device and path:** the rules ran on the development host's CUDA GPU, which is not a reported testbed. The full model does not fit that GPU, so vision and language ran in separate processes on the projected-feature split. That path is token-identical to the full model on the same device.
   - **Short rule:** **P1** is selected at **80.75%** official accuracy, lowercased (54.75% unchanged). P2 scored 79.30% and P3 73.80%, both more than 1.0 pp below P1, so P1 is the only near-best template. P0 (reference only) scored 4.25%. No short template hit the 32-token cap.
   - **Long rule:** **E1** is selected; it reached the cap on all 200 answers. E2 and E3 reached it on 171 each (means 30.61 and 29.81 tokens). All three were eligible, with no failures.
   - **Outcome:** the pilot prompts carry over unchanged. The record is [results/g2v3-requests-20261125](../../results/g2v3-requests-20261125/README.md).
8. **Gate C1 removal** (section 14 item 4). The pilot manifest, its experiment configs and splits, the pilot AWS grids and their campaign settings are removed from this branch. The repository check no longer allows the pilot tokens. All of these files remain on `main` at `58d9674`, and the phase 3 and 4 scripts read the pilot requests from there.

### A5: the integration rehearsal and gate R1 (25 November 2026, phase 7, before any G2 v3 measurement)

1. **Rehearsal design** (section 10, R1). [rehearsal_grid_g2v3.json](../../configs/profiles/rehearsal_grid_g2v3.json) runs the real supervisor over loopback, without shaping, on the development host:
   - the fake model behind a protocol-version-2 `adaptive-server`;
   - all five configurations, so every codec on the wire;
   - every load generator as a real process: the edge load (L1), C2, C3 with two workers, and two tenants (Q);
   - the short and long tasks, in 10 sub-blocks and 215 measured attempts.

   The loads run on the CPU; the edge-load worker now accepts a CPU device. A CI test runs the same grid with stand-in cloud and tenant loads ([test_g2v3_rehearsal.py](../../tests/campaign/test_g2v3_rehearsal.py)).
2. **Injected faults:**
   - the supervisor is hard-killed mid-sub-block, then resumes;
   - one of the two C3 workers is killed;
   - one of the two tenants is killed;
   - protocol-level tests drop a connection mid-tensor in either direction, send an unknown codec and a codec mismatch, and let the cloud state go stale ([test_g2v3_faults.py](../../tests/transport/test_g2v3_faults.py)).

   Each fault must fail its attempt or invalidate its sub-block, leave the server serving, and show in the record.
3. **Gate R1:** every sub-block ends valid; every row's outputs match the same request's outputs in its task's unloaded sub-block, under the campaign's correctness rules (`bf16_zstd` against the bf16 split, int8 against its own control), with **0 mismatches**; and no load process outlives the run.
4. **Stale sensing** (G5): the sensing file may set `max_cloud_state_age_s`. A decision whose cloud state is older is marked `stale_state`. It keeps the last sensed level, and the G5 analysis counts these decisions.
5. **Netem and the A1 rule 4 check:** the development host cannot run `tc` without an interactive password, so the rehearsal is unshaped. The warm-versus-cold transfer check of gate L1 therefore runs on the AWS pair before any phase 8 pilot measurement, as A1 rule 4 allows.
6. **Gate R1 executed** (25 November 2026): **passed**.
   - **Campaign:** completed, with all 10 sub-blocks valid and 215 measured attempts.
   - **Faults:** the hard-killed supervisor resumed without gaps or duplicates. The killed tenant and the killed C3 worker each invalidated their sub-block, which was rerun valid.
   - **Correctness:** **0 mismatches** against the reference runs, and no stray process.
   - **Load settings:** CPU load workers use one thread, and the rehearsal's C2 and C3 levels run at 25% duty so the host's other processes still start.

   The record is [results/g2v3-rehearsal-20261125](../../results/g2v3-rehearsal-20261125/README.md).

### A6: the phase 8 pilot, calibration procedures and the WR rule (25 November 2026, before any G2 v3 measurement on AWS)

1. **Pilot grid** (section 11): [aws_pilot_grid_g2v3.json](../../configs/profiles/aws_pilot_grid_g2v3.json), on training conditions and training request IDs only. The 20 request IDs are the training IDs that have a long twin (10 two-crop, 10 multi-crop). The cells by scenario:
   - **WC:** T04 and T09 at L0/C0.
   - **WE:** T02 and T12 at L0/C2, and T02 at L0/C3.
   - **WS1 and WS2:** the long task at L0/C3 on T06, T10 and T11.
   - **Checks:** T10 at L0/C3, L1/C3 and L1/Q, for N3, N4 and the tenant load.

   With every loaded cell's C0 twin, the grid has 20 cells and 40 sub-blocks: **4,000 measured attempts** at two repetitions. Pilot data are discarded afterwards (section 11).
2. **C3 calibration** (section 4.3) is `calibrate_g2v3_loads.py c3`. Each level gets one warm-up request, then 20 P1 calibration requests through `cloud/raw_image` on a warm connection. Its statistic is the median of `server_total_ms`. The levels are C0 first, then C3a, C3b and C3c until one is in the 5.0–6.0× band.
3. **Q calibration** (section 4.3, A4) is `calibrate_g2v3_loads.py tenants`. It tries one tenant, then two, with think-time ranges of 0–2,000 ms and 0–4,000 ms. Each probe starts the tenants, reads the 60 s utilization and stops them. Within a count:
   - **Bounds first:** it probes the shortest and the longest think time.
   - **Too few tenants:** if the shortest stays below the band, it moves on to the next count.
   - **Range wrong:** if the longest stays above the band, the search stops; an amendment is then needed.
   - **Otherwise:** up to six probes halve the range.
4. **Gate WR** is evaluated per cell and crop class by section 12.2 ([cell_winners.py](../../src/adaptive_vlm/evaluation/cell_winners.py)).
   - **Edge and cloud** count an outright win in the lossless oracle.
   - **The split** counts a lossless split win in the lossless oracle, or an int8 win in the lossy oracle.
   - **Pass rule:** WR passes when all three options have at least one. The target, one lossless and one lossy split win, is reported but not gated.
   - **Adjustment:** if the split fails, the section 11 adjustment round applies, in its declared order.
5. **Before the pilot:** A2 rule 8 confirms int8 with the pinned model on the G2 v3 calibration questions and validation requests (quality only), the warm-versus-cold transfer check of A1 rule 4 runs, and every rate from 300 Mb/s up is verified (A4 rule 3).
6. **Budget** (section 13): the AWS budget is cumulative from 1 November 2026 and already holds the pilot study's spend. Let P be the actual spend read from Cost Explorer before phase 8 starts. The budget is then P + 150 USD, with alerts at P + 60, P + 100 and P + 130, and the stop action at P + 140. The Terraform variables for this are documented in the stacks' `terraform.tfvars.example`.

### A7: how the int8 confirmation is judged (25 November 2026, written before its answers were scored)

A2 rule 8 confirms int8 on "the G2 v3 calibration set and validation requests". On the 20 validation requests alone, one changed answer moves accuracy by up to 5 pp, far beyond the 1.0 pp criterion. Gate Q1's criteria (section 9) are therefore applied to the **pooled 220 questions**: the 200 calibration questions with prompt P1, and the 20 validation requests. Each set is also reported on its own, but the pooled result decides. The answers come from the projected-feature split on the cloud's L4. Lossless and int8 run on the same tensors, are scored with the pinned official evaluator unchanged and lowercased, and are compared answer by answer after stripping whitespace and case-folding.

### A8: calibration, gate WR and the freeze (26 November 2026, after the phase 8 pilot, before any main-campaign measurement)

1. **C3 = candidate C3b:** two 512 MiB workers at 20/0 ms. The cloud's short-task server-time median rises to 5.43× C0 (1,476 against 272 ms). C3a reached 3.58×, and C3c was not tried. The level is in [levels_v3.json](../../configs/cloud_load/levels_v3.json).
2. **Q = one tenant with a 187.5 ms think time:** 52.8% NVML utilization over 60 s. The level is in [levels_v3.json](../../configs/tenant_load/levels_v3.json).
3. **Rates:** every declared rate verified both ways, 992.7 Mb/s at the 1,000 Mb/s target, so section 4.2's fallback does not apply.
4. **Gate WR passed on the first round:** outright wins for the edge (7 cells), the cloud (26) and the split (6, both lossless and int8, all on the long task at L0/C3). The adjustment round of section 11 is not used. The record is [results/g2v3-pilot-20261126](../../results/g2v3-pilot-20261126/README.md).
5. **Pace** (section 13): the pilot ran about 1,590 attempts per hour, so the main campaign projects to about 28 h. Nothing is cut.
6. **Freeze:** the main grid is [g2v3_grid.json](../../configs/campaigns/g2v3_grid.json), a copy of `configs/profiles/aws_grid_g2v3.json` that pins this protocol's SHA-256, this amendment included. The calibrated levels are committed with it. The main run uses an image built from the freeze commit, tagged `g2v3-freeze`, and its digest is recorded in the campaign plan.

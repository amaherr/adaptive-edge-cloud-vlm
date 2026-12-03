# G2 v3: deviations, negative results and limitations

One register of everything in G2 v3 that changed after a rule was frozen, that failed a predeclared criterion, or that limits what the results show. Every item links to the record that holds the evidence. The [protocol](g2-v3-protocol.md) and its amendments A1–A8 (inside the protocol), [A9](g2-v3-amendment-a9.md) and [A10](g2-v3-amendment-a10.md) are the rules; this file only collects their consequences. Unlike those frozen documents, it uses the documentation's terms: the earlier G2 v2+ run is the **test run**, "pilot" means the main run's own pilot (gate WR), and steps are named as in [the experiment](../experiment.md#how-the-main-run-was-carried-out).

## 1. Changes after a rule was frozen

Every change was made before the data it governs was measured or opened. None was made after seeing an outcome it could favour.

| # | What changed | When, and before what | Why | Record |
| --- | --- | --- | --- | --- |
| D1 | **Smaller configuration space.** No compact codec, no `cloud/jpeg_lossy` control. Full-width int4 is not a configuration | Codec screen and configuration space, before any G2 v3 measurement (A2 rule 7, A3) | No compact codec and no lossy-JPEG control passed gate Q1. int4 passed but at 840 KB is far above the 150 KB compact limit | [lossy codecs](../../results/g2v3-lossy-codecs-20261124/README.md), [configuration space](../../results/g2v3-configuration-space-20261125/README.md) |
| D2 | **WS4 dropped; WS3 and WS5 not kept** as declared scenarios (still measured, judged by regret) | Scenario design (gate W1), before the pilot | WS4 needs a compact codec (D1); WS3 and WS5 did not clear the 3 × P90-error and 50 ms margin rule | [scenario design](../../results/g2v3-scenario-design-20261124/README.md) |
| D3 | **Probe-age limit 7,200 s, not 3,600 s,** in the r3 dataset contract | Before any validation outcome was read (G3) | Validation sub-block `V02-L0-r0` was stopped by the 14 h watchdog 13 s after its network probe and resumed 1 h 41 min later. Its pre and post probes agree (59.56 / 59.55 Mb/s, 20.43 / 20.48 ms) | [r3 record](../../results/g2v3-r3-20261127/README.md) §1 |
| D4 | **Path-mapping wrapper** for the partition derivation | G3, before any fit | The campaign stored container paths (`/app/…`). The wrapper maps them onto an unmodified `g2v3-freeze` extract at runtime, without administrator rights on the workstation | [derive_wrapper.py](../../results/g2v3-r3-20261127/derivation/derive_wrapper.py) |
| D5 | **C3 sensing reads GPU process count,** not GPU power (r3 specification §9) | A9, before any G5 measurement | On training, C2 and C3 draw the same power (65.7–72.2 vs 65.4–72.3 W). The frozen power rule reads 40.6% of C2 and 64.9% of C3 correctly; process count reads all four levels 100% (C0 97.6%, the same as the frozen rule) | [A9](g2-v3-amendment-a9.md) §2, [sensing template](../../configs/g5/g2v3_sensing_template.json) |
| D6 | **Edge-probe threshold 24.13 ms** (max-margin), not the A4 rule's 22.85 ms | A10, after the calibration's no-go and before the G5 pilot | The A4 threshold fell inside an upper cluster of unloaded probes (12 of 60 at 23.0–23.1 ms); the loaded probes start at 25.15 ms | [A10](g2-v3-amendment-a10.md) |
| D7 | **G5 adds condition G01** (1,000 Mb/s, 5 ms) through G5 copies of the split files | A9, before any G5 measurement | The rate ramp must reach the highest verified rate (1,000 Mb/s), which is a training condition only | [A9](g2-v3-amendment-a9.md) §3 |
| D8 | **Two start-up retries** added after the main campaign: a missing iperf3 summary and a CUDA device not visible at start | Committed before G5 (`4c8c921`); the main campaign ran without them | Each failure stopped the main campaign once and cleared on a plain restart | [campaign record](../../results/g2v3-campaign-20261127/README.md), [G5 record](../../results/g2v3-g5-20261128/README.md) |
| D9 | **G5 references built across two images** with the same `src/` and packages | G5 setup | A concurrent image build pruned the first image mid-way; the verifier compares source hashes and package versions, which match | [G5 record](../../results/g2v3-g5-20261128/README.md) |
| D10 | **Budget:** USD 180 with alerts at 60, 110 and 150 and the instance stop at USD 165, instead of A6 rule 6's P + 150 (stop at P + 140, with P = USD 67.88) | Testbed setup, before the pilot | The account owner's choice: a tighter ceiling, about USD 97 before the stop | [testbed record](../../results/g2v3-phase8-setup-20261125/README.md) |

## 2. Predeclared criteria that failed or held only in part

| # | Criterion | Result | Record |
| --- | --- | --- | --- |
| F1 | **SC3, scenario WE:** the edge is the per-attempt oracle choice in ≥ 60% of WE pairs (evaluation cells) | **Failed:** 58.75% (47 of 80). The edge wins both two-crop cells outright; the cloud wins multi-crop at C2 (E05 outright by 53 ms; E06 within noise). Over all splits, WE's option wins 18 of 22 cells; all 4 misses are multi-crop at C2 | [G4 record](../../results/g2v3-g4-20261127/README.md), [final analysis](../../results/g2v3-final-analysis-20261201/README.md) |
| F2 | **Pooling check with the test run** (r3 §1, "pilot pooling"): test-run and G2 v3 compute medians within 5% in every shared group | **Failed:** 5 of 28 groups (short-task, two-crop) differ by 6.4–8.5%. r3 was fitted on G2 v3 only, as predeclared | [r3 record](../../results/g2v3-r3-20261127/README.md) §2 |
| F3 | **N4:** L1/C3 short-task cells are contested (margins under 100 ms) | **Failed in 7 of 20 cells,** all on slow links (15–150 Mb/s: T02, T04, T06, V03), where the edge leads by 102–357 ms | [final analysis](../../results/g2v3-final-analysis-20261201/README.md) |
| F4 | **N6:** int8 beats bf16 by payload saved ÷ rate, within 10% | **Holds up to 150 Mb/s only:** 238 of 316 cells overall. At faster links int8 saves less than the formula (65% of it at 1 Gb/s), because a fixed per-request cost remains | same |
| F5 | **N7:** `bf16_zstd` beats bf16 only below about 395 Mb/s | **94% consistent** (298 of 316); 10 of the 18 exceptions are at 400 Mb/s, right at the threshold | same |
| F6 | **Edge-probe calibration** under the A4 rule | **No-go**; replaced by A10 (D6) | [A10](g2-v3-amendment-a10.md) |

## 3. Operational events (no effect on validity)

Every one ended in a valid sub-block or segment, and none changed a measurement:
- **Main campaign:**
  - four Q sub-blocks at L1 needed their second attempt, with tenant utilization 43.6–44.9% against the 45% floor;
  - the 14 h watchdog stopped both hosts after an expired AWS login;
  - one benchmark failed with no CUDA device visible at start-up, and a second with the same exit code (very likely the same cause);
  - one iperf3 run returned no summary.
- **G5:** one SSM timeout while starting the C3 load.

All are in the [campaign](../../results/g2v3-campaign-20261127/README.md) and [G5](../../results/g2v3-g5-20261128/README.md) records.

## 4. Limitations of what G2 v3 shows

- **One model, one hardware pair:** Moondream on an L4-6Q vGPU edge (`g6f.2xlarge`) and an L4 cloud (`g6.xlarge`) in one AWS region. Absolute crossovers move with other models and GPUs.
- **Emulated networks:** rate and RTT come from netem on a single VPC link, with no loss, jitter or cross-traffic.
- **Synthetic loads:** cloud load comes from synthetic GPU workers (C2, C3) and from real Moondream tenants without batching (Q). Edge load is an in-process GPU generator (L1).
- **One request at a time, from one client:** queueing and multi-client effects are out of scope (protocol §4.3).
- **Tasks:** short VQA answers (quality-scored) and 32-token long answers (timed only), on 80 VQA v2 val2014 requests in a 40/20/20 split.
- **Quality:**
  - lossless configurations are token-identical everywhere;
  - int8 is identical on all 80 short answers;
  - int8 differs from lossless on 12 of 40 long-task answers, which are not quality-scored. A post-hoc rating ([PH3](../../results/g2v3-posthoc-20261202/README.md#ph3-quality-of-the-int8-splits-long-answers-ph3_int8_long_answersjson-ratings)) finds that 6 of them change a factual detail (the author's rating with the images; 8 in the assistant's earlier text-only rating), so lossy split wins are claimed without qualification for the short task only;
  - there is no lossy configuration smaller than 1.5 MB.
- **Adaptive overhead:** sensing and selection take about 21 ms per request (G5). Where the cloud is already best, the adaptive policy is slower than always-cloud by that much.
- **Sensing rules are tied to this testbed:** the C3 and Q rules read process count and GPU memory, which identify this testbed's load generators. A deployment needs sensing calibrated to its own tenants.

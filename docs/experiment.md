# The experiment: where edge, cloud and split each win

What the project set out to show, why the main run was designed the way it was, how it was carried out step by step, and what it found. The binding rules are in the [G2 v3 protocol](protocols/g2-v3-protocol.md); this page explains them and ties them to the records.

**Two runs on AWS:**

| | Test run (G2 v2+) | Main run (G2 v3) |
| --- | --- | --- |
| When | 18–21 November 2026 | 24 November – 1 December 2026 |
| Role | First end-to-end run on the AWS pair; showed the adaptive pipeline works and where the split cannot win | The thesis experiment: realistic scenarios where every option should win, then adaptive selection among them |
| Size | 43,200 measured requests, 196 sub-blocks | 45,200 measured requests, 316 sub-blocks |
| Outcome | Cloud wins 48 of 54 training cells, edge 6, **split never**; G3, G4 and G5 passed | **Cloud, edge and split all win**; G3, G4 and G5 passed; six of seven success criteria |
| Records | At commit `58d9674` (tags `g2v2plus-campaign` to `final-analysis`) | [`results/`](../results/) on `main` (tags `g2v3-*`) |

> **Terms in older documents.** The frozen protocols and specifications (and the result records where they quote them) call the test run "the pilot" or "the pilot study", and number the main run's steps as phases 0–11. On this page and in the rest of the documentation, "pilot" means only the main run's own short pilot before its campaign (gate WR), and each step is named by what it did. The [step table](#how-the-main-run-was-carried-out) maps the two.

## Contents

- [Research question](#research-question)
- [What the test run showed](#what-the-test-run-showed)
- [The win-condition model](#the-win-condition-model)
- [What changed for the main run](#what-changed-for-the-main-run)
- [Declared scenarios and predictions](#declared-scenarios-and-predictions)
- [Design of the main run](#design-of-the-main-run)
- [How the main run was carried out](#how-the-main-run-was-carried-out)
- [Results](#results)
- [Cost and teardown](#cost-and-teardown)

## Research question

Can a system that senses the current network and load state, predicts the latency of every way of running one vision–language model, and picks the fastest per request, beat any fixed choice, **in conditions where each option (edge, cloud or split) is genuinely the best somewhere?**

Success was defined before any main-run data existed (protocol section 12.3):

| ID | Criterion |
| --- | --- |
| SC1 | Edge, cloud and split each win at least two evaluation cells outright (paired 95% CI on the margin over the runner-up excludes zero) |
| SC2 | At least one lossless and one lossy split win |
| SC3 | In each declared scenario, its option is the per-request oracle choice in at least 60% of attempts |
| SC4 | G4: median relative regret ≤ 5% in every load state |
| SC5 | G5: the adaptive policy beats the best static policy (CI excludes zero) and uses all three options |
| SC6 | Lossless configurations token-identical; lossy ones pass the quality gate (official VQA within 1.0 pp, ≥ 95% identical answers) |
| SC7 | No outcome tuning: scenarios defined by system targets and declared before the pilot |

## What the test run showed

The test run measured five configurations of Moondream2 on the same AWS pair, with edge load (L0/L1) and cloud load (C0/C2), on links up to 200 Mb/s, over cold TCP connections. The cloud won 48 of 54 training cells (margins 252–1,016 ms), the edge 6 (164–380 ms), and **the split never won**. The predictor (r2) reached a validation P90 error of 1.4–6.0%, G4 a median regret of 0.00%, and the live policy (G5) was 118 ms (11.5%) faster than always-cloud: the pipeline worked, but only ever had to choose between two options.

## The win-condition model

The split wins only when both inequalities hold. The first is the hard one on this hardware pair:

```latex
\text{split beats cloud} \iff t^{E}_{vision} + \left(T_{net}(D_{split}) - T_{net}(D_{jpeg})\right) < t^{C}_{server,cloud} - t^{C}_{server,split}
```

```latex
\text{split beats edge} \iff T_{net}(D_{split}) + t^{C}_{server,split} < t^{E}_{full} - t^{E}_{vision}
```

In words: the split must save more cloud server time than it costs in edge vision plus extra transfer, and its transfer plus remaining cloud time must be less than what the edge would spend after vision.

Measured medians from the test run (training cells, short task):

| Image type (share of training requests) | Load | Edge vision (ms) | Cloud server, full (ms) | Cloud server, split (ms) | Edge full (ms) | Split compute against cloud compute |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Multi-crop, e.g. 640×480 (48 of 60) | L0/C0 | 547 | 271 | 92 | 1,006 | 368 ms behind |
| Multi-crop | L0/C2 | 543 | 883 | 398 | 1,002 | 58 ms behind |
| Two-crop, e.g. 500×375 (12 of 60) | L0/C0 | 133 | 138 | 92 | 584 | 87 ms behind |
| Two-crop | L0/C2 | 133 | 663 | 396 | 581 | **134 ms ahead** |
| Two-crop | L1/C2 | 201 | 664 | 399 | 878 | **64 ms ahead** |

Three facts follow:
- **Crop count decides the edge's vision cost:** vision is about 4× cheaper on two-crop images. Crop class is therefore a factor of every cell in the main run.
- **Cloud load is what makes splitting pay:** C2 costs the full cloud pipeline about 606 ms but the split only about 305 ms, because the split moves vision off the loaded GPU.
- **The payload is what stopped the split:** the int8 tensor is 1.49 MB against an 89–165 KB JPEG, and every request opened a new TCP connection, paying slow start on the larger payload.

Per-stage edge/cloud ratios at L0/C0 are about 2.8× for the vision encoder, 5× for image prefill and 9× for decoding (151 against 17 ms per token): the edge is relatively best at vision, so vision-on-edge is the right split point.

**Could a lossless split win at all?** A what-if with measured compute and a warm-connection network model said yes, but narrowly: two-crop images, a loaded cloud and at least 500 Mb/s (for example 23 of 24 requests at L1/C2 and 500 Mb/s; 0 of 24 at 200 Mb/s). Multi-crop images on an unloaded cloud could not win at any link speed, because the split's compute alone is 58–368 ms behind the cloud's.

## What changed for the main run

Each change targets one term of the model; none changes a model output.

| Change | Term it targets | Evidence it works |
| --- | --- | --- |
| **Persistent, pre-warmed TCP connections** for every configuration (protocol version 2) | Slow start on the 3 MB tensor | Gate L1: at 20 ms RTT a warm 3 MB transfer took 27.3 ms against 167.9 ms cold ([testbed record](../results/g2v3-phase8-setup-20261125/README.md)) |
| **Faster links:** up to 1 Gb/s (26 conditions, 5–1,000 Mb/s) | Transfer time | Every rate verified live at each preflight |
| **Heavier cloud load C3** (added penalty twice C2's), **and a real tenant load Q** | Cloud server time | C3 calibrated to 5.43× the unloaded server time; Q to 52.8% GPU utilisation |
| **A long-answer task** (32 tokens) | Decoding, where the edge is weakest | The edge drops out; the cloud loses most under load |
| **Lossless coding of the bf16 tensor** (byte planes + zstd, ratio 0.711) | Payload size | New configuration `bf16_zstd`; bit-exact |
| **Lossy compact codecs** (≤ 150 KB) screened | Payload size | None passed the quality gate; scenario WS4 dropped |
| **Crop class as a cell factor** | Edge vision cost | Two-crop and multi-crop cells reported separately |

## Declared scenarios and predictions

Each scenario names the option that should win, with a margin predicted from test-run stage times by a win-region simulator ([`evaluation/win_region.py`](../src/adaptive_vlm/evaluation/win_region.py)). A scenario was **kept** only if its predicted margin was at least three times the predictor's P90 error and at least 50 ms (gate W1).

| ID | Option | Scenario | Predicted margin | Kept |
| --- | --- | --- | --- | --- |
| WC | Cloud | C0, link ≥ 15 Mb/s | 252–1,016 ms | yes |
| WE | Edge | C2 or C3, L0, short task, link ≤ 15 Mb/s or added RTT ≥ 100 ms | 164–380 ms at C2, about 500 ms at C3 | yes |
| WS1 | Lossless split | Long task, L0/C3, ≥ 500 Mb/s | about 190 ms | yes |
| WS2 | Lossy split (int8) | Long task, L0/C3, ≥ 100 Mb/s | about 135 ms | yes |
| WS3 | Lossy split | Long task, two-crop, C2, ≥ 100 Mb/s | about 70 ms | no (margin rule) |
| WS4 | Compact lossy split | Short task, two-crop, L1/C2, ≥ 80 Mb/s | about 55 ms | dropped (no codec passed) |
| WS5 | Lossless split | Short task, two-crop, L1/C2, ≥ 500 Mb/s | 17–40 ms | no (margin rule) |

Seven boundary and negative predictions (N1–N7) were frozen too, for example that the split never wins a multi-crop cell without cloud load and the edge never wins a long-task cell, so the wins could not be cherry-picked (protocol section 6).

## Design of the main run

| Factor | Levels |
| --- | --- |
| Configurations | `edge/full`, `cloud/raw_image`, `distributed/projected/synchronous` (bf16), `…/bf16_zstd`, `…/int8` |
| Network | 26 conditions of rate (Mb/s) / added RTT (ms): training T01–T14, validation V01–V06, evaluation E01–E06 (below) |
| Edge load | L0 (none), L1 (in-process GPU load) |
| Cloud load | C0, C2, C3, Q |
| Task | Short (VQA answers, quality-scored), long (32-token answers, timed only) |
| Requests | 80 VQA v2 questions, 40/20/20 training/validation/evaluation, half two-crop and half multi-crop images |

| Split | Conditions (Mb/s / ms) |
| --- | --- |
| Training | 5/20, 15/20, 25/20, 45/20, 80/20, 150/20, 300/20, 100/5, 200/5, 500/5, 1000/5, 45/100, 100/100, 25/150 |
| Validation | 10/20, 60/20, 120/5, 400/5, 80/100, 50/150 |
| Evaluation | 20/20, 35/20, 175/5, 750/5, 150/100, 100/150 |

| Block | Load states | Conditions |
| --- | --- | --- |
| Short, core | L0/C0, L0/C2, L1/C0, L1/C2 | all 26 |
| Short, extended | L0/C3, L1/C3, L1/Q | 10 (T02, T04, T06, T09, T10, T11, V03, V04, E03, E04) |
| Long | L0/C0, L0/C2, L0/C3 | 8 (T04, T06, T10, T11, V03, V04, E03, E04) |

The blocks give 158 combinations of condition × load state × task. Each is measured in two repetitions, one **sub-block** each (316 sub-blocks), and reported per crop class, which makes 316 **cells** (the protocol's cell includes the crop class). Within a sub-block, every request runs all five configurations back to back in a per-request seeded order, after one warm-up per configuration, so each request has its own measured oracle. The sub-block order is shuffled with seed 8231.

## How the main run was carried out

Every step ended in a gate, and nothing was measured before the rule that governs it was frozen and committed.

```mermaid
flowchart LR
    subgraph D["Design, no AWS · 24–25 Nov"]
        direction TB
        P0["Protocol freeze<br/>P0"] --> X1["Repository check<br/>X1"] --> W1["Scenario design<br/>W1"] --> L1["Lossless transport<br/>L1"] --> Q1["Lossy codec screen<br/>Q1"] --> S1["Configuration space,<br/>r3 freeze · S1"] --> C1["Requests and loads<br/>C1"] --> R1["Integration rehearsal<br/>R1"]
    end
    subgraph M["Main campaign on AWS · 25–27 Nov"]
        direction TB
        WR["Testbed, calibration,<br/>pilot · WR"] --> G2["Main campaign<br/>G2v3"]
    end
    subgraph E["Evaluation · 27–28 Nov"]
        direction TB
        G3["Predictor r3<br/>G3"] --> G4["Offline selection<br/>G4"] --> G5["Live adaptation<br/>on AWS · G5r3"] --> RF["r3-final"]
    end
    subgraph W["Wrap-up · 1 Dec"]
        direction TB
        FA["Final analysis<br/>SC1–SC7"] --> AR["Archive and<br/>teardown"]
    end
    D --> M --> E --> W
```

| Step | Date (2026) | Old phase | What happened | Gate result | Record |
| --- | --- | --- | --- | --- | --- |
| Protocol freeze | 24 Nov | 0 | Research question, factors, scenarios, predictions, success criteria, analysis plan and budget frozen before any data | P0 passed (tag `g2v3-protocol`) | [protocol](protocols/g2-v3-protocol.md) |
| Repository check | 24 Nov | 1 | Traces of an earlier, abandoned testbed removed; a CI test keeps them out | X1 passed, enforced on every CI run | [test](../tests/test_repository_terms.py) |
| Scenario design | 24 Nov | 2 | Simulator reproduced the test run's 22 of 22 evaluation winners; margins computed per scenario | W1 passed: cloud 112, edge 12, split 4 qualifying cells | [record](../results/g2v3-scenario-design-20261124/README.md) |
| Lossless transport | 24 Nov | 3 | Persistent connections, warm-up exchange, the byte-plane + zstd codec | L1 passed (bit-exact, ratio 0.711; warm transfer checked on AWS) | [record](../results/g2v3-transport-20261124/README.md) |
| Lossy codec screen | 24–25 Nov | 4 | Pooling, int4, PCA and JPEG candidates screened for quality and size | Q1: no compact codec passed; int8 re-confirmed (98.5% identical) | [record](../results/g2v3-lossy-codecs-20261124/README.md) |
| Configuration space and r3 freeze | 25 Nov | 5 | Five configurations recorded; r3 specification hashed before any main-run data | S1 passed | [record](../results/g2v3-configuration-space-20261125/README.md) |
| Requests and loads | 25 Nov | 6 | 80-request manifest, splits and long task; prompt rules re-run; C3 workers and tenant load built | C1 passed (code and data); live checks moved to the AWS preflight | [record](../results/g2v3-requests-20261125/README.md) |
| Integration rehearsal | 25 Nov | 7 | The full supervisor over loopback with every configuration, codec and load, plus injected faults | R1 passed: 10/10 sub-blocks valid, 0 mismatches | [record](../results/g2v3-rehearsal-20261125/README.md) |
| AWS testbed, calibration and pilot | 25–26 Nov | 8 | Testbed rebuilt from Terraform; references, int8 confirmation, warm-transfer check; C3 and Q calibrated; a 4,000-attempt pilot over every scenario | WR passed: split 6, edge 7, cloud 26 pilot cells; grid frozen (tag `g2v3-freeze`) | [testbed](../results/g2v3-phase8-setup-20261125/README.md), [pilot](../results/g2v3-pilot-20261126/README.md) |
| Main campaign | 26–27 Nov | 9 | 45,200 measured attempts, about 25 h of instance time over two sessions | G2v3 passed: 316 of 316 sub-blocks valid | [record](../results/g2v3-campaign-20261127/README.md) |
| Predictor r3 | 27 Nov | 10 | Partitions derived, r3 fitted on training cells, validated once on sealed targets | G3 passed: P90 3.8–11.7%, top-1 96.2% | [record](../results/g2v3-r3-20261127/README.md) |
| Offline selection | 27 Nov | 10 | Frozen selector against the measured oracle on the evaluation cells | G4 passed: 0.0% median regret in all seven load states | [record](../results/g2v3-g4-20261127/README.md) |
| Live adaptation | 27–28 Nov | 10 | 66 trace segments with the live r3 policy as a sixth placement | G5r3 passed: 176 ms faster than always-cloud | [record](../results/g2v3-g5-20261128/README.md) |
| r3-final | 28 Nov | 10 | r3 refitted on all main-run data as the deployment model | stable against the frozen r3 | [record](../results/g2v3-r3-final-20261128/README.md) |
| Final analysis | 1 Dec | 11 | Scorecard, quality, winners, costs, predictions, figures | six of seven criteria pass | [record](../results/g2v3-final-analysis-20261201/README.md) |
| Archive and teardown | 1 Dec | — | Data mirrored and verified, tarballs restore-tested, every AWS resource destroyed | — | [record](../results/archive-g2v3-20261201/README.md) |

Every change made after a rule was frozen, and every failed criterion, is in the [deviations register](protocols/g2-v3-deviations.md).

## Results

| Criterion | Result |
| --- | --- |
| SC1 | **Pass:** edge 10, cloud 50, split 8 evaluation cells won outright |
| SC2 | **Pass:** 8 lossless and 8 lossy split wins |
| SC3 | **Fail on one scenario:** WC, WS1 and WS2 100%; WE 58.75% against 60% (the cloud wins multi-crop images at C2) |
| SC4 | **Pass:** 0.0% median regret in every load state; 61.6 ms faster than the best static configuration |
| SC5 | **Pass:** 176 ms (12.6%) faster than always-cloud (95% CI 161–194 ms), 2.65% median regret; cloud 404, edge 330, split 316 choices |
| SC6 | **Pass:** official VQA identical for all five configurations; int8 identical on all 80 short answers |
| SC7 | **Pass, with disclosure** |

- **Who wins where (all 316 cells, lossy oracle):** cloud 216, edge 63, split 37. The cloud wins without cloud load and under tenant load; the edge wins the short task under heavy cloud load (C3); the split wins the long task under C3 and two-crop requests at C2 on fast links.
- **What the split costs and saves:** 9–26× the bytes of the raw image, but only 40–49% of the cloud's server time on the short task.
- **Predictions:** N1, N2, N3 and N5 hold; N4 fails in 7 of 20 cells; N6 holds up to 150 Mb/s; N7 is 94% consistent.

The full tables and the six thesis figures are in the [final analysis](../results/g2v3-final-analysis-20261201/README.md).

## Post-hoc analyses

After the final analysis, ten exploratory analyses ran once from a [plan](protocols/g2-v3-posthoc-plan.md) committed before any of them ([record](../results/g2v3-posthoc-20261202/README.md)). They change no preregistered result. What they add:

- **Load sensing is what matters.** On the evaluation cells, a network-blind lookup by load state, task and crop class matches the r3 selector, and the simpler `r3_additive` model is 0.7 ms better. Every policy that ignores cloud load does no better than always-cloud. Without its cloud-load terms, r3's regret rises from 2.7 to 65 ms.
- **The gain depends on how often the cloud is loaded.** With the 21 ms decision overhead counted, adaptation pays once the cloud is loaded 15% of the time (with C3 among the loads); with moderate C2 load only, it needs 82%.
- **int8's long answers change content.** Of the 12 long answers int8 alters, 6 change a factual detail (a licence plate, a sign, a colour) in the author's rating with the images; against the image, int8 introduced an error the lossless answer did not have in 1 of 40. Lossy split wins are therefore claimed without qualification for the short task only; the lossless split's wins, long task included, are unaffected.
- **The split doubles a shared GPU's capacity** (model): about 10 split requests per second against 4.7 cloud requests on the short task, and the split becomes faster than always-cloud above about 3.3 requests per second per GPU.
- **Selection is robust:**
  - it tolerates about three times r3's own prediction error before mean relative regret reaches 5%;
  - sensing errors cost 0.2 ms of G5's 24.7 ms mean regret, against 23 ms for executing the decision;
  - the network model extrapolates to unseen fast links;
  - the additive win-condition model names the measured winner in 313 of 316 cells;
  - the two repetitions agree on the winner in 98.4% of cells.

## Cost and teardown

The main run cost USD 52.41 before tax (24–30 November), within the USD 180 ceiling; the whole project, both runs and tax included, USD 127.62. After the archive was verified, every AWS resource was destroyed on 1 December 2026 ([archive record](../results/archive-g2v3-20261201/README.md), [infrastructure](infrastructure.md#cost-control-and-actual-cost)).

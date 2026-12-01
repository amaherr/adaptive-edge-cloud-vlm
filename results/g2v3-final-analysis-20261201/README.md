# G2 v3 final analysis (phase 11, 1 December 2026)

The protocol's analysis plan (section 12) applied to the complete G2 v3 main campaign. Covered here: the success criteria SC1–SC7, quality, cell winners in both oracles, the costs of each configuration (bytes on the wire and cloud server time), every N prediction and win scenario, and the thesis figures.

Sources: the [main campaign](../g2v3-campaign-20261127/README.md) (316 valid sub-blocks, 45,200 attempts), [G3](../g2v3-r3-20261127/README.md), [G4](../g2v3-g4-20261127/README.md) and [G5](../g2v3-g5-20261128/README.md). Every change after freezing and every negative result is listed in the [deviations register](../../docs/protocols/g2-v3-deviations.md).

## Success criteria (protocol section 12.3)

| ID | Criterion | Result | Evidence |
| --- | --- | --- | --- |
| SC1 | Edge, cloud and split each win ≥ 2 evaluation cells outright | **Pass:** edge 10, cloud 50, split 8 | G4 |
| SC2 | ≥ 1 lossless and ≥ 1 lossy split win | **Pass:** 8 lossless, 8 int8 (evaluation cells) | G4 |
| SC3 | In each kept scenario, its option is the per-attempt oracle choice in ≥ 60% (evaluation cells) | **Fail:** WC 100%, WS1 100%, WS2 100%, **WE 58.75%** | G4; register F1 |
| SC4 | G4 median relative regret ≤ 5% in every load state | **Pass:** 0.0% in all seven | G4 |
| SC5 | G5: faster than the best static policy (CI excludes zero), and selects all three options | **Pass:** −176 ms per request (−194 to −161); cloud 404, edge 330, split 316 | G5 |
| SC6 | Lossless configurations token-identical; every lossy one used passed Q1 | **Pass** | Quality, below |
| SC7 | No outcome tuning | **Pass, with disclosure:** scenarios are defined by system targets, and every change came before the data it governs | Register section 1 |

**Gates:** G3, G4 and G5r3 all passed. With SC3 failing on one scenario, the roadmap's "Wins are consistent" goal is met for three of the four kept scenarios.

## Quality ([quality/](quality/))

**Official VQA accuracy** (pinned evaluator, lowercased answers; unchanged answers in brackets). The figures are identical for all five configurations in each split:

| Split | Requests | Every configuration |
| --- | ---: | --- |
| Training | 40 | 72.5% (45.0%) |
| Validation | 20 | 72.0% (57.0%) |
| Evaluation | 20 | 84.5% (59.5%) |

**Answer identity** over every successful attempt of the campaign ([answer_identity.json](quality/answer_identity.json)):
- **Short task:** every one of the 80 requests gave one answer per configuration in every cell and repetition, and all five configurations, int8 included, gave the same answer.
- **Long task:** the four lossless configurations gave identical answers on all 40 requests. int8 differs from them on 12 of 40. The long task is timed only, not quality-scored.
- **G5:** each adaptive answer equals the answer of the configuration it chose (1,050 of 1,050).

## Who wins where ([cells.json](cells.json), [crossover.json](crossover.json))

All 158 cells × 2 crop classes = 316. Winners are by median latency. "Outright" means the paired-margin CI over the runner-up of another option excludes zero (protocol section 12.2).

| Oracle | Cloud | Edge | Split | Of which outright |
| --- | ---: | ---: | ---: | --- |
| Lossless (four configurations) | 220 | 69 | 27 (bf16 16, `bf16_zstd` 11) | cloud 218, edge 58, split 25 |
| Lossy (all five) | 216 | 63 | 37 (all int8) | cloud 214, edge 54, split 32 |

- **Cloud:** wins every cell with no cloud load (C0) and every tenant-load (Q) cell.
- **Edge:** wins every short-task cell under heavy cloud load at L0/C3 (20 of 20) and 17 of 20 at L1/C3, plus two-crop short cells at C2 on slow or high-RTT links.
- **Split, lossy:** wins the long task at L0/C3 (15 cells), the long two-crop task at L0/C2 (7), and 15 short-task cells on fast links: two-crop at L0/C2 or L1/C2 (12) and at L1/C3 (3).
  - The largest margin is 346 ms (long, L0/C3, two-crop, 1 Gb/s).
- **Split, lossless:** the compressed split (`bf16_zstd`) wins below about 400 Mb/s, the plain bf16 split above.

**Per-cell tables:** [cells.json](cells.json) gives, for every cell, crop class and configuration:
- the median and p90 latency;
- the cluster-bootstrap 95% CI of the median (request IDs; seed 1707, 2,000 resamples);
- bytes and cloud server time;
- the winner, runner-up and paired margin in both oracles.

## What each configuration costs ([configurations.json](configurations.json))

Medians over all successful attempts.

| Configuration | Bytes per request (short, multi-crop) | Cloud server time, short task: C0 / Q / C2 / C3 (ms) | Long task: C0 / C2 / C3 (ms) |
| --- | ---: | --- | --- |
| `edge/full` | 0 | — | — |
| `cloud/raw_image` | 170 KB (two-crop 114 KB) | 231 / 393 / 829 / 1,438 | 704 / 1,780 / 2,843 |
| bf16 split | 2.99 MB | 92 / 184 / 399 / 703 | 589 / 1,381 / 2,152 |
| `bf16_zstd` split | 2.13 MB | 96 / 192 / 404 / 709 | 592 / 1,386 / 2,158 |
| int8 split | 1.50 MB | 93 / 189 / 400 / 704 | 590 / 1,382 / 2,153 |

**The trade-off:**
- **What the split costs:** 9–26× the bytes of the raw image (int8 on a multi-crop image to bf16 on a two-crop image).
- **What it saves:** cloud GPU time, which is why it wins under cloud load. On the short task the split uses 40–49% of the cloud's server time at every load level. On the long task it uses 76–84%.

## Predictions (protocol sections 5 and 6; [predictions.json](predictions.json))

| ID | Prediction | Result |
| --- | --- | --- |
| N1 | The split never wins a multi-crop C0 cell, at any link up to 1 Gb/s | **Holds:** 0 of 60 |
| N2 | The edge never wins a long-task cell | **Holds:** 0 of 48 |
| N3 | The edge wins every short-task L0/C3 cell | **Holds:** 20 of 20, all outright |
| N4 | L1/C3 short cells are contested (margins under 100 ms) | **Fails in 7 of 20:** the edge leads by 102–357 ms at 15–150 Mb/s; 13 cells are under 100 ms |
| N5 | C3 adds about twice C2's cloud penalty; the split pays about half the cloud's; the edge is unchanged within ±20 ms | **Holds:** C3/C2 penalty 2.03× (2.00–2.04 over 10 conditions); the split pays 51%; the edge moves at most 18 ms |
| N6 | int8 beats bf16 by the payload saved ÷ rate, within 10% | **Holds up to 150 Mb/s** (measured/predicted 0.97–1.01); 238 of 316 cells overall. At 300–1,000 Mb/s int8 saves less (0.65–0.93 of the prediction) |
| N7 | `bf16_zstd` beats bf16 only below about 395 Mb/s | **94% consistent** (298 of 316); 10 of the 18 exceptions at 400 Mb/s |

**Win scenarios, all cells and all splits.** SC3 judges the kept scenarios on evaluation cells only, per attempt; this table counts cells.

| Scenario | Option | Kept at W1 | Cells won by the option | Outright |
| --- | --- | --- | --- | --- |
| WC: C0, ≥ 15 Mb/s | cloud | yes | 112 of 112 | 112 |
| WE: C2/C3, L0, short, ≤ 15 Mb/s or ≥ 100 ms | edge | yes | 18 of 22 (misses: multi-crop at C2) | 15 |
| WS1: long, L0/C3, ≥ 500 Mb/s | lossless split | yes | 6 of 6 | 6 |
| WS2: long, L0/C3, ≥ 100 Mb/s | split (lossy oracle) | yes | 14 of 14 | 14 |
| WS3: long, two-crop, L0/C2, ≥ 100 Mb/s | split (lossy oracle) | no | 7 of 7 | 7 |
| WS4: compact codec | split | no | not applicable: no compact codec passed Q1 | — |
| WS5: short, two-crop, L1/C2, ≥ 500 Mb/s | lossless split | no | 3 of 3 | 3 |

WS3 and WS5 were not kept because their predicted margins were too thin for the W1 rule. They were measured anyway, and the split wins all of their cells.

## Figures ([figures/](figures/))

Static SVG; each figure adapts to light and dark mode and carries per-mark tooltips. Every figure has a CSV with its plotted values.

| Figure | Shows |
| --- | --- |
| [crossover_maps.svg](figures/crossover_maps.svg) | **The three win regions:** every measured cell winner by rate × added RTT, per load state, task and crop class, over the frozen r3 model's predicted winner |
| [r3_validation.svg](figures/r3_validation.svg) | G3: r3 predicted against measured latency, per configuration (3,300 validation request-cells) |
| [g4_regret.svg](figures/g4_regret.svg) | G4: mean regret by load state, the r3 selector against always-cloud |
| [g5_traces.svg](figures/g5_traces.svg) | G5: adaptive, always-cloud and oracle latency along each trace |
| [bytes_and_server.svg](figures/bytes_and_server.svg) | Bytes on the wire and cloud server time per configuration (two charts, one scale each) |
| [latency_breakdown.svg](figures/latency_breakdown.svg) | Measured stage medians in one cell of each win region |

**Colours:** cloud blue, edge orange, split aqua, all validated for colour-vision deficiency in both modes. Cloud, edge and split also have their own marker shapes.

## How it was made

```bash
.venv/bin/python scripts/vqa/score_campaign_vqa.py --campaign artifacts/g2v3-main/campaign \
  --split-file configs/evaluation/vqa_split_v3.json --manifest data/manifests/vqa_v2_g2v3/vqa_v2_g2v3.jsonl \
  --questions <VQA questions> --annotations <VQA annotations> --vqa-root <GT-Vision-Lab/VQA a013f00> \
  --python2 <PyPy 2.7> --work-dir <dir> --output quality/campaign_vqa.json \
  --splits training validation evaluation --unseal-evaluation
.venv/bin/python scripts/analysis/g2v3_final_analysis.py --campaign artifacts/g2v3-main/campaign --output <dir>
.venv/bin/python scripts/analysis/g2v3_figures.py --analysis <dir> --partitions <r3 partitions> --output figures
```

**Inputs:**
- the campaign mirror (`artifacts/g2v3-main/`, from `cloud-v1/edge/g2v3-main-full/` in the [archive](../archive-g2v3-20261201/README.md)'s mirror tarball);
- the r3 partitions (G3 record section 1; in the archive's derived tarball);
- the committed G3, G4 and G5 records.

| File | Content |
| --- | --- |
| [cells.json](cells.json) | Per cell, crop class and configuration: latency with the median's CI, bytes, server time; winners and margins in both oracles |
| [configurations.json](configurations.json) | Bytes and cloud server time per configuration, by task, crop class and cloud load |
| [predictions.json](predictions.json) | N1–N7 and the win scenarios against the measured cells |
| [crossover.json](crossover.json) | Each cell's rate, RTT, state and winners (the crossover maps' input) |
| [quality/](quality/) | Official VQA per configuration and split; answer identity |
| [figures/](figures/) | Six SVG figures and their CSVs |
| [SHA256SUMS](SHA256SUMS) | Checksums |

# Adaptive Edge–Cloud Inference for a Vision–Language Model

**Per-request selection of where to run each stage of one VLM, between a resource-constrained edge device and a cloud GPU, under changing network and load conditions.**

A vision–language model (VLM) can answer an image question in three ways:
- entirely on the edge;
- entirely in the cloud;
- split between them: the edge encodes the image and sends the visual features, and the cloud runs the language model.

Which of these is fastest depends on the link, on how busy each side is, and on the request itself. This project builds and evaluates a system that **senses the current state, predicts the latency of every configuration, and runs the fastest one, per request**. It uses the same model in every configuration, and the lossless configurations give the same answers.

The system is evaluated on [Moondream2](https://huggingface.co/vikhyatk/moondream2) with VQA v2 questions, on a two-VM AWS testbed with emulated network conditions and controlled GPU load. Every experiment follows a protocol frozen before its data was collected.

## Results: G2 v3, the main campaign

G2 v3 ([protocol](docs/protocols/g2-v3-protocol.md)) declared realistic scenarios in which each option (edge, cloud and split) should win. It then tested whether an adaptive policy chooses correctly among them.

| Gate | Question | Result |
| --- | --- | --- |
| **G2 v3** campaign | Does each option win somewhere? | 45,200 measured requests over 26 network conditions (up to 1 Gb/s) × edge load × four cloud-load levels × two tasks: all 316 sub-blocks valid. Cell winners: **cloud 216, edge 63, split 37** (lossy oracle; lossless: 220 / 69 / 27) |
| **G3** prediction | Can latency be predicted before running? | r3 validation: P90 error **3.8–11.7%** per configuration, **96.2%** top-1 agreement |
| **G4** offline selection | Does selecting by prediction approach the measured oracle? | Median relative regret **0.0% in every load state**; **61.6 ms** faster than the best static configuration |
| **G5** live adaptation | Does the full system pay off as conditions change? | **176 ms (12.6%) faster** than always-cloud (95% CI 161–194 ms), **2.65%** median regret against the per-request hindsight oracle; uses the cloud 404 times, the edge 330 and the split 316 |

**Success criteria:** six of the seven pass. SC3 fails for one scenario: the edge wins 58.75% of its per-request choices in scenario WE, against a 60% threshold. The [final analysis](results/g2v3-final-analysis-20261201/README.md) has the scorecard, the predictions, quality and costs. The [deviations register](docs/protocols/g2-v3-deviations.md) lists every change made after freezing and every negative result. Ten [post-hoc analyses](results/g2v3-posthoc-20261202/README.md), run from a plan frozen beforehand, add baselines, workload-mix sensitivity, quality, capacity and robustness checks; among them, load sensing turns out to matter more than the fine latency model, and lossy split wins hold without qualification only on the short task.

![Crossover maps: where edge, cloud and split win, per load state, task and crop class](results/g2v3-final-analysis-20261201/figures/crossover_maps.svg)

*Where each option wins.*
- **Markers:** the measured winner of every cell. Circles are cloud, squares edge and triangles split. A hollow marker means the margin's confidence interval includes zero.
- **Shading:** the frozen r3 model's predicted winner.
- **Pattern:** the cloud wins without cloud load. The edge wins the short task under heavy cloud load (C3). The split wins the long task under C3, and two-crop requests at C2, on fast links.

## How it works

```mermaid
flowchart LR
    R["Image + question"] --> F["Pre-execution features<br/>(crop count, bytes, task)"]
    S["Live sensing<br/>edge GPU probe · cloud GPU state · network probe"] --> P
    F --> P["Latency predictor<br/>r3_component, per configuration"]
    P --> Sel["Selector<br/>lowest predicted latency"]
    Sel --> E["edge/full"]
    Sel --> C["cloud/raw_image"]
    Sel --> D["split: bf16 ·<br/>bf16_zstd · int8"]
    E --> A["Answer + timings + bytes"]
    C --> A
    D --> A
```

**Five configurations of one pinned model** (Moondream2, revision `9a7d4024`, BF16, greedy decoding):

| Configuration | Edge runs | Cloud runs | Sent over the link |
| --- | --- | --- | --- |
| `edge/full` | Whole model | — | Nothing |
| `cloud/raw_image` | — | Whole model | Encoded image and question (114–178 KB) |
| `distributed/projected/synchronous` | Vision encoder and projector | Language model | Projected visual tensor (BF16, 2.99 MB) |
| `distributed/projected/bf16_zstd` | Same, then lossless byte-plane + zstd coding | Decoding, then the language model | Coded BF16 tensor (2.13 MB) |
| `distributed/projected/int8` | Same, then int8 quantisation | Dequantisation, then the language model | int8 tensor (1.50 MB) |

- **Quality:** the first four configurations are lossless and give token-identical answers. int8 passed the quality gate Q1, and on the campaign's short-answer questions its answers are identical to the others'.
- **Connections:** every configuration uses persistent, pre-warmed TCP connections.

**Prediction:** `r3_component` predicts latency as the sum of five stages:
- **edge stage** and **cloud server time**, linear in the image's crop count, per load level;
- **coding time** for the split's tensor;
- **network transfer** from a warm TCP window over the measured goodput and RTT;
- **client residual**.

It was fitted on training conditions only and frozen before validation ([specification](docs/predictor-v2/r3-specification.md)).

**Sensing:** before each decision the system reads three inputs. Sensing and selection take about 21 ms, which is inside the measured latency.

| Input | Source | Rule |
| --- | --- | --- |
| Cloud load | The cloud GPU's state, from a background sampler | C3 when 3 or more compute processes; tenant load Q when ≥ 7.7 GB of GPU memory is used; C2 when ≥ 58.4 W |
| Edge load | A short matrix-multiply probe on the edge GPU | L1 when ≥ 24.1 ms |
| Network | The latest periodic network probe | Uplink goodput and RTT |

([adaptive runtime](docs/design/adaptive-runtime.md), [amendments A9 and A10](docs/protocols/g2-v3-amendment-a9.md))

**Measurement:** every request runs all configurations (and, in G5, the adaptive policy) back to back in a seeded random order, so each request has its own measured oracle. Every sub-block is checked against predeclared validity gates:
- achieved rate and RTT, and zero netem drops;
- load liveness and calibration;
- edge memory;
- output correctness against same-device references;
- failure rate.

## Experimental setup

| | G2 v3 (November 2026) |
| --- | --- |
| Edge | `g6f.2xlarge`: ¼ NVIDIA L4 vGPU (6 GiB) |
| Cloud | `g6.xlarge`: NVIDIA L4 (24 GiB) |
| Network | Same VPC, classified `tc netem` on experiment traffic: 5–1,000 Mb/s, 5–150 ms added RTT. 26 conditions: training (T01–T14), validation (V01–V06) and evaluation (E01–E06) |
| Loads | Edge GPU load L0/L1. Cloud GPU load C0, C2, C3 (C3 calibrated to 5.43× the unloaded server time), and Q (a real Moondream tenant at 50% GPU utilisation) |
| Data | 80 VQA v2 questions (40/20/20 by split, 50/50 two-crop and multi-crop images), plus a long-answer task (32-token answers, timed only) |
| Live test (G5) | 66 trace segments: cloud-load steps, short/long task switches, a rate ramp to 1 Gb/s, and edge and cloud load together |

The edge is a virtual, resource-constrained GPU and the network is emulated, so the thesis reports results for this pair and these conditions.

**The test run, G2 v2+** (18–21 November 2026), motivated G2 v3. It used the same pair, cold connections, links up to 200 Mb/s and no C3 load, and there the split never won. Its records are on `main` at commit `58d9674`, under tags `g2v2plus-campaign` to `final-analysis`. [The experiment](docs/experiment.md) explains what it showed and what changed.

## Repository layout

```text
src/adaptive_vlm/
  models/          Moondream2 adapter (pinned artifact, split at the projector), fake adapter
  execution/       Edge, cloud and split execution policies
  transport/       Versioned framed TCP protocol, persistent connections, tensor codecs (bf16+zstd, int8)
  scheduler/       Configuration space, selector, live sensing
  prediction/      common (campaign data), r2 (test-run predictor), r3 (main-run predictor, G4, live policy, G5 analysis)
  benchmark/       Fixed, interleaved and adaptive runners; edge, cloud and tenant load generators
  campaign/        Grids, sub-block gates, supervisor, SSM runner, classified shaping, S3 checkpoints
  evaluation/      Cell winners, oracles and paired analyses
  data/            Manifests, VQA v2 import and prediction export
  commands/, cli.py  The adaptive-vlm command-line interface
scripts/           Campaign drivers and analyses, predictor fitting, cloud tooling, VQA scoring
configs/           Model, experiments, grids, campaign settings, loads, G5 inputs, predictor contract
container/         Application image and Compose services
infra/             Terraform stacks, cloud-init and host scripts for AWS
data/manifests/    Frozen request manifests (images and VQA files are not redistributed)
results/           Committed records, analyses and checksums
docs/              Protocols, specifications, design, runbook
tests/             CPU-only test suite
```

## Getting started

Python 3.11 (3.12 works for development). From the repository root:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m pytest -q                       # CPU only, no model download
.venv/bin/adaptive-vlm fake-infer --config configs/experiments/fake_smoke.yaml \
  --image tests/fixtures/smoke_image.txt --prompt "Describe this fixture."
```

The real model needs the pinned CUDA 12.8 environment (`requirements/model-cu128.lock`) and downloads about 3.9 GB on first use. The [usage guide](docs/usage.md) covers the model environment, one-off inference in every configuration, the benchmarks, the interleaved runner and the full CLI.

## Reproducing the results

Every G2 v3 table and figure can be regenerated from the archived campaign data without a GPU or AWS: see [Reproducing the results](docs/reproducibility.md).
- **Tags:** each result is pinned by an annotated git tag: `g2v3-protocol`, `g2v3-freeze`, `g2v3-campaign`, `g2v3-g3-passed`, `g2v3-g4-passed`, `g2v3-g5-passed` and `g2v3-r3-final`.
- **New measurements:** collecting them on AWS follows the [AWS campaign runbook](docs/runbooks/aws-campaign.md).

## Documentation

| Topic | Where |
| --- | --- |
| Status of every gate, and an index of all documents | [docs/README.md](docs/README.md) |
| The experiment: why the main run was designed this way, how it was carried out, what it found | [docs/experiment.md](docs/experiment.md) |
| Every package, module, script and config | [Code reference](docs/code-reference.md) |
| The AWS deployment: Terraform, network, IAM, monitoring, cost, with a deployment diagram | [Infrastructure](docs/infrastructure.md) |
| Experimental protocol | [G2 v3](docs/protocols/g2-v3-protocol.md), amendments [A9](docs/protocols/g2-v3-amendment-a9.md) and [A10](docs/protocols/g2-v3-amendment-a10.md), [deviations register](docs/protocols/g2-v3-deviations.md) |
| Predictor and selector specifications | [r3](docs/predictor-v2/r3-specification.md), [G4 on r3](docs/predictor-v2/g4-r3-specification.md) |
| Design of the adaptive runtime, selector and container | [docs/design/](docs/README.md#design) |
| Results | [results/](docs/README.md#results), starting with the [final analysis](results/g2v3-final-analysis-20261201/README.md) |

## Limitations

- **One model, one hardware pair:** the results describe Moondream2 on these GPUs. Crossovers move with the model, the edge GPU and the size of the split's tensor.
- **Emulated network and virtual edge:** the AWS link is shaped with netem within one availability zone, with no loss, jitter or cross-traffic, and the edge is a time-sliced vGPU.
- **Synthetic loads:** C2 and C3 are synthetic GPU workers; Q is a real model tenant without batching. The C3 and Q sensing rules read process count and GPU memory, which identify these generators, so a deployment needs sensing calibrated to its own tenants.
- **One client:** one request at a time, so queueing and multi-client effects are out of scope.
- **Step changes only:** G5 traces change conditions between segments; drift within a segment is not tested.
- **No security on the wire:** the transport checks integrity but has no encryption or authentication. It is meant for private research networks.

## License

The code and documentation are released under the [MIT License](LICENSE). Third-party material keeps its own terms:
- **Data:** VQA v2 questions and annotations and COCO images are not redistributed; the scripts fetch the referenced subset from the official sources.
- **Model:** Moondream2 weights are downloaded from their pinned source under their own license, never committed.
- **AWS icons:** the [deployment figure](docs/figures/aws-deployment.svg) embeds icons from the official [AWS Architecture Icons](https://aws.amazon.com/architecture/icons/), used under AWS's terms for architecture diagrams.

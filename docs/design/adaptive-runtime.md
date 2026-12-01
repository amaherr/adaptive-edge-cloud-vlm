# Adaptive runtime (G5)

The live adaptive policy: before each request it senses the system state, predicts the latency of every configuration with a frozen predictor, picks the fastest, and runs it. This page describes the code. In the main run the predictor is `r3_component` and the rules are fixed in [amendment A9](../protocols/g2-v3-amendment-a9.md) and [A10](../protocols/g2-v3-amendment-a10.md); the results are in the [G5 record](../../results/g2v3-g5-20261128/README.md). The test run used the same runtime with `r2_component` ([amendment A4](../protocols/g2-v2-amendment-a4.md), [A4a](../protocols/g2-v2-amendment-a4a.md), [A4b](../protocols/g2-v2-amendment-a4b.md); [test-run G5 record](https://github.com/amaherr/adaptive-edge-cloud-vlm/blob/58d9674/results/g5-aws-20261120/README.md)).

The interleaved benchmark picks the runner by the calibration's schema: `prediction/r3/live.py` for `predictor-v2-r3`, `prediction/r2/live.py` for the test run's r2. The local prototype's `adaptive-benchmark` ([adaptive execution](adaptive-execution.md), [live monitor](live-monitor-and-trace-replay.md)) is a separate, earlier path with the schema-1 predictor and three configurations.

## The five configurations

`scheduler/configuration.py` defines `ALL_CONFIGURATIONS`, in this stable order (it breaks exact ties):

| ID | Edge | Cloud | Crosses the link |
| --- | --- | --- | --- |
| `edge/full` | Whole model | — | Nothing |
| `cloud/raw_image` | Reads the file | Whole model | Encoded image and prompt (114–178 KB) |
| `distributed/projected/synchronous` | Vision encoder and projector | Language model | Projected BF16 tensor `[729, 2048]` (2.99 MB) and prompt |
| `distributed/projected/bf16_zstd` | Same, then codes the tensor losslessly (byte planes + zstd) | Decodes, then the language model | Coded BF16 tensor (median ratio 0.711, 2.13 MB) and prompt |
| `distributed/projected/int8` | Same, then quantises each row to int8 with an fp16 scale | Dequantises to bf16, then the language model | int8 tensor plus one scale per row (1.50 MB) |

Each configuration carries its **quality floor**: the first four are lossless and produce identical tokens on the same GPU; int8 is quality-gated, admitted in the test run and re-confirmed by the main run's gate Q1 screen ([lossy codec record](../../results/g2v3-lossy-codecs-20261124/README.md)). The test run's `prompt_first` split is retired; its ID remains only so r2 can read the test run's records. The cloud runs one `adaptive-server` that accepts raw images and projected tensors, so switching configuration never reloads a model.

## Decision path

```mermaid
flowchart TB
    REQ["request (image, prompt)"] --> S["Sense: edge probe ·<br/>cloud state · network probe"]
    REQ --> F["Task features: width,<br/>height, bytes, task"]
    S --> U["UnitInputs: loads, goodput,<br/>RTT, crop count"]
    F --> U
    U --> P["Predict all five<br/>(frozen r3_component)"]
    P --> SEL["select(): lowest<br/>predicted latency"]
    SEL --> X["Execute the chosen<br/>configuration's policy"]
    X --> REC["Record sensed values,<br/>predictions, choice, overhead"]
```

`prediction/r3/live.py` `AdaptiveRunner.infer(request)` does, per request:

1. **Sense** (`scheduler/sensing.py` `Sensor.sense`):
   - **edge load:** run the edge timing probe (`torch_edge_probe`: 80 bf16 matrix multiplies of 128 × 128, synchronising after each). L1 when it takes at least the calibrated threshold, otherwise L0. The probe shares the GPU with any competing load, so contention lengthens it;
   - **cloud load:** read the newest cloud state from `BackgroundCloudState`, then apply the ordered rules of [`g2v3_sensing.json`](../../configs/g5/g2v3_sensing.json): **C3** when 3 or more processes compute on the cloud GPU (`gpu_compute_processes` ≥ 2.5), **Q** when ≥ 7,714 MiB of GPU memory is in use, **C2** when the GPU draws ≥ 58.4 W, otherwise C0. A state older than 5 s is marked `stale_state`;
   - **cloud queue:** the server's model-request `queue_length`, recorded with the other readings;
   - **network:** the uplink goodput and RTT measured by the supervisor's probe just before the segment (`network_pre.json`), never the experiment's nominal values.
2. **Build the inputs** (`prediction/r3/units.py` `UnitInputs`): the sensed loads and network, plus the pre-execution task features of the segment's task ([`g2v3_task_features-short.json`](../../configs/g5/g2v3_task_features-short.json) or `-long`): image width, height and bytes, which give the crop count. No generated output enters a decision.
3. **Predict and select** (`prediction/r3/g4.py` `decide`): predict all five configurations with `r3_component` ([r3 specification](../predictor-v2/r3-specification.md)), then `scheduler.selector.select(..., configurations=ALL_CONFIGURATIONS)` picks the lowest predicted latency among the feasible ones. If none is feasible the request fails with `NoFeasibleConfiguration`; this never happened.
4. **Execute** the chosen configuration through the same policy object the fixed placement uses, so its answer is identical to that configuration's.
5. **Record** in the request's metrics: every sensed value (`adaptive_sensed_*`), every prediction (`adaptive_predicted_ms_<configuration>`), the choice and its status, and the overhead split into selection time and total decision time (`adaptive_selection_ms`, `adaptive_overhead_ms`).

The benchmark times `infer` like any fixed placement, so **sensing, prediction and selection are inside the adaptive policy's measured latency** (about 21 ms per request in the main run).

### `r3_component` in one paragraph

Latency is the sum of five stage terms fitted on the training cells only. The **edge stage** is linear in the crop count *k* per edge-load level; **coding time** covers the split's tensor serialisation and codec; the **cloud server** is linear in *k* per configuration and cloud-load level (C0, C2, C3, Q); the **network** term is a warm-connection transfer model of the request bytes over the measured goodput and RTT, with a window chosen on training; a small **client residual** closes the sum. Its validation P90 error was 3.8–11.7% per configuration, with 96.2% top-1 agreement ([G3 record](../../results/g2v3-r3-20261127/README.md)). The test run's `r2_component` had four terms, a slow-start network model for cold connections, and no C3, Q or coding terms.

## Background cloud sensing

Polling the cloud before each decision cost 126 ms per request on the slow links of the test run's first G5 pilot, which failed the overhead check. `BackgroundCloudState` takes the poll off the decision path:
- a daemon thread polls the server's health response every second (`cloud_poll_interval_s`); a failed poll keeps the last sample and counts the error;
- every remote response also carries the server's latest `server_state_*` sample, and `observe` stores it;
- `latest()` returns the newer sample with its age (the server's own sample age plus the time since it arrived).

On the cloud, `adaptive-server --report-resource-state` samples NVML (power, utilisation, memory, clocks and the compute-process count) every 0.5 s in a background thread, so neither side measures on the request path. The server adds its own `queue_length` to every health and inference response. The poll adds a few hundred bytes per second on the shaped link.

## Where it runs

The adaptive policy is a **sixth placement of the interleaved benchmark** (`benchmark/interleaved.py`, placement `adaptive`). For each request, the five fixed configurations and the adaptive policy run back to back in a seeded random order, so the fixed runs give a per-request measured oracle under the same conditions. It is enabled by the `--adaptive-*` options of `interleaved-benchmark`:

| Option | Value in the main run's G5 |
| --- | --- |
| `--adaptive-calibration` | [`configs/g5/g2v3_calibration_r3_component.json`](../../configs/g5/g2v3_calibration_r3_component.json) (the frozen G3 calibration) |
| `--adaptive-sensing` | [`configs/g5/g2v3_sensing.json`](../../configs/g5/g2v3_sensing.json) |
| `--adaptive-features` | the segment task's features file |
| `--adaptive-network-probe` | the segment's `network_pre.json` |
| `--adaptive-edge-probe` | `torch` (or `fixed:<ms>` in the loopback rehearsal) |

The campaign supervisor passes these when the grid has an `adaptive` section. A G5 grid lists **traces** instead of cells: ordered segments, each a network condition with an edge and a cloud load level and, in the main run, a task. The trace order is shuffled per repetition; segments keep their order, so the state changes from one segment to the next while the adaptive policy runs (`campaign/grid.py`). The main run's 66 segments cover cloud-load steps, short/long task switches, a rate ramp to 1 Gb/s, and edge and cloud load together ([trace grid](../../configs/profiles/aws_g5_g2v3_traces.json)).

## Analysis

`prediction/r3/g5.py` computes, per measured request:
- the **oracle**: the fixed configuration with the lowest observed latency among that request's five fixed attempts (hindsight, not achievable online);
- the **regret**: the adaptive policy's latency minus the oracle's;
- the **label counterfactual**: the frozen selector rerun offline with the true load labels and the same network probe, taking that choice's observed fixed latency. It separates sensing error from prediction error.

`scripts/campaign/analyze_g5_r3.py` writes the G5 summary and the gate decision.

## Design choices and their evidence

| Choice | Why |
| --- | --- |
| Per-request decisions, no hysteresis or dwell | Switching costs nothing measurable: latency after the same versus a different configuration differs by −0.12% to +0.9%, and stage preparation takes 0 ms (test run, interleaved runs) |
| Edge load from a timing probe, not GPU counters | The L4-6Q vGPU's utilisation counter reads 0% at L0 and 6% at L1 |
| A short, synchronised probe | A longer 2048 × 5 burst could not separate L0 from L1 on the time-sliced vGPU |
| Probe threshold by maximum margin (24.13 ms) | The first rule's threshold fell inside a cluster of unloaded probes (A10) |
| C3 from the GPU process count, not power | On training data C2 and C3 draw the same power; process count separates all four cloud levels (A9) |
| Q from GPU memory in use | The tenants hold a second model in memory; no overlap with C0 on training data |
| Cloud load from GPU power for C2 | Separates C0 from C2 on training data (95th percentile at C0: 51.1 W; 5th at C2: 65.7 W) |
| Network from the periodic probe | The link is constant within a segment; the traces test step changes between segments, not drift within one |

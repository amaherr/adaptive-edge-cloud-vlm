# Code reference

How the code is organised: every package, module and script, what it does, and how the pieces fit together. For running things, see the [usage guide](usage.md); for the AWS side, [infrastructure](infrastructure.md); for the rules each piece implements, the [protocols and specifications](README.md#protocols-and-specifications).

## Contents

- [Repository layout](#repository-layout)
- [Architecture](#architecture)
- [The package `adaptive_vlm`](#the-package-adaptive_vlm)
  - [Core modules](#core-modules)
  - [`models`: the pinned model and the split boundary](#models-the-pinned-model-and-the-split-boundary)
  - [`transport`: wire protocol, server, client, codecs](#transport-wire-protocol-server-client-codecs)
  - [`execution`: one policy per configuration](#execution-one-policy-per-configuration)
  - [`scheduler`: configurations, sensing, selection](#scheduler-configurations-sensing-selection)
  - [`benchmark`: runners and load generators](#benchmark-runners-and-load-generators)
  - [`campaign`: the unattended two-host supervisor](#campaign-the-unattended-two-host-supervisor)
  - [`prediction`: latency predictors and gate evaluations](#prediction-latency-predictors-and-gate-evaluations)
  - [`evaluation`: oracles, winners and analyses](#evaluation-oracles-winners-and-analyses)
  - [`data`: manifests and VQA](#data-manifests-and-vqa)
  - [`commands` and `cli.py`](#commands-and-clipy)
- [Scripts](#scripts)
- [Configuration files](#configuration-files)
- [Container and infrastructure code](#container-and-infrastructure-code)
- [Tests and quality checks](#tests-and-quality-checks)
- [Conventions](#conventions)

## Repository layout

```text
src/adaptive_vlm/     The Python package (CLI entry point: adaptive-vlm)
  models/             Moondream2 adapter with an explicit split boundary; fake adapter
  transport/          Framed TCP protocol, inference server, client and connection pool, tensor codecs
  execution/          One execution policy per configuration (edge, cloud, split)
  scheduler/          Configuration registry, capability checks, live sensing, the selector
  benchmark/          Fixed, interleaved and adaptive runners; profiles; edge, cloud and tenant loads
  campaign/           Grid, network shaping and probes, sub-blocks, the supervisor, SSM, S3 checkpoints
  prediction/         common/ (campaign data), r2/ (test-run predictor), r3/ (main-run predictor), v1/ (prototype)
  evaluation/         Measured oracles, cell winners, win-region simulator, prototype analyses
  data/               Frozen manifests, VQA import, selection and export
  commands/, cli.py   Command implementations and argument parsing
scripts/              Drivers and analyses that are not CLI commands (analysis, campaign, cloud, model, network,
                      prediction, verification, vqa)
configs/              Model, hardware, experiments, grids, campaign settings, loads, G5 inputs, predictor contracts
container/            Dockerfile, Compose files, systemd units, image and cache verifiers
infra/                Terraform stacks and modules, cloud-init, host scripts (see infrastructure.md)
data/manifests/       Frozen request manifests (images and VQA files are not redistributed)
results/              Committed records with checksums
tests/                CPU-only test suite (pytest), mirroring src/
```

## Architecture

The same five configurations run in every experiment. A request enters on the edge; an execution policy runs the edge half and, for remote configurations, exchanges one framed message with the cloud server over a persistent TCP connection. Benchmark runners wrap the policies; the campaign supervisor wraps the runners; the predictors and the selector decide between the policies.

```mermaid
flowchart TB
    subgraph Edge["Edge host"]
        CLI["cli.py / commands"] --> RUN["benchmark<br/>runner · interleaved · adaptive_runner"]
        SUP["campaign.supervisor<br/>(orchestrator)"] -->|"child process"| RUN
        SUP --> NET["campaign.network<br/>tc netem · iperf3 · echo"]
        SUP --> REM["campaign.remote<br/>SsmRunner"]
        RUN --> LIVE["prediction.r3.live<br/>AdaptiveRunner"]
        LIVE --> SENSE["scheduler.sensing"]
        LIVE --> SEL["scheduler.selector"]
        RUN --> POL["execution<br/>local · cloud · distributed"]
        LIVE --> POL
        POL --> MOD["models.moondream<br/>adapter (vision | language)"]
        POL --> CLIENT["transport.client<br/>ConnectionPool"]
        CLIENT --> CODEC["transport.codecs<br/>bf16-planes-zstd · int8-rowwise"]
    end
    subgraph Cloud["Cloud host"]
        SERVER["transport.server<br/>CloudServer · CloudRequestProcessor"] --> CMOD["models.moondream<br/>full model"]
        SERVER --> RS["resource_state<br/>NVML sampler"]
        LOAD["benchmark.cloud_load / tenant_load<br/>workers"]
    end
    CLIENT <-->|"framed TCP, port 5050"| SERVER
    REM -.->|"SSM: tc, docker exec"| LOAD
    RUN -->|"requests.jsonl, summary.json"| ART[("run directories")]
    ART --> PRED["prediction.r3<br/>units · models · evaluation · g4 · g5"]
    PRED -->|"frozen calibration"| LIVE
```

**The five configurations** (`scheduler/configuration.py`, `ALL_CONFIGURATIONS`; this order breaks exact ties):

| ID | CLI placement | Edge runs | Cloud runs | Payload codec |
| --- | --- | --- | --- | --- |
| `edge/full` | `edge` | Whole model | — | — |
| `cloud/raw_image` | `cloud` | Reads the file | Whole model | Encoded image bytes |
| `distributed/projected/synchronous` | `distributed` | Vision encoder and projector | Image prefill and generation | Raw BF16 `[729, 2048]` |
| `distributed/projected/bf16_zstd` | `distributed_bf16_zstd` | Same, then codes | Decodes, then as above | `bf16-planes-zstd-v1` (lossless) |
| `distributed/projected/int8` | `distributed_int8` | Same, then quantises | Dequantises, then as above | `int8-rowwise-v1` (quality-gated) |

`distributed/projected/prompt_first` is a retired ID kept only so the test-run predictor (r2) can read the test run's records.

**One split request, end to end:**

```mermaid
sequenceDiagram
    participant P as Split policy (edge)
    participant A as Edge model
    participant K as ConnectionPool
    participant S as CloudServer
    participant M as Cloud model
    P->>A: vision + projector
    A-->>P: BF16 tensor 729×2048
    Note over P: encode: none, planes+zstd or int8
    P->>K: TENSOR_REQUEST
    K->>S: frame on warm connection
    Note over S: check SHA-256, decode
    S->>M: image prefill, greedy decode
    M-->>S: tokens, stage times
    S-->>K: INFERENCE_RESPONSE + server state
    K-->>P: response, bytes, TCP info
```

The `TENSOR_REQUEST` header carries the prompt, tensor shape and dtype, the codec name and the payload's SHA-256. The cloud decodes lossless payloads bit-exactly and generates at most 32 tokens greedily. The response carries the tokens, text and stage times plus the server's latest `server_state_*` sample and `queue_length`. The policy returns an `InferenceResult` with tokens, timings, wire bytes and status to the runner.

## The package `adaptive_vlm`

### Core modules

| File | Purpose | Key names |
| --- | --- | --- |
| `config.py` | Loads and validates experiment YAML: model, hardware, dataset, runtime and transport sections. Rejects unknown fields, moving model revisions, sampling and batch sizes other than one | `ExperimentConfig`, `load_experiment_config`, `model_contract_fingerprint` |
| `contracts.py` | Request, result and record types shared by every policy | `InferenceRequest`, `InferenceResult`, `RequestRecord`, `RunManifest`, `InferenceStatus` |
| `artifacts.py` | Atomic JSON writes, fsynced JSONL appends, run manifests | `write_json_atomic`, `append_jsonl`, `create_run_manifest` |
| `environment.py` | Read-only hardware, GPU, software and git inventory; image identity inside containers | `collect_environment`, `image_identity` |
| `resource_state.py` | Per-request resource snapshots: NVML (power, utilisation, memory, compute processes) and host memory, with a cached background sampler | `NvmlReader`, `CachedSampler`, `gpu_state_source` |
| `timing.py` | Monotonic clocks insulated from NTP slewing | `perf_counter_ns`, `clock_metadata` |
| `measurement.py` | Timing a call and its result | `measure_call`, `TimedValue` |
| `determinism.py` | Seeds Python, NumPy and Torch when present | `seed_everything` |
| `process.py` | Process lifetime for unattended runs: exit with parent, SIGTERM handling, exclusive locks (Linux) | `exit_with_parent`, `exclusive_lock` |
| `model_artifact.py` | Fingerprinting and inspecting safetensors artifacts | `inspect_safetensors`, `sha256_file` |
| `logging.py`, `progress.py` | JSON log formatting; progress on stderr that never pollutes JSON on stdout | `configure_logging`, `ProgressReporter` |

### `models`: the pinned model and the split boundary

| File | Purpose |
| --- | --- |
| `base.py` | The adapter interface (`ModelAdapter`, `ModelMetadata`) shared by the real and fake adapters |
| `features.py` | `ProjectedVisionFeatures`: the split-boundary tensor contract (BF16, `[729, 2048]`, 2,985,984 bytes) and `VisionEncoding` |
| `fake.py` | A deterministic, dependency-free adapter that hashes inputs; used by the tests and the loopback rehearsals |
| `moondream/artifact.py` | Verifies the pinned Moondream2 artifact (revision `9a7d4024…`) against [`moondream2_artifact.yaml`](../configs/model/moondream2_artifact.yaml): weights, tokenizer and reviewed remote-code hashes, before any import |
| `moondream/adapter.py` | `MoondreamAdapter`: loads the full checkpoint, then exposes the vision half (preprocessing, encoder, projector) and the language half (image prefill, greedy decoding) separately. The tensor is captured after the projector and before the language model's image prefill, so the cloud never recomputes vision. Records stage times, token IDs and memory |
| `moondream/geometry.py` | The model's image tiling computed without the model: `crop_count`, `crop_class` (two-crop or multi-crop), a pre-execution feature of every predictor |

The [split boundary](design/split-boundary.md) note explains why this boundary and not another.

### `transport`: wire protocol, server, client, codecs

| File | Purpose |
| --- | --- |
| `protocol.py` | Versioned, bounded, checksummed frames over stream sockets. Version 1: one exchange per connection. Version 2: persistent connections with any number of sequential exchanges and a warm-up exchange |
| `server.py` | `CloudServer` (one request at a time, batch size one) and the testable `CloudRequestProcessor`, which serves health, capability, raw-image and tensor requests from one loaded model. With `--report-resource-state` it attaches the latest NVML sample, load and tenant heartbeats and `queue_length` to every response |
| `client.py` | `exchange_frame` and `ConnectionPool`: persistent, pre-warmed connections per configuration, kernel `TCP_INFO` capture, host TCP settings |
| `tensors.py` | Bit-preserving tensor payloads (`TensorPayload`, `TensorInferenceRequest`) |
| `quantization.py` | Per-row int8 quantisation with one fp16 scale per row (0.5005× the bytes) |
| `codecs/__init__.py` | The codec registry: `get_codec("bf16-planes-zstd-v1" \| "int8-rowwise-v1")` |
| `codecs/planes.py` | `BytePlaneZstd`: splits BF16 values into high and low byte planes and compresses each with zstd; lossless, median ratio 0.711 |
| `codecs/lossy.py`, `codecs/data/pca-projected-v1.npz` | The lossy candidates screened for gate Q1 (pooling, int4, PCA basis). None passed the compact-size rule; they are not configurations |

**Frame layout** (`encode_frame`):

```mermaid
flowchart LR
    A["4 bytes<br/>header length<br/>(big-endian)"] --> B["JSON header (≤ 64 KiB)<br/>version · type · request_id ·<br/>payload_length · payload_sha256 · metadata"] --> C["binary payload (≤ 32 MiB)<br/>image bytes or tensor"]
```

Message types: `health_request/response`, `capability_request/response`, `inference_request/response`, `tensor_request`, `warmup_request/response`, `error`. A receiver rejects an oversized header or payload, a checksum mismatch, an unsupported version and a model-contract mismatch. There is no encryption or authentication: private networks only.

### `execution`: one policy per configuration

| File | Purpose |
| --- | --- |
| `base.py` | `ExecutionPolicy`: `infer(request) → InferenceResult` |
| `local.py` | `LocalExecutionPolicy`: the whole model on the edge (`edge/full`), or the fake adapter |
| `cloud.py` | `CloudExecutionPolicy`: sends the encoded image and prompt (`cloud/raw_image`) |
| `distributed.py` | `EdgeVisionAdapter` and `DistributedExecutionPolicy`: runs vision on the edge, codes the tensor with the configuration's codec, sends a `TENSOR_REQUEST` |
| `remote.py` | Shared remote handling: health and capability checks, response parsing and validation, `RemoteExchanger` |
| `adaptive.py` | Loads the prototype's three policies once so manual routing needs no reload |

One edge model serves `edge/full` and the vision half of every split, so switching configuration never reloads anything.

### `scheduler`: configurations, sensing, selection

| File | Purpose |
| --- | --- |
| `configuration.py` | `ConfigurationId`, `Option` (edge, cloud, split), `QualityFloor`, `ConfigurationSpec`, the sets `CONFIGURATIONS` (prototype three) and `ALL_CONFIGURATIONS` (five), and `CapabilityRegistry` (model fingerprint, remote readiness, memory) |
| `selector.py` | `select`: pure and deterministic. Excludes unavailable, unhealthy, unpredicted or below-floor candidates (each with its reason), then picks the lowest predicted latency; registry order breaks ties. `predicted_oracle` re-checks the minimum. See [selector and oracle](design/selector-and-oracle.md) |
| `sensing.py` | The live sensing of the adaptive policy: `torch_edge_probe` (80 synchronised 128×128 bf16 matmuls), `classify_edge` (L0/L1 by threshold), `BackgroundCloudState` (polls the server's health every second off the decision path), `classify_cloud` (ordered rules: C3 by compute-process count, Q by GPU memory, C2 by power), `network_from_probe` |
| `adaptive.py`, `dispatch.py`, `state.py`, `monitor.py` | The local prototype's dispatcher, manual state, safe retry and live health monitor ([adaptive execution](design/adaptive-execution.md), [live monitor](design/live-monitor-and-trace-replay.md)) |

### `benchmark`: runners and load generators

| File | Purpose |
| --- | --- |
| `runner.py` | Fixed-policy benchmark: seeded schedule, warm-ups, one journal row per attempt (fsynced), resumable with the same plan only, failures kept in the denominator |
| `interleaved.py` | **The measurement engine of every campaign.** For each request it runs every selected placement back to back in a per-request seeded order (`make_interleaved_order`), with one resident edge model. The `adaptive` placement adds the live policy as a sixth placement. Exit code 75 on a CUDA context failure and 76 on an edge-load failure, so the supervisor can resume; `run_with_device_restarts` |
| `adaptive_runner.py` | The prototype's resumable mixed-configuration benchmark with frozen replay state |
| `profile.py` | Turns completed runs into versioned profile rows ([profile format](design/profile-format.md)) |
| `compare.py` | Cross-run token and text comparison over every request and repetition |
| `heterogeneous_correctness.py` | The `heterogeneous-v3` correctness protocol: implementation and inference hashes, runtime versions, `verify_reference_evidence`, per-row checks ([correctness criteria](design/correctness-criteria.md)) |
| `edge_load.py`, `edge_load_worker.py` | Edge load levels (L1) and generators: a supervised worker process, or `InProcessEdgeLoad` on its own CUDA stream (used on the vGPU) |
| `cloud_load.py` | Cloud load (C2, C3) control commands run inside the cloud container: `start`, `status`, `stop`, `reap`; up to four identical GPU workers with heartbeats |
| `tenant_load.py`, `tenant_worker.py` | Tenant load Q: real model processes serving their own requests (never batched), and `utilization` over a window |

### `campaign`: the unattended two-host supervisor

| File | Purpose |
| --- | --- |
| `grid.py` | Schema-2 grids: `Condition` (rate, added RTT, split; `egress_delay_ms` = RTT/2), `Task`, `SubBlock` (cell × repetition; G5: trace segment), `Grid` with the seeded sub-block order and its constraints; G5 traces with ordered segments and per-task inputs |
| `network.py` | Classified netem per host (`classified_commands`), qdisc parsing and drop accounting, live probes (iperf3 both ways with retries, TCP echo RTT), measurement tolerances; `LoopbackNetwork` for rehearsals |
| `subblock.py` | One sub-block: verify the shaping, probe, start loads, run the interleaved benchmark, stop loads, re-probe, then judge it against the validity gates (`Gates`) and write `validation_report.json` |
| `supervisor.py` | `CampaignSupervisor`: preflight (protocol hash, image digest on both hosts, ports, model fingerprint, disk, GPU memory, reference bundle, runtime versions, GPU smoke, fast-rate verification), the sub-block loop, restarts and stall detection, invalid sub-blocks moved to `invalid/` and rerun, `status.json`, cleanup |
| `remote.py` | `Runner` interface with `LocalRunner` (loopback) and `SsmRunner` (AWS SSM send-command and polling) |
| `cloud_load.py`, `tenant_load.py` | The supervisor's side of the cloud and tenant loads: drive the control commands, check liveness and utilisation |
| `calibration.py` | C3 and Q calibration against their system targets (C3: 5–6× the unloaded server time; Q: 50 ± 5% GPU utilisation) |
| `checkpoint.py` | `S3Checkpoint` (copy each valid sub-block with a SHA-256 receipt) and watchdog `Heartbeats` |
| `reference.py` | Same-device reference bundles: `same_device_proof`, `build_bundle` |

**One sub-block:**

```mermaid
flowchart TB
    A["plan.json<br/>(cell, repetition, seeds)"] --> B["shape both hosts<br/>(rate, RTT/2 each)"]
    B --> C["network_pre.json<br/>iperf3 ×2, echo RTT, qdisc"]
    C --> D["start edge load (L1) and<br/>cloud load (C2/C3) or tenants (Q)"]
    D --> E["interleaved benchmark<br/>warm-up per configuration,<br/>then every request × configuration"]
    E --> F["stop loads"]
    F --> G["network_post.json"]
    G --> H["clear shaping"]
    H --> I{"validity gates:<br/>probes in tolerance, 0 drops,<br/>loads alive, no spill,<br/>failure rate, correctness"}
    I -- valid --> J["validation_report.json<br/>S3 checkpoint + receipt"]
    I -- invalid --> K["move to invalid/<br/>rerun whole"]
```

### `prediction`: latency predictors and gate evaluations

| Folder | Content |
| --- | --- |
| `common/` | Campaign data shared by r2, r3 and the oracle: `campaign_data.py` (profiles and partitions from a campaign, task buckets, feature bundles), `contract.py` (task-feature and target validation), `parsing.py` (strict JSON, routing metadata), `task_features.py` (pre-execution features only: image size and bytes, prompt, task), `regression.py` |
| `r3/` | **The main run's predictor** ([r3 specification](predictor-v2/r3-specification.md)) |
| `r2/` | The test run's predictor ([r2 specification](predictor-v2/r2-specification.md)) with its G4, G5 and live policy, kept to reproduce the test run |
| `v1/` | The local prototype's schema-1 component predictor ([format](design/predictor-v1-format.md)) |

**r3, module by module:**

| File | Purpose |
| --- | --- |
| `units.py` | Request-cell units: one request in one cell, with its measured stage targets (`stage_targets`: edge, coding, exchange, server, residual) and its pre-execution inputs (`UnitInputs`); `crop_class`; partition readers |
| `models.py` | The three candidate models (schema `predictor-v2-r3`): `r3_component` = edge (a + b·k per edge load) + coding + server (a + b·k per configuration and cloud load) + network (warm-window transfer Φ over the measured goodput and RTT, window chosen on training from 64 KiB–4 MiB or unlimited) + residual; `r3_additive` (one linear model); `constant_median`. Combinations absent from training are marked unsupported |
| `pooling.py` | The check whether test-run data may be pooled with the main run's (it failed; r3 was fitted on main-run data only) |
| `evaluation.py` | Metrics (APE, P90), ranking and top-1 agreement, out-of-fold training review, the G3 decision |
| `g4.py` | G4: the frozen selector on the evaluation cells against the measured oracle, regret per load state, best static policy, and scenario criteria SC1–SC3 |
| `live.py` | `AdaptiveRunner`: sense, predict all five with frozen r3, select, execute, record |
| `g5.py` | G5 analysis: per-request oracle, regret, label counterfactual, the gate |

```mermaid
flowchart LR
    CAMP[("campaign output")] --> DER["derivation (g2v3-freeze extract)<br/>features · profiles · partitions<br/>training | validation (sealed) | evaluation"]
    DER --> FIT["run_predictor_r3.py<br/>pool · fit · review"]
    FIT --> PRED["predict<br/>(sealed predictions)"]
    PRED --> G3["validate once → G3"]
    FIT --> CAL[("frozen calibration<br/>r3_component")]
    CAL --> G4["run_g4_r3.py evaluate → G4"]
    CAL --> LIVE["live.py in the interleaved<br/>benchmark → G5 traces"]
    LIVE --> G5["analyze_g5_r3.py → G5"]
    CAL --> FINAL["fit_r3_final.py<br/>refit on all data"]
```

### `evaluation`: oracles, winners and analyses

| File | Purpose |
| --- | --- |
| `cell_winners.py` | Cell winners by median, the paired margin over the runner-up of another option with a cluster-bootstrap CI ("outright" when it excludes zero), and gate WR |
| `measured_oracle.py` | Measured-oracle tables for a campaign |
| `int8_quality.py` | The int8 admission rule (identical-answer share, VQA difference) |
| `win_region.py` | The win-region simulator that predicted each scenario's margin from test-run stage times before the main run (`Simulator`, `predict_cell`, `margin_threshold_ms`) |
| `oracle.py`, `adaptive_analysis.py`, `monitor_evaluation.py`, `network_trace.py`, `thesis_analysis.py` | The local prototype's offline oracle, adaptive-run audit, monitor audit, trace replay and paired analysis |

### `data`: manifests and VQA

| File | Purpose |
| --- | --- |
| `manifest.py` | `load_frozen_manifest`: content-verified JSONL manifests (revision, unique IDs, image SHA-256) |
| `vqa_import.py` | Deterministic import from the official VQA v2 val2014 files |
| `vqa_selection.py` | Exclusion-aware candidate order, crop strata, request splits (`build_g2v3_splits`), prompt templates |
| `vqa_export.py` | Predictions and question/annotation subsets in the official evaluator's format |

### `commands` and `cli.py`

`cli.py` builds the parser and routes each subcommand to `commands/`: `infer.py` (one-off edge, cloud, split and fake inference), `server.py` (`cloud-server`, `distributed-server`, `adaptive-server`), `benchmark.py`, `interleaved.py` (`interleaved-benchmark`, including `wait_for_cuda` and the choice of the r2 or r3 live runner by calibration schema), `adaptive.py`, `profile.py`, `calibrate.py`, `evaluate.py`, `vqa.py`, `config.py`. The full command table is in the [usage guide](usage.md#cli-reference).

## Scripts

Scripts are drivers and analyses with their own `--help`. Each writes its outputs to an explicit path and refuses to overwrite sealed or single-pass outputs.

| Folder | Scripts | Used for |
| --- | --- | --- |
| `scripts/analysis/` | `whatif_split.py` (win-region simulator: extract, backtest, design), `codec_ratio.py`, `fit_pca_basis.py`, `codec_screen.py`, `confirm_int8.py`, `record_configuration_space.py`, `gate_wr.py`, `g2v3_final_analysis.py`, `g2v3_figures.py`, `g2v3_posthoc.py` (the post-hoc analyses PH1–PH10), `pilot_inputs.py` (reads the test run's files from commit `58d9674`) | Main-run design checks, the final analysis, the post-hoc analyses and the thesis figures |
| `scripts/campaign/` | `run_g2v2_campaign.py` (the supervisor entry point: `run`, `preflight`, `status`, `stop`), `build_g2v2_reference.py` (same-device references), `calibrate_g2v3_loads.py`, `calibrate_edge_probe.py`, `build_g5_sensing.py`, `analyze_g5_r3.py`, `rehearse_g2v3.py`, `rehearse_g5_g2v3.py`; the test run's `rehearse_g2v2_faults.py`, `derive_g2v2_tables.py`, `estimate_aws_winners.py`, `report_g2v2plus_baseline.py`, `analyze_g5.py`, `final_analysis.py`, `thesis_figures.py`, `check_campaign_correctness.py` | Running, rehearsing and analysing campaigns |
| `scripts/prediction/` | `run_predictor_r3.py` (pool, fit, review, predict, validate), `run_g4_r3.py` (best-static, freeze, evaluate), `fit_r3_final.py`; the test run's `run_predictor_r2.py`, `run_g4_r2.py` | G3, G4, r3-final |
| `scripts/cloud/` | Image build, publish and provenance, host bootstrap, runtime validation, container smoke, AWS preflight, the Terraform credential bridge | AWS (see [infrastructure](infrastructure.md#workstation-tooling-and-ci)) |
| `scripts/network/` | `tcp_rtt_probe.py` (echo server and probe), `warm_transfer_check.py` (gate L1) | Link measurement |
| `scripts/vqa/` | `build_g2v3_requests.py` (candidates, walk, calibration, requests), `run_g2v3_prompt_rules.py`, `score_campaign_vqa.py`, `run_official_vqa_eval.py`, `fetch_vqa_subset_images.py`; the test run's `build_request_split.py`, `score_prompt_calibration.py`, `select_vqa_candidates.py` | Requests, prompts and official VQA scoring |
| `scripts/model/` | `probe_moondream.py`, `inspect_model_artifact.py`, `transfer_pinned_model.py` | Model feasibility and cache handling |
| `scripts/docs/` | `aws_deployment_diagram.py`: the AWS deployment figure from the official AWS icon package | Documentation figures |
| `scripts/verification/` | Local decomposition, cloud and split equivalence and stability checks, `run_local_correctness_campaign.sh` | Correctness on one machine |

## Configuration files

| Folder | Content |
| --- | --- |
| `configs/model/` | `moondream2.yaml` (revision, dtype, generation), `moondream2_artifact.yaml` (pinned hashes), fake models |
| `configs/hardware/` | Host inventories: the AWS edge and cloud, local hosts |
| `configs/experiments/` | Experiment YAMLs: `aws_vqa_v3.yaml` and `aws_vqa_v3_long.yaml` (main run), `g2v3_calibration/` (prompt rules), calibration, local, fake and rehearsal configs |
| `configs/campaigns/` | Grid and settings: `g2v3_grid.json` (the frozen main-run grid), `g2v3_aws*.example.json` (campaign, pilot, drill), loopback rehearsal settings |
| `configs/profiles/` | Grids and profile specifications: `aws_grid_g2v3.json`, `aws_pilot_grid_g2v3.json`, `aws_g5_g2v3_traces.json`, `aws_g5_g2v3_pilot.json`, rehearsal grids, `local_fixture.json` |
| `configs/evaluation/` | Request splits: `vqa_split_v3*.json` (short, long, pilot, G5), rehearsal splits, the prototype's thesis diagnostic |
| `configs/edge_load/`, `configs/cloud_load/`, `configs/tenant_load/` | Load levels: L1; C2 and the C3 candidates (`levels_v3.json`); Q |
| `configs/g5/` | G5 inputs: the frozen r3 calibration, sensing rules (template and calibrated), task features per task, the test run's r2 files |
| `configs/predictor/` | Dataset contracts for the derivations, the prototype's holdout |
| `configs/cloud/` | `image_provenance.json`: the build inputs the image verifier checks |
| `configs/adaptive/`, `configs/oracle/`, `configs/network_traces/` | The local prototype's replay, oracle and synthetic trace inputs |

Grids pin the protocol's SHA-256 and the G5 grids pin their calibration, sensing and feature files, so a changed input is refused at preflight.

## Container and infrastructure code

| Path | Content |
| --- | --- |
| `container/Dockerfile` | One image for both roles: digest-pinned `python:3.11-slim-bookworm`, the locked CUDA 12.8 dependencies, `src/`, `configs/`, `scripts/`, `docs/protocols/`, iperf3, iproute2, the AWS CLI; runs as UID 10001; provenance labels and checks |
| `container/verify_image.py`, `verify_cache.py` | Build-time provenance and dependency checks; start-up check of the model cache against the artifact manifest |
| `container/compose.{cloud,edge,orchestrator}.yaml`, `*.service` | The services and their systemd wrappers |
| `infra/terraform/`, `infra/cloud-init/`, `infra/runtime/` | The AWS deployment |

All of it is described in [infrastructure](infrastructure.md) and the [container runtime contract](design/container-runtime.md).

## Tests and quality checks

`tests/` mirrors the package (`benchmark/`, `campaign/`, `cli/`, `cloud/`, `core/`, `data/`, `evaluation/`, `execution/`, `models/`, `prediction/`, `scheduler/`, `transport/`) and runs on the CPU with the fake adapter: no GPU, no model download, no AWS. Notable tests:
- `tests/campaign/test_g2v3_rehearsal.py`: the integration rehearsal (gate R1) over loopback with injected faults;
- `tests/transport/test_g2v3_faults.py`: protocol-level faults;
- `tests/prediction/test_r3*.py`: r3 fitting, G4 and G5 on synthetic campaigns;
- `tests/test_repository_terms.py`: the repository term check (gate X1).

| Check | Command | CI |
| --- | --- | --- |
| Lint | `ruff check .` | yes |
| Types | `mypy` (strict, on `src/`) | yes |
| Tests | `pytest --cov=adaptive_vlm` (coverage floor 80%) | yes |
| Terraform | `fmt -check`, `validate`, `test` per stack | on infrastructure changes |

## Conventions

- **Fail closed.** Unknown fields, hash mismatches, missing evidence and changed inputs on resume are errors, never warnings.
- **Every artifact is traceable.** Run manifests record the config, manifest and image hashes, the git commit (or the image's build record), the host inventory and the seed.
- **Single-pass outputs.** Sealed partitions are mode 000 until their single use; `validate` and `evaluate` refuse a second run.
- **Atomic writes.** JSON is written to a temporary file and renamed; journals are appended and fsynced per attempt.
- **No outcome in a decision.** Predictors read only pre-execution features and sensed state.
- **`src/` is frozen.** Every file under `src/adaptive_vlm/` is byte-identical to the G5 campaign source and is pinned by SHA-256: ten files by the [G4 specification](../results/g2v3-g4-20261127/g4_specification.json), and all of them by the G5 reference bundles (`results/g2v3-g5-20261128/references/`). `run_g4_r3.py evaluate` refuses to run after any change to a pinned file. New analysis code therefore lives in `scripts/`, and even comment-only edits to `src/` need a new reference build.

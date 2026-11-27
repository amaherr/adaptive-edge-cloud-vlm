"""Interleaved benchmark command: G2 v2's three placements or G2 v2+'s five."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from adaptive_vlm.artifacts import create_run_manifest
from adaptive_vlm.benchmark.edge_load import (
    NO_LOAD,
    LoadGeneratorFailure,
    LoadLevel,
    level_conditions,
    load_levels,
    make_generator,
)
from adaptive_vlm.benchmark.interleaved import (
    ALL_PLACEMENTS,
    DEVICE_RESTART_EXIT_CODE,
    ENVIRONMENT_RESTART_EXIT_CODE,
    PLACEMENTS,
    DeviceContextFailure,
    run_interleaved_benchmark,
)
from adaptive_vlm.config import (
    ConfigError,
    ExecutionMode,
    load_experiment_config,
    model_contract_fingerprint,
)
from adaptive_vlm.contracts import RunManifest
from adaptive_vlm.data.manifest import load_frozen_manifest
from adaptive_vlm.determinism import seed_everything
from adaptive_vlm.environment import collect_environment, disable_core_dumps
from adaptive_vlm.execution.base import ExecutionPolicy
from adaptive_vlm.execution.cloud import CloudExecutionPolicy
from adaptive_vlm.execution.distributed import DistributedExecutionPolicy
from adaptive_vlm.execution.local import LocalExecutionPolicy
from adaptive_vlm.models.base import ModelMetadata
from adaptive_vlm.models.fake import FakeModelAdapter, fake_tensor_payload
from adaptive_vlm.process import exit_with_parent, terminate_on_sigterm
from adaptive_vlm.progress import ProgressReporter
from adaptive_vlm.resource_state import (
    Snapshot,
    combine,
    gpu_state_source,
    host_memory_snapshot,
)
from adaptive_vlm.scheduler.configuration import SPEC_BY_PLACEMENT
from adaptive_vlm.transport.tensors import TensorPayload

CUDA_CHECKS = 6
CUDA_CHECK_INTERVAL_S = 10.0
_CUDA_CHECK = (
    "import sys, torch\n"
    "torch.cuda.init()\n"
    "sys.exit(0 if torch.cuda.device_count() > 0 else 1)\n"
)


def wait_for_cuda(
    checks: int = CUDA_CHECKS,
    interval_s: float = CUDA_CHECK_INTERVAL_S,
    run: Callable[[], int] | None = None,
    sleep: Callable[[float], None] | None = None,
) -> int:
    """Wait, a bounded number of times, until a fresh process sees a CUDA GPU.

    Twice in the G2 v3 campaign the edge benchmark failed at start-up with
    "No CUDA GPUs are available", and a plain restart worked. Each check runs
    in its own process, because a failed CUDA initialisation stays cached in
    the process that tried it. Returns the number of checks used.
    """

    import subprocess
    import sys
    import time

    probe = run or (
        lambda: (
            subprocess.run(
                [sys.executable, "-c", _CUDA_CHECK], capture_output=True, timeout=120
            ).returncode
        )
    )
    pause = sleep or time.sleep
    for check in range(1, checks + 1):
        if probe() == 0:
            return check
        if check < checks:
            pause(interval_s)
    raise RuntimeError(f"no CUDA GPU visible after {checks} checks")


def _request_ids(args: argparse.Namespace, manifest_ids: list[str]) -> list[str]:
    if args.split is None:
        if args.split_name is not None:
            raise ConfigError("--split-name requires --split")
        return manifest_ids
    if args.split_name is None:
        raise ConfigError("--split requires --split-name")
    split = json.loads(args.split.read_text(encoding="utf-8"))
    key = f"{args.split_name}_request_ids"
    if key not in split:
        raise ConfigError(f"split file has no {key}")
    return sorted(str(rid) for rid in split[key])


def run_interleaved_benchmark_command(args: argparse.Namespace) -> int:
    progress = ProgressReporter(args.verbose)
    disable_core_dumps()
    # Die with the supervisor, and let SIGTERM run cleanup (stopping the load
    # generator) instead of killing this process outright.
    exit_with_parent()
    terminate_on_sigterm()
    config = load_experiment_config(args.config)
    manifest = load_frozen_manifest(
        args.manifest or config.dataset.manifest_path,
        expected_revision=config.dataset.revision,
    )
    placements = [p for p in ALL_PLACEMENTS if p in args.placements]
    if len(placements) != len(args.placements):
        raise ConfigError("--placements must not repeat a placement")
    if config.model.adapter not in {"fake", "moondream2"}:
        raise ConfigError(f"unsupported model adapter: {config.model.adapter}")
    specs = {p: SPEC_BY_PLACEMENT[p] for p in placements}
    remote = [p for p in placements if specs[p].mode is not ExecutionMode.EDGE]
    if remote and config.cloud.status == "pending":
        raise ConfigError("remote placements require declared cloud hardware")
    request_ids = _request_ids(args, [item.request_id for item in manifest.items])
    repetitions = (
        list(args.repetition_indices)
        if args.repetition_indices
        else list(range(config.runtime.measured_repetitions))
    )
    warmups = (
        args.warmups if args.warmups is not None else config.runtime.warmup_requests
    )

    seeded = seed_everything(config.runtime.seed)
    environment = collect_environment()
    environment["seeded_providers"] = list(seeded)
    edge_uses_gpu = any(spec.mode is not ExecutionMode.CLOUD for spec in specs.values())
    model = ModelMetadata(
        model_id=config.model.model_id,
        revision=config.model.revision,
        fingerprint=model_contract_fingerprint(config.model),
    )

    adapter: Any = None
    serializer = TensorPayload.from_torch
    if edge_uses_gpu:
        if config.model.adapter == "fake":
            adapter = FakeModelAdapter()
            serializer = fake_tensor_payload
        else:
            if args.artifact_manifest is None:
                raise ConfigError(
                    "Moondream edge placements require --artifact-manifest"
                )
            from adaptive_vlm.models.moondream.adapter import MoondreamAdapter

            if args.edge_device.startswith("cuda"):
                wait_for_cuda()
            with progress.phase("Loading verified shared edge model"):
                adapter = MoondreamAdapter.from_pretrained(
                    config.model,
                    cache_dir=args.cache_dir,
                    artifact_manifest=args.artifact_manifest,
                    vision_device=args.edge_device,
                    text_device=args.edge_device,
                    offline=args.offline,
                    components="full" if "edge" in placements else "vision",
                )

    policies: dict[str, ExecutionPolicy] = {}
    run_manifests: dict[str, RunManifest] = {}
    for placement in placements:
        spec = specs[placement]
        policy: ExecutionPolicy
        if spec.mode is ExecutionMode.EDGE:
            policy = LocalExecutionPolicy(adapter)
        elif spec.mode is ExecutionMode.CLOUD:
            policy = CloudExecutionPolicy(transport=config.transport, model=model)
        else:
            policy = DistributedExecutionPolicy(
                encoder=adapter,
                transport=config.transport,
                model=model,
                tensor_serializer=serializer,
                payload_format=spec.payload or "bf16",
            )
        if isinstance(policy, (CloudExecutionPolicy, DistributedExecutionPolicy)):
            with progress.phase(f"Checking remote model contract for {placement}"):
                if not policy.health().ready:
                    raise RuntimeError("remote server is not ready")
                if spec.remote_path not in policy.capabilities().paths:
                    raise RuntimeError(
                        f"remote server does not offer {spec.remote_path}"
                    )
        policies[placement] = policy
        placement_environment = dict(environment)
        is_edge = spec.mode is ExecutionMode.EDGE
        placement_environment["execution_placement"] = {
            "mode": spec.mode.value,
            "placement": placement,
            "configuration_id": spec.id.value,
            "vision_device": (
                "remote" if spec.mode is ExecutionMode.CLOUD else args.edge_device
            ),
            "text_device": args.edge_device if is_edge else "remote",
            "shared_edge_adapter": edge_uses_gpu
            and spec.mode is not ExecutionMode.CLOUD,
            "payload": spec.payload,
            "remote": f"{config.transport.host}:{config.transport.port}",
            "interleaved": True,
        }
        run_manifests[placement] = create_run_manifest(
            config, placement_environment, dataset_manifest_sha256=manifest.sha256
        )

    load_level = _load_level(args)
    generator = (
        make_generator(
            load_level,
            directory=args.run_dir.parent / f".{args.run_dir.name}-edge-load",
            device=args.edge_device,
        )
        if load_level is not None
        else None
    )
    sources: list[Callable[[], Snapshot]] = []
    if args.resource_state:
        index = _device_index(args.edge_device)
        sources += [gpu_state_source(index), host_memory_snapshot]
    if generator is not None:
        sources.append(generator.snapshot)
    state_probe = combine(*sources, prefix="edge_") if sources else None
    adaptive = _adaptive_runner(args, policies)
    if adaptive is not None:
        run_manifests["adaptive"] = create_run_manifest(
            config,
            {**environment, "execution_placement": {"placement": "adaptive"}},
            dataset_manifest_sha256=manifest.sha256,
        )
    try:
        if generator is not None:
            with progress.phase(
                f"Starting edge load {load_level.name if load_level else ''}"
            ):
                generator.start()
        summary = run_interleaved_benchmark(
            config=config,
            manifest=manifest,
            policies=policies,
            run_manifests=run_manifests,
            run_dir=args.run_dir,
            request_ids=request_ids,
            repetitions=repetitions,
            warmups=warmups,
            seed=args.order_seed,
            state_probe=state_probe,
            precondition=generator.check if generator is not None else None,
            conditions=(
                {
                    **level_conditions(load_level),
                    "cloud_load_level": args.cloud_load_level,
                }
                if args.cloud_load_level
                else level_conditions(load_level)
            ),
            resume=args.resume,
            max_consecutive_failures=args.max_consecutive_failures,
            adaptive=adaptive,
        )
    except DeviceContextFailure as exc:
        print(f"error: {exc}", flush=True)
        return DEVICE_RESTART_EXIT_CODE
    except LoadGeneratorFailure as exc:
        print(f"error: {exc}; resume restarts the load generator", flush=True)
        return ENVIRONMENT_RESTART_EXIT_CODE
    finally:
        if adaptive is not None:
            adaptive.close()
        if generator is not None:
            final = generator.stop()
            progress.info(f"Edge load stopped: {json.dumps(final, sort_keys=True)}")
    print(json.dumps(summary["placements"], indent=2, sort_keys=True))
    return 0


def _adaptive_runner(
    args: argparse.Namespace,
    policies: dict[str, ExecutionPolicy],
) -> Any:
    """The G5 adaptive placement (amendment A4), or None without the flags."""

    if args.adaptive_calibration is None:
        return None
    import hashlib

    from adaptive_vlm.prediction.r2 import live as r2_live
    from adaptive_vlm.prediction.r3 import live as r3_live
    from adaptive_vlm.scheduler.sensing import (
        BackgroundCloudState,
        SensingConfig,
        Sensor,
        network_from_probe,
        torch_edge_probe,
    )

    for flag in ("adaptive_sensing", "adaptive_features", "adaptive_network_probe"):
        if getattr(args, flag) is None:
            raise ConfigError(f"--{flag.replace('_', '-')} is required with G5")
    by_id = {SPEC_BY_PLACEMENT[p].id.value: policy for p, policy in policies.items()}
    remote = next(
        (
            policy
            for policy in policies.values()
            if isinstance(policy, CloudExecutionPolicy)
        ),
        None,
    )
    if remote is None:
        raise ConfigError("the adaptive placement needs the cloud placement")
    calibration_bytes = args.adaptive_calibration.read_bytes()
    sensing, sensing_sha = SensingConfig.load(args.adaptive_sensing)
    if args.adaptive_edge_probe == "torch":
        edge_probe = torch_edge_probe(
            args.edge_device,
            sensing.edge_probe_matrix,
            sensing.edge_probe_repetitions,
            sensing.edge_probe_synchronize_each,
        )
    else:  # loopback rehearsal with the fake model: a fixed reading
        value = float(args.adaptive_edge_probe.removeprefix("fixed:"))
        edge_probe = lambda: value  # noqa: E731
    features = json.loads(args.adaptive_features.read_text(encoding="utf-8"))
    if args.adaptive_network:  # loopback rehearsal: no shaped link to probe
        _, bps, rtt = args.adaptive_network.split(":")
        network = (float(bps), float(rtt))
    else:
        network = network_from_probe(args.adaptive_network_probe)
    cloud = BackgroundCloudState(
        lambda: remote.health().server_state, sensing.cloud_poll_interval_s
    )
    cloud.start()
    sensor = Sensor(
        sensing,
        edge_probe=edge_probe,
        cloud_state=cloud.latest,
        network=network,
    )
    calibration = json.loads(calibration_bytes)
    # G2 v3 (amendment A9) runs the frozen r3 model; G2 v2+ ran r2.
    live = r3_live if calibration.get("schema") == "predictor-v2-r3" else r2_live
    record = live.AdaptiveRecord(
        calibration_sha256=hashlib.sha256(calibration_bytes).hexdigest(),
        sensing_sha256=sensing_sha,
        network_probe_sha256=hashlib.sha256(
            args.adaptive_network_probe.read_bytes()
        ).hexdigest(),
        task=features["task"],
    )
    return live.AdaptiveRunner(
        calibration=calibration,
        record=record,
        sensor=sensor,
        policies=by_id,
        features=features["tasks"],
        observe=cloud.observe,
        close=cloud.stop,
    )


def add_interleaved_parser(
    subcommands: Any,
) -> argparse.ArgumentParser:
    parser: argparse.ArgumentParser = subcommands.add_parser(
        "interleaved-benchmark",
        help="Run every placement per request in a seeded interleaved order",
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--split", type=Path, help="Split file with *_request_ids")
    parser.add_argument("--split-name", help="training, validation or evaluation")
    parser.add_argument(
        "--placements",
        nargs="+",
        choices=ALL_PLACEMENTS,
        default=list(PLACEMENTS),
        help="Run directories to measure (default: G2 v2's three)",
    )
    parser.add_argument("--order-seed", required=True, type=int)
    parser.add_argument(
        "--repetition-indices",
        type=int,
        nargs="+",
        help="Repetition indices to run (default: all configured repetitions)",
    )
    parser.add_argument("--warmups", type=int)
    parser.add_argument("--artifact-manifest", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=Path(".model-cache"))
    parser.add_argument("--edge-device", default="cuda:0")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-consecutive-failures", type=int, default=0)
    parser.add_argument(
        "--resource-state",
        action="store_true",
        help=(
            "Record edge GPU (NVML) and host memory state before every timed request"
        ),
    )
    parser.add_argument(
        "--edge-load-config", type=Path, help="Edge-load levels JSON (L1, L2, ...)"
    )
    parser.add_argument(
        "--edge-load-level",
        default=NO_LOAD,
        help="L0 (no load, default) or a level from --edge-load-config",
    )
    parser.add_argument(
        "--cloud-load-level",
        help=(
            "Cloud-load level the campaign runs this sub-block under (C0, C1); "
            "recorded in the plan only, the supervisor drives the cloud worker"
        ),
    )
    adaptive = parser.add_argument_group("G5 adaptive placement (amendment A4)")
    adaptive.add_argument(
        "--adaptive-calibration", type=Path, help="Frozen r2_component calibration"
    )
    adaptive.add_argument("--adaptive-sensing", type=Path, help="G5 sensing JSON")
    adaptive.add_argument(
        "--adaptive-features", type=Path, help="Pre-execution task features JSON"
    )
    adaptive.add_argument(
        "--adaptive-network-probe",
        type=Path,
        help="Latest periodic network probe (the sub-block's network_pre.json)",
    )
    adaptive.add_argument(
        "--adaptive-network",
        help="'fixed:<uplink bps>:<rtt ms>' for loopback rehearsal (no shaped link)",
    )
    adaptive.add_argument(
        "--adaptive-edge-probe",
        default="torch",
        help="'torch' (edge GPU timing probe) or 'fixed:<ms>' for loopback",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def _device_index(device: str) -> int:
    return int(device.split(":", 1)[1]) if device.startswith("cuda:") else 0


def _load_level(args: argparse.Namespace) -> LoadLevel | None:
    if args.edge_load_level == NO_LOAD:
        return None
    if args.edge_load_config is None:
        raise ConfigError("--edge-load-level other than L0 needs --edge-load-config")
    levels = load_levels(args.edge_load_config)
    if args.edge_load_level not in levels:
        raise ConfigError(
            f"unknown edge-load level {args.edge_load_level}; "
            f"choose L0 or one of {sorted(levels)}"
        )
    return levels[args.edge_load_level]

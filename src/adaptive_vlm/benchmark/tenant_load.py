"""Tenant load (G2 v3 load Q): control commands run on the cloud, plus probes.

Q is real Moondream tenant processes sharing the cloud GPU with the inference
server, without batching, at a declared utilization (protocol section 4.3).
The supervisor sends one short control command per sub-block through its
cloud runner (SSM into the inference container on AWS, a local shell in
rehearsals)::

    python -m adaptive_vlm.benchmark.tenant_load start --tenants 2 \\
        --think-ms 400 --config <yaml> --manifest <jsonl> [--artifact-manifest ...]
    python -m adaptive_vlm.benchmark.tenant_load utilization --window-s 60
    python -m adaptive_vlm.benchmark.tenant_load status | stop | reap

Each prints one JSON object. ``start`` stops any leftover tenant, launches one
detached ``tenant_worker`` per tenant and waits until every tenant has
served a request. ``utilization`` samples NVML GPU utilization every 0.5 s
for the window and reports the mean. Tenant *i* writes its heartbeat to
``<stem>.w<i><suffix>`` next to the given file (tenant 0 to the file itself).

The inference server reads the heartbeats (``--tenant-heartbeat``) and reports
``tenant_level``, ``tenant_alive`` (every tenant alive), ``tenant_count``,
``tenant_heartbeat_age_s`` (the oldest) and ``tenant_requests`` with every
response as ``server_state_*``, which the sub-block gate checks (rule 7).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from adaptive_vlm.benchmark.cloud_load import (
    MAX_WORKERS,
    find_workers,
    pid_alive,
    read_heartbeat,
    worker_heartbeat,
    worker_heartbeats,
)
from adaptive_vlm.contracts import MetricValue

TENANT_LOAD = "Q"
WORKER_MODULE = "adaptive_vlm.benchmark.tenant_worker"
DEFAULT_HEARTBEAT = Path("/tmp/adaptive-vlm-tenant-load/heartbeat.json")
STOP_GRACE_S = 20.0


@dataclass(frozen=True)
class TenantLevel:
    """How many tenants, how long each waits between requests, and the target.

    ``manifest_path`` (the tenants' own requests) and ``config_path`` (the
    experiment config naming the model) are relative to the repository root,
    so they resolve on either host. The band is NVML GPU utilization (percent)
    over ``window_s`` with the tenants as the only load.
    """

    name: str
    tenants: int
    think_ms: float
    manifest_path: str
    config_path: str
    utilization_band_percent: tuple[float, float] = (45.0, 55.0)
    window_s: float = 60.0

    def __post_init__(self) -> None:
        if self.name != TENANT_LOAD:
            raise ValueError(f"the tenant load level is {TENANT_LOAD}")
        if not 1 <= self.tenants <= MAX_WORKERS:
            raise ValueError(f"tenants must be in 1..{MAX_WORKERS}")
        low, high = self.utilization_band_percent
        if not (
            math.isfinite(self.think_ms) and self.think_ms >= 0 and 0 <= low < high
        ):
            raise ValueError("think time must be non-negative and the band ordered")
        if self.window_s <= 0:
            raise ValueError("the utilization window must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_tenant_levels(path: Path) -> dict[str, TenantLevel]:
    """Read ``{"schema_version": 1, "levels": {"Q": {...}}}``; candidates are
    listed separately and become a level only after calibration."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or not isinstance(
        payload.get("levels"), dict
    ):
        raise ValueError("tenant levels need schema_version 1 and a levels map")
    levels = {}
    for name, values in payload["levels"].items():
        levels[name] = TenantLevel(
            name=name,
            tenants=int(values["tenants"]),
            think_ms=float(values["think_ms"]),
            manifest_path=str(values["manifest_path"]),
            config_path=str(values["config_path"]),
            utilization_band_percent=(
                float(values["utilization_band_percent"][0]),
                float(values["utilization_band_percent"][1]),
            ),
            window_s=float(values.get("window_s", 60.0)),
        )
    return levels


def heartbeat_source(
    heartbeat: Path, clock: Callable[[], float] = time.time
) -> Callable[[], dict[str, MetricValue]]:
    """Snapshot function for the inference server's resource-state sampler."""

    def snapshot() -> dict[str, MetricValue]:
        beats = [
            beat
            for beat in (read_heartbeat(path) for path in worker_heartbeats(heartbeat))
            if beat is not None
        ]
        if not beats:
            return {
                "tenant_level": None,
                "tenant_alive": False,
                "tenant_count": 0,
                "tenant_heartbeat_age_s": None,
                "tenant_requests": None,
            }
        now = clock()
        ages = [
            now - float(beat["updated_unix_s"])
            for beat in beats
            if isinstance(beat.get("updated_unix_s"), (int, float))
        ]
        return {
            "tenant_level": str(beats[0].get("level") or TENANT_LOAD),
            "tenant_alive": all(
                beat.get("status") == "running" and pid_alive(beat.get("pid"))
                for beat in beats
            ),
            "tenant_count": len(beats),
            "tenant_heartbeat_age_s": max(ages) if len(ages) == len(beats) else None,
            "tenant_requests": sum(int(beat.get("requests", 0)) for beat in beats),
        }

    return snapshot


def status(heartbeat: Path) -> dict[str, Any]:
    beats = [b for b in map(read_heartbeat, worker_heartbeats(heartbeat)) if b]
    pids = find_workers(heartbeat)
    return {
        "alive": bool(beats)
        and len(pids) >= len(beats)
        and all(b.get("status") == "running" for b in beats),
        "pids": pids,
        "tenants": len(beats),
        "heartbeats": beats,
    }


def stop(heartbeat: Path, *, grace_s: float = STOP_GRACE_S) -> dict[str, Any]:
    pids = find_workers(heartbeat)
    for pid in pids:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline and find_workers(heartbeat):
        time.sleep(0.2)
    for pid in find_workers(heartbeat):
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and find_workers(heartbeat):
        time.sleep(0.1)
    return {"stopped": pids, "remaining": find_workers(heartbeat)}


def start(
    heartbeat: Path,
    *,
    tenants: int,
    think_ms: float,
    config: Path,
    manifest: Path,
    device: str,
    timeout_s: float,
    model_arguments: Sequence[str] = (),
    worker: Sequence[str] | None = None,
) -> dict[str, Any]:
    if not 1 <= tenants <= MAX_WORKERS:
        raise ValueError(f"tenants must be in 1..{MAX_WORKERS}")
    leftovers = stop(heartbeat)
    if leftovers["remaining"]:
        raise RuntimeError(f"leftover tenants would not stop: {leftovers}")
    heartbeat.parent.mkdir(parents=True, exist_ok=True)
    for path in worker_heartbeats(heartbeat):
        path.unlink(missing_ok=True)
    paths = [worker_heartbeat(heartbeat, i) for i in range(tenants)]
    processes = []
    for index, path in enumerate(paths):
        command = [
            *(worker or [sys.executable, "-m", WORKER_MODULE]),
            "--config",
            str(config),
            "--manifest",
            str(manifest),
            "--device",
            device,
            "--think-ms",
            str(think_ms),
            "--tenant-index",
            str(index),
            *model_arguments,
            "--heartbeat",
            str(path),
            "--detached",
        ]
        with (heartbeat.parent / "tenant.log").open("ab") as log:
            processes.append(
                subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            )
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        for process in processes:
            if process.poll() is not None:
                stop(heartbeat)
                raise RuntimeError(f"tenant exited {process.returncode}")
        beats = [read_heartbeat(path) for path in paths]
        if all(
            beat is not None
            and beat.get("status") == "running"
            and int(beat.get("requests", 0)) >= 1
            for beat in beats
        ):
            return {
                "started": True,
                "pids": [process.pid for process in processes],
                "tenants": tenants,
                "heartbeats": beats,
            }
        time.sleep(0.2)
    stop(heartbeat)
    raise RuntimeError(f"{tenants} tenants did not start within {timeout_s:.0f}s")


def utilization(
    window_s: float,
    *,
    read: Callable[[], dict[str, MetricValue]] | None = None,
    period_s: float = 0.5,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Mean NVML GPU utilization over ``window_s`` (sampled every ``period_s``)."""

    if window_s <= 0 or period_s <= 0:
        raise ValueError("window and period must be positive")
    if read is None:
        from adaptive_vlm.resource_state import NvmlReader

        read = NvmlReader(0).snapshot
    samples: list[float] = []
    missing = 0
    for _ in range(max(1, round(window_s / period_s))):
        value = read().get("gpu_utilization_percent")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            samples.append(float(value))
        else:
            missing += 1
        sleep(period_s)
    return {
        "window_s": window_s,
        "period_s": period_s,
        "samples": len(samples),
        "missing_samples": missing,
        "mean_percent": mean(samples) if samples else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("start", "status", "stop", "reap", "utilization")
    )
    parser.add_argument("--heartbeat-file", type=Path, default=DEFAULT_HEARTBEAT)
    parser.add_argument("--tenants", type=int)
    parser.add_argument("--think-ms", type=float)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--artifact-manifest", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--timeout-s", type=float, default=600.0)
    parser.add_argument("--window-s", type=float, default=60.0)
    args = parser.parse_args(argv)
    try:
        if args.action == "start":
            if None in (args.tenants, args.think_ms, args.config, args.manifest):
                parser.error("start needs --tenants, --think-ms, --config, --manifest")
            model_arguments: list[str] = []
            if args.artifact_manifest is not None:
                model_arguments += ["--artifact-manifest", str(args.artifact_manifest)]
            if args.cache_dir is not None:
                model_arguments += ["--cache-dir", str(args.cache_dir)]
            if args.offline:
                model_arguments.append("--offline")
            result = start(
                args.heartbeat_file,
                tenants=args.tenants,
                think_ms=args.think_ms,
                config=args.config,
                manifest=args.manifest,
                device=args.device,
                timeout_s=args.timeout_s,
                model_arguments=model_arguments,
            )
        elif args.action == "status":
            result = status(args.heartbeat_file)
        elif args.action == "utilization":
            result = utilization(args.window_s)
        else:
            result = stop(args.heartbeat_file)
            if result["remaining"]:
                print(json.dumps(result, sort_keys=True), file=sys.stderr)
                return 1
    except (RuntimeError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}, sort_keys=True), file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

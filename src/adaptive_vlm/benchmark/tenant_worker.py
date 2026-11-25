"""One cloud tenant (G2 v3 load Q): a real model process serving its own requests.

Run as ``python -m adaptive_vlm.benchmark.tenant_worker`` on the cloud, in the
model environment; ``adaptive_vlm.benchmark.tenant_load start`` launches one
per tenant. The tenant loads the experiment's model on the cloud GPU (the
same pinned Moondream2 as the inference server, or the fake adapter in
rehearsals) and repeats: run one request from its own manifest, cycling in
order, then wait ``--think-ms``. It never batches and never touches the
measured requests. Every ``--heartbeat-s`` it atomically rewrites a JSON
heartbeat with its request count and busy share. SIGTERM or SIGINT stops it
with a final ``"status": "stopped"`` heartbeat.
"""

from __future__ import annotations

import argparse
import itertools
import os
import signal
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from adaptive_vlm.benchmark.edge_load_worker import write_heartbeat
from adaptive_vlm.contracts import InferenceRequest, InferenceResult
from adaptive_vlm.process import exit_with_parent

TENANT_LEVEL = "Q"


def load_inference(
    config_path: Path,
    *,
    device: str,
    artifact_manifest: Path | None,
    cache_dir: Path,
    offline: bool,
) -> Callable[[InferenceRequest], InferenceResult]:
    """The cloud server's raw-image path for the configured model."""

    from adaptive_vlm.config import load_experiment_config

    config = load_experiment_config(config_path)
    if config.model.adapter == "fake":
        from adaptive_vlm.models.fake import FakeModelAdapter

        return FakeModelAdapter().generate
    if config.model.adapter != "moondream2" or artifact_manifest is None:
        raise ValueError("a Moondream2 tenant needs --artifact-manifest")
    from adaptive_vlm.models.moondream.adapter import MoondreamAdapter

    adapter = MoondreamAdapter.from_pretrained(
        config.model,
        cache_dir=cache_dir,
        artifact_manifest=artifact_manifest,
        vision_device=device,
        text_device=device,
        offline=offline,
    )
    return lambda request: adapter.run_monolithic(request).result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--artifact-manifest", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=Path(".model-cache"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--think-ms", type=float, required=True)
    parser.add_argument("--tenant-index", type=int, default=0)
    parser.add_argument("--heartbeat", type=Path, required=True)
    parser.add_argument("--heartbeat-s", type=float, default=1.0)
    parser.add_argument("--detached", action="store_true")
    args = parser.parse_args(argv)
    if not args.detached:
        exit_with_parent()
    if args.think_ms < 0:
        parser.error("think time must be non-negative")

    stopping = False

    def request_stop(signum: int, frame: Any) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    started = time.time()
    state: dict[str, Any] = {
        "status": "loading",
        "pid": os.getpid(),
        "level": TENANT_LEVEL,
        "tenant_index": args.tenant_index,
        "think_ms": args.think_ms,
        "started_unix_s": started,
        "updated_unix_s": started,
        "requests": 0,
        "failures": 0,
        "busy_s": 0.0,
    }
    write_heartbeat(args.heartbeat, state)

    from adaptive_vlm.data.manifest import load_frozen_manifest

    items = load_frozen_manifest(args.manifest).items
    if not items:
        parser.error("the tenant manifest is empty")
    infer = load_inference(
        args.config,
        device=args.device,
        artifact_manifest=args.artifact_manifest,
        cache_dir=args.cache_dir,
        offline=args.offline,
    )
    serving = time.time()
    state.update(status="running", serving_unix_s=serving)
    busy_s = 0.0
    requests = failures = 0
    last_ms: float | None = None
    next_beat = 0.0
    for item in itertools.cycle(items):
        if stopping:
            break
        begin = time.perf_counter()
        try:
            infer(item.to_request())
            requests += 1
        except Exception:  # a tenant keeps loading the GPU after one bad request
            failures += 1
        elapsed = time.perf_counter() - begin
        busy_s += elapsed
        last_ms = elapsed * 1000
        now = time.time()
        if now >= next_beat or requests == 1:
            wall = now - serving
            state.update(
                updated_unix_s=now,
                requests=requests,
                failures=failures,
                busy_s=busy_s,
                wall_s=wall,
                duty=busy_s / wall if wall > 0 else 0.0,
                last_request_ms=last_ms,
            )
            write_heartbeat(args.heartbeat, state)
            next_beat = now + args.heartbeat_s
        if args.think_ms > 0 and not stopping:
            time.sleep(args.think_ms / 1000)
    now = time.time()
    state.update(
        status="stopped",
        updated_unix_s=now,
        requests=requests,
        failures=failures,
        busy_s=busy_s,
        wall_s=now - serving,
        duty=busy_s / (now - serving) if now > serving else 0.0,
    )
    write_heartbeat(args.heartbeat, state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

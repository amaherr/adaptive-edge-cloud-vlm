"""Phase 8: calibrate C3 and the tenant load Q on the AWS pair (section 4.3).

Run on the edge, inside the campaign image, with the cloud service up, the
link unshaped and no edge load, using the campaign settings (for the cloud
runner and paths)::

    python scripts/campaign/calibrate_g2v3_loads.py c3 --settings <json> \\
        --output /artifacts/g2v3/calibration/c3.json [--write]
    python scripts/campaign/calibrate_g2v3_loads.py tenants --settings <json> \\
        --output /artifacts/g2v3/calibration/tenants.json [--write]

``c3`` sends 20 short-task calibration requests (prompt P1, never a G2 v3
request) through ``cloud/raw_image`` at C0 and then under each candidate of
``configs/cloud_load/levels_v3.json`` in order, and picks C3 by the rules in
``adaptive_vlm.campaign.calibration``. ``tenants`` searches the tenant count
and think time of ``configs/tenant_load/levels_v3.json``. With ``--write``
the chosen level is written into the levels file; commit it with the record.
"""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path
from typing import Any

from adaptive_vlm.benchmark.edge_load import LoadLevel
from adaptive_vlm.benchmark.tenant_load import TENANT_LOAD, TenantLevel
from adaptive_vlm.campaign.calibration import calibrate_c3, calibrate_tenants
from adaptive_vlm.campaign.cloud_load import CloudLoad
from adaptive_vlm.campaign.remote import LocalRunner, runner_from_settings
from adaptive_vlm.campaign.supervisor import load_settings
from adaptive_vlm.campaign.tenant_load import TenantLoad

ROOT = Path(__file__).resolve().parents[2]
CLOUD_LEVELS = ROOT / "configs/cloud_load/levels_v3.json"
TENANT_LEVELS = ROOT / "configs/tenant_load/levels_v3.json"
CONFIG = ROOT / "configs/experiments/aws_vqa_v3.yaml"
CALIBRATION = ROOT / "data/manifests/vqa_v2_g2v3_calibration/p1.jsonl"


def _runner(settings: dict[str, Any]) -> Any:
    return (
        runner_from_settings(settings)
        if settings["mode"] == "remote"
        else LocalRunner(timeout=900)
    )


def _python(settings: dict[str, Any]) -> list[str]:
    if settings["mode"] == "remote":
        return shlex.split(settings["cloud_python"])
    return [settings["python"]]


def measure_factory(config: Path, requests: int) -> Any:
    """Server times of ``requests`` calibration requests, after one warm-up."""

    from adaptive_vlm.config import load_experiment_config, model_contract_fingerprint
    from adaptive_vlm.data.manifest import load_frozen_manifest
    from adaptive_vlm.execution.cloud import CloudExecutionPolicy
    from adaptive_vlm.models.base import ModelMetadata

    loaded = load_experiment_config(config)
    model = ModelMetadata(
        model_id=loaded.model.model_id,
        revision=loaded.model.revision,
        fingerprint=model_contract_fingerprint(loaded.model),
    )
    items = load_frozen_manifest(CALIBRATION).items[: requests + 1]

    def measure() -> list[float]:
        policy = CloudExecutionPolicy(transport=loaded.transport, model=model)
        try:
            times = []
            for index, item in enumerate(items):
                result = policy.infer(item.to_request())
                if index:  # the first request warms the connection
                    times.append(float(result.metrics["server_total_ms"]))
            return times
        finally:
            policy.close()

    return measure


def c3(args: argparse.Namespace, settings: dict[str, Any]) -> dict[str, Any]:
    payload = json.loads(CLOUD_LEVELS.read_text())
    candidates = [
        (
            name,
            LoadLevel(
                name=name,
                working_set_mib=int(values["working_set_mib"]),
                busy_ms=float(values["busy_ms"]),
                idle_ms=float(values["idle_ms"]),
                workers=int(values.get("workers", 1)),
            ),
        )
        for name in payload["candidate_order"]
        for values in [payload["candidates"][name]]
    ]
    load = CloudLoad(
        _runner(settings),
        _python(settings),
        heartbeat=settings.get("cloud_load_heartbeat"),
        device=settings.get("cloud_device", "cuda:0"),
    )
    load.reap()
    record = calibrate_c3(
        measure=measure_factory(args.config, args.requests),
        start=load.start,
        stop=load.stop,
        candidates=candidates,
        band=tuple(payload["c3_band_server_time_ratio"]),  # type: ignore[arg-type]
    )
    if args.write and record["level"] is not None:
        payload["levels"]["C3"] = record["level"]
        CLOUD_LEVELS.write_text(json.dumps(payload, indent=2) + "\n", newline="\n")
    return record


def tenants(args: argparse.Namespace, settings: dict[str, Any]) -> dict[str, Any]:
    payload = json.loads(TENANT_LEVELS.read_text())
    defaults = payload["defaults"]
    base = Path(settings["cloud_repo"]) if settings["mode"] == "remote" else ROOT
    load = TenantLoad(
        _runner(settings),
        _python(settings),
        heartbeat=settings.get("tenant_load_heartbeat"),
        device=settings.get("cloud_device", "cuda:0"),
        model_arguments=list(settings.get("tenant_model_arguments", [])),
    )
    load.reap()
    band = tuple(defaults["utilization_band_percent"])

    def probe(count: int, think_ms: float) -> float | None:
        level = TenantLevel(
            TENANT_LOAD,
            count,
            think_ms,
            defaults["manifest_path"],
            defaults["config_path"],
            band,  # type: ignore[arg-type]
            float(defaults["window_s"]),
        )
        load.start(
            level,
            config=str(base / level.config_path),
            manifest=str(base / level.manifest_path),
        )
        try:
            value = load.utilization(level).get("mean_percent")
        finally:
            load.stop()
        return None if value is None else float(value)

    ranges = {
        int(values["tenants"]): (
            float(values["think_ms_search"][0]),
            float(values["think_ms_search"][1]),
        )
        for values in payload["candidates"].values()
    }
    record = calibrate_tenants(probe=probe, ranges=ranges, band=band)  # type: ignore[arg-type]
    if args.write and record["chosen"] is not None:
        payload["levels"]["Q"] = {**defaults, **record["chosen"]}
        TENANT_LEVELS.write_text(json.dumps(payload, indent=2) + "\n", newline="\n")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("c3", "tenants"))
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    settings = load_settings(args.settings.resolve(), ROOT)
    record = c3(args, settings) if args.step == "c3" else tenants(args, settings)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: record[k] for k in ("chosen",) if k in record}))


if __name__ == "__main__":
    main()

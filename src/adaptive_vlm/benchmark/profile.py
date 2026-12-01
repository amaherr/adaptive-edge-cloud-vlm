"""Turn validated fixed-policy benchmark attempts into versioned profile rows."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import median
from typing import Any, cast

from adaptive_vlm.artifacts import write_json_atomic
from adaptive_vlm.benchmark.heterogeneous_correctness import (
    PROTOCOL,
    evaluate_rows,
    verify_reference_evidence,
)
from adaptive_vlm.benchmark.interleaved import (
    placement_schedule,
    verify_interleave_parameters,
)
from adaptive_vlm.benchmark.runner import make_schedule
from adaptive_vlm.data.manifest import load_frozen_manifest
from adaptive_vlm.measurement import measure_call
from adaptive_vlm.scheduler.configuration import ALL_CONFIGURATIONS
from adaptive_vlm.timing import perf_counter_ns

_CONFIGURATIONS = {
    (spec.mode.value, spec.payload): spec.id.value for spec in ALL_CONFIGURATIONS
}
_PROJECTED_BYTES = {"bf16": 729 * 2048 * 2, "int8": 729 * 2048 + 729 * 2}


def _tensor_form(payload: str) -> str:
    """The tensor a payload carries before coding: bf16_zstd is coded bf16."""

    return "bf16" if payload == "bf16_zstd" else payload


def _uncoded(metrics: Mapping[str, Any], payload: Any) -> Any:
    """Projected tensor bytes before any codec (the wire size if uncoded)."""

    return metrics.get("projected_uncoded_bytes", payload)


def _configuration(plan: Mapping[str, Any]) -> str | None:
    """Configuration of a run plan; G2 v2 plans predate the payload field."""

    payload = plan.get("payload", "bf16" if plan["mode"] == "distributed" else None)
    return _CONFIGURATIONS.get((plan["mode"], payload))


def _placement(plan: Mapping[str, Any]) -> str:
    return str(plan.get("placement", plan["mode"]))


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _digest(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _metric(metrics: Mapping[str, Any], name: str, *, remote: bool) -> Any:
    return metrics.get(f"server_model_{name}" if remote else name)


def _measurement_call_overhead_ms() -> float:
    """Estimate CPU wrapper overhead against the same no-op without a wrapper."""

    bare: list[float] = []
    wrapped: list[float] = []

    def noop() -> None:
        return None

    for _ in range(1000):
        started = perf_counter_ns()
        noop()
        bare.append((perf_counter_ns() - started) / 1_000_000)
        started = perf_counter_ns()
        measure_call(noop)
        wrapped.append((perf_counter_ns() - started) / 1_000_000)
    return median(wrapped) - median(bare)


def _interleave_fields(
    plan: Mapping[str, Any], row: Mapping[str, Any]
) -> dict[str, Any]:
    """Pre-request observations of an interleaved run (absent for fixed runs).

    ``pre_request_state`` was read before the timer started, so it may be used
    as a predictor input; cloud ``server_state_*`` metrics are outcomes. The
    previous remote response's cloud state is an input (lagged by one).
    """

    if plan.get("interleave") is None:
        return {}
    conditions = plan.get("conditions") or {}
    return {
        "edge_load_level": conditions.get("edge_load_level", "L0"),
        "interleave_position": row.get("interleave_position"),
        "pre_request_state": row.get("resource_state"),
        "cloud_load_level": conditions.get("cloud_load_level", "C0"),
        "previous_cloud_state": row.get("previous_cloud_state"),
    }


def _read_run(
    run_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    plan = _read_json(run_dir / "plan.json")
    manifest = _read_json(run_dir / "run_manifest.json")
    saved_hash = plan.pop("plan_sha256", None)
    if saved_hash != _digest(plan):
        raise ValueError(f"plan hash mismatch: {run_dir}")
    plan["plan_sha256"] = saved_hash
    if manifest.get("config") != plan.get("config") or (
        manifest.get("dataset_manifest_sha256") != plan.get("dataset_manifest_sha256")
    ):
        raise ValueError(f"run manifest differs from plan: {run_dir}")
    expected = {trial["trial_id"]: trial for trial in plan["schedule"]}
    if len(expected) != len(plan["schedule"]):
        raise ValueError(f"duplicate scheduled trial: {run_dir}")
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line in (run_dir / "requests.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        trial_id = row.get("trial_id")
        if trial_id not in expected or trial_id in seen:
            raise ValueError(f"unknown or duplicate trial {trial_id}: {run_dir}")
        trial = expected[trial_id]
        for name in ("request_id", "warmup", "repetition"):
            if row.get(name) != trial[name]:
                raise ValueError(f"trial {trial_id} differs on {name}: {run_dir}")
        for name in (
            "plan_sha256",
            "config_sha256",
            "model_contract_sha256",
            "dataset_manifest_sha256",
        ):
            if row.get(name) != plan[name]:
                raise ValueError(f"trial {trial_id} differs on {name}: {run_dir}")
        if (
            row.get("run_id") != manifest.get("run_id")
            or row.get("mode") != plan["mode"]
        ):
            raise ValueError(f"trial {trial_id} has wrong run or mode: {run_dir}")
        seen.add(trial_id)
        rows.append(row)
    if seen != set(expected):
        raise ValueError(
            f"run has {len(expected) - len(seen)} missing trials: {run_dir}"
        )
    return plan, manifest, rows


def build_profile(
    *, run_dirs: Sequence[Path], specification: Path, output_dir: Path
) -> dict[str, Any]:
    """Validate provenance and emit a profile with failures and coverage counts."""

    if output_dir.exists():
        raise FileExistsError(f"profile output already exists: {output_dir}")
    spec = _read_json(specification)
    if spec.get("schema_version") != 1 or not spec.get("campaign_id"):
        raise ValueError("profile specification requires version 1 and campaign_id")
    correctness_protocol = spec.get("correctness_protocol", "strict-v1")
    if correctness_protocol not in {"strict-v1", PROTOCOL}:
        raise ValueError("unsupported correctness protocol")
    correctness_scope = spec.get("correctness_scope")
    if correctness_scope not in {None, "manifest", "measured"}:
        raise ValueError("correctness_scope must be manifest or measured")
    network = spec["network_state"]
    if not isinstance(network.get("controlled"), bool):
        raise ValueError("network_state.controlled must be boolean")
    if network["controlled"]:
        for name in ("uplink_bps", "downlink_bps", "rtt_ms"):
            value = network.get(name)
            if not isinstance(value, (int, float)) or value <= 0:
                raise ValueError(f"controlled network requires positive {name}")
        evidence = network.get("measurement_evidence_sha256")
        evidence_path = network.get("measurement_evidence_path")
        if (
            not isinstance(evidence, str)
            or len(evidence) != 64
            or not isinstance(evidence_path, str)
        ):
            raise ValueError("controlled network requires measurement evidence hash")
        source = (specification.parent / evidence_path).resolve(strict=True)
        if hashlib.sha256(source.read_bytes()).hexdigest() != evidence:
            raise ValueError("controlled network measurement evidence hash differs")
    if not network["controlled"] and any(
        network.get(name) is not None
        for name in ("uplink_bps", "downlink_bps", "rtt_ms")
    ):
        raise ValueError("uncontrolled network cannot claim measured bandwidth/RTT")
    if spec.get("requested_max_new_tokens") != 32:
        raise ValueError("profiles require the pinned 32-token generation contract")
    if not run_dirs:
        raise ValueError("at least one benchmark run is required")

    runs = [_read_run(path) for path in run_dirs]
    clocks = [
        run_manifest.get("environment", {}).get("duration_clock")
        for _, run_manifest, _ in runs
    ]
    if any(clock != clocks[0] for clock in clocks):
        raise ValueError("benchmark runs differ on duration clock")
    reference = runs[0][0]
    modes: set[str] = set()
    for plan, _, _ in runs:
        if _placement(plan) in modes:
            raise ValueError(f"duplicate configuration mode: {_placement(plan)}")
        modes.add(_placement(plan))
        for name in (
            "config_sha256",
            "model_contract_sha256",
            "dataset_manifest_sha256",
            "schedule",
            "interleave",
            "conditions",
        ):
            if plan.get(name) != reference.get(name):
                raise ValueError(f"benchmark runs differ on {name}")
        if _configuration(plan) is None:
            raise ValueError("unsupported configuration")
    config = reference["config"]
    if config["model"]["max_new_tokens"] != spec["requested_max_new_tokens"]:
        raise ValueError("profile token budget differs from benchmark model contract")
    dataset = config["dataset"]
    frozen = load_frozen_manifest(
        Path(dataset["manifest_path"]), expected_revision=dataset["revision"]
    )
    if frozen.sha256 != reference["dataset_manifest_sha256"]:
        raise ValueError("frozen manifest hash differs from benchmark plan")
    planned = reference["schedule"]
    interleave = reference.get("interleave")
    if interleave is not None:
        # Interleaved runs cover a recorded subset of request IDs and
        # repetitions; verify against the order those parameters reproduce.
        verify_interleave_parameters(interleave)
        unknown = set(interleave["request_ids"]) - {
            item.request_id for item in frozen.items
        }
        if unknown:
            raise ValueError("interleaved request IDs are not in the frozen manifest")
        if planned != placement_schedule(interleave):
            raise ValueError("benchmark schedule differs from frozen interleaved order")
        if {_placement(plan) for plan, _, _ in runs} != set(interleave["placements"]):
            raise ValueError("interleaved profile must include every placement")
    warmups = sum(bool(trial["warmup"]) for trial in planned)
    repetitions = (
        max(
            (int(trial["repetition"]) for trial in planned if not trial["warmup"]),
            default=-1,
        )
        + 1
    )
    expected_schedule = make_schedule(
        frozen,
        warmups=warmups,
        repetitions=repetitions,
        seed=int(config["runtime"]["seed"]),
    )
    if interleave is None and planned != [
        trial.to_dict() for trial in expected_schedule
    ]:
        raise ValueError("benchmark schedule differs from frozen seeded schedule")
    items = {item.request_id: item for item in frozen.items}
    rows_out: list[dict[str, Any]] = []
    for plan, run_manifest, rows in runs:
        mode = plan["mode"]
        remote = mode != "edge"
        configuration_id = _configuration(plan)
        placement = run_manifest.get("environment", {}).get("execution_placement", {})
        for row in rows:
            item = items[row["request_id"]]
            if row.get("image_sha256") != item.image_sha256:
                raise ValueError(f"image hash mismatch: {row['trial_id']}")
            metrics = row.get("metrics", {})
            success = row["status"] == "ok"
            if not isinstance(row.get("started_at_utc"), str) or not row[
                "started_at_utc"
            ].endswith("Z"):
                raise ValueError(f"missing trial timestamp: {row['trial_id']}")
            if success and not isinstance(metrics, dict):
                raise ValueError(f"missing metrics: {row['trial_id']}")
            required = (
                "prompt_tokens",
                "prompt_prefill_ms",
                "decode_ms",
                "output_tokens",
            )
            if success and config["model"]["adapter"] == "moondream2":
                for name in required:
                    if _metric(metrics, name, remote=remote) is None:
                        raise ValueError(f"missing {name}: {row['trial_id']}")
                for name in ("image_width", "image_height"):
                    image_value = (
                        metrics.get(name)
                        if mode == "distributed"
                        else _metric(metrics, name, remote=remote)
                    )
                    if image_value is None:
                        raise ValueError(f"missing {name}: {row['trial_id']}")
            exchange_ms = metrics.get("network_round_trip_ms") if success else None
            server_ms = metrics.get("server_total_ms") if success else None
            transport_residual = (
                float(exchange_ms) - float(server_ms)
                if exchange_ms is not None and server_ms is not None
                else None
            )
            if success and remote and transport_residual is None:
                raise ValueError(f"missing remote timing: {row['trial_id']}")
            request_wire = metrics.get("request_wire_bytes") if success else None
            response_wire = metrics.get("response_wire_bytes") if success else None
            payload = (
                metrics.get("projected_payload_bytes")
                if mode == "distributed"
                else metrics.get("image_bytes")
                if mode == "cloud"
                else None
            )
            if (
                success
                and remote
                and (
                    not isinstance(request_wire, int)
                    or not isinstance(response_wire, int)
                    or not isinstance(payload, int)
                    or request_wire < payload
                    or response_wire <= 0
                )
            ):
                raise ValueError(f"invalid wire-byte accounting: {row['trial_id']}")
            if (
                success
                and mode == "cloud"
                and payload != item.image_path.stat().st_size
            ):
                raise ValueError(
                    f"raw image payload differs from manifest: {row['trial_id']}"
                )
            if (
                success
                and remote
                and metrics.get("server_request_wire_bytes") != request_wire
            ):
                raise ValueError(
                    f"client/server request wire bytes differ: {row['trial_id']}"
                )
            if (
                success
                and remote
                and metrics.get("total_wire_bytes") is not None
                and metrics["total_wire_bytes"]
                != cast(int, request_wire) + cast(int, response_wire)
            ):
                raise ValueError(
                    f"total wire-byte accounting differs: {row['trial_id']}"
                )
            if (
                success
                and mode == "distributed"
                and config["model"]["adapter"] == "moondream2"
                and _uncoded(metrics, payload)
                != _PROJECTED_BYTES[_tensor_form(str(plan.get("payload", "bf16")))]
            ):
                raise ValueError(f"projected tensor payload differs: {row['trial_id']}")
            token_ids = row.get("output_token_ids", [])
            if (
                success
                and config["model"]["adapter"] == "moondream2"
                and (_metric(metrics, "output_tokens", remote=remote) != len(token_ids))
            ):
                raise ValueError(f"output token count differs: {row['trial_id']}")
            token_hash = (
                hashlib.sha256(
                    json.dumps(token_ids, separators=(",", ":")).encode()
                ).hexdigest()
                if success
                else None
            )
            stage_components = (
                [
                    metrics.get("edge_vision_end_to_end_ms"),
                    metrics.get("tensor_serialization_ms"),
                    exchange_ms,
                ]
                if mode == "distributed"
                else [metrics.get("image_read_ms"), exchange_ms]
                if mode == "cloud"
                else [metrics.get("end_to_end_ms")]
            )
            stage_sum = (
                sum(float(value) for value in stage_components)
                if success and all(value is not None for value in stage_components)
                else None
            )
            observed = float(row["observed_end_to_end_ms"])
            fields: dict[str, Any] = {
                "image_width": metrics.get("image_width")
                if mode == "distributed"
                else _metric(metrics, "image_width", remote=remote),
                "image_height": metrics.get("image_height")
                if mode == "distributed"
                else _metric(metrics, "image_height", remote=remote),
                "image_bytes": item.image_path.stat().st_size,
                "prompt_tokens": _metric(metrics, "prompt_tokens", remote=remote),
                "actual_output_tokens": len(token_ids) if success else None,
                "edge_vision_ms": metrics.get("vision_encoder_ms")
                if mode != "cloud"
                else None,
                "edge_projector_ms": metrics.get("projection_ms")
                if mode != "cloud"
                else None,
                "edge_total_ms": metrics.get("edge_vision_end_to_end_ms")
                if mode == "distributed"
                else metrics.get("end_to_end_ms")
                if mode == "edge"
                else None,
                "serialization_ms": metrics.get("tensor_serialization_ms"),
                # Edge coding after serialization (int8 quantization or a
                # codec) and its server-side inverse, inside server time.
                "codec_encode_ms": metrics.get(
                    "codec_encode_ms", metrics.get("quantize_ms")
                ),
                "codec_decode_ms": metrics.get(
                    "server_codec_decode_ms", metrics.get("server_dequantize_ms")
                ),
                "request_payload_bytes": payload,
                "request_wire_bytes": request_wire,
                "response_wire_bytes": response_wire,
                "network_exchange_ms": exchange_ms,
                "network_connect_ms": metrics.get("network_connect_ms"),
                "network_send_ms": metrics.get("network_send_ms"),
                "network_receive_ms": metrics.get("network_receive_ms"),
                "server_processing_ms": server_ms,
                "server_queue_at_arrival": metrics.get("server_queue_at_arrival"),
                "server_receive_queue_ms": None,
                "transport_residual_ms": transport_residual,
                "deserialization_ms": metrics.get(
                    "server_model_tensor_deserialization_ms"
                ),
                "image_prefill_ms": _metric(metrics, "image_prefill_ms", remote=remote),
                "image_encode_and_prefill_ms": _metric(
                    metrics, "image_encode_and_prefill_ms", remote=remote
                ),
                "prompt_prepare_ms": _metric(
                    metrics, "prompt_prepare_ms", remote=remote
                ),
                "prompt_prefill_ms": _metric(
                    metrics, "prompt_prefill_ms", remote=remote
                ),
                "decode_ms": _metric(metrics, "decode_ms", remote=remote),
                "edge_peak_allocated_mib": metrics.get("vision_cuda_peak_allocated_mib")
                if mode != "cloud"
                else None,
                "edge_peak_reserved_mib": metrics.get("vision_cuda_peak_reserved_mib")
                if mode != "cloud"
                else None,
                "edge_process_rss_mib": metrics.get("rss_after_mib")
                if mode != "cloud"
                else None,
                "cloud_peak_allocated_mib": metrics.get(
                    "server_model_text_cuda_peak_allocated_mib"
                ),
                "cloud_peak_reserved_mib": metrics.get(
                    "server_model_text_cuda_peak_reserved_mib"
                ),
                "cloud_process_rss_mib": metrics.get("server_model_rss_after_mib"),
                "stage_sum_ms": stage_sum,
                "scheduler_overhead_ms": None,
                "stage_residual_ms": observed - stage_sum
                if stage_sum is not None
                else None,
            }
            missing: dict[str, str] = {}
            for name, value in fields.items():
                if value is not None:
                    continue
                if not success:
                    reason = "failed_trial"
                elif name == "scheduler_overhead_ms":
                    reason = "fixed_policy_benchmark_no_scheduler"
                elif name == "server_receive_queue_ms":
                    reason = "sequential_server_queue_not_observable"
                elif name.startswith("cloud_") and mode == "edge":
                    reason = "no_cloud_execution"
                elif name.startswith("edge_") and mode == "cloud":
                    reason = "no_edge_model_execution"
                elif "peak_" in name and (
                    (
                        name.startswith("edge_")
                        and placement.get("vision_device") == "cpu"
                    )
                    or (name.startswith("cloud_") and spec.get("cloud_device") == "cpu")
                ):
                    reason = "cpu_placement_no_cuda_peak"
                elif (
                    name
                    in {
                        "serialization_ms",
                        "request_payload_bytes",
                        "request_wire_bytes",
                        "response_wire_bytes",
                        "network_exchange_ms",
                        "network_connect_ms",
                        "network_send_ms",
                        "network_receive_ms",
                        "server_processing_ms",
                        "server_queue_at_arrival",
                        "transport_residual_ms",
                        "deserialization_ms",
                    }
                    and mode == "edge"
                ):
                    reason = "local_execution_no_transport"
                elif name in {"codec_encode_ms", "codec_decode_ms"}:
                    reason = (
                        "uncoded_bf16_payload"
                        if mode == "distributed"
                        else "no_tensor_payload"
                    )
                elif name == "deserialization_ms" and mode == "cloud":
                    reason = "raw_image_no_tensor_deserialization"
                elif name == "image_prefill_ms" and mode == "cloud":
                    reason = "monolithic_image_encode_and_prefill_combined"
                elif name == "image_encode_and_prefill_ms" and mode != "cloud":
                    reason = "decomposed_path_separate_vision_and_prefill"
                else:
                    reason = "metric_unavailable"
                missing[name] = reason
            if success:
                missing["failure_reason"] = "successful_trial"
            else:
                missing["output_token_hash"] = "failed_trial"
            if row.get("quality_score") is None:
                missing["quality_score"] = (
                    "failed_trial" if not success else "unscored_task"
                )
            task_type = item.task_type if item.source == "vqa-v2-val2014" else None
            if task_type is None:
                missing["task_type"] = "not_recorded_in_frozen_manifest"
            for name in ("uplink_bps", "downlink_bps", "rtt_ms"):
                if network.get(name) is None:
                    missing[f"network_state.{name}"] = (
                        "uncontrolled_network"
                        if not network["controlled"]
                        else "measurement_unavailable"
                    )
            rows_out.append(
                {
                    "schema_version": 1,
                    "campaign_id": spec["campaign_id"],
                    "correctness_protocol": correctness_protocol,
                    "measured_at_utc": row.get("started_at_utc"),
                    "trial_id": row["trial_id"],
                    "request_id": row["request_id"],
                    "repetition": row["repetition"],
                    "configuration_id": configuration_id,
                    "run_id": row["run_id"],
                    "run_manifest_sha256": _digest(run_manifest),
                    "git_commit": run_manifest.get("git_commit"),
                    "git_dirty": run_manifest.get("git_dirty"),
                    "dependency_lock_sha256": run_manifest.get(
                        "dependency_lock_sha256"
                    ),
                    "plan_sha256": row["plan_sha256"],
                    "config_sha256": row["config_sha256"],
                    "model_contract_sha256": row["model_contract_sha256"],
                    "dataset_manifest_sha256": row["dataset_manifest_sha256"],
                    "host_pair_id": spec["host_pair_id"],
                    "placement_profile": placement,
                    "network_state": network,
                    "task_bucket": spec["task_bucket"],
                    "task_type": task_type,
                    "scoring_method": item.scoring,
                    "requested_max_new_tokens": 32,
                    "warmup": row["warmup"],
                    "status": row["status"],
                    "failure_reason": row.get("error_message") if not success else None,
                    "output_token_hash": token_hash,
                    "quality_score": row.get("quality_score"),
                    "observed_end_to_end_ms": observed,
                    "fields": fields,
                    "null_reasons": missing,
                    "raw_metrics": metrics,
                    **_interleave_fields(plan, row),
                }
            )
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    request_ids: dict[str, set[str]] = defaultdict(set)
    for row in rows_out:
        if row["warmup"]:
            continue
        key = row["configuration_id"]
        counts[key][row["status"]] += 1
        if row["status"] == "ok":
            request_ids[key].add(row["request_id"])
    coverage = {
        key: {
            "status_counts": dict(statuses),
            "successful_request_ids": len(request_ids[key]),
            "covered": statuses["ok"] >= 10 and len(request_ids[key]) >= 3,
            "failure_rate": (
                sum(count for status, count in statuses.items() if status != "ok")
                / sum(statuses.values())
            ),
        }
        for key, statuses in counts.items()
    }
    by_trial: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows_out:
        if not row["warmup"]:
            by_trial[row["trial_id"]].append(row)
    complete_triplets = [
        trio
        for trio in by_trial.values()
        if len(trio) == len(runs) and all(row["status"] == "ok" for row in trio)
    ]
    prompt_tokens_equal = all(
        len({row["fields"]["prompt_tokens"] for row in trio}) == 1
        for trio in complete_triplets
    )
    output_tokens_equal = all(
        len({row["output_token_hash"] for row in trio}) == 1
        for trio in complete_triplets
    )
    negative_transport_residuals = sum(
        row["fields"]["transport_residual_ms"] is not None
        and row["fields"]["transport_residual_ms"] < 0
        for row in rows_out
    )
    negative_stage_residuals = sum(
        row["fields"]["stage_residual_ms"] is not None
        and row["fields"]["stage_residual_ms"] < 0
        for row in rows_out
    )
    common_passed = (
        len(coverage) == len(runs)
        and all(value["covered"] for value in coverage.values())
        and len(complete_triplets) >= 10
        and prompt_tokens_equal
        and negative_transport_residuals == 0
        and negative_stage_residuals == 0
        and all(
            row["fields"]["stage_residual_ms"] is not None
            for row in rows_out
            if row["status"] == "ok"
        )
    )
    legacy_passed = common_passed and output_tokens_equal
    correctness: dict[str, Any] = {}
    local_passed = legacy_passed
    if correctness_protocol == PROTOCOL:
        evidence_name = spec.get("same_device_reference_evidence_path")
        evidence_sha = spec.get("same_device_reference_evidence_sha256")
        if not isinstance(evidence_name, str) or not isinstance(evidence_sha, str):
            raise ValueError("heterogeneous correctness requires same-device evidence")
        expected_devices = {
            host: config[host]["gpu"]
            for host in ("edge", "cloud")
            if isinstance(config.get(host, {}).get("gpu"), str)
        }
        proof = verify_reference_evidence(
            (specification.parent / evidence_name).resolve(strict=True),
            evidence_sha,
            frozen,
            reference["model_contract_sha256"],
            expected_devices=expected_devices,
        )
        if correctness_scope is None:
            # Scope to what the runs scheduled: a G2 v2 campaign sub-block
            # measures a subset of the manifest once (repetitions are separate
            # sub-blocks), so the full-manifest, two-repetition check cannot
            # apply. Decided from the plan's trials, never from outcomes.
            planned = [r for _, _, rows in runs for r in rows if not r["warmup"]]
            full = {r["request_id"] for r in planned} == {
                item.request_id for item in frozen.items
            } and len({r["repetition"] for r in planned}) >= 2
            correctness_scope = "manifest" if full else "measured"
        correctness = evaluate_rows(
            {_placement(plan): rows for plan, _, rows in runs},
            frozen,
            expected_outputs=proof.pop("_expected_outputs"),
            scope=correctness_scope,
        )
        correctness["same_device_reference"] = proof
        local_passed = common_passed and correctness["passed"]
    summary = {
        "schema_version": 1,
        "correctness_protocol": correctness_protocol,
        "legacy_strict_gate_passed": legacy_passed,
        "heterogeneous_correctness": correctness,
        "campaign_id": spec["campaign_id"],
        "duration_clock": clocks[0],
        "specification_sha256": hashlib.sha256(specification.read_bytes()).hexdigest(),
        "dataset_manifest_sha256": frozen.sha256,
        "model_contract_sha256": reference["model_contract_sha256"],
        "row_count": len(rows_out),
        "measurement_call_overhead_ms_median_cpu": _measurement_call_overhead_ms(),
        "warmup_rows": sum(bool(row["warmup"]) for row in rows_out),
        "complete_successful_triplets": len(complete_triplets),
        "complete_triplets_prompt_tokens_equal": prompt_tokens_equal,
        "complete_triplets_output_tokens_equal": output_tokens_equal,
        "coverage": coverage,
        "local_gate_passed": local_passed,
        "controlled_network_gate_passed": bool(network["controlled"]) and local_passed,
        "negative_transport_residuals": negative_transport_residuals,
        "negative_stage_residuals": negative_stage_residuals,
    }
    output_dir.mkdir(parents=True)
    (output_dir / "profile.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows_out),
        encoding="utf-8",
    )
    write_json_atomic(output_dir / "summary.json", summary)
    return summary

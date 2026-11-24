"""Task-feature and measured-target validation for campaign profile rows."""

from __future__ import annotations

from typing import Any

from adaptive_vlm.prediction.common.parsing import number
from adaptive_vlm.scheduler.configuration import CONFIGURATIONS

CONFIGURATION_IDS = frozenset(c.id.value for c in CONFIGURATIONS)


# The short task and the timed-only long-answer task.
TASK_BUCKETS = frozenset(
    {"vqa-short-answer-32-token-budget", "vqa-long-answer-32-token-budget"}
)


TASK_KEYS = frozenset(
    {
        "task_bucket",
        "image_bytes",
        "image_width",
        "image_height",
        "prompt_tokens",
        "requested_max_new_tokens",
    }
)


def validate_task_features(value: dict[str, Any]) -> None:
    if set(value) != TASK_KEYS:
        raise ValueError("task snapshot contains missing or forbidden features")
    if (
        value["task_bucket"] not in TASK_BUCKETS
        or value["requested_max_new_tokens"] != 32
    ):
        raise ValueError("task/generation contract mismatch")
    for name in TASK_KEYS - {"task_bucket"}:
        n = number(value[name], name, positive=True)
        if n != int(n):
            raise ValueError("task sizes must be integral")


def validate_target(row: dict[str, Any], features: dict[str, Any]) -> None:
    if row.get("status") not in {
        "ok",
        "oom",
        "timeout",
        "protocol_error",
        "model_error",
    }:
        raise ValueError("unrecognized trial status")
    if row["status"] != "ok":
        if not row.get("failure_reason"):
            raise ValueError("failed measured attempt requires failure_reason")
        return
    observed = number(row.get("observed_end_to_end_ms"), "observed", positive=True)
    fields = row["fields"]
    for key in ("image_bytes", "image_width", "image_height", "prompt_tokens"):
        if fields.get(key) != features[key]:
            raise ValueError("profile/input feature mismatch")
    for key in ("decode_ms", "stage_residual_ms", "actual_output_tokens"):
        number(fields.get(key), key)
    if fields["actual_output_tokens"] > 32:
        raise ValueError("output exceeds frozen token budget")
    for key, value in fields.items():
        if key.endswith("_ms") and value is not None:
            number(value, key)
    mode = row["configuration_id"].split("/")[0]
    parts = (
        [fields["edge_total_ms"]]
        if mode == "edge"
        else [row["raw_metrics"]["image_read_ms"], fields["network_exchange_ms"]]
        if mode == "cloud"
        else [
            fields["edge_total_ms"],
            fields["serialization_ms"],
            fields["network_exchange_ms"],
        ]
    )
    if abs(sum(parts) + fields["stage_residual_ms"] - observed) > 1e-4:
        raise ValueError("stage accounting does not close")
    if mode != "edge":
        residual = fields["network_exchange_ms"] - fields["server_processing_ms"]
        if abs(residual - fields["transport_residual_ms"]) > 1e-4 or residual < 0:
            raise ValueError("invalid transport accounting")

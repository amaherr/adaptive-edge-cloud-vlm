"""Shared predictor helpers: strict parsing, routing envelope, targets, solve."""

from __future__ import annotations

import json
from typing import Any

import pytest

from adaptive_vlm.prediction.common.contract import (
    validate_target,
    validate_task_features,
)
from adaptive_vlm.prediction.common.parsing import (
    digest,
    number,
    routing_metadata,
    strict_json,
)
from adaptive_vlm.prediction.common.regression import solve


def task() -> dict[str, Any]:
    return {
        "task_bucket": "vqa-short-answer-32-token-budget",
        "image_bytes": 10,
        "image_width": 4,
        "image_height": 4,
        "prompt_tokens": 7,
        "requested_max_new_tokens": 32,
    }


def test_router_skips_outcomes_and_nested_decoys() -> None:
    line = json.dumps(
        {
            "fields": {
                "request_id": "decoy",
                "decode_ms": 1e200,
                "nested": ['}\\"', {"x": 1}],
            },
            "request_id": "allowed",
            "observed_end_to_end_ms": 1e300,
            "status": "oom",
            "network_state": {"bucket_id": "T01"},
            "raw_metrics": {"actual_output_tokens": 32},
            "repetition": 0,
        }
    ).encode()
    result = routing_metadata(line)
    assert result == {
        "request_id": "allowed",
        "network_state": {"bucket_id": "T01"},
        "repetition": 0,
    }
    changed = line.replace(b"1e+300", b"9e+300").replace(b"1e+200", b"7e+200")
    assert routing_metadata(changed) == result
    with pytest.raises(ValueError, match="duplicate"):
        routing_metadata(b'{"request_id":"one","request_id":"two"}')
    with pytest.raises(ValueError, match="duplicate"):
        strict_json('{"x":1,"x":2}')
    with pytest.raises(ValueError, match="object"):
        strict_json("[1]")
    with pytest.raises(ValueError, match="trailing"):
        routing_metadata(b'{"request_id":"one"} x')


@pytest.mark.parametrize(
    "forbidden",
    [
        "actual_output_tokens",
        "observed_end_to_end_ms",
        "decode_ms",
        "response_wire_bytes",
        "output_token_hash",
        "status",
    ],
)
def test_features_reject_outcomes(forbidden: str) -> None:
    snapshot = task()
    snapshot[forbidden] = 1
    with pytest.raises(ValueError, match="forbidden"):
        validate_task_features(snapshot)


def test_features_reject_contract_drift() -> None:
    validate_task_features(task())
    with pytest.raises(ValueError, match="contract"):
        validate_task_features({**task(), "requested_max_new_tokens": 64})
    with pytest.raises(ValueError, match="integral"):
        validate_task_features({**task(), "image_bytes": 10.5})
    validate_task_features({**task(), "crop_count": 2})
    with pytest.raises(ValueError, match="pinned tiling"):
        validate_task_features({**task(), "crop_count": 3})
    with pytest.raises(ValueError, match="forbidden"):
        validate_task_features({**task(), "crop_class": "2-crop"})


def test_crop_count_and_class_follow_the_pinned_tiling() -> None:
    from adaptive_vlm.models.moondream.geometry import crop_class, crop_count
    from adaptive_vlm.prediction.r2.features import crop_count as r2_crop_count

    assert crop_count(375, 500) == r2_crop_count(500, 375) == 2
    assert crop_count(480, 640) == r2_crop_count(640, 480) > 2
    assert crop_class(2) == "2-crop" and crop_class(7) == "multi-crop"
    with pytest.raises(ValueError):
        crop_class(1)
    with pytest.raises(ValueError):
        crop_count(0, 10)


def test_targets_keep_failures_and_reject_negative_accounting() -> None:
    validate_target({"status": "oom", "failure_reason": "CUDA out of memory"}, task())
    with pytest.raises(ValueError, match="failure_reason"):
        validate_target({"status": "oom"}, task())
    with pytest.raises(ValueError, match="unrecognized"):
        validate_target({"status": "lost"}, task())
    row = {
        "status": "ok",
        "observed_end_to_end_ms": 12,
        "configuration_id": "edge/full",
        "fields": {
            **{
                k: v
                for k, v in task().items()
                if k not in {"task_bucket", "requested_max_new_tokens"}
            },
            "decode_ms": 1,
            "actual_output_tokens": 1,
            "stage_residual_ms": 2,
            "edge_total_ms": 10,
        },
    }
    validate_target(row, task())
    row["fields"]["stage_residual_ms"] = -1
    with pytest.raises(ValueError, match="nonnegative"):
        validate_target(row, task())


def test_number_digest_and_solve(tmp_path: Any) -> None:
    assert number(3, "x", positive=True) == 3.0
    for bad in (True, "1", float("nan"), -1.0):
        with pytest.raises(ValueError):
            number(bad, "x")
    with pytest.raises(ValueError, match="positive"):
        number(0, "x", positive=True)
    path = tmp_path / "file.bin"
    path.write_bytes(b"abc")
    assert digest(path) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )
    assert solve([[2.0, 1.0], [1.0, 3.0]], [5.0, 10.0]) == pytest.approx([1.0, 3.0])
    assert solve([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0]) is None

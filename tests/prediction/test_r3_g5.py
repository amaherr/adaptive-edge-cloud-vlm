"""G5 on r3 (amendment A9): trace segments with tasks, sensing rules, the live
runner and the G5r3 gate."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from adaptive_vlm.campaign.grid import load_grid
from adaptive_vlm.contracts import InferenceRequest, InferenceResult
from adaptive_vlm.prediction.r2.live import AdaptiveRecord
from adaptive_vlm.prediction.r3.g5 import MIN_OPTION_CHOICES, analyse
from adaptive_vlm.prediction.r3.live import AdaptiveRunner
from adaptive_vlm.prediction.r3.models import fit_component
from adaptive_vlm.prediction.r3.units import CLOUD, CONFIGURATIONS, EDGE, INT8
from adaptive_vlm.scheduler.sensing import SensingConfig, Sensor
from tests.prediction.test_r3 import _truth, _world

ROOT = Path(__file__).resolve().parents[2]
sys_path = str(ROOT / "scripts/campaign")


def test_trace_segments_carry_their_task() -> None:
    grid = load_grid(ROOT / "configs/profiles/aws_g5_g2v3_traces.json")
    tasks = {b.subblock_id: b.task for b in grid.subblocks() if b.repetition == 0}
    assert tasks["task-s1-E04-L0-long-C3-r0"] == "long"
    assert tasks["task-s0-E04-L0-C3-r0"] == "short"
    assert grid.expected_attempts() == {"measured": 6300, "warmups": 396}
    long = grid.resolve_adaptive("features_path", "long")
    assert long.name == "g2v3_task_features-long.json"


def test_sensing_builder_picks_the_reading_that_separates_c3() -> None:
    import sys

    sys.path.insert(0, sys_path)
    from build_g5_sensing import build

    def state(power: float, memory: float, processes: float) -> dict[str, float]:
        return {
            "gpu_power_w": power,
            "gpu_memory_used_mib": memory,
            "gpu_compute_processes": processes,
            "gpu_utilization_percent": 0.0 if power < 50 else 100.0,
        }

    states = []
    for i in range(40):
        jitter = (i % 10) * 0.5
        states += [
            ("C0", state(30 + jitter, 5300, 1)),
            ("C2", state(66 + jitter, 6060, 2)),
            ("C3", state(66 + jitter, 6790, 3)),
            ("Q", state(55 + jitter, 10100, 2)),
        ]
    result = build(states)
    rules = {r["level"]: r for r in result["cloud_rules"]}
    assert rules["C3"]["reading"] == "gpu_compute_processes"
    assert rules["Q"]["reading"] == "gpu_memory_used_mib"
    accuracy = result["provenance"]["chosen_training_confusion"]["accuracy_by_level"]
    assert accuracy == {"C0": 1.0, "C2": 1.0, "C3": 1.0, "Q": 1.0}
    frozen = result["provenance"]["frozen_section_9_c3_power_rule"]
    assert frozen["misclassified"] > 0
    assert result["edge_probe_threshold_ms"] is None


class Policy:
    def __init__(self, configuration: str) -> None:
        self.configuration = configuration

    def infer(self, request: InferenceRequest) -> InferenceResult:
        return InferenceResult(
            request_id=request.request_id,
            output_text=self.configuration,
            output_token_ids=(1,),
            metrics={"end_to_end_ms": 1.0},
        )


def test_live_runner_selects_with_frozen_r3() -> None:
    calibration = fit_component(_world()) | {
        "provenance": {"training_units_sha256": "x"}
    }
    config = SensingConfig(cloud_power_threshold_w=58.0, edge_probe_threshold_ms=10.0)
    sensor = Sensor(
        config,
        edge_probe=lambda: 1.0,
        cloud_state=lambda: {"gpu_power_w": 30.0},
        network=(1e9, 5.0),
    )
    runner = AdaptiveRunner(
        calibration=calibration,
        record=AdaptiveRecord("c", "s", "n", "short"),
        sensor=sensor,
        policies={c: Policy(c) for c in CONFIGURATIONS},
        features={"q1": {"image_width": 640, "image_height": 480, "image_bytes": 1000}},
    )
    request = InferenceRequest(request_id="q1", image_path=Path("x.jpg"), prompt="p")
    result = runner.infer(request)
    chosen = result.metrics["adaptive_selected_configuration_id"]
    assert result.output_text == chosen and chosen in CONFIGURATIONS
    assert result.metrics["adaptive_sensed_cloud_load"] == "C0"
    with pytest.raises(ValueError, match="r3_component"):
        AdaptiveRunner(
            calibration={"schema": "predictor-v2-r2", "model": "r2_component"},
            record=AdaptiveRecord("c", "s", "n", "short"),
            sensor=sensor,
            policies={c: Policy(c) for c in CONFIGURATIONS},
            features={},
        )


def _records(selected: str, n: int, offset: int = 0) -> list[dict[str, Any]]:
    units = {(u.inputs.request_id, u.configuration): u for u in _world()}
    out = []
    for i in range(n):
        rid = f"q{(i + offset) % 12}"
        inputs = units[(rid, EDGE)].inputs
        fixed = {c: _truth(inputs, c)["e2e"] for c in CONFIGURATIONS}
        out.append(
            {
                "subblock_id": f"seg{(i + offset) // 10}",
                "trace": "t",
                "cell_id": inputs.cell_id,
                "condition_id": inputs.condition_id,
                "edge_load": inputs.edge_load,
                "cloud_load": inputs.cloud_load,
                "task": "short",
                "repetition": 0,
                "request_id": rid,
                "interleave_position": i,
                "status": "ok",
                "latency_ms": fixed[selected],
                "output_text": "a",
                "selected": selected,
                "sensed_edge_load": inputs.edge_load,
                "sensed_cloud_load": inputs.cloud_load,
                "cloud_state_source": "health_server_state",
                "edge_probe_ms": 1.0,
                "overhead_ms": 2.0,
                "sensing_ms": 1.0,
                "selection_ms": 1.0,
                "uplink_bps": inputs.uplink_bps,
                "rtt_ms": inputs.rtt_ms,
                "fixed_ms": fixed,
                "fixed_text": {c: "a" for c in CONFIGURATIONS},
                "fixed_bytes": {c: 0 for c in CONFIGURATIONS},
                "adaptive_bytes": 0,
                "load_state_label": f"{inputs.edge_load}/{inputs.cloud_load}",
            }
        )
    return out


def test_g5_gate_needs_every_option() -> None:
    calibration = fit_component(_world()) | {
        "provenance": {"training_units_sha256": "x"}
    }
    features = {
        "short": {
            u.inputs.request_id: {
                "image_width": u.inputs.width,
                "image_height": u.inputs.height,
                "image_bytes": u.inputs.image_bytes,
            }
            for u in _world()
        }
    }
    only_cloud = analyse(
        _records(CLOUD, 30),
        segments_valid={"seg0": True},
        calibration=calibration,
        features=features,
        best_static=CLOUD,
        sla_ms=1500.0,
    )
    assert not only_cloud["gate"]["selects_all_three_options"]
    assert not only_cloud["gate"]["faster_than_best_static"]
    mixed = (
        _records(CLOUD, MIN_OPTION_CHOICES)
        + _records(EDGE, MIN_OPTION_CHOICES, 100)
        + _records(INT8, MIN_OPTION_CHOICES, 200)
    )
    result = analyse(
        mixed,
        segments_valid={"seg0": True, "seg1": False},
        calibration=calibration,
        features=features,
        best_static=CLOUD,
        sla_ms=1500.0,
    )
    assert result["gate"]["selects_all_three_options"]
    assert not result["gate"]["all_segments_valid"] and not result["gate"]["pass"]
    assert set(result["by_task"]) == {"short"}

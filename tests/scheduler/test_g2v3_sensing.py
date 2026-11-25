"""G2 v3 sensing: cloud queue, tenant load readings and ordered level rules."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from adaptive_vlm.scheduler.sensing import (
    CloudLevelRule,
    SensingConfig,
    Sensor,
    classify_cloud,
    cloud_reading,
)

RULES = (
    CloudLevelRule("C3", "gpu_power_w", 120.0),
    CloudLevelRule("Q", "gpu_memory_used_mib", 9_000.0),
)
CONFIG = SensingConfig(
    cloud_power_threshold_w=58.0, edge_probe_threshold_ms=20.0, cloud_rules=RULES
)


def test_rules_run_in_order_before_the_c2_power_rule() -> None:
    assert classify_cloud({"gpu_power_w": 130.0}, CONFIG)[0] == "C3"
    assert classify_cloud({"gpu_power_w": 70.0}, CONFIG)[0] == "C2"
    tenants = {"gpu_power_w": 50.0, "gpu_memory_used_mib": 9_500.0}
    assert classify_cloud(tenants, CONFIG)[0] == "Q"
    # C3 is checked first, so a heavy load with tenants' memory is still C3.
    assert classify_cloud({**tenants, "gpu_power_w": 125.0}, CONFIG)[0] == "C3"
    assert classify_cloud({"gpu_power_w": 30.0}, CONFIG)[0] == "C0"


def test_a_rule_whose_reading_is_missing_does_not_match() -> None:
    level, power, *_, source = classify_cloud({"gpu_memory_used_mib": 4_000}, CONFIG)
    assert (level, power, source) == ("C0", None, "no_power_reading")
    level, *_ = classify_cloud({"gpu_memory_used_mib": 9_100, "x": 1}, CONFIG)
    assert level == "Q"  # a matched rule needs no power reading
    assert cloud_reading({"gpu_power_w": True}, "gpu_power_w") is None
    assert cloud_reading({"gpu_power_w": float("nan")}, "gpu_power_w") is None
    assert cloud_reading(None, "gpu_power_w") is None


def test_rules_are_validated() -> None:
    with pytest.raises(ValueError, match="level"):
        CloudLevelRule("C9", "gpu_power_w", 1.0)
    with pytest.raises(ValueError, match="reading"):
        CloudLevelRule("C3", "load_level", 1.0)  # a label, never a reading
    with pytest.raises(ValueError, match="threshold"):
        CloudLevelRule("C3", "gpu_power_w", -1.0)


def test_sensor_exposes_queue_processes_and_memory() -> None:
    state = {
        "gpu_power_w": 50.0,
        "gpu_memory_used_mib": 9_600.0,
        "gpu_compute_processes": 3,
        "queue_length": 2,
        "sample_age_s": 0.4,
    }
    sensed = Sensor(
        CONFIG,
        edge_probe=lambda: 5.0,
        cloud_state=lambda: state,
        network=(1e8, 5.0),
    ).sense()
    assert sensed.cloud_load == "Q"
    assert sensed.cloud_queue_length == 2
    assert sensed.cloud_compute_processes == 3
    assert sensed.cloud_memory_used_mib == 9_600.0
    metrics = sensed.to_metrics()
    assert metrics["adaptive_sensed_cloud_queue_length"] == 2
    empty = Sensor(
        CONFIG, edge_probe=lambda: 5.0, cloud_state=lambda: None, network=(1e8, 5.0)
    ).sense()
    assert empty.cloud_queue_length is None and empty.cloud_load == "C0"


def test_rules_round_trip_through_the_sensing_file(tmp_path: Path) -> None:
    path = tmp_path / "sensing.json"
    path.write_text(json.dumps({"schema": "g5-sensing", **CONFIG.to_dict()}))
    loaded, digest = SensingConfig.load(path)
    assert loaded == CONFIG and len(digest) == 64
    pilot = tmp_path / "pilot.json"
    pilot.write_text(
        json.dumps(
            {
                "schema": "g5-sensing",
                "cloud_power_threshold_w": 58.0,
                "edge_probe_threshold_ms": 20.0,
            }
        )
    )
    assert SensingConfig.load(pilot)[0].cloud_rules == ()

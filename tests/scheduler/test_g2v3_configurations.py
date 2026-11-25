"""The G2 v3 configuration space and its quality floors (phase 5)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from adaptive_vlm.prediction.r2.g4 import PILOT_CONFIGURATIONS
from adaptive_vlm.scheduler.configuration import (
    ALL_CONFIGURATIONS,
    LOSSLESS_CONFIGURATIONS,
    PHASE4_SCREEN,
    SPEC_BY_ID,
    SPEC_BY_PLACEMENT,
    ConfigurationId,
    Option,
    QualityFloor,
)
from adaptive_vlm.transport.codecs import BF16_PLANES_ZSTD

ROOT = Path(__file__).resolve().parents[2]


def test_g2v3_space_has_five_configurations_in_a_stable_order() -> None:
    assert [spec.id.value for spec in ALL_CONFIGURATIONS] == [
        "edge/full",
        "cloud/raw_image",
        "distributed/projected/synchronous",
        "distributed/projected/bf16_zstd",
        "distributed/projected/int8",
    ]
    assert [spec.option for spec in ALL_CONFIGURATIONS] == [
        Option.EDGE,
        Option.CLOUD,
        Option.SPLIT,
        Option.SPLIT,
        Option.SPLIT,
    ]
    coded = SPEC_BY_ID[ConfigurationId.DISTRIBUTED_BF16_ZSTD]
    assert coded.payload == "bf16_zstd"
    assert coded.remote_path == "projected_bf16_zstd"
    assert SPEC_BY_PLACEMENT["distributed_bf16_zstd"] is coded


def test_prompt_first_is_retired_but_readable_in_pilot_records() -> None:
    retired = ConfigurationId.DISTRIBUTED_PROMPT_FIRST
    assert retired not in SPEC_BY_ID
    assert "distributed_prompt_first" not in SPEC_BY_PLACEMENT
    # r2 still replays the pilot's five configurations.
    assert retired in [spec.id for spec in PILOT_CONFIGURATIONS]
    assert len(PILOT_CONFIGURATIONS) == 5


def test_quality_floors_separate_lossless_from_gated_configurations() -> None:
    assert [spec.id for spec in LOSSLESS_CONFIGURATIONS] == [
        ConfigurationId.EDGE_FULL,
        ConfigurationId.CLOUD_RAW_IMAGE,
        ConfigurationId.DISTRIBUTED_PROJECTED,
        ConfigurationId.DISTRIBUTED_BF16_ZSTD,
    ]
    floor = SPEC_BY_ID[ConfigurationId.DISTRIBUTED_INT8].quality
    assert not floor.lossless
    assert floor.to_dict() == {
        "lossless": False,
        "max_accuracy_drop_pp": 1.0,
        "min_identical_share": 0.95,
        "evidence": PHASE4_SCREEN,
    }


def test_int8_floor_matches_its_phase4_evidence() -> None:
    screen = json.loads((ROOT / PHASE4_SCREEN).read_text())
    floor = SPEC_BY_ID[ConfigurationId.DISTRIBUTED_INT8].quality
    int8 = screen["variants"]["int8"]
    assert int8["passes"] is True
    assert floor.min_identical_share is not None
    assert floor.max_accuracy_drop_pp is not None
    assert int8["identical_share"] >= floor.min_identical_share
    assert max(int8["accuracy_drop_pp"].values()) <= floor.max_accuracy_drop_pp
    # No compact codec and no JPEG control passed (A2 rules 5 and 7).
    assert screen["kept_compact"] == [] and screen["jpeg_control"] is None


def test_quality_floor_must_be_complete_and_consistent() -> None:
    with pytest.raises(ValueError, match="no lossy quality floor"):
        QualityFloor(lossless=True, max_accuracy_drop_pp=1.0)
    with pytest.raises(ValueError, match="complete quality floor"):
        QualityFloor(lossless=False, max_accuracy_drop_pp=1.0)
    with pytest.raises(ValueError, match="share"):
        QualityFloor(
            lossless=False,
            max_accuracy_drop_pp=1.0,
            min_identical_share=1.5,
            evidence="x",
        )


def test_coded_split_uses_the_lossless_codec() -> None:
    pytest.importorskip("zstandard")
    from adaptive_vlm.config import TransportConfig
    from adaptive_vlm.execution.distributed import DistributedExecutionPolicy
    from adaptive_vlm.models.base import ModelMetadata

    class Encoder:
        component_role = "vision"

        def encode_projected(self, request: object) -> object:
            raise AssertionError("not called")

    transport = TransportConfig(
        host="127.0.0.1", port=5050, timeout_seconds=1.0, protocol_version=2
    )
    policy = DistributedExecutionPolicy(
        encoder=Encoder(),
        transport=transport,
        model=ModelMetadata(model_id="m", revision="r", fingerprint="f" * 64),
        payload_format="bf16_zstd",
    )
    assert policy._codec is not None and policy._codec.name == BF16_PLANES_ZSTD
    assert policy._codec.lossless


def test_record_reproduces_the_protocol_size_and_pins_r3() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "record_configuration_space",
        ROOT / "scripts/analysis/record_configuration_space.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.campaign_size(7)["total_measured_attempts"] == 63_280
    assert module.campaign_size(5)["total_measured_attempts"] == 45_200
    value = module.record()
    assert [c["id"] for c in value["configurations"]] == [
        s.id.value for s in ALL_CONFIGURATIONS
    ]
    assert len(value["r3_specification"]["sha256"]) == 64

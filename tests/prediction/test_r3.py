"""Predictor r3: targets, models, pooling and the G3 decision on synthetic units."""

from __future__ import annotations

from functools import partial

import pytest

from adaptive_vlm.prediction.r2.evaluation import ranking_summary
from adaptive_vlm.prediction.r3.evaluation import (
    decide,
    predict_units,
    ranking_units,
    score_model,
    training_review,
)
from adaptive_vlm.prediction.r3.models import (
    FITTERS,
    UNSUPPORTED,
    fit_additive,
    fit_component,
    fit_constant,
    predict,
    warm_phi_ms,
    window_bytes,
)
from adaptive_vlm.prediction.r3.pooling import pooled_units, pooling_check
from adaptive_vlm.prediction.r3.units import (
    BF16,
    BF16_ZSTD,
    CLOUD,
    CONFIGURATIONS,
    EDGE,
    INT8,
    SPLITS,
    Unit,
    UnitInputs,
    build_units,
    crop_class,
    stage_targets,
)

WINDOW_KIB = 256
SIZES = {BF16: 2_986_000.0, INT8: 1_494_000.0}


def _inputs(
    request: int,
    condition: str,
    edge: str,
    cloud: str,
    rate: float,
    rtt: float,
    task: str = "short",
) -> UnitInputs:
    width, height = ((640, 480), (500, 375), (640, 640))[request % 3]
    suffix = "" if cloud == "C0" else f"-{cloud}"
    long = "-long" if task == "long" else ""
    return UnitInputs(
        request_id=f"q{request}",
        cell_id=f"{condition}-{edge}{long}{suffix}",
        condition_id=condition,
        task=task,
        edge_load=edge,
        cloud_load=cloud,
        width=width,
        height=height,
        image_bytes=100_000 + 1_000 * request,
        uplink_bps=rate * 1e6,
        rtt_ms=rtt,
    )


def _size(i: UnitInputs, configuration: str) -> float:
    if configuration == CLOUD:
        return i.image_bytes + 400.0
    if configuration == BF16_ZSTD:
        return 2_000_000.0 if crop_class(i.crops) == "two_crop" else 2_400_000.0
    return SIZES[configuration]


def _truth(i: UnitInputs, configuration: str) -> dict[str, float]:
    """A synthetic world that follows the r3 component model exactly."""

    k = i.crops
    factor = 1.4 if i.edge_load == "L1" else 1.0
    penalty = {"C0": 0.0, "C2": 300.0, "C3": 900.0, "Q": 150.0}[i.cloud_load]
    edge = coding = server = transport = 0.0
    size = 0.0
    if configuration == EDGE:
        edge = factor * (450.0 + 55.0 * k)
    elif configuration == CLOUD:
        server = 100.0 + 2 * penalty + 19.0 * k
    else:
        edge = factor * (10.0 + 57.0 * k)
        server = 90.0 + penalty
        coding = {BF16: 4.0, BF16_ZSTD: 30.0, INT8: 9.0}[configuration] * factor
    if configuration != EDGE:
        size = _size(i, configuration)
        transport = 5.0 + warm_phi_ms(
            size, i.uplink_bps, i.rtt_ms, window_bytes(WINDOW_KIB)
        )
    residual = 1.0
    return {
        "e2e": edge + coding + server + transport + residual,
        "edge": edge,
        "coding": coding,
        "server": server,
        "transport": transport,
        "exchange": server + transport,
        "residual": residual,
        "request_bytes": size,
    }


CONDITIONS = {
    "T01": (5.0, 20.0),
    "T02": (45.0, 20.0),
    "T03": (150.0, 20.0),
    "T04": (500.0, 5.0),
    "T05": (1000.0, 5.0),
    "T06": (25.0, 150.0),
}


def _world(requests: range = range(12)) -> list[Unit]:
    units = []
    for condition, (rate, rtt) in CONDITIONS.items():
        for edge, cloud, task in (
            ("L0", "C0", "short"),
            ("L1", "C0", "short"),
            ("L0", "C2", "short"),
            ("L0", "C3", "short"),
            ("L1", "Q", "short"),
            ("L0", "C0", "long"),
            ("L0", "C3", "long"),
        ):
            for r in requests:
                i = _inputs(r, condition, edge, cloud, rate, rtt, task)
                for c in CONFIGURATIONS:
                    units.append(
                        Unit(
                            inputs=i,
                            configuration=c,
                            targets=_truth(i, c),
                            successes=2,
                            attempts=2,
                        )
                    )
    return units


def test_stage_targets_split_coding_and_residual() -> None:
    row = {
        "observed_end_to_end_ms": 1000.0,
        "fields": {
            "edge_total_ms": 600.0,
            "serialization_ms": 3.0,
            "codec_encode_ms": None,
            "network_exchange_ms": 350.0,
            "server_processing_ms": 300.0,
            "transport_residual_ms": 50.0,
            "request_wire_bytes": 2_986_000,
        },
    }
    t = stage_targets(row, BF16)
    assert t["coding"] == 3.0
    assert t["residual"] == pytest.approx(1000 - 600 - 3 - 350)
    assert t["transport"] == 50.0
    row["fields"]["codec_encode_ms"] = 20.0
    assert stage_targets(row, BF16_ZSTD)["coding"] == 23.0
    edge = stage_targets(
        {"observed_end_to_end_ms": 900.0, "fields": {"edge_total_ms": 880.0}}, EDGE
    )
    assert edge["residual"] == pytest.approx(20.0) and edge["coding"] == 0.0


def test_warm_phi_has_no_handshake_and_infinite_window_is_rate_bound() -> None:
    assert warm_phi_ms(0, 1e6, 50.0, window_bytes(64)) == pytest.approx(50.0)
    assert warm_phi_ms(1_000_000, 8e6, 20.0, window_bytes(None)) == pytest.approx(
        1020.0
    )


def test_component_recovers_the_synthetic_world() -> None:
    units = _world()
    calibration = fit_component(units)
    assert calibration["window_kib"] == WINDOW_KIB
    assert calibration["clamped"] == []
    for u in units[::37]:
        p = predict(calibration, u.inputs, u.configuration)
        assert p["total"] == pytest.approx(u.targets["e2e"], rel=1e-6)
    sizes = calibration["request_bytes"][BF16_ZSTD]
    assert sizes == {"multi_crop": 2_400_000.0, "two_crop": 2_000_000.0}


def test_unsupported_combinations_and_extrapolation_labels() -> None:
    units = _world()
    for fitter in (fit_component, fit_additive):
        calibration = fitter(units)
        long_q = _inputs(1, "T01", "L1", "Q", 5.0, 20.0, task="long")
        assert predict(calibration, long_q, CLOUD)["label"] == UNSUPPORTED
        far = _inputs(1, "T01", "L0", "C0", 2000.0, 20.0)
        p = predict(calibration, far, INT8)
        assert p["label"] == "physics_extrapolation" and p["total"] is not None


def test_additive_and_constant_fit() -> None:
    units = _world()
    additive = fit_additive(units)
    assert set(additive["groups"][f"{CLOUD}|short"]["columns"]) >= {
        "C2",
        "C3",
        "Q",
        "L1",
    }
    assert "Q" not in additive["groups"][f"{CLOUD}|long"]["columns"]
    constant = fit_constant(units)
    assert set(constant["medians"]) == {
        f"{c}|{t}" for c in CONFIGURATIONS for t in ("short", "long")
    }


def test_pooling_check_pass_fail_and_pooled_groups() -> None:
    v3 = _world()
    pilot = [
        Unit(
            inputs=UnitInputs(
                **{**u.inputs.__dict__, "request_id": "p" + u.inputs.request_id}
            ),
            configuration=u.configuration,
            targets=dict(u.targets),
            successes=2,
            attempts=2,
        )
        for u in v3
        if u.configuration != BF16_ZSTD and u.inputs.cloud_load in ("C0", "C2")
    ]
    check = pooling_check(v3, pilot)
    assert check["passes"] and check["shared_groups"] >= 8
    assert all("C3" not in g and "Q" not in g for g in check["pooled_fitting_groups"])
    pooled = pooled_units(pilot, check)
    calibration = fit_component(v3, pooled, check["pooled_fitting_groups"])
    assert calibration["pooled_request_cells"]
    for u in pilot:
        u.targets["edge"] *= 1.2
    failed = pooling_check(v3, pilot)
    assert not failed["passes"] and failed["failing_groups"]
    assert pooled_units(pilot, failed) == []


def test_training_review_and_decision() -> None:
    units = _world()
    fitters = dict(FITTERS)
    fitters["r3_component"] = partial(fit_component, pooled=(), pooled_groups=())
    review = training_review(units, fit_component(units), fitters, {"passes": False})
    assert review["candidate"] == "r3_component"
    cv = review["grouped_cv"]["r3_component"]["by_configuration"]
    assert all(m["p90_ape"] < 1.0 for m in cv.values())
    assert set(
        review["leave_one_condition_out"]["r3_component"]["by_condition"]
    ) == set(CONDITIONS)

    held = _world(range(12, 16))
    records = predict_units(fit_component(units), held, "r3_component")
    constant = predict_units(fit_constant(units), held, "constant_median")
    score = score_model(records, constant, {c: 5.0 for c in CONFIGURATIONS})
    assert score["gate"]["pass"]
    assert ranking_summary(ranking_units(records))["agreement_percent"] == 100.0
    decision = decide(
        "r3_component",
        {"r3_component": score, "r3_additive": score, "constant_median": score},
    )
    assert decision["selected"] == "r3_component" and decision["g3"] == "passed"
    failing = {**score, "gate": {**score["gate"], "pass": False}}
    assert (
        decide("r3_component", {"r3_component": failing, "r3_additive": failing})["g3"]
        == "failed"
    )


def test_build_units_drops_retired_configurations() -> None:
    snapshot = {
        "request_id": "q1",
        "cell_id": "T01-L0",
        "condition_id": "T01",
        "task_name": "short",
        "edge_load_level": "L0",
        "cloud_load_level": "C0",
        "task": {"image_width": 640, "image_height": 480, "image_bytes": 1000},
        "network": {"uplink_bps": 1e7, "rtt_ms": 20.0},
    }
    units = build_units(
        [
            (
                {**snapshot, "configuration_id": "distributed/projected/prompt_first"},
                None,
            ),
            ({**snapshot, "configuration_id": EDGE}, None),
        ]
    )
    assert [u.configuration for u in units] == [EDGE]
    assert SPLITS == (BF16, BF16_ZSTD, INT8)

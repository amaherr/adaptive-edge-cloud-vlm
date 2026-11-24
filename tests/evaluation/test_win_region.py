"""Win-region simulator: r2 terms, warm links, long task and C3 extrapolation."""

from __future__ import annotations

from typing import Any

import pytest

from adaptive_vlm.evaluation.win_region import (
    CLOUD,
    EDGE,
    INT8,
    PILOT_CONFIGURATIONS,
    SYNC,
    Configuration,
    LoadModel,
    Request,
    Scenario,
    Simulator,
    g2v3_configurations,
    margin_threshold_ms,
    predict_cell,
    solve_c3_multiple,
)
from adaptive_vlm.prediction.r2.features import network_phi_ms

SPLITS = (SYNC, "distributed/projected/prompt_first", INT8)


def calibration() -> dict[str, Any]:
    edge = {
        f"{EDGE}|short|L0": [500.0, 60.0],
        f"{EDGE}|short|L1": [780.0, 75.0],
        f"{EDGE}|long|L0": [2900.0, 60.0],
    }
    server = {
        f"{CLOUD}|short|C0": [100.0, 20.0],
        f"{CLOUD}|short|C2": [600.0, 30.0],
        f"{CLOUD}|long|C0": [600.0, 20.0],
    }
    for split in SPLITS:
        edge[f"{split}|*|L0"] = [16.0, 59.0]
        edge[f"{split}|*|L1"] = [56.0, 73.0]
        server[f"{split}|short|C0"] = [90.0, 0.0]
        server[f"{split}|short|C2"] = [400.0, 0.0]
        server[f"{split}|long|C0"] = [590.0, 0.0]
    return {
        "edge": edge,
        "server": server,
        "residual": {
            f"{c}|{level}": 1.0
            for c in (EDGE, CLOUD, *SPLITS)
            for level in ("L0", "L1")
        },
        "network": {c: [10.0, 1.0] for c in (CLOUD, *SPLITS)},
        "request_bytes": {
            CLOUD: {"framing": 400.0},
            SYNC: {"bytes": 2_986_476.0},
            "distributed/projected/prompt_first": {"bytes": 2_986_477.0},
            INT8: {"bytes": 1_494_968.0},
        },
        "initial_window_bytes": 65536,
    }


LOAD = LoadModel(
    decode_slowdown_ms={CLOUD: 15.0, **dict.fromkeys(SPLITS, 15.0)},
    short_tokens=1.0,
    long_tokens=32.0,
)
TWO_CROP = Request("a", 500, 375, 100_000)
MULTI = Request("b", 640, 480, 150_000)


def scenario(**change: Any) -> Scenario:
    values: dict[str, Any] = {
        "condition_id": "T01",
        "rate_mbps": 100.0,
        "added_rtt_ms": 20.0,
        "edge_load": "L0",
        "cloud_load": "C0",
        "task": "short",
        "warm": False,
        "base_rtt_ms": 0.0,
    }
    return Scenario(**{**values, **change})


def test_requests_carry_the_pinned_crop_class() -> None:
    assert (TWO_CROP.crops, TWO_CROP.crop_class) == (2, "2-crop")
    assert MULTI.crops > 2 and MULTI.crop_class == "multi-crop"


def test_prediction_sums_the_r2_components() -> None:
    simulator = Simulator(calibration(), LOAD)
    cloud = Configuration(CLOUD, "cloud", True, CLOUD)
    result = simulator.predict(cloud, TWO_CROP, scenario())
    phi = network_phi_ms(100_400.0, 100e6, 20.0, 65536.0)
    assert result["server"] == pytest.approx(140.0)
    assert result["network"] == pytest.approx(10.0 + phi)
    assert result["total"] == pytest.approx(140.0 + 10.0 + phi + 1.0)
    edge = simulator.predict(Configuration(EDGE, "edge", True, EDGE), MULTI, scenario())
    assert edge["network"] == edge["server"] == 0.0
    assert edge["edge"] == pytest.approx(500.0 + 60.0 * MULTI.crops)


def test_warm_connections_skip_handshake_and_slow_start() -> None:
    simulator = Simulator(calibration(), LOAD)
    split = Configuration(SYNC, "split", True, SYNC)
    cold = simulator.network_ms(split, TWO_CROP, scenario())
    warm = simulator.network_ms(split, TWO_CROP, scenario(warm=True))
    assert warm == pytest.approx(10.0 + 20.0 + 2_986_476.0 * 8000.0 / 100e6)
    assert warm < cold


def test_long_task_and_c3_extrapolate_the_measured_penalties() -> None:
    simulator = Simulator(
        calibration(), LoadModel(LOAD.decode_slowdown_ms, 1.0, 32.0, 2.0)
    )
    # Long under C2: C0 time + short C2 penalty + 31 extra tokens x 15 ms.
    assert simulator.server_ms(SYNC, "long", "C2", 2) == pytest.approx(
        590.0 + 310.0 + 31 * 15.0
    )
    # C3 doubles C2's added penalty, for every task.
    assert simulator.server_ms(CLOUD, "short", "C3", 2) == pytest.approx(
        140.0 + 2 * (660.0 - 140.0)
    )
    long_c2 = simulator.server_ms(CLOUD, "long", "C2", 2)
    assert simulator.server_ms(CLOUD, "long", "C3", 2) == pytest.approx(
        640.0 + 2 * (long_c2 - 640.0)
    )
    multiple = solve_c3_multiple(calibration(), 5.5, 9)
    c0, c2 = 100 + 20 * 9, 600 + 30 * 9
    assert c0 + multiple * (c2 - c0) == pytest.approx(5.5 * c0)
    with pytest.raises(ValueError, match="no cloud penalty"):
        flat = calibration()
        flat["server"][f"{CLOUD}|short|C2"] = [100.0, 20.0]
        solve_c3_multiple(flat, 5.5, 9)


def test_codec_overrides_payload_and_adds_codec_time() -> None:
    simulator = Simulator(calibration(), LOAD)
    compact = g2v3_configurations(compact_bytes=150_000.0, compact_codec_ms=10.0)[-1]
    int8 = Configuration(INT8, "split", False, INT8)
    s = scenario(warm=True)
    a = simulator.predict(compact, TWO_CROP, s)
    b = simulator.predict(int8, TWO_CROP, s)
    assert a["edge"] == pytest.approx(b["edge"] + 10.0)
    assert a["network"] < b["network"]
    with pytest.raises(ValueError, match="payload override"):
        Configuration("x", "cloud", True, CLOUD, payload_bytes=10.0)
    with pytest.raises(ValueError, match="unknown option"):
        Configuration("x", "fog", True, CLOUD)
    with pytest.raises(ValueError, match="non-negative"):
        Configuration("x", "split", False, INT8, codec_ms=-1.0)


def test_cell_outcome_margin_is_over_another_option() -> None:
    simulator = Simulator(calibration(), LOAD)
    cell = predict_cell(
        simulator,
        scenario(cloud_load="C2", rate_mbps=5.0),
        [MULTI],
        PILOT_CONFIGURATIONS,
    )
    outcome = cell.outcome()
    assert outcome["winner_option"] != outcome["runner_up_option"]
    assert outcome["margin_ms"] == pytest.approx(
        outcome["runner_up_ms"] - outcome["winner_ms"]
    )
    lossless = cell.outcome(lossless_only=True)
    assert lossless["winner"] != INT8 and lossless["runner_up"] != INT8
    only = cell.outcome(allowed={EDGE, CLOUD})
    assert {only["winner"], only["runner_up"]} == {EDGE, CLOUD}
    with pytest.raises(ValueError, match="needs requests"):
        predict_cell(simulator, scenario(), [], PILOT_CONFIGURATIONS)


def test_margin_threshold_is_three_p90_errors_and_at_least_50_ms() -> None:
    outcome = {
        "winner": EDGE,
        "winner_ms": 1000.0,
        "runner_up": CLOUD,
        "runner_up_ms": 1100.0,
    }
    assert margin_threshold_ms(outcome, {EDGE: 6.0, CLOUD: 4.0}) == pytest.approx(180.0)
    assert margin_threshold_ms(outcome, {EDGE: 1.0, CLOUD: 1.0}) == 50.0


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"rate_mbps": 0.0}, "invalid link"),
        ({"edge_load": "L2"}, "edge load"),
        ({"cloud_load": "Q"}, "cloud load"),
        ({"task": "medium"}, "task"),
    ],
)
def test_scenarios_reject_what_cannot_be_predicted(
    change: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        scenario(**change)


def test_a_non_positive_prediction_is_refused() -> None:
    broken = calibration()
    broken["residual"][f"{EDGE}|L0"] = -10_000.0
    edge = Configuration(EDGE, "edge", True, EDGE)
    with pytest.raises(ValueError, match="non-positive"):
        Simulator(broken, LOAD).predict(edge, TWO_CROP, scenario())


def test_load_model_and_missing_terms_fail_loudly() -> None:
    with pytest.raises(ValueError, match="at least C2"):
        LoadModel({}, 1.0, 32.0, c3_multiple=0.5)
    with pytest.raises(ValueError, match="more tokens"):
        LoadModel({}, 32.0, 1.0)
    simulator = Simulator(calibration(), LOAD)
    edge = Configuration(EDGE, "edge", True, EDGE)
    with pytest.raises(KeyError, match="no calibration term"):
        simulator.predict(edge, TWO_CROP, scenario(task="long", edge_load="L1"))
    assert scenario().load_state == "L0/C0" and scenario().uplink_bps == 100e6

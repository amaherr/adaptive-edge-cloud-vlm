"""G4 on r3: selection, regret, the gate and SC1-SC3 on synthetic data."""

from __future__ import annotations

from typing import Any

from adaptive_vlm.prediction.r3.g4 import (
    best_static,
    evaluate_decisions,
    scenario_criteria,
    scenario_of,
    summarise,
)
from adaptive_vlm.prediction.r3.models import fit_component
from adaptive_vlm.prediction.r3.units import CLOUD, CONFIGURATIONS, EDGE, INT8
from tests.prediction.test_r3 import CONDITIONS, _world


def _evaluate(units: list[Any]) -> dict[str, Any]:
    calibration = fit_component(units) | {"provenance": {"training_units_sha256": "x"}}
    records = evaluate_decisions(calibration, units, best_static_configuration=CLOUD)
    return summarise(
        records, holdout_conditions=list(CONDITIONS), fitted_conditions=["V01"]
    )


def test_exact_model_has_zero_regret_and_passes() -> None:
    units = _world()
    summary = _evaluate(units)
    selector = summary["policies"]["selector"]
    assert summary["complete_blocks"] == summary["blocks"] >= 10
    assert selector["median_relative_regret_percent"] < 1e-6
    assert selector["top1_agreement_percent"] == 100.0
    assert summary["gate"]["pass"]
    assert set(summary["by_load_state"]) == {"L0/C0", "L1/C0", "L0/C2", "L0/C3", "L1/Q"}
    assert summary["safety"]["unsafe_selections"] == 0
    assert summary["selector_minus_policy_ms"]["always_cloud"]["estimate"] <= 0


def test_failed_attempt_makes_the_request_cell_incomplete() -> None:
    units = _world()
    victim = next(u for u in units if u.configuration == INT8)
    victim.successes = 1
    summary = _evaluate(units)
    assert summary["complete_request_cells"] == summary["request_cells"] - 1
    assert summary["complete_blocks"] == summary["blocks"] - 1


def test_holdout_check_fails_on_a_fitted_condition() -> None:
    units = _world()
    calibration = fit_component(units) | {"provenance": {"training_units_sha256": "x"}}
    records = evaluate_decisions(calibration, units, best_static_configuration=EDGE)
    summary = summarise(
        records, holdout_conditions=list(CONDITIONS), fitted_conditions=["T01"]
    )
    assert not summary["gate"]["network_holdout"] and not summary["gate"]["pass"]


def test_best_static_uses_the_lowest_median() -> None:
    result = best_static(_world())
    assert result["configuration"] in CONFIGURATIONS
    assert result["median_ms"][result["configuration"]] == min(
        result["median_ms"].values()
    )


def _plan(cell: str, rate: float, rtt: float, edge: str, cloud: str, task: str) -> dict:
    return {
        "cell_id": cell,
        "load_level": edge,
        "cloud_load": cloud,
        "task": task,
        "condition": {"rate_mbps": rate, "added_rtt_ms": rtt},
    }


def test_scenario_membership_follows_the_w1_record() -> None:
    assert scenario_of(_plan("E01-L1", 20, 20, "L1", "C0", "short")) == ["WC"]
    assert scenario_of(_plan("E06-L0-C3", 100, 150, "L0", "C3", "short")) == ["WE"]
    assert scenario_of(_plan("E01-L0-C3", 20, 20, "L0", "C3", "short")) == []
    assert scenario_of(_plan("E04-L0-long-C3", 750, 5, "L0", "C3", "long")) == [
        "WS1",
        "WS2",
    ]
    assert scenario_of(_plan("E03-L0-long-C3", 175, 5, "L0", "C3", "long")) == ["WS2"]


def _rows(plan: dict, latencies: dict[str, float], requests: int = 12) -> list:
    rows = []
    for r in range(requests):
        for repetition in (0, 1):
            for configuration, ms in latencies.items():
                rows.append(
                    (
                        plan,
                        {
                            "request_id": f"q{r}",
                            "repetition": repetition,
                            "configuration_id": configuration,
                            "status": "ok",
                            "observed_end_to_end_ms": ms + r + 3 * repetition,
                        },
                    )
                )
    return rows


def test_scenario_criteria() -> None:
    base = {c: 1000.0 for c in CONFIGURATIONS}
    cloud_cell = _plan("E01-L0", 20, 20, "L0", "C0", "short")
    edge_cell = _plan("E06-L0-C3", 100, 150, "L0", "C3", "short")
    split_cell = _plan("E04-L0-long-C3", 750, 5, "L0", "C3", "long")
    rows = (
        _rows(cloud_cell, base | {CLOUD: 500.0})
        + _rows(edge_cell, base | {EDGE: 500.0})
        + _rows(
            split_cell,
            base | {"distributed/projected/synchronous": 600.0, INT8: 500.0},
        )
    )
    crops = {f"q{r}": 2 if r % 2 else 9 for r in range(12)}
    result = scenario_criteria(rows, crops)
    assert result["SC1"]["edge"] == 2 and result["SC1"]["cloud"] == 2
    assert result["SC1"]["pass"]
    assert result["SC2"]["pass"]
    sc3 = result["SC3"]["scenarios"]
    assert sc3["WC"]["option_share"] == 1.0 and sc3["WE"]["option_share"] == 1.0
    assert sc3["WS1"]["oracle"] == "lossless" and sc3["WS1"]["pass"]
    assert result["SC3"]["pass"]
    assert (
        scenario_criteria(_rows(cloud_cell, base | {EDGE: 500.0}), crops)["SC3"][
            "scenarios"
        ]["WC"]["option_share"]
        == 0.0
    )

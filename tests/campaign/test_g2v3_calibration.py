"""Phase 8 calibration rules for C3 and the tenant load (section 4.3, A4)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from adaptive_vlm.benchmark.edge_load import LoadLevel
from adaptive_vlm.campaign.calibration import calibrate_c3, calibrate_tenants

ROOT = Path(__file__).resolve().parents[2]


def _candidates() -> list[tuple[str, LoadLevel]]:
    payload = json.loads((ROOT / "configs/cloud_load/levels_v3.json").read_text())
    return [
        (
            name,
            LoadLevel(name, **payload["candidates"][name]),
        )
        for name in payload["candidate_order"]
    ]


def _c3(slowdowns: dict[str | None, float]) -> tuple[dict, list[str]]:
    """C0 server time 100 ms; each candidate multiplies it."""

    events: list[str] = []
    active: list[str | None] = [None]
    names = {(lvl.working_set_mib, lvl.workers): n for n, lvl in _candidates()}

    def start(level: LoadLevel) -> None:
        assert level.name == "C3"
        active[0] = names[(level.working_set_mib, level.workers)]
        events.append(f"start {active[0]}")

    def stop() -> None:
        events.append(f"stop {active[0]}")
        active[0] = None

    def measure() -> list[float]:
        factor = slowdowns.get(active[0], 1.0)
        return [100.0 * factor - 1, 100.0 * factor, 100.0 * factor + 1]

    record = calibrate_c3(
        measure=measure, start=start, stop=stop, candidates=_candidates()
    )
    return record, events


def test_c3_is_the_first_candidate_in_the_band() -> None:
    record, events = _c3({"C3a": 4.2, "C3b": 5.4, "C3c": 5.5})
    assert record["chosen"] == "C3b" and not record["amendment_needed"]
    assert record["level"] == {
        "working_set_mib": 512,
        "busy_ms": 20.0,
        "idle_ms": 0.0,
        "workers": 2,
    }
    # C3c is never tried once C3b is in the band; every start is stopped.
    assert events == ["start C3a", "stop C3a", "start C3b", "stop C3b"]
    assert record["candidates"][0]["ratio_to_c0"] == pytest.approx(4.2)


def test_no_candidate_in_the_band_needs_an_amendment() -> None:
    record, events = _c3({"C3a": 3.0, "C3b": 4.0, "C3c": 7.0})
    assert record["chosen"] is None and record["amendment_needed"]
    assert len(record["candidates"]) == 3 and events[-1] == "stop C3c"


def test_c3_stops_the_load_when_a_measurement_fails() -> None:
    events: list[str] = []
    calls = [0]

    def measure() -> list[float]:
        calls[0] += 1
        if calls[0] == 2:
            raise RuntimeError("server gone")
        return [100.0]

    with pytest.raises(RuntimeError, match="server gone"):
        calibrate_c3(
            measure=measure,
            start=lambda level: events.append("start"),
            stop=lambda: events.append("stop"),
            candidates=_candidates(),
        )
    assert events == ["start", "stop"]


def _utilization(per_tenant_busy_ms: float) -> object:
    """Each tenant is busy ``per_tenant_busy_ms`` per request, then thinks."""

    def probe(count: int, think_ms: float) -> float:
        share = per_tenant_busy_ms / (per_tenant_busy_ms + think_ms)
        return min(100.0, 100.0 * count * share)

    return probe


def test_one_tenant_is_tried_first_and_bisected_into_the_band() -> None:
    record = calibrate_tenants(
        probe=_utilization(300.0),  # type: ignore[arg-type]
        ranges={1: (0.0, 2000.0), 2: (0.0, 4000.0)},
    )
    chosen = record["chosen"]
    assert chosen["tenants"] == 1
    assert 45.0 <= 100.0 * 300.0 / (300.0 + chosen["think_ms"]) <= 55.0
    assert {p["tenants"] for p in record["probes"]} == {1}


def test_two_tenants_when_one_cannot_reach_the_band() -> None:
    # One tenant alone tops out at 30%: it never reaches 45%.
    def probe(count: int, think_ms: float) -> float:
        return min(100.0, 30.0 * count * 400.0 / (400.0 + think_ms))

    record = calibrate_tenants(probe=probe, ranges={1: (0, 2000), 2: (0, 4000)})
    assert record["chosen"]["tenants"] == 2
    assert 45.0 <= probe(2, record["chosen"]["think_ms"]) <= 55.0


def test_a_range_that_stays_above_the_band_stops_the_search() -> None:
    record = calibrate_tenants(
        probe=lambda count, think: 90.0, ranges={1: (0, 10), 2: (0, 10)}
    )
    assert record["chosen"] is None and "above the band" in record["stopped"]
    assert [p["tenants"] for p in record["probes"]] == [1, 1]

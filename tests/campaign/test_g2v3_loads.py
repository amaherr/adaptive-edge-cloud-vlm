"""G2 v3 loads: multi-worker C3 candidates and the tenant load Q."""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from test_cloud_load import WORKER, Recorder

from adaptive_vlm.benchmark import cloud_load, tenant_load
from adaptive_vlm.benchmark.edge_load import load_levels
from adaptive_vlm.benchmark.tenant_load import TenantLevel, load_tenant_levels
from adaptive_vlm.campaign.cloud_load import CloudLoad
from adaptive_vlm.campaign.grid import load_grid
from adaptive_vlm.campaign.subblock import tenant_load_reasons
from adaptive_vlm.campaign.tenant_load import TenantLoad, TenantLoadFailure

ROOT = Path(__file__).resolve().parents[2]
GRID = ROOT / "configs/profiles/rehearsal_grid_v2plus.json"
LEVELS_V3 = ROOT / "configs/cloud_load/levels_v3.json"
Q = TenantLevel("Q", 2, 50.0, "data/manifests/correctness.jsonl", "x.yaml")


# -- C3 -----------------------------------------------------------------------


def test_c3_candidates_follow_the_protocol(tmp_path: Path) -> None:
    payload = json.loads(LEVELS_V3.read_text())
    assert payload["candidate_order"] == ["C3a", "C3b", "C3c"]
    assert payload["c3_band_server_time_ratio"] == [5.0, 6.0]
    # The calibration chose candidate C3b for C3 (amendment A8).
    assert set(load_levels(LEVELS_V3, no_load="C0")) == {"C2", "C3"}
    assert load_levels(LEVELS_V3, no_load="C0")["C3"].workers == 2
    calibrated = tmp_path / "levels.json"
    calibrated.write_text(
        json.dumps(
            {"schema_version": 1, "levels": {"C3": payload["candidates"]["C3b"]}}
        )
    )
    level = load_levels(calibrated, no_load="C0")["C3"]
    assert (level.workers, level.working_set_mib, level.busy_ms) == (2, 512, 20)
    edge = tmp_path / "edge.json"
    edge.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "levels": {
                    "L1": {
                        "working_set_mib": 64,
                        "busy_ms": 1,
                        "idle_ms": 10,
                        "workers": 2,
                    }
                },
            }
        )
    )
    with pytest.raises(ValueError, match="only for cloud load"):
        load_levels(edge)


def test_worker_heartbeats_are_named_per_worker(tmp_path: Path) -> None:
    base = tmp_path / "heartbeat.json"
    assert cloud_load.worker_heartbeat(base, 0) == base
    assert cloud_load.worker_heartbeat(base, 1).name == "heartbeat.w1.json"
    with pytest.raises(ValueError):
        cloud_load.worker_heartbeat(base, cloud_load.MAX_WORKERS)


def test_two_workers_start_report_and_stop_together(tmp_path: Path) -> None:
    heartbeat = tmp_path / "load" / "heartbeat.json"
    started = cloud_load.start(
        heartbeat,
        level="C3",
        working_set_mib=64,
        busy_ms=20,
        idle_ms=0,
        device="cpu",
        timeout_s=20,
        worker=[sys.executable, "-c", WORKER],
        workers=2,
    )
    try:
        assert started["workers"] == 2 and len(started["pids"]) == 2
        state = cloud_load.status(heartbeat)
        assert state["alive"] and state["workers"] == 2
        probe = cloud_load.heartbeat_source(heartbeat)()
        assert probe["load_alive"] is True and probe["load_workers"] == 2
        assert probe["load_level"] == "C3" and probe["load_duty"] == 0.5
        os.kill(started["pids"][1], signal.SIGKILL)
        # This test is the worker's parent, so reap it as init would.
        os.waitpid(started["pids"][1], 0)
        deadline = time.monotonic() + 5
        while cloud_load.heartbeat_source(heartbeat)()["load_alive"]:
            assert time.monotonic() < deadline
            time.sleep(0.05)
    finally:
        stopped = cloud_load.stop(heartbeat)
    assert stopped["remaining"] == []
    assert cloud_load.heartbeat_source(heartbeat)()["load_alive"] is False


def test_supervisor_passes_the_worker_count() -> None:
    runner = Recorder(['{"started": true, "pid": 9}'])
    level = load_levels(LEVELS_V3, no_load="C0")["C2"]
    CloudLoad(runner, ["python"]).start(level)
    command = runner.commands[0]
    assert command[command.index("--workers") + 1] == "1"


# -- Q ------------------------------------------------------------------------


def test_tenant_levels_validate_and_load(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="tenant load level is Q"):
        TenantLevel("C3", 1, 10.0, "m", "c")
    with pytest.raises(ValueError, match="tenants"):
        TenantLevel("Q", 0, 10.0, "m", "c")
    with pytest.raises(ValueError, match="band"):
        TenantLevel("Q", 1, 10.0, "m", "c", (55.0, 45.0))
    path = tmp_path / "tenants.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "levels": {
                    "Q": {
                        "tenants": 2,
                        "think_ms": 50,
                        "manifest_path": "m.jsonl",
                        "config_path": "c.yaml",
                        "utilization_band_percent": [45, 55],
                    }
                },
            }
        )
    )
    level = load_tenant_levels(path)["Q"]
    assert level.tenants == 2 and level.window_s == 60.0
    assert level.to_dict()["utilization_band_percent"] == (45.0, 55.0)
    template = ROOT / "configs/tenant_load/levels_v3.json"
    assert load_tenant_levels(template)["Q"].tenants == 1  # calibrated, A8


def test_real_tenants_serve_their_own_requests(tmp_path: Path) -> None:
    """Two tenant processes with the fake model, started and stopped."""

    heartbeat = tmp_path / "tenants" / "heartbeat.json"
    started = tenant_load.start(
        heartbeat,
        tenants=2,
        think_ms=20,
        config=ROOT / "configs/experiments/fake_benchmark.yaml",
        manifest=ROOT / "data/manifests/correctness.jsonl",
        device="cpu",
        timeout_s=60,
    )
    try:
        assert started["tenants"] == 2
        assert all(beat["requests"] >= 1 for beat in started["heartbeats"])
        assert tenant_load.status(heartbeat)["alive"]
        probe = tenant_load.heartbeat_source(heartbeat)()
        assert probe["tenant_alive"] is True and probe["tenant_count"] == 2
        assert probe["tenant_level"] == "Q" and probe["tenant_heartbeat_age_s"] < 5
    finally:
        stopped = tenant_load.stop(heartbeat)
    assert stopped["remaining"] == [] and len(stopped["stopped"]) == 2
    final = tenant_load.heartbeat_source(heartbeat)()
    assert final["tenant_alive"] is False and final["tenant_requests"] >= 2
    assert tenant_load.heartbeat_source(tmp_path / "none.json")()["tenant_count"] == 0


def test_utilization_is_the_mean_of_nvml_samples() -> None:
    values = iter([40, None, 60, 50])
    result = tenant_load.utilization(
        2.0,
        read=lambda: {"gpu_utilization_percent": next(values)},
        sleep=lambda _: None,
    )
    assert result["samples"] == 3 and result["missing_samples"] == 1
    assert result["mean_percent"] == 50.0


def test_supervisor_wrapper_checks_the_band() -> None:
    runner = Recorder(
        [
            '{"started": true, "pids": [3, 4]}',
            '{"mean_percent": 51.0, "samples": 120}',
            '{"mean_percent": 70.0, "samples": 120}',
            '{"stopped": [3, 4]}',
        ]
    )
    load = TenantLoad(
        runner,
        ["python"],
        heartbeat="/tmp/t.json",
        model_arguments=["--offline"],
    )
    load.start(Q, config="/repo/c.yaml", manifest="/repo/m.jsonl")
    start = runner.commands[0]
    assert start[start.index("--tenants") + 1] == "2" and "--offline" in start
    assert load.utilization(Q)["in_band"] is True
    assert load.utilization(Q)["in_band"] is False
    assert load.reap() == [3, 4]
    with pytest.raises(TenantLoadFailure, match="did not start"):
        TenantLoad(Recorder(['{"started": false}']), ["python"]).start(
            Q, config="c", manifest="m"
        )


def _tenant_row(alive: bool | None, count: int = 2, age: float = 1.0) -> dict:
    metrics: dict[str, Any] = (
        {}
        if alive is None
        else {
            "server_state_tenant_alive": alive,
            "server_state_tenant_count": count,
            "server_state_tenant_heartbeat_age_s": age,
        }
    )
    return {"status": "ok", "mode": "cloud", "metrics": metrics}


def test_tenant_gate(tmp_path: Path) -> None:
    grid = _q_grid(tmp_path)
    q = next(b for b in grid.subblocks() if b.cloud_load == "Q")
    c0 = next(b for b in grid.subblocks() if b.cloud_load == "C0")

    def reasons(rows: list[dict], block: Any) -> list[str]:
        return tenant_load_reasons(rows, block, tenants=2, max_age_s=5)

    assert reasons([_tenant_row(True)], q) == []
    assert "not all alive" in reasons([_tenant_row(True, count=1)], q)[0]
    assert "not all alive" in reasons([_tenant_row(False)], q)[0]
    assert "old" in reasons([_tenant_row(True, age=9)], q)[0]
    assert "missing" in reasons([_tenant_row(None)], q)[0]
    assert reasons([], q)
    assert reasons([_tenant_row(False)], c0) == []
    assert "alive in 1 C0" in reasons([_tenant_row(True)], c0)[0]


def _q_grid(tmp_path: Path, *, calibrated: bool = True) -> Any:
    payload = json.loads(GRID.read_text())
    for key in ("protocol_path", "split_path", "experiment_config_path"):
        payload[key] = str((GRID.parent / payload[key]).resolve())
    payload["edge_load_levels_path"] = str(
        (GRID.parent / payload["edge_load_levels_path"]).resolve()
    )
    for task in payload["extra_tasks"].values():
        for key in ("split_path", "experiment_config_path"):
            task[key] = str((GRID.parent / task[key]).resolve())
    tmp_path.mkdir(parents=True, exist_ok=True)
    cloud_levels = tmp_path / "cloud.json"
    cloud_levels.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "levels": {"C2": {"working_set_mib": 64, "busy_ms": 20, "idle_ms": 0}},
            }
        )
    )
    tenants = tmp_path / "tenants.json"
    levels = {"Q": {**Q.to_dict(), "utilization_band_percent": [45, 55]}}
    levels["Q"].pop("name")
    tenants.write_text(
        json.dumps({"schema_version": 1, "levels": levels if calibrated else {}})
    )
    payload["cloud_load"] = {
        "levels_path": str(cloud_levels),
        "levels": {"C2": [["T01", "L0", "short"]], "Q": [["T01", "L1", "short"]]},
    }
    payload["tenant_load"] = {"levels_path": str(tenants)}
    path = tmp_path / "grid.json"
    path.write_text(json.dumps(payload))
    return load_grid(path)


def test_grid_keeps_q_apart_from_the_cloud_workers(tmp_path: Path) -> None:
    grid = _q_grid(tmp_path)
    assert grid.cloud_load_levels == ("C2", "Q")
    ids = {b.subblock_id for b in grid.subblocks()}
    assert {"T01-L1-Q-r0", "T01-L0-C2-r0"} <= ids
    assert set(grid.cloud_loads()) == {"C2"}
    level = grid.tenant_load()
    assert level is not None and level.tenants == 2
    uncalibrated = _q_grid(tmp_path / "u", calibrated=False)
    with pytest.raises(ValueError, match="Q is not calibrated"):
        uncalibrated.tenant_load()
    assert load_grid(GRID).tenant_load() is None

"""Gate R1 in CI: the G2 v3 loopback rehearsal grid under the real supervisor.

The fake model behind a protocol-version-2 server, all five configurations,
the edge load, C2, C3 with two workers and two tenants (Q). The cloud and
tenant loads are stand-ins that write real heartbeat files, so the server's
state and both gates see them as the real controllers would.
``scripts/campaign/rehearse_g2v3.py`` runs the same grid with the real load
processes and injected faults.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from test_g2v2_campaign import _in_process, fake_edge  # noqa: F401

from adaptive_vlm.benchmark import cloud_load, tenant_load
from adaptive_vlm.campaign.supervisor import CampaignSupervisor, load_settings
from adaptive_vlm.config import load_experiment_config, model_contract_fingerprint
from adaptive_vlm.models.fake import FakeModelAdapter
from adaptive_vlm.resource_state import combine
from adaptive_vlm.transport.server import CloudRequestProcessor, CloudServer

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = ROOT / "configs/campaigns/g2v3_loopback_rehearsal.json"


class FakeLoad:
    """Writes one running heartbeat per worker or tenant, like the real ones."""

    def __init__(self, heartbeat: Path) -> None:
        self.heartbeat = heartbeat
        self.events: list[str] = []
        self.level = ""
        self.count = 0
        self.kill_one = False

    def _write(self, status: str) -> None:
        for index in range(self.count):
            path = cloud_load.worker_heartbeat(self.heartbeat, index)
            dead = self.kill_one and index == 1
            path.write_text(
                json.dumps(
                    {
                        "status": "stopped" if dead else status,
                        "pid": os.getpid(),
                        "level": self.level,
                        "updated_unix_s": time.time(),
                        "duty": 0.5,
                        "requests": 3,
                    }
                )
            )

    def start(self, level: Any, **_paths: str) -> dict[str, Any]:
        # Like the real controllers, start from no heartbeats at all.
        for path in cloud_load.worker_heartbeats(self.heartbeat):
            path.unlink(missing_ok=True)
        self.level = level.name
        self.count = getattr(level, "workers", None) or level.tenants
        self.events.append(f"start {level.name} x{self.count}")
        self._write("running")
        return {"started": True, "pid": os.getpid()}

    def utilization(self, level: Any) -> dict[str, Any]:
        self.events.append("utilization")
        return {"mean_percent": 50.0, "band_percent": [0, 100], "in_band": True}

    def stop(self) -> dict[str, Any]:
        self.events.append("stop")
        self._write("stopped")
        return {"stopped": [os.getpid()], "remaining": []}

    def reap(self) -> list[int]:
        return []

    def refresh(self) -> None:
        beat = cloud_load.read_heartbeat(self.heartbeat)
        if beat and beat.get("status") == "running":
            self._write("running")


@pytest.fixture
def loads(tmp_path: Path) -> Iterator[tuple[FakeLoad, FakeLoad]]:
    config = load_experiment_config(
        ROOT / "configs/experiments/fake_g2v3_rehearsal.yaml"
    )
    cloud = FakeLoad(tmp_path / "cloud" / "heartbeat.json")
    tenants = FakeLoad(tmp_path / "tenants" / "heartbeat.json")
    for fake in (cloud, tenants):
        fake.heartbeat.parent.mkdir()
    probes = combine(
        cloud_load.heartbeat_source(cloud.heartbeat),
        tenant_load.heartbeat_source(tenants.heartbeat),
    )

    def state() -> dict[str, Any]:
        cloud.refresh()
        tenants.refresh()
        return probes()

    adapter = FakeModelAdapter()
    server = CloudServer(
        host="127.0.0.1",
        port=config.transport.port,
        timeout_seconds=5.0,
        processor=CloudRequestProcessor(
            protocol_version=2,
            model_fingerprint=model_contract_fingerprint(config.model),
            inference_function=adapter.generate,
            tensor_inference_function=adapter.generate_from_payload,
            state_provider=state,
        ),
    )
    try:
        server.start()
    except OSError as exc:  # pragma: no cover - sandbox dependent
        pytest.skip(f"loopback port unavailable: {exc}")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield cloud, tenants
    server.shutdown()
    thread.join(timeout=5)


def _supervisor(tmp_path: Path, cloud: FakeLoad, tenants: FakeLoad) -> Any:
    settings = json.loads(SETTINGS.read_text())
    settings.update(output_root=str(tmp_path / "campaign"))
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(settings))
    supervisor = CampaignSupervisor(load_settings(path, ROOT), root=ROOT)
    supervisor.run_child = _in_process()  # type: ignore[method-assign]
    supervisor.cloud_load = cloud  # type: ignore[assignment]
    supervisor.tenant_load = tenants  # type: ignore[assignment]
    return supervisor


def _outputs(directory: Path, placement: str) -> dict[str, list[int]]:
    path = directory / "run" / placement / "requests.jsonl"
    return {
        row["trial_id"]: row["output_token_ids"]
        for row in map(json.loads, path.read_text().splitlines())
    }


def test_rehearsal_grid_runs_every_configuration_and_load(
    tmp_path: Path,
    loads: tuple[FakeLoad, FakeLoad],
    fake_edge: dict[str, Any],  # noqa: F811
) -> None:
    cloud, tenants = loads
    supervisor = _supervisor(tmp_path, cloud, tenants)
    supervisor.execute(preflight_only=False)
    output = tmp_path / "campaign"
    status = json.loads((output / "status.json").read_text())
    assert status["state"] == "completed" and status["valid_subblocks"] == 10
    assert "start C3 x2" in cloud.events and "start C2 x1" in cloud.events
    assert tenants.events[:2] == ["start Q x2", "utilization"]
    subblocks = output / "subblocks"
    for directory in subblocks.iterdir():
        placements = {p.name for p in (directory / "run").glob("*/plan.json")}
        assert {p.parent.name for p in (directory / "run").glob("*/plan.json")} == {
            "edge",
            "cloud",
            "distributed",
            "distributed_bf16_zstd",
            "distributed_int8",
        }, placements
        # The lossless codec gives the bf16 split's tokens, in every load state.
        assert _outputs(directory, "distributed_bf16_zstd") == _outputs(
            directory, "distributed"
        )
    q_rows = [
        json.loads(line)
        for line in (subblocks / "T01-L1-Q-r0/run/cloud/requests.jsonl")
        .read_text()
        .splitlines()
    ]
    assert all(r["metrics"]["server_state_tenant_count"] == 2 for r in q_rows)
    assert all(r["metrics"]["server_state_queue_length"] == 0 for r in q_rows)
    events = [
        json.loads(line)["event"]
        for line in (subblocks / "T01-L1-Q-r0/tenant_load.jsonl")
        .read_text()
        .splitlines()
    ]
    assert events == ["started", "utilization", "stopped"]


def test_a_dead_tenant_or_c3_worker_invalidates_the_subblock(
    tmp_path: Path,
    loads: tuple[FakeLoad, FakeLoad],
    fake_edge: dict[str, Any],  # noqa: F811
) -> None:
    from adaptive_vlm.campaign.network import LoopbackNetwork
    from adaptive_vlm.campaign.subblock import Gates, run_subblock

    cloud, tenants = loads
    supervisor = _supervisor(tmp_path, cloud, tenants)
    grid = supervisor.grid
    supervisor.tenant_level = grid.tenant_load()
    levels = grid.cloud_loads()
    reports = {}
    for name, fake in (("Q", tenants), ("C3", cloud)):
        fake.kill_one = True
        block = next(
            b for b in grid.subblocks() if b.cloud_load == name and b.task == "short"
        )
        reports[name] = run_subblock(
            grid=grid,
            block=block,
            output=tmp_path / name,
            network=LoopbackNetwork(),
            baseline_rtt_ms=None,
            command_prefix=supervisor.command_prefix(),
            run_child=_in_process(),
            gates=Gates(require_spill_evidence=False),
            max_restarts=0,
            log=lambda message: None,
            cloud_load=cloud,  # type: ignore[arg-type]
            cloud_level=levels.get(name),
            tenant_load=tenants,  # type: ignore[arg-type]
            tenant_level=supervisor.tenant_level,
            tenant_paths=supervisor.tenant_paths(),
        )
    assert not reports["Q"]["valid"]
    assert "tenants not all alive" in " ".join(reports["Q"]["reasons"])
    assert not reports["C3"]["valid"]
    assert "not alive" in " ".join(reports["C3"]["reasons"])

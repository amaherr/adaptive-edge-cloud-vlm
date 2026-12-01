"""The loopback integration rehearsal of G2 v3 with injected faults (gate R1).

Runs the full supervisor on ``configs/campaigns/g2v3_loopback_rehearsal.json``:
the fake model behind a protocol-version-2 ``adaptive-server``, all five
configurations, the edge load, the C2 and C3 cloud loads (C3 with two
workers) and two tenants (Q), on the CPU. Faults:

1. the supervisor is hard-killed (SIGKILL) part-way through the first
   sub-block, then restarted, and resumes it;
2. one of the two C3 workers is killed (SIGKILL) during the C3 sub-block,
   which the cloud gate must invalidate and the supervisor rerun;
3. one of the two tenants is killed (SIGKILL) during the Q sub-block, which
   the tenant gate must invalidate and the supervisor rerun.

Then every sub-block's journals are checked (no gaps, no duplicates), and
every row's outputs are compared, per placement through the campaign's
correctness rules (``evaluate_rows``, scope ``measured``), with a reference:
one unloaded interleaved run of every task's whole manifest against the same
server, as the campaign's same-device reference is built. Gate R1 needs every
sub-block valid and 0 correctness mismatches. The report goes to
``<output_root>-report.json``. Unshaped loopback: an engineering check, never
a testbed.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from adaptive_vlm.benchmark import cloud_load, tenant_load
from adaptive_vlm.benchmark.heterogeneous_correctness import (
    REFERENCE_FOR,
    evaluate_rows,
)
from adaptive_vlm.campaign.grid import load_grid
from adaptive_vlm.campaign.supervisor import load_settings
from adaptive_vlm.data.manifest import load_frozen_manifest
from adaptive_vlm.models.fake import DELAY_ENVIRONMENT
from adaptive_vlm.process import find_processes

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/campaign"))
from rehearse_g2v2_faults import (  # noqa: E402
    campaign,
    committed,
    supervisor_running,
    verify_subblock,
    wait,
)

SETTINGS = ROOT / "configs/campaigns/g2v3_loopback_rehearsal.json"


def kill_worker(heartbeat: Path, index: int) -> int | None:
    beat = cloud_load.read_heartbeat(cloud_load.worker_heartbeat(heartbeat, index))
    if not beat or beat.get("status") != "running":
        return None
    pid = int(beat["pid"])
    os.kill(pid, signal.SIGKILL)
    return pid


def rows(directory: Path) -> dict[str, list[dict[str, Any]]]:
    return {
        path.parent.name: [
            json.loads(line) for line in path.read_text().splitlines() if line.strip()
        ]
        for path in sorted((directory / "run").glob("*/requests.jsonl"))
    }


def reference_runs(
    settings: dict[str, Any], grid: Any, output: Path, env: dict[str, str]
) -> None:
    """One unloaded interleaved run of each task's whole manifest."""

    from adaptive_vlm.benchmark.interleaved import ALL_PLACEMENTS

    for name, task in grid.tasks.items():
        subprocess.run(
            [
                settings["adaptive_vlm"],
                "interleaved-benchmark",
                "--config",
                str(task.experiment_config),
                "--run-dir",
                str(output / "reference" / name / "run"),
                "--order-seed",
                "1",
                "--placements",
                *ALL_PLACEMENTS,
                "--edge-device",
                "cpu",
                "--artifact-manifest",
                settings["artifact_manifest"],
            ],
            check=True,
            env=env,
            stdout=subprocess.DEVNULL,
        )


def correctness(output: Path, grid: Any) -> dict[str, Any]:
    """Every row against the reference run's outputs, per placement."""

    manifests = {
        name: load_frozen_manifest(_manifest_path(task.experiment_config))
        for name, task in grid.tasks.items()
    }
    references: dict[str, dict[str, dict[str, tuple[tuple[int, ...], str]]]] = {}
    for name in grid.tasks:
        for placement, entries in rows(output / "reference" / name).items():
            for row in entries:
                if row["warmup"] or row["status"] != "ok":
                    continue
                references.setdefault(name, {}).setdefault(placement, {})[
                    row["request_id"]
                ] = (tuple(row["output_token_ids"]), row["output_text"])
    results: dict[str, Any] = {}
    mismatches = 0
    for block in grid.subblocks():
        runs = rows(output / "subblocks" / block.subblock_id)
        reference = references.get(block.task, {})
        expected = {
            placement: reference.get(REFERENCE_FOR[placement], {}) for placement in runs
        }
        report = evaluate_rows(
            runs, manifests[block.task], expected_outputs=expected, scope="measured"
        )
        found = sum(len(v) for v in report["reference_output_mismatches"].values())
        mismatches += found
        results[block.subblock_id] = {
            "passed": report["passed"],
            "reference_output_mismatches": report["reference_output_mismatches"],
            "within_placement_repeatable": report["within_placement_repeatable"],
        }
    return {"mismatches": mismatches, "subblocks": results}


def _manifest_path(config: Path) -> Path:
    from adaptive_vlm.config import load_experiment_config

    return load_experiment_config(config).dataset.manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, default=SETTINGS)
    parser.add_argument("--delay-ms", type=float, default=300)
    parser.add_argument("--fresh", action="store_true", help="delete earlier output")
    args = parser.parse_args()
    os.chdir(ROOT)
    settings = load_settings(args.settings.resolve(), ROOT)
    if settings["mode"] != "loopback":
        parser.error("the rehearsal runs only in loopback mode")
    output = Path(settings["output_root"])
    loads = ROOT / Path(settings["cloud_load_heartbeat"]).parent.parent
    report_path = output.with_name(output.name + "-report.json")
    if output.exists() or loads.exists():
        if not args.fresh:
            parser.error(f"{output} exists; pass --fresh to replace it")
        shutil.rmtree(output, ignore_errors=True)
        shutil.rmtree(loads, ignore_errors=True)
    output.mkdir(parents=True)
    grid = load_grid(Path(settings["grid"]))
    cloud_heartbeat = ROOT / settings["cloud_load_heartbeat"]
    tenant_heartbeat = ROOT / settings["tenant_load_heartbeat"]
    env = {**os.environ, DELAY_ENVIRONMENT: str(args.delay_ms)}
    report: dict[str, Any] = {"delay_ms": args.delay_ms, "steps": []}

    def step(name: str, **details: Any) -> None:
        report["steps"].append({"step": name, "time": time.time(), **details})
        print(f"== {name} {json.dumps(details)}", flush=True)

    server_log = (output / "fake-server.log").open("w")
    server = subprocess.Popen(
        [
            settings["adaptive_vlm"],
            "adaptive-server",
            "--config",
            str(grid.resolve("experiment_config_path")),
            "--artifact-manifest",
            settings["artifact_manifest"],
            "--bind-host",
            "127.0.0.1",
            "--report-resource-state",
            "--load-heartbeat",
            str(cloud_heartbeat),
            "--tenant-heartbeat",
            str(tenant_heartbeat),
        ],
        stdout=server_log,
        stderr=subprocess.STDOUT,
        env=env,
    )
    subblocks = output / "subblocks"
    try:
        wait(
            lambda: '"ready": true' in (output / "fake-server.log").read_text(),
            180,
            "the fake server",
        )
        step("fake server ready")

        campaign("start", args.settings, env)
        run_dir = wait(
            lambda: (
                next(
                    (
                        d / "run"
                        for d in subblocks.glob("*")
                        if committed(d / "run") >= 6
                    ),
                    None,
                )
                if subblocks.exists()
                else None
            ),
            600,
            "attempts in the first sub-block",
        )
        pid = int((output / "supervisor.pid").read_text())
        os.kill(pid, signal.SIGKILL)
        step("supervisor hard-killed", pid=pid, subblock=run_dir.parent.name)
        wait(lambda: not supervisor_running(output), 60, "the campaign lock")
        try:
            wait(
                lambda: not find_processes(str(subblocks)),
                60,
                "children to exit after the supervisor died",
            )
            step("children exited with their supervisor")
        except TimeoutError:
            step("children survived", pids=find_processes(str(subblocks)))

        campaign("start", args.settings, env)
        step("restarted")
        killed = {"C3": False, "Q": False}
        deadline = time.monotonic() + 3600
        while supervisor_running(output) and time.monotonic() < deadline:
            for level, heartbeat, label in (
                ("C3", cloud_heartbeat, "C3 worker"),
                ("Q", tenant_heartbeat, "tenant"),
            ):
                if killed[level]:
                    continue
                runs = [d / "run" for d in subblocks.glob(f"*-{level}-*")]
                if any(committed(run) >= 6 for run in runs):
                    victim = kill_worker(heartbeat, 1)
                    if victim is not None:
                        killed[level] = True
                        step(f"{label} killed", pid=victim, level=level)
            time.sleep(0.1)
        wait(lambda: not supervisor_running(output), 3600, "the campaign to end", 1)
        reference_runs(settings, grid, output, {**env, DELAY_ENVIRONMENT: "0"})
        step("reference runs complete")
    finally:
        server.terminate()
        server.wait(timeout=30)
        server_log.close()
        for heartbeat in (cloud_heartbeat, tenant_heartbeat):
            cloud_load.stop(heartbeat)

    status = json.loads((output / "status.json").read_text())
    log_path = output / "campaign.log"
    log = log_path.read_text() if log_path.exists() else ""
    checks = {
        d.name: (
            verify_subblock(d)
            if (d / "validation_report.json").exists()
            else {"valid": False, "reasons": ["no validation report"]}
        )
        for d in sorted(subblocks.iterdir())
        if d.is_dir()
    }
    correct = (
        correctness(output, grid)
        if all(v["valid"] for v in checks.values())
        else {"mismatches": None, "subblocks": {}}
    )
    strays = find_processes(str(subblocks)) + [
        pid
        for heartbeat in (cloud_heartbeat, tenant_heartbeat)
        for pid in cloud_load.find_workers(heartbeat)
    ]
    report.update(
        status=status,
        subblocks=checks,
        correctness=correct,
        invalidated=[line for line in log.splitlines() if " invalid: " in line],
        stray_processes=strays,
        tenant_level=tenant_load.TENANT_LOAD,
        valid_subblocks=Counter(v["valid"] for v in checks.values()),
    )
    report["gate_r1"] = (
        status.get("state") == "completed"
        and all(v["valid"] for v in checks.values())
        and correct["mismatches"] == 0
        and not strays
        and all(
            report_step["step"] != "children survived"
            for report_step in report["steps"]
        )
    )
    report_path.write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(
        json.dumps({"gate_r1": report["gate_r1"], "mismatches": correct["mismatches"]})
    )
    if not report["gate_r1"]:
        sys.exit(1)


if __name__ == "__main__":
    main()

"""Loopback rehearsal of G5 on G2 v3 (amendment A9), before any AWS spend.

Starts the fake model behind ``adaptive-server`` on the CPU, runs the
supervisor on ``configs/campaigns/g5_g2v3_loopback_rehearsal.json`` (the live
r3 adaptive placement with the five configurations, through C0/C2/C3 steps,
an edge-load segment and a short-to-long task switch), then checks that every
segment is valid and every adaptive request has its five fixed attempts, and
runs the G5 analysis on the output. Unshaped loopback with the fake model: an
engineering check of the plumbing, never a measurement.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from adaptive_vlm.campaign.grid import load_grid
from adaptive_vlm.campaign.supervisor import load_settings
from adaptive_vlm.models.fake import DELAY_ENVIRONMENT
from adaptive_vlm.prediction.r3.g5 import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/campaign"))
from rehearse_g2v2_faults import campaign, wait  # noqa: E402

SETTINGS = ROOT / "configs/campaigns/g5_g2v3_loopback_rehearsal.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, default=SETTINGS)
    parser.add_argument("--delay-ms", type=float, default=100)
    args = parser.parse_args()
    os.chdir(ROOT)
    settings = load_settings(args.settings.resolve(), ROOT)
    output = Path(settings["output_root"])
    loads = ROOT / Path(settings["cloud_load_heartbeat"]).parent.parent
    for path in (output, loads):
        shutil.rmtree(path, ignore_errors=True)
    output.mkdir(parents=True)
    grid = load_grid(Path(settings["grid"]))
    env = {**os.environ, DELAY_ENVIRONMENT: str(args.delay_ms)}
    log = (output / "fake-server.log").open("w")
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
            str(ROOT / settings["cloud_load_heartbeat"]),
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
        env=env,
    )
    try:
        wait(
            lambda: '"ready": true' in (output / "fake-server.log").read_text(),
            180,
            "the fake server",
        )
        campaign("run", args.settings, env)
    finally:
        server.terminate()
        server.wait(timeout=30)
        log.close()
    records, valid = requests(output)
    paired = sum(len(r["fixed_ms"]) == 5 for r in records)
    status = json.loads((output / "status.json").read_text())
    report = {
        "state": status["state"],
        "segments": len(valid),
        "invalid_segments": sorted(s for s, ok in valid.items() if not ok),
        "adaptive_requests": len(records),
        "paired_with_five_fixed": paired,
        "tasks": sorted({r["task"] for r in records}),
        "choices": sorted({str(r["selected"]) for r in records}),
        "sensed_cloud": sorted({str(r["sensed_cloud_load"]) for r in records}),
    }
    analysis = output.with_name(output.name + "-g5.json")
    analysis.unlink(missing_ok=True)
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/campaign/analyze_g5_r3.py"),
            "--campaign",
            str(output),
            "--grid",
            settings["grid"],
            "--output",
            str(analysis),
        ],
        check=True,
    )
    report["passed"] = (
        report["state"] == "completed"
        and not report["invalid_segments"]
        and paired == len(records) > 0
        and report["tasks"] == ["long", "short"]
    )
    output.with_name(output.name + "-report.json").write_text(
        json.dumps(report, indent=1) + "\n"
    )
    print(json.dumps(report, indent=1))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

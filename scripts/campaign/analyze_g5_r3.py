"""Gate G5r3 (G2 v3 amendment A9): score the live r3 adaptive policy's traces.

    .venv/bin/python scripts/campaign/analyze_g5_r3.py --campaign <G5 output> \\
        --grid configs/profiles/aws_g5_g2v3_traces.json --output <file>

Reads every adaptive segment, pairs each adaptive request with the five fixed
attempts of the same trial, and writes the A9 analysis and gate
(``prediction.r3.g5``). It refuses to overwrite an existing analysis.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from adaptive_vlm.campaign.grid import load_grid
from adaptive_vlm.prediction.r3.g5 import analyse, requests

BEST_STATIC = "cloud/raw_image"  # G4 best_static.json, from the validation cells
SLA_MS = 1500.0  # A4's declared SLA, reported for the short task only


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    grid = load_grid(args.grid)
    calibration_path = grid.resolve_adaptive("calibration_path")
    features = {
        task: json.loads(grid.resolve_adaptive("features_path", task).read_text())[
            "tasks"
        ]
        for task in grid.tasks
    }
    records, valid = requests(args.campaign)
    summary = analyse(
        records,
        segments_valid=valid,
        calibration=json.loads(calibration_path.read_text()),
        features=features,
        best_static=BEST_STATIC,
        sla_ms=SLA_MS,
    )
    summary |= {
        "grid_sha256": grid.sha256,
        "calibration_sha256": hashlib.sha256(calibration_path.read_bytes()).hexdigest(),
        "sensing_sha256": hashlib.sha256(
            grid.resolve_adaptive("sensing_path").read_bytes()
        ).hexdigest(),
        "g5": "passed" if summary["gate"]["pass"] else "failed",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "g5": summary["g5"],
                "gate": summary["gate"],
                "adaptive_minus_best_static_ms": summary["adaptive_minus_fixed_ms"][
                    BEST_STATIC
                ],
                "median_relative_regret_percent": summary["regret"][
                    "median_relative_percent"
                ],
                "option_choices": summary["option_choices"],
                "sensing": {
                    k: summary["sensing"][k]
                    for k in ("edge_accuracy_percent", "cloud_accuracy_percent")
                },
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()

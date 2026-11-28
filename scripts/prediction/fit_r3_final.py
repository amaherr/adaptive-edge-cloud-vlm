"""r3-final: refit the selected r3 model on all G2 v3 data (r3 specification s. 10).

After G4 and G5, ``r3_component`` (the model G3 selected) is refitted with the
same procedure and choices, ``fit_component`` with its warm-window search and
no pilot pooling (the section 1 check failed), on every G2 v3 request-cell:

- training: the partition (T01-T14), checked against its audit hash;
- validation: the inputs and the targets G3 unsealed, checked the same way;
- evaluation: the G4 evaluation profiles (E01-E06), built like the
  partitions (``prediction.r3.g4.profile_units``).

It is the deployment artifact and is never used for a reported number::

    .venv/bin/python scripts/prediction/fit_r3_final.py --partitions <dir> \\
        --campaign artifacts/g2v3-main/campaign --evaluation-profiles <dir> \\
        --features <dir> --frozen <G3 calibration> --output <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from adaptive_vlm.prediction.r3.g4 import profile_rows, profile_units
from adaptive_vlm.prediction.r3.models import fit_component, fitted
from adaptive_vlm.prediction.r3.units import Unit, read_training, scored_units

ROOT = Path(__file__).resolve().parents[2]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, value: Any) -> str:
    path.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n")
    return _sha256(path)


def _source() -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()

    return {
        "commit": git("rev-parse", "HEAD"),
        "dirty_paths": git("status", "--porcelain").splitlines(),
    }


def _summary(units: list[Unit]) -> dict[str, Any]:
    return {
        "units": len(units),
        "fitted_units": len(fitted(units)),
        "conditions": sorted({u.inputs.condition_id for u in units}),
        "load_states": dict(
            sorted(
                Counter(
                    f"{u.inputs.edge_load}/{u.inputs.cloud_load}" for u in units
                ).items()
            )
        ),
        "tasks": dict(sorted(Counter(u.inputs.task for u in units).items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partitions", type=Path, required=True)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--evaluation-profiles", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    audit = json.loads((args.partitions / "partition_audit.json").read_text())
    training_path = args.partitions / "training.jsonl"
    inputs_path = args.partitions / "validation_inputs.jsonl"
    targets_path = Path(audit["sealed_validation_path"])
    for path, key in (
        (training_path, "training.jsonl"),
        (inputs_path, "validation_inputs.jsonl"),
        (targets_path, "validation_targets.jsonl"),
    ):
        if _sha256(path) != audit["files"][key]:
            raise ValueError(f"{key} differs from its partition audit hash")
    parts = {
        "training": read_training(training_path),
        "validation": scored_units(inputs_path, targets_path.read_bytes().splitlines()),
        "evaluation": profile_units(
            profile_rows(
                campaign=args.campaign,
                profiles=args.evaluation_profiles,
                split="evaluation",
            ),
            args.features,
        ),
    }
    units = [u for part in parts.values() for u in part]
    provenance = {
        "rule": "r3 specification section 10: r3_component refitted on all G2 v3 "
        "data with the same procedure and choices; deployment artifact, never "
        "used for a reported number",
        "partition_audit_sha256": _sha256(args.partitions / "partition_audit.json"),
        "training_jsonl_sha256": audit["files"]["training.jsonl"],
        "validation_inputs_sha256": audit["files"]["validation_inputs.jsonl"],
        "validation_targets_sha256": audit["files"]["validation_targets.jsonl"],
        "evaluation_profiles_index_sha256": _sha256(
            args.evaluation_profiles / "profiles_index.json"
        ),
        "campaign_plan_sha256": _sha256(args.campaign / "campaign_plan.json"),
        "frozen_r3_calibration_sha256": _sha256(args.frozen),
        "pilot_pooling": "none (the r3 section 1 check failed at G3)",
        "parts": {name: _summary(part) for name, part in parts.items()},
        "fitted_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": _source(),
    }
    calibration = fit_component(units) | {"provenance": provenance}
    calibration_sha = _write(args.output / "calibration_r3_final.json", calibration)
    frozen = json.loads(args.frozen.read_text())
    comparison = {
        "window_kib": {
            "r3": frozen["window_kib"],
            "r3_final": calibration["window_kib"],
        },
        "network": {"r3": frozen["network"], "r3_final": calibration["network"]},
        "clamped": {"r3": frozen["clamped"], "r3_final": calibration["clamped"]},
        "request_bytes": {
            "r3": frozen["request_bytes"],
            "r3_final": calibration["request_bytes"],
        },
        "groups": {
            term: {
                "r3": sorted(frozen[term]),
                "r3_final_added": sorted(set(calibration[term]) - set(frozen[term])),
            }
            for term in ("edge", "coding", "server", "residual")
        },
        "combinations": {
            "r3": len(frozen["support"]["combinations"]),
            "r3_final": len(calibration["support"]["combinations"]),
        },
        "support": {
            "r3": {k: v for k, v in frozen["support"].items() if k != "combinations"},
            "r3_final": {
                k: v for k, v in calibration["support"].items() if k != "combinations"
            },
        },
    }
    summary = {
        "calibration_sha256": calibration_sha,
        "units": len(units),
        "parts": provenance["parts"],
        "comparison_with_frozen_r3": comparison,
        "source": provenance["source"],
    }
    _write(args.output / "fit_summary.json", summary)
    print(
        json.dumps(
            {
                "calibration_sha256": calibration_sha,
                "units": len(units),
                "window_kib": comparison["window_kib"],
                "clamped": calibration["clamped"],
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()

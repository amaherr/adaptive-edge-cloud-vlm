"""Record the G2 v3 configuration space and freeze the r3 specification.

Phase 5 (gate S1). Writes one JSON record with:

- the five configurations, in their stable order, with option, payload,
  server path and quality floor (``scheduler.configuration``);
- the main campaign's size with five configurations (protocol section 7);
- the SHA-256 of the r3 specification and of the phase 4 screen record.

Run from the repository root::

    .venv/bin/python scripts/analysis/record_configuration_space.py --output <file>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from adaptive_vlm.scheduler.configuration import (
    ALL_CONFIGURATIONS,
    PHASE4_SCREEN,
    ConfigurationId,
)

ROOT = Path(__file__).resolve().parents[2]
R3_SPECIFICATION = "docs/predictor-v2/r3-specification.md"
PROTOCOL = "docs/protocols/g2-v3-protocol.md"
REPETITIONS = 2
# Protocol section 7.1: requests per condition (training, validation,
# evaluation), conditions per split and load states per block.
BLOCKS = {
    "short_core": {"requests": (40, 20, 20), "conditions": (14, 6, 6), "loads": 4},
    "short_extended": {"requests": (40, 20, 20), "conditions": (6, 2, 2), "loads": 3},
    "long": {"requests": (20, 10, 10), "conditions": (4, 2, 2), "loads": 3},
}
PILOT_ATTEMPTS, PILOT_HOURS = 43_200, (22.0, 23.0)


def sha256(path: str) -> str:
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def campaign_size(configurations: int) -> dict[str, Any]:
    blocks = {
        name: sum(
            r * c for r, c in zip(spec["requests"], spec["conditions"], strict=True)
        )
        * spec["loads"]
        * configurations
        * REPETITIONS
        for name, spec in BLOCKS.items()
    }
    total = sum(blocks.values())
    return {
        "configurations": configurations,
        "repetitions": REPETITIONS,
        "measured_attempts": blocks,
        "total_measured_attempts": total,
        "instance_hours_at_pilot_pace": [
            round(total * hours / PILOT_ATTEMPTS, 1) for hours in PILOT_HOURS
        ],
    }


def record() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "configurations": [
            {
                "id": spec.id.value,
                "option": spec.option.value,
                "placement": spec.placement,
                "payload": spec.payload,
                "remote_path": spec.remote_path,
                "quality": spec.quality.to_dict(),
            }
            for spec in ALL_CONFIGURATIONS
        ],
        "retired_ids": [ConfigurationId.DISTRIBUTED_PROMPT_FIRST.value],
        "excluded_by_gate_q1": {
            "compact_codecs": "none passed (amendment A2 rule 7)",
            "cloud/jpeg_lossy": "no JPEG quality passed (amendment A2 rule 5)",
        },
        "campaign_size": campaign_size(len(ALL_CONFIGURATIONS)),
        "campaign_size_as_declared": campaign_size(7),
        "r3_specification": {
            "path": R3_SPECIFICATION,
            "sha256": sha256(R3_SPECIFICATION),
        },
        "phase4_screen": {"path": PHASE4_SCREEN, "sha256": sha256(PHASE4_SCREEN)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("refusing to overwrite an existing record")
    value = record()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "r3_sha256": value["r3_specification"]["sha256"],
                "attempts": value["campaign_size"]["total_measured_attempts"],
            }
        )
    )


if __name__ == "__main__":
    main()

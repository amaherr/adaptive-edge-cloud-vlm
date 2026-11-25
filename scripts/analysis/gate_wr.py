"""Gate WR on a G2 v3 pilot (protocol section 11, amendment A6).

Reads every valid sub-block of a pilot's output (``subblocks/*``), takes the
measured attempts of every configuration, and writes each cell's winner,
runner-up and paired margin in the lossless and lossy oracles, with the WR
decision (``adaptive_vlm.evaluation.cell_winners``)::

    .venv/bin/python scripts/analysis/gate_wr.py --campaign <pilot output> \\
        --output <file>

Crop classes come from the frozen manifest's selection record. The pilot
uses training request IDs only; its data are never campaign data.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from adaptive_vlm.evaluation.cell_winners import evaluate_cells

ROOT = Path(__file__).resolve().parents[2]
SELECTION = ROOT / "data/manifests/vqa_v2_g2v3/vqa_v2_g2v3.selection.json"


def attempts(campaign: Path) -> Iterator[dict[str, Any]]:
    for directory in sorted((campaign / "subblocks").iterdir()):
        report = directory / "validation_report.json"
        if not report.exists() or not json.loads(report.read_text())["valid"]:
            continue
        cell = json.loads((directory / "plan.json").read_text())["cell_id"]
        for journal in sorted((directory / "run").glob("*/requests.jsonl")):
            for line in journal.read_text().splitlines():
                if line.strip():
                    yield {**json.loads(line), "cell_id": cell}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection", type=Path, default=SELECTION)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    crops = json.loads(args.selection.read_text())["crop_counts"]
    result = evaluate_cells(attempts(args.campaign), crops)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result["gate"], indent=1))


if __name__ == "__main__":
    main()

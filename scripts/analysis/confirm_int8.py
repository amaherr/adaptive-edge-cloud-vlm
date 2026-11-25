"""Score the int8 confirmation of amendment A2 rule 8, judged as amendment A7 says.

Inputs are the ``codec_screen.py`` vision and text runs (variants lossless and
int8) made on the cloud's L4 for the G2 v3 calibration set (prompt P1, 200
questions) and the 20 validation requests. Each set's answers are exported
and scored with the pinned official evaluator, unchanged and lowercased. The
gate Q1 criteria (within 1.0 pp, at least 95% identical answers) decide on the
pooled 220 questions; each set is reported too::

    .venv/bin/python scripts/analysis/confirm_int8.py --work artifacts/g2v3-q1 \\
        --vqa-root <GT-Vision-Lab/VQA a013f00> --python2 <PyPy 2.7> --output <dir>
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

from adaptive_vlm.data.vqa_export import export_vqa_predictions, prepare_vqa_eval_subset
from adaptive_vlm.evaluation.int8_quality import identical_share

ROOT = Path(__file__).resolve().parents[2]
QUESTIONS = ROOT / "data/raw/vqa/v2_OpenEnded_mscoco_val2014_questions.json"
ANNOTATIONS = ROOT / "artifacts/official-vqa-g2/v2_mscoco_val2014_annotations.json"
SETS = {
    "calibration": ROOT / "data/manifests/vqa_v2_g2v3_calibration/p1.jsonl",
    "validation": ROOT / "data/manifests/vqa_v2_g2v3_q1/validation.jsonl",
}
VARIANTS = ("lossless", "int8")
MAX_DROP_PP = 1.0
MIN_IDENTICAL = 0.95


def official(args: argparse.Namespace, subset: Path, predictions: Path) -> float:
    output = predictions.with_suffix(".official.json")
    subprocess.run(
        [
            str(args.python2),
            str(ROOT / "scripts/vqa/run_official_vqa_eval.py"),
            "--vqa-root",
            str(args.vqa_root),
            "--questions",
            str(subset / "questions.json"),
            "--annotations",
            str(subset / "annotations.json"),
            "--predictions",
            str(predictions),
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
    )
    return float(json.loads(output.read_text())["accuracy_percent"]["overall"])


def decide(accuracy: dict[str, dict[str, float]], identical: float) -> dict[str, Any]:
    drops = {s: accuracy[s]["lossless"] - accuracy[s]["int8"] for s in accuracy}
    checks = {
        "accuracy_unchanged_within_1pp": drops["unchanged"] <= MAX_DROP_PP,
        "accuracy_lowercased_within_1pp": drops["lowercased"] <= MAX_DROP_PP,
        "identical_at_least_95pct": identical >= MIN_IDENTICAL,
    }
    return {
        "accuracy_drop_pp": drops,
        "identical_share": identical,
        "checks": checks,
        "passes": all(checks.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--vqa-root", type=Path, required=True)
    parser.add_argument("--python2", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    args.output.mkdir(parents=True)
    sets: dict[str, Any] = {}
    pooled_answers: dict[str, dict[str, str]] = {v: {} for v in VARIANTS}
    for name, manifest in SETS.items():
        subset = args.output / "subsets" / name
        prepare_vqa_eval_subset(manifest, QUESTIONS, ANNOTATIONS, subset)
        accuracy: dict[str, dict[str, float]] = {"unchanged": {}, "lowercased": {}}
        answers: dict[str, dict[str, str]] = {}
        for variant in VARIANTS:
            folder = args.output / "predictions" / name
            folder.mkdir(parents=True, exist_ok=True)
            unchanged = folder / f"{variant}.json"
            export_vqa_predictions(
                manifest, args.work / name / "runs" / variant, unchanged
            )
            values = json.loads(unchanged.read_text())
            lowered = folder / f"{variant}.lowercased.json"
            lowered.write_text(
                json.dumps([{**v, "answer": v["answer"].lower()} for v in values])
                + "\n"
            )
            accuracy["unchanged"][variant] = official(args, subset, unchanged)
            accuracy["lowercased"][variant] = official(args, subset, lowered)
            answers[variant] = {str(v["question_id"]): v["answer"] for v in values}
            pooled_answers[variant].update(answers[variant])
        sets[name] = {
            "questions": len(answers["lossless"]),
            "accuracy_percent": accuracy,
            **decide(accuracy, identical_share(answers["lossless"], answers["int8"])),
        }
    total = sum(s["questions"] for s in sets.values())
    pooled_accuracy = {
        scoring: {
            variant: sum(
                s["accuracy_percent"][scoring][variant] * s["questions"]
                for s in sets.values()
            )
            / total
            for variant in VARIANTS
        }
        for scoring in ("unchanged", "lowercased")
    }
    pooled = {
        "questions": total,
        "accuracy_percent": pooled_accuracy,
        **decide(
            pooled_accuracy,
            identical_share(pooled_answers["lossless"], pooled_answers["int8"]),
        ),
    }
    record = {
        "schema_version": 1,
        "rule": "docs/protocols/g2-v3-protocol.md amendments A2 rule 8 and A7",
        "device": "cloud NVIDIA L4 (campaign host), projected-feature split",
        "sets": sets,
        "pooled": pooled,
        "int8_confirmed": pooled["passes"],
    }
    (args.output / "confirmation.json").write_text(json.dumps(record, indent=1) + "\n")
    print(
        json.dumps(
            {"pooled": pooled, "per_set": {k: v["passes"] for k, v in sets.items()}},
            indent=1,
        )
    )


if __name__ == "__main__":
    main()

"""Predictor r3: pooling check, fit, review, predict (sealed) and the single
validation pass (G3).

docs/predictor-v2/r3-specification.md fixes every rule used here. Steps:

  pool      the pilot pooling check on training data, before any fit (s. 1)
  fit       training partition (+ pooled pilot compute cells) -> calibrations
  review    grouped 5-fold CV and leave-one-condition-out on training (s. 6)
  predict   validation inputs only -> predictions, hashed before any outcome
  validate  unseal the validation targets once, score, decide, freeze (s. 7-8)

``validate`` refuses to run if a decision already exists, and checks the
sealed targets against the hash the partition audit recorded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import subprocess
from collections.abc import Iterable
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

from adaptive_vlm.prediction.r3.evaluation import (
    BREAKDOWN_FIELDS,
    Fitter,
    breakdown,
    decide,
    label_breakdown,
    predict_units,
    score_model,
    training_review,
)
from adaptive_vlm.prediction.r3.models import FITTERS, MODELS, fit_component
from adaptive_vlm.prediction.r3.pooling import pooled_units, pooling_check
from adaptive_vlm.prediction.r3.units import (
    Unit,
    read_inputs,
    read_training,
    scored_units,
)

ROOT = Path(__file__).resolve().parents[2]
# r3 section 1: the G2 v2+ r2 training partition.
PILOT_TRAINING_SHA256 = (
    "59fec5b16c544b1e6c97b0aeba48f5b2118663ab4a72dffeffa599135f861aa0"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write(path: Path, value: Any) -> str:
    path.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n")
    return _sha256(path)


def _read(path: Path) -> Any:
    return json.loads(path.read_text())


def _source() -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()

    return {
        "commit": git("rev-parse", "HEAD"),
        "dirty_paths": git("status", "--porcelain").splitlines(),
    }


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _units(path: Path) -> list[Unit]:
    return [Unit.from_json(json.loads(line)) for line in path.read_text().splitlines()]


def _save_units(path: Path, units: Iterable[Unit]) -> str:
    path.write_text(
        "".join(json.dumps(u.to_json(), sort_keys=True) + "\n" for u in units)
    )
    return _sha256(path)


def _training(partitions: Path) -> list[Unit]:
    audit = _read(partitions / "partition_audit.json")
    training = partitions / "training.jsonl"
    if _sha256(training) != audit["files"]["training.jsonl"]:
        raise ValueError("training partition hash differs from its audit")
    return read_training(training)


def pool(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=False)
    if _sha256(args.pilot_training) != PILOT_TRAINING_SHA256:
        raise ValueError("pilot training partition is not the r2 one (section 1)")
    training = _training(args.partitions)
    pilot = read_training(args.pilot_training)
    check = pooling_check(training, pilot)
    pooled = pooled_units(pilot, check)
    check |= {
        "pilot_training_sha256": PILOT_TRAINING_SHA256,
        "training_jsonl_sha256": _sha256(args.partitions / "training.jsonl"),
        "pooled_pilot_units": len(pooled),
        "pooled_pilot_units_sha256": _save_units(
            args.output / "pooled_pilot_units.jsonl", pooled
        ),
        "checked_at_utc": _now(),
        "source": _source(),
    }
    _write(args.output / "pooling_check.json", check)
    print(
        json.dumps(
            {k: check[k] for k in ("shared_groups", "failing_groups", "passes")},
            indent=1,
        )
    )


def _fitters(fit_dir: Path) -> dict[str, Fitter]:
    check = _read(fit_dir / "pooling_check.json")
    pooled = _units(fit_dir / "pooled_pilot_units.jsonl")
    fitters = dict(FITTERS)
    fitters["r3_component"] = partial(
        fit_component, pooled=pooled, pooled_groups=check["pooled_fitting_groups"]
    )
    return fitters


def fit(args: argparse.Namespace) -> None:
    check = _read(args.fit / "pooling_check.json")
    if (
        _sha256(args.fit / "pooled_pilot_units.jsonl")
        != check["pooled_pilot_units_sha256"]
    ):
        raise ValueError("pooled pilot units changed since the pooling check")
    if (args.fit / "fit_summary.json").exists():
        raise FileExistsError("refusing to refit: a fit summary exists")
    audit = _read(args.partitions / "partition_audit.json")
    units = _training(args.partitions)
    units_path = args.fit / "training_units.jsonl"
    provenance = {
        "training_jsonl_sha256": audit["files"]["training.jsonl"],
        "training_units_sha256": _save_units(units_path, units),
        "partition_audit_sha256": _sha256(args.partitions / "partition_audit.json"),
        "pooling_check_sha256": _sha256(args.fit / "pooling_check.json"),
        "pooled_pilot_units_sha256": check["pooled_pilot_units_sha256"],
        "fitted_at_utc": _now(),
        "source": _source(),
    }
    summary: dict[str, Any] = {"provenance": provenance, "calibrations": {}}
    for model, fitter in _fitters(args.fit).items():
        calibration = fitter(units) | {"provenance": provenance}
        summary["calibrations"][model] = _write(
            args.fit / f"calibration_{model}.json", calibration
        )
    summary["units"] = len(units)
    _write(args.fit / "fit_summary.json", summary)
    print(json.dumps(summary["calibrations"], indent=1))


def review(args: argparse.Namespace) -> None:
    units = _units(args.fit / "training_units.jsonl")
    component = _read(args.fit / "calibration_r3_component.json")
    result = training_review(
        units, component, _fitters(args.fit), _read(args.fit / "pooling_check.json")
    ) | {
        "training_units_sha256": _sha256(args.fit / "training_units.jsonl"),
        "reviewed_at_utc": _now(),
        "source": _source(),
    }
    _write(args.fit / "training_review.json", result)
    for model in MODELS:
        cv = result["grouped_cv"][model]["by_configuration"]
        print(
            model,
            {
                c.split("/")[-1]: (round(m["median_ape"], 1), round(m["p90_ape"], 1))
                for c, m in cv.items()
            },
        )
    print("candidate:", result["candidate"])


def predict(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise FileExistsError("refusing to overwrite sealed predictions")
    audit = _read(args.partitions / "partition_audit.json")
    inputs = args.partitions / "validation_inputs.jsonl"
    if _sha256(inputs) != audit["files"]["validation_inputs.jsonl"]:
        raise ValueError("validation inputs hash differs from its audit")
    review_result = _read(args.fit / "training_review.json")
    units = read_inputs(inputs)
    args.output.mkdir(parents=True)
    records = []
    for model in MODELS:
        calibration = _read(args.fit / f"calibration_{model}.json")
        records += predict_units(calibration, units, model)
    path = args.output / "validation_predictions.jsonl"
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records))
    manifest = {
        "predictions_sha256": _sha256(path),
        "predictions": len(records),
        "units": len(units),
        "candidate": review_result["candidate"],
        "calibrations": {
            m: _sha256(args.fit / f"calibration_{m}.json") for m in MODELS
        },
        "training_review_sha256": _sha256(args.fit / "training_review.json"),
        "validation_inputs_sha256": _sha256(inputs),
        "sealed_validation_targets_sha256": audit["files"]["validation_targets.jsonl"],
        "predicted_at_utc": _now(),
        "source": _source(),
    }
    _write(args.output / "prediction_manifest.json", manifest)
    print(json.dumps({k: manifest[k] for k in ("predictions", "units", "candidate")}))


def validate(args: argparse.Namespace) -> None:
    decision_path = args.output / "decision.json"
    if decision_path.exists():
        raise FileExistsError("a G3 decision exists; the validation pass is single")
    manifest = _read(args.predictions / "prediction_manifest.json")
    predictions = args.predictions / "validation_predictions.jsonl"
    if _sha256(predictions) != manifest["predictions_sha256"]:
        raise ValueError("sealed predictions changed since they were hashed")
    for model, digest in manifest["calibrations"].items():
        if _sha256(args.fit / f"calibration_{model}.json") != digest:
            raise ValueError(f"calibration {model} changed since prediction")
    audit = _read(args.partitions / "partition_audit.json")
    targets = Path(audit["sealed_validation_path"])
    unsealed_at = _now()
    os.chmod(targets, stat.S_IRUSR)
    payload = targets.read_bytes()
    if (
        hashlib.sha256(payload).hexdigest()
        != manifest["sealed_validation_targets_sha256"]
    ):
        raise ValueError("sealed validation targets do not match their hash")
    units = scored_units(
        args.partitions / "validation_inputs.jsonl", payload.splitlines()
    )
    observed = {
        (u.inputs.request_id, u.inputs.cell_id, u.configuration): u for u in units
    }
    records: dict[str, list[dict[str, Any]]] = {m: [] for m in MODELS}
    for line in predictions.read_text().splitlines():
        record = json.loads(line)
        unit = observed[
            (record["request_id"], record["cell_id"], record["configuration"])
        ]
        record["observed"] = unit.targets.get("e2e") if unit.successes else None
        record["successes"], record["attempts"] = unit.successes, unit.attempts
        records[record["model"]].append(record)
    intervals = _read(args.fit / "training_review.json")["intervals_q95_ape"]
    scores = {
        m: score_model(records[m], records["constant_median"], intervals[m])
        for m in MODELS
    }
    decision = decide(manifest["candidate"], scores) | {
        "unsealed_at_utc": unsealed_at,
        "decided_at_utc": _now(),
        "prediction_manifest_sha256": _sha256(
            args.predictions / "prediction_manifest.json"
        ),
        "source": _source(),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "scores": scores,
        "breakdowns": {
            m: {f: breakdown(records[m], f) for f in BREAKDOWN_FIELDS}
            | {"label": label_breakdown(records[m])}
            for m in MODELS
        },
    }
    report_sha = _write(args.output / "validation_report.json", report)
    decision["validation_report_sha256"] = report_sha
    decision_sha = _write(decision_path, decision)
    if decision["selected"]:
        _write(
            args.output / "model_freeze_marker.json",
            {
                "model": decision["selected"],
                "calibration_sha256": manifest["calibrations"][decision["selected"]],
                "decision_sha256": decision_sha,
                "commit": decision["source"]["commit"],
                "frozen_at_utc": _now(),
            },
        )
    print(json.dumps({k: decision[k] for k in ("candidate", "selected", "g3")}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="step", required=True)
    for name in ("pool", "fit", "review", "predict", "validate"):
        step = sub.add_parser(name)
        step.add_argument(
            "--partitions",
            type=Path,
            required=name in ("pool", "fit", "predict", "validate"),
        )
        step.add_argument("--fit", type=Path, required=name != "pool")
        step.add_argument(
            "--output", type=Path, required=name in ("pool", "predict", "validate")
        )
        if name == "pool":
            step.add_argument("--pilot-training", type=Path, required=True)
        if name == "validate":
            step.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    {
        "pool": pool,
        "fit": fit,
        "review": review,
        "predict": predict,
        "validate": validate,
    }[args.step](args)


if __name__ == "__main__":
    main()

"""Re-run the pilot's prompt rules on the G2 v3 calibration set (section 3.3).

Three steps, in the model environment except ``score``::

    .venv-model/bin/python scripts/vqa/run_g2v3_prompt_rules.py vision
    .venv-model/bin/python scripts/vqa/run_g2v3_prompt_rules.py text
    .venv/bin/python scripts/vqa/run_g2v3_prompt_rules.py score \\
        --vqa-root <GT-Vision-Lab/VQA a013f00> --python2 <PyPy 2.7> --output <dir>

The rules use answers and token counts, not latency, so they may run on any
CUDA GPU (section 3.3). ``vision`` encodes each calibration image once with
the pinned vision encoder and projector; ``text`` answers every candidate
prompt from those tensors with the pinned language model, greedy, at most 32
new tokens. The two halves run in separate processes so they fit a small
GPU; the projected-feature split is token-identical to the full model on the
same device (the lossless criterion). ``score`` exports every short
candidate's answers, scores them with the pinned official evaluator
lowercased (primary) and unchanged, and applies the short rule (the pilot's
section 3.4) and the long rule (its section 3.5, amendment A1).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from statistics import mean
from typing import Any

from adaptive_vlm.artifacts import append_jsonl, write_json_atomic
from adaptive_vlm.data.manifest import load_frozen_manifest
from adaptive_vlm.data.vqa_export import export_vqa_predictions, prepare_vqa_eval_subset
from adaptive_vlm.transport.tensors import TensorPayload

ROOT = Path(__file__).resolve().parents[2]
CALIBRATION = ROOT / "data/manifests/vqa_v2_g2v3_calibration"
CONFIG = ROOT / "configs/experiments/g2v3_calibration/p0.yaml"
ARTIFACT = ROOT / "configs/model/moondream2_artifact.yaml"
QUESTIONS = ROOT / "data/raw/vqa/v2_OpenEnded_mscoco_val2014_questions.json"
ANNOTATIONS = ROOT / "artifacts/official-vqa-g2/v2_mscoco_val2014_annotations.json"
WORK = ROOT / "artifacts/g2v3-prompt-rules"
SHAPE = (729, 2048)
SHORT = ("p0", "p1", "p2", "p3")  # P0 is reported only (pilot section 3.4 rule 5)
LONG = ("e1", "e2", "e3")
TOKEN_CAP = 32
NEAR_BEST_PP = 1.0
FLOOR_PERCENT = 50.0
LONG_MIN_MEAN_TOKENS = 24.0


def _plan(manifest: Any, template: str) -> dict[str, Any]:
    plan: dict[str, Any] = {
        "schema_version": 1,
        "purpose": "G2 v3 section 3.3 prompt rules",
        "template": template,
        "dataset_manifest_sha256": manifest.sha256,
        "schedule": [
            {
                "trial_id": f"r0000-{index:06d}",
                "request_id": item.request_id,
                "warmup": False,
                "repetition": 0,
            }
            for index, item in enumerate(manifest.items)
        ],
    }
    plan["plan_sha256"] = hashlib.sha256(
        json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return plan


def _adapter(components: str, device: str, cache_dir: Path) -> Any:
    from adaptive_vlm.config import load_experiment_config
    from adaptive_vlm.determinism import seed_everything
    from adaptive_vlm.models.moondream.adapter import MoondreamAdapter

    config = load_experiment_config(CONFIG)
    seed_everything(config.runtime.seed)
    return MoondreamAdapter.from_pretrained(
        config.model,
        cache_dir=cache_dir,
        artifact_manifest=ARTIFACT,
        vision_device=device,
        text_device=device,
        offline=True,
        components=components,
    )


def vision(args: argparse.Namespace) -> None:
    from adaptive_vlm.contracts import InferenceRequest

    manifest = load_frozen_manifest(CALIBRATION / "p0.jsonl")
    adapter = _adapter("vision", args.device, args.cache_dir)
    for index, item in enumerate(manifest.items):
        out = args.work / "tensors" / f"{item.request_id}.bf16"
        if out.exists():
            continue
        print(f"[{index + 1}/{len(manifest.items)}] {item.request_id}", flush=True)
        encoding = adapter.encode_projected(
            InferenceRequest(item.request_id, item.image_path, item.prompt)
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(TensorPayload.from_torch(encoding.projected.tensor).data)


def text(args: argparse.Namespace) -> None:
    from adaptive_vlm.transport.tensors import TensorInferenceRequest

    adapter = _adapter("text", args.device, args.cache_dir)
    for template in args.templates or (*SHORT, *LONG):
        manifest = load_frozen_manifest(CALIBRATION / f"{template}.jsonl")
        folder = args.work / "runs" / template
        if folder.exists():
            raise SystemExit(f"refusing to overwrite {folder}")
        folder.mkdir(parents=True)
        plan = _plan(manifest, template)
        write_json_atomic(folder / "plan.json", plan)
        for index, item in enumerate(manifest.items):
            print(f"{template} [{index + 1}/{len(manifest.items)}]", flush=True)
            data = (args.work / "tensors" / f"{item.request_id}.bf16").read_bytes()
            tensor = TensorPayload(SHAPE, "bfloat16", "little", "contiguous", data)
            row: dict[str, Any] = {
                **plan["schedule"][index],
                "plan_sha256": plan["plan_sha256"],
                "dataset_manifest_sha256": manifest.sha256,
            }
            try:
                result = adapter.generate_from_payload(
                    TensorInferenceRequest(item.request_id, item.prompt, tensor)
                )
                row.update(
                    status="ok",
                    output_text=result.output_text,
                    output_token_ids=list(result.output_token_ids),
                )
            except Exception as exc:  # a failure counts against the template
                row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            append_jsonl(folder / "requests.jsonl", row)


def run_metrics(run_dir: Path) -> dict[str, Any]:
    rows = [
        json.loads(line)
        for line in (run_dir / "requests.jsonl").read_text().splitlines()
        if line.strip()
    ]
    ok = [row for row in rows if row["status"] == "ok"]
    tokens = [len(row["output_token_ids"]) for row in ok]
    return {
        "requests": len(rows),
        "failed_requests": len(rows) - len(ok),
        "mean_output_tokens": mean(tokens) if tokens else None,
        "token_cap_hits": sum(count >= TOKEN_CAP for count in tokens),
    }


def select_short(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Pilot section 3.4 on the primary (lowercased) score."""

    eligible = {k: v for k, v in results.items() if k != "p0"}
    best = max(v["accuracy_percent"]["lowercased"] for v in eligible.values())
    if best < FLOOR_PERCENT:
        return {"selected": None, "best_eligible_accuracy_percent": best}
    near = sorted(
        k
        for k, v in eligible.items()
        if v["accuracy_percent"]["lowercased"] >= best - NEAR_BEST_PP
    )
    chosen = min(
        near,
        key=lambda k: (
            results[k]["token_cap_hits"],
            results[k]["mean_output_tokens"],
            k,
        ),
    )
    return {
        "selected": chosen.upper(),
        "best_eligible_accuracy_percent": best,
        "near_best": [k.upper() for k in near],
    }


def select_long(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Pilot section 3.5 (amendment A1 candidates)."""

    eligible = sorted(
        k
        for k, v in results.items()
        if v["failed_requests"] == 0
        and v["mean_output_tokens"] is not None
        and v["mean_output_tokens"] >= LONG_MIN_MEAN_TOKENS
    )
    if not eligible:
        return {"selected": None, "eligible": []}
    chosen = min(
        eligible,
        key=lambda k: (
            -results[k]["token_cap_hits"],
            -results[k]["mean_output_tokens"],
            k,
        ),
    )
    return {"selected": chosen.upper(), "eligible": [k.upper() for k in eligible]}


def _official(args: argparse.Namespace, subset: Path, predictions: Path) -> Any:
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
    )
    return json.loads(output.read_text())["accuracy_percent"]


def score(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    predictions_dir = args.output / "predictions"
    predictions_dir.mkdir(parents=True)
    subset = args.work / "subset"
    if not subset.exists():
        prepare_vqa_eval_subset(
            CALIBRATION / "p0.jsonl", QUESTIONS, ANNOTATIONS, subset
        )
    short: dict[str, dict[str, Any]] = {}
    for template in SHORT:
        manifest = CALIBRATION / f"{template}.jsonl"
        unchanged = predictions_dir / f"{template}.json"
        export_vqa_predictions(manifest, args.work / "runs" / template, unchanged)
        lowered = predictions_dir / f"{template}.lowercased.json"
        values = json.loads(unchanged.read_text())
        lowered.write_text(
            json.dumps([{**v, "answer": v["answer"].lower()} for v in values]) + "\n"
        )
        scores = {
            "lowercased": _official(args, subset, lowered),
            "unchanged": _official(args, subset, unchanged),
        }
        short[template] = {
            "manifest_sha256": load_frozen_manifest(manifest).sha256,
            "accuracy_percent": {k: v["overall"] for k, v in scores.items()},
            "accuracy_by_answer_type_percent": {
                k: v["perAnswerType"] for k, v in scores.items()
            },
            **run_metrics(args.work / "runs" / template),
        }
    long = {
        template: {
            "manifest_sha256": load_frozen_manifest(
                CALIBRATION / f"{template}.jsonl"
            ).sha256,
            **run_metrics(args.work / "runs" / template),
        }
        for template in LONG
    }
    record = {
        "schema_version": 1,
        "protocol": "docs/protocols/g2-v3-protocol.md section 3.3",
        "device": args.device_label,
        "path": "projected-feature split, vision and text in separate processes",
        "calibration_candidates_sha256": hashlib.sha256(
            (CALIBRATION / "candidates.json").read_bytes()
        ).hexdigest(),
        "subset_metadata": json.loads((subset / "metadata.json").read_text()),
        "rules": {
            "short": {
                "primary_score": "lowercased",
                "near_best_pp": NEAR_BEST_PP,
                "floor_percent": FLOOR_PERCENT,
                "token_cap": TOKEN_CAP,
            },
            "long": {"min_mean_output_tokens": LONG_MIN_MEAN_TOKENS},
        },
        "short": short,
        "long": long,
        "decision": {"short": select_short(short), "long": select_long(long)},
    }
    write_json_atomic(args.output / "selection.json", record)
    print(json.dumps(record["decision"], indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("vision", "text", "score"))
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".model-cache")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--templates", nargs="*")
    parser.add_argument("--vqa-root", type=Path)
    parser.add_argument("--python2", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device-label", default="development host CUDA GPU")
    args = parser.parse_args()
    if args.step == "vision":
        vision(args)
    elif args.step == "text":
        text(args)
    else:
        if None in (args.vqa_root, args.python2, args.output):
            parser.error("score needs --vqa-root, --python2 and --output")
        score(args)


if __name__ == "__main__":
    main()

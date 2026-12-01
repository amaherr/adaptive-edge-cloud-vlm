"""The lossy codec screen (G2 v3 amendment A2, gate Q1).

Three steps, each in its own process so a 4 GiB GPU holds one model half:

  vision  vision encoder + projector (GPU) on every screen image: the original
          and the image re-encoded as JPEG at quality 75, 50 and 30; saves
          the bf16 projected tensors and the JPEG sizes (git-ignored work dir)
  text    language model (GPU) on every request for every variant: lossless,
          each codec's round trip of the original tensor, each JPEG tensor;
          writes one fixed-run folder per variant plus payload sizes and
          codec times
  score   official VQA (pinned evaluator, unchanged and lowercased) of every
          variant, identical-answer share against lossless, sizes, and the
          A2 rule; writes the record

Run from the repository root; ``vision`` and ``text`` in the model
environment, ``score`` with the official evaluator's Python 2.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
from pathlib import Path
from statistics import median
from typing import Any

from adaptive_vlm.artifacts import append_jsonl, write_json_atomic
from adaptive_vlm.data.manifest import load_frozen_manifest
from adaptive_vlm.data.vqa_export import export_vqa_predictions, prepare_vqa_eval_subset
from adaptive_vlm.evaluation.int8_quality import identical_share
from adaptive_vlm.timing import perf_counter_ns
from adaptive_vlm.transport.codecs import INT8_ROWWISE_CODEC, get_codec
from adaptive_vlm.transport.tensors import TensorPayload

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data/manifests/prompt_calibration/p1.jsonl"
CONFIG = ROOT / "configs/experiments/aws_vqa_v3.yaml"  # model and seed only
ARTIFACT = ROOT / "configs/model/moondream2_artifact.yaml"
WORK = ROOT / "artifacts/codec-screen"
SHAPE = (729, 2048)
COMPACT_LIMIT = 150_000
MAX_DROP_PP = 1.0
MIN_IDENTICAL = 0.95
# Amendment A2, rules 3-5.
COMPACT = (
    "pca128-int8",
    "pca256-int4",
    "pca256-int8-zstd",
    "pca512-int4-zstd",
    "pool196-pca512-int8",
    "pool196-pca256-int8",
)
DIAGNOSTIC = ("int8", "int4", "pool196", "pca256", "pca512")
JPEG_QUALITIES = (75, 50, 30)


def codec_name(variant: str) -> str:
    return INT8_ROWWISE_CODEC if variant == "int8" else f"lossy-{variant}-v1"


def variants() -> list[str]:
    return [
        "lossless",
        *COMPACT,
        *DIAGNOSTIC,
        *(f"jpeg{q}" for q in JPEG_QUALITIES),
    ]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _plan(manifest: Any, variant: str) -> dict[str, Any]:
    plan: dict[str, Any] = {
        "schema_version": 1,
        "purpose": "G2 v3 phase 4 lossy codec screen (amendment A2)",
        "variant": variant,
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
    from PIL import Image

    from adaptive_vlm.contracts import InferenceRequest

    manifest = load_frozen_manifest(args.manifest)
    adapter = _adapter("vision", args.device, args.cache_dir)
    sizes: dict[str, dict[str, int]] = {}
    for index, item in enumerate(manifest.items):
        print(f"[{index + 1}/{len(manifest.items)}] {item.request_id}", flush=True)
        images = {"original": item.image_path}
        sizes[item.request_id] = {"original": item.image_path.stat().st_size}
        for quality in JPEG_QUALITIES:
            target = args.work / "images" / f"jpeg{quality}" / f"{item.request_id}.jpg"
            target.parent.mkdir(parents=True, exist_ok=True)
            buffer = io.BytesIO()
            with Image.open(item.image_path) as image:
                image.convert("RGB").save(buffer, format="JPEG", quality=quality)
            target.write_bytes(buffer.getvalue())
            images[f"jpeg{quality}"] = target
            sizes[item.request_id][f"jpeg{quality}"] = len(buffer.getvalue())
        for name, path in images.items():
            encoding = adapter.encode_projected(
                InferenceRequest(item.request_id, path, item.prompt)
            )
            payload = TensorPayload.from_torch(encoding.projected.tensor)
            out = args.work / "tensors" / name / f"{item.request_id}.bf16"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(payload.data)
    write_json_atomic(
        args.work / "vision.json",
        {"dataset_manifest_sha256": manifest.sha256, "image_bytes": sizes},
    )


def _tensor(path: Path) -> TensorPayload:
    return TensorPayload(SHAPE, "bfloat16", "little", "contiguous", path.read_bytes())


def text(args: argparse.Namespace) -> None:
    from adaptive_vlm.transport.tensors import TensorInferenceRequest

    manifest = load_frozen_manifest(args.manifest)
    adapter = _adapter("text", args.device, args.cache_dir)
    runs = args.work / "runs"
    selected = args.variants or variants()
    plans = {}
    for variant in selected:
        folder = runs / variant
        if folder.exists():
            raise SystemExit(f"refusing to overwrite {folder}")
        folder.mkdir(parents=True)
        plans[variant] = _plan(manifest, variant)
        write_json_atomic(folder / "plan.json", plans[variant])
    codecs = {
        v: get_codec(codec_name(v)) for v in selected if v in COMPACT + DIAGNOSTIC
    }
    sizes: dict[str, dict[str, Any]] = {v: {} for v in codecs}
    for index, item in enumerate(manifest.items):
        print(f"[{index + 1}/{len(manifest.items)}] {item.request_id}", flush=True)
        original = _tensor(args.work / "tensors/original" / f"{item.request_id}.bf16")
        for variant in selected:
            if variant in codecs:
                codec = codecs[variant]
                started = perf_counter_ns()
                coded = codec.encode(original)
                encode_ms = (perf_counter_ns() - started) / 1e6
                started = perf_counter_ns()
                tensor = codec.decode(
                    coded, shape=SHAPE, dtype="bfloat16", byte_order="little"
                )
                decode_ms = (perf_counter_ns() - started) / 1e6
                sizes[variant][item.request_id] = {
                    "bytes": len(coded),
                    "encode_ms": encode_ms,
                    "decode_ms": decode_ms,
                }
            elif variant.startswith("jpeg"):
                tensor = _tensor(
                    args.work / "tensors" / variant / f"{item.request_id}.bf16"
                )
            else:
                tensor = original
            result = adapter.generate_from_payload(
                TensorInferenceRequest(item.request_id, item.prompt, tensor)
            )
            append_jsonl(
                runs / variant / "requests.jsonl",
                {
                    **plans[variant]["schedule"][index],
                    "plan_sha256": plans[variant]["plan_sha256"],
                    "dataset_manifest_sha256": manifest.sha256,
                    "status": "ok",
                    "output_text": result.output_text,
                    "output_token_ids": list(result.output_token_ids),
                },
            )
    write_json_atomic(args.work / "codec_sizes.json", sizes)


def _official(
    args: argparse.Namespace, subset: Path, predictions: Path, output: Path
) -> float:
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
    return float(json.loads(output.read_text())["accuracy_percent"]["overall"])


def decide(
    accuracy: dict[str, dict[str, float]],
    identical: dict[str, float],
    payload: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """Amendment A2 rule 7 for every variant; the ranked compact admissions."""

    results: dict[str, Any] = {}
    for variant in identical:
        drops = {
            scoring: accuracy[scoring]["lossless"] - accuracy[scoring][variant]
            for scoring in ("unchanged", "lowercased")
        }
        checks = {
            "accuracy_unchanged_within_1pp": drops["unchanged"] <= MAX_DROP_PP,
            "accuracy_lowercased_within_1pp": drops["lowercased"] <= MAX_DROP_PP,
            "identical_at_least_95pct": identical[variant] >= MIN_IDENTICAL,
        }
        if variant in COMPACT:
            checks["payload_at_most_150000_bytes"] = (
                payload[variant]["max"] <= COMPACT_LIMIT
            )
        results[variant] = {
            "passes": all(checks.values()),
            "checks": checks,
            "accuracy_drop_pp": drops,
            "identical_share": identical[variant],
            "payload_bytes": payload.get(variant),
        }
    passing = sorted(
        (v for v in COMPACT if results[v]["passes"]),
        key=lambda v: (payload[v]["median"], -identical[v]),
    )
    jpeg = [f"jpeg{q}" for q in sorted(JPEG_QUALITIES) if results[f"jpeg{q}"]["passes"]]
    return {
        "variants": results,
        "kept_compact": passing[:2],
        "best_compact": passing[0] if passing else None,
        "jpeg_control": jpeg[0] if jpeg else None,
    }


def score(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    args.output.mkdir(parents=True)
    subset = args.work / "subset"
    if not subset.exists():
        prepare_vqa_eval_subset(args.manifest, args.questions, args.annotations, subset)
    accuracy: dict[str, dict[str, float]] = {"unchanged": {}, "lowercased": {}}
    answers: dict[str, dict[str, str]] = {}
    predictions_dir = args.output / "predictions"
    predictions_dir.mkdir()
    official_dir = args.work / "official"
    official_dir.mkdir(exist_ok=True)
    for variant in variants():
        predictions = predictions_dir / f"{variant}.json"
        export_vqa_predictions(args.manifest, args.work / "runs" / variant, predictions)
        lowered = official_dir / f"{variant}.lowercased.predictions.json"
        values = json.loads(predictions.read_text())
        lowered.write_text(
            json.dumps([{**v, "answer": v["answer"].lower()} for v in values]) + "\n"
        )
        answers[variant] = {str(v["question_id"]): v["answer"] for v in values}
        for scoring, path in (("unchanged", predictions), ("lowercased", lowered)):
            output = official_dir / f"{variant}.{scoring}.official.json"
            output.unlink(missing_ok=True)
            accuracy[scoring][variant] = _official(args, subset, path, output)
    identical = {
        v: identical_share(answers["lossless"], answers[v])
        for v in variants()
        if v != "lossless"
    }
    sizes = json.loads((args.work / "codec_sizes.json").read_text())
    image_bytes = json.loads((args.work / "vision.json").read_text())["image_bytes"]
    payload: dict[str, dict[str, float]] = {}
    for variant, rows in sizes.items():
        values = [r["bytes"] for r in rows.values()]
        payload[variant] = {
            "median": median(values),
            "max": max(values),
            "encode_ms_median": median(r["encode_ms"] for r in rows.values()),
            "decode_ms_median": median(r["decode_ms"] for r in rows.values()),
        }
    for quality in JPEG_QUALITIES:
        values = [b[f"jpeg{quality}"] for b in image_bytes.values()]
        payload[f"jpeg{quality}"] = {"median": median(values), "max": max(values)}
    payload["lossless_jpeg_original"] = {
        "median": median(b["original"] for b in image_bytes.values()),
        "max": max(b["original"] for b in image_bytes.values()),
    }
    from adaptive_vlm.transport.codecs.lossy import PCA_BASIS

    record = {
        "schema_version": 1,
        "rule": "docs/protocols/g2-v3-protocol.md amendment A2",
        "dataset_manifest_sha256": _sha256(args.manifest),
        "pca_basis_sha256": _sha256(PCA_BASIS),
        "accuracy_percent": accuracy,
        **decide(accuracy, identical, payload),
        "lossless_payload_bytes": {"bf16": 2 * SHAPE[0] * SHAPE[1]},
    }
    (args.output / "screen.json").write_text(
        json.dumps(record, indent=1, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {k: record[k] for k in ("kept_compact", "best_compact", "jpeg_control")}
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("vision", "text", "score"))
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".model-cache")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--variants", nargs="*", default=None)
    parser.add_argument("--questions", type=Path)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--vqa-root", type=Path)
    parser.add_argument("--python2", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    {"vision": vision, "text": text, "score": score}[args.step](args)


if __name__ == "__main__":
    main()

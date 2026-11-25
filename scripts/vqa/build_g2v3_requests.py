"""Build the G2 v3 requests: manifest, splits, long task and calibration set.

Implements G2 v3 protocol sections 3.1-3.3, step by step, refusing to
overwrite anything it has written. Run from the repository root::

    python scripts/vqa/build_g2v3_requests.py candidates
    python scripts/vqa/build_g2v3_requests.py walk          # fetches images
    python scripts/vqa/build_g2v3_requests.py calibration   # fetches images
    # ... run and score the prompt rules (score_g2v3_prompt_rules.py) ...
    python scripts/vqa/build_g2v3_requests.py requests --short P1 --long E1

``candidates`` writes the seeded candidate order (seed 6421, the first 800
eligible questions), excluding every question and image in any manifest
under ``data/manifests/`` at commit ``58d9674``. ``walk`` follows that order,
fetching each image from the official COCO bucket, until it holds 40 2-crop
and 40 multi-crop questions. ``calibration`` builds the 200-question
calibration set (seed 2612, excluding the same manifests and the G2 v3
walk) with one manifest per prompt candidate and an edge experiment config
for each. ``requests`` writes the frozen short manifest with the selected
short prompt, the splits, the long manifest with the selected long prompt,
and the two campaign experiment configs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from adaptive_vlm.data.manifest import load_frozen_manifest
from adaptive_vlm.data.vqa_import import import_vqa_v2
from adaptive_vlm.data.vqa_selection import (
    build_g2v3_splits,
    image_crop_count,
    ordered_candidates,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/vqa"))
from fetch_vqa_subset_images import fetch_one  # noqa: E402

PILOT_COMMIT = "58d9674"
QUESTIONS = ROOT / "data/raw/vqa/v2_OpenEnded_mscoco_val2014_questions.json"
ANNOTATIONS = ROOT / "artifacts/official-vqa-g2/v2_mscoco_val2014_annotations.json"
IMAGES = ROOT / "data/raw/coco/val2014"

MANIFEST_DIR = ROOT / "data/manifests/vqa_v2_g2v3"
CANDIDATES = MANIFEST_DIR / "candidates.json"
WALK = MANIFEST_DIR / "walk.json"
SHORT_MANIFEST = MANIFEST_DIR / "vqa_v2_g2v3.jsonl"
LONG_MANIFEST = MANIFEST_DIR / "vqa_v2_g2v3_long.jsonl"
REVISION = "vqa-v2-val2014-g2v3"
MANIFEST_SEED, MANIFEST_CANDIDATES = 6421, 800
PER_CLASS = 40
SPLIT_PER_CLASS = {"training": 20, "validation": 10, "evaluation": 10}

CALIBRATION_DIR = ROOT / "data/manifests/vqa_v2_g2v3_calibration"
CALIBRATION_CANDIDATES = CALIBRATION_DIR / "candidates.json"
CALIBRATION_CONFIGS = ROOT / "configs/experiments/g2v3_calibration"
CALIBRATION_SEED, CALIBRATION_COUNT = 2612, 200

# The pilot's candidates (G2 v2 protocol sections 3.1 and 3.5, amendment A1).
SHORT_TEMPLATES = {
    "P0": "{question}",
    "P1": "{question} Answer with a single word or phrase.",
    "P2": "{question} Answer in one or two words.",
    "P3": "{question} Respond with only the answer, in as few words as possible.",
}
LONG_TEMPLATES = {
    "E1": "Describe this image in detail.",
    "E2": "{question} Answer in at least three full sentences, describing "
    "everything in the image that relates to the question.",
    "E3": "Write a detailed paragraph describing this image, including the answer "
    "to this question: {question}",
}

SPLIT_PATH = ROOT / "configs/evaluation/vqa_split_v3.json"
LONG_SPLIT_PATH = ROOT / "configs/evaluation/vqa_split_v3_long.json"
CONFIG_PATH = ROOT / "configs/experiments/aws_vqa_v3.yaml"
LONG_CONFIG_PATH = ROOT / "configs/experiments/aws_vqa_v3_long.yaml"
# Protocol section 4.2 and 7.1: the conditions each task runs under.
CONDITIONS = {
    "short": {
        "training": [f"T{i:02d}" for i in range(1, 15)],
        "validation": [f"V{i:02d}" for i in range(1, 7)],
        "evaluation": [f"E{i:02d}" for i in range(1, 7)],
    },
    "long": {
        "training": ["T04", "T06", "T10", "T11"],
        "validation": ["V03", "V04"],
        "evaluation": ["E03", "E04"],
    },
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def refuse_existing(*paths: Path) -> None:
    for path in paths:
        if path.exists():
            raise SystemExit(f"refusing to overwrite {path.relative_to(ROOT)}")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8", newline="\n")


def pilot_exclusions(commit: str = PILOT_COMMIT) -> dict[str, Any]:
    """Question and image IDs of every VQA manifest under data/manifests/."""

    names = subprocess.run(
        ["git", "-C", str(ROOT), "ls-tree", "-r", "--name-only", commit],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    files = [
        n for n in names if n.startswith("data/manifests/") and n.endswith(".jsonl")
    ]
    questions: set[int] = set()
    images: set[int] = set()
    used: list[str] = []
    for name in files:
        text = subprocess.run(
            ["git", "-C", str(ROOT), "show", f"{commit}:{name}"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        vqa = [row for row in rows if row["source"] == "vqa-v2-val2014"]
        if not vqa:
            continue
        # Recorded by hash only: the pilot's file names may not appear on
        # this branch (gate X1).
        used.append(hashlib.sha256(text.encode()).hexdigest())
        for row in vqa:
            rid = row["request_id"].removeprefix("vqa-v2-val2014-")
            questions.add(int(rid.removesuffix("-long")))
            images.add(int(Path(row["image_path"]).stem.rsplit("_", 1)[1]))
    return {
        "commit": commit,
        "manifests": sorted(used),
        "questions": questions,
        "images": images,
    }


def candidate_record(
    *, seed: int, count: int, questions: set[int], images: set[int], sources: Any
) -> dict[str, Any]:
    question_rows = json.loads(QUESTIONS.read_text(encoding="utf-8"))["questions"]
    annotation_rows = json.loads(ANNOTATIONS.read_text(encoding="utf-8"))["annotations"]
    candidates = ordered_candidates(
        question_rows,
        annotation_rows,
        seed=seed,
        count=count,
        excluded_question_ids=questions,
        excluded_image_ids=images,
    )
    return {
        "schema_version": 1,
        "seed": seed,
        "count": count,
        "questions_sha256": sha256(QUESTIONS),
        "annotations_sha256": sha256(ANNOTATIONS),
        "exclusions": {k: v for k, v in sources.items() if k != "manifests"},
        "exclusion_manifest_sha256": sources["manifests"],
        "excluded_question_count": len(questions),
        "excluded_image_count": len(images),
        "candidates": candidates,
    }


def candidates() -> None:
    refuse_existing(CANDIDATES)
    excluded = pilot_exclusions()
    record = candidate_record(
        seed=MANIFEST_SEED,
        count=MANIFEST_CANDIDATES,
        questions=excluded["questions"],
        images=excluded["images"],
        sources={"commit": PILOT_COMMIT, "manifests": excluded["manifests"]},
    )
    write_json(CANDIDATES, record)
    print(json.dumps({"candidates": len(record["candidates"])}))


def fetch(image_ids: Iterable[int]) -> int:
    IMAGES.mkdir(parents=True, exist_ok=True)
    return sum(fetch_one(image_id, IMAGES) == "downloaded" for image_id in image_ids)


def walk() -> None:
    """Section 3.1: the first 40 2-crop and 40 multi-crop candidates."""

    refuse_existing(WALK)
    rows = json.loads(CANDIDATES.read_text())["candidates"]
    quotas = {True: PER_CLASS, False: PER_CLASS}
    selected: list[dict[str, Any]] = []
    downloaded = 0
    for position, row in enumerate(rows, 1):
        downloaded += fetch([row["image_id"]])
        image = IMAGES / f"COCO_val2014_{row['image_id']:012d}.jpg"
        crops = image_crop_count(image)
        if quotas[crops == 2]:
            quotas[crops == 2] -= 1
            selected.append({**row, "crop_count": crops, "position": position})
        if not any(quotas.values()):
            break
    else:
        raise SystemExit(f"{len(rows)} candidates cannot fill the strata: {quotas}")
    write_json(
        WALK,
        {
            "schema_version": 1,
            "candidates_sha256": sha256(CANDIDATES),
            "candidates_walked": position,
            "images_downloaded": downloaded,
            "selected": selected,
        },
    )
    print(json.dumps({"walked": position, "downloaded": downloaded}))


def calibration() -> None:
    """Section 3.3: 200 questions, seed 2612, one manifest per candidate."""

    refuse_existing(CALIBRATION_CANDIDATES, CALIBRATION_CONFIGS)
    excluded = pilot_exclusions()
    selected = json.loads(WALK.read_text())["selected"]
    record = candidate_record(
        seed=CALIBRATION_SEED,
        count=CALIBRATION_COUNT,
        questions=excluded["questions"] | {r["question_id"] for r in selected},
        images=excluded["images"] | {r["image_id"] for r in selected},
        sources={
            "commit": PILOT_COMMIT,
            "manifests": excluded["manifests"],
            "g2v3_walk_sha256": sha256(WALK),
        },
    )
    write_json(CALIBRATION_CANDIDATES, record)
    downloaded = fetch(row["image_id"] for row in record["candidates"])
    base = CALIBRATION_DIR / "p0.jsonl"
    import_vqa_v2(
        QUESTIONS,
        ANNOTATIONS,
        IMAGES,
        base,
        count=CALIBRATION_COUNT,
        seed=CALIBRATION_SEED,
        revision="vqa-v2-val2014-g2v3-calibration-p0",
        candidates_path=CALIBRATION_CANDIDATES,
        prompt_template=SHORT_TEMPLATES["P0"],
    )
    for key, template in {**SHORT_TEMPLATES, **LONG_TEMPLATES}.items():
        name = key.lower()
        if name != "p0":
            write_variant(base, CALIBRATION_DIR / f"{name}.jsonl", key, template)
        write_calibration_config(name)
    print(json.dumps({"questions": CALIBRATION_COUNT, "downloaded": downloaded}))


def write_variant(base: Path, path: Path, key: str, template: str) -> None:
    """The base rows with another template; long templates are timed only."""

    long = key.startswith("E")
    rows = []
    for line in base.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        question = row["prompt"]
        row.update(
            prompt=template.replace("{question}", question),
            revision=f"vqa-v2-val2014-g2v3-calibration-{key.lower()}",
        )
        if long:
            row.update(scoring="none", references=[])
        rows.append(row)
    path.write_text(
        "".join(
            json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in rows
        ),
        encoding="utf-8",
        newline="\n",
    )
    load_frozen_manifest(
        path, expected_revision=f"vqa-v2-val2014-g2v3-calibration-{key.lower()}"
    )


def write_calibration_config(name: str) -> None:
    path = CALIBRATION_CONFIGS / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"""schema_version: 1
name: g2v3-prompt-calibration-{name}
mode: edge
model_config: ../../model/moondream2.yaml
edge_hardware_config: ../../hardware/local_edge.yaml
cloud_hardware_config: ../../hardware/cloud_pending.yaml
dataset:
  manifest_path: ../../../data/manifests/vqa_v2_g2v3_calibration/{name}.jsonl
  revision: vqa-v2-val2014-g2v3-calibration-{name}
runtime:
  seed: 42
  warmup_requests: 1
  measured_repetitions: 1
transport:
  host: 127.0.0.1
  port: 5050
  timeout_seconds: 120.0
  protocol_version: 1
artifacts_dir: ../../../artifacts
""",
        encoding="utf-8",
        newline="\n",
    )


def requests(short_key: str, long_key: str) -> None:
    """Freeze the manifest with the selected prompts, the splits and configs."""

    refuse_existing(
        SHORT_MANIFEST,
        LONG_MANIFEST,
        SPLIT_PATH,
        LONG_SPLIT_PATH,
        CONFIG_PATH,
        LONG_CONFIG_PATH,
    )
    walked = json.loads(WALK.read_text())
    import_vqa_v2(
        QUESTIONS,
        ANNOTATIONS,
        IMAGES,
        SHORT_MANIFEST,
        count=2 * PER_CLASS,
        seed=MANIFEST_SEED,
        revision=REVISION,
        candidates_path=CANDIDATES,
        two_crop_count=PER_CLASS,
        prompt_template=SHORT_TEMPLATES[short_key],
    )
    manifest = load_frozen_manifest(SHORT_MANIFEST, expected_revision=REVISION)
    expected = {f"vqa-v2-val2014-{r['question_id']}" for r in walked["selected"]}
    if {item.request_id for item in manifest.items} != expected:
        raise SystemExit("the import selected different questions from the walk")
    splits = build_g2v3_splits(
        SHORT_MANIFEST, seed=MANIFEST_SEED, per_class=SPLIT_PER_CLASS
    )

    suffix = SHORT_TEMPLATES[short_key].replace("{question}", "")
    wanted = {rid for ids in splits["long"].values() for rid in ids}
    rows = []
    for line in SHORT_MANIFEST.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if f"{row['request_id']}-long" not in wanted:
            continue
        question = row["prompt"].removesuffix(suffix)
        row.update(
            request_id=f"{row['request_id']}-long",
            prompt=LONG_TEMPLATES[long_key].replace("{question}", question),
            scoring="none",
            references=[],
            revision=f"{REVISION}-long",
        )
        rows.append(row)
    LONG_MANIFEST.write_text(
        "".join(
            json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in rows
        ),
        encoding="utf-8",
        newline="\n",
    )
    long_manifest = load_frozen_manifest(
        LONG_MANIFEST, expected_revision=f"{REVISION}-long"
    )

    from adaptive_vlm.config import load_experiment_config, model_contract_fingerprint

    write_configs()
    contract = model_contract_fingerprint(load_experiment_config(CONFIG_PATH).model)
    crops = json.loads(
        SHORT_MANIFEST.with_name("vqa_v2_g2v3.selection.json").read_text()
    )["crop_counts"]
    common = {
        "schema_version": 2,
        "campaign_id": "vqa-v3",
        "protocol_path": "../../docs/protocols/g2-v3-protocol.md",
        "model_contract_sha256": contract,
        "request_split_seed": MANIFEST_SEED,
        "max_new_tokens": 32,
        "bootstrap_seed": 1707,
        "bootstrap_resamples": 2000,
        "confidence_level": 0.95,
    }
    short_split: dict[str, Any] = {
        **common,
        "task_type": "vqa_short_answer",
        "template_id": short_key,
        "template": SHORT_TEMPLATES[short_key],
        "dataset_revision": REVISION,
        "dataset_manifest_path": f"../../{SHORT_MANIFEST.relative_to(ROOT).as_posix()}",
        "dataset_manifest_sha256": manifest.sha256,
        "request_split_counts": {k: 2 * v for k, v in SPLIT_PER_CLASS.items()},
        "two_crop_request_counts": dict(SPLIT_PER_CLASS),
    }
    long_split: dict[str, Any] = {
        **common,
        "task": "long",
        "task_bucket": "vqa-long-answer-32-token-budget",
        "template_id": long_key,
        "template": LONG_TEMPLATES[long_key],
        "dataset_revision": f"{REVISION}-long",
        "dataset_manifest_path": f"../../{LONG_MANIFEST.relative_to(ROOT).as_posix()}",
        "dataset_manifest_sha256": long_manifest.sha256,
    }
    for name in SPLIT_PER_CLASS:
        short_split[f"{name}_request_ids"] = splits["short"][name]
        short_split[f"{name}_network_condition_ids"] = CONDITIONS["short"][name]
        long_split[f"{name}_request_ids"] = splits["long"][name]
        long_split[f"{name}_two_crop_count"] = sum(
            crops[rid.removesuffix("-long")] == 2 for rid in splits["long"][name]
        )
        long_split[f"{name}_network_condition_ids"] = CONDITIONS["long"][name]
    write_json(SPLIT_PATH, short_split)
    write_json(LONG_SPLIT_PATH, long_split)
    print(
        json.dumps(
            {
                "manifest_sha256": manifest.sha256,
                "long_manifest_sha256": long_manifest.sha256,
                "long_requests": len(rows),
            }
        )
    )


def write_configs() -> None:
    for path, name, manifest, revision in (
        (CONFIG_PATH, "aws-vqa-v3", "vqa_v2_g2v3.jsonl", REVISION),
        (
            LONG_CONFIG_PATH,
            "aws-vqa-v3-long",
            "vqa_v2_g2v3_long.jsonl",
            f"{REVISION}-long",
        ),
    ):
        path.write_text(
            f"""schema_version: 1
name: {name}
mode: cloud
model_config: ../model/moondream2.yaml
edge_hardware_config: ../hardware/aws_edge_g6f_2xlarge.yaml
cloud_hardware_config: ../hardware/aws_cloud_g6_xlarge.yaml
dataset:
  manifest_path: ../../data/manifests/vqa_v2_g2v3/{manifest}
  revision: {revision}
runtime:
  seed: 42
  warmup_requests: 1
  measured_repetitions: 2
transport:
  host: 10.42.1.20
  port: 5050
  timeout_seconds: 120.0
  protocol_version: 2
artifacts_dir: ../../artifacts
""",
            encoding="utf-8",
            newline="\n",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="step", required=True)
    sub.add_parser("candidates")
    sub.add_parser("walk")
    sub.add_parser("calibration")
    final = sub.add_parser("requests")
    final.add_argument("--short", choices=sorted(SHORT_TEMPLATES)[1:], required=True)
    final.add_argument("--long", choices=sorted(LONG_TEMPLATES), required=True)
    args = parser.parse_args()
    if args.step == "candidates":
        candidates()
    elif args.step == "walk":
        walk()
    elif args.step == "calibration":
        calibration()
    else:
        requests(args.short, args.long)


if __name__ == "__main__":
    main()

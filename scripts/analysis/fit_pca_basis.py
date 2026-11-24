"""Fit the PCA basis of the projected features (G2 v3 amendment A2).

Runs the pinned vision encoder and projector on the pilot's 60 short-task
training images, and fits mean and the top 512 principal components of the
43,740 projected vectors (729 per image, 2048 dimensions) in float64. Each
component's sign is fixed so that its largest-magnitude entry is positive,
which makes the fit reproducible. Writes the basis that the ``pca`` codec
stages load, and a JSON record of what it was fitted on. Run from the
repository root in the model environment::

    .venv-model/bin/python scripts/analysis/fit_pca_basis.py --record <file>
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from adaptive_vlm.contracts import InferenceRequest
from adaptive_vlm.data.manifest import load_frozen_manifest
from adaptive_vlm.transport.codecs.lossy import PCA_BASIS, bf16_to_float32
from adaptive_vlm.transport.tensors import TensorPayload

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/experiments/aws_vqa_v2.yaml"
SPLIT = ROOT / "configs/evaluation/vqa_split_v2.json"
ARTIFACT = ROOT / "configs/model/moondream2_artifact.yaml"
KEEP = 512


def fit(vectors: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean, top components (D, KEEP) and all eigenvalues, descending."""

    count = sum(v.shape[0] for v in vectors)
    width = vectors[0].shape[1]
    total = np.zeros(width, np.float64)
    gram = np.zeros((width, width), np.float64)
    for block in vectors:
        values = block.astype(np.float64)
        total += values.sum(axis=0)
        gram += values.T @ values
    mean = total / count
    covariance = gram / count - np.outer(mean, mean)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    components = eigenvectors[:, :KEEP]
    signs = np.sign(components[np.abs(components).argmax(axis=0), range(KEEP)])
    return mean, components * signs, eigenvalues


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=PCA_BASIS)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".model-cache")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.output.exists() or args.record.exists():
        raise SystemExit("refusing to overwrite an existing basis or record")

    from adaptive_vlm.config import load_experiment_config
    from adaptive_vlm.determinism import seed_everything
    from adaptive_vlm.models.moondream.adapter import MoondreamAdapter

    config = load_experiment_config(CONFIG)
    seed_everything(config.runtime.seed)
    manifest = load_frozen_manifest(
        config.dataset.manifest_path, expected_revision=config.dataset.revision
    )
    training = set(json.loads(SPLIT.read_text())["training_request_ids"])
    items = [item for item in manifest.items if item.request_id in training]
    if len(items) != 60:
        raise SystemExit(f"expected 60 training images, found {len(items)}")
    adapter = MoondreamAdapter.from_pretrained(
        config.model,
        cache_dir=args.cache_dir,
        artifact_manifest=ARTIFACT,
        vision_device=args.device,
        text_device=args.device,
        offline=True,
        components="vision",
    )
    vectors = []
    for item in items:
        encoding = adapter.encode_projected(
            InferenceRequest(item.request_id, item.image_path, item.prompt)
        )
        payload = TensorPayload.from_torch(encoding.projected.tensor)
        rows, columns = payload.shape
        vectors.append(bf16_to_float32(payload.data, rows, columns, payload.byte_order))
    mean, components, eigenvalues = fit(vectors)
    buffer = io.BytesIO()
    np.savez(
        buffer, mean=mean.astype(np.float32), components=components.astype(np.float32)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(buffer.getvalue())
    explained = np.cumsum(eigenvalues) / eigenvalues.sum()
    record = {
        "schema_version": 1,
        "fitted_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "basis_path": str(args.output.relative_to(ROOT)),
        "basis_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "dataset_manifest_sha256": manifest.sha256,
        "split_sha256": hashlib.sha256(SPLIT.read_bytes()).hexdigest(),
        "images": [item.request_id for item in items],
        "vectors": int(sum(v.shape[0] for v in vectors)),
        "dimensions": int(vectors[0].shape[1]),
        "components_kept": KEEP,
        "explained_variance": {
            str(k): float(explained[k - 1]) for k in (32, 64, 128, 256, 512)
        },
    }
    args.record.parent.mkdir(parents=True, exist_ok=True)
    args.record.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print(
        json.dumps(
            {k: record[k] for k in ("basis_sha256", "vectors", "explained_variance")},
            indent=1,
        )
    )


if __name__ == "__main__":
    main()

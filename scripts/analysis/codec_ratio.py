"""Lossless transport step: codec ratio and time on real projected tensors.

Runs the pinned vision encoder and projector on every request of a manifest
(default: the pilot's short task, read from commit 58d9674 by
``pilot_inputs``), codes each bf16 tensor with
``bf16-planes-zstd-v1`` and checks the round trip is bit-exact. Records the
coded size, the ratio, and the encode and decode times, and computes the N7
threshold of the G2 v3 protocol: the link rate below which the coded payload
arrives sooner,

    rate < bytes saved x 8 / (encode ms + decode ms).

Times are from the host that runs this (``--device`` and the CPU); the
campaign hosts' times are measured again in the pilot on AWS. Run from the
repository root in the model environment::

    .venv-model/bin/python scripts/analysis/codec_ratio.py --output <file>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import Any

from adaptive_vlm.contracts import InferenceRequest
from adaptive_vlm.data.manifest import load_frozen_manifest
from adaptive_vlm.timing import perf_counter_ns
from adaptive_vlm.transport.codecs import BF16_PLANES_ZSTD
from adaptive_vlm.transport.codecs.planes import BytePlaneZstd
from adaptive_vlm.transport.quantization import quantize_int8_rows
from adaptive_vlm.transport.tensors import TensorPayload

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/experiments/aws_vqa_v3.yaml"  # model and seed only
ARTIFACT = ROOT / "configs/model/moondream2_artifact.yaml"


def _ms(started_ns: int) -> float:
    return (perf_counter_ns() - started_ns) / 1_000_000


def measure(
    tensor: TensorPayload, codec: BytePlaneZstd, repeats: int
) -> dict[str, Any]:
    encode, decode = [], []
    coded = b""
    for _ in range(repeats):
        started = perf_counter_ns()
        coded = codec.encode(tensor)
        encode.append(_ms(started))
        started = perf_counter_ns()
        restored = codec.decode(
            coded, shape=tensor.shape, dtype=tensor.dtype, byte_order=tensor.byte_order
        )
        decode.append(_ms(started))
        if restored.data != tensor.data:
            raise RuntimeError("codec round trip is not bit-exact")
    return {
        "raw_bytes": len(tensor.data),
        "coded_bytes": len(coded),
        "int8_bytes": len(quantize_int8_rows(tensor).data),
        "ratio": len(coded) / len(tensor.data),
        "encode_ms": median(encode),
        "decode_ms": median(decode),
        "tensor_sha256": hashlib.sha256(tensor.data).hexdigest(),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    saved = median(r["raw_bytes"] - r["coded_bytes"] for r in rows)
    codec_ms = median(r["encode_ms"] + r["decode_ms"] for r in rows)
    return {
        "requests": len(rows),
        "bit_exact": True,
        "raw_bytes": rows[0]["raw_bytes"],
        "coded_bytes_median": median(r["coded_bytes"] for r in rows),
        "coded_bytes_range": [
            min(r["coded_bytes"] for r in rows),
            max(r["coded_bytes"] for r in rows),
        ],
        "ratio_median": median(r["ratio"] for r in rows),
        "encode_ms_median": median(r["encode_ms"] for r in rows),
        "decode_ms_median": median(r["decode_ms"] for r in rows),
        "bytes_saved_median": saved,
        # N7: coding pays off below this rate (Mb/s).
        "n7_threshold_mbps": saved * 8 / (codec_ms * 1000) if codec_ms else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".model-cache")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--level", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")

    from adaptive_vlm.config import load_experiment_config
    from adaptive_vlm.determinism import seed_everything
    from adaptive_vlm.models.moondream.adapter import MoondreamAdapter

    config = load_experiment_config(args.config)
    seed_everything(config.runtime.seed)
    if args.manifest is not None:
        manifest = load_frozen_manifest(args.manifest)
    else:
        from pilot_inputs import pilot_manifest

        manifest = pilot_manifest()
    adapter = MoondreamAdapter.from_pretrained(
        config.model,
        cache_dir=args.cache_dir,
        artifact_manifest=ARTIFACT,
        vision_device=args.device,
        text_device=args.device,
        offline=True,
        components="vision",
    )
    codec = BytePlaneZstd(level=args.level)
    rows = []
    for item in manifest.items[: args.limit]:
        encoding = adapter.encode_projected(
            InferenceRequest(item.request_id, item.image_path, item.prompt)
        )
        tensor = TensorPayload.from_torch(encoding.projected.tensor)
        rows.append(
            {"request_id": item.request_id, **measure(tensor, codec, args.repeats)}
        )
    import zstandard

    record = {
        "schema_version": 1,
        "measured_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "codec": BF16_PLANES_ZSTD,
        "zstd_level": args.level,
        "repeats": args.repeats,
        "dataset_manifest_sha256": manifest.sha256,
        "device": args.device,
        "host": {
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "zstandard": zstandard.__version__,
        },
        "summary": summarize(rows),
        "requests": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print(json.dumps(record["summary"], indent=1, sort_keys=True))


if __name__ == "__main__":
    main()

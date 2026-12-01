"""The lossy codec screen's selection rule (G2 v3 amendment A2, rule 7)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "codec_screen", ROOT / "scripts/analysis/codec_screen.py"
)
assert _spec is not None and _spec.loader is not None
screen: Any = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(screen)


def _inputs(
    changes: dict[str, tuple[float, float, float, int]],
) -> tuple[dict[str, dict[str, float]], dict[str, float], dict[str, dict[str, float]]]:
    """Per variant: (unchanged %, lowercased %, identical share, max bytes)."""

    accuracy: dict[str, dict[str, float]] = {
        "unchanged": {"lossless": 57.0},
        "lowercased": {"lossless": 79.0},
    }
    identical: dict[str, float] = {}
    payload: dict[str, dict[str, float]] = {}
    for variant in [*screen.COMPACT, *screen.DIAGNOSTIC, "jpeg75", "jpeg50", "jpeg30"]:
        unchanged, lowered, same, size = changes.get(variant, (50.0, 70.0, 0.8, 99_000))
        accuracy["unchanged"][variant] = unchanged
        accuracy["lowercased"][variant] = lowered
        identical[variant] = same
        payload[variant] = {"median": size, "max": size}
    return accuracy, identical, payload


def test_rule_ranks_passing_compact_codecs_by_size() -> None:
    accuracy, identical, payload = _inputs(
        {
            "pca128-int8": (56.5, 78.5, 0.96, 95_000),
            "pool196-pca256-int8": (56.2, 78.2, 0.97, 51_000),
            "pool196-pca512-int8": (56.9, 78.9, 0.99, 101_000),
            "pca256-int8-zstd": (57.0, 79.0, 0.99, 151_000),  # too large
            "jpeg30": (56.5, 78.5, 0.96, 20_000),
            "jpeg50": (56.8, 78.8, 0.97, 30_000),
        }
    )
    result = screen.decide(accuracy, identical, payload)
    assert result["kept_compact"] == ["pool196-pca256-int8", "pca128-int8"]
    assert result["best_compact"] == "pool196-pca256-int8"
    assert result["jpeg_control"] == "jpeg30"
    oversized = result["variants"]["pca256-int8-zstd"]
    assert not oversized["passes"]
    assert oversized["checks"]["payload_at_most_150000_bytes"] is False
    assert "payload_at_most_150000_bytes" not in result["variants"]["int8"]["checks"]


def test_rule_needs_both_scorings_and_identical_answers() -> None:
    accuracy, identical, payload = _inputs(
        {
            "pca128-int8": (56.5, 77.5, 0.99, 95_000),  # lowercased drops 1.5 pp
            "pca256-int4": (56.5, 78.5, 0.94, 99_000),  # 94% identical
        }
    )
    result = screen.decide(accuracy, identical, payload)
    assert result["kept_compact"] == [] and result["best_compact"] is None
    assert result["jpeg_control"] is None
    assert not result["variants"]["pca128-int8"]["checks"][
        "accuracy_lowercased_within_1pp"
    ]
    assert not result["variants"]["pca256-int4"]["checks"]["identical_at_least_95pct"]


def test_variant_names_map_to_registered_codecs() -> None:
    assert screen.codec_name("int8") == "int8-rowwise-v1"
    assert screen.codec_name("pca256-int4") == "lossy-pca256-int4-v1"
    names = screen.variants()
    assert names[0] == "lossless" and len(names) == 1 + 6 + 5 + 3

"""Cell winners, paired margins and gate WR (G2 v3 sections 11, 12.2; A6)."""

from __future__ import annotations

import random
from typing import Any

from adaptive_vlm.evaluation.cell_winners import (
    cell_result,
    evaluate_cells,
    option_of,
)

EDGE, CLOUD = "edge/full", "cloud/raw_image"
BF16, ZSTD, INT8 = (
    "distributed/projected/synchronous",
    "distributed/projected/bf16_zstd",
    "distributed/projected/int8",
)
IDS = [f"vqa-v2-val2014-{q}" for q in range(10)]
CROPS = {rid: (2 if i < 5 else 9) for i, rid in enumerate(IDS)}


def _rows(cell: str, base: dict[str, float], *, noise: float = 5.0) -> list[dict]:
    rng = random.Random(cell)
    rows = []
    for rid in IDS:
        for repetition in (0, 1):
            for configuration, ms in base.items():
                rows.append(
                    {
                        "cell_id": cell,
                        "request_id": rid,
                        "repetition": repetition,
                        "configuration_id": configuration,
                        "status": "ok",
                        "warmup": False,
                        "observed_end_to_end_ms": ms + rng.uniform(-noise, noise),
                    }
                )
    return rows


def test_options_follow_the_registry() -> None:
    assert [option_of(c) for c in (EDGE, CLOUD, BF16, ZSTD, INT8)] == [
        "edge",
        "cloud",
        "split",
        "split",
        "split",
    ]


def test_runner_up_is_another_option_and_the_margin_is_paired() -> None:
    rows = _rows("T10-L0-long-C3", {EDGE: 4000, CLOUD: 3300, BF16: 3000, ZSTD: 3010})
    observations = [
        (
            r["request_id"],
            r["repetition"],
            r["configuration_id"],
            r["observed_end_to_end_ms"],
        )
        for r in rows
    ]
    result = cell_result(observations, configurations=(EDGE, CLOUD, BF16, ZSTD))
    assert result["winner"] == BF16 and result["runner_up"] == CLOUD
    assert 280 < result["margin_ms"] < 320 and result["outright"]
    assert result["paired"] == 20 and result["request_ids"] == 10
    low, high = result["margin_ci_ms"]
    assert low <= result["margin_ms"] <= high


def test_wr_passes_with_an_outright_win_for_every_option() -> None:
    rows = (
        _rows("T04-L0", {EDGE: 1000, CLOUD: 700, BF16: 1100, ZSTD: 1110, INT8: 1050})
        + _rows(
            "T02-L0-C2", {EDGE: 1000, CLOUD: 1400, BF16: 1500, ZSTD: 1500, INT8: 1450}
        )
        + _rows(
            "T10-L0-long-C3",
            {EDGE: 4000, CLOUD: 3300, BF16: 3100, ZSTD: 3120, INT8: 2950},
        )
    )
    result = evaluate_cells(rows, CROPS)
    assert len(result["cells"]) == 6  # three cells x two crop classes
    cell = result["cells"]["T10-L0-long-C3|two_crop"]
    assert cell["lossless"]["winner"] == BF16
    assert cell["lossy"]["winner"] == INT8
    gate = result["gate"]
    assert gate["pass"] and gate["target_lossless_and_lossy_split"]
    assert len(gate["outright_wins"]["edge"]) == 2


def test_wr_fails_without_an_outright_split_win() -> None:
    rows = (
        _rows("T04-L0", {EDGE: 1000, CLOUD: 700, BF16: 1100, ZSTD: 1110, INT8: 1050})
        + _rows(
            "T02-L0-C2", {EDGE: 1000, CLOUD: 1400, BF16: 1500, ZSTD: 1500, INT8: 1450}
        )
        # The split ties the cloud within noise: its CI includes zero.
        + _rows(
            "T10-L0-long-C3",
            {EDGE: 4000, CLOUD: 3000, BF16: 3001, ZSTD: 3005, INT8: 3002},
            noise=60.0,
        )
    )
    gate = evaluate_cells(rows, CROPS)["gate"]
    assert gate["edge"] and gate["cloud"] and not gate["split"]
    assert not gate["pass"]
    assert gate["adjustment_order"][0].startswith("rate up")


def test_failed_and_warmup_attempts_are_left_out() -> None:
    rows: list[dict[str, Any]] = _rows("T04-L0", {EDGE: 1000, CLOUD: 700})
    rows.append({**rows[0], "status": "error", "observed_end_to_end_ms": 1.0})
    rows.append({**rows[1], "warmup": True, "observed_end_to_end_ms": 1.0})
    result = evaluate_cells(rows, CROPS)
    cell = result["cells"]["T04-L0|two_crop"]["lossy"]
    assert cell["winner"] == CLOUD and cell["medians_ms"][CLOUD] > 600

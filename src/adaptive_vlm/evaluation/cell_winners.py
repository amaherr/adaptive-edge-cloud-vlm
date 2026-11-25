"""Cell winners and paired margins (G2 v3 protocol section 12.2) and gate WR.

A cell is one condition x load state x task x crop class (section 7.1). For
each cell and oracle:

- the **winner** is the configuration with the lowest median end-to-end
  latency over the cell's successful attempts;
- the **runner-up** is the best configuration of a different option;
- the **paired margin** is the median, over (request ID, repetition) pairs
  where both succeeded, of the runner-up's latency minus the winner's; its
  95% CI comes from a cluster bootstrap over request IDs (seed 1707, 2,000
  resamples);
- the win is **outright** when the CI's lower bound is above zero.

The **lossless** oracle uses the lossless configurations only, the **lossy**
oracle every admitted configuration. Gate WR (section 11, amendment A6) passes
when edge, cloud and split each win at least one cell outright: edge and
cloud in the lossless oracle, the split in either (a lossless split win in
the lossless oracle, or an int8 win in the lossy oracle). The target, one
lossless and one lossy split win, is reported, not gated.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from statistics import median
from typing import Any

from adaptive_vlm.scheduler.configuration import (
    ALL_CONFIGURATIONS,
    SPEC_BY_ID,
    ConfigurationId,
)

SEED = 1707
RESAMPLES = 2000
ORDER = tuple(spec.id.value for spec in ALL_CONFIGURATIONS)
LOSSLESS = tuple(spec.id.value for spec in ALL_CONFIGURATIONS if spec.lossless)


def option_of(configuration: str) -> str:
    return SPEC_BY_ID[ConfigurationId(configuration)].option.value


def crop_class(crops: int) -> str:
    return "two_crop" if crops == 2 else "multi_crop"


Observation = tuple[str, int, str, float]  # request ID, repetition, config, ms


def _median_ci(
    pairs: Mapping[str, Sequence[float]], *, seed: int, resamples: int
) -> tuple[float, float, float]:
    ids = sorted(pairs)
    values = [v for rid in ids for v in pairs[rid]]
    estimate = median(values)
    rng = random.Random(seed)
    stats = []
    for _ in range(resamples):
        sample = [v for rid in rng.choices(ids, k=len(ids)) for v in pairs[rid]]
        stats.append(median(sample))
    stats.sort()
    low = stats[int(0.025 * resamples)]
    high = stats[min(resamples - 1, int(0.975 * resamples))]
    return estimate, low, high


def cell_result(
    observations: Iterable[Observation],
    *,
    configurations: Sequence[str],
    seed: int = SEED,
    resamples: int = RESAMPLES,
) -> dict[str, Any]:
    """Winner, runner-up and paired margin of one cell in one oracle."""

    latency: dict[str, dict[tuple[str, int], float]] = defaultdict(dict)
    for request_id, repetition, configuration, ms in observations:
        if configuration in configurations:
            latency[configuration][(request_id, repetition)] = ms
    medians = {c: median(v.values()) for c, v in latency.items() if v}
    ranked = sorted(medians, key=lambda c: (medians[c], ORDER.index(c)))
    if not ranked:
        return {"winner": None, "reason": "no successful attempts"}
    winner = ranked[0]
    rivals = [c for c in ranked if option_of(c) != option_of(winner)]
    result: dict[str, Any] = {
        "medians_ms": {c: medians[c] for c in ranked},
        "winner": winner,
        "winner_option": option_of(winner),
        "runner_up": rivals[0] if rivals else None,
    }
    if not rivals:
        result["reason"] = "no configuration of another option"
        return result
    pairs: dict[str, list[float]] = defaultdict(list)
    for key, ms in latency[winner].items():
        other = latency[rivals[0]].get(key)
        if other is not None:
            pairs[key[0]].append(other - ms)
    if not pairs:
        result["reason"] = "no paired attempts"
        return result
    estimate, low, high = _median_ci(pairs, seed=seed, resamples=resamples)
    result.update(
        margin_ms=estimate,
        margin_ci_ms=[low, high],
        paired=sum(len(v) for v in pairs.values()),
        request_ids=len(pairs),
        outright=low > 0,
    )
    return result


def evaluate_cells(
    rows: Iterable[Mapping[str, Any]],
    crops: Mapping[str, int],
    *,
    seed: int = SEED,
    resamples: int = RESAMPLES,
) -> dict[str, Any]:
    """Every cell's result in both oracles, and the WR decision.

    ``rows`` are measured attempts with ``cell_id``, ``request_id``,
    ``repetition``, ``configuration_id``, ``status`` and
    ``observed_end_to_end_ms``; ``crops`` maps a request ID (without a task
    suffix) to its crop count.
    """

    cells: dict[str, list[Observation]] = defaultdict(list)
    for row in rows:
        if row.get("warmup") or row.get("status") != "ok":
            continue
        base = str(row["request_id"]).removesuffix("-long")
        key = f"{row['cell_id']}|{crop_class(crops[base])}"
        cells[key].append(
            (
                str(row["request_id"]),
                int(row["repetition"]),
                str(row["configuration_id"]),
                float(row["observed_end_to_end_ms"]),
            )
        )
    results: dict[str, Any] = {}
    for key in sorted(cells):
        cell, klass = key.split("|")
        results[key] = {
            "cell_id": cell,
            "crop_class": klass,
            "lossless": cell_result(
                cells[key], configurations=LOSSLESS, seed=seed, resamples=resamples
            ),
            "lossy": cell_result(
                cells[key], configurations=ORDER, seed=seed, resamples=resamples
            ),
        }
    return {"cells": results, "gate": gate_wr(results)}


def gate_wr(results: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    wins: dict[str, list[str]] = {
        "edge": [],
        "cloud": [],
        "split_lossless": [],
        "split_lossy": [],
    }
    for key, result in results.items():
        lossless, lossy = result["lossless"], result["lossy"]
        if lossless.get("outright"):
            option = lossless["winner_option"]
            wins["split_lossless" if option == "split" else option].append(key)
        if (
            lossy.get("outright")
            and lossy["winner_option"] == "split"
            and not SPEC_BY_ID[ConfigurationId(lossy["winner"])].lossless
        ):
            wins["split_lossy"].append(key)
    split = wins["split_lossless"] + wins["split_lossy"]
    return {
        "outright_wins": wins,
        "edge": bool(wins["edge"]),
        "cloud": bool(wins["cloud"]),
        "split": bool(split),
        "pass": bool(wins["edge"] and wins["cloud"] and split),
        "target_lossless_and_lossy_split": bool(
            wins["split_lossless"] and wins["split_lossy"]
        ),
        "adjustment_order": [
            "rate up to the highest verified rate (at most 1 Gb/s)",
            "C3 up to the top of its band (6.0x)",
            "long task in place of short",
        ],
    }

"""G5 analysis on G2 v3 (amendment A9): the live r3 adaptive policy on traces.

Every measured request of a segment ran the five G2 v3 configurations and the
adaptive policy back to back (interleaved). Per request:

- the **oracle** is the fixed configuration with the lowest observed latency
  among that request's five fixed attempts (hindsight);
- the adaptive policy's **regret** is its observed latency (sensing,
  prediction and selection included) minus the oracle's;
- the **label counterfactual** reruns the frozen selector offline with the
  true load labels and the same network probe and takes that choice's
  observed fixed latency: it separates sensing error from prediction error.

Gate G5r3 (A9): the adaptive policy is faster than the best static policy
(paired mean, cluster-bootstrap 95% CI upper bound below zero), its median
relative regret is at most 5%, it selects each option (edge, cloud, split) in
at least ``MIN_OPTION_CHOICES`` requests, every segment is valid and no
adaptive request failed.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import mean
from typing import Any

from adaptive_vlm.evaluation.cell_winners import option_of
from adaptive_vlm.prediction.r2.features import crop_count
from adaptive_vlm.prediction.r2.g5 import (
    RESAMPLES,
    SEED,
    _bootstrap,
    _counts,
    _group,
    _latency_summary,
    _rows,
    wire_bytes,
)
from adaptive_vlm.prediction.r3.g4 import decide
from adaptive_vlm.prediction.r3.models import Calibration
from adaptive_vlm.prediction.r3.units import CONFIGURATIONS, UnitInputs, crop_class
from adaptive_vlm.prediction.v1.calibration import percentile
from adaptive_vlm.scheduler.configuration import ALL_CONFIGURATIONS

__all__ = ["RESAMPLES", "SEED"]

MEDIAN_RELATIVE_REGRET_LIMIT = 5.0
MIN_OPTION_CHOICES = 20
OPTIONS = ("edge", "cloud", "split")
FIXED = {spec.placement: spec.id.value for spec in ALL_CONFIGURATIONS}
Features = Mapping[str, Mapping[str, Mapping[str, Any]]]  # task -> request -> f


def requests(campaign: Path) -> tuple[list[dict[str, Any]], dict[str, bool]]:
    """One record per measured adaptive request, and each segment's validity."""

    out = []
    valid: dict[str, bool] = {}
    for directory in sorted((campaign / "subblocks").iterdir()):
        plan = json.loads((directory / "plan.json").read_text())
        run = directory / "run"
        if not (run / "adaptive").exists():
            continue
        report = directory / "validation_report.json"
        valid[plan["subblock_id"]] = bool(
            report.exists() and json.loads(report.read_text())["valid"]
        )
        fixed: dict[str, dict[str, dict[str, Any]]] = {}
        for placement, configuration in FIXED.items():
            for row in _rows(run / placement / "requests.jsonl"):
                if not row["warmup"]:
                    fixed.setdefault(row["trial_id"], {})[configuration] = row
        for row in _rows(run / "adaptive" / "requests.jsonl"):
            if row["warmup"]:
                continue
            metrics = row.get("metrics") or {}
            attempts = fixed.get(row["trial_id"], {})
            out.append(
                {
                    "subblock_id": plan["subblock_id"],
                    "segment": plan["segment"],
                    "trace": str(plan["segment"]).rsplit("-s", 1)[0],
                    "cell_id": plan["cell_id"],
                    "condition_id": plan["condition"]["condition_id"],
                    "edge_load": plan["load_level"],
                    "cloud_load": plan["cloud_load"],
                    "task": plan["task"],
                    "repetition": plan["repetition"],
                    "trial_id": row["trial_id"],
                    "request_id": row["request_id"],
                    "interleave_position": row["interleave_position"],
                    "status": row["status"],
                    "latency_ms": row["observed_end_to_end_ms"]
                    if row["status"] == "ok"
                    else None,
                    "output_text": row.get("output_text"),
                    "selected": metrics.get("adaptive_selected_configuration_id"),
                    "sensed_edge_load": metrics.get("adaptive_sensed_edge_load"),
                    "sensed_cloud_load": metrics.get("adaptive_sensed_cloud_load"),
                    "cloud_state_source": metrics.get(
                        "adaptive_sensed_cloud_state_source"
                    ),
                    "edge_probe_ms": metrics.get("adaptive_sensed_edge_probe_ms"),
                    "overhead_ms": metrics.get("adaptive_overhead_ms"),
                    "sensing_ms": metrics.get("adaptive_sensed_sensing_ms"),
                    "selection_ms": metrics.get("adaptive_selection_ms"),
                    "uplink_bps": metrics.get("adaptive_sensed_uplink_bps"),
                    "rtt_ms": metrics.get("adaptive_sensed_rtt_ms"),
                    "fixed_ms": {
                        c: (
                            r["observed_end_to_end_ms"] if r["status"] == "ok" else None
                        )
                        for c, r in attempts.items()
                    },
                    "fixed_text": {
                        c: r.get("output_text") for c, r in attempts.items()
                    },
                    "fixed_bytes": {c: wire_bytes(r) for c, r in attempts.items()},
                    "adaptive_bytes": wire_bytes(row),
                    "load_state_label": f"{plan['load_level']}/{plan['cloud_load']}",
                }
            )
    return out, valid


def _option(configuration: str | None) -> str | None:
    return None if configuration is None else option_of(configuration)


def _comparisons(rows: Sequence[dict[str, Any]], best_static: str) -> dict[str, Any]:
    def paired(other: str) -> dict[str, float]:
        groups: dict[str, list[float]] = {}
        for r in rows:
            value = r["oracle_ms"] if other == "oracle" else r["fixed_ms"][other]
            groups.setdefault(r["request_id"], []).append(r["latency_ms"] - value)
        return _bootstrap(groups, mean)

    return {
        "n": len(rows),
        "adaptive_mean_ms": mean(r["latency_ms"] for r in rows),
        "best_static_mean_ms": mean(r["fixed_ms"][best_static] for r in rows),
        "oracle_mean_ms": mean(r["oracle_ms"] for r in rows),
        "minus_best_static_ms": paired(best_static),
        "minus_oracle_ms": paired("oracle"),
        "median_relative_regret_percent": percentile(
            [r["relative_regret_percent"] for r in rows], 0.5
        ),
        "top1_agreement_percent": 100.0
        * sum(r["selected"] == r["oracle"] for r in rows)
        / len(rows),
        "choices": dict(sorted(_counts(r["selected"] for r in rows).items())),
        "oracle_choices": dict(sorted(_counts(r["oracle"] for r in rows).items())),
    }


def analyse(
    records: Sequence[dict[str, Any]],
    *,
    segments_valid: Mapping[str, bool],
    calibration: Calibration,
    features: Features,
    best_static: str,
    sla_ms: float,
) -> dict[str, Any]:
    complete = [
        r
        for r in records
        if r["latency_ms"] is not None
        and set(r["fixed_ms"]) == set(CONFIGURATIONS)
        and all(v is not None for v in r["fixed_ms"].values())
    ]
    for r in complete:
        oracle = min(
            CONFIGURATIONS, key=lambda c: (r["fixed_ms"][c], CONFIGURATIONS.index(c))
        )
        r["oracle"] = oracle
        r["oracle_ms"] = r["fixed_ms"][oracle]
        r["regret_ms"] = r["latency_ms"] - r["oracle_ms"]
        r["relative_regret_percent"] = 100.0 * r["regret_ms"] / r["oracle_ms"]
        task = features[r["task"]][r["request_id"]]
        r["crop_class"] = crop_class(
            crop_count(int(task["image_width"]), int(task["image_height"]))
        )
        labelled = decide(
            calibration,
            UnitInputs(
                request_id=r["request_id"],
                cell_id=r["cell_id"],
                condition_id=r["condition_id"],
                task=r["task"],
                edge_load=r["edge_load"],
                cloud_load=r["cloud_load"],
                width=int(task["image_width"]),
                height=int(task["image_height"]),
                image_bytes=int(task["image_bytes"]),
                uplink_bps=float(r["uplink_bps"]),
                rtt_ms=float(r["rtt_ms"]),
            ),
        ).selected_configuration_id
        r["labelled_choice"] = labelled
        r["labelled_regret_ms"] = (
            r["fixed_ms"][labelled] - r["oracle_ms"] if labelled else None
        )
    by_request: dict[str, list[float]] = {}
    for r in complete:
        by_request.setdefault(r["request_id"], []).append(r["regret_ms"])
    differences = {}
    for configuration in CONFIGURATIONS:
        groups: dict[str, list[float]] = {}
        for r in complete:
            groups.setdefault(r["request_id"], []).append(
                r["latency_ms"] - r["fixed_ms"][configuration]
            )
        differences[configuration] = _bootstrap(groups, mean)
    vs_static = differences[best_static]
    relative = [r["relative_regret_percent"] for r in complete]
    overhead = [
        float(r["overhead_ms"]) for r in complete if r["overhead_ms"] is not None
    ]
    option_choices = {
        o: sum(_option(r["selected"]) == o for r in complete) for o in OPTIONS
    }
    ordered = sorted(
        complete, key=lambda r: (r["subblock_id"], r["interleave_position"])
    )
    switches = sum(
        a["selected"] != b["selected"]
        for a, b in itertools.pairwise(ordered)
        if a["subblock_id"] == b["subblock_id"]
    )
    text_match = sum(
        r["output_text"] == r["fixed_text"].get(r["selected"]) for r in complete
    )
    sources = _counts(r["cloud_state_source"] for r in complete)
    summary: dict[str, Any] = {
        "requests": len(records),
        "complete_requests": len(complete),
        "failed_adaptive_requests": sum(r["status"] != "ok" for r in records),
        "segments": len(segments_valid),
        "invalid_segments": sorted(s for s, ok in segments_valid.items() if not ok),
        "latency": {
            "adaptive": _latency_summary([r["latency_ms"] for r in complete], sla_ms),
            **{
                c: _latency_summary([r["fixed_ms"][c] for r in complete], sla_ms)
                for c in CONFIGURATIONS
            },
            "oracle": _latency_summary([r["oracle_ms"] for r in complete], sla_ms),
        },
        "adaptive_minus_fixed_ms": differences,
        "best_static": best_static,
        "regret": {
            "median_relative_percent": percentile(relative, 0.5),
            "p90_relative_percent": percentile(relative, 0.9),
            "mean_ms": _bootstrap(by_request, mean),
            "top1_agreement_percent": 100.0
            * sum(r["selected"] == r["oracle"] for r in complete)
            / len(complete),
        },
        "label_counterfactual": {
            "mean_regret_ms": mean(
                r["labelled_regret_ms"]
                for r in complete
                if r["labelled_regret_ms"] is not None
            ),
            "choice_matches_adaptive_percent": 100.0
            * sum(r["labelled_choice"] == r["selected"] for r in complete)
            / len(complete),
        },
        "sensing": {
            "edge_accuracy_percent": 100.0
            * sum(r["sensed_edge_load"] == r["edge_load"] for r in complete)
            / len(complete),
            "cloud_accuracy_percent": 100.0
            * sum(r["sensed_cloud_load"] == r["cloud_load"] for r in complete)
            / len(complete),
            "cloud_by_true_level": {
                level: dict(sorted(_counts(r["sensed_cloud_load"] for r in rs).items()))
                for level, rs in sorted(_group(complete, "cloud_load").items())
            },
            "edge_by_true_level": {
                level: dict(sorted(_counts(r["sensed_edge_load"] for r in rs).items()))
                for level, rs in sorted(_group(complete, "edge_load").items())
            },
            "cloud_state_sources": dict(sorted(sources.items())),
        },
        "overhead_ms": {
            "median": percentile(overhead, 0.5) if overhead else None,
            "p95": percentile(overhead, 0.95) if overhead else None,
        },
        "switches_within_segments": switches,
        "choices": dict(sorted(_counts(r["selected"] for r in complete).items())),
        "option_choices": option_choices,
        "oracle_choices": dict(sorted(_counts(r["oracle"] for r in complete).items())),
        "answer_equals_chosen_configuration": f"{text_match}/{len(complete)}",
        "bytes_per_request_mean": {
            **{c: mean(r["fixed_bytes"][c] for r in complete) for c in CONFIGURATIONS},
            "adaptive": mean(r["adaptive_bytes"] for r in complete),
        },
    }
    for name, key in (
        ("by_trace", "trace"),
        ("by_task", "task"),
        ("by_load_state", "load_state_label"),
        ("by_crop_class", "crop_class"),
        ("by_segment", "subblock_id"),
    ):
        summary[name] = {
            str(k): _comparisons(v, best_static)
            for k, v in sorted(_group(complete, key).items())
        }
    summary["gate"] = {
        "faster_than_best_static": vs_static["ci_high"] < 0,
        "median_relative_regret_ok": summary["regret"]["median_relative_percent"]
        <= MEDIAN_RELATIVE_REGRET_LIMIT,
        "selects_all_three_options": all(
            option_choices[o] >= MIN_OPTION_CHOICES for o in OPTIONS
        ),
        "all_segments_valid": bool(segments_valid) and all(segments_valid.values()),
        "no_failed_adaptive_requests": summary["failed_adaptive_requests"] == 0,
    }
    summary["gate"]["pass"] = all(summary["gate"].values())
    return summary

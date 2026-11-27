"""Metrics, ranking, the training review and the G3 gate for r3
(specification sections 6-8). Generic helpers come from r2, whose rules apply
where r3 does not replace them."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from statistics import mean
from typing import Any

from adaptive_vlm.prediction.r2.evaluation import (
    FOLDS,
    MEDIAN_APE_LIMIT,
    P90_APE_LIMIT,
    SEED,
    cluster_bootstrap,
    error_metrics,
    grouped_folds,
    ranking_summary,
)
from adaptive_vlm.prediction.r3.models import (
    MODELS,
    UNSUPPORTED,
    Calibration,
    predict,
)
from adaptive_vlm.prediction.r3.units import CONFIGURATIONS, LOSSLESS, Unit
from adaptive_vlm.prediction.v1.calibration import percentile

Record = dict[str, Any]
Fitter = Callable[[Iterable[Unit]], Calibration]
BREAKDOWN_FIELDS = ("condition_id", "load_state", "cloud_load", "task", "crop_class")


def predict_units(
    calibration: Calibration, units: Iterable[Unit], model: str | None = None
) -> list[Record]:
    """One record per unit: inputs key, configuration, prediction, observed."""

    name = model or calibration["model"]
    records = []
    for unit in units:
        prediction = predict(calibration, unit.inputs, unit.configuration)
        records.append(
            {
                "model": name,
                "request_id": unit.inputs.request_id,
                "cell_id": unit.inputs.cell_id,
                "condition_id": unit.inputs.condition_id,
                "task": unit.inputs.task,
                "load_state": f"{unit.inputs.edge_load}/{unit.inputs.cloud_load}",
                "cloud_load": unit.inputs.cloud_load,
                "crop_class": unit.inputs.crop_class,
                "configuration": unit.configuration,
                "prediction": prediction,
                "observed": unit.targets.get("e2e") if unit.successes else None,
                "successes": unit.successes,
                "attempts": unit.attempts,
            }
        )
    return records


def _choose(values: dict[str, float | None]) -> str | None:
    best: tuple[float, str] | None = None
    for configuration in CONFIGURATIONS:  # fixed order breaks exact ties
        value = values.get(configuration)
        if value is not None and (best is None or value < best[0]):
            best = (value, configuration)
    return None if best is None else best[1]


def ranking_units(
    records: Sequence[Record], configurations: Sequence[str] = CONFIGURATIONS
) -> list[Record]:
    """Per request-cell: the predicted and the observed fastest configuration."""

    grouped: dict[tuple[str, str], dict[str, Record]] = defaultdict(dict)
    for r in records:
        if r["configuration"] in configurations:
            grouped[(r["request_id"], r["cell_id"])][r["configuration"]] = r
    out = []
    for (request_id, cell_id), members in sorted(grouped.items()):
        predicted = _choose({c: m["prediction"]["total"] for c, m in members.items()})
        observed = _choose({c: m["observed"] for c, m in members.items()})
        regret = None
        if predicted is not None and observed is not None:
            chosen = members[predicted]["observed"]
            if chosen is not None:
                regret = chosen - members[observed]["observed"]
        out.append(
            {
                "request_id": request_id,
                "cell_id": cell_id,
                "predicted": predicted,
                "observed": observed,
                "agree": predicted is not None and predicted == observed,
                "regret_ms": regret,
            }
        )
    return out


def by_configuration(
    records: Sequence[Record], intervals: dict[str, float] | None = None
) -> dict[str, Any]:
    return {
        c: error_metrics(
            [r for r in records if r["configuration"] == c],
            None if intervals is None else intervals.get(c),
        )
        for c in CONFIGURATIONS
    }


def breakdown(records: Sequence[Record], field: str) -> dict[str, Any]:
    keys = sorted({str(r[field]) for r in records})
    return {
        k: by_configuration([r for r in records if str(r[field]) == k]) for k in keys
    }


def label_breakdown(records: Sequence[Record]) -> dict[str, Any]:
    keys = sorted({r["prediction"]["label"] for r in records})
    return {
        k: by_configuration([r for r in records if r["prediction"]["label"] == k])
        for k in keys
    }


# --------------------------------------------------------------------------
# Training review (section 6)


def out_of_fold(
    units: Sequence[Unit],
    fold_of: Callable[[Unit], Any],
    fitters: dict[str, Fitter],
) -> dict[str, list[Record]]:
    folds = sorted({fold_of(u) for u in units})
    records: dict[str, list[Record]] = {m: [] for m in MODELS}
    for fold in folds:
        train = [u for u in units if fold_of(u) != fold]
        held = [u for u in units if fold_of(u) == fold]
        for model in MODELS:
            records[model] += predict_units(fitters[model](train), held, model)
    return records


def _q95(records: Sequence[Record], configuration: str) -> float:
    return percentile(
        [
            100.0 * abs(r["prediction"]["total"] - r["observed"]) / r["observed"]
            for r in records
            if r["configuration"] == configuration
            and r["prediction"]["total"] is not None
            and r["observed"] is not None
        ],
        0.95,
    )


def training_review(
    units: Sequence[Unit],
    component: Calibration,
    fitters: dict[str, Fitter],
    pooling: dict[str, Any],
) -> dict[str, Any]:
    """``fitters`` are the section 4 fits as the candidate uses them (the
    component fit with the pilot cells bound in when pooling passed)."""

    folds = grouped_folds(u.inputs.request_id for u in units)
    cv = out_of_fold(units, lambda u: folds[u.inputs.request_id], fitters)
    loco = out_of_fold(units, lambda u: u.inputs.condition_id, fitters)
    intervals = {m: {c: _q95(cv[m], c) for c in CONFIGURATIONS} for m in MODELS}
    review: dict[str, Any] = {
        "folds": FOLDS,
        "seed": SEED,
        "pooling_check": pooling,
        "grouped_cv": {
            m: {
                "by_configuration": by_configuration(cv[m], intervals[m]),
                "ranking": ranking_summary(ranking_units(cv[m])),
                "ranking_lossless": ranking_summary(ranking_units(cv[m], LOSSLESS)),
                "breakdowns": {
                    f: breakdown(cv[m], f) for f in ("cloud_load", "task", "crop_class")
                },
            }
            for m in MODELS
        },
        "leave_one_condition_out": {
            m: {
                "by_configuration": by_configuration(loco[m]),
                "ranking": ranking_summary(ranking_units(loco[m])),
                "by_condition": breakdown(loco[m], "condition_id"),
            }
            for m in MODELS
        },
        "intervals_q95_ape": intervals,
        "component_signs": {
            "window_kib": component["window_kib"],
            "network_scales": component["network"],
            "clamped": component["clamped"],
        },
    }
    worst = max(
        review["grouped_cv"]["r3_component"]["by_configuration"][c]["p90_ape"]
        for c in CONFIGURATIONS
    )
    review["candidate"] = "r3_additive" if worst > P90_APE_LIMIT else "r3_component"
    review["candidate_rule"] = (
        "r3_component unless its grouped-CV P90 APE exceeds 30% for a "
        "configuration (specification section 6)"
    )
    return review


# --------------------------------------------------------------------------
# Validation scoring and the G3 gate (sections 7-8)


def score_model(
    records: Sequence[Record], constant: Sequence[Record], intervals: dict[str, float]
) -> dict[str, Any]:
    configurations = by_configuration(records, intervals)
    ranking = ranking_units(records)
    baseline = ranking_units(constant)
    agreement = ranking_summary(ranking)
    baseline_agreement = ranking_summary(baseline)
    unsafe = sum(
        1
        for r in records
        if r["prediction"]["label"] != UNSUPPORTED and r["successes"] < r["attempts"]
    )
    by_request: dict[str, list[float]] = defaultdict(list)
    base = {(u["request_id"], u["cell_id"]): u for u in baseline}
    for u in ranking:
        other = base[(u["request_id"], u["cell_id"])]
        by_request[u["request_id"]].append(float(u["agree"]) - float(other["agree"]))
    regrets: dict[str, list[float]] = defaultdict(list)
    for u in ranking:
        if u["regret_ms"] is not None:
            regrets[u["request_id"]].append(u["regret_ms"])
    numeric = {
        c: (
            m.get("median_ape") is not None
            and m["median_ape"] <= MEDIAN_APE_LIMIT
            and m["p90_ape"] <= P90_APE_LIMIT
        )
        for c, m in configurations.items()
    }
    coverage = all(m["valid"] == m["units"] for m in configurations.values())
    ranks = agreement["agreement"] >= baseline_agreement["agreement"]
    return {
        "by_configuration": configurations,
        "ranking": agreement,
        "ranking_lossless": ranking_summary(ranking_units(records, LOSSLESS)),
        "constant_median_ranking": baseline_agreement,
        "agreement_minus_constant": cluster_bootstrap(by_request, lambda v: sum(v)),
        "mean_regret_ms": cluster_bootstrap(regrets, mean) if regrets else None,
        "unsafe_feasibility_choices": unsafe,
        "gate": {
            "numeric": numeric,
            "numeric_pass": all(numeric.values()),
            "coverage_pass": coverage,
            "ranking_pass": ranks,
            "safety_pass": unsafe == 0,
            "pass": all(numeric.values()) and coverage and ranks and unsafe == 0,
        },
    }


def decide(candidate: str, scores: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Section 8: the candidate if it passes, else the additive fallback."""

    order = [candidate] + (["r3_additive"] if candidate != "r3_additive" else [])
    selected = next((m for m in order if scores[m]["gate"]["pass"]), None)
    return {
        "candidate": candidate,
        "considered": order,
        "selected": selected,
        "g3": "passed" if selected else "failed",
        "rule": (
            "select the candidate if it passes; otherwise r3_additive if it "
            "passes; otherwise G3 fails (constant_median is never selected)"
        ),
    }

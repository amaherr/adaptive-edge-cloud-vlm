"""G4 on G2 v3: the frozen r3 selector against the measured oracle.

docs/predictor-v2/g4-r3-specification.md fixes every rule here. The selector
is ``scheduler.selector.select`` over the five G2 v3 configurations (or the
four lossless ones), fed with frozen ``r3_component`` predictions; no measured
outcome enters a decision. The measured oracles (lossy: all five; lossless:
four) are used only afterwards. The same pass scores the protocol's scenario
criteria SC1-SC3 on the evaluation cells; they are reported, not gated.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from statistics import mean, median
from typing import Any

from adaptive_vlm.evaluation.cell_winners import evaluate_cells, option_of
from adaptive_vlm.prediction.r2.g4 import (
    RESAMPLES,
    SEED,
    _bootstrap,
    _counts,
    _p50,
)
from adaptive_vlm.prediction.r3.models import Calibration, predict
from adaptive_vlm.prediction.r3.units import (
    BF16,
    BF16_ZSTD,
    CLOUD,
    CONFIGURATIONS,
    EDGE,
    INT8,
    LOSSLESS,
    Unit,
    UnitInputs,
    build_units,
)
from adaptive_vlm.prediction.v1.calibration import percentile
from adaptive_vlm.prediction.v1.predictor import Prediction
from adaptive_vlm.scheduler.configuration import (
    ALL_CONFIGURATIONS,
    LOSSLESS_CONFIGURATIONS,
    CapabilityStatus,
    ConfigurationSpec,
)
from adaptive_vlm.scheduler.selector import (
    CandidateSnapshot,
    SelectionDecision,
    predicted_oracle,
    select,
)

__all__ = ["RESAMPLES", "SEED"]

MEDIAN_RELATIVE_REGRET_LIMIT = 5.0
MIN_COMPLETE_BLOCKS = 10
SC_MIN_OUTRIGHT = 2
SC3_MIN_SHARE = 0.60
STATIC = {
    "always_edge": EDGE,
    "always_cloud": CLOUD,
    "always_bf16": BF16,
    "always_bf16_zstd": BF16_ZSTD,
    "always_int8": INT8,
}
if tuple(s.id.value for s in ALL_CONFIGURATIONS) != CONFIGURATIONS:
    raise RuntimeError("selector and r3 configuration orders differ")


# --------------------------------------------------------------------------
# Evaluation rows and units straight from profiles


def profile_rows(
    *, campaign: Path, profiles: Path, split: str
) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    """(sub-block plan, measured profile row) for every sub-block of a split."""

    for directory in sorted((campaign / "subblocks").iterdir()):
        plan = json.loads((directory / "plan.json").read_text())
        if plan["condition"]["split"] != split:
            continue
        path = profiles / plan["subblock_id"] / "profile" / "profile.jsonl"
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["warmup"]:
                continue
            if (
                row["edge_load_level"] != plan["load_level"]
                or row["cloud_load_level"] != plan["cloud_load"]
                or row["network_state"]["bucket_id"]
                != plan["condition"]["condition_id"]
            ):
                raise ValueError(f"profile row differs from {plan['subblock_id']}")
            yield plan, row


def profile_units(
    rows: Iterable[tuple[dict[str, Any], dict[str, Any]]], feature_dir: Path
) -> list[Unit]:
    """Request-cell units built like the r3 partitions."""

    features = {
        task: json.loads((feature_dir / f"task_features-{task}.json").read_text())[
            "tasks"
        ]
        for task in ("short", "long")
    }

    def pairs() -> Iterator[tuple[dict[str, Any], dict[str, Any] | None]]:
        for plan, row in rows:
            snapshot = {
                "request_id": row["request_id"],
                "cell_id": plan["cell_id"],
                "condition_id": plan["condition"]["condition_id"],
                "configuration_id": row["configuration_id"],
                "task_name": plan["task"],
                "edge_load_level": row["edge_load_level"],
                "cloud_load_level": row["cloud_load_level"],
                "task": features[plan["task"]][row["request_id"]],
                "network": {
                    "uplink_bps": row["network_state"]["uplink_bps"],
                    "rtt_ms": row["network_state"]["rtt_ms"],
                },
            }
            yield snapshot, row

    return build_units(pairs())


# --------------------------------------------------------------------------
# Selection with the existing selector


def candidate_prediction(
    calibration: Calibration, inputs: UnitInputs, configuration: str
) -> Prediction:
    """An r3 prediction in the selector's Prediction shape."""

    result = predict(calibration, inputs, configuration)
    total = result["total"]
    return Prediction(
        configuration_id=configuration,
        valid=total is not None,
        reason=None if total is not None else "; ".join(result["reasons"]),
        coverage=result["label"],
        calibration_id=calibration["provenance"]["training_units_sha256"],
        estimated_output_tokens=None,
        output_estimate_source="per-group training medians (r3)",
        components_ms={
            k: float(result[k])
            for k in ("edge", "coding", "server", "network", "residual")
            if k in result
        },
        total_ms=total,
        lower_ms=None,
        upper_ms=None,
        request_payload_bytes=None,
        request_wire_bytes=None,
        response_wire_bytes=None,
        edge_memory_requirement_mib=None,
    )


def decide(
    calibration: Calibration,
    inputs: UnitInputs,
    configurations: tuple[ConfigurationSpec, ...] = ALL_CONFIGURATIONS,
) -> SelectionDecision:
    snapshots = tuple(
        CandidateSnapshot(
            configuration_id=spec.id,
            capability=CapabilityStatus(spec.id, True),
            prediction=candidate_prediction(calibration, inputs, spec.id.value),
        )
        for spec in configurations
    )
    return select(snapshots, configurations=configurations)


# --------------------------------------------------------------------------
# Best static configuration (validation cells only)


def best_static(units: Iterable[Unit]) -> dict[str, Any]:
    """Lowest median request-cell latency; configuration order breaks ties."""

    values: dict[str, list[float]] = defaultdict(list)
    for unit in units:
        if unit.successes:
            values[unit.configuration].append(unit.targets["e2e"])
    medians = {c: median(values[c]) for c in CONFIGURATIONS}
    choice = min(CONFIGURATIONS, key=lambda c: (medians[c], CONFIGURATIONS.index(c)))
    return {
        "rule": "lowest median request-cell latency over the validation cells; "
        "configuration order breaks ties",
        "median_ms": medians,
        "units": {c: len(values[c]) for c in CONFIGURATIONS},
        "configuration": choice,
    }


# --------------------------------------------------------------------------
# Decisions against the measured oracles


def request_cells(units: Iterable[Unit]) -> dict[tuple[str, str], dict[str, Unit]]:
    cells: dict[tuple[str, str], dict[str, Unit]] = defaultdict(dict)
    for unit in units:
        cells[(unit.inputs.request_id, unit.inputs.cell_id)][unit.configuration] = unit
    return dict(cells)


def _regret(
    observed: Mapping[str, float | None],
    configuration: str | None,
    oracle: dict[str, Any],
) -> dict[str, Any] | None:
    latency = observed.get(configuration) if configuration else None
    if latency is None:
        return None
    return {
        "configuration": configuration,
        "latency_ms": latency,
        "regret_ms": latency - oracle["latency_ms"],
        "relative_regret_percent": 100.0
        * (latency - oracle["latency_ms"])
        / oracle["latency_ms"],
        "agree": configuration == oracle["configuration"],
    }


def evaluate_decisions(
    calibration: Calibration,
    units: Sequence[Unit],
    *,
    best_static_configuration: str,
) -> list[dict[str, Any]]:
    records = []
    policies = {**STATIC, "best_static": best_static_configuration}
    for (request_id, cell_id), members in sorted(request_cells(units).items()):
        inputs = next(iter(members.values())).inputs
        observed: dict[str, float | None] = {
            c: (u.targets["e2e"] if u.successes == u.attempts and u.successes else None)
            for c, u in members.items()
        }
        complete = set(members) == set(CONFIGURATIONS) and all(
            v is not None for v in observed.values()
        )
        record: dict[str, Any] = {
            "request_id": request_id,
            "cell_id": cell_id,
            "condition_id": inputs.condition_id,
            "task": inputs.task,
            "load_state": f"{inputs.edge_load}/{inputs.cloud_load}",
            "crop_class": inputs.crop_class,
            "complete": complete,
            "observed_ms": observed,
        }
        for name, configurations in (
            ("selector", ALL_CONFIGURATIONS),
            ("lossless", LOSSLESS_CONFIGURATIONS),
        ):
            decision = decide(calibration, inputs, configurations)
            record[name] = {
                "selected": decision.selected_configuration_id,
                "status": decision.status,
                "predicted_oracle": predicted_oracle(decision),
                "predicted_ms": {
                    c.configuration_id: (
                        c.prediction.total_ms if c.prediction else None
                    )
                    for c in decision.candidates
                },
                "coverage": {
                    c.configuration_id: (
                        c.prediction.coverage if c.prediction else None
                    )
                    for c in decision.candidates
                },
            }
        if complete:
            for name, pool in (
                ("oracle", CONFIGURATIONS),
                ("oracle_lossless", LOSSLESS),
            ):
                best = min(pool, key=lambda c: (observed[c], pool.index(c)))
                record[name] = {"configuration": best, "latency_ms": observed[best]}
            record["regret"] = {
                "selector": _regret(
                    observed, record["selector"]["selected"], record["oracle"]
                ),
                "lossless": _regret(
                    observed, record["lossless"]["selected"], record["oracle_lossless"]
                ),
                **{
                    name: _regret(observed, configuration, record["oracle"])
                    for name, configuration in policies.items()
                },
            }
        records.append(record)
    return records


def policy_summary(complete: list[dict[str, Any]], name: str) -> dict[str, Any]:
    rows = [r for r in complete if r["regret"][name] is not None]
    if not rows:
        return {"request_cells": 0}
    relative = [r["regret"][name]["relative_regret_percent"] for r in rows]
    absolute = [r["regret"][name]["regret_ms"] for r in rows]
    by_request: dict[str, list[float]] = defaultdict(list)
    rel_by_request: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by_request[r["request_id"]].append(r["regret"][name]["regret_ms"])
        rel_by_request[r["request_id"]].append(
            r["regret"][name]["relative_regret_percent"]
        )
    agree = sum(r["regret"][name]["agree"] for r in rows)
    return {
        "request_cells": len(rows),
        "top1_agreement": agree,
        "top1_agreement_percent": 100.0 * agree / len(rows),
        "median_relative_regret_percent": _p50(relative),
        "p90_relative_regret_percent": percentile(relative, 0.9),
        "mean_relative_regret_percent": mean(relative),
        "max_relative_regret_percent": max(relative),
        "mean_regret_ms": mean(absolute),
        "median_regret_ms": _p50(absolute),
        "max_regret_ms": max(absolute),
        "mean_latency_ms": mean(r["regret"][name]["latency_ms"] for r in rows),
        "mean_regret_ms_ci": _bootstrap(by_request, mean),
        "mean_relative_regret_percent_ci": _bootstrap(rel_by_request, mean),
        "choices": dict(
            sorted(_counts(r["regret"][name]["configuration"] for r in rows).items())
        ),
    }


def _by(
    complete: list[dict[str, Any]], key: Any, names: Sequence[str]
) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in complete:
        groups[key(r)].append(r)
    return {
        g: {n: policy_summary(rs, n) for n in names} for g, rs in sorted(groups.items())
    }


def summarise(
    records: list[dict[str, Any]],
    *,
    holdout_conditions: Sequence[str],
    fitted_conditions: Sequence[str],
) -> dict[str, Any]:
    complete = [r for r in records if r["complete"]]
    cells: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        cells[r["cell_id"]].append(r)
    complete_blocks = sorted(
        c for c, rs in cells.items() if all(r["complete"] for r in rs)
    )
    policies = ("selector", "lossless", *STATIC, "best_static")
    pair = ("selector", "lossless")
    summary: dict[str, Any] = {
        "request_cells": len(records),
        "complete_request_cells": len(complete),
        "blocks": len(cells),
        "complete_blocks": len(complete_blocks),
        "conditions": sorted({r["condition_id"] for r in records}),
        "oracle_choices": dict(
            sorted(_counts(r["oracle"]["configuration"] for r in complete).items())
        ),
        "oracle_lossless_choices": dict(
            sorted(
                _counts(r["oracle_lossless"]["configuration"] for r in complete).items()
            )
        ),
        "policies": {p: policy_summary(complete, p) for p in policies},
    }
    summary["selector_minus_policy_ms"] = {}
    for policy in policies[2:]:
        groups: dict[str, list[float]] = defaultdict(list)
        for r in complete:
            groups[r["request_id"]].append(
                r["regret"]["selector"]["latency_ms"]
                - r["regret"][policy]["latency_ms"]
            )
        summary["selector_minus_policy_ms"][policy] = _bootstrap(groups, mean)
    summary["by_load_state"] = _by(complete, lambda r: r["load_state"], pair)
    summary["by_crop_class"] = _by(complete, lambda r: r["crop_class"], pair)
    summary["by_load_state_and_crop_class"] = _by(
        complete, lambda r: f"{r['load_state']}|{r['crop_class']}", pair
    )
    summary["by_task"] = _by(complete, lambda r: r["task"], pair)
    summary["by_condition"] = _by(complete, lambda r: r["condition_id"], pair)
    summary["by_cell"] = {
        cell: {
            "oracle_choices": dict(
                sorted(
                    _counts(
                        r["oracle"]["configuration"] for r in rs if r["complete"]
                    ).items()
                )
            ),
            "selector_choices": dict(
                sorted(_counts(r["selector"]["selected"] for r in rs).items())
            ),
            "mean_regret_ms": mean(
                r["regret"]["selector"]["regret_ms"] for r in rs if r["complete"]
            ),
        }
        for cell, rs in sorted(cells.items())
    }
    no_feasible = sum(r["selector"]["selected"] is None for r in records)
    unsafe = sum(
        1
        for r in records
        for n in pair
        if r[n]["selected"] is not None
        and r["observed_ms"].get(r[n]["selected"]) is None
    )
    consistent = all(
        r[n]["selected"] == r[n]["predicted_oracle"] for r in records for n in pair
    )
    holdout = (
        bool(summary["conditions"])
        and set(summary["conditions"]) <= set(holdout_conditions)
        and not set(summary["conditions"]) & set(fitted_conditions)
    )
    per_state = {
        s: v["selector"]["median_relative_regret_percent"]
        for s, v in summary["by_load_state"].items()
    }
    summary["safety"] = {
        "no_feasible_decisions": no_feasible,
        "unsafe_selections": unsafe,
        "predicted_oracle_consistent": consistent,
        "extrapolated_selected_predictions": sum(
            r["selector"]["coverage"][r["selector"]["selected"]] != "interpolation"
            for r in records
            if r["selector"]["selected"]
        ),
    }
    summary["gate"] = {
        "median_relative_regret_by_load_state": per_state,
        "median_relative_regret_every_load_state_ok": bool(per_state)
        and all(v <= MEDIAN_RELATIVE_REGRET_LIMIT for v in per_state.values()),
        "complete_blocks_ok": len(complete_blocks) >= MIN_COMPLETE_BLOCKS,
        "network_holdout": holdout,
        "safety_ok": no_feasible == 0 and unsafe == 0,
        "predicted_oracle_consistent": consistent,
    }
    summary["gate"]["pass"] = all(
        v
        for k, v in summary["gate"].items()
        if k != "median_relative_regret_by_load_state"
    )
    return summary


# --------------------------------------------------------------------------
# Scenario criteria SC1-SC3 (protocol section 12.3)

SCENARIOS: dict[str, dict[str, Any]] = {
    "WC": {"option": "cloud", "oracle": "lossy"},
    "WE": {"option": "edge", "oracle": "lossy"},
    "WS1": {"option": "split", "oracle": "lossless"},
    "WS2": {"option": "split", "oracle": "lossy"},
}


def scenario_of(plan: Mapping[str, Any]) -> list[str]:
    """The kept section 5 scenarios a sub-block's cell belongs to (W1 record)."""

    rate = float(plan["condition"]["rate_mbps"])
    rtt = float(plan["condition"]["added_rtt_ms"])
    edge, cloud, task = plan["load_level"], plan["cloud_load"], plan["task"]
    found = []
    if cloud == "C0" and rate >= 15 and edge in ("L0", "L1"):
        found.append("WC")
    if (
        cloud in ("C2", "C3")
        and edge == "L0"
        and task == "short"
        and (rate <= 15 or rtt >= 100)
    ):
        found.append("WE")
    if task == "long" and edge == "L0" and cloud == "C3":
        if rate >= 500:
            found.append("WS1")
        if rate >= 100:
            found.append("WS2")
    return found


def scenario_criteria(
    rows: Sequence[tuple[dict[str, Any], dict[str, Any]]], crops: Mapping[str, int]
) -> dict[str, Any]:
    """SC1 and SC2 from the cell winners; SC3 from per-attempt oracle choices."""

    winners = evaluate_cells(
        ({**row, "cell_id": plan["cell_id"]} for plan, row in rows), crops
    )
    wins = winners["gate"]["outright_wins"]
    split_cells = sorted(set(wins["split_lossless"]) | set(wins["split_lossy"]))
    sc1 = {
        "edge": len(wins["edge"]),
        "cloud": len(wins["cloud"]),
        "split_distinct_cells": len(split_cells),
    }
    sc1["pass"] = all(v >= SC_MIN_OUTRIGHT for v in sc1.values())
    sc2 = {
        "split_lossless": len(wins["split_lossless"]),
        "split_lossy": len(wins["split_lossy"]),
    }
    sc2["pass"] = sc2["split_lossless"] >= 1 and sc2["split_lossy"] >= 1

    attempts: dict[str, dict[tuple[str, str, int], dict[str, float]]] = {
        s: defaultdict(dict) for s in SCENARIOS
    }
    cells: dict[str, set[str]] = defaultdict(set)
    for plan, row in rows:
        for scenario in scenario_of(plan):
            cells[scenario].add(plan["cell_id"])
            key = (plan["cell_id"], row["request_id"], int(row["repetition"]))
            if row.get("status") == "ok":
                attempts[scenario][key][row["configuration_id"]] = float(
                    row["observed_end_to_end_ms"]
                )
    sc3: dict[str, Any] = {}
    for scenario, rule in SCENARIOS.items():
        pool = LOSSLESS if rule["oracle"] == "lossless" else CONFIGURATIONS
        pairs = [v for v in attempts[scenario].values() if set(pool) <= set(v)]
        if not pairs:
            sc3[scenario] = {"applicable": False, "cells": sorted(cells[scenario])}
            continue
        choices = [min(pool, key=lambda c, v=v: (v[c], pool.index(c))) for v in pairs]
        hits = sum(option_of(c) == rule["option"] for c in choices)
        sc3[scenario] = {
            "applicable": True,
            "option": rule["option"],
            "oracle": rule["oracle"],
            "cells": sorted(cells[scenario]),
            "pairs": len(pairs),
            "option_share": hits / len(pairs),
            "choices": dict(sorted(_counts(choices).items())),
            "pass": hits / len(pairs) >= SC3_MIN_SHARE,
        }
    applicable = [v for v in sc3.values() if v["applicable"]]
    return {
        "cells": winners["cells"],
        "SC1": sc1,
        "SC2": sc2,
        "SC3": {
            "scenarios": sc3,
            "pass": bool(applicable) and all(v["pass"] for v in applicable),
        },
    }

"""G2 v3 scenario design: win-region simulator, pilot backtest and scenario margins.

Steps (``all`` runs them in order into one record folder):

  extract   pilot inputs: the frozen r2 component calibration, r2 validation
            P90 errors, evaluation-cell oracle, request features, measured
            decode slowdown under C2 (from the pilot's training profiles) and
            the unshaped base RTT; every source is hashed
  backtest  predict the pilot's 22 evaluation cells (cold connections, pilot
            configurations) and compare with their measured winners (gate W1)
  design    predict every candidate cell of the G2 v3 grid (warm connections,
            G2 v3 configurations), apply the margin rule, and evaluate the
            declared scenarios and the N predictions (G2 v3 protocol 5-6, 10)

The model and its assumptions are in ``adaptive_vlm.evaluation.win_region``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from statistics import median
from typing import Any

from adaptive_vlm.evaluation.win_region import (
    CLOUD,
    EDGE,
    INT8,
    PILOT_CONFIGURATIONS,
    SPLIT_BASES,
    SYNC,
    CellPrediction,
    LoadModel,
    Request,
    Scenario,
    Simulator,
    g2v3_configurations,
    margin_threshold_ms,
    predict_cell,
    solve_c3_multiple,
)

ROOT = Path(__file__).resolve().parents[2]
PILOT_COMMIT = "58d9674"
CALIBRATION = "configs/g5/calibration_r2_component.json"
SHORT_FEATURES = "configs/g5/task_features-short.json"
SHORT_SPLIT = "configs/evaluation/vqa_split_v2.json"
LONG_SPLIT = "configs/evaluation/vqa_split_v2_long.json"
PILOT_FILES = {
    "validation_report": (
        "results/aws-campaign-20261119/predictor_r2/validation/validation_report.json"
    ),
    "evaluation_oracle": "results/aws-campaign-20261119/g4/oracle_cells.json",
    "long_features": (
        "results/aws-campaign-20261119/derived/task_features/task_features-long.json"
    ),
}
DEFAULT_PROFILES = ROOT / "artifacts/g2v2plus-aws-campaign-derived/profiles"
DEFAULT_BASELINE = (
    ROOT / "artifacts/aws-s3-mirror/cloud-v1/edge/ebs-final/g2v2plus/campaign"
    "/network_baseline.json"
)
DEFAULT_OUTPUT = ROOT / "results/g2v3-scenario-design-20261124"

# G2 v3 protocol section 4.2.
CONDITIONS = {
    **{
        f"T{i:02d}": c
        for i, c in enumerate(
            [
                *((5, 20), (15, 20), (25, 20), (45, 20), (80, 20), (150, 20)),
                *((300, 20), (100, 5), (200, 5), (500, 5), (1000, 5)),
                *((45, 100), (100, 100), (25, 150)),
            ],
            1,
        )
    },
    **{
        f"V{i:02d}": c
        for i, c in enumerate(
            [(10, 20), (60, 20), (120, 5), (400, 5), (80, 100), (50, 150)], 1
        )
    },
    **{
        f"E{i:02d}": c
        for i, c in enumerate(
            [(20, 20), (35, 20), (175, 5), (750, 5), (150, 100), (100, 150)], 1
        )
    },
}
SPLIT_OF = {"T": "training", "V": "validation", "E": "evaluation"}
# G2 v3 protocol section 7.1. L1/Q is not predicted: the pilot has no tenant
# load data.
BLOCKS = (
    ("short", ("L0/C0", "L0/C2", "L1/C0", "L1/C2"), tuple(CONDITIONS)),
    (
        "short",
        ("L0/C3", "L1/C3"),
        ("T02", "T04", "T06", "T09", "T10", "T11", "V03", "V04", "E03", "E04"),
    ),
    (
        "long",
        ("L0/C0", "L0/C2", "L0/C3"),
        ("T04", "T06", "T10", "T11", "V03", "V04", "E03", "E04"),
    ),
)
CROP_CLASSES = ("2-crop", "multi-crop")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_show(path: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{PILOT_COMMIT}:{path}"],
        check=True,
        capture_output=True,
    ).stdout


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n", newline="\n")


# --------------------------------------------------------------------------
# extract


def _requests(
    features: dict[str, Any], split: dict[str, Any], suffix: str = ""
) -> list[dict[str, Any]]:
    rows = []
    for name in ("training", "validation", "evaluation"):
        for rid in split[f"{name}_request_ids"]:
            task = features["tasks"][rid]
            rows.append(
                {
                    "request_id": rid,
                    "split": name,
                    "width": int(task["image_width"]),
                    "height": int(task["image_height"]),
                    "image_bytes": int(task["image_bytes"]),
                }
            )
    assert all(r["request_id"].endswith(suffix) for r in rows)
    return sorted(rows, key=lambda r: r["request_id"])


def _decode(profiles: Path) -> dict[str, Any]:
    """Per-token cloud decode time by configuration, task and cloud load."""

    per_token: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    tokens: dict[str, list[float]] = defaultdict(list)
    for path in sorted(profiles.glob("*/profile/profile.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("warmup") or row.get("status") != "ok":
                continue
            configuration = row["configuration_id"]
            if configuration == EDGE:
                continue
            task = "long" if "long" in row["task_bucket"] else "short"
            fields = row["fields"]
            count, decode = fields.get("actual_output_tokens"), fields.get("decode_ms")
            if not count or decode is None:
                continue
            per_token[(configuration, task, row["cloud_load_level"])].append(
                decode / count
            )
            tokens[task].append(float(count))
    medians = {
        f"{c}|{t}|{load}": median(v) for (c, t, load), v in sorted(per_token.items())
    }
    slowdown = {
        c: medians[f"{c}|short|C2"] - medians[f"{c}|short|C0"]
        for c in (CLOUD, *SPLIT_BASES)
    }
    return {
        "per_token_ms": medians,
        "rows": {k: len(v) for k, v in tokens.items()},
        "slowdown_ms_per_token_at_c2": slowdown,
        "median_tokens": {k: median(v) for k, v in sorted(tokens.items())},
    }


def _cells(oracle: dict[str, Any]) -> list[dict[str, Any]]:
    cells = []
    for cell in oracle["cells"]:
        cells.append(
            {
                "cell_id": cell["cell_id"],
                "condition_id": cell["condition_id"],
                "rate_mbps": cell["rate_mbps"],
                "added_rtt_ms": cell["added_rtt_ms"],
                "edge_load": cell["load_level"],
                "cloud_load": "C2" if "-C2" in cell["cell_id"] else "C0",
                "task": cell["task"],
                "winner": cell["winner"],
                "winner_lossless": cell["winner_lossless"],
                "runner_up": cell["runner_up"],
                "tie": cell["tie"],
                "tie_lossless": cell["tie_lossless"],
                "medians_ms": {
                    c: p["median_ms"] for c, p in sorted(cell["placements"].items())
                },
            }
        )
    return cells


def extract(profiles: Path, baseline: Path) -> dict[str, Any]:
    pilot = {name: git_show(path) for name, path in PILOT_FILES.items()}
    local = {
        name: (ROOT / path).read_bytes()
        for name, path in (
            ("calibration", CALIBRATION),
            ("short_features", SHORT_FEATURES),
            ("short_split", SHORT_SPLIT),
            ("long_split", LONG_SPLIT),
        )
    }
    index = profiles / "profiles_index.json"
    validation = json.loads(pilot["validation_report"])
    by_configuration = validation["scores"]["r2_component"]["by_configuration"]
    return {
        "schema_version": 1,
        "pilot_commit": PILOT_COMMIT,
        "sources": {
            **{
                name: {
                    "path": f"{PILOT_COMMIT}:{PILOT_FILES[name]}",
                    "sha256": sha256_bytes(data),
                }
                for name, data in pilot.items()
            },
            **{
                name: {"path": path, "sha256": sha256_bytes(local[name])}
                for name, path in (
                    ("calibration", CALIBRATION),
                    ("short_features", SHORT_FEATURES),
                    ("short_split", SHORT_SPLIT),
                    ("long_split", LONG_SPLIT),
                )
            },
            "training_profiles": {
                "path": "pilot derived profiles (artifacts/, not committed)",
                "profiles_index_sha256": sha256_bytes(index.read_bytes()),
            },
            "network_baseline": {
                "path": "pilot campaign network_baseline.json (artifacts/)",
                "sha256": sha256_bytes(baseline.read_bytes()),
            },
        },
        "calibration_path": CALIBRATION,
        "p90_ape_percent": {
            c: v["p90_ape"] for c, v in sorted(by_configuration.items())
        },
        "p90_ape_percent_by_task": {
            task: {c: v["p90_ape"] for c, v in sorted(values.items())}
            for task, values in sorted(
                validation["breakdowns"]["r2_component"]["task"].items()
            )
        },
        "decode": _decode(profiles),
        "base_rtt_ms": json.loads(baseline.read_text())["echo_median_rtt_ms"],
        "requests": {
            "short": _requests(
                json.loads(local["short_features"]), json.loads(local["short_split"])
            ),
            "long": _requests(
                json.loads(pilot["long_features"]),
                json.loads(local["long_split"]),
                "-long",
            ),
        },
        "evaluation_cells": _cells(json.loads(pilot["evaluation_oracle"])),
    }


# --------------------------------------------------------------------------
# shared


def load_simulator(inputs: dict[str, Any], c3_multiple: float = 2.0) -> Simulator:
    data = (ROOT / inputs["calibration_path"]).read_bytes()
    if sha256_bytes(data) != inputs["sources"]["calibration"]["sha256"]:
        raise ValueError("calibration changed since extraction")
    decode = inputs["decode"]
    return Simulator(
        json.loads(data),
        LoadModel(
            decode_slowdown_ms=decode["slowdown_ms_per_token_at_c2"],
            short_tokens=decode["median_tokens"]["short"],
            long_tokens=decode["median_tokens"]["long"],
            c3_multiple=c3_multiple,
        ),
    )


def requests_of(rows: Iterable[dict[str, Any]], **where: str) -> list[Request]:
    return [
        Request(r["request_id"], r["width"], r["height"], r["image_bytes"])
        for r in rows
        if all(r[k] == v for k, v in where.items())
    ]


# --------------------------------------------------------------------------
# backtest


def backtest(inputs: dict[str, Any]) -> dict[str, Any]:
    simulator = load_simulator(inputs)
    cells = []
    for cell in inputs["evaluation_cells"]:
        scenario = Scenario(
            cell["condition_id"],
            cell["rate_mbps"],
            cell["added_rtt_ms"],
            cell["edge_load"],
            cell["cloud_load"],
            cell["task"],
            warm=False,
            base_rtt_ms=inputs["base_rtt_ms"],
        )
        members = requests_of(inputs["requests"][cell["task"]], split="evaluation")
        prediction = predict_cell(simulator, scenario, members, PILOT_CONFIGURATIONS)
        result = {}
        for name, lossless, measured, tie in (
            ("all", False, cell["winner"], cell["tie"]),
            ("lossless", True, cell["winner_lossless"], cell["tie_lossless"]),
        ):
            outcome = prediction.outcome(lossless_only=lossless)
            result[name] = {
                "predicted": outcome["winner"],
                "measured": measured,
                "match": outcome["winner"] == measured,
                "measured_tie": tie,
            }
        errors = {
            c: 100 * (prediction.medians[c] - m) / m
            for c, m in cell["medians_ms"].items()
        }
        cells.append(
            {
                "cell_id": cell["cell_id"],
                "requests": prediction.requests,
                "predicted_medians_ms": prediction.medians,
                "measured_medians_ms": cell["medians_ms"],
                "median_error_percent": errors,
                **result,
            }
        )
    matched = sum(c["all"]["match"] for c in cells)
    matched_lossless = sum(c["lossless"]["match"] for c in cells)
    return {
        "cells": cells,
        "matched": matched,
        "matched_lossless": matched_lossless,
        "total": len(cells),
        "reproduced_percent": 100 * matched / len(cells),
        "reproduced_percent_lossless": 100 * matched_lossless / len(cells),
        "gate_w1_backtest_pass": matched >= 0.95 * len(cells)
        and matched_lossless >= 0.95 * len(cells),
        "max_abs_median_error_percent": max(
            abs(v) for c in cells for v in c["median_error_percent"].values()
        ),
    }


# --------------------------------------------------------------------------
# design


def _declared() -> dict[str, dict[str, Any]]:
    def cell(**fixed: Any) -> dict[str, Any]:
        return fixed

    return {
        "WC": cell(option="cloud", lossless=False, description="C0, rate >= 15 Mb/s"),
        "WE": cell(
            option="edge",
            lossless=False,
            description="C2 or C3, L0, short, rate <= 15 Mb/s or RTT >= 100 ms",
        ),
        "WS1": cell(
            option="split", lossless=True, description="long, L0/C3, rate >= 500 Mb/s"
        ),
        "WS2": cell(
            option="split", lossless=False, description="long, L0/C3, rate >= 100 Mb/s"
        ),
        "WS3": cell(
            option="split",
            lossless=False,
            description="long, 2-crop, L0/C2, rate >= 100 Mb/s",
        ),
        "WS4": cell(
            option="split",
            lossless=False,
            description="short, 2-crop, L1/C2, rate >= 80 Mb/s",
        ),
        "WS5": cell(
            option="split",
            lossless=True,
            description="short, 2-crop, L1/C2, rate >= 500 Mb/s",
        ),
    }


MEMBERSHIP: dict[str, Callable[[dict[str, Any]], bool]] = {
    "WC": lambda c: c["cloud_load"] == "C0" and c["rate_mbps"] >= 15,
    "WE": lambda c: (
        c["cloud_load"] in ("C2", "C3")
        and c["edge_load"] == "L0"
        and c["task"] == "short"
        and (c["rate_mbps"] <= 15 or c["added_rtt_ms"] >= 100)
    ),
    "WS1": lambda c: (
        c["task"] == "long" and c["load_state"] == "L0/C3" and c["rate_mbps"] >= 500
    ),
    "WS2": lambda c: (
        c["task"] == "long" and c["load_state"] == "L0/C3" and c["rate_mbps"] >= 100
    ),
    "WS3": lambda c: (
        c["task"] == "long"
        and c["crop_class"] == "2-crop"
        and c["load_state"] == "L0/C2"
        and c["rate_mbps"] >= 100
    ),
    "WS4": lambda c: (
        c["task"] == "short"
        and c["crop_class"] == "2-crop"
        and c["load_state"] == "L1/C2"
        and c["rate_mbps"] >= 80
    ),
    "WS5": lambda c: (
        c["task"] == "short"
        and c["crop_class"] == "2-crop"
        and c["load_state"] == "L1/C2"
        and c["rate_mbps"] >= 500
    ),
}


COMPACT = "distributed/projected/compact150"
# Configuration sets a scenario is judged on: the lossless ones; those that
# exist today (int8 passed the pilot's quality rule); and with the
# hypothetical compact codec, which the lossy codec screen must still admit under Q1.
ORACLES = {
    "lossless": {"lossless_only": True, "allowed": None},
    "int8": {"lossless_only": False, "allowed": {EDGE, CLOUD, SYNC, INT8}},
    "compact": {"lossless_only": False, "allowed": None},
}
SCENARIO_ORACLE = {
    "WC": "int8",
    "WE": "int8",
    "WS1": "lossless",
    "WS2": "int8",
    "WS3": "int8",
    "WS4": "compact",
    "WS5": "lossless",
}


def _row(
    prediction: CellPrediction,
    oracle: str,
    p90: dict[str, float],
    p90_task: dict[str, float],
) -> dict[str, Any]:
    s = prediction.scenario
    outcome = prediction.outcome(**ORACLES[oracle])  # type: ignore[arg-type]
    threshold = margin_threshold_ms(outcome, p90)
    threshold_task = margin_threshold_ms(outcome, p90_task)
    return {
        "cell_id": f"{s.condition_id}-{s.edge_load}-{s.cloud_load}-{s.task}-"
        f"{prediction.crop_class}",
        "condition_id": s.condition_id,
        "split": SPLIT_OF[s.condition_id[0]],
        "rate_mbps": s.rate_mbps,
        "added_rtt_ms": s.added_rtt_ms,
        "edge_load": s.edge_load,
        "cloud_load": s.cloud_load,
        "load_state": s.load_state,
        "task": s.task,
        "crop_class": prediction.crop_class,
        "requests": prediction.requests,
        "oracle": oracle,
        **outcome,
        "threshold_ms": threshold,
        "qualifies": outcome["margin_ms"] >= threshold,
        "threshold_task_p90_ms": threshold_task,
        "qualifies_task_p90": outcome["margin_ms"] >= threshold_task,
        **{f"median_ms:{c}": v for c, v in prediction.medians.items()},
    }


def design(
    inputs: dict[str, Any], c3_ratio: float
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    population = inputs["requests"]["short"]
    classes = {
        name: [r for r in requests_of(population) if r.crop_class == name]
        for name in CROP_CLASSES
    }
    reference_crops = int(median(r.crops for r in requests_of(population)))
    calibration = json.loads((ROOT / inputs["calibration_path"]).read_text())
    multiple = solve_c3_multiple(calibration, c3_ratio, reference_crops)
    simulator = load_simulator(inputs, c3_multiple=multiple)
    configurations = g2v3_configurations()
    p90 = dict(inputs["p90_ape_percent"])
    by_task = {t: dict(v) for t, v in inputs["p90_ape_percent_by_task"].items()}
    for c in configurations:
        p90.setdefault(c.id, p90[c.base])
        for values in by_task.values():
            values.setdefault(c.id, values[c.base])
    rows = []
    for task, states, conditions in BLOCKS:
        for state in states:
            edge_load, cloud_load = state.split("/")
            for condition in conditions:
                rate, rtt = CONDITIONS[condition]
                scenario = Scenario(
                    condition,
                    rate,
                    rtt,
                    edge_load,
                    cloud_load,
                    task,
                    warm=True,
                    base_rtt_ms=inputs["base_rtt_ms"],
                )
                for name, members in classes.items():
                    prediction = predict_cell(
                        simulator, scenario, members, configurations, name
                    )
                    for oracle in ORACLES:
                        rows.append(_row(prediction, oracle, p90, by_task[task]))
    declared = _declared()
    scenarios = {}
    for sid, spec in declared.items():
        oracle = SCENARIO_ORACLE[sid]
        members = [r for r in rows if r["oracle"] == oracle and MEMBERSHIP[sid](r)]
        wins = [r for r in members if r["winner_option"] == spec["option"]]
        qualifying = [r for r in wins if r["qualifies"]]
        scenarios[sid] = {
            **spec,
            "oracle": oracle,
            "cells": len(members),
            "predicted_wins": len(wins),
            "qualifying_cells": len(qualifying),
            "qualifying_cells_task_p90_sensitivity": sum(
                r["qualifies_task_p90"] for r in wins
            ),
            "qualifying_evaluation_cells": sum(
                r["split"] == "evaluation" for r in qualifying
            ),
            "kept": bool(qualifying),
            "margin_ms_range": (
                [min(r["margin_ms"] for r in wins), max(r["margin_ms"] for r in wins)]
                if wins
                else None
            ),
            "winners": dict(Counter(r["winner"] for r in members)),
            "qualifying": sorted(r["cell_id"] for r in qualifying),
        }
    per_option: dict[str, set[str]] = defaultdict(set)
    for sid, result in scenarios.items():
        per_option[declared[sid]["option"]].update(result["qualifying"])
    lossless_split = set(scenarios["WS1"]["qualifying"]) | set(
        scenarios["WS5"]["qualifying"]
    )
    lossy_split = set().union(
        *(set(scenarios[s]["qualifying"]) for s in ("WS2", "WS3", "WS4"))
    )
    all_rows = [r for r in rows if r["oracle"] == "int8"]
    summary = {
        "c3_target_ratio": c3_ratio,
        "c3_multiple": multiple,
        "c3_reference_crops": reference_crops,
        "configurations": [c.__dict__ for c in configurations],
        "population": {k: len(v) for k, v in classes.items()},
        "candidate_cells": len(all_rows),
        "predicted_winners_int8_oracle": dict(
            Counter(r["winner_option"] for r in all_rows)
        ),
        "scenarios": scenarios,
        "qualifying_cells_per_option": {
            k: len(v) for k, v in sorted(per_option.items())
        },
        "qualifying_split_cells": {
            "lossless": len(lossless_split),
            "lossy": len(lossy_split),
        },
        "gate_w1_scenarios_pass": all(
            len(per_option[o]) >= 2 for o in ("edge", "cloud", "split")
        ),
        "predicted_evaluation_wins": _evaluation_wins(rows, p90),
        "negative_predictions": _negatives(rows),
    }
    return rows, summary


def _evaluation_wins(
    rows: list[dict[str, Any]], p90: dict[str, float]
) -> dict[str, Any]:
    evaluation = [r for r in rows if r["split"] == "evaluation"]
    result: dict[str, Any] = {}
    for oracle in ORACLES:
        members = [r for r in evaluation if r["oracle"] == oracle]
        result[oracle] = {
            "cells": len(members),
            "wins": dict(Counter(r["winner_option"] for r in members)),
            "qualifying_wins": dict(
                Counter(r["winner_option"] for r in members if r["qualifies"])
            ),
        }
    return result


def _negatives(rows: list[dict[str, Any]]) -> dict[str, Any]:
    all_rows = [r for r in rows if r["oracle"] == "int8"]
    n1 = [
        r["cell_id"]
        for r in all_rows
        if r["crop_class"] == "multi-crop"
        and r["cloud_load"] == "C0"
        and r["winner_option"] == "split"
    ]
    n2 = [
        r["cell_id"]
        for r in all_rows
        if r["task"] == "long" and r["winner_option"] == "edge"
    ]
    n3_cells = [
        r for r in all_rows if r["task"] == "short" and r["load_state"] == "L0/C3"
    ]
    n3 = [r["cell_id"] for r in n3_cells if r["winner_option"] != "edge"]
    n4_cells = [
        r for r in all_rows if r["task"] == "short" and r["load_state"] == "L1/C3"
    ]
    n4 = [r["cell_id"] for r in n4_cells if r["margin_ms"] >= 100]
    return {
        "N1_split_wins_multi_crop_at_C0": {"holds": not n1, "exceptions": n1},
        "N2_edge_wins_long": {"holds": not n2, "exceptions": n2},
        "N3_edge_wins_short_L0_C3": {
            "holds": not n3,
            "cells": len(n3_cells),
            "exceptions": n3,
        },
        "N4_L1_C3_short_contested_under_100ms": {
            "holds": not n4,
            "cells": len(n4_cells),
            "exceptions": n4,
            "margins_ms": sorted(round(r["margin_ms"], 1) for r in n4_cells),
        },
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("extract", "backtest", "design", "all"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--profiles", type=Path, default=DEFAULT_PROFILES)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument(
        "--c3-ratio",
        type=float,
        default=5.5,
        help="C3 target: short cloud server time over C0 (protocol: 5.0-6.0)",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    inputs_path = args.output / "pilot_inputs.json"
    steps = ("extract", "backtest", "design") if args.step == "all" else (args.step,)
    for step in steps:
        if step == "extract":
            write_json(inputs_path, extract(args.profiles, args.baseline))
            print("pilot inputs written")
            continue
        inputs = json.loads(inputs_path.read_text())
        if step == "backtest":
            result = backtest(inputs)
            write_json(args.output / "backtest.json", result)
            print(
                json.dumps(
                    {k: result[k] for k in ("matched", "matched_lossless", "total")}
                )
            )
        else:
            rows, summary = design(inputs, args.c3_ratio)
            write_csv(args.output / "margins.csv", rows)
            write_json(args.output / "scenarios.json", summary)
            print(
                json.dumps(
                    {
                        "per_option": summary["qualifying_cells_per_option"],
                        "split": summary["qualifying_split_cells"],
                        "w1": summary["gate_w1_scenarios_pass"],
                    }
                )
            )


if __name__ == "__main__":
    main()

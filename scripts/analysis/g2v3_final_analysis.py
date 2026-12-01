"""The final analysis of the G2 v3 main campaign (protocol section 12).

Reads every valid sub-block of the campaign (all three splits; G4 has opened
them) and writes, into ``--output``:

- ``cells.json``: per cell (condition x load state x task) and crop class,
  per configuration, the median and p90 end-to-end latency with the cluster
  bootstrap 95% CI of the median (request IDs; seed 1707, 2,000 resamples;
  section 12.1), the request and response bytes and the cloud server time;
  and the winner, runner-up and paired margin in the lossless and lossy
  oracles (section 12.2, ``evaluation.cell_winners``);
- ``configurations.json``: bytes on the wire and cloud server time per
  configuration, by task, crop class and cloud load (section 12.5);
- ``predictions.json``: every N prediction (section 6) and every win
  scenario (section 5) against the measured cells;
- ``crossover.json``: each cell's position (rate, added RTT) and winners, the
  input to the crossover maps.

    .venv/bin/python scripts/analysis/g2v3_final_analysis.py \\
        --campaign artifacts/g2v3-main/campaign --output <dir>
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from statistics import median
from typing import Any

from adaptive_vlm.evaluation.cell_winners import evaluate_cells
from adaptive_vlm.prediction.v1.calibration import percentile

ROOT = Path(__file__).resolve().parents[2]
SELECTION = ROOT / "data/manifests/vqa_v2_g2v3/vqa_v2_g2v3.selection.json"
SEED = 1707
RESAMPLES = 2000
CONFIGURATIONS = (
    "edge/full",
    "cloud/raw_image",
    "distributed/projected/synchronous",
    "distributed/projected/bf16_zstd",
    "distributed/projected/int8",
)
BF16, ZSTD, INT8 = CONFIGURATIONS[2:]
N7_THRESHOLD_MBPS = 395.0  # amendment A1: the lossless-transport threshold

Row = dict[str, Any]


def crop_class(crops: int) -> str:
    return "two_crop" if crops == 2 else "multi_crop"


def attempts(campaign: Path, crops: Mapping[str, int]) -> Iterator[Row]:
    """Every measured attempt of every valid sub-block, with its cell's state."""

    for directory in sorted((campaign / "subblocks").iterdir()):
        report = json.loads((directory / "validation_report.json").read_text())
        if not report["valid"]:
            raise ValueError(f"invalid sub-block in the campaign: {directory.name}")
        plan = json.loads((directory / "plan.json").read_text())
        condition = plan["condition"]
        for journal in sorted((directory / "run").glob("*/requests.jsonl")):
            for line in journal.read_text().splitlines():
                row = json.loads(line)
                if row["warmup"]:
                    continue
                metrics = row.get("metrics") or {}
                base = str(row["request_id"]).removesuffix("-long")
                ok = row["status"] == "ok"
                yield {
                    "cell_id": plan["cell_id"],
                    "condition_id": condition["condition_id"],
                    "split": condition["split"],
                    "rate_mbps": float(condition["rate_mbps"]),
                    "added_rtt_ms": float(condition["added_rtt_ms"]),
                    "edge_load": plan["load_level"],
                    "cloud_load": plan["cloud_load"],
                    "task": plan["task"],
                    "crop_class": crop_class(crops[base]),
                    "request_id": row["request_id"],
                    "repetition": int(row["repetition"]),
                    "configuration_id": row["configuration_id"],
                    "status": row["status"],
                    "observed_end_to_end_ms": row["observed_end_to_end_ms"],
                    "wire_bytes": (
                        int(metrics.get("request_wire_bytes") or 0)
                        + int(metrics.get("response_wire_bytes") or 0)
                    )
                    if ok
                    else None,
                    "request_wire_bytes": metrics.get("request_wire_bytes")
                    if ok
                    else None,
                    "server_ms": metrics.get("server_total_ms") if ok else None,
                }


def _median_ci(groups: Mapping[str, Sequence[float]], key: str) -> list[float]:
    ids = sorted(groups)
    rng = random.Random(f"{SEED}:{key}")
    stats = sorted(
        median([v for rid in rng.choices(ids, k=len(ids)) for v in groups[rid]])
        for _ in range(RESAMPLES)
    )
    return [
        stats[int(0.025 * RESAMPLES)],
        stats[min(RESAMPLES - 1, int(0.975 * RESAMPLES))],
    ]


def _stat(values: Sequence[float]) -> dict[str, float] | None:
    values = [float(v) for v in values if v is not None]
    if not values:
        return None
    return {
        "n": len(values),
        "median": median(values),
        "mean": sum(values) / len(values),
    }


def cell_tables(rows: Sequence[Row], crops: Mapping[str, int]) -> dict[str, Any]:
    by_key: dict[tuple[str, str], list[Row]] = defaultdict(list)
    for r in rows:
        by_key[(r["cell_id"], r["crop_class"])].append(r)
    winners = evaluate_cells(rows, crops)["cells"]
    cells = {}
    for (cell, klass), members in sorted(by_key.items()):
        first = members[0]
        configurations = {}
        for configuration in CONFIGURATIONS:
            ok = [
                r
                for r in members
                if r["configuration_id"] == configuration and r["status"] == "ok"
            ]
            groups: dict[str, list[float]] = defaultdict(list)
            for r in ok:
                groups[r["request_id"]].append(float(r["observed_end_to_end_ms"]))
            latencies = [v for g in groups.values() for v in g]
            configurations[configuration] = {
                "attempts": sum(
                    r["configuration_id"] == configuration for r in members
                ),
                "ok": len(ok),
                "median_ms": median(latencies),
                "p90_ms": percentile(latencies, 0.9),
                "median_ci_ms": _median_ci(groups, f"{cell}|{klass}|{configuration}"),
                "wire_bytes": _stat([r["wire_bytes"] for r in ok]),
                "server_ms": _stat([r["server_ms"] for r in ok]),
            }
        key = f"{cell}|{klass}"
        cells[key] = {
            "cell_id": cell,
            "crop_class": klass,
            **{
                k: first[k]
                for k in (
                    "condition_id",
                    "split",
                    "rate_mbps",
                    "added_rtt_ms",
                    "edge_load",
                    "cloud_load",
                    "task",
                )
            },
            "configurations": configurations,
            "lossless": winners[key]["lossless"],
            "lossy": winners[key]["lossy"],
        }
    return cells


def configuration_tables(rows: Sequence[Row]) -> dict[str, Any]:
    """Bytes on the wire and cloud server time per configuration (s. 12.5)."""

    out: dict[str, Any] = {}
    for configuration in CONFIGURATIONS:
        ok = [
            r
            for r in rows
            if r["configuration_id"] == configuration and r["status"] == "ok"
        ]
        entry: dict[str, Any] = {"attempts": len(ok)}
        for name, key in (
            ("by_task_and_crop_class", lambda r: f"{r['task']}|{r['crop_class']}"),
            ("by_task_and_cloud_load", lambda r: f"{r['task']}|{r['cloud_load']}"),
        ):
            groups: dict[str, list[Row]] = defaultdict(list)
            for r in ok:
                groups[key(r)].append(r)
            entry[name] = {
                g: {
                    "wire_bytes": _stat([r["wire_bytes"] for r in rs]),
                    "server_ms": _stat([r["server_ms"] for r in rs]),
                }
                for g, rs in sorted(groups.items())
            }
        out[configuration] = entry
    return out


# --------------------------------------------------------------------------
# Section 6 (N) and section 5 (scenarios)


def _winner(cell: Mapping[str, Any], oracle: str = "lossy") -> str | None:
    return cell[oracle].get("winner_option")


def _outright(cell: Mapping[str, Any], oracle: str = "lossy") -> bool:
    return bool(cell[oracle].get("outright"))


def _cells(cells: Mapping[str, Any], **filters: Any) -> list[Mapping[str, Any]]:
    selected = []
    for cell in cells.values():
        ok = True
        for key, value in filters.items():
            if callable(value):
                ok = ok and bool(value(cell[key]))
            else:
                ok = ok and cell[key] == value
        if ok:
            selected.append(cell)
    return selected


def _names(cells: Iterable[Mapping[str, Any]]) -> list[str]:
    return sorted(f"{c['cell_id']}|{c['crop_class']}" for c in cells)


def n_predictions(cells: Mapping[str, Any], rows: Sequence[Row]) -> dict[str, Any]:
    out: dict[str, Any] = {}

    # N1: the split never wins a multi-crop cell at C0, at any link.
    c0_multi = _cells(cells, cloud_load="C0", crop_class="multi_crop")
    wrong = [c for c in c0_multi if _winner(c) == "split"]
    out["N1"] = {
        "prediction": "the split never wins a multi-crop cell at C0, at any link "
        "up to 1 Gb/s",
        "cells": len(c0_multi),
        "split_wins": _names(wrong),
        "holds": not wrong,
    }

    # N2: the edge never wins a long-task cell.
    long = _cells(cells, task="long")
    wrong = [c for c in long if _winner(c) == "edge"]
    out["N2"] = {
        "prediction": "the edge never wins a long-task cell",
        "cells": len(long),
        "edge_wins": _names(wrong),
        "holds": not wrong,
    }

    # N3: the edge wins every short-task L0/C3 cell.
    l0c3 = _cells(cells, task="short", edge_load="L0", cloud_load="C3")
    wrong = [c for c in l0c3 if _winner(c) != "edge"]
    out["N3"] = {
        "prediction": "the edge wins every short-task L0/C3 cell",
        "cells": len(l0c3),
        "edge_outright": sum(_winner(c) == "edge" and _outright(c) for c in l0c3),
        "not_edge": _names(wrong),
        "holds": not wrong,
    }

    # N4: L1/C3 short cells are contested (margins under 100 ms).
    l1c3 = _cells(cells, task="short", edge_load="L1", cloud_load="C3")
    wide = [c for c in l1c3 if abs(c["lossy"].get("margin_ms", 0.0)) >= 100.0]
    out["N4"] = {
        "prediction": "L1/C3 short-task cells are contested (margins under 100 ms)",
        "cells": len(l1c3),
        "margins_ms": {
            f"{c['cell_id']}|{c['crop_class']}": round(
                c["lossy"].get("margin_ms", 0.0), 1
            )
            for c in sorted(l1c3, key=lambda c: (c["cell_id"], c["crop_class"]))
        },
        "margin_100_ms_or_more": _names(wide),
        "holds": not wide,
    }

    # N5: C3's cloud penalty is about twice C2's; the split pays about half of
    # the cloud's; the edge is unchanged within 20 ms. Short task at L0, per
    # condition with C0, C2 and C3 cells, on server time (cloud, splits) and
    # end-to-end latency (edge).
    def per_condition(configuration: str, field: str) -> dict[tuple[str, str], float]:
        groups: dict[tuple[str, str], list[float]] = defaultdict(list)
        for r in rows:
            if (
                r["configuration_id"] == configuration
                and r["status"] == "ok"
                and r["task"] == "short"
                and r["edge_load"] == "L0"
                and r[field] is not None
            ):
                groups[(r["condition_id"], r["cloud_load"])].append(float(r[field]))
        return {k: median(v) for k, v in groups.items()}

    cloud = per_condition("cloud/raw_image", "server_ms")
    split = per_condition(BF16, "server_ms")
    edge = per_condition("edge/full", "observed_end_to_end_ms")
    conditions = sorted({c for c, load in cloud if load == "C3"})
    ratio, split_share, edge_shift = [], [], []
    for c in conditions:
        c2 = cloud[(c, "C2")] - cloud[(c, "C0")]
        c3 = cloud[(c, "C3")] - cloud[(c, "C0")]
        ratio.append(c3 / c2)
        split_share.append(
            (split[(c, "C3")] - split[(c, "C0")]) / c3 if c3 else float("nan")
        )
        edge_shift.append(
            max(
                abs(edge[(c, "C3")] - edge[(c, "C0")]),
                abs(edge[(c, "C2")] - edge[(c, "C0")]),
            )
        )
    out["N5"] = {
        "prediction": "C3 adds about twice C2's cloud penalty, the split pays about "
        "half of the cloud's, and the edge is unchanged within +-20 ms",
        "conditions": conditions,
        "c3_over_c2_cloud_penalty_median": median(ratio),
        "c3_over_c2_cloud_penalty_range": [min(ratio), max(ratio)],
        "split_share_of_cloud_c3_penalty_median": median(split_share),
        "edge_max_shift_ms_median": median(edge_shift),
        "edge_max_shift_ms_max": max(edge_shift),
        "holds": {
            "c3_about_twice_c2": 1.5 <= median(ratio) <= 2.5,
            "split_about_half": 0.35 <= median(split_share) <= 0.65,
            "edge_within_20_ms": max(edge_shift) <= 20.0,
        },
    }

    # N6: int8 beats bf16 by the payload saved / rate, within 10%.
    checks = []
    for cell in cells.values():
        conf = cell["configurations"]
        saved = conf[BF16]["wire_bytes"]["median"] - conf[INT8]["wire_bytes"]["median"]
        predicted = 8.0 * saved / (cell["rate_mbps"] * 1e6) * 1000.0
        measured = conf[BF16]["median_ms"] - conf[INT8]["median_ms"]
        checks.append(
            {
                "cell": f"{cell['cell_id']}|{cell['crop_class']}",
                "rate_mbps": cell["rate_mbps"],
                "predicted_ms": predicted,
                "measured_ms": measured,
                "within_10_percent": abs(measured - predicted) <= 0.10 * predicted,
            }
        )
    within = sum(c["within_10_percent"] for c in checks)
    out["N6"] = {
        "prediction": "on warm links, int8 beats the bf16 split by the payload saved "
        "/ rate, within 10%",
        "cells": len(checks),
        "within_10_percent": within,
        "share": within / len(checks),
        "by_rate": {
            str(rate): {
                "cells": len(cs),
                "within": sum(c["within_10_percent"] for c in cs),
                "median_measured_over_predicted": median(
                    c["measured_ms"] / c["predicted_ms"] for c in cs
                ),
            }
            for rate, cs in sorted(_group(checks, lambda c: c["rate_mbps"]).items())
        },
        "holds": within / len(checks) >= 0.9,
    }

    # N7: bf16_zstd beats bf16 only below about 395 Mb/s.
    agree = []
    for cell in cells.values():
        conf = cell["configurations"]
        zstd_faster = conf[ZSTD]["median_ms"] < conf[BF16]["median_ms"]
        below = cell["rate_mbps"] < N7_THRESHOLD_MBPS
        agree.append((cell, zstd_faster == below))
    wrong = [c for c, ok in agree if not ok]
    out["N7"] = {
        "prediction": "bf16_zstd beats bf16 only below about "
        f"{N7_THRESHOLD_MBPS:.0f} Mb/s",
        "cells": len(agree),
        "consistent": len(agree) - len(wrong),
        "share": (len(agree) - len(wrong)) / len(agree),
        "inconsistent": _names(wrong),
        "inconsistent_by_rate": {
            str(r): len(cs)
            for r, cs in sorted(_group(wrong, lambda c: c["rate_mbps"]).items())
        },
        "holds": len(wrong) / len(agree) <= 0.05,
    }
    return out


def _group(items: Iterable[Any], key: Any) -> dict[Any, list[Any]]:
    groups: dict[Any, list[Any]] = defaultdict(list)
    for item in items:
        groups[key(item)].append(item)
    return groups


SCENARIOS: dict[str, dict[str, Any]] = {
    "WC": {
        "option": "cloud",
        "oracle": "lossy",
        "kept": True,
        "cells": dict(cloud_load="C0", rate_mbps=lambda r: r >= 15),
    },
    "WE": {
        "option": "edge",
        "oracle": "lossy",
        "kept": True,
        "cells": dict(
            cloud_load=lambda c: c in ("C2", "C3"),
            edge_load="L0",
            task="short",
        ),
        "extra": lambda c: c["rate_mbps"] <= 15 or c["added_rtt_ms"] >= 100,
    },
    "WS1": {
        "option": "split",
        "oracle": "lossless",
        "kept": True,
        "cells": dict(
            task="long", edge_load="L0", cloud_load="C3", rate_mbps=lambda r: r >= 500
        ),
    },
    "WS2": {
        "option": "split",
        "oracle": "lossy",
        "kept": True,
        "cells": dict(
            task="long", edge_load="L0", cloud_load="C3", rate_mbps=lambda r: r >= 100
        ),
    },
    "WS3": {
        "option": "split",
        "oracle": "lossy",
        "kept": False,
        "cells": dict(
            task="long",
            edge_load="L0",
            cloud_load="C2",
            crop_class="two_crop",
            rate_mbps=lambda r: r >= 100,
        ),
    },
    "WS5": {
        "option": "split",
        "oracle": "lossless",
        "kept": False,
        "cells": dict(
            task="short",
            edge_load="L1",
            cloud_load="C2",
            crop_class="two_crop",
            rate_mbps=lambda r: r >= 500,
        ),
    },
}


def scenarios(cells: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, rule in SCENARIOS.items():
        members = [
            c
            for c in _cells(cells, **rule["cells"])
            if rule.get("extra", lambda _c: True)(c)
        ]
        oracle = rule["oracle"]
        wins = [c for c in members if _winner(c, oracle) == rule["option"]]
        outright = [c for c in wins if _outright(c, oracle)]
        out[name] = {
            "option": rule["option"],
            "oracle": oracle,
            "kept_at_w1": rule["kept"],
            "cells": len(members),
            "option_wins": len(wins),
            "option_outright": len(outright),
            "other_winners": _names(c for c in members if c not in wins),
            "by_split": {
                split: {
                    "cells": len(cs),
                    "option_wins": sum(
                        _winner(c, oracle) == rule["option"] for c in cs
                    ),
                }
                for split, cs in sorted(_group(members, lambda c: c["split"]).items())
            },
        }
    out["WS4"] = {
        "option": "split",
        "kept_at_w1": False,
        "applicable": False,
        "reason": "needs a compact codec (<= 150 KB) that passed Q1; none was "
        "admitted (phase 4), so no compact configuration was measured",
    }
    return out


def crossover(cells: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "cell": key,
            **{
                k: c[k]
                for k in (
                    "condition_id",
                    "split",
                    "rate_mbps",
                    "added_rtt_ms",
                    "edge_load",
                    "cloud_load",
                    "task",
                    "crop_class",
                )
            },
            **{
                f"{oracle}_{field}": c[oracle].get(src)
                for oracle in ("lossless", "lossy")
                for field, src in (
                    ("winner", "winner"),
                    ("option", "winner_option"),
                    ("runner_up", "runner_up"),
                    ("margin_ms", "margin_ms"),
                    ("outright", "outright"),
                )
            },
        }
        for key, c in sorted(cells.items())
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    crops = json.loads(SELECTION.read_text())["crop_counts"]
    rows = list(attempts(args.campaign, crops))
    cells = cell_tables(rows, crops)
    write = lambda name, value: (args.output / name).write_text(  # noqa: E731
        json.dumps(value, indent=1, sort_keys=True) + "\n"
    )
    write("cells.json", cells)
    write("configurations.json", configuration_tables(rows))
    write(
        "predictions.json",
        {"N": n_predictions(cells, rows), "scenarios": scenarios(cells)},
    )
    write("crossover.json", crossover(cells))
    counts: dict[str, int] = defaultdict(int)
    for c in cells.values():
        counts[f"lossy:{c['lossy'].get('winner_option')}"] += 1
        counts[f"lossless:{c['lossless'].get('winner_option')}"] += 1
    print(json.dumps({"attempts": len(rows), "cells": len(cells), **counts}, indent=1))


if __name__ == "__main__":
    main()

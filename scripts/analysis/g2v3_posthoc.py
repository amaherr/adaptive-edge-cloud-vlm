# ruff: noqa: E501  (long table rows and SVG strings)
"""G2 v3 post-hoc analyses PH1-PH10 (docs/protocols/g2-v3-posthoc-plan.md).

Exploratory analyses around the preregistered G2 v3 results; they change no
result, gate or success criterion. Each analysis writes ``ph<n>_<name>.json``
into ``--output``; PH2, PH4 and PH6 also write an SVG figure and its CSV.

Inputs: the main and G5 campaign mirrors, the r3 workspace (training units,
validation inputs with the sealed targets, evaluation profiles, task
features) and the committed G3, G4 and G5 records. No GPU or AWS::

    .venv/bin/python scripts/analysis/g2v3_posthoc.py \\
        --campaign artifacts/g2v3-main/campaign --g5-campaign artifacts/g5v3/campaign \\
        --workspace <r3 workspace> --output <dir> [--only PH1 PH2 ...]

The rubric classes of PH3 are read from ``ph3_ratings.json`` in ``--output``
when that file exists (written by the rater after a first pass).
"""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import itertools
import json
import math
import random
import re
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import cache
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Any

from adaptive_vlm.prediction.r2.g4 import _bootstrap
from adaptive_vlm.prediction.r2.models import fit_line
from adaptive_vlm.prediction.r3 import g5 as g5_analysis
from adaptive_vlm.prediction.r3.g4 import (
    _by,
    decide,
    policy_summary,
    profile_rows,
    profile_units,
    request_cells,
)
from adaptive_vlm.prediction.r3.models import (
    _fit_network_line,
    edge_group,
    fit_component,
    fit_request_bytes,
    fitted,
    predict,
    request_bytes,
    server_group,
    warm_phi_ms,
    window_bytes,
)
from adaptive_vlm.prediction.r3.units import (
    BF16,
    CLOUD,
    CONFIGURATIONS,
    EDGE,
    INT8,
    LOSSLESS,
    REMOTE,
    SPLITS,
    Unit,
    UnitInputs,
    scored_units,
)
from adaptive_vlm.prediction.v1.calibration import percentile
from adaptive_vlm.scheduler.configuration import (
    ALL_CONFIGURATIONS,
    LOSSLESS_CONFIGURATIONS,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g2v3_figures as fig
import g2v3_final_analysis as final

ROOT = Path(__file__).resolve().parents[2]
CANDIDATE = ROOT / "results/g2v3-r3-20261127/candidate"
G4_DIR = ROOT / "results/g2v3-g4-20261127"
G5_RECORD = ROOT / "results/g2v3-g5-20261128/g5_analysis.json"
G5_CALIBRATION = ROOT / "configs/g5/g2v3_calibration_r3_component.json"
G5_FEATURES = ROOT / "configs/g5/g2v3_task_features-{task}.json"
SELECTION = ROOT / "data/manifests/vqa_v2_g2v3/vqa_v2_g2v3.selection.json"
CELLS = ROOT / "results/g2v3-final-analysis-20261201/cells.json"
SEED = 1707
BEST_STATIC = CLOUD  # frozen by G4 on the validation cells
LOAD_STATES = ("L0/C0", "L1/C0", "L0/C2", "L1/C2", "L0/C3", "L1/C3", "L1/Q")
LOADED = ("L0/C2", "L1/C2", "L0/C3", "L1/C3", "L1/Q")
OPTION = {
    EDGE: "edge",
    CLOUD: "cloud",
    BF16: "split",
    "distributed/projected/bf16_zstd": "split",
    INT8: "split",
}
SHORT_NAME = {
    EDGE: "edge",
    CLOUD: "cloud",
    BF16: "bf16",
    "distributed/projected/bf16_zstd": "bf16_zstd",
    INT8: "int8",
}

Cell = dict[str, Any]
Policy = Callable[[Cell], str | None]


def write(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# Data


class Data:
    def __init__(self, campaign: Path, g5_campaign: Path, workspace: Path) -> None:
        self.campaign = campaign
        self.g5_campaign = g5_campaign
        self.workspace = workspace

    @cache  # noqa: B019 (one Data object per run)
    def training(self) -> list[Unit]:
        path = self.workspace / "fit/training_units.jsonl"
        return [
            Unit.from_json(json.loads(line)) for line in path.read_text().splitlines()
        ]

    @cache  # noqa: B019
    def validation(self) -> list[Unit]:
        sealed = next((self.workspace / "sealed").glob("*/validation_targets.jsonl"))
        return scored_units(
            self.workspace / "partitions/validation_inputs.jsonl",
            sealed.read_bytes().splitlines(),
        )

    @cache  # noqa: B019
    def evaluation(self) -> list[Unit]:
        rows = profile_rows(
            campaign=self.campaign,
            profiles=self.workspace / "eval/profiles",
            split="evaluation",
        )
        return profile_units(rows, self.workspace / "task_features")

    @cache  # noqa: B019
    def crops(self) -> dict[str, int]:
        return {k: int(v) for k, v in load_json(SELECTION)["crop_counts"].items()}

    @cache  # noqa: B019
    def attempts(self) -> list[dict[str, Any]]:
        return list(final.attempts(self.campaign, self.crops()))

    @cache  # noqa: B019
    def g5_rows(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        rows, valid = g5_analysis.requests(self.g5_campaign)
        features = {
            task: load_json(Path(str(G5_FEATURES).format(task=task)))["tasks"]
            for task in ("short", "long")
        }
        summary = g5_analysis.analyse(
            rows,
            segments_valid=valid,
            calibration=load_json(G5_CALIBRATION),
            features=features,
            best_static=BEST_STATIC,
            sla_ms=1500.0,
        )
        return rows, summary


def observed(members: Mapping[str, Unit]) -> dict[str, float | None]:
    return {
        c: (u.targets["e2e"] if u.successes == u.attempts and u.successes else None)
        for c, u in members.items()
    }


def build_cells(units: Iterable[Unit]) -> list[Cell]:
    out = []
    for (request_id, cell_id), members in sorted(request_cells(units).items()):
        inputs = next(iter(members.values())).inputs
        obs = observed(members)
        out.append(
            {
                "request_id": request_id,
                "cell_id": cell_id,
                "condition_id": inputs.condition_id,
                "task": inputs.task,
                "load_state": f"{inputs.edge_load}/{inputs.cloud_load}",
                "crop_class": inputs.crop_class,
                "inputs": inputs,
                "observed_ms": obs,
                "complete": set(members) == set(CONFIGURATIONS)
                and all(v is not None for v in obs.values()),
            }
        )
    return out


def regret(
    obs: Mapping[str, float | None], choice: str | None, pool: Sequence[str]
) -> dict[str, Any] | None:
    if choice is None or obs.get(choice) is None:
        return None
    best = min(pool, key=lambda c: (obs[c], pool.index(c)))  # type: ignore[arg-type]
    oracle = float(obs[best])  # type: ignore[arg-type]
    latency = float(obs[choice])  # type: ignore[arg-type]
    return {
        "configuration": choice,
        "latency_ms": latency,
        "regret_ms": latency - oracle,
        "relative_regret_percent": 100.0 * (latency - oracle) / oracle,
        "agree": choice == best,
    }


def evaluate(
    cells: Sequence[Cell], policies: Mapping[str, Policy], pool: Sequence[str]
) -> list[dict[str, Any]]:
    records = []
    for cell in cells:
        if not cell["complete"]:
            continue
        record = {k: v for k, v in cell.items() if k != "inputs"}
        record["regret"] = {
            name: regret(cell["observed_ms"], policy(cell), pool)
            for name, policy in policies.items()
        }
        records.append(record)
    return records


def paired_difference(
    records: Sequence[dict[str, Any]], name: str, reference: str
) -> dict[str, float]:
    groups: dict[str, list[float]] = defaultdict(list)
    for r in records:
        a, b = r["regret"][name], r["regret"][reference]
        if a is not None and b is not None:
            groups[r["request_id"]].append(a["latency_ms"] - b["latency_ms"])
    return _bootstrap(dict(groups), mean)


def model_policy(calibration: dict[str, Any], lossless: bool = False) -> Policy:
    configurations = LOSSLESS_CONFIGURATIONS if lossless else ALL_CONFIGURATIONS

    def choose(cell: Cell) -> str | None:
        return decide(
            calibration, cell["inputs"], configurations
        ).selected_configuration_id

    return choose


# --------------------------------------------------------------------------
# PH1. Baseline policies


def scenario_rule(lossless: bool) -> Policy:
    def choose(cell: Cell) -> str:
        i: UnitInputs = cell["inputs"]
        mbps = i.uplink_bps / 1e6
        if i.cloud_load == "C0" and mbps >= 15:
            return CLOUD
        if (
            i.cloud_load in ("C2", "C3")
            and i.edge_load == "L0"
            and i.task == "short"
            and (mbps <= 15 or i.rtt_ms >= 100)
        ):
            return EDGE
        if (
            i.task == "long"
            and i.edge_load == "L0"
            and i.cloud_load == "C3"
            and mbps >= 100
        ):
            return BF16 if lossless else INT8
        return CLOUD

    return choose


def state_table(
    training: Sequence[Unit], pool: Sequence[str]
) -> tuple[Policy, dict[str, str]]:
    values: dict[tuple[str, ...], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for u in fitted(training):
        i = u.inputs
        values[(i.task, i.edge_load, i.cloud_load, i.crop_class)][
            u.configuration
        ].append(u.targets["e2e"])
    table = {
        key: min(
            pool, key=lambda c: (median(v[c]) if v.get(c) else math.inf, pool.index(c))
        )
        for key, v in values.items()
    }

    def choose(cell: Cell) -> str:
        i: UnitInputs = cell["inputs"]
        return table.get((i.task, i.edge_load, i.cloud_load, i.crop_class), CLOUD)

    return choose, {"|".join(k): v for k, v in sorted(table.items())}


def network_rule(
    training: Sequence[Unit], pool: Sequence[str]
) -> tuple[Policy, dict[str, Any]]:
    units = fitted(training)
    sizes = fit_request_bytes(units)
    base: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for u in units:
        i = u.inputs
        if i.edge_load == "L0" and i.cloud_load == "C0":
            base[(u.configuration, i.task, i.crop_class)].append(
                u.targets["e2e"] - u.targets["transport"]
            )
    compute = {k: median(v) for k, v in base.items()}

    def estimate(i: UnitInputs, configuration: str) -> float:
        value = compute.get((configuration, i.task, i.crop_class))
        if value is None:
            return math.inf
        if configuration == EDGE:
            return value
        size = (
            i.image_bytes + float(sizes[CLOUD]["framing"])
            if configuration == CLOUD
            else float(sizes[configuration][i.crop_class])
        )
        return value + 8000.0 * size / i.uplink_bps + i.rtt_ms

    def choose(cell: Cell) -> str:
        i: UnitInputs = cell["inputs"]
        return min(pool, key=lambda c: (estimate(i, c), pool.index(c)))

    return choose, {"|".join(k): v for k, v in sorted(compute.items())}


def ph1(data: Data) -> dict[str, Any]:
    training = data.training()
    cells = build_cells(data.evaluation())
    frozen = {
        name: load_json(CANDIDATE / f"calibration_{name}.json")
        for name in ("r3_component", "r3_additive", "constant_median")
    }
    out: dict[str, Any] = {
        "evaluation_request_cells": sum(c["complete"] for c in cells)
    }
    rules: dict[str, Any] = {}
    for oracle, pool, lossless in (
        ("lossy", CONFIGURATIONS, False),
        ("lossless", LOSSLESS, True),
    ):
        table, table_rules = state_table(training, pool)
        net, net_rules = network_rule(training, pool)
        rules[oracle] = {
            "state_table": table_rules,
            "network_rule_compute_ms": net_rules,
        }
        policies: dict[str, Policy] = {
            f"always_{SHORT_NAME[c]}": (lambda _cell, c=c: c) for c in pool
        }
        policies |= {
            "best_static": lambda _cell: BEST_STATIC,
            "scenario_rule": scenario_rule(lossless),
            "state_table": table,
            "network_rule": net,
            **{name: model_policy(cal, lossless) for name, cal in frozen.items()},
        }
        records = evaluate(cells, policies, pool)
        names = list(policies)
        out[oracle] = {
            "policies": {n: policy_summary(records, n) for n in names},
            "by_load_state": {
                state: {
                    n: v[n]["median_relative_regret_percent"]
                    for n in names
                    if v[n].get("request_cells")
                }
                for state, v in _by(records, lambda r: r["load_state"], names).items()
            },
            "mean_latency_minus_r3_component_ms": {
                n: paired_difference(records, n, "r3_component")
                for n in names
                if n != "r3_component"
            },
        }
        if oracle == "lossy":
            out["_records"] = records
    out["rules_learned_on_training"] = rules
    g4 = load_json(G4_DIR / "evaluation.json")["policies"]["selector"]
    mine = out["lossy"]["policies"]["r3_component"]
    out["check_reproduces_g4"] = {
        "g4_mean_regret_ms": g4["mean_regret_ms"],
        "here_mean_regret_ms": mine["mean_regret_ms"],
        "g4_median_relative_regret_percent": g4["median_relative_regret_percent"],
        "here_median_relative_regret_percent": mine["median_relative_regret_percent"],
        "match": abs(g4["mean_regret_ms"] - mine["mean_regret_ms"]) < 1e-9,
    }
    return out


# --------------------------------------------------------------------------
# PH2. Workload-mix sensitivity


def ph2(
    data: Data, ph1_records: Sequence[dict[str, Any]], out_dir: Path
) -> dict[str, Any]:
    overhead = float(load_json(G5_RECORD)["overhead_ms"]["median"])
    statics = [f"always_{SHORT_NAME[c]}" for c in CONFIGURATIONS]

    def state_means(task: str, states: Sequence[str]) -> dict[str, dict[str, float]]:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in ph1_records:
            if (
                r["task"] == task
                and r["condition_id"] in ("E03", "E04")
                and r["load_state"] in states
            ):
                groups[r["load_state"]].append(r)
        return {
            s: {
                name: mean(r["regret"][name]["latency_ms"] for r in groups[s])
                for name in ("r3_component", *statics)
            }
            | {"request_cells": len(groups[s])}
            for s in states
        }

    def curve(
        means: dict[str, dict[str, float]],
        weights_of: Callable[[float], dict[str, float]],
    ) -> list[dict[str, Any]]:
        points = []
        for step in range(21):
            p = step / 20
            w = weights_of(p)
            expected = {
                n: sum(w[s] * means[s][n] for s in w)
                for n in ("r3_component", *statics)
            }
            adaptive = expected["r3_component"] + overhead
            best_name = min(statics, key=lambda n: expected[n])
            points.append(
                {
                    "p": p,
                    "adaptive_ms": expected["r3_component"],
                    "adaptive_with_overhead_ms": adaptive,
                    "always_cloud_ms": expected["always_cloud"],
                    "best_static": best_name,
                    "best_static_ms": expected[best_name],
                    "gain_vs_always_cloud_ms": expected["always_cloud"] - adaptive,
                    "gain_vs_best_static_ms": expected[best_name] - adaptive,
                    "gain_vs_always_cloud_percent": 100
                    * (expected["always_cloud"] - adaptive)
                    / expected["always_cloud"],
                }
            )
        return points

    def break_even(points: list[dict[str, Any]], key: str) -> float | None:
        for a, b in itertools.pairwise(points):
            if a[key] <= 0 < b[key]:
                return a["p"] + (b["p"] - a["p"]) * (-a[key]) / (b[key] - a[key])
        return 0.0 if points[0][key] > 0 else None

    short = state_means("short", LOAD_STATES)

    def family_a(p: float) -> dict[str, float]:
        return {
            "L0/C0": (1 - p) / 2,
            "L1/C0": (1 - p) / 2,
            **{s: p / len(LOADED) for s in LOADED},
        }

    def family_b(p: float) -> dict[str, float]:
        return {
            "L0/C0": (1 - p) / 2,
            "L1/C0": (1 - p) / 2,
            "L0/C2": p / 2,
            "L1/C2": p / 2,
        }

    long_states = ("L0/C0", "L0/C2", "L0/C3")
    long = state_means("long", long_states)

    def family_long(p: float) -> dict[str, float]:
        return {"L0/C0": 1 - p, "L0/C2": p / 2, "L0/C3": p / 2}

    a, b, lng = curve(short, family_a), curve(short, family_b), curve(long, family_long)
    rows, _ = data.g5_rows()
    counts: dict[str, int] = defaultdict(int)
    for r in rows:
        if r["task"] == "short" and r["load_state_label"] in LOAD_STATES:
            counts[r["load_state_label"]] += 1
    total = sum(counts.values())
    g5_mix = {s: counts[s] / total for s in LOAD_STATES}
    expected = {
        n: sum(g5_mix[s] * short[s][n] for s in LOAD_STATES)
        for n in ("r3_component", *statics)
    }
    best_name = min(statics, key=lambda n: expected[n])
    at_g5 = {
        "mix": g5_mix,
        "loaded_share": sum(g5_mix[s] for s in LOADED),
        "gain_vs_always_cloud_ms": expected["always_cloud"]
        - expected["r3_component"]
        - overhead,
        "gain_vs_best_static_ms": expected[best_name]
        - expected["r3_component"]
        - overhead,
        "best_static": best_name,
    }
    result = {
        "overhead_ms": overhead,
        "short_state_means_ms": short,
        "long_state_means_ms": long,
        "family_a_all_loads": a,
        "family_b_moderate_load": b,
        "long_task": lng,
        "break_even_p": {
            "family_a_vs_always_cloud": break_even(a, "gain_vs_always_cloud_ms"),
            "family_a_vs_best_static": break_even(a, "gain_vs_best_static_ms"),
            "family_b_vs_always_cloud": break_even(b, "gain_vs_always_cloud_ms"),
            "family_b_vs_best_static": break_even(b, "gain_vs_best_static_ms"),
            "long_vs_always_cloud": break_even(lng, "gain_vs_always_cloud_ms"),
            "long_vs_best_static": break_even(lng, "gain_vs_best_static_ms"),
        },
        "at_g5_short_task_mix": at_g5,
    }
    mix_figure(a, b, lng, out_dir)
    return result


# --------------------------------------------------------------------------
# PH3. int8 long answers


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def levenshtein(a: Sequence[str], b: Sequence[str]) -> int:
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y))
            )
        previous = current
    return previous[-1]


def rouge_l(a: Sequence[str], b: Sequence[str]) -> float:
    if not a or not b:
        return 0.0
    table = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, x in enumerate(a, 1):
        for j, y in enumerate(b, 1):
            table[i][j] = (
                table[i - 1][j - 1] + 1
                if x == y
                else max(table[i - 1][j], table[i][j - 1])
            )
    lcs = table[-1][-1]
    if lcs == 0:
        return 0.0
    precision, recall = lcs / len(b), lcs / len(a)
    return 2 * precision * recall / (precision + recall)


def ph3(data: Data, out_dir: Path) -> dict[str, Any]:
    answers: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for directory in sorted((data.campaign / "subblocks").iterdir()):
        plan = load_json(directory / "plan.json")
        if plan["task"] != "long":
            continue
        for journal in sorted((directory / "run").glob("*/requests.jsonl")):
            for line in journal.read_text().splitlines():
                row = json.loads(line)
                if not row["warmup"] and row["status"] == "ok":
                    answers[row["configuration_id"]][row["request_id"]].add(
                        row["output_text"]
                    )
    for configuration, by_id in answers.items():
        varying = [k for k, v in by_id.items() if len(v) != 1]
        if varying:
            raise ValueError(f"{configuration}: answers vary for {varying[:3]}")
    ids = sorted(answers[BF16])
    for configuration in LOSSLESS:
        if any(answers[configuration][k] != answers[BF16][k] for k in ids):
            raise ValueError(
                f"lossless configuration {configuration} differs from bf16"
            )
    ratings_path = out_dir / "ph3_ratings.json"
    ratings = load_json(ratings_path)["classes"] if ratings_path.exists() else {}
    pairs = []
    for request_id in ids:
        lossless = next(iter(answers[BF16][request_id]))
        lossy = next(iter(answers[INT8][request_id]))
        a, b = words(lossless), words(lossy)
        first = next(
            (i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y),
            min(len(a), len(b)),
        )
        pairs.append(
            {
                "request_id": request_id,
                "identical": lossless == lossy,
                "output_text": {"lossless": lossless, "int8": lossy},
                "word_levenshtein": levenshtein(a, b),
                "rouge_l_f1": rouge_l(a, b),
                "length_difference_words": len(b) - len(a),
                "first_differing_word": None if lossless == lossy else first,
                "class": None if lossless == lossy else ratings.get(request_id),
            }
        )
    differing = [p for p in pairs if not p["identical"]]
    classes = defaultdict(int)
    for p in differing:
        classes[p["class"] or "unrated"] += 1
    return {
        "requests": len(pairs),
        "identical": len(pairs) - len(differing),
        "differing": len(differing),
        "differing_mean_rouge_l_f1": mean(p["rouge_l_f1"] for p in differing)
        if differing
        else None,
        "differing_median_word_levenshtein": median(
            p["word_levenshtein"] for p in differing
        )
        if differing
        else None,
        "differing_median_first_differing_word": median(
            p["first_differing_word"] for p in differing
        )
        if differing
        else None,
        "all_mean_rouge_l_f1": mean(p["rouge_l_f1"] for p in pairs),
        "classes": dict(sorted(classes.items())),
        "rubric": {
            "A": "same meaning",
            "B": "same content, a minor detail or phrasing changed",
            "C": "a factual detail changed (object, colour, count, action or position)",
            "D": "wrong or garbled",
        },
        "rater": "the assistant that wrote the plan; re-rate from the pairs below",
        "unqualified_long_task_lossy_wins": (
            None
            if classes.get("unrated")
            else not (classes.get("C") or classes.get("D"))
        ),
        "pairs": pairs,
    }


# --------------------------------------------------------------------------
# PH4. Cloud capacity


def ph4(data: Data, out_dir: Path) -> dict[str, Any]:
    service: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    client: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    for r in data.attempts():
        if (
            r["status"] != "ok"
            or r["configuration_id"] not in REMOTE
            or r["server_ms"] is None
        ):
            continue
        if r["cloud_load"] != "C0":
            continue
        key = (r["configuration_id"], r["task"], r["crop_class"])
        service[key].append(float(r["server_ms"]))
        if r["edge_load"] == "L0" and r["condition_id"] in ("T11", "T08"):
            client[(r["condition_id"], *key)].append(
                float(r["observed_end_to_end_ms"]) - float(r["server_ms"])
            )
    result: dict[str, Any] = {
        "model": "M/G/1 per configuration, Poisson arrivals, batch size one, two-crop and multi-crop mixed 50/50; server times at cloud load C0"
    }
    for task in ("short", "long"):
        moments = {}
        for c in REMOTE:
            s = [service[(c, task, k)] for k in ("two_crop", "multi_crop")]
            m1 = mean(mean(v) for v in s)
            m2 = mean(mean(x * x for x in v) for v in s)
            moments[c] = {
                "mean_ms": m1,
                "second_moment_ms2": m2,
                "capacity_per_s": 1000.0 / m1,
                "samples": sum(len(v) for v in s),
            }
        links = {}
        for condition in ("T11", "T08"):
            # The long task was measured at T04, T06, T10 and T11 only, so it
            # has no T08 cells (a deviation recorded in the README).
            if not all(
                client.get((condition, c, task, k))
                for c in REMOTE
                for k in ("two_crop", "multi_crop")
            ):
                links[condition] = None
                continue
            base = {
                c: mean(
                    median(client[(condition, c, task, k)])
                    for k in ("two_crop", "multi_crop")
                )
                for c in REMOTE
            }
            cloud_limit = 0.995 / moments[CLOUD]["mean_ms"]

            def latency(
                c: str,
                lam: float,
                base: dict[str, float] = base,
                moments: dict[str, Any] = moments,
            ) -> float:
                m1, m2 = moments[c]["mean_ms"], moments[c]["second_moment_ms2"]
                rho = lam * m1
                if rho >= 1:
                    return math.inf
                return base[c] + m1 + lam * m2 / (2 * (1 - rho))

            grid = [cloud_limit * i / 400 for i in range(401)]
            crossovers = {}
            for c in SPLITS:
                crossing = next(
                    (lam for lam in grid if latency(c, lam) < latency(CLOUD, lam)), None
                )
                crossovers[SHORT_NAME[c]] = (
                    None if crossing is None else crossing * 1000.0
                )
            links[condition] = {
                "client_ms": base,
                "split_faster_than_cloud_above_per_s": crossovers,
                "curve": [
                    {
                        "lambda_per_s": lam * 1000.0,
                        **{SHORT_NAME[c]: latency(c, lam) for c in REMOTE},
                    }
                    for lam in grid[::10]
                ],
            }
        result[task] = {"service": moments, "links": links}
    capacity_figure(result, out_dir)
    return result


# --------------------------------------------------------------------------
# PH5 and PH8. Refitting


def provenance(calibration: dict[str, Any], label: str) -> dict[str, Any]:
    calibration["provenance"] = {"training_units_sha256": label}
    return calibration


def variant(
    training: Sequence[Unit], name: str, full: dict[str, Any]
) -> dict[str, Any]:
    units = fitted(training)
    cal = copy.deepcopy(full)
    if name == "full":
        return cal
    if name == "no_crop":
        edge: dict[str, list[float]] = defaultdict(list)
        server: dict[str, list[float]] = defaultdict(list)
        for u in units:
            i, c = u.inputs, u.configuration
            g = edge_group(c, i.task, i.edge_load)
            if g:
                edge[g].append(u.targets["edge"])
            g = server_group(c, i.task, i.cloud_load)
            if g:
                server[g].append(u.targets["server"])
        cal["edge"] = {g: [median(v), 0.0] for g, v in edge.items()}
        cal["server"] = {g: [median(v), 0.0] for g, v in server.items()}
        return cal
    if name in ("window_inf", "window_cold"):
        kib: float | None = None if name == "window_inf" else 14600 / 1024
        lines = {}
        for c in REMOTE:
            members = [u for u in units if u.configuration == c]
            xs = [
                warm_phi_ms(
                    request_bytes(cal, u.inputs, c),
                    u.inputs.uplink_bps,
                    u.inputs.rtt_ms,
                    window_bytes(kib),
                )
                for u in members
            ]  # type: ignore[arg-type]
            a, b, _ = _fit_network_line(xs, [u.targets["transport"] for u in members])
            lines[c] = [a, b]
        cal["network"], cal["window_kib"] = lines, kib
        return cal
    if name == "load_blind_cloud":
        pooled: dict[tuple[str, str], list[Unit]] = defaultdict(list)
        for u in units:
            if u.configuration in REMOTE:
                pooled[(u.configuration, u.inputs.task)].append(u)
        params = {}
        for (c, task), members in pooled.items():
            if c == CLOUD:
                a, b, _ = fit_line(
                    [m.inputs.crops for m in members],
                    [m.targets["server"] for m in members],
                )
                params[(c, task)] = [a, b]
            else:
                params[(c, task)] = [median(m.targets["server"] for m in members), 0.0]
        cal["server"] = {
            g: params[(g.split("|")[0], g.split("|")[1])] for g in cal["server"]
        }
        return cal
    if name == "load_blind_edge":
        groups: dict[str, list[Unit]] = defaultdict(list)
        for u in units:
            if u.configuration == EDGE:
                groups[f"{EDGE}|{u.inputs.task}"].append(u)
            elif u.configuration in SPLITS:
                groups["split"].append(u)
        params2 = {
            g: list(
                fit_line([m.inputs.crops for m in v], [m.targets["edge"] for m in v])[
                    :2
                ]
            )
            for g, v in groups.items()
        }
        cal["edge"] = {
            g: params2["split" if g.startswith("split") else "|".join(g.split("|")[:2])]
            for g in cal["edge"]
        }
        return cal
    raise ValueError(name)


def prediction_errors(
    calibration: dict[str, Any], units: Sequence[Unit]
) -> dict[str, Any]:
    ape: dict[str, list[float]] = defaultdict(list)
    log_errors: dict[str, list[float]] = defaultdict(list)
    unsupported = 0
    for u in fitted(units):
        total = predict(calibration, u.inputs, u.configuration)["total"]
        if total is None:
            unsupported += 1
            continue
        ape[u.configuration].append(
            100.0 * abs(total - u.targets["e2e"]) / u.targets["e2e"]
        )
        log_errors[u.configuration].append(math.log(total / u.targets["e2e"]))
    top = agree = 0
    for members in request_cells(units).values():
        obs = observed(members)
        if set(obs) != set(CONFIGURATIONS) or any(v is None for v in obs.values()):
            continue
        inputs = next(iter(members.values())).inputs
        predicted = {
            c: predict(calibration, inputs, c)["total"] for c in CONFIGURATIONS
        }
        if any(v is None for v in predicted.values()):
            continue
        top += 1
        agree += min(
            CONFIGURATIONS, key=lambda c: (predicted[c], CONFIGURATIONS.index(c))
        ) == min(CONFIGURATIONS, key=lambda c: (obs[c], CONFIGURATIONS.index(c)))
    return {
        "p90_ape_percent": {
            SHORT_NAME[c]: percentile(v, 0.9) for c, v in sorted(ape.items())
        },
        "median_ape_percent": {
            SHORT_NAME[c]: percentile(v, 0.5) for c, v in sorted(ape.items())
        },
        "log_error_sd": {
            SHORT_NAME[c]: pstdev(v) for c, v in sorted(log_errors.items())
        },
        "top1_agreement_percent": 100.0 * agree / top if top else None,
        "ranked_request_cells": top,
        "unsupported_predictions": unsupported,
    }


def selection(
    calibration: dict[str, Any], cells: Sequence[Cell], name: str
) -> dict[str, Any]:
    records = evaluate(cells, {name: model_policy(calibration)}, CONFIGURATIONS)
    s = policy_summary(records, name)
    return {
        k: s[k]
        for k in (
            "request_cells",
            "median_relative_regret_percent",
            "mean_relative_regret_percent",
            "mean_regret_ms",
            "top1_agreement_percent",
            "mean_latency_ms",
        )
    }


def ph5(data: Data) -> dict[str, Any]:
    training = data.training()
    validation = data.validation()
    cells = build_cells(data.evaluation())
    frozen = load_json(CANDIDATE / "calibration_r3_component.json")
    refit = provenance(fit_component(training), "refit")
    keys = (
        "edge",
        "coding",
        "server",
        "residual",
        "network",
        "window_kib",
        "request_bytes",
    )
    reproduces = all(refit[k] == frozen[k] for k in keys)
    out: dict[str, Any] = {"refit_reproduces_frozen_terms": reproduces}
    if not reproduces:
        out["refit_differs_in"] = [k for k in keys if refit[k] != frozen[k]]
    for name in (
        "full",
        "no_crop",
        "window_inf",
        "window_cold",
        "load_blind_cloud",
        "load_blind_edge",
    ):
        cal = provenance(variant(training, name, frozen), name)
        out[name] = {
            "validation": prediction_errors(cal, validation),
            "evaluation_selection": selection(cal, cells, name),
        }
    return out


def ph8(data: Data) -> dict[str, Any]:
    training = data.training()
    evaluation = data.evaluation()
    frozen = load_json(CANDIDATE / "calibration_r3_component.json")
    out = {}
    for label, left_out, tested in (
        ("fast_links", ("T10", "T11"), ("E04",)),
        ("long_rtt", ("T12", "T13", "T14"), ("E05", "E06")),
    ):
        kept = [u for u in training if u.inputs.condition_id not in left_out]
        cal = provenance(fit_component(kept), f"without {','.join(left_out)}")
        test_units = [u for u in evaluation if u.inputs.condition_id in tested]
        cells = build_cells(test_units)
        out[label] = {
            "left_out_of_training": left_out,
            "tested_on": tested,
            "training_units_kept": len(kept),
            "network_window_kib": cal["window_kib"],
            "held_out_model": {
                "errors": prediction_errors(cal, test_units),
                "selection": selection(cal, cells, "held_out"),
            },
            "full_model": {
                "errors": prediction_errors(frozen, test_units),
                "selection": selection(frozen, cells, "full"),
            },
        }
    return out


# --------------------------------------------------------------------------
# PH6. Tolerance to prediction error


def ph6(out_dir: Path) -> dict[str, Any]:
    with gzip.open(G4_DIR / "decisions.jsonl.gz", "rt") as handle:
        rows = [json.loads(line) for line in handle]
    rows = [r for r in rows if r["complete"]]
    predicted = [r["selector"]["predicted_ms"] for r in rows]
    obs = [r["observed_ms"] for r in rows]
    log_errors: dict[str, list[float]] = defaultdict(list)
    for p, o in zip(predicted, obs, strict=True):
        for c in CONFIGURATIONS:
            log_errors[c].append(math.log(p[c] / o[c]))
    pooled = [v for vs in log_errors.values() for v in vs]
    out: dict[str, Any] = {
        "request_cells": len(rows),
        "draws": 200,
        "r3_log_error_sd": {SHORT_NAME[c]: pstdev(v) for c, v in log_errors.items()},
        "r3_log_error_sd_pooled": pstdev(pooled),
        "sigma": {},
    }
    for sigma in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0):
        rng = random.Random(f"{SEED}:{sigma}")
        metrics = []
        for _ in range(200 if sigma else 1):
            relative, absolute, agree = [], [], 0
            for p, o in zip(predicted, obs, strict=True):
                noisy = {
                    c: p[c] * math.exp(sigma * rng.gauss(0.0, 1.0))
                    for c in CONFIGURATIONS
                }
                choice = min(
                    CONFIGURATIONS, key=lambda c: (noisy[c], CONFIGURATIONS.index(c))
                )
                best = min(
                    CONFIGURATIONS, key=lambda c: (o[c], CONFIGURATIONS.index(c))
                )
                relative.append(100.0 * (o[choice] - o[best]) / o[best])
                absolute.append(o[choice] - o[best])
                agree += choice == best
            metrics.append(
                (
                    percentile(relative, 0.5),
                    mean(relative),
                    mean(absolute),
                    100.0 * agree / len(rows),
                )
            )
        cols = list(zip(*metrics, strict=True))
        out["sigma"][str(sigma)] = {
            name: {
                "median": percentile(list(v), 0.5),
                "p05": percentile(list(v), 0.05),
                "p95": percentile(list(v), 0.95),
            }
            for name, v in zip(
                (
                    "median_relative_regret_percent",
                    "mean_relative_regret_percent",
                    "mean_regret_ms",
                    "top1_agreement_percent",
                ),
                cols,
                strict=True,
            )
        }
    over = [
        float(s)
        for s, v in out["sigma"].items()
        if v["median_relative_regret_percent"]["median"] > 5.0
    ]
    out["smallest_sigma_over_g4_limit"] = min(over) if over else None
    error_figure(out, out_dir)
    return out


# --------------------------------------------------------------------------
# PH7. Cost of sensing errors


def ph7(data: Data) -> dict[str, Any]:
    rows, _ = data.g5_rows()
    complete = [
        r for r in rows if r.get("labelled_choice") and r.get("oracle_ms") is not None
    ]
    terms: dict[str, dict[str, list[float]]] = {
        t: defaultdict(list) for t in ("R", "R_predict", "R_sense", "R_run")
    }
    by_state: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    confusion = {"edge": defaultdict(int), "cloud": defaultdict(int)}
    mislabel = {"edge": 0, "cloud": 0, "either": 0}
    for r in complete:
        fixed = r["fixed_ms"]
        values = {
            "R": r["latency_ms"] - r["oracle_ms"],
            "R_predict": fixed[r["labelled_choice"]] - r["oracle_ms"],
            "R_sense": fixed[r["selected"]] - fixed[r["labelled_choice"]],
            "R_run": r["latency_ms"] - fixed[r["selected"]],
        }
        for t, v in values.items():
            terms[t][r["request_id"]].append(v)
            by_state[r["load_state_label"]][t].append(v)
        e = r["sensed_edge_load"] != r["edge_load"]
        c = r["sensed_cloud_load"] != r["cloud_load"]
        mislabel["edge"] += e
        mislabel["cloud"] += c
        mislabel["either"] += e or c
        confusion["edge"][f"{r['edge_load']}->{r['sensed_edge_load']}"] += 1
        confusion["cloud"][f"{r['cloud_load']}->{r['sensed_cloud_load']}"] += 1
    return {
        "requests": len(complete),
        "decomposition_ms": {t: _bootstrap(dict(v), mean) for t, v in terms.items()},
        "mislabelled_share_percent": {
            k: 100.0 * v / len(complete) for k, v in mislabel.items()
        },
        "confusion_true_to_sensed": {
            k: dict(sorted(v.items())) for k, v in confusion.items()
        },
        "by_load_state_mean_ms": {
            s: {t: mean(v) for t, v in d.items()} | {"requests": len(d["R"])}
            for s, d in sorted(by_state.items())
        },
    }


# --------------------------------------------------------------------------
# PH9. The analytical win-condition model


def ph9(data: Data) -> dict[str, Any]:
    units = [*data.training(), *data.validation(), *data.evaluation()]
    stages = ("edge", "coding", "server", "transport", "residual")
    groups: dict[tuple[str, str, str], list[Unit]] = defaultdict(list)
    for u in fitted(units):
        groups[(u.inputs.cell_id, u.inputs.crop_class, u.configuration)].append(u)
    cells = load_json(CELLS)
    rows = []
    for key, cell in sorted(cells.items()):
        cell_id, klass = key.split("|")
        estimate = {}
        for c in CONFIGURATIONS:
            members = groups.get((cell_id, klass, c))
            if members:
                estimate[c] = sum(median(m.targets[s] for m in members) for s in stages)
        by_option: dict[str, float] = {}
        for c, v in estimate.items():
            by_option[OPTION[c]] = min(v, by_option.get(OPTION[c], math.inf))
        predicted = min(by_option, key=lambda o: by_option[o])
        ranked = sorted(by_option.values())
        lossy = cell["lossy"]
        rows.append(
            {
                "cell": key,
                "load_state": f"{cell['edge_load']}/{cell['cloud_load']}",
                "task": cell["task"],
                "measured_winner": lossy["winner_option"],
                "measured_outright": lossy["outright"],
                "measured_margin_ms": lossy["margin_ms"],
                "additive_winner": predicted,
                "additive_margin_ms": ranked[1] - ranked[0]
                if len(ranked) > 1
                else None,
                "agree": predicted == lossy["winner_option"],
            }
        )

    def share(rs: Sequence[dict[str, Any]]) -> dict[str, Any]:
        return {
            "cells": len(rs),
            "agree": sum(r["agree"] for r in rs),
            "agree_percent": 100.0 * sum(r["agree"] for r in rs) / len(rs),
        }

    by_state: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_state[r["load_state"]].append(r)
    return {
        "overall": share(rows),
        "outright_cells": share([r for r in rows if r["measured_outright"]]),
        "by_load_state": {s: share(v) for s, v in sorted(by_state.items())},
        "disagreements": [r for r in rows if not r["agree"]],
    }


# --------------------------------------------------------------------------
# PH10. Statistical robustness


def ph10(data: Data) -> dict[str, Any]:
    per_rep: dict[tuple[str, str, str, int], list[float]] = defaultdict(list)
    pairs: dict[tuple[str, str, str], dict[int, float]] = defaultdict(dict)
    for r in data.attempts():
        if r["status"] != "ok":
            continue
        latency = float(r["observed_end_to_end_ms"])
        per_rep[
            (r["cell_id"], r["crop_class"], r["configuration_id"], r["repetition"])
        ].append(latency)
        pairs[(r["cell_id"], r["request_id"], r["configuration_id"])][
            r["repetition"]
        ] = latency
    cells = load_json(CELLS)
    agreement = {"all": [0, 0], "outright": [0, 0], "not_outright": [0, 0]}
    for key, cell in cells.items():
        cell_id, klass = key.split("|")
        winners = []
        for rep in (0, 1):
            best: dict[str, float] = {}
            for c in CONFIGURATIONS:
                values = per_rep.get((cell_id, klass, c, rep))
                if values:
                    best[OPTION[c]] = min(median(values), best.get(OPTION[c], math.inf))
            winners.append(min(best, key=lambda o: best[o]))
        same = winners[0] == winners[1]
        for group in (
            "all",
            "outright" if cell["lossy"]["outright"] else "not_outright",
        ):
            agreement[group][0] += same
            agreement[group][1] += 1

    def pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
        mx, my = mean(xs), mean(ys)
        sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
        sy = math.sqrt(sum((y - my) ** 2 for y in ys))
        return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / (sx * sy)

    correlation = {}
    for c in CONFIGURATIONS:
        both = [
            (v[0], v[1])
            for (_, _, cfg), v in pairs.items()
            if cfg == c and 0 in v and 1 in v
        ]
        correlation[SHORT_NAME[c]] = {
            "pairs": len(both),
            "pearson_r": pearson([a for a, _ in both], [b for _, b in both]),
        }
    rows, _ = data.g5_rows()
    segments: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get("oracle_ms") is None:
            continue
        segments[r["segment"]][r["request_id"]].append(
            r["latency_ms"] - r["fixed_ms"][CLOUD]
        )
    per_segment = {s: _bootstrap(dict(g), mean) for s, g in sorted(segments.items())}
    traces: dict[str, list[float]] = defaultdict(list)
    for s, v in per_segment.items():
        traces[s.rsplit("-s", 1)[0]].append(v["estimate"])
    return {
        "repetition_winner_agreement": {
            k: {"cells": n, "agree": a, "agree_percent": 100.0 * a / n}
            for k, (a, n) in agreement.items()
        },
        "repetition_latency_correlation": correlation,
        "g5_segments": {
            "segments": len(per_segment),
            "adaptive_faster_mean": sum(
                v["estimate"] < 0 for v in per_segment.values()
            ),
            "adaptive_faster_ci_excludes_zero": sum(
                v["ci_high"] < 0 for v in per_segment.values()
            ),
            "adaptive_slower_ci_excludes_zero": sum(
                v["ci_low"] > 0 for v in per_segment.values()
            ),
            "by_trace_mean_of_segment_means_ms": {
                t: mean(v) for t, v in sorted(traces.items())
            },
            "per_segment_adaptive_minus_always_cloud_ms": per_segment,
        },
    }


# --------------------------------------------------------------------------
# Figures


def line_chart(
    out: Path,
    title: str,
    x_label: str,
    y_label: str,
    series: Sequence[tuple[str, str, Sequence[tuple[float, float]], bool]],
    *,
    x_max: float,
    y_range: tuple[float, float],
    zero_line: bool = False,
    hline: tuple[float, str] | None = None,
    vline: tuple[float, str] | None = None,
    band: Sequence[tuple[float, float, float]] | None = None,
) -> None:
    w, h = 720.0, 420.0
    left, right, top, bottom = 70.0, 230.0, 40.0, 60.0
    sx = fig.lin_scale(0, x_max, left, w - right)
    sy = fig.lin_scale(y_range[0], y_range[1], h - bottom, top)
    svg = fig.Svg(w, h, title)
    svg.text(left, 22, title, cls="ink", size=14, weight="600")
    # A hair over the range, so a tick that lands exactly on the end survives
    # floating-point division in nice_ticks.
    for t in fig.nice_ticks((y_range[1] - y_range[0]) * 1.000001, 5):
        v = y_range[0] + t
        svg.line(left, sy(v), w - right, sy(v))
        svg.text(left - 8, sy(v) + 4, f"{round(v, 6):g}", size=11, anchor="end")
    for t in fig.nice_ticks(x_max * 1.000001, 5):
        svg.text(sx(t), h - bottom + 18, f"{round(t, 6):g}", size=11, anchor="middle")
    if vline:
        svg.add(
            f'<line x1="{sx(vline[0]):.1f}" y1="{top}" x2="{sx(vline[0]):.1f}" y2="{h - bottom}" class="s-ink" stroke-dasharray="2 3" stroke-width="1"/>'
        )
        svg.text(sx(vline[0]) + 4, top + 12, vline[1], size=11)
    svg.line(left, h - bottom, w - right, h - bottom, "axis")
    if zero_line and y_range[0] < 0 < y_range[1]:
        svg.line(left, sy(0), w - right, sy(0), "axis")
    if band:
        upper = " ".join(f"{sx(x):.1f},{sy(hi):.1f}" for x, _, hi in band)
        lower = " ".join(f"{sx(x):.1f},{sy(lo):.1f}" for x, lo, _ in reversed(band))
        svg.add(f'<polygon points="{upper} {lower}" class="f-ink" opacity="0.15"/>')
    if hline:
        svg.add(
            f'<line x1="{left}" y1="{sy(hline[0]):.1f}" x2="{w - right}" y2="{sy(hline[0]):.1f}" class="s-ink" stroke-dasharray="4 3" stroke-width="1"/>'
        )
        svg.text(w - right - 4, sy(hline[0]) - 6, hline[1], size=11, anchor="end")
    # End labels, pushed apart so that close lines never overlap.
    ends = sorted(
        ((sy(points[-1][1]) + 4, i) for i, (_, _, points, _) in enumerate(series)),
    )
    label_y: dict[int, float] = {}
    previous = -math.inf
    for y, i in ends:
        y = max(y, previous + 15)
        label_y[i] = previous = y
    for index, (label, option, points, dashed) in enumerate(series):
        d = " ".join(
            f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}"
            for i, (x, y) in enumerate(points)
        )
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        svg.add(
            f'<path d="{d}" fill="none" class="s-{option}" stroke-width="2"{dash}><title>{fig.esc(label)}</title></path>'
        )
        x, _ = points[-1]
        svg.text(
            sx(x) + 8,
            label_y[index],
            label,
            size=12,
            cls=f"t-{option}" if option != "ink" else "ink2",
        )
    svg.text((left + w - right) / 2, h - 18, x_label, size=12, anchor="middle")
    svg.text(18, (top + h - bottom) / 2, y_label, size=12, anchor="middle", rotate=-90)
    out.write_text(svg.render(), encoding="utf-8")


def mix_figure(
    a: Sequence[dict[str, Any]],
    b: Sequence[dict[str, Any]],
    lng: Sequence[dict[str, Any]],
    out_dir: Path,
) -> None:
    series = [
        (
            "short, all loads",
            "cloud",
            [(100 * p["p"], p["gain_vs_always_cloud_ms"]) for p in a],
            False,
        ),
        (
            "short, C2 only",
            "cloud",
            [(100 * p["p"], p["gain_vs_always_cloud_ms"]) for p in b],
            True,
        ),
        (
            "long, vs always-cloud",
            "split",
            [(100 * p["p"], p["gain_vs_always_cloud_ms"]) for p in lng],
            False,
        ),
        (
            "long, vs best static",
            "split",
            [(100 * p["p"], p["gain_vs_best_static_ms"]) for p in lng],
            True,
        ),
    ]
    values = [y for _, _, pts, _ in series for _, y in pts]
    lo, hi = min(values), max(values)
    pad = 0.1 * (hi - lo)
    line_chart(
        out_dir / "ph2_workload_mix.svg",
        "Adaptive gain against the share of time under cloud load",
        "share of time with the cloud loaded (%)",
        "gain per request, overhead included (ms)",
        series,
        x_max=100,
        y_range=(math.floor((lo - pad) / 50) * 50, math.ceil((hi + pad) / 50) * 50),
        zero_line=True,
    )
    fig.write_csv(
        out_dir / "ph2_workload_mix.csv",
        [
            "family",
            "p",
            "gain_vs_always_cloud_ms",
            "gain_vs_best_static_ms",
            "best_static",
        ],
        [
            (
                name,
                p["p"],
                p["gain_vs_always_cloud_ms"],
                p["gain_vs_best_static_ms"],
                p["best_static"],
            )
            for name, pts in (("all_loads", a), ("c2_only", b), ("long_task", lng))
            for p in pts
        ],
    )


def capacity_figure(result: dict[str, Any], out_dir: Path) -> None:
    curve = result["short"]["links"]["T11"]["curve"]
    series = []
    for name, option, dashed in (
        ("cloud", "cloud", False),
        ("int8", "split", False),
        ("bf16", "split", True),
    ):
        pts = [
            (p["lambda_per_s"], p[name])
            for p in curve
            if math.isfinite(p[name]) and p[name] < 2500
        ]
        series.append(
            (
                f"always-{name}" if name == "cloud" else f"always-{name} split",
                option,
                pts,
                dashed,
            )
        )
    x_max = max(x for _, _, pts, _ in series for x, _ in pts)
    line_chart(
        out_dir / "ph4_capacity.svg",
        "Mean latency against load from many clients (short task, 1 Gb/s, model)",
        "arrival rate at one cloud GPU (requests/s)",
        "mean latency (ms)",
        series,
        x_max=math.ceil(x_max),
        y_range=(0, 2500),
    )
    fig.write_csv(
        out_dir / "ph4_capacity.csv",
        ["lambda_per_s", "cloud", "bf16", "bf16_zstd", "int8"],
        [
            (p["lambda_per_s"], p["cloud"], p["bf16"], p["bf16_zstd"], p["int8"])
            for p in curve
        ],
    )


def error_figure(result: dict[str, Any], out_dir: Path) -> None:
    sigmas = sorted(result["sigma"], key=float)
    pts = [
        (float(s), result["sigma"][s]["median_relative_regret_percent"]["median"])
        for s in sigmas
    ]
    band = [
        (
            float(s),
            result["sigma"][s]["median_relative_regret_percent"]["p05"],
            result["sigma"][s]["median_relative_regret_percent"]["p95"],
        )
        for s in sigmas
    ]
    mean_pts = [
        (float(s), result["sigma"][s]["mean_relative_regret_percent"]["median"])
        for s in sigmas
    ]
    top = max([hi for _, _, hi in band] + [m for _, m in mean_pts])
    line_chart(
        out_dir / "ph6_error_tolerance.svg",
        "Selection regret against added prediction noise",
        "added noise sigma (standard deviation of log prediction error)",
        "relative regret (%)",
        [
            ("median relative regret", "cloud", pts, False),
            ("mean relative regret", "ink", mean_pts, True),
        ],
        x_max=1.0,
        y_range=(0, math.ceil(top / 5) * 5),
        hline=(5.0, "G4 limit 5%"),
        vline=(
            result["r3_log_error_sd_pooled"],
            f"r3's own error ({result['r3_log_error_sd_pooled']:.2f})",
        ),
        band=band,
    )
    fig.write_csv(
        out_dir / "ph6_error_tolerance.csv",
        [
            "sigma",
            "median_relative_regret_median",
            "p05",
            "p95",
            "mean_relative_regret_median",
            "top1_median",
        ],
        [
            (
                s,
                result["sigma"][s]["median_relative_regret_percent"]["median"],
                result["sigma"][s]["median_relative_regret_percent"]["p05"],
                result["sigma"][s]["median_relative_regret_percent"]["p95"],
                result["sigma"][s]["mean_relative_regret_percent"]["median"],
                result["sigma"][s]["top1_agreement_percent"]["median"],
            )
            for s in sigmas
        ],
    )


# --------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--g5-campaign", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = Data(args.campaign, args.g5_campaign, args.workspace)
    wanted = set(args.only or [f"PH{i}" for i in range(1, 11)])
    done: dict[str, str] = {}

    def run(
        tag: str, name: str, fn: Callable[[], dict[str, Any]]
    ) -> dict[str, Any] | None:
        if tag not in wanted:
            return None
        result = fn()
        path = args.output / f"{tag.lower()}_{name}.json"
        write(path, {k: v for k, v in result.items() if k != "_records"})
        done[tag] = path.name
        print(tag, "written", file=sys.stderr)
        return result

    first = run("PH1", "baselines", lambda: ph1(data))
    if "PH2" in wanted:
        records = (first or ph1(data))["_records"]
        run("PH2", "workload_mix", lambda: ph2(data, records, args.output))
    run("PH3", "int8_long_answers", lambda: ph3(data, args.output))
    run("PH4", "capacity", lambda: ph4(data, args.output))
    run("PH5", "ablations", lambda: ph5(data))
    run("PH6", "error_tolerance", lambda: ph6(args.output))
    run("PH7", "sensing", lambda: ph7(data))
    run("PH8", "extrapolation", lambda: ph8(data))
    run("PH9", "analytical_model", lambda: ph9(data))
    run("PH10", "robustness", lambda: ph10(data))
    write(
        args.output / "inputs.json",
        {
            "plan": "docs/protocols/g2-v3-posthoc-plan.md",
            "plan_sha256": sha256(ROOT / "docs/protocols/g2-v3-posthoc-plan.md"),
            "r3_component_sha256": sha256(CANDIDATE / "calibration_r3_component.json"),
            "g4_decisions_sha256": sha256(G4_DIR / "decisions.jsonl.gz"),
            "outputs": done,
        },
    )


if __name__ == "__main__":
    main()

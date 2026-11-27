"""The G5 cloud-sensing rules for r3, fixed on the training partition.

r3 specification section 9, with amendment A9 (G2 v3 protocol) for C3:

- **C2:** GPU power >= the midpoint of the C0 attempts' 95th percentile and
  the C2 attempts' 5th percentile (the previous response's cloud state).
- **Q:** a threshold on one of ``gpu_memory_used_mib``,
  ``gpu_compute_processes`` and ``gpu_utilization_percent``: the midpoint of
  the C0 attempts' 95th percentile and the Q attempts' 5th percentile; the
  reading chosen misclassifies the fewest C0 and Q training attempts, ties in
  that order.
- **C3 (A9):** section 9 puts C3 on the power reading, but on G2 v3 training
  C2 and C3 draw the same power. A9 chooses C3's reading among power, memory,
  compute processes and utilization: the midpoint of the C2 attempts' 95th
  percentile and the C3 attempts' 5th percentile, on the reading whose
  complete ordered classifier (C3 rule, then Q, then C2 power) misclassifies
  the fewest training attempts of all four levels; ties go to power (the
  frozen reading), then that order. The frozen power rule's training
  confusion is reported next to it.

The edge-probe threshold stays null: the G5 pilot fills it in on the edge
(``calibrate_edge_probe.py``, the amendment A4 rule).

    .venv/bin/python scripts/campaign/build_g5_sensing.py \\
        --training <partitions>/training.jsonl --output configs/g5/...json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from adaptive_vlm.prediction.v1.calibration import percentile

LEVELS = ("C0", "C2", "C3", "Q")
Q_READINGS = ("gpu_memory_used_mib", "gpu_compute_processes", "gpu_utilization_percent")
C3_READINGS = ("gpu_power_w", *Q_READINGS)
EDGE_PROBE = {
    "edge_probe_matrix": 128,
    "edge_probe_repetitions": 80,
    "edge_probe_synchronize_each": True,
}
CLOUD_POLL_INTERVAL_S = 1.0
MAX_CLOUD_STATE_AGE_S = 5.0

State = Mapping[str, float]


def read_states(path: Path) -> list[tuple[str, dict[str, float]]]:
    """(true cloud level, the previous response's cloud readings) per attempt."""

    states = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            inputs = json.loads(line)["inputs"]
            state = inputs.get("previous_cloud_state")
            if not state:
                continue
            values = {
                k: float(state[k])
                for k in C3_READINGS
                if isinstance(state.get(k), (int, float))
                and not isinstance(state.get(k), bool)
            }
            states.append((inputs["cloud_load_level"], values))
    return states


def midpoint(
    by_level: Mapping[str, Mapping[str, list[float]]], low: str, high: str, reading: str
) -> tuple[float, dict[str, float]]:
    p95 = percentile(by_level[low][reading], 0.95)
    p05 = percentile(by_level[high][reading], 0.05)
    return (p95 + p05) / 2, {
        f"{low}_p95": p95,
        f"{high}_p05": p05,
        "overlap": p95 >= p05,
    }


def classifier(
    c3: tuple[str, float], q: tuple[str, float], c2: float
) -> Callable[[State], str]:
    def classify(state: State) -> str:
        for level, (reading, threshold) in (("C3", c3), ("Q", q)):
            value = state.get(reading)
            if value is not None and value >= threshold:
                return level
        power = state.get("gpu_power_w")
        return "C2" if power is not None and power >= c2 else "C0"

    return classify


def confusion(
    states: list[tuple[str, dict[str, float]]], classify: Callable[[State], str]
) -> dict[str, Any]:
    counts = Counter((true, classify(values)) for true, values in states)
    totals = Counter(true for true, _ in states)
    return {
        "misclassified": sum(n for (t, p), n in counts.items() if t != p),
        "attempts": len(states),
        "accuracy_by_level": {
            level: counts[(level, level)] / totals[level] for level in sorted(totals)
        },
        "confusion": {f"{t}->{p}": n for (t, p), n in sorted(counts.items())},
    }


def build(states: list[tuple[str, dict[str, float]]]) -> dict[str, Any]:
    by_level: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for level, values in states:
        for reading, value in values.items():
            by_level[level][reading].append(value)
    missing = [level for level in LEVELS if level not in by_level]
    if missing:
        raise ValueError(f"training has no attempts at {missing}")

    c2, c2_basis = midpoint(by_level, "C0", "C2", "gpu_power_w")
    q_candidates = {}
    for reading in Q_READINGS:
        threshold, basis = midpoint(by_level, "C0", "Q", reading)
        wrong = sum(v >= threshold for v in by_level["C0"][reading]) + sum(
            v < threshold for v in by_level["Q"][reading]
        )
        q_candidates[reading] = {
            "threshold": threshold,
            "misclassified": wrong,
            **basis,
        }
    q_reading = min(
        Q_READINGS,
        key=lambda r: (q_candidates[r]["misclassified"], Q_READINGS.index(r)),
    )
    q_rule = (q_reading, float(q_candidates[q_reading]["threshold"]))

    c3_candidates = {}
    for reading in C3_READINGS:
        threshold, basis = midpoint(by_level, "C2", "C3", reading)
        result = confusion(states, classifier((reading, threshold), q_rule, c2))
        c3_candidates[reading] = {"threshold": threshold, **basis, **result}
    c3_reading = min(
        C3_READINGS,
        key=lambda r: (c3_candidates[r]["misclassified"], C3_READINGS.index(r)),
    )
    c3_rule = (c3_reading, float(c3_candidates[c3_reading]["threshold"]))
    return {
        "schema": "g5-sensing",
        "cloud_power_threshold_w": c2,
        "edge_probe_threshold_ms": None,
        **EDGE_PROBE,
        "cloud_poll_interval_s": CLOUD_POLL_INTERVAL_S,
        "max_cloud_state_age_s": MAX_CLOUD_STATE_AGE_S,
        "cloud_rules": [
            {"level": "C3", "reading": c3_rule[0], "threshold": c3_rule[1]},
            {"level": "Q", "reading": q_rule[0], "threshold": q_rule[1]},
        ],
        "provenance": {
            "rules": "r3 specification section 9; C3 by G2 v3 amendment A9",
            "c2": c2_basis,
            "q_candidates": q_candidates,
            "c3_candidates": c3_candidates,
            "frozen_section_9_c3_power_rule": c3_candidates["gpu_power_w"],
            "chosen_training_confusion": confusion(
                states, classifier(c3_rule, q_rule, c2)
            ),
            "edge_probe_threshold_ms": "filled in by calibrate_edge_probe.py in the "
            "G5 pilot (amendment A4 rule)",
            "edge_probe_shape": "amendment A4a: 128 x 128 bf16 multiplies, 80 "
            "repetitions, synchronised after each",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    result = build(read_states(args.training))
    result["provenance"]["training_jsonl_sha256"] = hashlib.sha256(
        args.training.read_bytes()
    ).hexdigest()
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    print(
        json.dumps(
            {
                "c2_w": result["cloud_power_threshold_w"],
                "rules": result["cloud_rules"],
                "accuracy": result["provenance"]["chosen_training_confusion"][
                    "accuracy_by_level"
                ],
                "frozen_power_rule_accuracy": result["provenance"][
                    "frozen_section_9_c3_power_rule"
                ]["accuracy_by_level"],
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()

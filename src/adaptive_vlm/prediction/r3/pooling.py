"""The pilot pooling check (r3 specification section 1).

On training data only and before any r3 fit: in every E and S fitting group
that both datasets contain, restricted to the configurations measured in both
(``edge/full``, ``cloud/raw_image``, the bf16 and int8 splits) and to the load
levels in both (L0, L1; C0, C2), split by crop class, compare the median of
the request-cell stage medians. The check passes if every shared group (at
least 10 request-cells in each dataset) is within 5% of the pilot and there
are at least 8 shared groups.

On a pass the pilot request-cells of the shared fitting groups join the E and
S fits; a fitting group (without the crop class) is shared if any of its
crop-class groups is.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from statistics import median
from typing import Any

from adaptive_vlm.prediction.r3.models import edge_group, fitted, server_group
from adaptive_vlm.prediction.r3.units import BF16, CLOUD, EDGE, INT8, Unit

SHARED_CONFIGURATIONS = (EDGE, CLOUD, BF16, INT8)
SHARED_EDGE_LOADS = ("L0", "L1")
SHARED_CLOUD_LOADS = ("C0", "C2")
MIN_REQUEST_CELLS = 10
MIN_SHARED_GROUPS = 8
TOLERANCE = 0.05
STAGES = {"E": "edge", "S": "server"}


def _groups(units: Iterable[Unit]) -> dict[str, list[float]]:
    groups: dict[str, list[float]] = defaultdict(list)
    for u in fitted(units):
        i, c = u.inputs, u.configuration
        if (
            c not in SHARED_CONFIGURATIONS
            or i.edge_load not in SHARED_EDGE_LOADS
            or i.cloud_load not in SHARED_CLOUD_LOADS
        ):
            continue
        for term, group in (
            ("E", edge_group(c, i.task, i.edge_load)),
            ("S", server_group(c, i.task, i.cloud_load)),
        ):
            if group:
                groups[f"{term}:{group}#{i.crop_class}"].append(u.targets[STAGES[term]])
    return groups


def pooling_check(training: Iterable[Unit], pilot: Iterable[Unit]) -> dict[str, Any]:
    ours, theirs = _groups(training), _groups(pilot)
    table = []
    for group in sorted(set(ours) | set(theirs)):
        v3, old = ours.get(group, []), theirs.get(group, [])
        shared = len(v3) >= MIN_REQUEST_CELLS and len(old) >= MIN_REQUEST_CELLS
        row: dict[str, Any] = {
            "group": group,
            "g2v3_request_cells": len(v3),
            "pilot_request_cells": len(old),
            "shared": shared,
        }
        if shared:
            a, b = median(v3), median(old)
            row |= {
                "g2v3_median_ms": a,
                "pilot_median_ms": b,
                "relative_difference": (a - b) / b,
                "within_5_percent": abs(a - b) <= TOLERANCE * b,
            }
        table.append(row)
    shared_rows = [r for r in table if r["shared"]]
    passes = len(shared_rows) >= MIN_SHARED_GROUPS and all(
        r["within_5_percent"] for r in shared_rows
    )
    fitting_groups = sorted(
        {r["group"].split(":", 1)[1].split("#")[0] for r in shared_rows}
    )
    return {
        "rule": (
            "pass if every shared group's G2 v3 median is within 5% of the "
            "pilot's and there are at least 8 shared groups (r3 section 1)"
        ),
        "groups": table,
        "shared_groups": len(shared_rows),
        "failing_groups": [
            r["group"] for r in shared_rows if not r["within_5_percent"]
        ],
        "passes": passes,
        "pooled_fitting_groups": fitting_groups if passes else [],
    }


def pooled_units(pilot: Iterable[Unit], check: dict[str, Any]) -> list[Unit]:
    """The pilot request-cells that join the E and S fits after a pass.

    Only the shared configurations and load levels; ``fit_component`` adds
    each unit only to the groups in ``check["pooled_fitting_groups"]`` that
    the G2 v3 training data also has.
    """

    if not check["passes"]:
        return []
    keep = set(check["pooled_fitting_groups"])
    out = []
    for u in fitted(pilot):
        i, c = u.inputs, u.configuration
        if (
            c not in SHARED_CONFIGURATIONS
            or i.edge_load not in SHARED_EDGE_LOADS
            or i.cloud_load not in SHARED_CLOUD_LOADS
        ):
            continue
        if (
            edge_group(c, i.task, i.edge_load) in keep
            or server_group(c, i.task, i.cloud_load) in keep
        ):
            out.append(u)
    return out

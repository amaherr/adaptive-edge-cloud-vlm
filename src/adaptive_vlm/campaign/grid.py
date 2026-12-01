"""Schema-2 network/load grid: cells, sub-blocks and their seeded order.

Implements the G2 v2 protocol sections 3.5 and 5-7: every network condition
runs at L0, the loaded conditions also run at each load level, and each cell
runs once per repetition as its own sub-block. These cells use the primary
(short-answer) task. Extra tasks (the long-answer bucket) name their own
experiment config, split and cells as ``[condition, load level]`` pairs.
Sub-blocks are shuffled with a fixed seed, re-drawn until no two sub-blocks of
the same cell are adjacent.

A G5 grid (amendment A4) lists ``traces`` instead: ordered segments, each a
(condition, edge load, cloud load[, task]) state that runs as one sub-block, so
the state changes from segment to segment while the adaptive placement runs.
The task defaults to the primary task (G2 v3 amendment A9 adds task switches).
The trace order is shuffled per repetition; segments keep their order.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from adaptive_vlm.benchmark.cloud_load import NO_CLOUD_LOAD
from adaptive_vlm.benchmark.edge_load import NO_LOAD, LoadLevel, load_levels
from adaptive_vlm.benchmark.interleaved import PLACEMENTS
from adaptive_vlm.benchmark.tenant_load import (
    TENANT_LOAD,
    TenantLevel,
    load_tenant_levels,
)
from adaptive_vlm.scheduler.configuration import (
    SPEC_BY_ID,
    SPEC_BY_PLACEMENT,
    ConfigurationId,
)

SPLITS = ("training", "validation", "evaluation")
PRIMARY_TASK = "short"
_MAX_ORDER_DRAWS = 10_000


@dataclass(frozen=True)
class Condition:
    condition_id: str
    split: str
    rate_mbps: float
    added_rtt_ms: float

    @property
    def egress_delay_ms(self) -> float:
        """Added RTT is split evenly between the two hosts' egress queues."""

        return self.added_rtt_ms / 2


@dataclass(frozen=True)
class Task:
    name: str
    task_bucket: str
    experiment_config: Path
    split: Path
    cells: tuple[tuple[str, str], ...]  # empty for the primary task


@dataclass(frozen=True)
class SubBlock:
    condition: Condition
    load_level: str
    repetition: int
    task: str = PRIMARY_TASK
    cloud_load: str = NO_CLOUD_LOAD
    segment: str | None = None  # G5 trace segment, e.g. "net-s2"

    @property
    def cell_id(self) -> str:
        base = f"{self.condition.condition_id}-{self.load_level}"
        if self.task != PRIMARY_TASK:
            base = f"{base}-{self.task}"
        # C0 IDs are unchanged from G2 v2; cloud-loaded cells gain a suffix.
        return base if self.cloud_load == NO_CLOUD_LOAD else f"{base}-{self.cloud_load}"

    @property
    def subblock_id(self) -> str:
        base = f"{self.cell_id}-r{self.repetition}"
        return base if self.segment is None else f"{self.segment}-{base}"


@dataclass(frozen=True)
class Grid:
    path: Path
    sha256: str
    payload: Mapping[str, Any]
    conditions: Mapping[str, Condition]
    load_levels: tuple[str, ...]
    loaded_conditions: tuple[str, ...]
    repetitions: tuple[int, ...]
    tasks: Mapping[str, Task]
    placements: tuple[str, ...] = PLACEMENTS
    # Cloud-load levels (C1, and C2 by amendment A2a-5) in grid order, and
    # their cells as (condition ID, edge load level, task, cloud level).
    cloud_load_levels: tuple[str, ...] = ()
    cloud_load_cells: tuple[tuple[str, str, str, str], ...] = ()
    # G5 traces: (trace ID, ((condition, edge load, cloud load, task), ...)).
    traces: tuple[tuple[str, tuple[tuple[str, str, str, str], ...]], ...] = ()
    adaptive: Mapping[str, Any] | None = None

    @property
    def configurations(self) -> tuple[str, ...]:
        return tuple(SPEC_BY_PLACEMENT[p].id.value for p in self.placements)

    @property
    def order_seed(self) -> int:
        return int(self.payload["order_seed"])

    @property
    def warmups(self) -> int:
        return int(self.payload["warmups_per_subblock"])

    def resolve_adaptive(self, name: str, task: str = PRIMARY_TASK) -> Path:
        """A path from the grid's ``adaptive`` section, relative to the grid.

        A value may also map task names to paths (per-task task features).
        """

        if not self.adaptive:
            raise ValueError("this grid has no adaptive placement")
        value = self.adaptive[name]
        if isinstance(value, Mapping):
            value = value[task]
        return (self.path.parent / str(value)).resolve()

    def resolve(self, name: str) -> Path:
        """A path stored in the grid, relative to the grid file."""

        return (self.path.parent / str(self.payload[name])).resolve()

    def cells(self) -> list[tuple[Condition, str, str]]:
        cells = [(self.conditions[c], NO_LOAD, PRIMARY_TASK) for c in self.conditions]
        for level in self.load_levels:
            cells += [
                (self.conditions[c], level, PRIMARY_TASK)
                for c in self.loaded_conditions
            ]
        for task in self.tasks.values():
            cells += [(self.conditions[c], level, task.name) for c, level in task.cells]
        return cells

    def cloud_loads(self) -> dict[str, LoadLevel]:
        """The calibrated cloud-load levels the grid uses (empty without any).

        Raises if the grid names a level the levels file does not define yet
        (levels are filled in only after calibration, A2a rules 6 and A2a-5).
        """

        names = [name for name in self.cloud_load_levels if name != TENANT_LOAD]
        if not names:
            return {}
        path = (self.path.parent / self.payload["cloud_load"]["levels_path"]).resolve()
        levels = load_levels(path, no_load=NO_CLOUD_LOAD)
        missing = [name for name in names if name not in levels]
        if missing:
            raise ValueError(
                f"cloud-load level {', '.join(missing)} is not calibrated in {path}"
            )
        return {name: levels[name] for name in names}

    def tenant_load(self) -> TenantLevel | None:
        """The calibrated tenant level Q, if the grid has Q cells.

        Raises until the tenant count and think time are calibrated (before the pilot).
        """

        if TENANT_LOAD not in self.cloud_load_levels:
            return None
        path = (self.path.parent / self.payload["tenant_load"]["levels_path"]).resolve()
        levels = load_tenant_levels(path)
        if TENANT_LOAD not in levels:
            raise ValueError(f"tenant load {TENANT_LOAD} is not calibrated in {path}")
        return levels[TENANT_LOAD]

    def cells_by_id(self) -> list[tuple[str, str, str]]:
        """C0 cells as ``(condition ID, edge load level, task)``."""

        return [(c.condition_id, level, task) for c, level, task in self.cells()]

    def all_load_levels(self) -> set[str]:
        return {level for _, level, _ in self.cells()} - {NO_LOAD}

    def subblocks(self) -> list[SubBlock]:
        if self.traces:
            return [
                SubBlock(
                    self.conditions[condition],
                    edge,
                    repetition,
                    task,
                    cloud,
                    segment=f"{trace}-s{index}",
                )
                for repetition in self.repetitions
                for trace, segments in self.traces
                for index, (condition, edge, cloud, task) in enumerate(segments)
            ]
        blocks = [
            SubBlock(condition, level, repetition, task)
            for condition, level, task in self.cells()
            for repetition in self.repetitions
        ]
        blocks += [
            SubBlock(self.conditions[condition], level, repetition, task, cloud)
            for condition, level, task, cloud in self.cloud_load_cells
            for repetition in self.repetitions
        ]
        return blocks

    def execution_order(self) -> list[SubBlock]:
        """Seeded shuffle with no two sub-blocks of one cell back to back.

        G5 traces: per repetition, the traces in a seeded order, each with its
        segments in their declared order.
        """

        if self.traces:
            rng = random.Random(self.order_seed)
            order: list[SubBlock] = []
            for repetition in self.repetitions:
                traces = [trace for trace, _ in self.traces]
                rng.shuffle(traces)
                for trace in traces:
                    order += [
                        block
                        for block in self.subblocks()
                        if block.repetition == repetition
                        and str(block.segment).rsplit("-s", 1)[0] == trace
                    ]
            return order
        blocks = self.subblocks()
        rng = random.Random(self.order_seed)
        for _ in range(_MAX_ORDER_DRAWS):
            order = blocks.copy()
            rng.shuffle(order)
            if all(
                first.cell_id != second.cell_id
                for first, second in itertools.pairwise(order)
            ):
                return order
        raise ValueError("no sub-block order without adjacent cells was found")

    def subblock_seed(self, block: SubBlock) -> int:
        """Per-sub-block interleaving seed derived from the order seed."""

        digest = hashlib.sha256(f"{self.order_seed}:{block.subblock_id}".encode())
        return int(digest.hexdigest()[:8], 16)

    def load_split(self, task: str = PRIMARY_TASK) -> dict[str, Any]:
        split: dict[str, Any] = json.loads(
            self.tasks[task].split.read_text(encoding="utf-8")
        )
        return split

    def expected_attempts(
        self, splits: Mapping[str, Mapping[str, Sequence[str]]] | None = None
    ) -> dict[str, int]:
        """Measured attempts and warmups; ``splits`` maps task name to split."""

        loaded = splits or {name: self.load_split(name) for name in self.tasks}
        measured = warmups = 0
        for block in self.subblocks():
            ids = len(loaded[block.task][f"{block.condition.split}_request_ids"])
            placements = len(self.placements) + (1 if self.adaptive else 0)
            measured += ids * placements
            warmups += self.warmups * placements
        return {"measured": measured, "warmups": warmups}


def _segment(trace: str, segment: Sequence[Any]) -> tuple[str, str, str, str]:
    """(condition, edge load, cloud load[, task]); the task defaults to short."""

    if len(segment) not in (3, 4):
        raise ValueError(f"trace {trace}: a segment has 3 or 4 fields: {segment}")
    task = str(segment[3]) if len(segment) == 4 else PRIMARY_TASK
    return (str(segment[0]), str(segment[1]), str(segment[2]), task)


def _relative(grid_path: Path, value: str) -> Path:
    return (grid_path.parent / value).resolve()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_grid(path: Path, *, rate_fallback: bool = False) -> Grid:
    """Load and validate a schema-2 grid.

    ``rate_fallback`` applies the protocol's predeclared substitutions for
    conditions the edge uplink cannot sustain (decided at the on-site pilot).
    """

    resolved = path.resolve(strict=True)
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 2:
        raise ValueError("grid must have schema_version 2")
    raw_conditions = dict(payload["conditions"])
    if rate_fallback:
        for condition_id, replacement in payload.get("rate_fallback", {}).items():
            raw_conditions[condition_id] = {
                **raw_conditions[condition_id],
                **replacement,
            }
    conditions: dict[str, Condition] = {}
    for condition_id, values in raw_conditions.items():
        condition = Condition(
            condition_id=condition_id,
            split=str(values["split"]),
            rate_mbps=float(values["rate_mbps"]),
            added_rtt_ms=float(values["added_rtt_ms"]),
        )
        if condition.split not in SPLITS:
            raise ValueError(f"{condition_id} has unknown split {condition.split}")
        if condition.rate_mbps <= 0 or condition.added_rtt_ms < 0:
            raise ValueError(f"{condition_id} needs a positive rate")
        conditions[condition_id] = condition
    loaded = tuple(payload.get("loaded_conditions", ()))
    unknown = set(loaded) - set(conditions)
    if unknown:
        raise ValueError(f"loaded conditions not in the grid: {sorted(unknown)}")
    levels = tuple(payload.get("load_levels", ()))
    if NO_LOAD in levels:
        raise ValueError("L0 is implicit; list only loaded levels")
    repetitions = tuple(int(r) for r in payload["repetitions"])
    if not repetitions or len(set(repetitions)) != len(repetitions):
        raise ValueError("repetitions must be unique and non-empty")
    if int(payload["netem_limit_packets"]) < 1000:
        raise ValueError("netem_limit_packets must be at least 1000")
    if int(payload["warmups_per_subblock"]) < 0:
        raise ValueError("warmups_per_subblock must be non-negative")
    tasks = {
        PRIMARY_TASK: Task(
            name=PRIMARY_TASK,
            task_bucket=str(
                payload.get("task_bucket", "vqa-short-answer-32-token-budget")
            ),
            experiment_config=_relative(resolved, payload["experiment_config_path"]),
            split=_relative(resolved, payload["split_path"]),
            cells=(),
        )
    }
    for name, values in payload.get("extra_tasks", {}).items():
        if name in tasks:
            raise ValueError(f"duplicate task name: {name}")
        cells = tuple((str(c), str(level)) for c, level in values["cells"])
        if len(set(cells)) != len(cells) or not cells:
            raise ValueError(f"task {name} needs unique, non-empty cells")
        missing = {c for c, _ in cells} - set(conditions)
        if missing:
            raise ValueError(f"task {name} names unknown conditions: {sorted(missing)}")
        tasks[name] = Task(
            name=name,
            task_bucket=str(values["task_bucket"]),
            experiment_config=_relative(resolved, values["experiment_config_path"]),
            split=_relative(resolved, values["split_path"]),
            cells=cells,
        )
    configurations = payload.get(
        "configurations", [SPEC_BY_PLACEMENT[p].id.value for p in PLACEMENTS]
    )
    unlisted = [value for value in configurations if value not in SPEC_BY_ID]
    if unlisted:
        raise ValueError(f"unknown configuration in grid: {unlisted}")
    specs = [SPEC_BY_ID[ConfigurationId(value)] for value in configurations]
    if len(set(configurations)) != len(configurations):
        raise ValueError("grid configurations must be unique")
    if not {spec.placement for spec in specs} >= set(PLACEMENTS):
        raise ValueError(
            "grid configurations must include edge/full, cloud/raw_image and "
            "distributed/projected/synchronous"
        )
    cloud = payload.get("cloud_load")
    cloud_levels: tuple[str, ...] = ()
    cloud_cells: tuple[tuple[str, str, str, str], ...] = ()
    if cloud is not None:
        # {"level": "C1", "cells": [...]} (G2 v2+) or {"levels": {"C1": [...],
        # "C2": [...]}} (amendment A2a-5).
        by_level = (
            cloud["levels"] if "levels" in cloud else {cloud["level"]: cloud["cells"]}
        )
        cloud_levels = tuple(str(name) for name in by_level)
        if not cloud_levels or NO_CLOUD_LOAD in cloud_levels:
            raise ValueError("C0 is implicit; name the cloud-load levels")
        for name in cloud_levels:
            level_cells = [(str(c), str(e), str(t)) for c, e, t in by_level[name]]
            if not level_cells or len(set(level_cells)) != len(level_cells):
                raise ValueError("cloud-load cells must be unique and non-empty")
            cloud_cells += tuple((c, e, t, name) for c, e, t in level_cells)
        base_cells = {
            (condition, level, task)
            for condition, level, task in Grid(
                path=resolved,
                sha256="",
                payload=payload,
                conditions=conditions,
                load_levels=levels,
                loaded_conditions=loaded,
                repetitions=repetitions,
                tasks=tasks,
            ).cells_by_id()
        }
        uncovered = {cell[:3] for cell in cloud_cells} - base_cells
        if uncovered:
            raise ValueError(
                f"cloud-load cells need the same C0 cell: {sorted(uncovered)}"
            )
    traces = tuple(
        (
            str(trace),
            tuple(_segment(trace, segment) for segment in segments),
        )
        for trace, segments in payload.get("traces", {}).items()
    )
    for trace, segments in traces:
        if not segments or "-" in trace:
            raise ValueError(f"trace {trace} needs segments and an ID without '-'")
        for seg_condition, seg_edge, seg_cloud, seg_task in segments:
            if seg_task not in tasks:
                raise ValueError(f"trace {trace}: unknown task {seg_task}")
            if seg_condition not in conditions:
                raise ValueError(f"trace {trace}: unknown condition {seg_condition}")
            if seg_edge != NO_LOAD and seg_edge not in levels:
                raise ValueError(f"trace {trace}: unknown edge load {seg_edge}")
            if seg_cloud != NO_CLOUD_LOAD and seg_cloud not in cloud_levels:
                raise ValueError(f"trace {trace}: unknown cloud load {seg_cloud}")
    adaptive = payload.get("adaptive")
    if adaptive is not None and not traces:
        raise ValueError("the adaptive placement runs only in a G5 trace grid")
    grid = Grid(
        path=resolved,
        sha256=_sha256(resolved),
        payload=payload,
        conditions=conditions,
        load_levels=levels,
        loaded_conditions=loaded,
        repetitions=repetitions,
        tasks=tasks,
        # Run directories in the canonical order, whatever order the grid lists.
        placements=tuple(
            p for p in SPEC_BY_PLACEMENT if p in {spec.placement for spec in specs}
        ),
        cloud_load_levels=cloud_levels,
        cloud_load_cells=cloud_cells,
        traces=traces,
        adaptive=adaptive,
    )
    grid.execution_order()  # Fail early if the adjacency constraint is impossible.
    return grid


def check_split(grid: Grid, split: Mapping[str, Any], task: str = PRIMARY_TASK) -> None:
    """The split must list request IDs for every split and the same conditions.

    For an extra task, the request IDs must be the primary task's IDs of the
    same split with ``-<task>`` appended (the same questions and images).
    """

    if grid.traces:
        used = {
            segment[0]
            for _, segments in grid.traces
            for segment in segments
            if segment[3] == task
        }
    elif task == PRIMARY_TASK:
        used = set(grid.conditions)
    else:
        used = {c for c, _ in grid.tasks[task].cells}
    for name in SPLITS:
        if not split.get(f"{name}_request_ids"):
            raise ValueError(f"{task} split has no {name} request IDs")
        listed = set(split.get(f"{name}_network_condition_ids", ()))
        in_grid = {
            c for c, v in grid.conditions.items() if v.split == name and c in used
        }
        if grid.traces:
            # G5 traces use some of a split's conditions, never others.
            if listed and not in_grid <= listed:
                raise ValueError(f"{task} trace conditions are not {name} conditions")
            continue
        if listed and listed != in_grid:
            raise ValueError(f"{task} split and grid disagree on {name} conditions")
    if task != PRIMARY_TASK:
        primary = grid.load_split()
        for name in SPLITS:
            base = {
                rid.removesuffix(f"-{task}") for rid in split[f"{name}_request_ids"]
            }
            if not all(
                rid.endswith(f"-{task}") for rid in split[f"{name}_request_ids"]
            ):
                raise ValueError(f"{task} request IDs must end with -{task}")
            if not base <= set(primary[f"{name}_request_ids"]):
                raise ValueError(
                    f"{task} {name} IDs are not a subset of the primary split"
                )

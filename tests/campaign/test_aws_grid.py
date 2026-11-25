"""The G2 v3 AWS campaign grid matches protocol sections 4 and 7."""

from __future__ import annotations

import itertools
import json
from collections import Counter
from pathlib import Path

import pytest

from adaptive_vlm.benchmark.edge_load import IN_PROCESS, load_levels
from adaptive_vlm.campaign.grid import check_split, load_grid
from adaptive_vlm.scheduler.configuration import ALL_CONFIGURATIONS

ROOT = Path(__file__).resolve().parents[2]
GRID = ROOT / "configs/profiles/aws_grid_g2v3.json"
EXTENDED = {"T02", "T04", "T06", "T09", "T10", "T11", "V03", "V04", "E03", "E04"}
LONG = {"T04", "T06", "T10", "T11", "V03", "V04", "E03", "E04"}


def test_grid_cells_follow_section_7() -> None:
    grid = load_grid(GRID)
    assert grid.configurations == tuple(s.id.value for s in ALL_CONFIGURATIONS)
    assert len(grid.conditions) == 26 and grid.repetitions == (0, 1)
    splits = Counter(c.split for c in grid.conditions.values())
    assert splits == {"training": 14, "validation": 6, "evaluation": 6}
    t11 = grid.conditions["T11"]
    assert (t11.rate_mbps, t11.added_rtt_ms, t11.egress_delay_ms) == (1000, 5, 2.5)
    blocks = grid.subblocks()
    combos = Counter((b.task, b.load_level, b.cloud_load) for b in blocks)
    for state in (("L0", "C0"), ("L0", "C2"), ("L1", "C0"), ("L1", "C2")):
        assert combos[("short", *state)] == 26 * 2
    for state in (("L0", "C3"), ("L1", "C3"), ("L1", "Q")):
        assert combos[("short", *state)] == 10 * 2
    for cloud in ("C0", "C2", "C3"):
        assert combos[("long", "L0", cloud)] == 8 * 2
    assert sum(combos.values()) == len(blocks) == 316
    q = {b.condition.condition_id for b in blocks if b.cloud_load == "Q"}
    assert q == EXTENDED
    assert {b.condition.condition_id for b in blocks if b.task == "long"} == LONG
    # Every loaded cell has its C0 twin at the same condition and edge level.
    base = set(grid.cells_by_id())
    assert all(cell[:3] in base for cell in grid.cloud_load_cells)


def test_grid_size_is_the_amended_45200_attempts() -> None:
    grid = load_grid(GRID)
    # Amendment A3: five configurations, 45,200 measured attempts.
    assert grid.expected_attempts() == {"measured": 45_200, "warmups": 1_580}


def test_grid_splits_agree_and_the_order_separates_repetitions() -> None:
    grid = load_grid(GRID)
    split = json.loads((ROOT / "configs/evaluation/vqa_split_v3.json").read_text())
    check_split(grid, split)
    check_split(grid, grid.load_split("long"), "long")
    order = grid.execution_order()
    assert len(order) == len({b.subblock_id for b in order}) == 316
    assert all(a.cell_id != b.cell_id for a, b in itertools.pairwise(order))
    assert [b.subblock_id for b in order] == [
        b.subblock_id for b in load_grid(GRID).execution_order()
    ]


def test_grid_preflight_settings_and_uncalibrated_loads() -> None:
    grid = load_grid(GRID)
    assert grid.payload["require_tcp_slow_start_after_idle_off"] is True
    assert grid.payload["verify_rates_mbps"] == [300, 400, 500, 750, 1000]
    assert grid.payload["order_seed"] == 8231
    edge = load_levels(grid.resolve("edge_load_levels_path"))
    assert set(edge) == {"L1"} and edge["L1"].generator == IN_PROCESS
    # C3 and Q are calibrated in phase 8; until then the grid refuses to run.
    with pytest.raises(ValueError, match="C3 is not calibrated"):
        grid.cloud_loads()
    with pytest.raises(ValueError, match="Q is not calibrated"):
        grid.tenant_load()


def test_pilot_grid_measures_every_kept_scenario_on_training_data() -> None:
    pilot = load_grid(ROOT / "configs/profiles/aws_pilot_grid_g2v3.json")
    assert {c.split for c in pilot.conditions.values()} == {"training"}
    blocks = pilot.subblocks()
    assert len(blocks) == 40
    assert pilot.expected_attempts() == {"measured": 4_000, "warmups": 200}
    cells = {
        (b.condition.condition_id, b.load_level, b.cloud_load, b.task) for b in blocks
    }
    # WC, WE, WS1/WS2 and the N3/N4/Q checks of amendment A6.
    assert {("T04", "L0", "C0", "short"), ("T09", "L0", "C0", "short")} <= cells
    assert {("T02", "L0", "C2", "short"), ("T12", "L0", "C2", "short")} <= cells
    assert {(c, "L0", "C3", "long") for c in ("T06", "T10", "T11")} <= cells
    assert ("T10", "L1", "Q", "short") in cells
    main = json.loads((ROOT / "configs/evaluation/vqa_split_v3.json").read_text())
    split = pilot.load_split()
    assert set(split["training_request_ids"]) < set(main["training_request_ids"])
    assert len(split["training_request_ids"]) == 20
    check_split(pilot, split)
    check_split(pilot, pilot.load_split("long"), "long")

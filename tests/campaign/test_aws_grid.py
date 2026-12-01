"""The G2 v3 AWS campaign grid matches protocol sections 4 and 7."""

from __future__ import annotations

import itertools
import json
from collections import Counter
from pathlib import Path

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


def test_grid_preflight_settings_and_calibrated_loads() -> None:
    grid = load_grid(GRID)
    assert grid.payload["require_tcp_slow_start_after_idle_off"] is True
    assert grid.payload["verify_rates_mbps"] == [300, 400, 500, 750, 1000]
    assert grid.payload["order_seed"] == 8231
    edge = load_levels(grid.resolve("edge_load_levels_path"))
    assert set(edge) == {"L1"} and edge["L1"].generator == IN_PROCESS
    # Calibrated before the pilot (amendment A8): C3b and one tenant at 187.5 ms.
    c3 = grid.cloud_loads()["C3"]
    assert (c3.workers, c3.working_set_mib, c3.busy_ms, c3.idle_ms) == (2, 512, 20, 0)
    q = grid.tenant_load()
    assert q is not None and (q.tenants, q.think_ms) == (1, 187.5)


def test_frozen_grid_is_the_declared_grid_pinned_to_the_protocol() -> None:
    import hashlib

    frozen_path = ROOT / "configs/campaigns/g2v3_grid.json"
    frozen = json.loads(frozen_path.read_text())
    declared = json.loads(GRID.read_text())
    assert {k: v for k, v in frozen.items() if k != "description"} == {
        k: v for k, v in declared.items() if k != "description"
    }
    protocol = ROOT / "docs/protocols/g2-v3-protocol.md"
    assert (
        frozen["protocol_sha256"] == hashlib.sha256(protocol.read_bytes()).hexdigest()
    )
    grid = load_grid(frozen_path)
    assert grid.expected_attempts()["measured"] == 45_200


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

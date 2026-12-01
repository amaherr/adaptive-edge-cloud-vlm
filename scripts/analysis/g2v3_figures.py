# ruff: noqa: E501  (inline SVG markup strings)
"""Thesis figures for G2 v3 (final analysis), as static SVG with light and dark modes.

  crossover_maps.svg        where edge, cloud and split win: every measured
                            cell (rate x added RTT) per load state, task and
                            crop class, over the frozen r3 model's predicted
                            regions (lossy oracle, all five configurations)
  r3_validation.svg         G3: r3_component predicted vs measured latency on
                            the validation request-cells, per configuration
  g4_regret.svg             G4: mean regret by load state, the r3 selector
                            against always-cloud (the best static policy)
  g5_traces.svg             G5: adaptive, always-cloud and oracle latency per
                            segment of each trace (mean over repetitions)
  bytes_and_server.svg      bytes on the wire and cloud server time per
                            configuration (two charts, one scale each)
  latency_breakdown.svg     measured stage medians in one cell of each win
                            region (training cells)

Every figure has a CSV next to it with the plotted values. Inputs are the
committed records plus git-ignored data: the final-analysis output
(``g2v3_final_analysis.py``) and the r3 training and validation partitions::

    .venv/bin/python scripts/analysis/g2v3_figures.py --analysis <dir> \\
        --partitions <r3 partitions> --output <dir>
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from statistics import mean, median
from typing import Any

from adaptive_vlm.prediction.r2.features import crop_count
from adaptive_vlm.prediction.r3.models import predict
from adaptive_vlm.prediction.r3.units import (
    CONFIGURATIONS,
    UnitInputs,
    crop_class,
    read_training,
    scored_units,
)
from adaptive_vlm.scheduler.configuration import SPEC_BY_ID, ConfigurationId

ROOT = Path(__file__).resolve().parents[2]
R3 = ROOT / "results/g2v3-r3-20261127/candidate/calibration_r3_component.json"
G4 = ROOT / "results/g2v3-g4-20261127/decisions.jsonl.gz"
G5 = ROOT / "results/g2v3-g5-20261128/g5_analysis.json"
FEATURES = ROOT / "configs/g5/g2v3_task_features-{task}.json"

OPTIONS = ("cloud", "edge", "split")
SHORT = {
    "edge/full": "edge",
    "cloud/raw_image": "cloud",
    "distributed/projected/synchronous": "bf16",
    "distributed/projected/bf16_zstd": "bf16+zstd",
    "distributed/projected/int8": "int8",
}
STYLE = """
<style>
svg { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }
.region rect { shape-rendering: crispEdges; }
.surface { fill: #fcfcfb; } .ink { fill: #0b0b0b; } .ink2 { fill: #52514e; }
.muted { fill: #898781; } .grid { stroke: #e1e0d9; stroke-width: 1; }
.axis { stroke: #c3c2b7; stroke-width: 1; } .ring { stroke: #fcfcfb; }
.o-cloud { fill: #2a78d6; stroke: #2a78d6; } .o-edge { fill: #eb6834; stroke: #eb6834; }
.o-split { fill: #1baf7a; stroke: #1baf7a; }
.t-cloud { fill: #2a78d6; } .t-edge { fill: #eb6834; } .t-split { fill: #1baf7a; }
.s-cloud { stroke: #2a78d6; } .s-edge { stroke: #eb6834; } .s-split { stroke: #1baf7a; }
.s-ink { stroke: #52514e; } .f-ink { fill: #52514e; }
.o-ink { fill: #52514e; stroke: #52514e; }
.hollow { fill: #fcfcfb; stroke-width: 2; }
.region { opacity: 0.16; }
@media (prefers-color-scheme: dark) {
  .surface { fill: #1a1a19; } .ink { fill: #f0efec; } .ink2 { fill: #c3c2b7; }
  .grid { stroke: #2c2c2a; } .axis { stroke: #383835; } .ring { stroke: #1a1a19; }
  .o-cloud { fill: #3987e5; stroke: #3987e5; } .o-edge { fill: #d95926; stroke: #d95926; }
  .o-split { fill: #199e70; stroke: #199e70; }
  .t-cloud { fill: #3987e5; } .t-edge { fill: #d95926; } .t-split { fill: #199e70; }
  .s-cloud { stroke: #3987e5; } .s-edge { stroke: #d95926; } .s-split { stroke: #199e70; }
  .s-ink { stroke: #c3c2b7; } .f-ink { fill: #c3c2b7; } .hollow { fill: #1a1a19; }
  .o-ink { fill: #c3c2b7; stroke: #c3c2b7; }
  .region { opacity: 0.22; }
}
</style>"""


def option_of(configuration: str) -> str:
    return SPEC_BY_ID[ConfigurationId(configuration)].option.value


def esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Svg:
    def __init__(self, width: float, height: float, title: str) -> None:
        self.width, self.height = width, height
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.0f} '
            f'{height:.0f}" width="{width:.0f}" height="{height:.0f}" role="img">',
            f"<title>{esc(title)}</title>",
            STYLE,
            f'<rect class="surface" width="{width:.0f}" height="{height:.0f}"/>',
        ]

    def add(self, element: str) -> None:
        self.parts.append(element)

    def text(
        self,
        x: float,
        y: float,
        value: str,
        *,
        cls: str = "ink2",
        size: float = 12,
        anchor: str = "start",
        weight: str = "normal",
        rotate: float | None = None,
    ) -> None:
        transform = f' transform="rotate({rotate} {x:.1f} {y:.1f})"' if rotate else ""
        self.add(
            f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" '
            f'text-anchor="{anchor}" font-weight="{weight}"{transform}>{esc(value)}</text>'
        )

    def line(
        self, x1: float, y1: float, x2: float, y2: float, cls: str = "grid"
    ) -> None:
        self.add(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" class="{cls}"/>'
        )

    def marker(
        self, option: str, x: float, y: float, *, hollow: bool, tip: str, r: float = 5
    ) -> None:
        cls = f"o-{option}" + (" hollow" if hollow else "")
        title = f"<title>{esc(tip)}</title>"
        ring = ' stroke-width="2"' if hollow else ' stroke-width="0"'
        if option == "cloud":
            shape = f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" class="{cls}"{ring}>'
            self.add(shape + title + "</circle>")
        elif option == "edge":
            self.add(
                f'<rect x="{x - r:.1f}" y="{y - r:.1f}" width="{2 * r}" height="{2 * r}" '
                f'rx="1.5" class="{cls}"{ring}>{title}</rect>'
            )
        else:
            points = f"{x:.1f},{y - r - 1:.1f} {x + r + 1:.1f},{y + r:.1f} {x - r - 1:.1f},{y + r:.1f}"
            self.add(
                f'<polygon points="{points}" class="{cls}"{ring}>{title}</polygon>'
            )

    def legend(
        self, x: float, y: float, entries: Sequence[tuple[str, str, bool]]
    ) -> None:
        for option, label, hollow in entries:
            self.marker(option, x + 6, y - 4, hollow=hollow, tip=label)
            self.text(x + 16, y, label, size=12)
            x += 22 + 7.2 * len(label)

    def render(self) -> str:
        return "\n".join([*self.parts, "</svg>"]) + "\n"


def log_scale(lo: float, hi: float, a: float, b: float) -> Callable[[float], float]:
    llo, lhi = math.log10(lo), math.log10(hi)
    return lambda v: a + (math.log10(v) - llo) / (lhi - llo) * (b - a)


def lin_scale(lo: float, hi: float, a: float, b: float) -> Callable[[float], float]:
    return lambda v: a + (v - lo) / (hi - lo) * (b - a)


def nice_ticks(hi: float, count: int = 4) -> list[float]:
    raw = hi / count
    step = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * step:
            step *= m
            break
    return [step * i for i in range(int(hi // step) + 1)]


def write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


# --------------------------------------------------------------------------
# 1. Crossover maps


LOAD_STATES = ("L0/C0", "L1/C0", "L0/C2", "L1/C2", "L0/C3", "L1/C3", "L1/Q")
PANELS = (
    ("short", "two_crop", "Short, two-crop"),
    ("short", "multi_crop", "Short, multi-crop"),
    ("long", "two_crop", "Long, two-crop"),
    ("long", "multi_crop", "Long, multi-crop"),
)


def representative_images() -> dict[tuple[str, str], tuple[int, int, int]]:
    """Median width, height and bytes of each task's two-crop and multi-crop images."""

    out = {}
    for task in ("short", "long"):
        tasks = json.loads(Path(str(FEATURES).format(task=task)).read_text())["tasks"]
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for f in tasks.values():
            groups[crop_class(crop_count(f["image_width"], f["image_height"]))].append(
                f
            )
        for klass, fs in groups.items():
            # The most common geometry in the class, with its median size.
            shapes: dict[tuple[int, int], int] = defaultdict(int)
            for f in fs:
                shapes[(f["image_width"], f["image_height"])] += 1
            width, height = max(shapes, key=lambda s: shapes[s])
            out[(task, klass)] = (
                width,
                height,
                int(median(f["image_bytes"] for f in fs)),
            )
    return out


def crossover_svg(cells: list[dict[str, Any]], out: Path) -> str:
    calibration = json.loads(R3.read_text())
    images = representative_images()
    rate = (4.0, 1250.0)
    rtt = (4.0, 190.0)
    pw, ph, gap_x, gap_y = 200, 128, 26, 34
    left, top = 92, 104
    width = left + 4 * pw + 3 * gap_x + 24
    height = top + len(LOAD_STATES) * (ph + gap_y) + 30
    svg = Svg(width, height, "Crossover maps: where edge, cloud and split win")
    svg.text(
        16,
        24,
        "Where edge, cloud and split win (G2 v3, lossy oracle)",
        cls="ink",
        size=16,
        weight="600",
    )
    svg.text(
        16,
        44,
        "Markers: measured cell winners (hollow = margin CI includes zero). "
        "Shading: the frozen r3 model's predicted winner.",
        size=12,
    )
    svg.legend(
        16,
        66,
        [
            ("cloud", "cloud", False),
            ("edge", "edge", False),
            ("split", "split (any)", False),
            ("cloud", "not outright", True),
        ],
    )
    rows: list[list[Any]] = []
    for r, state in enumerate(LOAD_STATES):
        edge_load, cloud_load = state.split("/")
        y0 = top + r * (ph + gap_y)
        svg.text(
            left - 56,
            y0 + ph / 2 + 4,
            state,
            cls="ink",
            size=13,
            weight="600",
            anchor="middle",
        )
        for c, (task, klass, label) in enumerate(PANELS):
            x0 = left + c * (pw + gap_x)
            if r == 0:
                svg.text(
                    x0 + pw / 2,
                    top - 8,
                    label,
                    cls="ink",
                    size=12,
                    weight="600",
                    anchor="middle",
                )
            sx = log_scale(*rate, x0, x0 + pw)
            sy = log_scale(*rtt, y0 + ph, y0)
            members = [
                m
                for m in cells
                if m["task"] == task
                and m["crop_class"] == klass
                and m["edge_load"] == edge_load
                and m["cloud_load"] == cloud_load
            ]
            supported = any(
                key.startswith("edge/full|" + task + "|" + edge_load + "|" + cloud_load)
                for key in calibration["support"]["combinations"]
            )
            svg.add(
                f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" class="surface"/>'
            )
            if not members:
                svg.line(x0, y0 + ph, x0 + pw, y0 + ph, "axis")
                svg.text(
                    x0 + pw / 2,
                    y0 + ph / 2 + 4,
                    "not measured",
                    cls="muted",
                    size=11,
                    anchor="middle",
                )
                continue
            if supported:
                w_img, h_img, b_img = images[(task, klass)]
                nx, ny = 80, 40
                lr0, lr1 = math.log10(rate[0]), math.log10(rate[1])
                lt0, lt1 = math.log10(rtt[0]), math.log10(rtt[1])
                svg.add('<g class="region">')
                for j in range(ny):
                    lt = lt0 + (j + 0.5) / ny * (lt1 - lt0)
                    row: list[str] = []
                    for i in range(nx):
                        lr = lr0 + (i + 0.5) / nx * (lr1 - lr0)
                        inputs = UnitInputs(
                            "map",
                            "map",
                            "map",
                            task,
                            edge_load,
                            cloud_load,
                            w_img,
                            h_img,
                            b_img,
                            10**lr * 1e6,
                            10**lt,
                        )
                        totals = {
                            cfg: predict(calibration, inputs, cfg)["total"]
                            for cfg in CONFIGURATIONS
                        }
                        best = min((v, k) for k, v in totals.items() if v is not None)
                        row.append(option_of(best[1]))
                    ya = sy(10 ** (lt0 + (j + 1) / ny * (lt1 - lt0)))
                    yb = sy(10 ** (lt0 + j / ny * (lt1 - lt0)))
                    start = 0
                    for i in range(1, nx + 1):
                        if i == nx or row[i] != row[start]:
                            xa = sx(10 ** (lr0 + start / nx * (lr1 - lr0)))
                            xb = sx(10 ** (lr0 + i / nx * (lr1 - lr0)))
                            svg.add(
                                f'<rect x="{xa:.1f}" y="{ya:.1f}" '
                                f'width="{xb - xa:.1f}" height="{yb - ya + 0.2:.1f}" '
                                f'class="t-{row[start]}"/>'
                            )
                            start = i
                svg.add("</g>")
            for tick in (10, 100, 1000):
                svg.line(sx(tick), y0, sx(tick), y0 + ph)
            for tick in (10, 100):
                svg.line(x0, sy(tick), x0 + pw, sy(tick))
            svg.line(x0, y0 + ph, x0 + pw, y0 + ph, "axis")
            svg.line(x0, y0, x0, y0 + ph, "axis")
            if r == len(LOAD_STATES) - 1 or (task == "long" and state == "L0/C3"):
                for tick, txt in ((10, "10"), (100, "100"), (1000, "1000")):
                    svg.text(
                        sx(tick),
                        y0 + ph + 14,
                        txt,
                        cls="muted",
                        size=10,
                        anchor="middle",
                    )
                svg.text(
                    x0 + pw / 2,
                    y0 + ph + 27,
                    "rate (Mb/s)",
                    cls="muted",
                    size=10,
                    anchor="middle",
                )
            if c == 0:
                for tick in (10, 100):
                    svg.text(
                        x0 - 4,
                        sy(tick) + 3,
                        str(tick),
                        cls="muted",
                        size=10,
                        anchor="end",
                    )
                svg.text(
                    x0 - 22,
                    y0 + ph / 2,
                    "RTT (ms)",
                    cls="muted",
                    size=10,
                    anchor="middle",
                    rotate=-90,
                )
            for m in members:
                option = m["lossy_option"]
                margin = m["lossy_margin_ms"] or 0.0
                tip = (
                    f"{m['cell']} ({m['split']}): {m['rate_mbps']:g} Mb/s, "
                    f"{m['added_rtt_ms']:g} ms; winner {SHORT[m['lossy_winner']]}, "
                    f"margin {margin:.0f} ms over {SHORT.get(m['lossy_runner_up'] or '', '-')}"
                )
                svg.marker(
                    option,
                    sx(m["rate_mbps"]),
                    sy(max(m["added_rtt_ms"], rtt[0] * 1.05)),
                    hollow=not m["lossy_outright"],
                    tip=tip,
                    r=4,
                )
                rows.append(
                    [
                        m["cell"],
                        m["split"],
                        m["rate_mbps"],
                        m["added_rtt_ms"],
                        m["task"],
                        m["crop_class"],
                        state,
                        m["lossy_winner"],
                        m["lossy_option"],
                        m["lossy_outright"],
                        round(margin, 1),
                        m["lossless_winner"],
                        m["lossless_option"],
                        m["lossless_outright"],
                    ]
                )
    write_csv(
        out.with_suffix(".csv"),
        [
            "cell",
            "split",
            "rate_mbps",
            "added_rtt_ms",
            "task",
            "crop_class",
            "load_state",
            "lossy_winner",
            "lossy_option",
            "lossy_outright",
            "lossy_margin_ms",
            "lossless_winner",
            "lossless_option",
            "lossless_outright",
        ],
        rows,
    )
    return svg.render()


# --------------------------------------------------------------------------
# 2. r3 validation: predicted vs measured


def r3_validation_svg(partitions: Path, out: Path) -> str:
    audit = json.loads((partitions / "partition_audit.json").read_text())
    units = scored_units(
        partitions / "validation_inputs.jsonl",
        Path(audit["sealed_validation_path"]).read_bytes().splitlines(),
    )
    observed = {
        (u.inputs.request_id, u.inputs.cell_id, u.configuration): u.targets["e2e"]
        for u in units
    }
    records = []
    path = ROOT / "results/g2v3-r3-20261127/candidate/validation_predictions.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            r = json.loads(line)
            if r["model"] == "r3_component":
                key = (r["request_id"], r["cell_id"], r["configuration"])
                records.append(
                    (
                        r["configuration"],
                        r["task"],
                        r["prediction"]["total"],
                        observed[key],
                    )
                )
    pw, ph, gap = 170, 170, 34
    left, top = 64, 76
    width = left + 5 * pw + 4 * gap + 40
    height = top + ph + 56
    svg = Svg(width, height, "r3 predicted vs measured latency, G3 validation")
    svg.text(
        16,
        24,
        "r3_component: predicted vs measured latency (G3 validation, 3,300 request-cells)",
        cls="ink",
        size=16,
        weight="600",
    )
    svg.text(
        16,
        44,
        "Each point is one request-cell; the diagonal is a perfect prediction. Log scales.",
        size=12,
    )
    lo, hi = 150.0, 6000.0
    for c, configuration in enumerate(CONFIGURATIONS):
        x0 = left + c * (pw + gap)
        option = option_of(configuration)
        sx = log_scale(lo, hi, x0, x0 + pw)
        sy = log_scale(lo, hi, top + ph, top)
        svg.text(
            x0 + pw / 2,
            top - 10,
            SHORT[configuration],
            cls="ink",
            size=13,
            weight="600",
            anchor="middle",
        )
        for tick in (300, 1000, 3000):
            svg.line(sx(tick), top, sx(tick), top + ph)
            svg.line(x0, sy(tick), x0 + pw, sy(tick))
            svg.text(
                sx(tick),
                top + ph + 14,
                f"{tick:,}",
                cls="muted",
                size=10,
                anchor="middle",
            )
            if c == 0:
                svg.text(
                    x0 - 4,
                    sy(tick) + 3,
                    f"{tick:,}",
                    cls="muted",
                    size=10,
                    anchor="end",
                )
        svg.line(x0, top + ph, x0 + pw, top + ph, "axis")
        svg.line(x0, top, x0, top + ph, "axis")
        svg.add(
            f'<line x1="{sx(lo):.1f}" y1="{sy(lo):.1f}" x2="{sx(hi):.1f}" y2="{sy(hi):.1f}" class="s-ink" stroke-width="1" stroke-dasharray="3 3"/>'
        )
        pts = [(p, o) for cfg, _t, p, o in records if cfg == configuration]
        for p, o in pts:
            svg.add(
                f'<circle cx="{sx(o):.1f}" cy="{sy(p):.1f}" r="1.6" class="o-{option}" stroke-width="0" opacity="0.5"/>'
            )
        ape = sorted(100 * abs(p - o) / o for p, o in pts)
        svg.text(
            x0 + 6,
            top + 14,
            f"median {ape[len(ape) // 2]:.1f}%, P90 {ape[int(0.9 * len(ape))]:.1f}%",
            size=10,
        )
    svg.text(
        left + (5 * pw + 4 * gap) / 2,
        top + ph + 34,
        "measured latency (ms)",
        cls="muted",
        size=11,
        anchor="middle",
    )
    svg.text(
        18,
        top + ph / 2,
        "predicted (ms)",
        cls="muted",
        size=11,
        anchor="middle",
        rotate=-90,
    )
    write_csv(
        out.with_suffix(".csv"),
        ["configuration", "task", "predicted_ms", "measured_ms"],
        records,
    )
    return svg.render()


# --------------------------------------------------------------------------
# 3. G4 regret by load state


def g4_svg(out: Path) -> str:
    groups: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    with gzip.open(G4, "rt", encoding="utf-8") as handle:
        for line in handle:
            r = json.loads(line)
            if not r["complete"]:
                continue
            for policy in ("selector", "always_cloud"):
                groups[r["load_state"]][policy].append(r["regret"][policy]["regret_ms"])
    states = [s for s in LOAD_STATES if s in groups]
    rows = [[s, p, len(v), mean(v)] for s in states for p, v in groups[s].items()]
    left, top, pw, ph = 70, 76, 620, 260
    svg = Svg(left + pw + 40, top + ph + 60, "G4 mean regret by load state")
    svg.text(
        16,
        24,
        "G4: mean regret against the measured oracle, by load state",
        cls="ink",
        size=16,
        weight="600",
    )
    svg.text(
        16,
        44,
        "Evaluation cells E01-E06, 660 request-cells. The selector is the frozen r3 over all five configurations.",
        size=12,
    )
    svg.legend(
        16,
        64,
        [
            ("split", "r3 selector", False),
            ("cloud", "always-cloud (best static)", False),
        ],
    )
    hi = max(v for _s, _p, _n, v in rows) * 1.1
    sy = lin_scale(0, hi, top + ph, top)
    for tick in nice_ticks(hi):
        svg.line(left, sy(tick), left + pw, sy(tick))
        svg.text(
            left - 6, sy(tick) + 4, f"{tick:g}", cls="muted", size=10, anchor="end"
        )
    band = pw / len(states)
    bar = min(26, band / 3)
    for i, state in enumerate(states):
        cx = left + band * (i + 0.5)
        for k, (policy, option) in enumerate(
            (("selector", "split"), ("always_cloud", "cloud"))
        ):
            value = mean(groups[state][policy])
            x = cx - bar - 1 + k * (bar + 2)
            y = sy(value)
            svg.add(
                f'<path d="M{x:.1f},{top + ph:.1f} V{y + 4:.1f} q0,-4 4,-4 h{bar - 8:.1f} q4,0 4,4 V{top + ph:.1f} Z" '
                f'class="t-{option}"><title>{state}: {policy.replace("_", "-")} {value:.1f} ms</title></path>'
            )
            svg.text(
                x + bar / 2, y - 4, f"{value:.0f}", cls="ink2", size=10, anchor="middle"
            )
        svg.text(cx, top + ph + 16, state, cls="ink2", size=11, anchor="middle")
    svg.line(left, top + ph, left + pw, top + ph, "axis")
    svg.text(
        18,
        top + ph / 2,
        "mean regret (ms)",
        cls="muted",
        size=11,
        anchor="middle",
        rotate=-90,
    )
    write_csv(
        out.with_suffix(".csv"),
        ["load_state", "policy", "request_cells", "mean_regret_ms"],
        rows,
    )
    return svg.render()


# --------------------------------------------------------------------------
# 4. G5 traces


TRACES = (
    ("cloud", "Cloud-load steps (E03, short)"),
    ("task", "Task switches (E04, L0/C3)"),
    ("rate", "Rate ramp, long at L0/C3: E01 20 to G01 1,000 Mb/s"),
    ("mixed", "Edge and cloud load (E05, short)"),
)


def g5_svg(out: Path) -> str:
    segments = json.loads(G5.read_text())["by_segment"]
    by_trace: dict[str, dict[int, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    labels: dict[tuple[str, int], str] = {}
    for name, s in segments.items():
        trace, rest = name.split("-s", 1)
        index = int(rest.split("-", 1)[0])
        cell = rest.split("-", 1)[1].rsplit("-r", 1)[0]
        labels[(trace, index)] = cell
        for series, key in (
            ("adaptive", "adaptive_mean_ms"),
            ("always-cloud", "best_static_mean_ms"),
            ("oracle", "oracle_mean_ms"),
        ):
            by_trace[trace][index][series].append(s[key])
    pw, ph, gap_x, gap_y = 330, 170, 70, 84
    left, top = 70, 100
    svg = Svg(
        left + 2 * pw + gap_x + 30,
        top + 2 * (ph + gap_y),
        "G5 traces: adaptive, always-cloud and oracle latency",
    )
    svg.text(
        16,
        24,
        "G5: live adaptive policy along each trace (mean over 3 repetitions)",
        cls="ink",
        size=16,
        weight="600",
    )
    series_style = (
        ("adaptive", "split", ""),
        ("always-cloud", "cloud", ""),
        ("oracle", "ink", ' stroke-dasharray="4 3"'),
    )
    x = 16
    for label, option, dash in series_style:
        svg.add(
            f'<line x1="{x}" y1="50" x2="{x + 22}" y2="50" class="s-{option}" stroke-width="2"{dash}/>'
        )
        svg.text(x + 28, 54, label, size=12)
        x += 40 + 7.2 * len(label)
    rows = []
    for t, (trace, title) in enumerate(TRACES):
        x0 = left + (t % 2) * (pw + gap_x)
        y0 = top + (t // 2) * (ph + gap_y)
        points = by_trace[trace]
        indices = sorted(points)
        hi = max(mean(v) for p in points.values() for v in p.values()) * 1.12
        sx = lin_scale(-0.4, len(indices) - 0.6, x0, x0 + pw)
        sy = lin_scale(0, hi, y0 + ph, y0)
        svg.text(x0, y0 - 12, title, cls="ink", size=13, weight="600")
        for tick in nice_ticks(hi):
            svg.line(x0, sy(tick), x0 + pw, sy(tick))
            svg.text(
                x0 - 6, sy(tick) + 4, f"{tick:,.0f}", cls="muted", size=10, anchor="end"
            )
        svg.line(x0, y0 + ph, x0 + pw, y0 + ph, "axis")
        for i in indices:
            cell = labels[(trace, i)]
            short = (
                cell.split("-")[0]
                if trace == "rate"
                else cell.replace("-long", " long").replace("-", " ")
            )
            svg.text(sx(i), y0 + ph + 14, short, cls="muted", size=9, anchor="middle")
        for label, option, dash in series_style:
            path = " ".join(
                f"{'M' if k == 0 else 'L'}{sx(i):.1f},{sy(mean(points[i][label])):.1f}"
                for k, i in enumerate(indices)
            )
            svg.add(
                f'<path d="{path}" fill="none" class="s-{option}" stroke-width="2"{dash}/>'
            )
            for i in indices:
                value = mean(points[i][label])
                svg.add(
                    f'<circle cx="{sx(i):.1f}" cy="{sy(value):.1f}" r="4" class="o-{option} ring" stroke-width="2">'
                    f"<title>{trace} segment {i} ({labels[(trace, i)]}): {label} {value:.0f} ms</title></circle>"
                )
                rows.append([trace, i, labels[(trace, i)], label, round(value, 1)])
        if t % 2 == 0:
            svg.text(
                x0 - 46,
                y0 + ph / 2,
                "latency (ms)",
                cls="muted",
                size=11,
                anchor="middle",
                rotate=-90,
            )
    write_csv(
        out.with_suffix(".csv"), ["trace", "segment", "cell", "series", "mean_ms"], rows
    )
    return svg.render()


# --------------------------------------------------------------------------
# 5. Bytes on the wire and cloud server time


def bytes_server_svg(configurations: dict[str, Any], out: Path) -> str:
    left, top, pw, ph, gap = 120, 84, 330, 200, 120
    svg = Svg(
        left + 2 * pw + gap + 30,
        top + ph + 70,
        "Bytes on the wire and cloud server time per configuration",
    )
    svg.text(
        16,
        24,
        "What each configuration costs: bytes on the wire and cloud server time",
        cls="ink",
        size=16,
        weight="600",
    )
    svg.text(
        16,
        44,
        "Medians over all successful G2 v3 attempts, short task (multi-crop images).",
        size=12,
    )
    rows = []
    # Left: megabytes per request (horizontal bars).
    sx = lin_scale(0, 3.2, left, left + pw)
    svg.text(
        left,
        top - 14,
        "Request + response bytes (MB)",
        cls="ink",
        size=13,
        weight="600",
    )
    for tick in (0, 1, 2, 3):
        svg.line(sx(tick), top, sx(tick), top + ph)
        svg.text(
            sx(tick), top + ph + 14, str(tick), cls="muted", size=10, anchor="middle"
        )
    band = ph / len(CONFIGURATIONS)
    for i, configuration in enumerate(CONFIGURATIONS):
        stat = configurations[configuration]["by_task_and_crop_class"][
            "short|multi_crop"
        ]
        mb = stat["wire_bytes"]["median"] / 1e6
        y = top + band * i + band * 0.2
        h = band * 0.6
        option = option_of(configuration)
        svg.text(
            left - 8,
            y + h / 2 + 4,
            SHORT[configuration],
            cls="ink2",
            size=11,
            anchor="end",
        )
        if mb > 0:
            svg.add(
                f'<rect x="{left}" y="{y:.1f}" width="{max(sx(mb) - left, 1):.1f}" height="{h:.1f}" rx="2" class="t-{option}"><title>{SHORT[configuration]}: {mb:.3f} MB</title></rect>'
            )
        svg.text(
            sx(mb) + 6,
            y + h / 2 + 4,
            f"{mb:.2f} MB" if mb else "0 (local)",
            cls="ink2",
            size=10,
        )
        rows.append([configuration, "wire_bytes_mb", "short|multi_crop", round(mb, 4)])
    svg.line(left, top, left, top + ph, "axis")
    # Right: cloud server time by cloud load (grouped bars, one scale).
    x0 = left + pw + gap
    loads = ("C0", "Q", "C2", "C3")
    remote = [c for c in CONFIGURATIONS if c != "edge/full"]
    values = {
        (c, load): configurations[c]["by_task_and_cloud_load"][f"short|{load}"][
            "server_ms"
        ]["median"]
        for c in remote
        for load in loads
    }
    hi = max(values.values()) * 1.1
    sy = lin_scale(0, hi, top + ph, top)
    svg.text(
        x0,
        top - 14,
        "Cloud server time per request (ms), by cloud load",
        cls="ink",
        size=13,
        weight="600",
    )
    for tick in nice_ticks(hi):
        svg.line(x0, sy(tick), x0 + pw, sy(tick))
        svg.text(
            x0 - 6, sy(tick) + 4, f"{tick:,.0f}", cls="muted", size=10, anchor="end"
        )
    group = pw / len(loads)
    bar = (group * 0.8) / len(remote)
    for g, load in enumerate(loads):
        for k, configuration in enumerate(remote):
            value = values[(configuration, load)]
            x = x0 + g * group + group * 0.1 + k * bar
            y = sy(value)
            option = option_of(configuration)
            svg.add(
                f'<rect x="{x + 1:.1f}" y="{y:.1f}" width="{bar - 2:.1f}" height="{top + ph - y:.1f}" rx="2" class="t-{option}"><title>{SHORT[configuration]} at {load}: {value:.0f} ms</title></rect>'
            )
            rows.append([configuration, "server_ms", f"short|{load}", round(value, 1)])
        svg.text(
            x0 + g * group + group / 2,
            top + ph + 14,
            load,
            cls="ink2",
            size=11,
            anchor="middle",
        )
    svg.line(x0, top + ph, x0 + pw, top + ph, "axis")
    svg.text(
        x0,
        top + ph + 34,
        "Bars per load, left to right: cloud, bf16, bf16+zstd, int8 (splits share a colour).",
        cls="muted",
        size=10,
    )
    write_csv(
        out.with_suffix(".csv"), ["configuration", "measure", "group", "value"], rows
    )
    return svg.render()


# --------------------------------------------------------------------------
# 6. Latency breakdown in one cell of each win region


BREAKDOWN_CELLS = (
    ("T11-L0", "two_crop", "Cloud wins: 1 Gb/s, no load, short, two-crop"),
    (
        "T02-L0-C3",
        "multi_crop",
        "Edge wins: 15 Mb/s, heavy cloud load (C3), short, multi-crop",
    ),
    ("T11-L0-long-C3", "two_crop", "Split wins: 1 Gb/s, C3, long task, two-crop"),
)
STAGES = (
    ("edge", "edge compute"),
    ("coding", "coding"),
    ("transport", "network"),
    ("server", "cloud server"),
    ("residual", "client other"),
)


def breakdown_svg(partitions: Path, out: Path) -> str:
    units = read_training(partitions / "training.jsonl")
    medians: dict[tuple[str, str, str], dict[str, float]] = {}
    groups: dict[tuple[str, str, str], list[dict[str, float]]] = defaultdict(list)
    for u in units:
        if u.successes:
            groups[(u.inputs.cell_id, u.inputs.crop_class, u.configuration)].append(
                u.targets
            )
    for key, targets in groups.items():
        medians[key] = {
            s: median(t[s] for t in targets) for s, _ in (*STAGES, ("e2e", ""))
        }
    left, top, pw = 110, 96, 620
    band, gap_p = 22, 54
    height = top + len(BREAKDOWN_CELLS) * (len(CONFIGURATIONS) * band + gap_p) + 20
    svg = Svg(left + pw + 120, height, "Latency breakdown by stage in three cells")
    svg.text(
        16,
        24,
        "Where the time goes: measured stage medians in one cell of each win region",
        cls="ink",
        size=16,
        weight="600",
    )
    svg.text(
        16,
        44,
        "Training cells; stages from the r3 targets. Bars stack in pipeline order; the total is the request-cell median latency.",
        size=12,
    )
    # Stage colours: a sequential blue ramp (pipeline order), separated by 2px gaps.
    ramp = ("#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b")
    x = 16
    for (_stage, label), colour in zip(STAGES, ramp, strict=True):
        svg.add(f'<rect x="{x}" y="58" width="12" height="12" rx="2" fill="{colour}"/>')
        svg.text(x + 17, 69, label, size=12)
        x += 30 + 7.0 * len(label)
    rows = []
    y = top
    for cell, klass, title in BREAKDOWN_CELLS:
        totals = [medians[(cell, klass, c)]["e2e"] for c in CONFIGURATIONS]
        hi = max(totals) * 1.08
        sx = lin_scale(0, hi, left, left + pw)
        svg.text(16, y + 4, title, cls="ink", size=13, weight="600")
        y += 14
        for c, configuration in enumerate(CONFIGURATIONS):
            m = medians[(cell, klass, configuration)]
            yy = y + c * band
            svg.text(
                left - 8,
                yy + band / 2 + 4,
                SHORT[configuration],
                cls="ink2",
                size=11,
                anchor="end",
            )
            x = left
            for (stage, label), colour in zip(STAGES, ramp, strict=True):
                value = max(m[stage], 0.0)
                w = sx(value) - left
                if w >= 0.5:
                    svg.add(
                        f'<rect x="{x:.1f}" y="{yy + 3:.1f}" width="{max(w - 2, 0.5):.1f}" height="{band - 6}" fill="{colour}"><title>{SHORT[configuration]} {label}: {value:.0f} ms</title></rect>'
                    )
                x += w
                rows.append([cell, klass, configuration, stage, round(m[stage], 1)])
            svg.text(
                sx(m["e2e"]) + 6,
                yy + band / 2 + 4,
                f"{m['e2e']:,.0f} ms",
                cls="ink2",
                size=10,
            )
            rows.append([cell, klass, configuration, "end_to_end", round(m["e2e"], 1)])
        y += len(CONFIGURATIONS) * band + gap_p - 14
    write_csv(
        out.with_suffix(".csv"),
        ["cell", "crop_class", "configuration", "stage", "median_ms"],
        rows,
    )
    return svg.render()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--partitions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cells = json.loads((args.analysis / "crossover.json").read_text())
    configurations = json.loads((args.analysis / "configurations.json").read_text())
    figures: dict[str, Callable[[Path], str]] = {
        "crossover_maps.svg": lambda p: crossover_svg(cells, p),
        "r3_validation.svg": lambda p: r3_validation_svg(args.partitions, p),
        "g4_regret.svg": g4_svg,
        "g5_traces.svg": g5_svg,
        "bytes_and_server.svg": lambda p: bytes_server_svg(configurations, p),
        "latency_breakdown.svg": lambda p: breakdown_svg(args.partitions, p),
    }
    for name, draw in figures.items():
        path = args.output / name
        path.write_text(draw(path), encoding="utf-8")
        print("wrote", path)


if __name__ == "__main__":
    main()

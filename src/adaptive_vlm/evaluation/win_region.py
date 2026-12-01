"""Win-region simulator for G2 v3 scenario design (gate W1).

Predicts each configuration's end-to-end latency for a declared scenario from
the frozen r2 component terms (edge stage, cloud server, network, residual;
r2 specification section 4) and extends them, with stated assumptions, to the
factors G2 v3 adds:

- **Warm connections.** The cold network term is ``a + b * phi`` with
  ``phi = 2 RTT + slow-start transfer`` (``network_phi_ms``). A persistent,
  pre-warmed connection skips the handshake and slow start, so its term is
  ``a + b * (RTT + bytes / rate)``.
- **Long task under cloud load.** The pilot measured the long task at C0 only.
  Under C2 the long server time is its C0 time plus the short task's C2
  penalty plus the extra decode tokens times the measured per-token decode
  slowdown at C2.
- **C3.** Defined by a target (G2 v3 protocol section 4.3): the added cloud
  penalty is a multiple ``m`` of C2's, for every remote configuration and
  task. ``m`` is solved from the target ratio of the short-task
  ``cloud/raw_image`` server time to its C0 time. The edge is unaffected.
- **Payload codecs.** A configuration may override the split payload size and
  add encode plus decode time, using another configuration's measured terms.

Scenarios are system targets only (rate, RTT, loads, task, crop class).
Nothing here reads which configuration won a G2 v3 cell.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from statistics import median
from typing import Any

from adaptive_vlm.models.moondream.geometry import crop_class, crop_count
from adaptive_vlm.prediction.r2.features import network_phi_ms

EDGE = "edge/full"
CLOUD = "cloud/raw_image"
SYNC = "distributed/projected/synchronous"
FIRST = "distributed/projected/prompt_first"
INT8 = "distributed/projected/int8"
OPTIONS = ("edge", "cloud", "split")
SPLIT_BASES = (SYNC, FIRST, INT8)


@dataclass(frozen=True)
class Configuration:
    """One configuration and the measured terms it is predicted from."""

    id: str
    option: str
    lossless: bool
    base: str
    payload_bytes: float | None = None
    codec_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.option not in OPTIONS:
            raise ValueError(f"unknown option {self.option}")
        if self.payload_bytes is not None and self.base not in SPLIT_BASES:
            raise ValueError("only split configurations take a payload override")
        if self.codec_ms < 0:
            raise ValueError("codec time must be non-negative")


PILOT_CONFIGURATIONS = (
    Configuration(EDGE, "edge", True, EDGE),
    Configuration(CLOUD, "cloud", True, CLOUD),
    Configuration(SYNC, "split", True, SYNC),
    Configuration(FIRST, "split", True, FIRST),
    Configuration(INT8, "split", False, INT8),
)


def g2v3_configurations(
    compact_bytes: float = 150_000.0, compact_codec_ms: float = 10.0
) -> tuple[Configuration, ...]:
    """The G2 v3 configurations that scenario design can predict.

    ``bf16_zstd`` and ``cloud/jpeg_lossy`` need transport and codec-screen
    measurements and are left out. The compact codec is the protocol's
    at-most-150 KB lossy payload with an assumed codec time, predicted from the
    int8 terms.
    """

    return (
        Configuration(EDGE, "edge", True, EDGE),
        Configuration(CLOUD, "cloud", True, CLOUD),
        Configuration(SYNC, "split", True, SYNC),
        Configuration(INT8, "split", False, INT8),
        Configuration(
            "distributed/projected/compact150",
            "split",
            False,
            INT8,
            payload_bytes=compact_bytes,
            codec_ms=compact_codec_ms,
        ),
    )


@dataclass(frozen=True)
class Request:
    request_id: str
    width: int
    height: int
    image_bytes: int

    @property
    def crops(self) -> int:
        return crop_count(self.height, self.width)

    @property
    def crop_class(self) -> str:
        return crop_class(self.crops)


@dataclass(frozen=True)
class Scenario:
    """System targets of one cell; RTT is the added RTT plus the base RTT."""

    condition_id: str
    rate_mbps: float
    added_rtt_ms: float
    edge_load: str
    cloud_load: str
    task: str
    warm: bool
    base_rtt_ms: float = 0.25

    def __post_init__(self) -> None:
        if self.rate_mbps <= 0 or self.added_rtt_ms < 0 or self.base_rtt_ms < 0:
            raise ValueError("invalid link")
        if self.edge_load not in ("L0", "L1"):
            raise ValueError(f"unknown edge load {self.edge_load}")
        if self.cloud_load not in ("C0", "C2", "C3"):
            raise ValueError(f"cannot predict cloud load {self.cloud_load}")
        if self.task not in ("short", "long"):
            raise ValueError(f"unknown task {self.task}")

    @property
    def uplink_bps(self) -> float:
        return self.rate_mbps * 1e6

    @property
    def rtt_ms(self) -> float:
        return self.added_rtt_ms + self.base_rtt_ms

    @property
    def load_state(self) -> str:
        return f"{self.edge_load}/{self.cloud_load}"


@dataclass(frozen=True)
class LoadModel:
    """Measured decode inputs and the C3 penalty multiple."""

    decode_slowdown_ms: Mapping[str, float]
    short_tokens: float
    long_tokens: float
    c3_multiple: float = 2.0

    def __post_init__(self) -> None:
        if self.c3_multiple < 1:
            raise ValueError("C3 must add at least C2's penalty")
        if self.long_tokens < self.short_tokens:
            raise ValueError("the long task decodes more tokens than the short")


def _key(*parts: str) -> str:
    return "|".join(parts)


def _line(terms: Mapping[str, Sequence[float]], key: str, crops: int) -> float:
    if key not in terms:
        raise KeyError(f"no calibration term {key}")
    a, b = terms[key]
    return float(a) + float(b) * crops


@dataclass(frozen=True)
class Simulator:
    calibration: Mapping[str, Any]
    load: LoadModel

    def server_ms(self, base: str, task: str, cloud_load: str, crops: int) -> float:
        terms = self.calibration["server"]
        if cloud_load == "C0":
            return _line(terms, _key(base, task, "C0"), crops)
        c0 = self.server_ms(base, task, "C0", crops)
        if task == "short":
            c2 = _line(terms, _key(base, "short", "C2"), crops)
        else:
            short_penalty = self.server_ms(base, "short", "C2", crops) - self.server_ms(
                base, "short", "C0", crops
            )
            extra = self.load.long_tokens - self.load.short_tokens
            c2 = c0 + short_penalty + extra * self.load.decode_slowdown_ms[base]
        if cloud_load == "C2":
            return c2
        return c0 + self.load.c3_multiple * (c2 - c0)

    def payload_bytes(self, configuration: Configuration, request: Request) -> float:
        sizes = self.calibration["request_bytes"]
        if configuration.base == CLOUD:
            return request.image_bytes + float(sizes[CLOUD]["framing"])
        if configuration.payload_bytes is not None:
            return configuration.payload_bytes
        return float(sizes[configuration.base]["bytes"])

    def network_ms(
        self, configuration: Configuration, request: Request, scenario: Scenario
    ) -> float:
        payload = self.payload_bytes(configuration, request)
        if scenario.warm:
            phi = scenario.rtt_ms + payload * 8000.0 / scenario.uplink_bps
        else:
            phi = network_phi_ms(
                payload,
                scenario.uplink_bps,
                scenario.rtt_ms,
                float(self.calibration["initial_window_bytes"]),
            )
        a, b = self.calibration["network"][configuration.base]
        return float(a) + float(b) * phi

    def predict(
        self, configuration: Configuration, request: Request, scenario: Scenario
    ) -> dict[str, float]:
        """Component prediction (ms) of one request in one scenario."""

        crops = request.crops
        base = configuration.base
        edge = server = network = 0.0
        if base == EDGE:
            edge = _line(
                self.calibration["edge"],
                _key(EDGE, scenario.task, scenario.edge_load),
                crops,
            )
        elif base in SPLIT_BASES:
            edge = (
                _line(
                    self.calibration["edge"], _key(base, "*", scenario.edge_load), crops
                )
                + configuration.codec_ms
            )
        if base != EDGE:
            server = self.server_ms(base, scenario.task, scenario.cloud_load, crops)
            network = self.network_ms(configuration, request, scenario)
        residual = float(self.calibration["residual"][_key(base, scenario.edge_load)])
        total = edge + server + network + residual
        if not math.isfinite(total) or total <= 0:
            raise ValueError(f"non-positive prediction for {configuration.id}")
        return {
            "total": total,
            "edge": edge,
            "server": server,
            "network": network,
            "residual": residual,
        }


def solve_c3_multiple(
    calibration: Mapping[str, Any], target_ratio: float, crops: int
) -> float:
    """m such that cloud short server time at C3 is ``target_ratio`` x C0."""

    terms = calibration["server"]
    c0 = _line(terms, _key(CLOUD, "short", "C0"), crops)
    c2 = _line(terms, _key(CLOUD, "short", "C2"), crops)
    if c2 <= c0:
        raise ValueError("C2 adds no cloud penalty")
    return (target_ratio * c0 - c0) / (c2 - c0)


@dataclass(frozen=True)
class CellPrediction:
    scenario: Scenario
    crop_class: str
    requests: int
    medians: dict[str, float]
    configurations: tuple[Configuration, ...]

    def _ranked(
        self, lossless_only: bool, allowed: Collection[str] | None
    ) -> list[tuple[float, Configuration]]:
        return sorted(
            (
                (self.medians[c.id], c)
                for c in self.configurations
                if (c.lossless or not lossless_only)
                and (allowed is None or c.id in allowed)
            ),
            key=lambda item: item[0],
        )

    def outcome(
        self, lossless_only: bool = False, allowed: Collection[str] | None = None
    ) -> dict[str, Any]:
        """Winner, best configuration of another option, and the margin.

        ``lossless_only`` keeps lossless configurations; ``allowed``, when
        given, keeps only those configuration IDs.
        """

        ranked = self._ranked(lossless_only, allowed)
        best_value, best = ranked[0]
        runner_value, runner = next(
            (v, c) for v, c in ranked[1:] if c.option != best.option
        )
        return {
            "winner": best.id,
            "winner_option": best.option,
            "winner_lossless": best.lossless,
            "runner_up": runner.id,
            "runner_up_option": runner.option,
            "winner_ms": best_value,
            "runner_up_ms": runner_value,
            "margin_ms": runner_value - best_value,
        }


def predict_cell(
    simulator: Simulator,
    scenario: Scenario,
    requests: Iterable[Request],
    configurations: Sequence[Configuration],
    crop_class_name: str = "all",
) -> CellPrediction:
    """Per configuration, the median over the cell's requests."""

    members = list(requests)
    if not members:
        raise ValueError("a cell needs requests")
    medians = {
        c.id: median(simulator.predict(c, r, scenario)["total"] for r in members)
        for c in configurations
    }
    return CellPrediction(
        scenario, crop_class_name, len(members), medians, tuple(configurations)
    )


def margin_threshold_ms(
    outcome: Mapping[str, Any],
    p90_ape: Mapping[str, float],
    *,
    error_multiple: float = 3.0,
    floor_ms: float = 50.0,
) -> float:
    """The scenario-design rule: 3x the predictor's P90 error, and at least 50 ms.

    The P90 error is the validation P90 absolute percentage error of each of
    the two configurations applied to its predicted latency; the larger one
    counts.
    """

    error = max(
        p90_ape[outcome["winner"]] / 100.0 * float(outcome["winner_ms"]),
        p90_ape[outcome["runner_up"]] / 100.0 * float(outcome["runner_up_ms"]),
    )
    return max(error_multiple * error, floor_ms)

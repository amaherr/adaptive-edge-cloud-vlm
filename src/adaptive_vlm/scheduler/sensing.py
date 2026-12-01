"""Live state sensing for the G5 adaptive policy (amendment A4).

The adaptive policy may not read the experiment's load labels. Before each
decision it senses:

- **cloud load** from the server's own GPU telemetry, which the health
  response carries (the server's cached background sample): C2 when the GPU
  power is at or above a threshold fixed on training data. G2 v3 adds ordered
  rules for further levels (C3, the tenant load Q), each a threshold on one
  sensed cloud reading, checked before the C2 power rule;
- **cloud queue and tenant load**: the server's model-request queue length,
  the number of processes computing on the cloud GPU (the server, load
  workers and tenants) and its used memory (resident tenant models);
- **edge load** from a short timing probe on the edge GPU: L1 when the probe
  takes at least a threshold fixed by the pilot rule;
- **network** uplink goodput and RTT from the latest periodic active probe
  (the pre-segment measurement), never from the experiment's nominal values.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from adaptive_vlm.timing import perf_counter_ns

# Cloud readings a level rule may test, by their server-state names.
CLOUD_READINGS = (
    "gpu_power_w",
    "gpu_utilization_percent",
    "gpu_memory_used_mib",
    "gpu_compute_processes",
    "queue_length",
)
CLOUD_RULE_LEVELS = ("C2", "C3", "Q")


@dataclass(frozen=True)
class CloudLevelRule:
    """``level`` when the sensed ``reading`` is at or above ``threshold``."""

    level: str
    reading: str
    threshold: float

    def __post_init__(self) -> None:
        if self.level not in CLOUD_RULE_LEVELS:
            raise ValueError(f"cloud rule level must be one of {CLOUD_RULE_LEVELS}")
        if self.reading not in CLOUD_READINGS:
            raise ValueError(f"cloud rule reading must be one of {CLOUD_READINGS}")
        if not math.isfinite(self.threshold) or self.threshold < 0:
            raise ValueError("cloud rule threshold must be finite and non-negative")


@dataclass(frozen=True)
class SensingConfig:
    cloud_power_threshold_w: float
    edge_probe_threshold_ms: float
    edge_probe_matrix: int = 2048
    edge_probe_repetitions: int = 5
    # Amendment A4a: synchronise after every multiply, so each repetition can
    # wait behind a competing kernel the way the model's many short kernels do.
    edge_probe_synchronize_each: bool = False
    # Amendment A4b: cloud state comes from a background sampler, never from a
    # probe on the decision path.
    cloud_poll_interval_s: float = 1.0
    # G2 v3: rules checked in order before the C2 power rule; the first match
    # names the level. Thresholds are fixed on training data (r3
    # specification section 9).
    cloud_rules: tuple[CloudLevelRule, ...] = field(default=())
    # A cloud state older than this (server sample age plus time
    # since it arrived) is marked ``stale_state``; the level is still the
    # last sensed one, and the analysis counts these decisions.
    max_cloud_state_age_s: float | None = None

    def __post_init__(self) -> None:
        for name in ("cloud_power_threshold_w", "edge_probe_threshold_ms"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if (
            not math.isfinite(self.cloud_poll_interval_s)
            or self.cloud_poll_interval_s <= 0
        ):
            raise ValueError("cloud poll interval must be finite and positive")
        if self.max_cloud_state_age_s is not None and not (
            math.isfinite(self.max_cloud_state_age_s) and self.max_cloud_state_age_s > 0
        ):
            raise ValueError("the maximum cloud state age must be positive")
        if self.edge_probe_matrix < 16 or self.edge_probe_repetitions < 1:
            raise ValueError("edge probe size and repetitions must be positive")

    @classmethod
    def load(cls, path: Path) -> tuple[SensingConfig, str]:
        content = path.read_bytes()
        raw = json.loads(content)
        if raw.get("schema") != "g5-sensing":
            raise ValueError("not a G5 sensing configuration")
        fields = {k: raw[k] for k in cls.__dataclass_fields__ if k in raw}
        fields["cloud_rules"] = tuple(
            CloudLevelRule(**rule) for rule in raw.get("cloud_rules", ())
        )
        return cls(**fields), hashlib.sha256(content).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["cloud_rules"] = [asdict(rule) for rule in self.cloud_rules]
        return value


@dataclass(frozen=True)
class SensedState:
    edge_load: str
    cloud_load: str
    edge_probe_ms: float
    cloud_power_w: float | None
    cloud_utilization_percent: float | None
    cloud_state_age_s: float | None
    cloud_state_source: str
    cloud_queue_length: int | None
    cloud_compute_processes: int | None
    cloud_memory_used_mib: float | None
    uplink_bps: float
    rtt_ms: float
    sensing_ms: float

    def to_metrics(self) -> dict[str, Any]:
        return {f"adaptive_sensed_{k}": v for k, v in asdict(self).items()}


def cloud_reading(state: Mapping[str, Any] | None, name: str) -> float | None:
    """One finite numeric reading of the cloud state, else None."""

    value = (state or {}).get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def classify_cloud(
    state: Mapping[str, Any] | None, config: SensingConfig
) -> tuple[str, float | None, float | None, float | None, str]:
    """The first matching G2 v3 rule's level, else C2 iff the GPU power
    reaches the threshold.

    Without a usable power reading the cloud is taken as unloaded (C0) and the
    source says so; the analysis counts these cases. A rule whose reading is
    missing does not match.
    """

    if not state:
        return "C0", None, None, None, "missing"
    power_value = cloud_reading(state, "gpu_power_w")
    util_value = cloud_reading(state, "gpu_utilization_percent")
    age_value = cloud_reading(state, "sample_age_s")
    for rule in config.cloud_rules:
        value = cloud_reading(state, rule.reading)
        if value is not None and value >= rule.threshold:
            return rule.level, power_value, util_value, age_value, "health_server_state"
    if power_value is None:
        return "C0", None, util_value, age_value, "no_power_reading"
    level = "C2" if power_value >= config.cloud_power_threshold_w else "C0"
    return level, power_value, util_value, age_value, "health_server_state"


def classify_edge(probe_ms: float, config: SensingConfig) -> str:
    return "L1" if probe_ms >= config.edge_probe_threshold_ms else "L0"


class Sensor:
    """One fresh reading of every input before a decision."""

    def __init__(
        self,
        config: SensingConfig,
        *,
        edge_probe: Callable[[], float],
        cloud_state: Callable[[], Mapping[str, Any] | None],
        network: tuple[float, float],
        clock_ns: Callable[[], int] = perf_counter_ns,
    ) -> None:
        uplink, rtt = network
        if not (
            math.isfinite(uplink) and uplink > 0 and math.isfinite(rtt) and rtt >= 0
        ):
            raise ValueError("network probe values must be finite and positive")
        self.config = config
        self.edge_probe = edge_probe
        self.cloud_state = cloud_state
        self.network = (float(uplink), float(rtt))
        self.clock_ns = clock_ns

    def sense(self) -> SensedState:
        started = self.clock_ns()
        probe_ms = float(self.edge_probe())
        state = self.cloud_state()
        cloud, power, utilization, age, source = classify_cloud(state, self.config)
        limit = self.config.max_cloud_state_age_s
        if limit is not None and age is not None and age > limit:
            source = "stale_state"
        queue = cloud_reading(state, "queue_length")
        processes = cloud_reading(state, "gpu_compute_processes")
        return SensedState(
            edge_load=classify_edge(probe_ms, self.config),
            cloud_load=cloud,
            edge_probe_ms=probe_ms,
            cloud_power_w=power,
            cloud_utilization_percent=utilization,
            cloud_state_age_s=age,
            cloud_state_source=source,
            cloud_queue_length=None if queue is None else int(queue),
            cloud_compute_processes=None if processes is None else int(processes),
            cloud_memory_used_mib=cloud_reading(state, "gpu_memory_used_mib"),
            uplink_bps=self.network[0],
            rtt_ms=self.network[1],
            sensing_ms=(self.clock_ns() - started) / 1_000_000,
        )


class BackgroundCloudState:
    """The newest cloud state, kept off the decision path (amendment A4b).

    A daemon thread polls ``poll`` (the server's health response) every
    ``interval_s``; ``observe`` also takes the ``server_state_*`` fields that
    every remote response carries. ``latest`` returns the newer of the two with
    its age: the server's own sample age plus the time since it arrived.
    """

    def __init__(
        self,
        poll: Callable[[], Mapping[str, Any] | None],
        interval_s: float,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.poll = poll
        self.interval_s = interval_s
        self.clock = clock
        self._lock = threading.Lock()
        self._state: dict[str, Any] | None = None
        self._received = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.poll_errors = 0

    def _store(self, state: Mapping[str, Any] | None) -> None:
        if state:
            with self._lock:
                self._state, self._received = dict(state), self.clock()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._store(self.poll())
            except Exception:  # a failed poll keeps the last sample, ageing
                self.poll_errors += 1
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self._store(self.poll())  # one synchronous sample before the first request
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def observe(self, metrics: Mapping[str, Any]) -> None:
        state = {
            key.removeprefix("server_state_"): value
            for key, value in metrics.items()
            if key.startswith("server_state_")
        }
        self._store(state)

    def latest(self) -> dict[str, Any] | None:
        with self._lock:
            if self._state is None:
                return None
            state = dict(self._state)
            waited = self.clock() - self._received
        base = state.get("sample_age_s")
        state["sample_age_s"] = (
            float(base) + waited if isinstance(base, (int, float)) else waited
        )
        return state


def torch_edge_probe(
    device: str, matrix: int, repetitions: int, synchronize_each: bool = False
) -> Callable[[], float]:
    """A fixed bf16 matrix-multiply burst on the edge GPU, timed with syncs.

    It shares the GPU with any edge load, so contention lengthens it. With
    ``synchronize_each`` every multiply is followed by a device synchronise.
    """

    torch: Any = importlib.import_module("torch")

    a = torch.randn(matrix, matrix, device=device, dtype=torch.bfloat16)
    b = torch.randn(matrix, matrix, device=device, dtype=torch.bfloat16)

    def probe() -> float:
        torch.cuda.synchronize(device)
        started = perf_counter_ns()
        for _ in range(repetitions):
            torch.matmul(a, b)
            if synchronize_each:
                torch.cuda.synchronize(device)
        torch.cuda.synchronize(device)
        return (perf_counter_ns() - started) / 1_000_000

    probe()  # warm the kernels once, outside any measurement
    return probe


def network_from_probe(path: Path) -> tuple[float, float]:
    """Uplink goodput (bit/s) and echo RTT (ms) from a periodic probe file."""

    probe = json.loads(path.read_text(encoding="utf-8"))
    return float(probe["edge_to_cloud_receiver_bps"]), float(
        probe["echo_median_rtt_ms"]
    )

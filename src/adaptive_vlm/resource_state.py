"""Per-request resource-state snapshots (G2 v2 protocol section 7).

Sources, all read outside the timed region:

* ``NvmlReader``: GPU clocks, temperature, power, utilization, memory,
  clock-event reasons and the number of compute processes (the server, load
  workers and tenants) through the NVIDIA management library (ctypes, no extra
  dependency). Unsupported queries (a vGPU reports no temperature or power)
  are recorded as None.
* ``host_memory_snapshot``: Linux available memory and swap use.
* ``CachedSampler``: polls a snapshot function in a background thread so a
  server can attach the latest state to each response without adding latency.

Snapshots are flat ``{name: scalar}`` mappings so they fit request metrics.
"""

from __future__ import annotations

import ctypes
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

from adaptive_vlm.contracts import MetricValue

Snapshot = dict[str, MetricValue]
_MIB = 1024 * 1024
_NVML_SUCCESS = 0
_NVML_INSUFFICIENT_SIZE = 7


class NvmlUnavailable(RuntimeError):
    """The NVIDIA management library could not be loaded or initialised."""


class _Utilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _Memory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class NvmlReader:
    """Read one GPU's state through NVML; each field is None if unsupported."""

    def __init__(self, index: int = 0, library: Any = None) -> None:
        if library is None:
            try:
                library = ctypes.CDLL("libnvidia-ml.so.1")
            except OSError as exc:
                raise NvmlUnavailable(f"cannot load NVML: {exc}") from exc
        self._nvml = library
        if self._nvml.nvmlInit_v2() != 0:
            raise NvmlUnavailable("nvmlInit_v2 failed")
        self._handle = ctypes.c_void_p()
        if self._nvml.nvmlDeviceGetHandleByIndex_v2(
            ctypes.c_uint(index), ctypes.byref(self._handle)
        ):
            raise NvmlUnavailable(f"no NVML device at index {index}")
        self._index = index

    def _uint(self, function: str, *arguments: Any) -> int | None:
        value = ctypes.c_uint()
        call = getattr(self._nvml, function, None)
        if call is None or call(self._handle, *arguments, ctypes.byref(value)):
            return None
        return int(value.value)

    def snapshot(self) -> Snapshot:
        nvml = self._nvml
        power_mw = self._uint("nvmlDeviceGetPowerUsage")
        state: Snapshot = {
            "gpu_index": self._index,
            "gpu_temperature_c": self._uint(
                "nvmlDeviceGetTemperature", ctypes.c_int(0)
            ),
            "gpu_power_w": None if power_mw is None else power_mw / 1000,
            "gpu_clock_graphics_mhz": self._uint(
                "nvmlDeviceGetClockInfo", ctypes.c_int(0)
            ),
            "gpu_clock_sm_mhz": self._uint("nvmlDeviceGetClockInfo", ctypes.c_int(1)),
            "gpu_clock_memory_mhz": self._uint(
                "nvmlDeviceGetClockInfo", ctypes.c_int(2)
            ),
        }
        utilization = _Utilization()
        call = getattr(nvml, "nvmlDeviceGetUtilizationRates", None)
        supported = call is not None and not call(
            self._handle, ctypes.byref(utilization)
        )
        state["gpu_utilization_percent"] = utilization.gpu if supported else None
        state["gpu_memory_utilization_percent"] = (
            utilization.memory if supported else None
        )
        memory = _Memory()
        call = getattr(nvml, "nvmlDeviceGetMemoryInfo", None)
        supported = call is not None and not call(self._handle, ctypes.byref(memory))
        state["gpu_memory_used_mib"] = memory.used / _MIB if supported else None
        state["gpu_memory_free_mib"] = memory.free / _MIB if supported else None
        performance = ctypes.c_int()
        call = getattr(nvml, "nvmlDeviceGetPerformanceState", None)
        state["gpu_performance_state"] = (
            int(performance.value)
            if call is not None and not call(self._handle, ctypes.byref(performance))
            else None
        )
        reasons = ctypes.c_ulonglong()
        call = getattr(nvml, "nvmlDeviceGetCurrentClocksEventReasons", None) or (
            getattr(nvml, "nvmlDeviceGetCurrentClocksThrottleReasons", None)
        )
        state["gpu_clock_event_reasons"] = (
            int(reasons.value)
            if call is not None and not call(self._handle, ctypes.byref(reasons))
            else None
        )
        state["gpu_compute_processes"] = self._compute_processes()
        return state

    def _compute_processes(self) -> int | None:
        """How many processes hold a compute context on the GPU.

        A count-only query (no process array), so no struct layout is assumed:
        NVML answers "insufficient size" and sets the count when there are any.
        """

        nvml = self._nvml
        call = (
            getattr(nvml, "nvmlDeviceGetComputeRunningProcesses_v3", None)
            or getattr(nvml, "nvmlDeviceGetComputeRunningProcesses_v2", None)
            or getattr(nvml, "nvmlDeviceGetComputeRunningProcesses", None)
        )
        if call is None:
            return None
        count = ctypes.c_uint(0)
        result = call(self._handle, ctypes.byref(count), None)
        if result not in (_NVML_SUCCESS, _NVML_INSUFFICIENT_SIZE):
            return None
        return int(count.value)


def nvml_usable(index: int = 0, *, timeout: float = 30.0) -> bool:
    """Probe NVML once in a throwaway process before using it in-process.

    Some NVML builds crash the calling process on unsupported queries; probing
    in a child first means a crash cannot take down the inference server or
    benchmark that asked.
    """

    code = (
        "from adaptive_vlm.resource_state import NvmlReader; "
        f"NvmlReader({int(index)}).snapshot()"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        return False
    return result.returncode == 0


def gpu_state_source(index: int) -> Callable[[], Snapshot]:
    """NVML snapshots if the probe survives, else a marker saying they're absent."""

    if nvml_usable(index):
        return NvmlReader(index).snapshot
    return lambda: {"nvml_available": False}


def host_memory_snapshot(path: str = "/proc/meminfo") -> Snapshot:
    """Linux available memory and swap use; empty where /proc is missing."""

    try:
        with open(path, encoding="utf-8") as handle:
            fields = {
                line.split(":")[0]: int(line.split()[1])
                for line in handle
                if line.split()[1:2] and line.split()[1].isdigit()
            }
    except OSError:
        return {}
    swap_used = fields.get("SwapTotal", 0) - fields.get("SwapFree", 0)
    return {
        "host_memory_available_mib": fields.get("MemAvailable", 0) / 1024,
        "host_swap_used_mib": swap_used / 1024,
    }


class CachedSampler:
    """Poll a snapshot function in the background; read the latest instantly."""

    def __init__(
        self,
        read: Callable[[], Snapshot],
        *,
        period_s: float = 0.5,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if period_s <= 0:
            raise ValueError("sampling period must be positive")
        self._read = read
        self._period = period_s
        self._clock = clock
        self._latest: tuple[float, Snapshot] | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def poll_once(self) -> None:
        try:
            value = self._read()
        except Exception as exc:  # A failing probe must never stop serving.
            value = {"sampler_error": type(exc).__name__}
        with self._lock:
            self._latest = (self._clock(), value)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.poll_once()
            self._stop.wait(self._period)

    def start(self) -> None:
        self.poll_once()
        self._thread.start()

    def latest(self) -> Snapshot:
        with self._lock:
            latest = self._latest
        if latest is None:
            return {"sample_age_s": None}
        taken, value = latest
        return {**value, "sample_age_s": self._clock() - taken}

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5)


def combine(
    *sources: Callable[[], Snapshot], prefix: str = ""
) -> Callable[[], Snapshot]:
    """One probe that merges several snapshot sources under a name prefix."""

    def probe() -> Snapshot:
        merged: Snapshot = {}
        for source in sources:
            merged.update(source())
        return {f"{prefix}{key}": value for key, value in merged.items()}

    return probe

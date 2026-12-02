"""Phase 8 calibration of the G2 v3 cloud loads (protocol section 4.3, A4).

Both rules are defined by system targets only, never by which option wins:

- **C3:** with the cloud unshaped and the edge idle, 20 short-task
  calibration requests through ``cloud/raw_image`` at C0, then at each
  candidate in its declared order. C3 is the first candidate whose median
  server time is 5.0-6.0x the C0 median. If none is, an amendment is needed.
- **Q:** the tenant count is 1, then 2. For each count the think time is
  searched in its declared range until the tenants alone hold the mean NVML
  GPU utilization over the level's window inside 50 +/- 5%. Utilization falls
  as the think time grows, so the search halves the range each probe.

The functions take the measurements as callables, so the rules are tested
here and the AWS scripts only wire in the real controllers.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from statistics import median
from typing import Any

from adaptive_vlm.benchmark.edge_load import LoadLevel

C3_BAND = (5.0, 6.0)
Q_BAND = (45.0, 55.0)


def calibrate_c3(
    *,
    measure: Callable[[], Sequence[float]],
    start: Callable[[LoadLevel], Any],
    stop: Callable[[], Any],
    candidates: Sequence[tuple[str, LoadLevel]],
    band: tuple[float, float] = C3_BAND,
) -> dict[str, Any]:
    """Measure C0, then each candidate in order until one is in the band.

    ``measure`` returns the server times (ms) of the calibration requests;
    ``start`` and ``stop`` drive the cloud load. The chosen candidate is
    returned renamed to C3, ready for the levels file.
    """

    low, high = band
    baseline = list(measure())
    if not baseline:
        raise ValueError("the C0 measurement returned no server times")
    c0 = median(baseline)
    tried: list[dict[str, Any]] = []
    chosen: LoadLevel | None = None
    for name, level in candidates:
        start(replace(level, name="C3"))
        try:
            values = list(measure())
        finally:
            stop()
        if not values:
            raise ValueError(f"candidate {name} returned no server times")
        ratio = median(values) / c0
        inside = low <= ratio <= high
        tried.append(
            {
                "candidate": name,
                "level": level.to_dict(),
                "requests": len(values),
                "median_server_ms": median(values),
                "ratio_to_c0": ratio,
                "in_band": inside,
            }
        )
        if inside:
            chosen = replace(level, name="C3")
            break
    return {
        "rule": "G2 v3 protocol section 4.3: the first candidate in the band",
        "band": [low, high],
        "c0_requests": len(baseline),
        "c0_median_server_ms": c0,
        "candidates": tried,
        "chosen": None if chosen is None else tried[-1]["candidate"],
        "level": None if chosen is None else _level_entry(chosen),
        "amendment_needed": chosen is None,
    }


def _level_entry(level: LoadLevel) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "working_set_mib": level.working_set_mib,
        "busy_ms": level.busy_ms,
        "idle_ms": level.idle_ms,
    }
    if level.workers != 1:
        entry["workers"] = level.workers
    return entry


def calibrate_tenants(
    *,
    probe: Callable[[int, float], float | None],
    ranges: Mapping[int, tuple[float, float]],
    band: tuple[float, float] = Q_BAND,
    steps: int = 6,
) -> dict[str, Any]:
    """Smallest tenant count first; bisect the think time into the band.

    ``probe(tenants, think_ms)`` runs the tenants and returns their mean NVML
    utilization (percent) over the window, or None without a reading. A count
    whose shortest think time stays below the band cannot reach it and the
    next count is tried; a count whose longest think time is still above the
    band means the range is wrong, and the search stops.
    """

    low, high = band
    probes: list[dict[str, Any]] = []

    def run(count: int, think: float) -> float | None:
        value = probe(count, think)
        probes.append({"tenants": count, "think_ms": think, "utilization": value})
        return value

    def inside(value: float | None) -> bool:
        return value is not None and low <= value <= high

    result: dict[str, Any] = {
        "rule": "G2 v3 protocol section 4.3 and amendment A4: smallest count first",
        "band_percent": [low, high],
        "probes": probes,
        "chosen": None,
    }
    for count in sorted(ranges):
        shortest, longest = ranges[count]
        busiest = run(count, shortest)
        if inside(busiest):
            result["chosen"] = {"tenants": count, "think_ms": shortest}
            return result
        if busiest is None or busiest < low:
            continue  # too few tenants even without thinking
        idlest = run(count, longest)
        if inside(idlest):
            result["chosen"] = {"tenants": count, "think_ms": longest}
            return result
        if idlest is None or idlest > high:
            result["stopped"] = f"{count} tenants stay above the band at {longest} ms"
            return result
        for _ in range(steps):
            middle = (shortest + longest) / 2
            value = run(count, middle)
            if inside(value):
                result["chosen"] = {"tenants": count, "think_ms": middle}
                return result
            if value is not None and value > high:
                shortest = middle
            else:
                longest = middle
    result["stopped"] = "no tenant count reached the band"
    return result

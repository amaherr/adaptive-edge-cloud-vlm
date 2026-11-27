"""The three r3 models (specification section 4): fit and predict.

Calibrations are plain JSON-serialisable dicts. ``predict`` returns a dict
with the total, its components (component model) and a coverage label
(section 5).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from statistics import mean, median
from typing import Any

from adaptive_vlm.prediction.r2.features import slow_start_transfer_ms
from adaptive_vlm.prediction.r2.models import fit_line, least_squares
from adaptive_vlm.prediction.r3.units import (
    CLOUD,
    CONFIGURATIONS,
    EDGE,
    REMOTE,
    SPLITS,
    Unit,
    UnitInputs,
)

SCHEMA = "predictor-v2-r3"
# Section 4.1: W in KiB; None is W = infinity (the transfer is S / B).
WINDOWS_KIB: tuple[int | None, ...] = (64, 128, 256, 512, 1024, 2048, 4096, None)
MODELS = ("r3_component", "r3_additive", "constant_median")
INTERPOLATION = "interpolation"
EXTRAPOLATION = "physics_extrapolation"
UNSUPPORTED = "unsupported"
SPLIT_EDGE = "split"

Calibration = dict[str, Any]
Prediction = dict[str, Any]


def _key(*parts: str) -> str:
    return "|".join(parts)


def fitted(units: Iterable[Unit]) -> list[Unit]:
    return [u for u in units if u.successes > 0 and u.targets]


def combination(inputs: UnitInputs, configuration: str) -> str:
    return _key(configuration, inputs.task, inputs.edge_load, inputs.cloud_load)


# --------------------------------------------------------------------------
# Fitting groups (section 4.1); also the pooling check's groups (section 1)


def edge_group(configuration: str, task: str, edge_load: str) -> str | None:
    """E: ``edge/full`` per (task, edge load); the splits pooled per edge load."""

    if configuration == EDGE:
        return _key(EDGE, task, edge_load)
    if configuration in SPLITS:
        return _key(SPLIT_EDGE, edge_load)
    return None


def server_group(configuration: str, task: str, cloud_load: str) -> str | None:
    """S: the cloud and each split per (task, cloud load)."""

    if configuration in REMOTE:
        return _key(configuration, task, cloud_load)
    return None


# --------------------------------------------------------------------------
# Network term


def window_bytes(kib: int | None) -> float:
    return math.inf if kib is None else kib * 1024.0


def warm_phi_ms(
    payload_bytes: float, uplink_bps: float, rtt_ms: float, window: float
) -> float:
    """Phi_w: one RTT for the last byte and the response, plus the transfer
    from a warm window ``window`` (no handshake; section 4.1)."""

    return rtt_ms + slow_start_transfer_ms(payload_bytes, uplink_bps, rtt_ms, window)


def _fit_network_line(
    xs: Sequence[float], ys: Sequence[float]
) -> tuple[float, float, bool]:
    """a_c + b_c x with b_c >= 0; a negative b_c becomes 0 with a_c = mean(y)."""

    a, b, clamped = fit_line(xs, ys)
    if clamped:
        return mean(ys), 0.0, True
    return a, b, False


def request_bytes(
    calibration: Calibration, inputs: UnitInputs, configuration: str
) -> float:
    sizes = calibration["request_bytes"]
    if configuration == CLOUD:
        return inputs.image_bytes + float(sizes[CLOUD]["framing"])
    return float(sizes[configuration][inputs.crop_class])


def fit_request_bytes(units: list[Unit]) -> dict[str, dict[str, float]]:
    cloud = [u for u in units if u.configuration == CLOUD]
    sizes: dict[str, dict[str, float]] = {
        CLOUD: {
            "framing": median(
                u.targets["request_bytes"] - u.inputs.image_bytes for u in cloud
            )
        }
    }
    for configuration in SPLITS:
        groups: dict[str, list[float]] = defaultdict(list)
        for u in units:
            if u.configuration == configuration:
                groups[u.inputs.crop_class].append(u.targets["request_bytes"])
        sizes[configuration] = {c: median(v) for c, v in sorted(groups.items())}
    return sizes


# --------------------------------------------------------------------------
# Coverage (section 5)


def support(units: list[Unit]) -> dict[str, Any]:
    remote = [u.inputs for u in units if u.configuration in REMOTE]
    crops = [u.inputs.crops for u in units]
    return {
        "uplink_bps": [
            min(i.uplink_bps for i in remote),
            max(i.uplink_bps for i in remote),
        ],
        "rtt_ms": [min(i.rtt_ms for i in remote), max(i.rtt_ms for i in remote)],
        "crops": [min(crops), max(crops)],
        "combinations": sorted({combination(u.inputs, u.configuration) for u in units}),
    }


def _label(
    calibration: Calibration, inputs: UnitInputs, configuration: str
) -> tuple[str, list[str]]:
    limits = calibration["support"]
    reasons = []
    low, high = limits["crops"]
    if not low <= inputs.crops <= high:
        reasons.append(f"crops {inputs.crops} outside [{low}, {high}]")
    if configuration in REMOTE:
        for name in ("uplink_bps", "rtt_ms"):
            value = getattr(inputs, name)
            low, high = limits[name]
            if not low <= value <= high:
                reasons.append(f"{name} {value:.6g} outside [{low:.6g}, {high:.6g}]")
    return (EXTRAPOLATION if reasons else INTERPOLATION), reasons


def _invalid(reason: str) -> Prediction:
    return {"total": None, "label": UNSUPPORTED, "reasons": [reason]}


def _precheck(
    calibration: Calibration, inputs: UnitInputs, configuration: str
) -> Prediction | None:
    """An ``unsupported`` prediction, or None if the input can be predicted."""

    if configuration not in CONFIGURATIONS:
        return _invalid(f"unknown configuration {configuration}")
    values = (inputs.uplink_bps, inputs.rtt_ms)
    if not (
        all(math.isfinite(v) for v in values)
        and inputs.uplink_bps > 0
        and inputs.rtt_ms >= 0
        and inputs.image_bytes > 0
        and inputs.width > 0
        and inputs.height > 0
    ):
        return _invalid("missing or non-finite input")
    if inputs.task not in ("short", "long"):
        return _invalid(f"unknown task {inputs.task}")
    if combination(inputs, configuration) not in calibration["support"]["combinations"]:
        return _invalid(
            "configuration, task and load levels absent from training: "
            + combination(inputs, configuration)
        )
    return None


# --------------------------------------------------------------------------
# r3_component


def fit_component(
    training: Iterable[Unit],
    pooled: Iterable[Unit] = (),
    pooled_groups: Iterable[str] = (),
) -> Calibration:
    """Section 4.1. ``pooled`` are pilot request-cells; each joins only the E
    and S fitting groups named in ``pooled_groups`` (the pooling check's
    shared groups, section 1) that the training data also has."""

    units = fitted(training)
    extra = fitted(pooled)
    allowed = set(pooled_groups)
    clamped: list[str] = []
    edge_groups: dict[str, list[Unit]] = defaultdict(list)
    server_groups: dict[str, list[Unit]] = defaultdict(list)
    coding_groups: dict[str, list[Unit]] = defaultdict(list)
    residual_groups: dict[str, list[Unit]] = defaultdict(list)
    for u in units:
        i, c = u.inputs, u.configuration
        group = edge_group(c, i.task, i.edge_load)
        if group:
            edge_groups[group].append(u)
        group = server_group(c, i.task, i.cloud_load)
        if group:
            server_groups[group].append(u)
        if c in SPLITS:
            coding_groups[_key(c, i.edge_load)].append(u)
        residual_groups[_key(c, i.edge_load)].append(u)
    pooled_counts: dict[str, int] = defaultdict(int)
    for u in extra:
        i, c = u.inputs, u.configuration
        for groups, group in (
            (edge_groups, edge_group(c, i.task, i.edge_load)),
            (server_groups, server_group(c, i.task, i.cloud_load)),
        ):
            if group and group in allowed and group in groups:
                groups[group].append(u)
                pooled_counts[group] += 1

    def line(group: str, members: list[Unit], target: str) -> list[float]:
        a, b, was = fit_line(
            [m.inputs.crops for m in members], [m.targets[target] for m in members]
        )
        if was:
            clamped.append(f"{target}:{group}")
        return [a, b]

    edge = {g: line(g, m, "edge") for g, m in sorted(edge_groups.items())}
    server = {
        g: (
            line(g, m, "server")
            if g.startswith(CLOUD)
            else [median(x.targets["server"] for x in m), 0.0]
        )
        for g, m in sorted(server_groups.items())
    }
    calibration: Calibration = {
        "schema": SCHEMA,
        "model": "r3_component",
        "edge": edge,
        "coding": {
            g: median(x.targets["coding"] for x in m)
            for g, m in sorted(coding_groups.items())
        },
        "server": server,
        "residual": {
            g: median(x.targets["residual"] for x in m)
            for g, m in sorted(residual_groups.items())
        },
        "request_bytes": fit_request_bytes(units),
        "support": support(units),
        "pooled_request_cells": dict(sorted(pooled_counts.items())),
    }
    remote = [u for u in units if u.configuration in REMOTE]

    def network_fit(window: float) -> tuple[float, dict[str, list[float]], list[str]]:
        loss, lines, was_clamped = 0.0, {}, []
        for configuration in REMOTE:
            members = [u for u in remote if u.configuration == configuration]
            xs = [
                warm_phi_ms(
                    request_bytes(calibration, u.inputs, configuration),
                    u.inputs.uplink_bps,
                    u.inputs.rtt_ms,
                    window,
                )
                for u in members
            ]
            ys = [u.targets["transport"] for u in members]
            if any(y <= 0 for y in ys):
                raise ValueError(f"non-positive network target for {configuration}")
            a, b, was = _fit_network_line(xs, ys)
            if was:
                was_clamped.append(f"network:{configuration}")
            lines[configuration] = [a, b]
            loss += sum(((a + b * x - y) / y) ** 2 for x, y in zip(xs, ys, strict=True))
        return loss, lines, was_clamped

    # Candidates are tried smallest first, so ``<`` keeps the smaller on a tie.
    best: tuple[float, int | None, dict[str, list[float]], list[str]] | None = None
    search: dict[str, float] = {}
    for kib in WINDOWS_KIB:
        loss, lines, was = network_fit(window_bytes(kib))
        search["inf" if kib is None else str(kib)] = loss
        if best is None or loss < best[0]:
            best = (loss, kib, lines, was)
    assert best is not None
    _, kib, lines, was = best
    calibration["window_kib"] = kib
    calibration["window_search"] = search
    calibration["network"] = lines
    calibration["clamped"] = clamped + was
    return calibration


def predict_component(
    calibration: Calibration, inputs: UnitInputs, configuration: str
) -> Prediction:
    invalid = _precheck(calibration, inputs, configuration)
    if invalid:
        return invalid
    k = inputs.crops
    edge = coding = server = network = 0.0
    group = edge_group(configuration, inputs.task, inputs.edge_load)
    if group is not None:
        if group not in calibration["edge"]:
            return _invalid(f"no edge-stage fit for {group}")
        a, b = calibration["edge"][group]
        edge = a + b * k
    if configuration in SPLITS:
        group = _key(configuration, inputs.edge_load)
        if group not in calibration["coding"]:
            return _invalid(f"no coding fit for {group}")
        coding = float(calibration["coding"][group])
    if configuration in REMOTE:
        group = _key(configuration, inputs.task, inputs.cloud_load)
        if group not in calibration["server"]:
            return _invalid(f"no server fit for {group}")
        a, b = calibration["server"][group]
        server = a + b * k
        if (
            configuration in SPLITS
            and inputs.crop_class not in calibration["request_bytes"][configuration]
        ):
            return _invalid(f"no request size for {configuration} {inputs.crop_class}")
        a, b = calibration["network"][configuration]
        network = a + b * warm_phi_ms(
            request_bytes(calibration, inputs, configuration),
            inputs.uplink_bps,
            inputs.rtt_ms,
            window_bytes(calibration["window_kib"]),
        )
    group = _key(configuration, inputs.edge_load)
    if group not in calibration["residual"]:
        return _invalid(f"no residual fit for {group}")
    residual = float(calibration["residual"][group])
    total = edge + coding + server + network + residual
    if not math.isfinite(total) or total <= 0:
        return _invalid("non-positive prediction")
    label, reasons = _label(calibration, inputs, configuration)
    return {
        "total": total,
        "edge": edge,
        "coding": coding,
        "server": server,
        "network": network,
        "residual": residual,
        "label": label,
        "reasons": reasons,
    }


# --------------------------------------------------------------------------
# r3_additive (section 4.2)

ADDITIVE_COLUMNS = ("L1", "C2", "C3", "Q", "crops", "rtt_ms", "payload_ms")


def _additive_row(
    calibration: Calibration, inputs: UnitInputs, configuration: str
) -> dict[str, float]:
    row = {
        "L1": 1.0 if inputs.edge_load == "L1" else 0.0,
        "C2": 1.0 if inputs.cloud_load == "C2" else 0.0,
        "C3": 1.0 if inputs.cloud_load == "C3" else 0.0,
        "Q": 1.0 if inputs.cloud_load == "Q" else 0.0,
        "crops": float(inputs.crops),
    }
    if configuration in REMOTE:
        row["rtt_ms"] = inputs.rtt_ms
        row["payload_ms"] = (
            8000.0
            * request_bytes(calibration, inputs, configuration)
            / inputs.uplink_bps
        )
    return row


def fit_additive(training: Iterable[Unit]) -> Calibration:
    units = fitted(training)
    calibration: Calibration = {
        "schema": SCHEMA,
        "model": "r3_additive",
        "request_bytes": fit_request_bytes(units),
        "support": support(units),
        "groups": {},
    }
    groups: dict[str, list[Unit]] = defaultdict(list)
    for u in units:
        groups[_key(u.configuration, u.inputs.task)].append(u)
    for group, members in sorted(groups.items()):
        configuration = members[0].configuration
        rows = [_additive_row(calibration, m.inputs, configuration) for m in members]
        columns = [
            c
            for c in ADDITIVE_COLUMNS
            if c in rows[0] and len({r[c] for r in rows}) > 1
        ]
        design = [[1.0, *(r[c] for c in columns)] for r in rows]
        coefficients = least_squares(design, [m.targets["e2e"] for m in members])
        calibration["groups"][group] = {
            "columns": columns,
            "coefficients": coefficients,
        }
    return calibration


def predict_additive(
    calibration: Calibration, inputs: UnitInputs, configuration: str
) -> Prediction:
    invalid = _precheck(calibration, inputs, configuration)
    if invalid:
        return invalid
    group = calibration["groups"].get(_key(configuration, inputs.task))
    if group is None:
        return _invalid(f"no fit for {configuration} {inputs.task}")
    if (
        configuration in SPLITS
        and inputs.crop_class not in calibration["request_bytes"][configuration]
    ):
        return _invalid(f"no request size for {configuration} {inputs.crop_class}")
    row = _additive_row(calibration, inputs, configuration)
    values = [1.0, *(row[c] for c in group["columns"])]
    total = sum(c * v for c, v in zip(group["coefficients"], values, strict=True))
    if not math.isfinite(total) or total <= 0:
        return _invalid("non-positive prediction")
    label, reasons = _label(calibration, inputs, configuration)
    return {"total": total, "label": label, "reasons": reasons}


# --------------------------------------------------------------------------
# constant_median (section 4.3)


def fit_constant(training: Iterable[Unit]) -> Calibration:
    groups: dict[str, list[float]] = defaultdict(list)
    for u in fitted(training):
        groups[_key(u.configuration, u.inputs.task)].append(u.targets["e2e"])
    return {
        "schema": SCHEMA,
        "model": "constant_median",
        "medians": {g: median(v) for g, v in sorted(groups.items())},
    }


def predict_constant(
    calibration: Calibration, inputs: UnitInputs, configuration: str
) -> Prediction:
    value = calibration["medians"].get(_key(configuration, inputs.task))
    if value is None:
        return _invalid(f"no median for {configuration} {inputs.task}")
    return {"total": float(value), "label": INTERPOLATION, "reasons": []}


FITTERS: dict[str, Callable[[Iterable[Unit]], Calibration]] = {
    "r3_component": fit_component,
    "r3_additive": fit_additive,
    "constant_median": fit_constant,
}
PREDICTORS: dict[str, Callable[[Calibration, UnitInputs, str], Prediction]] = {
    "r3_component": predict_component,
    "r3_additive": predict_additive,
    "constant_median": predict_constant,
}


def predict(
    calibration: Calibration, inputs: UnitInputs, configuration: str
) -> Prediction:
    if calibration.get("schema") != SCHEMA:
        raise ValueError("not an r3 calibration")
    return PREDICTORS[calibration["model"]](calibration, inputs, configuration)

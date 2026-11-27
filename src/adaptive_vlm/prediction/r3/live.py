"""The live G5 adaptive policy on r3: sense, predict with frozen r3, select, run.

Like r2's runner (``prediction.r2.live``), ``AdaptiveRunner.infer`` is timed by
the interleaved benchmark as one more placement, so sensing, prediction and
selection overhead are part of the adaptive policy's observed latency. The
predictor is the frozen ``r3_component`` (G3) and the selector the G4 one,
over the five G2 v3 configurations. Its task and features are the segment's.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from adaptive_vlm.contracts import InferenceRequest, InferenceResult
from adaptive_vlm.execution.base import ExecutionPolicy
from adaptive_vlm.prediction.r2.live import AdaptiveRecord, NoFeasibleConfiguration
from adaptive_vlm.prediction.r3.g4 import decide
from adaptive_vlm.prediction.r3.models import SCHEMA, Calibration
from adaptive_vlm.prediction.r3.units import UnitInputs
from adaptive_vlm.scheduler.configuration import ALL_CONFIGURATIONS
from adaptive_vlm.scheduler.sensing import Sensor
from adaptive_vlm.timing import perf_counter_ns

__all__ = ["AdaptiveRecord", "AdaptiveRunner", "NoFeasibleConfiguration"]


class AdaptiveRunner:
    def __init__(
        self,
        *,
        calibration: Calibration,
        record: AdaptiveRecord,
        sensor: Sensor,
        policies: Mapping[str, ExecutionPolicy],
        features: Mapping[str, Mapping[str, Any]],
        observe: Callable[[Mapping[str, Any]], None] | None = None,
        close: Callable[[], None] | None = None,
    ) -> None:
        if (
            calibration.get("schema") != SCHEMA
            or calibration.get("model") != "r3_component"
        ):
            raise ValueError("the adaptive policy uses the frozen r3_component model")
        missing = {spec.id.value for spec in ALL_CONFIGURATIONS} - set(policies)
        if missing:
            raise ValueError(f"adaptive policy lacks configurations: {sorted(missing)}")
        self.calibration = calibration
        self.record = record
        self.sensor = sensor
        self.policies = dict(policies)
        self.features = features
        self.observe = observe
        self._close = close

    def close(self) -> None:
        """Stop background sensing (the cloud-state sampler)."""

        if self._close is not None:
            self._close()

    def infer(self, request: InferenceRequest) -> InferenceResult:
        started = perf_counter_ns()
        sensed = self.sensor.sense()
        task = self.features[request.request_id]
        inputs = UnitInputs(
            request_id=request.request_id,
            cell_id="live",
            condition_id="live",
            task=self.record.task,
            edge_load=sensed.edge_load,
            cloud_load=sensed.cloud_load,
            width=int(task["image_width"]),
            height=int(task["image_height"]),
            image_bytes=int(task["image_bytes"]),
            uplink_bps=sensed.uplink_bps,
            rtt_ms=sensed.rtt_ms,
        )
        selection_started = perf_counter_ns()
        decision = decide(self.calibration, inputs, ALL_CONFIGURATIONS)
        selection_ms = (perf_counter_ns() - selection_started) / 1_000_000
        chosen = decision.selected_configuration_id
        if chosen is None:
            raise NoFeasibleConfiguration(
                "the selector found no feasible configuration"
            )
        decided_ms = (perf_counter_ns() - started) / 1_000_000
        result = self.policies[chosen].infer(request)
        if self.observe is not None:  # a remote response carries cloud state
            self.observe(result.metrics)
        metrics: dict[str, Any] = dict(result.metrics)
        metrics.update(sensed.to_metrics())
        metrics.update(
            {
                "adaptive_selected_configuration_id": chosen,
                "adaptive_decision_status": decision.status,
                "adaptive_selection_ms": selection_ms,
                "adaptive_overhead_ms": decided_ms,
                **{
                    f"adaptive_predicted_ms_{c.configuration_id}": (
                        c.prediction.total_ms if c.prediction else None
                    )
                    for c in decision.candidates
                },
            }
        )
        return InferenceResult(
            request_id=result.request_id,
            output_text=result.output_text,
            output_token_ids=result.output_token_ids,
            metrics=metrics,
        )

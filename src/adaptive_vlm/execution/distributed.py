"""Edge-vision/cloud-language execution: the split configurations."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from adaptive_vlm.config import ExecutionMode, TransportConfig
from adaptive_vlm.contracts import InferenceRequest, InferenceResult, MetricValue
from adaptive_vlm.execution.base import ExecutionPolicy
from adaptive_vlm.execution.remote import (
    HealthStatus,
    RemoteCapabilities,
    RemoteExchanger,
    check_remote_capabilities,
    check_remote_health,
    parse_inference_response,
)
from adaptive_vlm.models.base import ModelMetadata
from adaptive_vlm.models.features import VisionEncoding
from adaptive_vlm.timing import perf_counter_ns
from adaptive_vlm.transport.codecs import BF16_PLANES_ZSTD, get_codec
from adaptive_vlm.transport.protocol import PROTOCOL_PERSISTENT, Frame, MessageType
from adaptive_vlm.transport.quantization import quantize_int8_rows, timed
from adaptive_vlm.transport.tensors import TensorPayload

TensorSerializer = Callable[[object], TensorPayload]
PAYLOAD_FORMATS = ("bf16", "int8", "bf16_zstd")
# A lossy codec travels by its registry name, e.g. "lossy-pca256-int4-v1".
LOSSY_PREFIX = "lossy-"


class EdgeVisionAdapter(Protocol):
    @property
    def component_role(self) -> str: ...

    def encode_projected(self, request: InferenceRequest) -> VisionEncoding: ...


class DistributedExecutionPolicy(ExecutionPolicy):
    def __init__(
        self,
        *,
        encoder: EdgeVisionAdapter,
        transport: TransportConfig,
        model: ModelMetadata,
        tensor_serializer: TensorSerializer = TensorPayload.from_torch,
        payload_format: str = "bf16",
    ) -> None:
        if encoder.component_role not in {"vision", "full"}:
            raise ValueError("distributed edge adapter must retain vision")
        coded = payload_format == "bf16_zstd" or payload_format.startswith(LOSSY_PREFIX)
        if payload_format not in PAYLOAD_FORMATS and not coded:
            raise ValueError(f"unsupported payload format: {payload_format}")
        if coded and transport.protocol_version < PROTOCOL_PERSISTENT:
            raise ValueError(f"the {payload_format} payload needs protocol version 2")
        self._payload_format = payload_format
        self._codec = (
            get_codec(
                BF16_PLANES_ZSTD if payload_format == "bf16_zstd" else payload_format
            )
            if coded
            else None
        )
        self._exchange = RemoteExchanger(transport)
        self._encoder = encoder
        self._transport = transport
        self._model = model
        self._tensor_serializer = tensor_serializer

    @property
    def mode(self) -> ExecutionMode:
        return ExecutionMode.DISTRIBUTED

    @property
    def payload_format(self) -> str:
        return self._payload_format

    def health(self) -> HealthStatus:
        return check_remote_health(self._transport, self._model)

    def capabilities(self) -> RemoteCapabilities:
        return check_remote_capabilities(self._transport, self._model)

    def close(self) -> None:
        self._exchange.close()

    def infer(self, request: InferenceRequest) -> InferenceResult:
        started_ns = perf_counter_ns()
        encoding = self._encoder.encode_projected(request)

        serialization_started_ns = perf_counter_ns()
        tensor = self._tensor_serializer(encoding.projected.tensor)
        serialization_ms = (perf_counter_ns() - serialization_started_ns) / 1_000_000
        if tensor.shape != encoding.projected.shape:
            raise ValueError("serialized tensor shape differs from projected features")
        if tensor.dtype != encoding.projected.dtype:
            raise ValueError("serialized tensor dtype differs from projected features")
        quantize_ms: float | None = None
        if self._payload_format == "int8":
            tensor, quantize_ms = timed(quantize_int8_rows, tensor)

        metadata: dict[str, object] = {
            "prompt": request.prompt,
            "model_fingerprint": self._model.fingerprint,
            **tensor.metadata(),
        }
        payload = tensor.data
        codec_ms: float | None = None
        if self._codec is not None:
            payload, codec_ms = timed(self._codec.encode, tensor)
            metadata.update({"codec": self._codec.name, "nbytes": len(payload)})
        network_started_ns = perf_counter_ns()
        exchange = self._exchange(
            Frame(
                version=self._transport.protocol_version,
                message_type=MessageType.TENSOR_REQUEST,
                request_id=request.request_id,
                metadata=metadata,
                payload=payload,
            ),
        )
        network_round_trip_ms = (perf_counter_ns() - network_started_ns) / 1_000_000
        remote = parse_inference_response(
            exchange,
            request_id=request.request_id,
            model_fingerprint=self._model.fingerprint,
        )

        metrics: dict[str, MetricValue] = dict(encoding.metrics)
        metrics.update(remote.metrics)
        metrics.update(
            {
                "tensor_serialization_ms": serialization_ms,
                "network_round_trip_ms": network_round_trip_ms,
                "network_connect_ms": exchange.connect_ms,
                "network_send_ms": exchange.send_ms,
                "network_receive_ms": exchange.receive_ms,
                "client_end_to_end_ms": (perf_counter_ns() - started_ns) / 1_000_000,
                "request_wire_bytes": exchange.request_wire_bytes,
                "response_wire_bytes": exchange.response_wire_bytes,
                "total_request_wire_bytes": exchange.request_wire_bytes,
                "total_response_wire_bytes": exchange.response_wire_bytes,
                "total_wire_bytes": exchange.request_wire_bytes
                + exchange.response_wire_bytes,
                "projected_payload_bytes": len(payload),
                "payload_format": self._payload_format,
                "request_metadata_and_framing_bytes": (
                    exchange.request_wire_bytes - len(payload)
                ),
            }
        )
        if self._exchange.persistent:
            metrics.update(exchange.transport_metrics())
        if quantize_ms is not None:
            metrics["quantize_ms"] = quantize_ms
        if codec_ms is not None:
            metrics.update(
                {
                    "codec_encode_ms": codec_ms,
                    "projected_uncoded_bytes": len(tensor.data),
                    "codec": self._codec.name if self._codec else "",
                }
            )
        return InferenceResult(
            request_id=remote.request_id,
            output_text=remote.output_text,
            output_token_ids=remote.output_token_ids,
            metrics=metrics,
        )

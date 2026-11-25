"""Cloud inference server with a testable request processor.

The model runs one request at a time. Protocol version 1 serves one frame per
connection, one connection at a time. Version 2 serves each persistent
connection in its own thread until the client closes it; model requests still
take the processor's model lock, so they never overlap, while health,
capability and warm-up frames are answered without waiting for the model.

The processor counts the model requests waiting for the lock or in service.
Health responses and every inference response report it as the server state
``queue_length`` (G2 v3 sensing), next to the background resource sample.
"""

from __future__ import annotations

import contextlib
import logging
import socket
import tempfile
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from adaptive_vlm.contracts import InferenceRequest, InferenceResult, MetricValue
from adaptive_vlm.timing import perf_counter_ns
from adaptive_vlm.transport.codecs import (
    available_codecs,
    get_codec,
    lossy_codecs_available,
)
from adaptive_vlm.transport.protocol import (
    DEFAULT_MAX_HEADER_BYTES,
    DEFAULT_MAX_PAYLOAD_BYTES,
    PROTOCOL_PERSISTENT,
    Frame,
    MessageType,
    PeerDisconnected,
    ProtocolError,
    ReceivedFrame,
    receive_frame,
    receive_frame_or_eof,
    send_frame,
)
from adaptive_vlm.transport.quantization import dequantize, timed
from adaptive_vlm.transport.tensors import TensorInferenceRequest, TensorPayload

LOGGER = logging.getLogger(__name__)
InferenceFunction = Callable[[InferenceRequest], InferenceResult]
TensorInferenceFunction = Callable[[TensorInferenceRequest], InferenceResult]
EventCallback = Callable[[str], None]


@dataclass(frozen=True)
class ServerStats:
    completed_requests: int
    rejected_requests: int
    failed_requests: int


class CloudRequestProcessor:
    """Validate requests and invoke one already-loaded model adapter."""

    def __init__(
        self,
        *,
        protocol_version: int,
        model_fingerprint: str,
        inference_function: InferenceFunction | None = None,
        tensor_inference_function: TensorInferenceFunction | None = None,
        event_callback: EventCallback | None = None,
        state_provider: Callable[[], Mapping[str, MetricValue]] | None = None,
    ) -> None:
        if inference_function is None and tensor_inference_function is None:
            raise ValueError("at least one inference function is required")
        self.protocol_version = protocol_version
        self.model_fingerprint = model_fingerprint
        self._inference_function = inference_function
        self._tensor_inference_function = tensor_inference_function
        paths: list[str] = []
        if inference_function is not None:
            paths.append("raw_image")
        if tensor_inference_function is not None:
            paths += ["projected_synchronous", "projected_int8"]
            if protocol_version >= PROTOCOL_PERSISTENT and available_codecs():
                paths.append("projected_bf16_zstd")
            if protocol_version >= PROTOCOL_PERSISTENT and lossy_codecs_available():
                paths.append("projected_lossy")
        self.supported_paths = tuple(paths)
        self._event_callback = event_callback
        self._state_provider = state_provider
        self._completed_requests = 0
        self._rejected_requests = 0
        self._failed_requests = 0
        self._stats_lock = threading.Lock()
        # Model requests never overlap, whichever connection they arrive on.
        self._model_lock = threading.Lock()
        self._queue_lock = threading.Lock()
        self._waiting = 0
        self._in_service = 0

    @property
    def stats(self) -> ServerStats:
        with self._stats_lock:
            return ServerStats(
                completed_requests=self._completed_requests,
                rejected_requests=self._rejected_requests,
                failed_requests=self._failed_requests,
            )

    @property
    def queue_length(self) -> int:
        """Model requests waiting for the model or in service right now."""

        with self._queue_lock:
            return self._waiting + self._in_service

    def _state(self, *, answering: bool = False) -> dict[str, MetricValue]:
        """The background sample plus the queue; ``answering`` excludes the
        request whose response is being built (it holds the model)."""

        state = dict(self._state_provider()) if self._state_provider else {}
        state["queue_length"] = self.queue_length - (1 if answering else 0)
        return state

    def handle(self, received: ReceivedFrame) -> Frame:
        frame = received.frame
        if frame.message_type is MessageType.HEALTH_REQUEST:
            metadata: dict[str, Any] = {
                "ready": True,
                "model_fingerprint": self.model_fingerprint,
            }
            # The cached background sample and the queue (cloud-load sensing).
            metadata["server_state"] = self._state()
            return Frame(
                version=self.protocol_version,
                message_type=MessageType.HEALTH_RESPONSE,
                request_id=frame.request_id,
                metadata=metadata,
            )
        if frame.message_type is MessageType.CAPABILITY_REQUEST:
            return Frame(
                version=self.protocol_version,
                message_type=MessageType.CAPABILITY_RESPONSE,
                request_id=frame.request_id,
                metadata={
                    "ready": True,
                    "model_fingerprint": self.model_fingerprint,
                    "paths": list(self.supported_paths),
                },
            )
        if frame.message_type is MessageType.WARMUP_REQUEST:
            return Frame(
                version=self.protocol_version,
                message_type=MessageType.WARMUP_RESPONSE,
                request_id=frame.request_id,
                metadata={"received_bytes": len(frame.payload)},
            )
        if frame.message_type not in {
            MessageType.INFERENCE_REQUEST,
            MessageType.TENSOR_REQUEST,
        }:
            self._increment("rejected")
            return self._error(
                frame.request_id,
                code="unsupported_message_type",
                message=f"server does not accept {frame.message_type.value}",
            )
        if frame.metadata["model_fingerprint"] != self.model_fingerprint:
            self._increment("rejected")
            return self._error(
                frame.request_id,
                code="model_fingerprint_mismatch",
                message="requested model fingerprint is not loaded on this server",
            )

        if (
            (
                frame.message_type is MessageType.INFERENCE_REQUEST
                and self._inference_function is None
            )
            or (
                frame.message_type is MessageType.TENSOR_REQUEST
                and self._tensor_inference_function is None
            )
        ):
            self._increment("rejected")
            return self._error(
                frame.request_id,
                code="unsupported_execution_path",
                message=f"server is not configured for {frame.message_type.value}",
            )

        try:
            self._emit(
                f"Request {frame.request_id}: received {received.wire_bytes} bytes; "
                "running model inference"
            )
            with self._queue_lock:
                ahead = self._waiting + self._in_service
                self._waiting += 1
            with self._model_lock:
                with self._queue_lock:
                    self._waiting -= 1
                    self._in_service += 1
                try:
                    if frame.message_type is MessageType.TENSOR_REQUEST:
                        return self._run_tensor_inference(received, ahead)
                    return self._run_image_inference(received, ahead)
                finally:
                    with self._queue_lock:
                        self._in_service -= 1
        except Exception as exc:  # The process must survive one bad model request.
            LOGGER.exception("inference request %s failed", frame.request_id)
            self._emit(f"Request {frame.request_id}: model inference failed")
            self._increment("failed")
            return self._error(
                frame.request_id,
                code="model_error",
                message=f"{type(exc).__name__}: {str(exc)[:1900]}",
            )

    def _run_image_inference(self, received: ReceivedFrame, ahead: int) -> Frame:
        frame = received.frame
        inference_function = self._inference_function
        assert inference_function is not None
        suffix = str(frame.metadata["image_suffix"])
        with tempfile.TemporaryDirectory(prefix="adaptive-vlm-") as directory:
            image_path = Path(directory) / f"input{suffix}"
            image_path.write_bytes(frame.payload)
            request = InferenceRequest(
                request_id=frame.request_id,
                image_path=image_path,
                prompt=str(frame.metadata["prompt"]),
            )
            started_ns = perf_counter_ns()
            result = inference_function(request)
            server_total_ms = (perf_counter_ns() - started_ns) / 1_000_000

        return self._response(received, result, server_total_ms, ahead)

    def _run_tensor_inference(self, received: ReceivedFrame, ahead: int) -> Frame:
        frame = received.frame
        metadata = frame.metadata
        started_ns = perf_counter_ns()
        extra: dict[str, MetricValue] = {}
        codec = cast(str | None, metadata.get("codec"))
        if codec is not None:
            decode_started_ns = perf_counter_ns()
            tensor = get_codec(codec).decode(
                frame.payload,
                shape=tuple(cast(list[int], metadata["shape"])),
                dtype=cast(str, metadata["dtype"]),
                byte_order=cast(str, metadata["byte_order"]),
            )
            extra["codec_decode_ms"] = (perf_counter_ns() - decode_started_ns) / 1e6
            extra["codec"] = codec
        else:
            tensor = TensorPayload(
                shape=tuple(cast(list[int], metadata["shape"])),
                dtype=cast(str, metadata["dtype"]),
                byte_order=cast(str, metadata["byte_order"]),
                layout=cast(str, metadata["layout"]),
                data=frame.payload,
                quantization=cast(str | None, metadata.get("quantization")),
            )
        if tensor.quantization is not None:
            tensor, extra["dequantize_ms"] = timed(dequantize, tensor)
        request = TensorInferenceRequest(
            request_id=frame.request_id,
            prompt=cast(str, metadata["prompt"]),
            tensor=tensor,
        )
        inference_function = self._tensor_inference_function
        assert inference_function is not None
        result = inference_function(request)
        server_total_ms = (perf_counter_ns() - started_ns) / 1_000_000
        return self._response(received, result, server_total_ms, ahead, extra)

    def _response(
        self,
        received: ReceivedFrame,
        result: InferenceResult,
        server_total_ms: float,
        ahead: int,
        extra: Mapping[str, MetricValue] | None = None,
    ) -> Frame:
        frame = received.frame

        if result.request_id != frame.request_id:
            raise ValueError("model result request_id does not match request")
        metrics = {
            f"server_model_{key}": value for key, value in result.metrics.items()
        }
        metrics.update(
            {
                "server_total_ms": server_total_ms,
                "server_request_wire_bytes": received.wire_bytes,
                # Model requests waiting or in service when this one arrived.
                "server_queue_at_arrival": ahead,
                **{f"server_{key}": value for key, value in (extra or {}).items()},
            }
        )
        # A cached background sample: reading it adds no measurable latency.
        metrics.update(
            {
                f"server_state_{key}": value
                for key, value in self._state(answering=True).items()
            }
        )
        self._increment("completed")
        self._emit(
            f"Request {frame.request_id}: completed in {server_total_ms / 1000:.1f}s "
            f"with {len(result.output_token_ids)} output tokens"
        )
        return Frame(
            version=self.protocol_version,
            message_type=MessageType.INFERENCE_RESPONSE,
            request_id=frame.request_id,
            metadata={
                "model_fingerprint": self.model_fingerprint,
                "output_text": result.output_text,
                "output_token_ids": list(result.output_token_ids),
                "metrics": metrics,
            },
        )

    def _error(self, request_id: str, *, code: str, message: str) -> Frame:
        return Frame(
            version=self.protocol_version,
            message_type=MessageType.ERROR,
            request_id=request_id,
            metadata={"code": code, "message": message, "retryable": False},
        )

    def _increment(self, counter: str) -> None:
        with self._stats_lock:
            if counter == "completed":
                self._completed_requests += 1
            elif counter == "rejected":
                self._rejected_requests += 1
            else:
                self._failed_requests += 1

    def _emit(self, message: str) -> None:
        if self._event_callback is not None:
            self._event_callback(message)


class CloudServer:
    """Serve framed requests until graceful shutdown.

    Version 1: one frame per connection, connections one at a time.
    Version 2: each connection in its own thread, frames until the client
    closes it or stays idle longer than ``timeout_seconds``; at most
    ``max_connections`` at once.
    """

    def __init__(
        self,
        *,
        host: str,
        port: int,
        timeout_seconds: float,
        processor: CloudRequestProcessor,
        max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
        max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
        max_connections: int = 16,
    ) -> None:
        if not 0 <= port <= 65535:
            raise ValueError("port must be between 0 and 65535")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if max_connections <= 0:
            raise ValueError("max_connections must be positive")
        self.host = host
        self.port = port
        self.timeout_seconds = timeout_seconds
        self.processor = processor
        self.max_header_bytes = max_header_bytes
        self.max_payload_bytes = max_payload_bytes
        self.max_connections = max_connections
        self._listener: socket.socket | None = None
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._connections: set[socket.socket] = set()
        self._connections_lock = threading.Lock()
        self._threads: list[threading.Thread] = []

    @property
    def is_ready(self) -> bool:
        return self._ready.is_set()

    @property
    def persistent(self) -> bool:
        return self.processor.protocol_version >= PROTOCOL_PERSISTENT

    @property
    def open_connections(self) -> int:
        with self._connections_lock:
            return len(self._connections)

    def start(self) -> None:
        if self._listener is not None:
            raise RuntimeError("server is already started")
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((self.host, self.port))
            listener.listen()
            listener.settimeout(min(self.timeout_seconds, 0.25))
        except Exception:
            listener.close()
            raise
        self.port = int(listener.getsockname()[1])
        self._listener = listener
        self._stop.clear()
        self._ready.set()

    def serve_forever(self) -> None:
        if self._listener is None:
            self.start()
        listener = self._listener
        assert listener is not None
        try:
            while not self._stop.is_set():
                try:
                    connection, _ = listener.accept()
                except TimeoutError:
                    continue
                except OSError:
                    if self._stop.is_set():
                        break
                    raise
                connection.settimeout(self.timeout_seconds)
                if not self.persistent:
                    with connection:
                        self._serve_one(connection)
                    continue
                self._threads = [t for t in self._threads if t.is_alive()]
                with self._connections_lock:
                    full = len(self._connections) >= self.max_connections
                    if not full:
                        self._connections.add(connection)
                if full:
                    LOGGER.warning("connection refused: %d open", self.max_connections)
                    connection.close()
                    continue
                thread = threading.Thread(
                    target=self._serve_persistent, args=(connection,), daemon=True
                )
                self._threads.append(thread)
                thread.start()
        finally:
            listener.close()
            self._listener = None
            self._ready.clear()
            self._close_connections()

    def shutdown(self) -> None:
        self._stop.set()
        listener = self._listener
        if listener is not None:
            listener.close()
        self._close_connections()

    def _close_connections(self) -> None:
        with self._connections_lock:
            connections = list(self._connections)
        for connection in connections:
            with contextlib.suppress(OSError):
                connection.shutdown(socket.SHUT_RDWR)
            connection.close()

    def _send(self, connection: socket.socket, response: Frame) -> None:
        send_frame(
            connection,
            response,
            max_header_bytes=self.max_header_bytes,
            max_payload_bytes=self.max_payload_bytes,
        )

    def _serve_one(self, connection: socket.socket) -> None:
        try:
            received = receive_frame(
                connection,
                expected_version=self.processor.protocol_version,
                max_header_bytes=self.max_header_bytes,
                max_payload_bytes=self.max_payload_bytes,
            )
            self._send(connection, self.processor.handle(received))
        except (PeerDisconnected, ProtocolError, TimeoutError, OSError) as exc:
            LOGGER.warning("connection rejected: %s", exc)

    def _serve_persistent(self, connection: socket.socket) -> None:
        try:
            while not self._stop.is_set():
                received = receive_frame_or_eof(
                    connection,
                    expected_version=self.processor.protocol_version,
                    max_header_bytes=self.max_header_bytes,
                    max_payload_bytes=self.max_payload_bytes,
                )
                if received is None:
                    break
                self._send(connection, self.processor.handle(received))
        except (PeerDisconnected, ProtocolError, TimeoutError, OSError) as exc:
            if not self._stop.is_set():
                LOGGER.warning("connection closed: %s", exc)
        finally:
            with self._connections_lock:
                self._connections.discard(connection)
            connection.close()

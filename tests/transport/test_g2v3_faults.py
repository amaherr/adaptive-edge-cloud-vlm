"""Integration-rehearsal fault injection: a dropped connection mid-tensor, a
codec mismatch and stale cloud sensing. Each fault must fail one attempt
cleanly, leave the server serving, and be visible in what is recorded."""

from __future__ import annotations

import socket
import sys
import threading
import time
from collections.abc import Iterator
from typing import Any

import pytest

from adaptive_vlm.config import TransportConfig
from adaptive_vlm.contracts import InferenceResult
from adaptive_vlm.models.fake import FakeModelAdapter
from adaptive_vlm.scheduler.sensing import BackgroundCloudState, SensingConfig, Sensor
from adaptive_vlm.transport.client import ConnectionPool
from adaptive_vlm.transport.protocol import Frame, MessageType, encode_frame
from adaptive_vlm.transport.server import CloudRequestProcessor, CloudServer
from adaptive_vlm.transport.tensors import TensorInferenceRequest

FINGERPRINT = FakeModelAdapter().metadata.fingerprint
DATA = bytes(range(256)) * 64  # 16 KiB of bf16 "tensor"


def _tensor_frame(request_id: str, *, codec: str | None = None) -> Frame:
    metadata: dict[str, Any] = {
        "prompt": "Describe.",
        "model_fingerprint": FINGERPRINT,
        "shape": [64, 128],
        "dtype": "bfloat16",
        "byte_order": sys.byteorder,
        "layout": "contiguous",
        "nbytes": len(DATA),
    }
    if codec is not None:
        metadata["codec"] = codec
    return Frame(2, MessageType.TENSOR_REQUEST, request_id, metadata, DATA)


@pytest.fixture
def server() -> Iterator[CloudServer]:
    seen: list[str] = []

    def infer(request: TensorInferenceRequest) -> InferenceResult:
        seen.append(request.request_id)
        return InferenceResult(request.request_id, "ok", (1, 2), {})

    instance = CloudServer(
        host="127.0.0.1",
        port=0,
        timeout_seconds=5.0,
        processor=CloudRequestProcessor(
            protocol_version=2,
            model_fingerprint=FINGERPRINT,
            tensor_inference_function=infer,
        ),
    )
    try:
        instance.start()
    except OSError as exc:  # pragma: no cover - sandbox dependent
        pytest.skip(f"loopback port unavailable: {exc}")
    instance.seen = seen  # type: ignore[attr-defined]
    thread = threading.Thread(target=instance.serve_forever, daemon=True)
    thread.start()
    yield instance
    instance.shutdown()
    thread.join(timeout=5)


def _pool(port: int) -> ConnectionPool:
    transport = TransportConfig(
        host="127.0.0.1", port=port, timeout_seconds=5.0, protocol_version=2
    )
    return ConnectionPool(transport, warmup_bytes=0)


def test_a_connection_dropped_mid_tensor_leaves_the_server_serving(
    server: CloudServer,
) -> None:
    wire = encode_frame(_tensor_frame("dropped"))
    with socket.create_connection(("127.0.0.1", server.port), timeout=5) as raw:
        raw.sendall(wire[: len(wire) // 2])  # header and half the tensor
    deadline = time.monotonic() + 5
    while server.open_connections and time.monotonic() < deadline:
        time.sleep(0.01)
    processor = server.processor
    assert server.open_connections == 0
    assert processor.queue_length == 0
    assert processor.stats.completed_requests == 0
    assert server.seen == []  # type: ignore[attr-defined]
    pool = _pool(server.port)
    result = pool.exchange(_tensor_frame("after"))
    assert result.response.message_type is MessageType.INFERENCE_RESPONSE
    assert server.seen == ["after"]  # type: ignore[attr-defined]
    pool.close()


def test_a_server_that_drops_mid_request_fails_one_attempt_only(
    server: CloudServer,
) -> None:
    pool = _pool(server.port)
    pool.exchange(_tensor_frame("first"))
    original = server.processor.handle

    def drop(received: Any) -> Any:
        server._close_connections()  # the connection dies before the reply
        raise OSError("dropped")

    server.processor.handle = drop  # type: ignore[method-assign]
    with pytest.raises(Exception):  # noqa: B017 - any wire failure propagates
        pool.exchange(_tensor_frame("lost"))
    server.processor.handle = original  # type: ignore[method-assign]
    after = pool.exchange(_tensor_frame("recovered"))
    # The pool never retried "lost"; the next attempt opened a new connection.
    assert after.connection_reused is False
    assert server.seen == ["first", "recovered"]  # type: ignore[attr-defined]
    pool.close()


def test_a_codec_mismatch_is_refused_and_the_server_survives(
    server: CloudServer,
) -> None:
    pool = _pool(server.port)
    unknown = pool.exchange(_tensor_frame("unknown", codec="lossy-pca999-int8-v1"))
    assert unknown.response.message_type is MessageType.ERROR
    pytest.importorskip("zstandard")
    # Uncoded bytes labelled as the lossless codec: decoding must fail.
    wrong = pool.exchange(_tensor_frame("wrong", codec="bf16-planes-zstd-v1"))
    assert wrong.response.message_type is MessageType.ERROR
    assert wrong.response.metadata["code"] == "model_error"
    assert server.seen == []  # type: ignore[attr-defined]
    assert server.processor.stats.failed_requests == 2
    ok = pool.exchange(_tensor_frame("fine"))
    assert ok.response.message_type is MessageType.INFERENCE_RESPONSE
    pool.close()


def test_stale_cloud_sensing_is_marked_and_counted() -> None:
    now = [100.0]
    calls = {"n": 0}

    def poll() -> dict[str, Any]:
        calls["n"] += 1
        if calls["n"] > 1:
            raise ConnectionError("cloud unreachable")
        return {"gpu_power_w": 70.0, "sample_age_s": 0.2}

    state = BackgroundCloudState(poll, 0.01, clock=lambda: now[0])
    state.start()
    deadline = time.monotonic() + 5
    while state.poll_errors < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    state.stop()
    config = SensingConfig(
        cloud_power_threshold_w=58.0,
        edge_probe_threshold_ms=20.0,
        max_cloud_state_age_s=5.0,
    )
    sensor = Sensor(
        config, edge_probe=lambda: 1.0, cloud_state=state.latest, network=(1e8, 5.0)
    )
    fresh = sensor.sense()
    assert fresh.cloud_state_source == "health_server_state"
    assert fresh.cloud_load == "C2"
    now[0] += 30.0  # thirty seconds with only failed polls
    stale = sensor.sense()
    assert stale.cloud_state_source == "stale_state"
    assert stale.cloud_load == "C2"  # the last sensed level, flagged
    assert stale.cloud_state_age_s == pytest.approx(30.2)
    assert state.poll_errors >= 1
    with pytest.raises(ValueError, match="maximum cloud state age"):
        SensingConfig(
            cloud_power_threshold_w=58.0,
            edge_probe_threshold_ms=20.0,
            max_cloud_state_age_s=0.0,
        )

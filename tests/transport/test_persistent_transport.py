"""Protocol version 2: persistent connections, warm-up and the connection pool."""

from __future__ import annotations

import io
import socket
import struct
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from adaptive_vlm.config import TransportConfig
from adaptive_vlm.contracts import InferenceResult
from adaptive_vlm.models.fake import FakeModelAdapter
from adaptive_vlm.transport.client import (
    ConnectionPool,
    ExchangeResult,
    exchange_frame,
    host_tcp_settings,
    parse_tcp_info,
    tcp_info,
)
from adaptive_vlm.transport.protocol import (
    Frame,
    MessageType,
    PeerDisconnected,
    ProtocolError,
    encode_frame,
    receive_frame_or_eof,
)
from adaptive_vlm.transport.server import CloudRequestProcessor, CloudServer

FINGERPRINT = FakeModelAdapter().metadata.fingerprint


def _transport(port: int, version: int = 2) -> TransportConfig:
    return TransportConfig(
        host="127.0.0.1", port=port, timeout_seconds=5.0, protocol_version=version
    )


def _health(request_id: str, version: int = 2) -> Frame:
    return Frame(version, MessageType.HEALTH_REQUEST, request_id, {})


@pytest.fixture
def server(request: pytest.FixtureRequest) -> Iterator[CloudServer]:
    version = getattr(request, "param", 2)
    adapter = FakeModelAdapter()
    gate = threading.Event()
    gate.set()

    def slow(inference: Any) -> InferenceResult:
        gate.wait(5)
        return adapter.generate(inference)

    instance = CloudServer(
        host="127.0.0.1",
        port=0,
        timeout_seconds=5.0,
        max_connections=4,
        processor=CloudRequestProcessor(
            protocol_version=version,
            model_fingerprint=FINGERPRINT,
            inference_function=slow,
            tensor_inference_function=adapter.generate_from_payload,
        ),
    )
    try:
        instance.start()
    except OSError as exc:  # pragma: no cover - sandbox dependent
        pytest.skip(f"loopback port unavailable: {exc}")
    instance.gate = gate  # type: ignore[attr-defined]
    thread = threading.Thread(target=instance.serve_forever, daemon=True)
    thread.start()
    yield instance
    instance.shutdown()
    thread.join(timeout=5)


def test_version_2_messages_validate() -> None:
    warm = Frame(2, MessageType.WARMUP_REQUEST, "w", {}, payload=b"\0" * 10)
    assert warm.payload == b"\0" * 10
    with pytest.raises(ProtocolError, match="version 2"):
        Frame(1, MessageType.WARMUP_REQUEST, "w", {})
    Frame(2, MessageType.WARMUP_RESPONSE, "w", {"received_bytes": 10})
    for bad in (-1, True, "10"):
        with pytest.raises(ProtocolError):
            Frame(2, MessageType.WARMUP_RESPONSE, "w", {"received_bytes": bad})
    tensor = {
        "prompt": "p",
        "model_fingerprint": FINGERPRINT,
        "shape": [2, 2],
        "dtype": "bfloat16",
        "byte_order": "little",
        "layout": "contiguous",
        "pipeline": "synchronous",
        "codec": "bf16-planes-zstd-v1",
        "nbytes": 3,
    }
    # A coded payload need not match the shape's raw size.
    Frame(2, MessageType.TENSOR_REQUEST, "t", tensor, payload=b"abc")
    with pytest.raises(ProtocolError, match="version 2"):
        Frame(1, MessageType.TENSOR_REQUEST, "t", tensor, payload=b"abc")
    with pytest.raises(ProtocolError, match="codec"):
        Frame(2, MessageType.TENSOR_REQUEST, "t", {**tensor, "codec": ""}, b"abc")


class _Stream(io.BytesIO):
    def recv(self, size: int) -> bytes:
        return self.read(min(size, 5))


def test_receive_frame_or_eof_distinguishes_clean_close() -> None:
    assert receive_frame_or_eof(_Stream(b""), expected_version=2) is None
    frame = encode_frame(_health("a"))
    received = receive_frame_or_eof(_Stream(frame), expected_version=2)
    assert received is not None and received.frame.request_id == "a"
    with pytest.raises(PeerDisconnected):
        receive_frame_or_eof(_Stream(frame[:2]), expected_version=2)


def test_one_connection_carries_many_requests(server: CloudServer) -> None:
    with socket.create_connection(("127.0.0.1", server.port)) as connection:
        for index in range(3):
            connection.sendall(encode_frame(_health(f"h{index}")))
            reply = receive_frame_or_eof(connection, expected_version=2)
            assert reply is not None
            assert reply.frame.message_type is MessageType.HEALTH_RESPONSE
            assert reply.frame.request_id == f"h{index}"
        connection.sendall(
            encode_frame(Frame(2, MessageType.WARMUP_REQUEST, "w", {}, b"\0" * 4096))
        )
        reply = receive_frame_or_eof(connection, expected_version=2)
        assert reply is not None and reply.frame.metadata == {"received_bytes": 4096}


def test_health_is_answered_while_the_model_is_busy(
    server: CloudServer, tmp_path: Path
) -> None:
    image = tmp_path / "image.ppm"
    image.write_bytes(b"P6 1 1 255 abc")
    gate = server.gate  # type: ignore[attr-defined]
    gate.clear()
    results: list[ExchangeResult] = []
    inference = Frame(
        2,
        MessageType.INFERENCE_REQUEST,
        "i",
        {"prompt": "q", "model_fingerprint": FINGERPRINT, "image_suffix": ".ppm"},
        payload=image.read_bytes(),
    )
    busy = threading.Thread(
        target=lambda: results.append(
            exchange_frame(_transport(server.port), inference)
        )
    )
    busy.start()
    time.sleep(0.2)
    health = exchange_frame(_transport(server.port), _health("h"))
    assert health.response.message_type is MessageType.HEALTH_RESPONSE
    assert busy.is_alive()  # the inference is still waiting for the model
    gate.set()
    busy.join(timeout=5)
    assert results[0].response.message_type is MessageType.INFERENCE_RESPONSE


def test_pool_warms_once_and_reuses_its_connection(server: CloudServer) -> None:
    with ConnectionPool(_transport(server.port), warmup_bytes=64 * 1024) as pool:
        first = pool.exchange(_health("a"))
        second = pool.exchange(_health("b"))
        assert (first.connection_reused, second.connection_reused) == (False, True)
        assert (first.connection_requests, second.connection_requests) == (1, 2)
        assert first.connect_ms > 0 and second.connect_ms == 0.0
        assert pool.opened == 1
        metrics = second.transport_metrics()
        assert metrics["network_connection_reused"] is True
        assert pool.warm(2) == 1 and pool.opened == 2


def test_pool_replaces_a_connection_the_server_closed(server: CloudServer) -> None:
    pool = ConnectionPool(_transport(server.port), warmup_bytes=0)
    assert not pool.exchange(_health("a")).connection_reused
    server._close_connections()
    deadline = time.monotonic() + 5
    while server.open_connections and time.monotonic() < deadline:
        time.sleep(0.01)
    after = pool.exchange(_health("b"))
    assert not after.connection_reused and pool.opened == 2
    pool.close()


def test_pool_closes_a_failed_connection_and_does_not_retry(
    server: CloudServer,
) -> None:
    pool = ConnectionPool(_transport(server.port, version=2), warmup_bytes=0)
    pool.exchange(_health("a"))
    with pytest.raises(Exception):  # noqa: B017 - any wire failure propagates
        pool.exchange(_health("b", version=1))
    assert pool.exchange(_health("c")).connection_reused is False
    pool.close()


def test_pool_needs_protocol_version_2() -> None:
    with pytest.raises(ValueError, match="version 2"):
        ConnectionPool(_transport(1, version=1))
    with pytest.raises(ValueError, match="non-negative"):
        ConnectionPool(_transport(1), warmup_bytes=-1)


@pytest.mark.parametrize("server", [1], indirect=True)
def test_version_1_server_still_closes_after_one_frame(server: CloudServer) -> None:
    with socket.create_connection(("127.0.0.1", server.port)) as connection:
        connection.sendall(encode_frame(_health("a", version=1)))
        assert receive_frame_or_eof(connection, expected_version=1) is not None
        assert receive_frame_or_eof(connection, expected_version=1) is None
    assert not server.persistent


def test_server_refuses_connections_beyond_its_limit(server: CloudServer) -> None:
    held = [socket.create_connection(("127.0.0.1", server.port)) for _ in range(4)]
    deadline = time.monotonic() + 5
    while server.open_connections < 4 and time.monotonic() < deadline:
        time.sleep(0.01)
    extra = socket.create_connection(("127.0.0.1", server.port))
    extra.settimeout(5)
    assert extra.recv(1) == b""  # closed without a reply
    for connection in [*held, extra]:
        connection.close()


def test_tcp_info_parsing_and_host_settings(tmp_path: Path) -> None:
    raw = struct.pack("=8B21I", *([0] * 8), *range(21))
    info = parse_tcp_info(raw)
    assert info["cwnd_segments"] == 18 and info["cwnd_bytes"] == 18 * 2
    assert info["srtt_ms"] == pytest.approx(0.015) and info["rto_ms"] == 0.0
    (tmp_path / "tcp_slow_start_after_idle").write_text("1\n")
    (tmp_path / "tcp_rmem").write_text("4096\t131072  6291456\n")
    assert host_tcp_settings(tmp_path) == {
        "tcp_slow_start_after_idle": "1",
        "tcp_rmem": "4096 131072 6291456",
    }
    with socket.socket() as unconnected:
        result = tcp_info(unconnected)
    assert result is None or "cwnd_segments" in result

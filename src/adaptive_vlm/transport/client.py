"""Request/response exchange for framed TCP clients: one-off or persistent.

``exchange_frame`` opens a new connection per request (protocol version 1, the
pilot's transport). ``ConnectionPool`` keeps persistent connections (version
2, G2 v3): a connection is opened once, warmed with one bulk transfer so its
congestion window has grown before any measured request, and reused. Every
exchange records whether its connection was reused and, on Linux, the TCP
state read just before sending, so a campaign can verify that each measured
attempt ran warm (G2 v3 protocol section 8, gate 9).
"""

from __future__ import annotations

import socket
import struct
import sys
import threading
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from adaptive_vlm.config import TransportConfig
from adaptive_vlm.timing import perf_counter_ns
from adaptive_vlm.transport.protocol import (
    PROTOCOL_PERSISTENT,
    Frame,
    MessageType,
    ProtocolError,
    receive_frame,
    send_frame,
)

DEFAULT_WARMUP_BYTES = 1024 * 1024
# struct tcp_info: 8 one-byte fields, then 32-bit fields from tcpi_rto on.
_TCP_INFO = struct.Struct("=8B21I")
_TCP_INFO_FIELDS = {"rto_us": 0, "snd_mss": 2, "rtt_us": 15, "ssthresh": 17, "cwnd": 18}


class PreInferenceConnectionError(ConnectionError):
    """The TCP connection failed before request bytes could be sent."""


@dataclass(frozen=True)
class ExchangeResult:
    response: Frame
    request_wire_bytes: int
    response_wire_bytes: int
    connect_ms: float = 0.0
    send_ms: float = 0.0
    receive_ms: float = 0.0
    connection_reused: bool = False
    connection_requests: int = 1
    tcp_before: Mapping[str, float | int] | None = None

    def transport_metrics(self) -> dict[str, float | int | bool | None]:
        """Connection reuse and TCP state, prefixed for request metrics."""

        metrics: dict[str, float | int | bool | None] = {
            "network_connection_reused": self.connection_reused,
            "network_connection_requests": self.connection_requests,
        }
        for key, value in (self.tcp_before or {}).items():
            metrics[f"network_tcp_{key}_before"] = value
        return metrics


def tcp_info(connection: socket.socket) -> dict[str, float | int] | None:
    """Congestion window, MSS, smoothed RTT and RTO (Linux only, else None)."""

    option = getattr(socket, "TCP_INFO", None)
    if option is None or not sys.platform.startswith("linux"):
        return None
    try:
        raw = connection.getsockopt(socket.IPPROTO_TCP, option, _TCP_INFO.size)
    except OSError:
        return None
    if len(raw) < _TCP_INFO.size:
        return None
    return parse_tcp_info(raw)


def parse_tcp_info(raw: bytes) -> dict[str, float | int]:
    values = _TCP_INFO.unpack_from(raw)[8:]
    fields = {name: values[index] for name, index in _TCP_INFO_FIELDS.items()}
    return {
        "cwnd_segments": fields["cwnd"],
        "cwnd_bytes": fields["cwnd"] * fields["snd_mss"],
        "ssthresh_segments": fields["ssthresh"],
        "srtt_ms": fields["rtt_us"] / 1000.0,
        "rto_ms": fields["rto_us"] / 1000.0,
    }


def host_tcp_settings(root: Path = Path("/proc/sys/net/ipv4")) -> dict[str, str]:
    """The kernel settings that decide how warm an idle connection stays."""

    settings = {}
    for name in (
        "tcp_slow_start_after_idle",
        "tcp_congestion_control",
        "tcp_rmem",
        "tcp_wmem",
    ):
        path = root / name
        try:
            settings[name] = " ".join(path.read_text(encoding="utf-8").split())
        except OSError:
            continue
    return settings


def exchange_frame(transport: TransportConfig, frame: Frame) -> ExchangeResult:
    connect_started_ns = perf_counter_ns()
    try:
        connection = socket.create_connection(
            (transport.host, transport.port),
            timeout=transport.timeout_seconds,
        )
    except OSError as exc:
        raise PreInferenceConnectionError(str(exc)) from exc
    connect_ms = (perf_counter_ns() - connect_started_ns) / 1_000_000
    try:
        connection.settimeout(transport.timeout_seconds)
        return _exchange_on(connection, transport, frame, connect_ms=connect_ms)
    finally:
        connection.close()


def _exchange_on(
    connection: socket.socket,
    transport: TransportConfig,
    frame: Frame,
    *,
    connect_ms: float = 0.0,
    reused: bool = False,
    requests: int = 1,
    observe_tcp: bool = False,
) -> ExchangeResult:
    before = tcp_info(connection) if observe_tcp else None
    send_started_ns = perf_counter_ns()
    sent = send_frame(connection, frame)
    send_ms = (perf_counter_ns() - send_started_ns) / 1_000_000
    receive_started_ns = perf_counter_ns()
    received = receive_frame(connection, expected_version=transport.protocol_version)
    receive_ms = (perf_counter_ns() - receive_started_ns) / 1_000_000
    return ExchangeResult(
        response=received.frame,
        request_wire_bytes=sent,
        response_wire_bytes=received.wire_bytes,
        connect_ms=connect_ms,
        send_ms=send_ms,
        receive_ms=receive_ms,
        connection_reused=reused,
        connection_requests=requests,
        tcp_before=before,
    )


@dataclass
class _Connection:
    socket: socket.socket
    requests: int = 0
    warmup_ms: float = 0.0


def _alive(connection: socket.socket) -> bool:
    """False if the peer closed the idle connection (EOF or reset pending)."""

    try:
        connection.setblocking(False)
        try:
            data = connection.recv(1, socket.MSG_PEEK)
        except BlockingIOError:
            return True
        except OSError:
            return False
        return bool(data)
    finally:
        connection.setblocking(True)


@dataclass
class ConnectionPool:
    """Persistent, pre-warmed connections to one server (protocol version 2).

    A new connection sends one ``WARMUP_REQUEST`` of ``warmup_bytes`` before
    its first request, so slow start is over before any measured transfer.
    Connections are reused in last-in, first-out order, so a configuration
    whose requests run one at a time always gets the same warm connection.
    The pool never retries a failed request: the connection is closed and
    the error propagates, so the attempt is recorded as failed.
    """

    transport: TransportConfig
    warmup_bytes: int = DEFAULT_WARMUP_BYTES
    connector: Callable[..., socket.socket] = socket.create_connection
    _idle: list[_Connection] = field(default_factory=list, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    opened: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.transport.protocol_version < PROTOCOL_PERSISTENT:
            raise ValueError("persistent connections need protocol version 2")
        if self.warmup_bytes < 0:
            raise ValueError("warm-up bytes must be non-negative")

    def _open(self) -> _Connection:
        try:
            sock = self.connector(
                (self.transport.host, self.transport.port),
                timeout=self.transport.timeout_seconds,
            )
        except OSError as exc:
            raise PreInferenceConnectionError(str(exc)) from exc
        sock.settimeout(self.transport.timeout_seconds)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        connection = _Connection(sock)
        started_ns = perf_counter_ns()
        try:
            if self.warmup_bytes:
                self._warm(connection)
        except BaseException:
            sock.close()
            raise
        connection.warmup_ms = (perf_counter_ns() - started_ns) / 1_000_000
        with self._lock:
            self.opened += 1
        return connection

    def _warm(self, connection: _Connection) -> None:
        request_id = f"warmup-{uuid.uuid4().hex}"
        result = _exchange_on(
            connection.socket,
            self.transport,
            Frame(
                version=self.transport.protocol_version,
                message_type=MessageType.WARMUP_REQUEST,
                request_id=request_id,
                metadata={},
                payload=bytes(self.warmup_bytes),
            ),
        )
        response = result.response
        if (
            response.message_type is not MessageType.WARMUP_RESPONSE
            or response.request_id != request_id
            or response.metadata["received_bytes"] != self.warmup_bytes
        ):
            raise ProtocolError("server did not acknowledge the warm-up transfer")

    def _acquire(self) -> tuple[_Connection, bool, float]:
        while True:
            with self._lock:
                connection = self._idle.pop() if self._idle else None
            if connection is None:
                started_ns = perf_counter_ns()
                opened = self._open()
                return opened, False, (perf_counter_ns() - started_ns) / 1_000_000
            if _alive(connection.socket):
                return connection, True, 0.0
            connection.socket.close()

    def warm(self, count: int = 1) -> int:
        """Make sure ``count`` warm connections are idle; return how many opened."""

        with self._lock:
            missing = max(0, count - len(self._idle))
        opened = [self._open() for _ in range(missing)]
        with self._lock:
            self._idle.extend(opened)
        return len(opened)

    def exchange(self, frame: Frame) -> ExchangeResult:
        connection, reused, connect_ms = self._acquire()
        try:
            result = _exchange_on(
                connection.socket,
                self.transport,
                frame,
                connect_ms=connect_ms,
                reused=reused,
                requests=connection.requests + 1,
                observe_tcp=True,
            )
        except BaseException:
            connection.socket.close()
            raise
        connection.requests += 1
        with self._lock:
            self._idle.append(connection)
        return result

    def close(self) -> None:
        with self._lock:
            idle, self._idle = self._idle, []
        for connection in idle:
            connection.socket.close()

    def __enter__(self) -> ConnectionPool:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

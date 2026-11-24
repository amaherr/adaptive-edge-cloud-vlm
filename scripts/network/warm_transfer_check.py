"""Gate L1 transport check: warm versus cold transfers of a split-sized payload.

Sends ``--payload-bytes`` (default 2,986,476, the pilot's bf16 tensor frame)
in warm-up frames, ``--transfers`` times each way:

- **cold:** a new TCP connection per transfer (protocol version 1 behaviour:
  handshake plus slow start every time);
- **warm:** one persistent connection from ``ConnectionPool``, warmed once
  before the first measured transfer.

``--idle-ms`` waits between transfers, as the edge's own compute does between
requests; with ``tcp_slow_start_after_idle = 1`` a long enough idle gap shrinks
the window again. By default the script starts its own version 2 server on
loopback. ``--netem-delay-ms D`` adds D ms of delay to the loopback device
(``sudo tc``; both directions cross it, so the RTT grows by 2 D) and removes it
afterwards; without it the RTT is that of loopback and the comparison is only
a functional check. Prints and writes one JSON record.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import Any

from adaptive_vlm.config import TransportConfig
from adaptive_vlm.contracts import InferenceRequest, InferenceResult
from adaptive_vlm.transport.client import (
    ConnectionPool,
    ExchangeResult,
    exchange_frame,
    host_tcp_settings,
)
from adaptive_vlm.transport.protocol import Frame, MessageType
from adaptive_vlm.transport.server import CloudRequestProcessor, CloudServer

FINGERPRINT = "0" * 64
PILOT_BF16_FRAME_BYTES = 2_986_476


def _refuse(_request: InferenceRequest) -> InferenceResult:
    raise RuntimeError("the transfer check serves warm-up frames only")


@contextmanager
def loopback_server(port: int) -> Iterator[CloudServer]:
    server = CloudServer(
        host="127.0.0.1",
        port=port,
        timeout_seconds=60.0,
        processor=CloudRequestProcessor(
            protocol_version=2,
            model_fingerprint=FINGERPRINT,
            inference_function=_refuse,
        ),
    )
    server.start()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join(timeout=5)


@contextmanager
def netem_delay(delay_ms: float | None, device: str = "lo") -> Iterator[None]:
    if not delay_ms:
        yield
        return
    base = ["sudo", "-n", "tc", "qdisc"]
    subprocess.run(
        [*base, "replace", "dev", device, "root", "netem", "delay", f"{delay_ms}ms"],
        check=True,
    )
    try:
        yield
    finally:
        subprocess.run([*base, "del", "dev", device, "root"], check=False)


def _frame(payload_bytes: int) -> Frame:
    return Frame(
        version=2,
        message_type=MessageType.WARMUP_REQUEST,
        request_id=f"transfer-{uuid.uuid4().hex}",
        metadata={},
        payload=bytes(payload_bytes),
    )


def _timed(exchange: Any, payload_bytes: int) -> tuple[float, ExchangeResult]:
    started = time.perf_counter()
    result = exchange(_frame(payload_bytes))
    elapsed = (time.perf_counter() - started) * 1000
    if result.response.metadata.get("received_bytes") != payload_bytes:
        raise RuntimeError("server did not receive the whole transfer")
    return elapsed, result


def measure(
    transport: TransportConfig,
    *,
    payload_bytes: int,
    transfers: int,
    idle_ms: float,
    warmup_bytes: int,
) -> dict[str, Any]:
    cold, warm = [], []
    cwnd: list[int] = []
    for _ in range(transfers):
        elapsed, _result = _timed(
            lambda frame: exchange_frame(transport, frame), payload_bytes
        )
        cold.append(elapsed)
        time.sleep(idle_ms / 1000)
    with ConnectionPool(transport, warmup_bytes=warmup_bytes) as pool:
        pool.warm(1)
        for _ in range(transfers):
            time.sleep(idle_ms / 1000)
            elapsed, result = _timed(pool.exchange, payload_bytes)
            if not result.connection_reused:
                raise RuntimeError("a warm transfer did not reuse its connection")
            warm.append(elapsed)
            if result.tcp_before:
                cwnd.append(int(result.tcp_before["cwnd_segments"]))
    return {
        "cold_ms": cold,
        "warm_ms": warm,
        "cold_median_ms": median(cold),
        "warm_median_ms": median(warm),
        "warm_saves_ms": median(cold) - median(warm),
        "warm_beats_cold": median(warm) < median(cold),
        "warm_cwnd_segments_before": cwnd,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=None, help="an existing v2 server")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--payload-bytes", type=int, default=PILOT_BF16_FRAME_BYTES)
    parser.add_argument("--transfers", type=int, default=20)
    parser.add_argument("--idle-ms", type=float, default=0.0)
    parser.add_argument("--warmup-bytes", type=int, default=1024 * 1024)
    parser.add_argument("--netem-delay-ms", type=float, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    def run(port: int) -> dict[str, Any]:
        transport = TransportConfig(
            host=args.host or "127.0.0.1",
            port=port,
            timeout_seconds=120.0,
            protocol_version=2,
        )
        with netem_delay(args.netem_delay_ms):
            return measure(
                transport,
                payload_bytes=args.payload_bytes,
                transfers=args.transfers,
                idle_ms=args.idle_ms,
                warmup_bytes=args.warmup_bytes,
            )

    if args.host:
        result = run(args.port)
    else:
        with loopback_server(args.port) as server:
            result = run(server.port)
    record = {
        "measured_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "payload_bytes": args.payload_bytes,
        "transfers": args.transfers,
        "idle_ms": args.idle_ms,
        "warmup_bytes": args.warmup_bytes,
        "netem_delay_ms": args.netem_delay_ms,
        "added_rtt_ms": 2 * args.netem_delay_ms if args.netem_delay_ms else 0.0,
        "server": args.host or "in-process loopback",
        "host_tcp_settings": host_tcp_settings(),
        **result,
    }
    text = json.dumps(record, indent=1, sort_keys=True)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

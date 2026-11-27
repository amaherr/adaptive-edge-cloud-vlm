"""Phase 10: the bounded retries the G2 v3 campaign showed are needed."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from adaptive_vlm.campaign.network import IPERF_ATTEMPTS, measure_network
from adaptive_vlm.commands.interleaved import wait_for_cuda

GOOD = {
    "end": {
        "sum_received": {"bits_per_second": 1e8},
        "sum_sent": {"bits_per_second": 1e8, "retransmits": 0},
    }
}
BROKEN = {"start": {}, "end": {}, "error": "the server is busy running a test"}
ECHO = {"rtt_ms": {"median": 20.0}}


class Runner:
    def __init__(self, reverse_results: list[dict]) -> None:
        self.reverse = list(reverse_results)
        self.calls: list[list[str]] = []

    def __call__(self, command: Sequence[str]) -> str:
        self.calls.append(list(command))
        if command[0] != "iperf3":
            return json.dumps(ECHO)
        if "-R" in command:
            return json.dumps(self.reverse.pop(0))
        return json.dumps(GOOD)


def test_a_missing_iperf_summary_is_retried() -> None:
    runner = Runner([BROKEN, GOOD])
    result = measure_network("h", 1, 2, echo_script=Path("echo.py"), run=runner)
    assert result["cloud_to_edge_receiver_bps"] == 1e8
    assert sum("-R" in c for c in runner.calls) == 2


def test_iperf_gives_up_after_the_bounded_attempts() -> None:
    runner = Runner([BROKEN] * IPERF_ATTEMPTS)
    with pytest.raises(RuntimeError, match="no summary"):
        measure_network("h", 1, 2, echo_script=Path("echo.py"), run=runner)


def test_wait_for_cuda_retries_then_succeeds_or_fails() -> None:
    results = iter([1, 1, 0])
    pauses: list[float] = []
    assert wait_for_cuda(5, 2.0, run=lambda: next(results), sleep=pauses.append) == 3
    assert pauses == [2.0, 2.0]
    with pytest.raises(RuntimeError, match="no CUDA GPU"):
        wait_for_cuda(3, 0.0, run=lambda: 1, sleep=lambda _: None)

"""G2 v3 preflight: warm-link TCP setting and fast-rate verification."""

from __future__ import annotations

from typing import Any

import pytest

from adaptive_vlm.campaign.network import (
    slow_start_after_idle_failures,
    verify_rates,
)


def test_slow_start_after_idle_must_be_off_on_both_hosts() -> None:
    assert slow_start_after_idle_failures({"edge": "0\n", "cloud": "0"}) == []
    failures = slow_start_after_idle_failures({"edge": "0\n", "cloud": "1\n"})
    assert failures == ["cloud: net.ipv4.tcp_slow_start_after_idle = '1', need 0"]


class FakeNetwork:
    """Achieves a rate up to ``ceiling_mbps``; RTT = baseline + 2 x delay."""

    controlled = True

    def __init__(self, ceiling_mbps: float, *, fail_clear: bool = False) -> None:
        self.ceiling = ceiling_mbps
        self.fail_clear = fail_clear
        self.events: list[Any] = []
        self.rate = 0.0
        self.delay = 0.0

    def apply(self, *, rate_mbps: float, delay_ms: float, owned: bool) -> None:
        self.events.append(("apply", rate_mbps, owned))
        self.rate, self.delay = rate_mbps, delay_ms

    def measure(self) -> dict[str, Any]:
        achieved = min(self.rate, self.ceiling) * 1e6
        return {
            "edge_to_cloud_receiver_bps": achieved,
            "cloud_to_edge_receiver_bps": achieved,
            "echo_median_rtt_ms": 0.3 + 2 * self.delay,
        }

    def clear(self) -> list[str]:
        self.events.append("clear")
        return ["boom"] if self.fail_clear else []


def test_every_fast_rate_is_checked_and_shaping_cleared() -> None:
    network = FakeNetwork(ceiling_mbps=2000)
    record = verify_rates(
        network, [1000, 300, 750, 500], delay_ms=2.5, baseline_rtt_ms=0.3
    )
    assert [r["rate_mbps"] for r in record["rates"]] == [300, 500, 750, 1000]
    assert record["all_verified"] and record["highest_verified_mbps"] == 1000
    assert network.events[0] == ("apply", 300, False)
    assert network.events[1] == ("apply", 500, True)
    assert network.events[-1] == "clear" and record["clear_errors"] == []


def test_a_rate_the_pair_cannot_carry_is_reported_with_the_fallback() -> None:
    network = FakeNetwork(ceiling_mbps=550)
    record = verify_rates(
        network, [300, 500, 750, 1000], delay_ms=2.5, baseline_rtt_ms=0.3
    )
    assert not record["all_verified"]
    assert record["highest_verified_mbps"] == 500  # 550 is below 750 - 20%
    failed = [r for r in record["rates"] if not r["verified"]]
    assert [r["rate_mbps"] for r in failed] == [750, 1000]
    assert "outside 1000" in failed[1]["failures"][0]


def test_shaping_is_cleared_even_when_a_measurement_fails() -> None:
    network = FakeNetwork(ceiling_mbps=2000, fail_clear=True)

    def broken() -> dict[str, Any]:
        raise RuntimeError("iperf3 died")

    network.measure = broken  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="iperf3"):
        verify_rates(network, [300], delay_ms=2.5, baseline_rtt_ms=0.3)
    assert network.events[-1] == "clear"

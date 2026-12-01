"""netem shaping with an explicit queue limit, drop accounting and live probes.

Measurement tolerances are G2's (protocol section 5): iperf3 receiver rate
within 20% of the target in both directions, echo RTT within max(5 ms, 20% of
the added RTT) of the unshaped baseline plus the added RTT.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

Runner = Callable[[Sequence[str]], str]

_RATE_UNITS = {"bit": 1e-6, "Kbit": 1e-3, "Mbit": 1.0, "Gbit": 1e3}
_TIME_UNITS = {"us": 1e-3, "ms": 1.0, "s": 1e3}


@dataclass(frozen=True)
class QdiscState:
    kind: str
    rate_mbps: float | None
    delay_ms: float | None
    limit_packets: int | None
    sent_packets: int | None
    dropped: int | None
    overlimits: int | None
    raw: str


def netem_command(
    interface: str, *, rate_mbps: float, delay_ms: float, limit_packets: int
) -> list[str]:
    return [
        "sudo",
        "-n",
        "tc",
        "qdisc",
        "replace",
        "dev",
        interface,
        "root",
        "netem",
        "delay",
        f"{delay_ms:g}ms",
        "rate",
        f"{rate_mbps:g}mbit",
        "limit",
        str(limit_packets),
    ]


def delete_command(interface: str) -> list[str]:
    return ["sudo", "-n", "tc", "qdisc", "del", "dev", interface, "root"]


def show_command(interface: str) -> list[str]:
    return ["tc", "-s", "qdisc", "show", "dev", interface]


def parse_qdisc(output: str) -> QdiscState:
    """Parse the root qdisc from ``tc -s qdisc show`` output."""

    lines = [line for line in output.splitlines() if line.strip()]
    if not lines:
        raise ValueError("empty tc output")
    first = lines[0]
    kind_match = re.match(r"qdisc\s+(\S+)", first)
    if kind_match is None:
        raise ValueError(f"unrecognised tc output: {first}")
    rate = re.search(r"\brate\s+([\d.]+)(bit|Kbit|Mbit|Gbit)", first)
    delay = re.search(r"\bdelay\s+([\d.]+)(us|ms|s)\b", first)
    limit = re.search(r"\blimit\s+(\d+)", first)
    stats = re.search(
        r"Sent\s+\d+\s+bytes\s+(\d+)\s+pkt\s+\(dropped\s+(\d+),\s+overlimits\s+(\d+)",
        output,
    )
    return QdiscState(
        kind=kind_match[1],
        rate_mbps=float(rate[1]) * _RATE_UNITS[rate[2]] if rate else None,
        delay_ms=float(delay[1]) * _TIME_UNITS[delay[2]] if delay else None,
        limit_packets=int(limit[1]) if limit else None,
        sent_packets=int(stats[1]) if stats else None,
        dropped=int(stats[2]) if stats else None,
        overlimits=int(stats[3]) if stats else None,
        raw=first,
    )


def check_netem(
    state: QdiscState,
    *,
    interface: str,
    rate_mbps: float,
    delay_ms: float,
    limit_packets: int,
) -> None:
    if state.kind != "netem":
        raise RuntimeError(f"expected netem on {interface}: {state.raw}")
    if state.rate_mbps is None or abs(state.rate_mbps - rate_mbps) > 0.01:
        raise RuntimeError(f"wrong rate on {interface}: {state.raw}")
    if state.delay_ms is None or abs(state.delay_ms - delay_ms) > 0.01:
        raise RuntimeError(f"wrong delay on {interface}: {state.raw}")
    if state.limit_packets != limit_packets:
        raise RuntimeError(f"wrong queue limit on {interface}: {state.raw}")
    if state.dropped is None:
        raise RuntimeError(f"no drop statistics on {interface}: {state.raw}")


def is_default_qdisc(state: QdiscState) -> bool:
    return state.kind in {"mq", "noqueue", "fq_codel", "pfifo_fast"}


IPERF_ATTEMPTS = 3


def _iperf_json(execute: Runner, arguments: Sequence[str]) -> dict[str, Any]:
    result: dict[str, Any] = json.loads(execute(arguments))
    return result


def _iperf_with_summary(measure: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """An iperf3 JSON result with both summaries, retried a bounded number of times.

    In the G2 v3 campaign one reverse run returned JSON without ``sum_received``
    (an iperf3 error object, for example a busy server); a fresh run fixes it.
    """

    result: dict[str, Any] = {}
    for _ in range(IPERF_ATTEMPTS):
        result = measure()
        end = result.get("end") or {}
        if "sum_received" in end and "sum_sent" in end:
            return result
    raise RuntimeError(
        f"iperf3 returned no summary in {IPERF_ATTEMPTS} runs: "
        f"{str(result.get('error', result))[:300]}"
    )


def measure_network(
    host: str,
    iperf_port: int,
    echo_port: int,
    *,
    echo_script: Path,
    run: Runner | None = None,
) -> dict[str, Any]:
    """Two 8 s iperf3 runs (edge to cloud, then reverse) and 10 TCP echoes."""

    execute = run or _run
    iperf = []
    for reverse in (False, True):
        command = ["iperf3", "-c", host, "-p", str(iperf_port), "-t", "8", "-O", "1"]
        arguments = [*command, "-J", *(["-R"] if reverse else [])]
        iperf.append(_iperf_with_summary(partial(_iperf_json, execute, arguments)))
    echo = json.loads(
        execute(
            [
                sys.executable,
                str(echo_script),
                "client",
                "--host",
                host,
                "--port",
                str(echo_port),
                "--count",
                "10",
                "--warmup",
                "2",
            ]
        )
    )
    forward, backward = iperf
    return {
        "collected_at_utc": datetime.now(UTC).isoformat(),
        "forward_iperf": forward,
        "reverse_iperf": backward,
        "echo": echo,
        "edge_to_cloud_receiver_bps": forward["end"]["sum_received"]["bits_per_second"],
        "cloud_to_edge_receiver_bps": backward["end"]["sum_received"][
            "bits_per_second"
        ],
        "edge_sender_retransmissions": forward["end"]["sum_sent"].get("retransmits"),
        "cloud_sender_retransmissions": backward["end"]["sum_sent"].get("retransmits"),
        "echo_median_rtt_ms": echo["rtt_ms"]["median"],
    }


def measurement_failures(
    measurement: dict[str, Any],
    *,
    rate_mbps: float,
    added_rtt_ms: float,
    baseline_rtt_ms: float,
) -> list[str]:
    """Reasons a live measurement misses the target condition (empty = pass)."""

    failures = []
    target = rate_mbps * 1_000_000
    for name in ("edge_to_cloud_receiver_bps", "cloud_to_edge_receiver_bps"):
        actual = float(measurement[name])
        if not 0.8 * target <= actual <= 1.2 * target:
            failures.append(f"{name}={actual:.0f} outside {rate_mbps} Mb/s ±20%")
    expected = baseline_rtt_ms + added_rtt_ms
    actual_rtt = float(measurement["echo_median_rtt_ms"])
    if abs(actual_rtt - expected) > max(5.0, 0.2 * added_rtt_ms):
        failures.append(f"echo RTT {actual_rtt:.2f} ms, expected {expected:.2f} ms")
    return failures


def _run(command: Sequence[str]) -> str:
    result = subprocess.run(
        list(command), check=True, capture_output=True, text=True, timeout=90
    )
    return result.stdout


class LoopbackNetwork:
    """Rehearsal stand-in: no shaping, no probes; records an uncontrolled path."""

    controlled = False

    def qdiscs(self) -> dict[str, QdiscState]:
        return {}

    def apply(self, *, rate_mbps: float, delay_ms: float, owned: bool) -> None:
        return None

    def verify(self, *, rate_mbps: float, delay_ms: float) -> dict[str, QdiscState]:
        return {}

    def clear(self) -> list[str]:
        return []

    def measure(self) -> dict[str, Any]:
        return {"collected_at_utc": datetime.now(UTC).isoformat(), "controlled": False}


CLASSIFIED_ROOT = "7b00:"
CLASSIFIED_NETEM = "7b01:"
CLASSIFIED_CLASS = "7b00:3"


def parse_qdiscs(output: str) -> list[tuple[str, str, QdiscState]]:
    """All qdiscs in ``tc -s qdisc show`` output as (handle, parent, state).

    ``parent`` is ``"root"`` for the root qdisc.
    """

    blocks: list[list[str]] = []
    for line in output.splitlines():
        if line.startswith("qdisc "):
            blocks.append([line])
        elif blocks and line.strip():
            blocks[-1].append(line)
    result = []
    for block in blocks:
        head = block[0]
        handle = head.split()[2]
        parent_match = re.search(r"\bparent\s+(\S+)", head)
        parent = (
            "root"
            if " root " in f"{head} "
            else (parent_match[1] if parent_match else "?")
        )
        result.append((handle, parent, parse_qdisc("\n".join(block))))
    return result


def classified_commands(
    *,
    interface: str,
    peer_address: str,
    ports: Sequence[int],
    match_destination_port: bool,
    rate_mbps: float,
    delay_ms: float,
    limit_packets: int,
    privilege: Sequence[str] = ("sudo", "-n"),
) -> list[list[str]]:
    """netem only on TCP to ``peer_address`` on the experiment ports.

    A prio root sends everything to band 1 (unshaped); flower filters move
    the experiment flows to band 3, whose child is netem. The edge matches
    destination ports (requests to the cloud's services); the cloud matches
    source ports (its responses back to the edge).
    """

    tc = [*privilege, "tc"]
    commands = [
        [
            *tc, "qdisc", "replace", "dev", interface, "root",
            "handle", CLASSIFIED_ROOT, "prio", "bands", "3",
            "priomap", *(["0"] * 16),
        ],
        [
            *tc, "qdisc", "replace", "dev", interface,
            "parent", CLASSIFIED_CLASS, "handle", CLASSIFIED_NETEM,
            "netem", "delay", f"{delay_ms:g}ms", "rate", f"{rate_mbps:g}mbit",
            "limit", str(limit_packets),
        ],
    ]  # fmt: skip
    for preference, port in enumerate(ports, 10):
        commands.append(
            [
                *tc, "filter", "replace", "dev", interface,
                "parent", CLASSIFIED_ROOT, "protocol", "ip",
                "pref", str(preference), "flower", "ip_proto", "tcp",
                "dst_ip", peer_address,
                "dst_port" if match_destination_port else "src_port", str(port),
                "classid", CLASSIFIED_CLASS,
            ]
        )  # fmt: skip
    return commands


class ClassifiedNetwork:
    """Shape only edge-cloud experiment traffic on both hosts' egress.

    SSM, S3 and administration share the interface with the experiment, so
    netem sits under a classifier on the peer address and the experiment
    ports, and management traffic is untouched. Drop accounting reads the
    netem child's counters.
    """

    controlled = True

    def __init__(
        self,
        *,
        edge_interface: str,
        cloud_interface: str,
        cloud_host: str,
        iperf_port: int,
        echo_port: int,
        limit_packets: int,
        echo_script: Path,
        edge_address: str,
        remote: Runner,
        local: Runner | None = None,
        privilege: Sequence[str] = ("sudo", "-n"),
    ) -> None:
        self.edge_interface = edge_interface
        self.cloud_interface = cloud_interface
        self.cloud_host = cloud_host
        self.iperf_port = iperf_port
        self.echo_port = echo_port
        self.limit_packets = limit_packets
        self.echo_script = echo_script
        self.local = local or _run
        self.remote = remote
        self.edge_address = edge_address
        self.privilege = tuple(privilege)
        self.ports = (5050, self.iperf_port, self.echo_port)

    def _peers(self) -> tuple[tuple[str, Runner, str], ...]:
        return (
            ("edge", self.local, self.edge_interface),
            ("cloud", self.remote, self.cloud_interface),
        )

    def measure(self) -> dict[str, Any]:
        return measure_network(
            self.cloud_host,
            self.iperf_port,
            self.echo_port,
            echo_script=self.echo_script,
            run=self.local,
        )

    def _all(self) -> dict[str, list[tuple[str, str, QdiscState]]]:
        return {
            name: parse_qdiscs(run(show_command(interface)))
            for name, run, interface in self._peers()
        }

    def qdiscs(self) -> dict[str, QdiscState]:
        return {
            name: next(state for _, parent, state in entries if parent == "root")
            for name, entries in self._all().items()
        }

    def _is_ours(self, entries: list[tuple[str, str, QdiscState]]) -> bool:
        return any(
            handle == CLASSIFIED_ROOT and parent == "root"
            for handle, parent, _ in entries
        )

    def apply(self, *, rate_mbps: float, delay_ms: float, owned: bool) -> None:
        all_entries = self._all()
        for name, entries in all_entries.items():
            root = next(state for _, parent, state in entries if parent == "root")
            if not is_default_qdisc(root) and not (owned and self._is_ours(entries)):
                raise RuntimeError(
                    f"unexpected {name} qdisc; inspect first: {root.raw}"
                )
        peers = {"edge": self.cloud_host, "cloud": self.edge_address}
        for name, run, interface in self._peers():
            if self._is_ours(all_entries[name]):
                # The kernel refuses to "replace" an existing flower filter at
                # the same priority (found on AWS during the test run's setup).
                # Remove our root, and its filters with it, then build the new
                # condition. The supervisor only reshapes between sub-blocks.
                run([*self.privilege, "tc", "qdisc", "del", "dev", interface, "root"])
            for command in classified_commands(
                interface=interface,
                peer_address=peers[name],
                ports=self.ports,
                match_destination_port=name == "edge",
                rate_mbps=rate_mbps,
                delay_ms=delay_ms,
                limit_packets=self.limit_packets,
                privilege=self.privilege,
            ):
                run(command)

    def verify(self, *, rate_mbps: float, delay_ms: float) -> dict[str, QdiscState]:
        states: dict[str, QdiscState] = {}
        all_entries = self._all()
        for name, run, interface in self._peers():
            entries = all_entries[name]
            if not self._is_ours(entries):
                raise RuntimeError(f"classified root missing on {name} ({interface})")
            child = next(
                (
                    state
                    for handle, parent, state in entries
                    if handle == CLASSIFIED_NETEM and parent == CLASSIFIED_CLASS
                ),
                None,
            )
            if child is None:
                raise RuntimeError(f"netem class missing on {name} ({interface})")
            check_netem(
                child,
                interface=interface,
                rate_mbps=rate_mbps,
                delay_ms=delay_ms,
                limit_packets=self.limit_packets,
            )
            filters = run(
                ["tc", "filter", "show", "dev", interface, "parent", CLASSIFIED_ROOT]
            )
            key = "dst_port" if name == "edge" else "src_port"
            for port in self.ports:
                if not re.search(rf"\b{key}\s+{port}\b", filters):
                    raise RuntimeError(f"{name} filter for port {port} is missing")
            states[name] = child
        return states

    def clear(self) -> list[str]:
        errors = []
        for name, run, interface in self._peers():
            try:
                if self._is_ours(parse_qdiscs(run(show_command(interface)))):
                    run(
                        [
                            *self.privilege,
                            "tc",
                            "qdisc",
                            "del",
                            "dev",
                            interface,
                            "root",
                        ]
                    )
                if self._is_ours(parse_qdiscs(run(show_command(interface)))):
                    raise RuntimeError("classified shaping remains after cleanup")
            except Exception as exc:
                errors.append(f"{name}: {exc}")
        return errors


# -- G2 v3 preflight: warm-link setting and fast-rate verification ----------

TCP_SLOW_START_AFTER_IDLE = "/proc/sys/net/ipv4/tcp_slow_start_after_idle"
FAST_RATE_MBPS = 300.0


def slow_start_after_idle_failures(values: dict[str, str]) -> list[str]:
    """Hosts whose ``tcp_slow_start_after_idle`` is not 0 (amendment A1 rule 1).

    With the Linux default of 1, an idle warm connection restarts slow start
    when it next sends, which the persistent transport must not do.
    """

    return [
        f"{host}: net.ipv4.tcp_slow_start_after_idle = {value.strip()!r}, need 0"
        for host, value in sorted(values.items())
        if value.strip() != "0"
    ]


def verify_rates(
    network: Any,
    rates_mbps: Sequence[float],
    *,
    delay_ms: float,
    baseline_rtt_ms: float,
) -> dict[str, Any]:
    """Shape each declared fast rate in turn and check it live (section 4.2).

    ``network`` is the campaign's shaping object (``apply``, ``measure`` and
    ``clear``); ``delay_ms`` is the per-direction egress delay, so the added
    RTT is twice it. Every rate gets the same live checks as a sub-block. The
    shaping is cleared afterwards whatever happens. The protocol replaces a
    failing rate by the highest verified one, fixed before the pilot; this
    function only reports it.
    """

    results = []
    owned = False
    try:
        for rate in sorted(rates_mbps):
            network.apply(rate_mbps=rate, delay_ms=delay_ms, owned=owned)
            owned = True
            measurement = network.measure()
            failures = measurement_failures(
                measurement,
                rate_mbps=rate,
                added_rtt_ms=2 * delay_ms,
                baseline_rtt_ms=baseline_rtt_ms,
            )
            results.append(
                {
                    "rate_mbps": rate,
                    "edge_to_cloud_receiver_bps": measurement.get(
                        "edge_to_cloud_receiver_bps"
                    ),
                    "cloud_to_edge_receiver_bps": measurement.get(
                        "cloud_to_edge_receiver_bps"
                    ),
                    "echo_median_rtt_ms": measurement.get("echo_median_rtt_ms"),
                    "failures": failures,
                    "verified": not failures,
                }
            )
    finally:
        errors = list(network.clear()) if owned else []
    verified = [r["rate_mbps"] for r in results if r["verified"]]
    return {
        "collected_at_utc": datetime.now(UTC).isoformat(),
        "delay_ms": delay_ms,
        "baseline_rtt_ms": baseline_rtt_ms,
        "rates": results,
        "all_verified": len(verified) == len(results),
        "highest_verified_mbps": max(verified) if verified else None,
        "clear_errors": errors,
    }

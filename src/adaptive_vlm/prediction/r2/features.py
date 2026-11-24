"""Pre-execution features for r2: crop count and the slow-start network term."""

from __future__ import annotations

from adaptive_vlm.models.moondream import geometry


def crop_count(width: int, height: int) -> int:
    """Crops the vision encoder runs: the local tiles plus the global crop.

    The pinned tiling lives in ``models.moondream.geometry``; r2 keeps its
    (width, height) argument order.
    """

    return geometry.crop_count(height, width)


def slow_start_transfer_ms(
    payload_bytes: float, uplink_bps: float, rtt_ms: float, initial_window: float
) -> float:
    """Time to deliver ``payload_bytes`` on a fresh TCP connection.

    The window starts at ``initial_window`` bytes and doubles every round.
    While it is below the bandwidth-delay product a round costs
    max(RTT, round bytes / rate); the last round costs only its bytes / rate.
    Once the window covers the bandwidth-delay product, the rest flows at the
    link rate.
    """

    if payload_bytes < 0 or uplink_bps <= 0 or rtt_ms < 0 or initial_window <= 0:
        raise ValueError("invalid transfer inputs")
    rate = uplink_bps / 8000.0  # bytes per ms
    bdp = rate * rtt_ms
    sent, window, elapsed = 0.0, float(initial_window), 0.0
    while sent < payload_bytes:
        if window >= bdp:
            return elapsed + (payload_bytes - sent) / rate
        chunk = min(window, payload_bytes - sent)
        if sent + chunk >= payload_bytes:
            return elapsed + chunk / rate
        elapsed += max(rtt_ms, chunk / rate)
        sent += chunk
        window *= 2
    return elapsed


def network_phi_ms(
    payload_bytes: float, uplink_bps: float, rtt_ms: float, initial_window: float
) -> float:
    """Handshake RTT + slow-start transfer + one RTT for the last byte and reply."""

    return 2 * rtt_ms + slow_start_transfer_ms(
        payload_bytes, uplink_bps, rtt_ms, initial_window
    )

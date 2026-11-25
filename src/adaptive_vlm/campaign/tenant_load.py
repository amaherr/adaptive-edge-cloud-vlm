"""Supervisor side of the tenant load (Q): drive the cloud control command.

Every call goes through the cloud runner (SSM into the inference container on
AWS, a local shell in loopback rehearsals) and runs
``python -m adaptive_vlm.benchmark.tenant_load``, which prints one JSON
object. The supervisor reaps before every sub-block, starts the tenants of a
Q sub-block after shaping, checks the GPU utilization they produce over the
level's window while nothing else runs, then runs the benchmark and stops the
tenants after it and at every exit.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from adaptive_vlm.benchmark.tenant_load import TenantLevel
from adaptive_vlm.campaign.remote import RemoteCommandError, Runner

MODULE = "adaptive_vlm.benchmark.tenant_load"


class TenantLoadFailure(RuntimeError):
    """The tenants could not be started, checked or stopped."""


class TenantLoad:
    def __init__(
        self,
        runner: Runner,
        python: Sequence[str],
        *,
        heartbeat: str | None = None,
        device: str = "cuda:0",
        model_arguments: Sequence[str] = (),
    ) -> None:
        """``model_arguments`` are passed to every tenant (for example
        ``--artifact-manifest``, ``--cache-dir`` and ``--offline``); level
        paths must already be valid on the cloud host."""

        self.runner = runner
        self.python = list(python)
        self.heartbeat = heartbeat
        self.device = device
        self.model_arguments = list(model_arguments)

    def _call(self, action: str, *extra: str) -> dict[str, Any]:
        command = [*self.python, "-m", MODULE, action]
        if self.heartbeat:
            command += ["--heartbeat-file", self.heartbeat]
        try:
            output = self.runner([*command, *extra])
        except RemoteCommandError as exc:
            raise TenantLoadFailure(f"tenant load {action} failed: {exc}") from exc
        lines = [line for line in output.splitlines() if line.strip()]
        try:
            value = json.loads(lines[-1])
        except (IndexError, ValueError) as exc:
            raise TenantLoadFailure(
                f"tenant load {action} printed no JSON: {output[-300:]!r}"
            ) from exc
        if not isinstance(value, dict):
            raise TenantLoadFailure(f"tenant load {action} printed {value!r}")
        return value

    def start(
        self, level: TenantLevel, *, config: str, manifest: str
    ) -> dict[str, Any]:
        result = self._call(
            "start",
            "--tenants",
            str(level.tenants),
            "--think-ms",
            str(level.think_ms),
            "--config",
            config,
            "--manifest",
            manifest,
            "--device",
            self.device,
            *self.model_arguments,
        )
        if result.get("started") is not True:
            raise TenantLoadFailure(f"tenants did not start: {result}")
        return result

    def utilization(self, level: TenantLevel) -> dict[str, Any]:
        """Mean GPU utilization over the level's window, and whether it is in
        the band (section 4.3, as amendment A4 applies it per sub-block)."""

        result = self._call("utilization", "--window-s", str(level.window_s))
        low, high = level.utilization_band_percent
        value = result.get("mean_percent")
        result["band_percent"] = [low, high]
        result["in_band"] = isinstance(value, (int, float)) and low <= value <= high
        return result

    def status(self) -> dict[str, Any]:
        return self._call("status")

    def stop(self) -> dict[str, Any]:
        return self._call("stop")

    def reap(self) -> list[int]:
        """Stop any leftover tenant; returns the PIDs that were stopped."""

        return [int(pid) for pid in self._call("reap").get("stopped", [])]

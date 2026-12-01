"""Stable configuration IDs, their quality floors and executor availability.

The G2 v3 configuration space (protocol section 4.1, amendment A2):

- the three options' lossless configurations: ``edge/full``,
  ``cloud/raw_image`` and the bf16 split, sent as is or byte-plane + zstd
  coded (``bf16_zstd``, token-identical to the bf16 split);
- the lossy int8 split, admitted by the pilot's quality rule and re-confirmed
  by the lossy codec screen.

No compact codec and no ``cloud/jpeg_lossy`` quality passed gate Q1, so A2
rules 5 and 7 leave them out. ``distributed/projected/prompt_first`` is
retired: in the pilot it never differed measurably from the synchronous split.
Its ID remains only so the pilot predictor (r2) can read pilot records; it has
no spec here, no server path and no execution policy.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from adaptive_vlm.config import ExecutionMode
from adaptive_vlm.execution.base import ExecutionPolicy
from adaptive_vlm.execution.remote import RemoteCapabilities

# Where the quality evidence of each lossy configuration is recorded.
PHASE4_SCREEN = "results/g2v3-lossy-codecs-20261124/screen/screen.json"


class ConfigurationId(StrEnum):
    EDGE_FULL = "edge/full"
    CLOUD_RAW_IMAGE = "cloud/raw_image"
    DISTRIBUTED_PROJECTED = "distributed/projected/synchronous"
    DISTRIBUTED_BF16_ZSTD = "distributed/projected/bf16_zstd"
    DISTRIBUTED_INT8 = "distributed/projected/int8"
    # Retired: pilot records only (see the module docstring).
    DISTRIBUTED_PROMPT_FIRST = "distributed/projected/prompt_first"


class Option(StrEnum):
    """Where the work runs; the runner-up of a cell is another option's best."""

    EDGE = "edge"
    CLOUD = "cloud"
    SPLIT = "split"


@dataclass(frozen=True)
class QualityFloor:
    """What a configuration's answers must satisfy (protocol section 9).

    Lossless configurations must be token-identical to the full model. A lossy
    one must stay within ``max_accuracy_drop_pp`` official VQA accuracy of
    lossless (unchanged and lowercased) and give at least
    ``min_identical_share`` identical answers, as recorded in ``evidence``.
    """

    lossless: bool
    max_accuracy_drop_pp: float | None = None
    min_identical_share: float | None = None
    evidence: str | None = None

    def __post_init__(self) -> None:
        lossy_fields = (
            self.max_accuracy_drop_pp,
            self.min_identical_share,
            self.evidence,
        )
        if self.lossless and any(v is not None for v in lossy_fields):
            raise ValueError("a lossless configuration has no lossy quality floor")
        if not self.lossless and any(v is None for v in lossy_fields):
            raise ValueError("a lossy configuration needs a complete quality floor")
        if self.min_identical_share is not None and not (
            0 < self.min_identical_share <= 1
        ):
            raise ValueError("identical-answer share must be in (0, 1]")

    def to_dict(self) -> dict[str, object]:
        return {
            "lossless": self.lossless,
            "max_accuracy_drop_pp": self.max_accuracy_drop_pp,
            "min_identical_share": self.min_identical_share,
            "evidence": self.evidence,
        }


LOSSLESS = QualityFloor(lossless=True)
# The A2 / gate Q1 rule; int8 passed it (98.5% identical answers).
Q1_LOSSY = QualityFloor(
    lossless=False,
    max_accuracy_drop_pp=1.0,
    min_identical_share=0.95,
    evidence=PHASE4_SCREEN,
)


@dataclass(frozen=True)
class ConfigurationSpec:
    id: ConfigurationId
    mode: ExecutionMode
    split_id: str | None
    remote_path: str | None
    placement: str
    payload: str | None = None
    quality: QualityFloor = LOSSLESS

    @property
    def option(self) -> Option:
        return {
            ExecutionMode.EDGE: Option.EDGE,
            ExecutionMode.CLOUD: Option.CLOUD,
            ExecutionMode.DISTRIBUTED: Option.SPLIT,
        }[self.mode]

    @property
    def lossless(self) -> bool:
        return self.quality.lossless


# The configurations the adaptive pipeline (selector, monitor, trace
# evaluation) knows by default; ALL_CONFIGURATIONS is the G2 v3 space.
CONFIGURATIONS = (
    ConfigurationSpec(
        ConfigurationId.EDGE_FULL, ExecutionMode.EDGE, None, None, "edge"
    ),
    ConfigurationSpec(
        ConfigurationId.CLOUD_RAW_IMAGE,
        ExecutionMode.CLOUD,
        None,
        "raw_image",
        "cloud",
    ),
    ConfigurationSpec(
        ConfigurationId.DISTRIBUTED_PROJECTED,
        ExecutionMode.DISTRIBUTED,
        "projected",
        "projected_synchronous",
        "distributed",
        "bf16",
    ),
)
ALL_CONFIGURATIONS = (
    *CONFIGURATIONS,
    ConfigurationSpec(
        ConfigurationId.DISTRIBUTED_BF16_ZSTD,
        ExecutionMode.DISTRIBUTED,
        "projected",
        "projected_bf16_zstd",
        "distributed_bf16_zstd",
        "bf16_zstd",
    ),
    ConfigurationSpec(
        ConfigurationId.DISTRIBUTED_INT8,
        ExecutionMode.DISTRIBUTED,
        "projected",
        "projected_int8",
        "distributed_int8",
        "int8",
        Q1_LOSSY,
    ),
)
LOSSLESS_CONFIGURATIONS = tuple(spec for spec in ALL_CONFIGURATIONS if spec.lossless)
SPEC_BY_ID = {spec.id: spec for spec in ALL_CONFIGURATIONS}
SPEC_BY_PLACEMENT = {spec.placement: spec for spec in ALL_CONFIGURATIONS}


@dataclass(frozen=True)
class CapabilityStatus:
    configuration_id: ConfigurationId
    available: bool
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.available == (self.reason is not None):
            raise ValueError(
                "available status must have no reason; unavailable needs one"
            )

    def to_dict(self) -> dict[str, str | bool | None]:
        return {
            "configuration_id": self.configuration_id.value,
            "available": self.available,
            "reason": self.reason,
        }


class CapabilityRegistry:
    """Validate loaded policies against one server and optional memory budget."""

    def __init__(
        self,
        *,
        policies: Mapping[ConfigurationId, ExecutionPolicy],
        expected_model_fingerprint: str,
        remote: RemoteCapabilities | None,
        remote_error: str | None = None,
        edge_resident_memory_mib: float | None = None,
        edge_required_peak_mib: float | None = None,
        edge_memory_budget_mib: float | None = None,
    ) -> None:
        if len(expected_model_fingerprint) != 64:
            raise ValueError("model fingerprint must be a SHA-256 digest")
        if remote is not None and remote_error is not None:
            raise ValueError("remote result and error are mutually exclusive")
        for value in (
            edge_resident_memory_mib,
            edge_required_peak_mib,
            edge_memory_budget_mib,
        ):
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError("memory values must be finite and non-negative")
        self.policies = dict(policies)
        self.expected_model_fingerprint = expected_model_fingerprint
        self.remote = remote
        self.remote_error = remote_error
        self.edge_resident_memory_mib = edge_resident_memory_mib
        self.edge_required_peak_mib = edge_required_peak_mib
        self.edge_memory_budget_mib = edge_memory_budget_mib

    def status(self, spec: ConfigurationSpec) -> CapabilityStatus:
        policy = self.policies.get(spec.id)
        if policy is None:
            return CapabilityStatus(spec.id, False, "policy_not_loaded")
        if policy.mode is not spec.mode:
            return CapabilityStatus(spec.id, False, "policy_mode_mismatch")
        if self.edge_memory_budget_mib is not None:
            if self.edge_required_peak_mib is None:
                return CapabilityStatus(
                    spec.id, False, "edge_memory_requirement_unknown"
                )
            if self.edge_required_peak_mib > self.edge_memory_budget_mib:
                return CapabilityStatus(spec.id, False, "edge_memory_budget_exceeded")
        if spec.remote_path is not None:
            if self.remote is None:
                return CapabilityStatus(
                    spec.id,
                    False,
                    f"remote_unavailable: {self.remote_error or 'not_checked'}",
                )
            if self.remote.model_fingerprint != self.expected_model_fingerprint:
                return CapabilityStatus(spec.id, False, "remote_model_mismatch")
            if not self.remote.ready:
                return CapabilityStatus(spec.id, False, "remote_not_ready")
            if spec.remote_path not in self.remote.paths:
                return CapabilityStatus(spec.id, False, "remote_path_missing")
        return CapabilityStatus(spec.id, True)

    def statuses(self) -> tuple[CapabilityStatus, ...]:
        return tuple(self.status(spec) for spec in CONFIGURATIONS)

    def policy_for(self, configuration_id: ConfigurationId) -> ExecutionPolicy:
        spec = next(spec for spec in CONFIGURATIONS if spec.id is configuration_id)
        status = self.status(spec)
        if not status.available:
            raise ValueError(f"{configuration_id.value} unavailable: {status.reason}")
        return self.policies[configuration_id]

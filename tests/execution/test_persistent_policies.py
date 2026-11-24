"""Cloud and split policies on protocol version 2: warm reuse and bf16_zstd."""

from __future__ import annotations

import functools
import random
import sys
import threading
from array import array
from collections.abc import Iterator
from pathlib import Path

import pytest

from adaptive_vlm.config import TransportConfig
from adaptive_vlm.contracts import InferenceRequest, InferenceResult
from adaptive_vlm.execution.cloud import CloudExecutionPolicy
from adaptive_vlm.execution.distributed import DistributedExecutionPolicy
from adaptive_vlm.models.base import ModelMetadata
from adaptive_vlm.models.features import ProjectedVisionFeatures, VisionEncoding
from adaptive_vlm.transport.server import CloudRequestProcessor, CloudServer
from adaptive_vlm.transport.tensors import TensorInferenceRequest, TensorPayload

FINGERPRINT = "b" * 64
MODEL = ModelMetadata("test/model", "revision", FINGERPRINT)
SHAPE = (729, 2048)


class _Tensor:
    shape = SHAPE
    dtype = "bfloat16"
    device = "cpu"

    def numel(self) -> int:
        return SHAPE[0] * SHAPE[1]

    def element_size(self) -> int:
        return 2


class _Encoder:
    component_role = "vision"

    def encode_projected(self, _: InferenceRequest) -> VisionEncoding:
        return VisionEncoding(ProjectedVisionFeatures.from_tensor(_Tensor()), {})


@functools.cache
def _bf16_bytes() -> bytes:
    rng = random.Random(3)
    floats = array("f", (rng.gauss(0, 1) for _ in range(SHAPE[0] * SHAPE[1])))
    if sys.byteorder != "little":  # pragma: no cover - big-endian hosts
        pytest.skip("fixture builds little-endian bf16")
    raw = floats.tobytes()
    data = bytearray(len(raw) // 2)
    data[0::2], data[1::2] = raw[2::4], raw[3::4]  # bf16 is the top half
    return bytes(data)


def _bf16_payload(_: object) -> TensorPayload:
    return TensorPayload(SHAPE, "bfloat16", "little", "contiguous", _bf16_bytes())


class _Model:
    def __init__(self) -> None:
        self.tensors: list[TensorPayload] = []

    def image(self, request: InferenceRequest) -> InferenceResult:
        return InferenceResult(request.request_id, "cloud", (1,), {})

    def tensor(self, request: TensorInferenceRequest) -> InferenceResult:
        self.tensors.append(request.tensor)
        return InferenceResult(request.request_id, "split", (2,), {})


@pytest.fixture
def served() -> Iterator[tuple[TransportConfig, _Model]]:
    model = _Model()
    server = CloudServer(
        host="127.0.0.1",
        port=0,
        timeout_seconds=5.0,
        processor=CloudRequestProcessor(
            protocol_version=2,
            model_fingerprint=FINGERPRINT,
            inference_function=model.image,
            tensor_inference_function=model.tensor,
        ),
    )
    try:
        server.start()
    except OSError as exc:  # pragma: no cover - sandbox dependent
        pytest.skip(f"loopback port unavailable: {exc}")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield TransportConfig("127.0.0.1", server.port, 5.0, 2), model
    server.shutdown()
    thread.join(timeout=5)


def test_cloud_policy_reuses_one_warm_connection(
    served: tuple[TransportConfig, _Model], tmp_path: Path
) -> None:
    transport, _ = served
    image = tmp_path / "image.jpg"
    image.write_bytes(b"jpeg bytes")
    policy = CloudExecutionPolicy(transport=transport, model=MODEL)
    first = policy.infer(InferenceRequest("r1", image, "q"))
    second = policy.infer(InferenceRequest("r2", image, "q"))
    policy.close()
    assert first.metrics["network_connection_reused"] is False
    assert second.metrics["network_connection_reused"] is True
    assert second.metrics["network_connection_requests"] == 2
    assert second.metrics["network_connect_ms"] == 0.0
    assert policy.capabilities().paths >= {
        "raw_image",
        "projected_bf16_zstd",
        "projected_lossy",
    }


def test_bf16_zstd_split_delivers_the_exact_tensor(
    served: tuple[TransportConfig, _Model], tmp_path: Path
) -> None:
    pytest.importorskip("zstandard")
    transport, model = served
    image = tmp_path / "image.jpg"
    image.write_bytes(b"jpeg bytes")
    policies = {
        name: DistributedExecutionPolicy(
            encoder=_Encoder(),
            transport=transport,
            model=MODEL,
            tensor_serializer=_bf16_payload,
            payload_format=name,
        )
        for name in ("bf16", "bf16_zstd")
    }
    results = {
        name: p.infer(InferenceRequest(name, image, "q"))
        for name, p in policies.items()
    }
    for policy in policies.values():
        policy.close()
    raw, coded = model.tensors
    assert raw == coded == _bf16_payload(None)
    metrics = results["bf16_zstd"].metrics
    assert metrics["codec"] == "bf16-planes-zstd-v1"
    assert metrics["projected_uncoded_bytes"] == SHAPE[0] * SHAPE[1] * 2
    assert metrics["projected_payload_bytes"] < metrics["projected_uncoded_bytes"]
    assert "server_codec_decode_ms" in metrics and "codec_encode_ms" in metrics
    assert "codec" not in results["bf16"].metrics


def test_bf16_zstd_needs_protocol_version_2() -> None:
    with pytest.raises(ValueError, match="version 2"):
        DistributedExecutionPolicy(
            encoder=_Encoder(),
            transport=TransportConfig("127.0.0.1", 1, 1.0, 1),
            model=MODEL,
            payload_format="bf16_zstd",
        )


def test_lossy_split_delivers_the_codec_reconstruction(
    served: tuple[TransportConfig, _Model], tmp_path: Path
) -> None:
    from adaptive_vlm.transport.codecs import get_codec

    transport, model = served
    image = tmp_path / "image.jpg"
    image.write_bytes(b"jpeg bytes")
    name = "lossy-pool196-pca128-int8-v1"
    policy = DistributedExecutionPolicy(
        encoder=_Encoder(),
        transport=transport,
        model=MODEL,
        tensor_serializer=_bf16_payload,
        payload_format=name,
    )
    result = policy.infer(InferenceRequest("lossy", image, "q"))
    policy.close()
    codec = get_codec(name)
    original = _bf16_payload(None)
    expected = codec.decode(
        codec.encode(original), shape=SHAPE, dtype="bfloat16", byte_order="little"
    )
    assert model.tensors == [expected]
    assert result.metrics["codec"] == name
    assert result.metrics["projected_payload_bytes"] == 4 + 196 * 128 + 2 * 196

"""Lossy codecs (amendment A2): stages, sizes, pooling geometry and errors."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from adaptive_vlm.transport.codecs import (
    INT8_ROWWISE_CODEC,
    CodecUnavailable,
    Int8Rowwise,
    get_codec,
)
from adaptive_vlm.transport.codecs.lossy import (
    LossyCodec,
    PcaBasis,
    Stages,
    bf16_to_float32,
    float32_to_bf16,
    pool_grid,
    unpool_grid,
)
from adaptive_vlm.transport.tensors import TensorPayload

ROWS, COLUMNS = 729, 256


def _tensor(seed: int = 1, columns: int = COLUMNS) -> TensorPayload:
    rng = np.random.default_rng(seed)
    values = rng.normal(0.0, 1.0, (ROWS, columns)).astype(np.float32)
    return TensorPayload(
        (ROWS, columns),
        "bfloat16",
        "little",
        "contiguous",
        float32_to_bf16(values, "little"),
    )


def _basis(columns: int = COLUMNS, seed: int = 2) -> PcaBasis:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(columns, columns)))
    return PcaBasis(np.zeros(columns, np.float32), q.astype(np.float32), "s")


def _values(tensor: TensorPayload) -> np.ndarray:
    return bf16_to_float32(tensor.data, ROWS, tensor.shape[1], tensor.byte_order)


def test_bf16_conversion_round_trips_and_rounds_to_nearest_even() -> None:
    tensor = _tensor()
    assert float32_to_bf16(_values(tensor), "little") == tensor.data
    big = float32_to_bf16(np.array([[1.0]], np.float32), "big")
    assert big == b"\x3f\x80"
    # 1 + 2^-8 lies halfway between two bf16 values; it rounds to even (1.0).
    halfway = np.array([[1.0 + 2**-8]], np.float32)
    assert float32_to_bf16(halfway, "little") == b"\x80\x3f"


def test_pooling_averages_2x2_blocks_and_unpooling_replicates() -> None:
    grid = np.arange(729, dtype=np.float32).reshape(729, 1)
    pooled = pool_grid(grid)
    assert pooled.shape == (196, 1)
    assert pooled[0, 0] == pytest.approx((0 + 1 + 27 + 28) / 4)
    # The last cell covers the single corner value 728 (ceiling at edges).
    assert pooled[-1, 0] == 728.0
    restored = unpool_grid(pooled)
    assert restored.shape == (729, 1)
    assert restored[0, 0] == restored[1, 0] == restored[27, 0] == restored[28, 0]
    assert restored[-1, 0] == 728.0


@pytest.mark.parametrize(
    ("spec", "stages"),
    [
        ("pca256-int4", Stages(False, 256, "int4", False)),
        ("pool196-pca512-int8", Stages(True, 512, "int8", False)),
        ("pca256-int8-zstd", Stages(False, 256, "int8", True)),
        ("pool196", Stages(True, None, None, False)),
        ("int8", Stages(False, None, "int8", False)),
    ],
)
def test_stage_names_parse(spec: str, stages: Stages) -> None:
    assert Stages.parse(spec) == stages


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ("zstd", "no lossy stage"),
        ("pca999", "between 1 and 512"),
        ("pca100-int4", "divisible by 32"),
        ("int8-pool196", "unknown"),
        ("pca256-gzip", "unknown"),
    ],
)
def test_stage_names_reject_bad_specs(spec: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Stages.parse(spec)


@pytest.mark.parametrize(
    ("spec", "size", "tolerance"),
    [
        ("int8", 4 + ROWS * COLUMNS + 2 * ROWS, 0.02),
        ("int4", 4 + ROWS * COLUMNS // 2 + 2 * ROWS * COLUMNS // 32, 0.15),
        ("pca128-int8", 4 + ROWS * 128 + 2 * ROWS, 1.0),
        ("pca64-int4", 4 + ROWS * 32 + 2 * ROWS * 2, 1.0),
        ("pool196-pca64-int8", 4 + 196 * 64 + 2 * 196, 1.0),
        ("pca256", 4 + 2 * ROWS * 256, 0.01),
    ],
)
def test_codecs_have_declared_sizes_and_bounded_error(
    spec: str, size: int, tolerance: float
) -> None:
    codec = LossyCodec(spec, basis=_basis())
    tensor = _tensor()
    coded = codec.encode(tensor)
    assert len(coded) == size
    restored = codec.decode(
        coded, shape=tensor.shape, dtype="bfloat16", byte_order="little"
    )
    assert restored.shape == tensor.shape and restored.dtype == "bfloat16"
    error = np.abs(_values(restored) - _values(tensor)).mean()
    assert error <= tolerance
    assert codec.name == f"lossy-{spec}-v1" and not codec.lossless


def test_full_rank_pca_is_nearly_exact_and_zstd_changes_only_size() -> None:
    pytest.importorskip("zstandard")
    tensor = _tensor()
    plain = LossyCodec("pca256-int8", basis=_basis())
    packed = LossyCodec("pca256-int8-zstd", basis=_basis())
    a = plain.decode(
        plain.encode(tensor), shape=tensor.shape, dtype="bfloat16", byte_order="little"
    )
    b = packed.decode(
        packed.encode(tensor), shape=tensor.shape, dtype="bfloat16", byte_order="little"
    )
    assert a == b
    exact = LossyCodec("pca256", basis=_basis())
    restored = exact.decode(
        exact.encode(tensor), shape=tensor.shape, dtype="bfloat16", byte_order="little"
    )
    assert np.abs(_values(restored) - _values(tensor)).max() < 0.05


def test_codecs_refuse_wrong_inputs() -> None:
    codec = LossyCodec("int8")
    wide = TensorPayload((2, 2), "bfloat16", "little", "contiguous", bytes(8))
    with pytest.raises(ValueError, match="729"):
        codec.encode(wide)
    floats = TensorPayload((729, 2), "float32", "little", "contiguous", bytes(729 * 8))
    with pytest.raises(ValueError, match="bf16"):
        codec.encode(floats)
    coded = codec.encode(_tensor(columns=32))
    with pytest.raises(ValueError, match="lossy-coded"):
        codec.decode(
            b"XXXX" + coded[4:], shape=(729, 32), dtype="bfloat16", byte_order="little"
        )
    with pytest.raises(ValueError, match="wrong length"):
        codec.decode(coded[:-1], shape=(729, 32), dtype="bfloat16", byte_order="little")


def test_pca_basis_loads_and_checks_shapes(tmp_path: Path) -> None:
    path = tmp_path / "basis.npz"
    np.savez(path, mean=np.zeros(4, np.float32), components=np.eye(4, dtype=np.float32))
    basis = PcaBasis.load(path)
    assert basis.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    latent = basis.project(np.ones((2, 4), np.float32), 2)
    assert latent.shape == (2, 2)
    assert basis.reconstruct(latent).shape == (2, 4)
    np.savez(path, mean=np.zeros(3, np.float32), components=np.eye(4, dtype=np.float32))
    with pytest.raises(ValueError, match="inconsistent"):
        PcaBasis.load(path)


def test_registry_names_lossy_and_int8_codecs() -> None:
    codec = get_codec("lossy-pool196-int8-v1")
    assert codec.name == "lossy-pool196-int8-v1"
    with pytest.raises(KeyError):
        get_codec("lossy-")
    int8 = get_codec(INT8_ROWWISE_CODEC)
    assert isinstance(int8, Int8Rowwise) and not int8.lossless
    tensor = _tensor(columns=64)
    coded = int8.encode(tensor)
    assert len(coded) == ROWS * 64 + 2 * ROWS
    restored = int8.decode(
        coded, shape=(ROWS, 64), dtype="bfloat16", byte_order="little"
    )
    assert np.abs(_values(restored) - _values(tensor)).mean() < 0.02
    assert int8.name == INT8_ROWWISE_CODEC


def test_registry_reports_missing_libraries(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    real = importlib.import_module

    def missing(name: str, *args: object) -> object:
        if name == "zstandard":
            raise ImportError("not installed")
        return real(name, *args)

    monkeypatch.setattr(importlib, "import_module", missing)
    with pytest.raises(CodecUnavailable):
        get_codec("lossy-pca256-int8-zstd-v1")

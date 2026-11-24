"""Lossless byte-plane + zstd codec and the codec registry."""

from __future__ import annotations

import random
import struct

import pytest

from adaptive_vlm.transport.codecs import (
    BF16_PLANES_ZSTD,
    CodecUnavailable,
    available_codecs,
    get_codec,
)
from adaptive_vlm.transport.tensors import TensorPayload


def _bf16(rows: int = 16, columns: int = 64, seed: int = 7) -> TensorPayload:
    rng = random.Random(seed)
    values = [rng.gauss(0.0, 1.0) for _ in range(rows * columns)]
    # bf16 is the top half of float32.
    data = b"".join(struct.pack("<f", v)[2:] for v in values)
    return TensorPayload((rows, columns), "bfloat16", "little", "contiguous", data)


def test_unknown_codec_is_refused() -> None:
    with pytest.raises(KeyError, match="unknown"):
        get_codec("gzip-please")


def test_registry_reports_a_missing_library(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    real = importlib.import_module

    def missing(name: str, *args: object) -> object:
        if name == "zstandard":
            raise ImportError("not installed")
        return real(name, *args)

    monkeypatch.setattr(importlib, "import_module", missing)
    with pytest.raises(CodecUnavailable, match="library missing"):
        get_codec(BF16_PLANES_ZSTD)
    assert available_codecs() == ()


def test_planes_round_trip_bit_exactly() -> None:
    pytest.importorskip("zstandard")
    codec = get_codec(BF16_PLANES_ZSTD)
    assert codec.lossless and codec.name == BF16_PLANES_ZSTD
    tensor = _bf16()
    coded = codec.encode(tensor)
    restored = codec.decode(
        coded, shape=tensor.shape, dtype=tensor.dtype, byte_order=tensor.byte_order
    )
    assert restored == tensor
    assert BF16_PLANES_ZSTD in available_codecs()


def test_planes_refuse_bad_input_and_corrupt_frames() -> None:
    pytest.importorskip("zstandard")
    from adaptive_vlm.transport.codecs.planes import BytePlaneZstd

    codec = BytePlaneZstd(level=1)
    with pytest.raises(ValueError, match="level"):
        BytePlaneZstd(level=0)
    wide = TensorPayload((2,), "float32", "little", "contiguous", b"\0" * 8)
    with pytest.raises(ValueError, match="2-byte"):
        codec.encode(wide)
    quantized = TensorPayload(
        (1, 2), "int8", "little", "contiguous", b"\0" * 4, quantization="int8_rowwise"
    )
    with pytest.raises(ValueError, match="unquantized"):
        codec.encode(quantized)
    tensor = _bf16()
    coded = codec.encode(tensor)
    form = {"shape": tensor.shape, "dtype": "bfloat16", "byte_order": "little"}
    with pytest.raises(ValueError, match="shorter"):
        codec.decode(coded[:5], **form)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="header"):
        codec.decode(b"XXXX" + coded[4:], **form)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="wrong length"):
        codec.decode(coded, shape=(4, 64), dtype="bfloat16", byte_order="little")

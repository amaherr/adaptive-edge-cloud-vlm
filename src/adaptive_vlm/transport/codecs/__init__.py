"""Payload codecs for the projected tensor on the split boundary.

A codec turns a :class:`TensorPayload` into wire bytes and back. A lossless
codec must return the original bytes exactly (G2 v3 protocol section 9); a
lossy one must pass gate Q1 before a selector may use it. Codecs are looked
up by name; the name travels in the tensor request's ``codec`` field
(protocol version 2).

Registered names:

- ``bf16-planes-zstd-v1``: lossless byte-plane split + zstd (phase 3);
- ``int8-rowwise-v1``: the pilot's per-row int8 (amendment A2a rule 3);
- ``lossy-<stages>-v1``: pooling, PCA, int8/int4 and zstd stages
  (``codecs.lossy``, amendment A2), for example ``lossy-pca256-int4-v1``.
"""

from __future__ import annotations

from typing import Protocol

from adaptive_vlm.transport.codecs.planes import BF16_PLANES_ZSTD, BytePlaneZstd
from adaptive_vlm.transport.quantization import dequantize, quantize_int8_rows
from adaptive_vlm.transport.tensors import INT8_ROWWISE, TensorPayload

INT8_ROWWISE_CODEC = "int8-rowwise-v1"


class CodecUnavailable(RuntimeError):
    """The codec's library is not installed here."""


class Codec(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def lossless(self) -> bool: ...

    def encode(self, tensor: TensorPayload) -> bytes: ...

    def decode(
        self, data: bytes, *, shape: tuple[int, ...], dtype: str, byte_order: str
    ) -> TensorPayload: ...


class Int8Rowwise:
    """The pilot's int8 payload behind the codec interface."""

    @property
    def name(self) -> str:
        return INT8_ROWWISE_CODEC

    @property
    def lossless(self) -> bool:
        return False

    def encode(self, tensor: TensorPayload) -> bytes:
        return quantize_int8_rows(tensor).data

    def decode(
        self, data: bytes, *, shape: tuple[int, ...], dtype: str, byte_order: str
    ) -> TensorPayload:
        return dequantize(
            TensorPayload(
                shape=shape,
                dtype="int8",
                byte_order=byte_order,
                layout="contiguous",
                data=data,
                quantization=INT8_ROWWISE,
            )
        )


def get_codec(name: str) -> Codec:
    """The codec registered under ``name``."""

    try:
        if name == BF16_PLANES_ZSTD:
            return BytePlaneZstd()
        if name == INT8_ROWWISE_CODEC:
            return Int8Rowwise()
        if name.startswith("lossy-") and name.endswith("-v1"):
            from adaptive_vlm.transport.codecs.lossy import LossyCodec

            return LossyCodec(name.removeprefix("lossy-").removesuffix("-v1"))
    except ImportError as exc:
        raise CodecUnavailable(f"{name} needs a library missing here: {exc}") from exc
    raise KeyError(f"unknown tensor codec: {name}")


def lossy_codecs_available() -> bool:
    """Whether this host can decode ``lossy-*`` codecs (numpy and the basis)."""

    try:
        from adaptive_vlm.transport.codecs.lossy import PCA_BASIS
    except ImportError:
        return False
    return PCA_BASIS.is_file()


def available_codecs() -> tuple[str, ...]:
    """Names of the lossless codecs this host can run (advertised to clients)."""

    names = []
    for name in (BF16_PLANES_ZSTD,):
        try:
            get_codec(name)
        except CodecUnavailable:
            continue
        names.append(name)
    return tuple(names)


__all__ = [
    "BF16_PLANES_ZSTD",
    "INT8_ROWWISE_CODEC",
    "Codec",
    "CodecUnavailable",
    "Int8Rowwise",
    "available_codecs",
    "get_codec",
    "lossy_codecs_available",
]

"""Payload codecs for the projected tensor on the split boundary.

A codec turns a :class:`TensorPayload` into wire bytes and back. A lossless
codec must return the original bytes exactly (G2 v3 protocol section 9).
Codecs are looked up by name; the name travels in the tensor request's
``codec`` field (protocol version 2).
"""

from __future__ import annotations

from typing import Protocol

from adaptive_vlm.transport.codecs.planes import BF16_PLANES_ZSTD, BytePlaneZstd
from adaptive_vlm.transport.tensors import TensorPayload


class CodecUnavailable(RuntimeError):
    """The codec's compression library is not installed here."""


class Codec(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def lossless(self) -> bool: ...

    def encode(self, tensor: TensorPayload) -> bytes: ...

    def decode(
        self, data: bytes, *, shape: tuple[int, ...], dtype: str, byte_order: str
    ) -> TensorPayload: ...


def get_codec(name: str) -> Codec:
    """The codec registered under ``name``."""

    if name == BF16_PLANES_ZSTD:
        try:
            return BytePlaneZstd()
        except ImportError as exc:
            raise CodecUnavailable(f"{name} needs the zstandard package") from exc
    raise KeyError(f"unknown tensor codec: {name}")


def available_codecs() -> tuple[str, ...]:
    """Names of the codecs this host can run."""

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
    "Codec",
    "CodecUnavailable",
    "available_codecs",
    "get_codec",
]

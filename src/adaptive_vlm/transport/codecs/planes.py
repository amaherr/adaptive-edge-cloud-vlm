"""Lossless byte-plane + zstd codec for 2-byte tensors (bf16 split payload).

The two bytes of every element are split into two planes: in a little-endian
bf16 tensor, one plane holds the sign, exponent and top mantissa bit, which
repeat a lot, and the other the low mantissa bits, which are close to random.
Each plane is compressed on its own with zstd. Decoding decompresses both
planes and interleaves them again, so the tensor bytes are restored exactly.

Wire format (``bf16-planes-zstd-v1``)::

    magic b"BPZ1" | u8 zstd level | u32 plane-0 length | u32 plane-1 length
    | plane 0 (zstd frame) | plane 1 (zstd frame)
"""

from __future__ import annotations

import importlib
import struct
from typing import Any

from adaptive_vlm.transport.tensors import TensorPayload

BF16_PLANES_ZSTD = "bf16-planes-zstd-v1"
_MAGIC = b"BPZ1"
_HEADER = struct.Struct("!4sBII")
DEFAULT_LEVEL = 3


class BytePlaneZstd:
    """Byte-plane split + zstd; lossless for any 2-byte dtype."""

    def __init__(self, level: int = DEFAULT_LEVEL) -> None:
        if not 1 <= level <= 22:
            raise ValueError("zstd level must be between 1 and 22")
        self._zstd: Any = importlib.import_module("zstandard")
        self.level = level

    @property
    def name(self) -> str:
        return BF16_PLANES_ZSTD

    @property
    def lossless(self) -> bool:
        return True

    def encode(self, tensor: TensorPayload) -> bytes:
        if tensor.quantization is not None:
            raise ValueError("byte planes code an unquantized tensor")
        if tensor.expected_nbytes != 2 * _elements(tensor.shape):
            raise ValueError("byte planes need a 2-byte dtype")
        compressor = self._zstd.ZstdCompressor(level=self.level)
        planes: list[bytes] = [compressor.compress(tensor.data[i::2]) for i in (0, 1)]
        return (
            _HEADER.pack(_MAGIC, self.level, len(planes[0]), len(planes[1]))
            + planes[0]
            + planes[1]
        )

    def decode(
        self, data: bytes, *, shape: tuple[int, ...], dtype: str, byte_order: str
    ) -> TensorPayload:
        """Restore the tensor that ``encode`` coded, from its declared form."""

        if len(data) < _HEADER.size:
            raise ValueError("coded tensor is shorter than its header")
        magic, _level, first, second = _HEADER.unpack_from(data)
        if magic != _MAGIC or _HEADER.size + first + second != len(data):
            raise ValueError("coded tensor header is invalid")
        half = _elements(shape)
        decompressor = self._zstd.ZstdDecompressor()
        start = _HEADER.size
        planes = []
        for length in (first, second):
            plane = decompressor.decompress(
                data[start : start + length], max_output_size=half
            )
            if len(plane) != half:
                raise ValueError("decoded plane has the wrong length")
            planes.append(plane)
            start += length
        restored = bytearray(2 * half)
        restored[0::2] = planes[0]
        restored[1::2] = planes[1]
        return TensorPayload(
            shape=shape,
            dtype=dtype,
            byte_order=byte_order,
            layout="contiguous",
            data=bytes(restored),
        )


def _elements(shape: tuple[int, ...]) -> int:
    count = 1
    for size in shape:
        count *= size
    return count

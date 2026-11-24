"""Lossy payload codecs for the projected tensor (G2 v3 amendment A2).

A codec is named by its stages, joined with ``-`` in this order::

    [pool196] [pca<k>] [int8 | int4] [zstd]

- ``pool196``: 2 x 2 average pooling of the 27 x 27 token grid, ceiling at the
  edges (14 x 14 = 196 tokens). The decoder replicates each pooled token to the
  cells it covers, because the language model's image prefix is fixed at 729.
- ``pca<k>``: projection onto the top ``k`` principal components of a stored
  basis (mean and components fitted on training features), then
  reconstruction on decode.
- ``int8``: per-row symmetric, one fp16 scale per row.
  ``int4``: per-group symmetric, groups of 32 values along a row, one fp16
  scale per group; two values per byte.
  Without a quantizer the values travel as float16.
- ``zstd``: lossless zstd over the coded body.

The wire bytes are ``b"LPC1"``, then the body. Shapes come from the request's
metadata; the stages are fixed by the codec name, so nothing else is needed.
"""

from __future__ import annotations

import hashlib
import importlib
import math
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from adaptive_vlm.transport.tensors import TensorPayload

GRID = 27
POOLED_GRID = math.ceil(GRID / 2)  # 14
GROUP = 32
_MAGIC = b"LPC1"
PCA_BASIS = Path(__file__).resolve().parent / "data" / "pca-projected-v1.npz"

Float32 = NDArray[np.float32]


@dataclass(frozen=True)
class Stages:
    pool: bool
    pca: int | None
    quantizer: str | None
    zstd: bool

    @classmethod
    def parse(cls, spec: str) -> Stages:
        tokens = spec.split("-")
        pool = bool(tokens) and tokens[0] == "pool196"
        tokens = tokens[1:] if pool else tokens
        pca: int | None = None
        if tokens and tokens[0].startswith("pca") and tokens[0][3:].isdigit():
            pca = int(tokens[0][3:])
            tokens = tokens[1:]
        quantizer = tokens[0] if tokens and tokens[0] in ("int8", "int4") else None
        tokens = tokens[1:] if quantizer else tokens
        zstd = tokens == ["zstd"]
        if tokens and not zstd:
            raise ValueError(f"unknown lossy codec: {spec}")
        if not (pool or pca or quantizer):
            raise ValueError(f"lossy codec {spec} has no lossy stage")
        if pca is not None and not 1 <= pca <= 512:
            raise ValueError("PCA keeps between 1 and 512 components")
        if quantizer == "int4" and pca is not None and pca % GROUP:
            raise ValueError("int4 groups need a width divisible by 32")
        return cls(pool=pool, pca=pca, quantizer=quantizer, zstd=zstd)


# -- bf16 <-> float32 ----------------------------------------------------------


def bf16_to_float32(data: bytes, rows: int, columns: int, byte_order: str) -> Float32:
    dtype = "<u2" if byte_order == "little" else ">u2"
    raw = np.frombuffer(data, dtype=dtype).astype(np.uint32) << 16
    values: Float32 = raw.view(np.float32).reshape(rows, columns)
    return values


def float32_to_bf16(values: Float32, byte_order: str) -> bytes:
    """Round to nearest even, as torch does when casting to bfloat16."""

    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> 16) & np.uint32(1))) >> 16
    dtype = "<u2" if byte_order == "little" else ">u2"
    return rounded.astype(dtype).tobytes()


# -- stages ---------------------------------------------------------------------


def pool_grid(values: Float32) -> Float32:
    """(729, D) -> (196, D): mean over each 2 x 2 cell block, edges included."""

    grid = values.reshape(GRID, GRID, -1)
    padded = np.zeros((2 * POOLED_GRID, 2 * POOLED_GRID, grid.shape[2]), np.float64)
    counts = np.zeros((2 * POOLED_GRID, 2 * POOLED_GRID, 1), np.float64)
    padded[:GRID, :GRID] = grid
    counts[:GRID, :GRID] = 1.0
    blocks = padded.reshape(POOLED_GRID, 2, POOLED_GRID, 2, -1).sum(axis=(1, 3))
    weights = counts.reshape(POOLED_GRID, 2, POOLED_GRID, 2, 1).sum(axis=(1, 3))
    pooled: Float32 = (blocks / weights).reshape(POOLED_GRID**2, -1).astype(np.float32)
    return pooled


def unpool_grid(values: Float32) -> Float32:
    """(196, D) -> (729, D): each pooled token back to the cells it covers."""

    grid = values.reshape(POOLED_GRID, POOLED_GRID, -1)
    full = grid.repeat(2, axis=0).repeat(2, axis=1)[:GRID, :GRID]
    return np.ascontiguousarray(full.reshape(GRID * GRID, -1), dtype=np.float32)


def quantize_int8(values: Float32) -> bytes:
    scale = np.abs(values).max(axis=1, keepdims=True) / 127.0
    scale = np.where(scale == 0, 1.0, scale).astype(np.float16).astype(np.float32)
    q = np.clip(np.rint(values / scale), -127, 127).astype(np.int8)
    return bytes(q.tobytes()) + bytes(scale.astype(np.float16).tobytes())


def dequantize_int8(body: bytes, rows: int, columns: int) -> Float32:
    q = np.frombuffer(body, np.int8, rows * columns).reshape(rows, columns)
    scale = np.frombuffer(body, np.float16, rows, offset=rows * columns)
    return (q.astype(np.float32) * scale.astype(np.float32)[:, None]).astype(np.float32)


def quantize_int4(values: Float32) -> bytes:
    rows, columns = values.shape
    groups = values.reshape(rows, columns // GROUP, GROUP)
    scale = np.abs(groups).max(axis=2, keepdims=True) / 7.0
    scale = np.where(scale == 0, 1.0, scale).astype(np.float16).astype(np.float32)
    q = (np.clip(np.rint(groups / scale), -7, 7).astype(np.int16) + 8).astype(np.uint8)
    flat = q.reshape(rows, columns)
    packed = (flat[:, 0::2] << 4) | flat[:, 1::2]
    return bytes(packed.tobytes()) + bytes(scale.astype(np.float16).tobytes())


def dequantize_int4(body: bytes, rows: int, columns: int) -> Float32:
    packed = np.frombuffer(body, np.uint8, rows * columns // 2).reshape(rows, -1)
    flat = np.empty((rows, columns), np.int16)
    flat[:, 0::2] = packed >> 4
    flat[:, 1::2] = packed & 0x0F
    groups = (flat - 8).astype(np.float32).reshape(rows, columns // GROUP, GROUP)
    scale = np.frombuffer(
        body, np.float16, rows * columns // GROUP, offset=rows * columns // 2
    ).reshape(rows, columns // GROUP, 1)
    return (groups * scale.astype(np.float32)).reshape(rows, columns).astype(np.float32)


@dataclass(frozen=True)
class PcaBasis:
    mean: Float32
    components: Float32  # (D, 512), columns sorted by explained variance
    sha256: str

    @classmethod
    def load(cls, path: Path = PCA_BASIS) -> PcaBasis:
        data = path.read_bytes()
        with np.load(path) as stored:
            mean = np.asarray(stored["mean"], np.float32)
            components = np.asarray(stored["components"], np.float32)
        if components.ndim != 2 or mean.shape != (components.shape[0],):
            raise ValueError("PCA basis and mean have inconsistent shapes")
        return cls(mean, components, hashlib.sha256(data).hexdigest())

    def project(self, values: Float32, k: int) -> Float32:
        return ((values - self.mean) @ self.components[:, :k]).astype(np.float32)

    def reconstruct(self, latent: Float32) -> Float32:
        k = latent.shape[1]
        return (latent @ self.components[:, :k].T + self.mean).astype(np.float32)


@cache
def default_basis() -> PcaBasis:
    return PcaBasis.load()


class LossyCodec:
    """One lossy pipeline; ``basis`` is needed only by ``pca`` stages."""

    def __init__(self, spec: str, basis: PcaBasis | None = None) -> None:
        self.stages = Stages.parse(spec)
        self.spec = spec
        self._basis = basis
        self._zstd: Any = (
            importlib.import_module("zstandard") if self.stages.zstd else None
        )

    @property
    def name(self) -> str:
        return f"lossy-{self.spec}-v1"

    @property
    def lossless(self) -> bool:
        return False

    @property
    def basis(self) -> PcaBasis:
        if self._basis is None:
            self._basis = default_basis()
        return self._basis

    def _width(self, columns: int) -> int:
        return self.stages.pca if self.stages.pca is not None else columns

    def encode(self, tensor: TensorPayload) -> bytes:
        if tensor.dtype != "bfloat16" or tensor.quantization is not None:
            raise ValueError("lossy codecs take an unquantized bf16 tensor")
        rows, columns = _matrix(tensor.shape)
        values = bf16_to_float32(tensor.data, rows, columns, tensor.byte_order)
        if self.stages.pool:
            values = pool_grid(values)
        if self.stages.pca is not None:
            values = self.basis.project(values, self.stages.pca)
        if self.stages.quantizer == "int8":
            body = quantize_int8(values)
        elif self.stages.quantizer == "int4":
            body = quantize_int4(values)
        else:
            body = values.astype("<f2").tobytes()
        if self._zstd is not None:
            body = self._zstd.ZstdCompressor(level=3).compress(body)
        return _MAGIC + body

    def decode(
        self, data: bytes, *, shape: tuple[int, ...], dtype: str, byte_order: str
    ) -> TensorPayload:
        if dtype != "bfloat16" or not data.startswith(_MAGIC):
            raise ValueError("not a lossy-coded bf16 tensor")
        rows, columns = _matrix(shape)
        body = data[len(_MAGIC) :]
        coded_rows = POOLED_GRID**2 if self.stages.pool else rows
        width = self._width(columns)
        expected = {
            "int8": coded_rows * width + 2 * coded_rows,
            "int4": coded_rows * width // 2 + 2 * coded_rows * width // GROUP,
            None: 2 * coded_rows * width,
        }[self.stages.quantizer]
        if self._zstd is not None:
            body = self._zstd.ZstdDecompressor().decompress(
                body, max_output_size=expected
            )
        if len(body) != expected:
            raise ValueError("coded body has the wrong length")
        if self.stages.quantizer == "int8":
            values = dequantize_int8(body, coded_rows, width)
        elif self.stages.quantizer == "int4":
            values = dequantize_int4(body, coded_rows, width)
        else:
            values = np.frombuffer(body, "<f2").reshape(coded_rows, width)
            values = values.astype(np.float32)
        if self.stages.pca is not None:
            values = self.basis.reconstruct(values)
        if self.stages.pool:
            values = unpool_grid(values)
        return TensorPayload(
            shape=shape,
            dtype="bfloat16",
            byte_order=byte_order,
            layout="contiguous",
            data=float32_to_bf16(values, byte_order),
        )


def _matrix(shape: tuple[int, ...]) -> tuple[int, int]:
    if len(shape) != 2 or shape[0] != GRID * GRID:
        raise ValueError(f"lossy codecs take a ({GRID * GRID}, D) tensor")
    return shape[0], shape[1]


def header_bytes() -> int:
    return len(_MAGIC)


__all__ = [
    "PCA_BASIS",
    "LossyCodec",
    "PcaBasis",
    "Stages",
    "bf16_to_float32",
    "float32_to_bf16",
    "header_bytes",
    "pool_grid",
    "unpool_grid",
]

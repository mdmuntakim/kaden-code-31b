"""Q4_0 .tbin v1.1 binary container helpers (NOT GGUF) with metadata & CRC32C."""
from __future__ import annotations

import json
import struct
from typing import Dict, List, Tuple

import numpy as np

TBIN_MAGIC = b"TBIN"
TBIN_VERSION = 11  # v1.1
DTYPE_F32 = 0
DTYPE_Q4_0 = 1
Q4_BLOCK_SIZE = 32


def _make_crc32c_table() -> List[int]:
    poly = 0x82F63B78
    table = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ poly if (c & 1) else (c >> 1)
        table.append(c)
    return table


_CRC32C_TABLE = _make_crc32c_table()


def crc32c(data: bytes) -> int:
    c = 0xFFFFFFFF
    tbl = _CRC32C_TABLE
    for b in data:
        c = tbl[(c ^ b) & 0xFF] ^ (c >> 8)
    return c ^ 0xFFFFFFFF


def quantize_q4_0(arr: np.ndarray) -> Tuple[bytes, int]:
    flat = np.asarray(arr, dtype=np.float32).ravel()
    pad = (-flat.size) % Q4_BLOCK_SIZE
    if pad:
        flat = np.pad(flat, (0, pad), mode="constant")
    blocks = flat.reshape(-1, Q4_BLOCK_SIZE)
    amax = np.max(np.abs(blocks), axis=1, keepdims=True)
    scales = np.where(amax > 0.0, amax / 7.0, 0.0).astype(np.float16)
    inv_scales = np.where(scales.astype(np.float32) > 0.0, 1.0 / scales.astype(np.float32), 0.0)
    q = np.clip(np.rint(blocks * inv_scales), -8, 7).astype(np.int16) + 8
    packed = ((q[:, :16].astype(np.uint8)) | (q[:, 16:].astype(np.uint8) << 4)).astype(np.uint8)
    out = np.empty((blocks.shape[0], 18), dtype=np.uint8)
    out[:, :2] = np.frombuffer(scales.tobytes(), dtype=np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.tobytes(), int(flat.size)


def dequantize_q4_0(raw: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    n_blocks = len(raw) // 18
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 18)
    scales = buf[:, :2].copy().view(np.float16).astype(np.float32)
    packed = buf[:, 2:]
    lo = (packed & 0x0F).astype(np.float32) - 8.0
    hi = (packed >> 4).astype(np.float32) - 8.0
    vals = np.concatenate([lo, hi], axis=1) * scales
    return vals.ravel()[: int(np.prod(shape))].reshape(shape)


def read_tbin_meta(path: str) -> Dict:
    with open(path, "rb") as f:
        header = f.read(20)
        if len(header) != 20:
            raise ValueError(f"Truncated .tbin header in {path}")
        magic, version, flags, meta_len, n_tensors, expected_crc = struct.unpack("<4sHHIII", header)
        if magic != TBIN_MAGIC or version != TBIN_VERSION:
            raise ValueError(f"Invalid .tbin header in {path}: magic={magic!r}, version={version}")
        meta_bytes = f.read(meta_len)
    if crc32c(meta_bytes) != expected_crc:
        raise ValueError(f"Metadata CRC32C mismatch in {path}")
    return json.loads(meta_bytes.decode("utf-8"))

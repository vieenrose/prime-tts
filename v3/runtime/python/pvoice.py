# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
"""Binary .pvoice v1 reader/writer (pure NumPy + stdlib, zero PyTorch).

Header (64 bytes, little-endian):
  magic[8]        = b"PVOICE01"
  version         = uint32 (1)
  flags           = uint32 (bit 0: 0=fp16, 1=fp32)
  n_layers        = uint32 (8)
  head_dim        = uint32 (64)
  pv_frames       = uint32 (0..62)
  sample_rate     = uint32 (16000)
  precision_hint  = uint32 (0=fp32, 1=int8)
  payload_crc32   = uint32 (IEEE CRC-32 of payload)
  reserved[24]    = 24 zero bytes
Payload:
  contiguous [n_layers, 2, pv_frames, head_dim] float16 or float32 array.
"""
from dataclasses import dataclass
from pathlib import Path
import struct
import zlib

import numpy as np

PVOICE_MAGIC = b"PVOICE01"
PVOICE_VERSION = 1
HEADER_FMT = "<8s8I24s"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
assert HEADER_SIZE == 64

FLAG_FP32 = 1 << 0
N_LAYERS_DEFAULT = 8
HEAD_DIM_DEFAULT = 64
PV_MAX = 62


@dataclass
class PVoice:
    kv: np.ndarray  # float32 [n_layers, 2, pv_frames, head_dim]
    sample_rate: int = 16000
    precision_hint: int = 0  # 0=fp32, 1=int8
    stored_fp32: bool = False

    @property
    def n_layers(self) -> int:
        return int(self.kv.shape[0])

    @property
    def pv_frames(self) -> int:
        return int(self.kv.shape[2])

    @property
    def head_dim(self) -> int:
        return int(self.kv.shape[3])

    def to_ort_feed(self) -> dict:
        """Return dict mapping pk0, pv0, ..., pk{L-1}, pv{L-1} -> contiguous float32 [pv_frames, head_dim]."""
        feed = {}
        for i in range(self.n_layers):
            feed[f"pk{i}"] = np.ascontiguousarray(self.kv[i, 0], dtype=np.float32)
            feed[f"pv{i}"] = np.ascontiguousarray(self.kv[i, 1], dtype=np.float32)
        return feed


def empty_pvoice(n_layers: int = N_LAYERS_DEFAULT, head_dim: int = HEAD_DIM_DEFAULT) -> PVoice:
    return PVoice(kv=np.zeros((n_layers, 2, 0, head_dim), dtype=np.float32))


def save_pvoice(
    path,
    kv: np.ndarray,
    fp16: bool = True,
    sample_rate: int = 16000,
    precision_hint: int = 0,
) -> Path:
    """Serialize [n_layers, 2, pv_frames, head_dim] KV cache to a .pvoice v1 file."""
    arr = np.asarray(kv)
    if arr.ndim != 4 or arr.shape[1] != 2:
        raise ValueError(f"Expected kv shape [n_layers, 2, pv_frames, head_dim], got {arr.shape}")
    n_layers, _, pv_frames, head_dim = arr.shape
    if pv_frames > PV_MAX:
        raise ValueError(f"pv_frames={pv_frames} exceeds PV_MAX={PV_MAX}")

    dtype = np.dtype("<f2") if fp16 else np.dtype("<f4")
    flags = 0 if fp16 else FLAG_FP32
    payload = np.ascontiguousarray(arr, dtype=dtype).tobytes()
    crc = zlib.crc32(payload) & 0xFFFFFFFF

    header = struct.pack(
        HEADER_FMT,
        PVOICE_MAGIC,
        PVOICE_VERSION,
        flags,
        n_layers,
        head_dim,
        pv_frames,
        sample_rate,
        precision_hint,
        crc,
        b"\x00" * 24,
    )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(header + payload)
    return out


def load_pvoice(path, verify_crc: bool = True) -> PVoice:
    """Read and validate a .pvoice v1 file, returning float32 KV arrays."""
    raw = Path(path).read_bytes()
    if len(raw) < HEADER_SIZE:
        raise ValueError(f"Truncated .pvoice file ({len(raw)} bytes < {HEADER_SIZE})")
    (
        magic,
        version,
        flags,
        n_layers,
        head_dim,
        pv_frames,
        sample_rate,
        precision_hint,
        expected_crc,
        _reserved,
    ) = struct.unpack(HEADER_FMT, raw[:HEADER_SIZE])

    if magic != PVOICE_MAGIC:
        raise ValueError(f"Invalid .pvoice magic: {magic!r}")
    if version != PVOICE_VERSION:
        raise ValueError(f"Unsupported .pvoice version: {version}")
    if pv_frames > PV_MAX:
        raise ValueError(f"Invalid pv_frames={pv_frames} > {PV_MAX}")

    is_fp32 = bool(flags & FLAG_FP32)
    dtype = np.dtype("<f4") if is_fp32 else np.dtype("<f2")
    expected_bytes = n_layers * 2 * pv_frames * head_dim * dtype.itemsize
    payload = raw[HEADER_SIZE:]
    if len(payload) != expected_bytes:
        raise ValueError(f"Payload size mismatch: got {len(payload)}, expected {expected_bytes}")

    if verify_crc:
        actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise ValueError(f"CRC32 mismatch: got 0x{actual_crc:08x}, expected 0x{expected_crc:08x}")

    kv = np.frombuffer(payload, dtype=dtype).reshape(n_layers, 2, pv_frames, head_dim).astype(np.float32)
    return PVoice(
        kv=np.ascontiguousarray(kv),
        sample_rate=sample_rate,
        precision_hint=precision_hint,
        stored_fp32=is_fp32,
    )

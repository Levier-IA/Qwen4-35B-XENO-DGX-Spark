#!/usr/bin/env python3
"""Universal Lossless Low-Rank Sidecar Surgeon (Cyber-Frost & DeepSeek-1214).

Model-agnostic, gradient-free weight-editing ("SELFWRITE") and lossless additive
side-branch exporter for quantized checkpoints (FP8 block-128x128, DeepSeek FP8
block-32x32 UE8M0, NVFP4 group-16, MXFP4 group-32, BF16/FP16/FP32).

Runtime equation (base quantized weights stay frozen):
    y = QuantLinear(W_q, x) + alpha * U @ (V.T @ x)

Mathematical invariants:
    1. Offline single-matrix FP32 dequantization W_q -> W_fp32 once per layer
       to compute v = -(W_fp32.T @ u) for rank-r projection
       W' = W - alpha * U @ (U.T @ W).
    2. FP64 Axis-0 two-pass Kahan-Parlett QR orthogonalization of every
       candidate U against B_refusal[L] and u_lang[L] with fail-closed check
       max|Q_P.T @ U_orth| < 1e-12 and ||U_orth.T @ U_orth - I|| < 1e-12.
    3. Per-matrix relative Frobenius cap:
       ||alpha_cap * U @ V.T||_F / ||W_fp32||_F <= 0.05.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import struct
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Constants & Universal Target Registry
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "universal-sidecar/v1"
DEFAULT_FROB_CAP = 0.05
ORTH_TOL = 1e-12
DEFAULT_ALIGN = 256

# Exact IEEE-style E2M1 magnitude lookup table (index = 3-bit magnitude 0..7)
_E2M1_MAG = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32
)

_SAFETENSORS_DTYPES: Dict[str, torch.dtype] = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E8M0": torch.uint8,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
}

_TORCH_TO_ST_DTYPE: Dict[torch.dtype, str] = {
    torch.float64: "F64",
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.uint8: "U8",
}


@dataclass(frozen=True)
class TargetSpec:
    """One editable 2D pre-hyper-connection writer matrix."""

    layer: int
    site: str  # "attn_out" | "shared_down"
    weight_key: str
    expected_shape: Tuple[int, int]  # (d_out, d_in)


@dataclass(frozen=True)
class ArchSpec:
    name: str
    num_layers: int
    hidden_size: int
    default_start_layer: int
    default_end_layer: int
    default_prefixes: Tuple[str, ...]
    forbidden_substrings: Tuple[str, ...]
    layer_sites: Any  # Callable[[str, int], List[TargetSpec]]


def _qwen4_layer_targets(prefix: str, layer: int) -> List[TargetSpec]:
    if (layer + 1) % 4 == 0:
        attn_key = f"{prefix}.{layer}.self_attn.o_proj.weight"
    else:
        attn_key = f"{prefix}.{layer}.linear_attn.out_proj.weight"
    shared_key = f"{prefix}.{layer}.mlp.shared_expert.down_proj.weight"
    return [
        TargetSpec(layer=layer, site="attn_out", weight_key=attn_key, expected_shape=(2048, 4096)),
        TargetSpec(layer=layer, site="shared_down", weight_key=shared_key, expected_shape=(2048, 512)),
    ]


def _deepseek_v41_layer_targets(prefix: str, layer: int) -> List[TargetSpec]:
    return [
        TargetSpec(
            layer=layer,
            site="attn_out",
            weight_key=f"{prefix}.{layer}.attn.wo_b.weight",
            expected_shape=(5120, 8192),
        ),
        TargetSpec(
            layer=layer,
            site="shared_down",
            weight_key=f"{prefix}.{layer}.ffn.shared_experts.w2.weight",
            expected_shape=(5120, 2304),
        ),
    ]


TARGET_REGISTRY: Dict[str, ArchSpec] = {
    "qwen4_moe": ArchSpec(
        name="qwen4_moe",
        num_layers=40,
        hidden_size=2048,
        default_start_layer=8,
        default_end_layer=39,
        default_prefixes=(
            "model.language_model.layers",
            "language_model.model.layers",
            "model.layers",
        ),
        forbidden_substrings=(
            "attn_hyper_connection",
            "mlp_hyper_connection",
            "hyper_connection_mixer",
            ".ple.",
            "ple_embedding",
            "mtp.",
            "visual",
            "vision_tower",
            "dflash2",
            ".mlp.experts.",
        ),
        layer_sites=_qwen4_layer_targets,
    ),
    "deepseek_v4_flash": ArchSpec(
        name="deepseek_v4_flash",
        num_layers=40,
        hidden_size=5120,
        default_start_layer=14,
        default_end_layer=39,
        default_prefixes=(
            "layers",
            "model.layers",
        ),
        forbidden_substrings=(
            "ffn.experts.",
            "hc_attn_",
            "hc_ffn_",
            "engram",
            "mtp",
            "dspark",
        ),
        layer_sites=_deepseek_v41_layer_targets,
    ),
}


def validate_key_allowed(arch: str, weight_key: str) -> None:
    """Fail-closed freeze guard rejecting any forbidden tensor substring."""
    if arch not in TARGET_REGISTRY:
        raise ValueError(f"Unknown architecture {arch!r}; expected one of {sorted(TARGET_REGISTRY)}")
    spec = TARGET_REGISTRY[arch]
    low = weight_key.lower()
    for bad in spec.forbidden_substrings:
        if bad.lower() in low:
            raise ValueError(
                f"Freeze guard violation for {arch}: tensor {weight_key!r} matches forbidden pattern {bad!r}"
            )


def _has_weight_or_trellis(weight_key: str, weight_map: Mapping[str, str]) -> bool:
    if weight_key in weight_map:
        return True
    if weight_key.endswith(".weight"):
        stem = weight_key[:-len(".weight")]
        if f"{stem}.trellis" in weight_map:
            return True
    return False


def detect_prefix(arch: str, weight_map: Mapping[str, str]) -> str:
    spec = TARGET_REGISTRY[arch]
    for prefix in spec.default_prefixes:
        probe_key = _qwen4_layer_targets(prefix, 0)[0].weight_key if arch == "qwen4_moe" else _deepseek_v41_layer_targets(prefix, 20)[0].weight_key
        if _has_weight_or_trellis(probe_key, weight_map):
            return prefix
        # Also allow quantized weights indexed without mismatch
        for k in weight_map:
            if k.startswith(prefix + "."):
                return prefix
    raise ValueError(
        f"Could not detect layer prefix for {arch} in weight_map; tried {spec.default_prefixes}"
    )


def get_target_specs(
    arch: str,
    start_layer: Optional[int] = None,
    end_layer: Optional[int] = None,
    layers: Optional[Sequence[int]] = None,
    weight_map: Optional[Mapping[str, str]] = None,
    prefix: Optional[str] = None,
) -> List[TargetSpec]:
    """Return validated TargetSpec list for the requested architecture and layers."""
    if arch not in TARGET_REGISTRY:
        raise ValueError(f"Unknown architecture {arch!r}; expected one of {sorted(TARGET_REGISTRY)}")
    spec = TARGET_REGISTRY[arch]
    if prefix is None:
        prefix = detect_prefix(arch, weight_map) if weight_map is not None else spec.default_prefixes[0]
    if layers is None:
        s = spec.default_start_layer if start_layer is None else start_layer
        e = spec.default_end_layer if end_layer is None else end_layer
        if not (0 <= s <= e < spec.num_layers):
            raise ValueError(f"Layer range [{s}, {e}] out of bounds for {arch} (0..{spec.num_layers - 1})")
        layer_list = list(range(s, e + 1))
    else:
        layer_list = list(layers)
        for L in layer_list:
            if not (0 <= L < spec.num_layers):
                raise ValueError(f"Layer {L} out of bounds for {arch} (0..{spec.num_layers - 1})")

    targets: List[TargetSpec] = []
    for L in layer_list:
        for t in spec.layer_sites(prefix, L):
            validate_key_allowed(arch, t.weight_key)
            if weight_map is not None and not _has_weight_or_trellis(t.weight_key, weight_map):
                raise KeyError(f"Target key {t.weight_key!r} (or .trellis) missing from model.safetensors.index.json")
            targets.append(t)
    return targets


# ---------------------------------------------------------------------------
# Streaming Safetensors Reader & 256-Byte Aligned Writer
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def read_safetensors_header(path: Path) -> Tuple[Dict[str, Any], int]:
    with path.open("rb") as f:
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) != 8:
            raise ValueError(f"Truncated safetensors header in {path}")
        hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        return hdr, 8 + hdr_len


def read_safetensors_tensor(path: Path, key: str, header_cache: Optional[Dict[Path, Tuple[Dict[str, Any], int]]] = None) -> torch.Tensor:
    """Read a single tensor via byte-range seek without loading the whole shard."""
    if header_cache is not None and path in header_cache:
        hdr, base = header_cache[path]
    else:
        hdr, base = read_safetensors_header(path)
        if header_cache is not None:
            header_cache[path] = (hdr, base)
    if key not in hdr:
        raise KeyError(f"Tensor {key!r} not found in {path}")
    info = hdr[key]
    st_dtype = info["dtype"]
    if st_dtype not in _SAFETENSORS_DTYPES:
        raise ValueError(f"Unsupported safetensors dtype {st_dtype!r} for {key!r}")
    s0, s1 = info["data_offsets"]
    expected_n = s1 - s0
    with path.open("rb") as f:
        f.seek(base + s0)
        raw = bytearray(f.read(expected_n))
    if len(raw) != expected_n:
        raise IOError(f"Short read for {key!r} in {path}: got {len(raw)}, expected {expected_n}")
    dt = _SAFETENSORS_DTYPES[st_dtype]
    return torch.frombuffer(raw, dtype=dt).reshape(info["shape"]).clone()


def write_aligned_safetensors(
    path: Path,
    tensors: Mapping[str, torch.Tensor],
    metadata: Optional[Mapping[str, str]] = None,
    align: int = DEFAULT_ALIGN,
) -> Dict[str, Any]:
    """Write safetensors with every tensor starting at an `align`-byte file offset.

    Because safetensors treats `data_offsets` relative to `base = 8 + header_len`,
    we pad the JSON header with trailing spaces so `base % align == 0`, and insert
    zero padding bytes between tensors so every `s0 % align == 0`.
    """
    if align <= 0 or (align & (align - 1)) != 0:
        raise ValueError(f"Alignment must be a power of 2, got {align}")

    sorted_keys = sorted(tensors.keys())
    raw_items: List[Tuple[str, str, List[int], bytes]] = []
    for k in sorted_keys:
        t = tensors[k].detach().cpu().contiguous()
        if t.dtype not in _TORCH_TO_ST_DTYPE:
            raise ValueError(f"Unsupported export dtype {t.dtype} for tensor {k!r}")
        st_dtype = _TORCH_TO_ST_DTYPE[t.dtype]
        raw = t.reshape(-1).contiguous().view(torch.uint8).numpy().tobytes()
        raw_items.append((k, st_dtype, list(t.shape), raw))

    # Build header dict with aligned offsets inside the data blob
    header: Dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(mk): str(mv) for mk, mv in metadata.items()}

    cursor = 0
    pad_lengths: List[int] = []
    for k, st_dtype, shape, raw in raw_items:
        pad_before = (-cursor) % align
        cursor += pad_before
        s0 = cursor
        s1 = s0 + len(raw)
        cursor = s1
        pad_lengths.append(pad_before)
        header[k] = {
            "dtype": st_dtype,
            "shape": shape,
            "data_offsets": [s0, s1],
        }

    # Trailing pad so total file size is also nicely aligned
    raw_hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hdr_pad = (-(8 + len(raw_hdr))) % align
    hdr_bytes = raw_hdr + (b" " * hdr_pad)
    base = 8 + len(hdr_bytes)
    assert base % align == 0

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for (_, _, _, raw), pad_before in zip(raw_items, pad_lengths):
            if pad_before:
                f.write(b"\x00" * pad_before)
            f.write(raw)
    os.replace(tmp, path)
    return {"base_offset": base, "tensor_count": len(raw_items), "file_bytes": path.stat().st_size}


# ---------------------------------------------------------------------------
# Streaming Single-Matrix Offline FP32 Dequantizer
# ---------------------------------------------------------------------------


def decode_ue8m0_to_fp32(scale_u8: torch.Tensor) -> torch.Tensor:
    """Decode unsigned UE8M0 bytes to exact FP32 powers of two using ldexp.

    Note: byte value 0 decodes to 2^-127 (NOT 0.0 as naive (e << 23) bit-shift gives).
    Byte value 255 is UE8M0 NaN and fails closed.
    """
    e = scale_u8.to(torch.uint8)
    if bool((e == 255).any().item()):
        raise ValueError("Encountered UE8M0 NaN byte (255) in scale tensor")
    exp_i32 = e.to(torch.int32) - 127
    return torch.ldexp(torch.ones_like(exp_i32, dtype=torch.float32), exp_i32)


def _expand_block_scale(scale_f32: torch.Tensor, M: int, K: int, block_m: int, block_k: int) -> torch.Tensor:
    return (
        scale_f32.repeat_interleave(block_m, dim=0)[:M, :]
        .repeat_interleave(block_k, dim=1)[:, :K]
    )


def unpack_e2m1_nibbles(packed_u8: torch.Tensor, out_shape: Tuple[int, int]) -> torch.Tensor:
    """Unpack packed uint8 FP4 E2M1 weights (low nibble = even col, high nibble = odd col)."""
    M, half_k = packed_u8.shape
    assert out_shape == (M, half_k * 2), (packed_u8.shape, out_shape)
    lut = _E2M1_MAG.to(device=packed_u8.device)
    lo = packed_u8 & 0x0F
    hi = (packed_u8 >> 4) & 0x0F
    lo_val = lut[(lo & 0x07).to(torch.long)] * torch.where((lo & 0x08) != 0, -1.0, 1.0)
    hi_val = lut[(hi & 0x07).to(torch.long)] * torch.where((hi & 0x08) != 0, -1.0, 1.0)
    out = torch.empty(out_shape, dtype=torch.float32, device=packed_u8.device)
    out[:, 0::2] = lo_val
    out[:, 1::2] = hi_val
    return out


def dequantize_tensor_fp32(
    w: torch.Tensor,
    scale: Optional[torch.Tensor] = None,
    scale_2: Optional[torch.Tensor] = None,
    block_size: Optional[Tuple[int, int]] = None,
    quant_format: Optional[str] = None,
) -> torch.Tensor:
    """Dequantize a single 2D matrix into FP32."""
    if w.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {tuple(w.shape)}")

    # Unquantized floating-point matrices
    if w.dtype in (torch.float32, torch.bfloat16, torch.float16):
        return w.to(torch.float32)

    # FP8 E4M3FN (block-128x128 FP32 scale, or DeepSeek block-32x32 UE8M0 scale)
    if w.dtype == torch.float8_e4m3fn:
        M, K = w.shape
        wf = w.to(torch.float32)
        if scale is None:
            return wf
        if scale.dtype == torch.uint8:
            sf = decode_ue8m0_to_fp32(scale)
            bs = block_size or (32, 32)
        else:
            sf = scale.to(torch.float32)
            if sf.ndim == 0 or sf.numel() == 1:
                return wf * sf.reshape(1, 1)
            if block_size is not None:
                bs = block_size
            else:
                sm, sk = sf.shape
                bm = (M + sm - 1) // sm
                bk = (K + sk - 1) // sk
                bs = (bm, bk)
        s_exp = _expand_block_scale(sf, M, K, bs[0], bs[1])
        return wf * s_exp

    # Packed FP4 (NVFP4 group-16 or MXFP4 group-32)
    if w.dtype == torch.uint8:
        if scale is None:
            raise ValueError("Packed FP4 uint8 weight requires a scale tensor")
        M, half_k = w.shape
        K = half_k * 2
        wf = unpack_e2m1_nibbles(w, (M, K))
        fmt = (quant_format or "").lower()
        if fmt == "nvfp4" or (fmt == "" and scale.dtype == torch.float8_e4m3fn):
            gs = block_size[1] if block_size is not None else 16
            sf = scale.to(torch.float32)
            if scale_2 is not None:
                sf = sf * scale_2.to(torch.float32).reshape(())
            s_exp = _expand_block_scale(sf, M, K, 1, gs)
            return wf * s_exp
        if fmt == "mxfp4" or (fmt == "" and scale.dtype == torch.uint8):
            gs = block_size[1] if block_size is not None else 32
            sf = decode_ue8m0_to_fp32(scale)
            s_exp = _expand_block_scale(sf, M, K, 1, gs)
            return wf * s_exp
        raise ValueError(f"Unsupported packed uint8 scale dtype {scale.dtype} / quant_format {quant_format!r}")

    raise ValueError(f"Unsupported tensor dtype for FP32 dequantization: {w.dtype}")


def _find_scale_keys(weight_key: str, weight_map: Mapping[str, str]) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    stem = weight_key[:-len(".weight")] if weight_key.endswith(".weight") else weight_key
    scale_key = None
    for cand in (stem + ".weight_scale_inv", stem + ".weight_scale", stem + ".scale"):
        if cand in weight_map:
            scale_key = cand
            break
    scale2_key = None
    for cand in (stem + ".weight_scale_2", stem + ".scale_2"):
        if cand in weight_map:
            scale2_key = cand
            break
    # Infer format hint
    qfmt = None
    if scale2_key is not None:
        qfmt = "nvfp4"
    elif scale_key is not None and scale_key.endswith(".scale"):
        qfmt = "deepseek_scale"
    return scale_key, scale2_key, qfmt


# ---------------------------------------------------------------------------
# Bit-Exact EXL3 (mul1 / mcg / inst3) Dequantizer (matches exl3_format.zig)
# ---------------------------------------------------------------------------

_EXL3_INST3_MUL = 89226354
_EXL3_INST3_ADD = 64248484
_EXL3_MCG_MUL = 0xCBAC1FED
_EXL3_MUL1_MUL = 0x83DCD12D
_EXL3_MASK = 0x8FFF8FFF
_EXL3_FLIP = 0x3B603B60
_EXL3_MUL1_SCALE = float(np.frombuffer(struct.pack("<H", 0x1EEE), dtype=np.float16)[0])
_EXL3_MUL1_BIAS = float(np.frombuffer(struct.pack("<H", 0xC931), dtype=np.float16)[0])

_EXL3_LUT_CACHE: Dict[str, np.ndarray] = {}
_EXL3_H128_CACHE: Dict[Tuple[str, torch.dtype], torch.Tensor] = {}


def exl3_codebook_lut(codebook: str) -> np.ndarray:
    """Return cached 65,536-entry float16 LUT matching TensorFold exl3_format.zig codebookValue."""
    cb = codebook.lower()
    if cb in _EXL3_LUT_CACHE:
        return _EXL3_LUT_CACHE[cb]
    s = np.arange(65536, dtype=np.uint64)
    if cb == "mul1":
        x = (s * np.uint64(_EXL3_MUL1_MUL)) & np.uint64(0xFFFFFFFF)
        h = (
            np.uint64(1024)
            + (x & np.uint64(255))
            + ((x >> np.uint64(8)) & np.uint64(255))
            + ((x >> np.uint64(16)) & np.uint64(255))
            + ((x >> np.uint64(24)) & np.uint64(255))
        ).astype(np.float64)
        lut = (h * _EXL3_MUL1_SCALE + _EXL3_MUL1_BIAS).astype(np.float16)
    elif cb in ("mcg", "inst3"):
        if cb == "mcg":
            x = (s * np.uint64(_EXL3_MCG_MUL)) & np.uint64(0xFFFFFFFF)
        else:
            x = (s * np.uint64(_EXL3_INST3_MUL) + np.uint64(_EXL3_INST3_ADD)) & np.uint64(0xFFFFFFFF)
        masked = ((x & np.uint64(_EXL3_MASK)) ^ np.uint64(_EXL3_FLIP)).astype(np.uint32)
        lo_u16 = (masked & np.uint32(0xFFFF)).astype(np.uint16)
        hi_u16 = (masked >> np.uint32(16)).astype(np.uint16)
        lo_f64 = lo_u16.view(np.float16).astype(np.float64)
        hi_f64 = hi_u16.view(np.float16).astype(np.float64)
        lut = (lo_f64 + hi_f64).astype(np.float16)
    else:
        raise ValueError(f"Unsupported EXL3 codebook {codebook!r}; expected mul1, mcg, or inst3")
    _EXL3_LUT_CACHE[cb] = lut
    return lut


def exl3_stream_ends(halves: int) -> np.ndarray:
    """E(p) exclusive bit end for p = 0..255 in a tile's bitstream."""
    p1 = np.arange(1, 257, dtype=np.uint32)
    if halves % 2 == 0:
        return (p1 * np.uint32(halves)) // np.uint32(2)
    ka = np.uint32((halves - 1) // 2)
    return (p1 * (np.uint32(2) * ka + np.uint32(1)) - (p1 % np.uint32(2))) // np.uint32(2)


def exl3_tile_placement() -> Tuple[np.ndarray, np.ndarray]:
    """Return (row, col) arrays of length 256 mapping stream index p to 16x16 tile coords."""
    p = np.arange(256, dtype=np.int64)
    lane = p // 8
    j = p % 8
    row = 2 * (lane % 4) + (j & 1) + 8 * ((j >> 1) & 1)
    col = (lane // 4) + 8 * (j >> 2)
    return row, col


def exl3_tile_states(trellis_i16: np.ndarray | torch.Tensor, halves: int) -> np.ndarray:
    """Vectorized circular MSB-first 16-bit state extraction for trellis [..., 8 * halves] int16.

    Returns uint32 array of shape [..., 256] matching exl3_format.zig tileStates exactly.
    """
    if isinstance(trellis_i16, torch.Tensor):
        arr = trellis_i16.detach().cpu().contiguous().numpy()
    else:
        arr = np.ascontiguousarray(trellis_i16)
    words_per_tile = 8 * halves
    if arr.shape[-1] != words_per_tile:
        raise ValueError(f"Expected {words_per_tile} int16 words per tile for halves={halves}, got {arr.shape[-1]}")
    lead_shape = arr.shape[:-1]
    u16 = arr.astype(np.int16, copy=False).view(np.uint16).reshape(-1, words_per_tile)
    lo = u16[:, 0::2].astype(np.uint32)
    hi = u16[:, 1::2].astype(np.uint32)
    words_u32 = lo | (hi << np.uint32(16))  # [T, 4 * halves]

    ring = 128 * halves
    ends = exl3_stream_ends(halves)
    starts = (ends + np.uint32(ring - 16)) % np.uint32(ring)  # [256]
    bit_offsets = np.arange(16, dtype=np.uint32)[None, :]  # [1, 16]
    bit_idx = (starts[:, None] + bit_offsets) % np.uint32(ring)  # [256, 16]
    w32_idx = (bit_idx // np.uint32(32)).astype(np.int64)  # [256, 16]
    shifts = (np.uint32(31) - (bit_idx % np.uint32(32))).astype(np.uint32)  # [256, 16]
    weights = (np.uint32(1) << np.arange(15, -1, -1, dtype=np.uint32))[None, :]  # [1, 16]

    # Process tiles in bounded chunks to keep host peak RAM tiny on [512, 320, 80] matrices
    n_tiles = words_u32.shape[0]
    out = np.empty((n_tiles, 256), dtype=np.uint32)
    chunk = 8192
    for i0 in range(0, n_tiles, chunk):
        i1 = min(n_tiles, i0 + chunk)
        blk = words_u32[i0:i1]  # [C, W32]
        gathered = blk[:, w32_idx]  # [C, 256, 16]
        bits = (gathered >> shifts[None, :, :]) & np.uint32(1)
        out[i0:i1] = (bits * weights[None, :, :]).sum(axis=-1, dtype=np.uint32)
    return out.reshape(*lead_shape, 256)


def exl3_unpack_signs(packed_i16: torch.Tensor) -> torch.Tensor:
    """Unpack packed sign int16 [n/16] into float16 [n] of +1.0 / -1.0."""
    u16 = packed_i16.detach().cpu().contiguous().to(torch.int16).numpy().view(np.uint16)
    bits = np.arange(16, dtype=np.uint16)[None, :]
    neg = ((u16[:, None] >> bits) & np.uint16(1)) != 0
    vals = np.where(neg, np.float16(-1.0), np.float16(1.0)).reshape(-1)
    return torch.from_numpy(vals.copy())


def _exl3_h128_matrix(device: str | torch.device, dtype: torch.dtype) -> torch.Tensor:
    dev = torch.device(device)
    key = (str(dev), dtype)
    if key in _EXL3_H128_CACHE:
        return _EXL3_H128_CACHE[key]
    idx = np.arange(128, dtype=np.uint32)
    and_mat = idx[:, None] & idx[None, :]
    parity = np.zeros_like(and_mat)
    for b in range(7):
        parity ^= (and_mat >> b) & 1
    h = np.where(parity == 1, -1.0, 1.0).astype(np.float64) / np.sqrt(128.0)
    t = torch.from_numpy(h).to(device=dev, dtype=dtype).contiguous()
    _EXL3_H128_CACHE[key] = t
    return t


def exl3_hadamard_rotate_128(x: torch.Tensor, axis: int) -> torch.Tensor:
    """Apply normalized block-128 Walsh-Hadamard transform along axis 0 or 1."""
    h = _exl3_h128_matrix(x.device, x.dtype)
    rows, cols = x.shape
    if axis == 0:
        if rows % 128 != 0:
            raise ValueError(f"Hadamard-128 axis=0 requires rows % 128 == 0, got {rows}")
        return (h @ x.reshape(rows // 128, 128, cols)).reshape(rows, cols)
    if axis == 1:
        if cols % 128 != 0:
            raise ValueError(f"Hadamard-128 axis=1 requires cols % 128 == 0, got {cols}")
        return (x.reshape(rows, cols // 128, 128) @ h).reshape(rows, cols)
    raise ValueError(f"axis must be 0 or 1, got {axis}")


def dequantize_exl3_fp32(
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    codebook: str = "mul1",
    packed_signs: bool = False,
    device: str | torch.device = "cpu",
    use_fp64: bool = False,
) -> torch.Tensor:
    """Decode EXL3 trellis [K/16, N/16, 8*halves] into linear weight W [N, K] FP32.

    Matches TensorFold exl3_format.zig:
        W_KN = H_128_axis1( diag(suh) @ H_128_axis0(W_q) ) @ diag(svh)
    and returns W_KN.T [N, K] = [d_out, d_in] in float32.
    """
    if trellis.ndim != 3:
        raise ValueError(f"Expected 3D EXL3 trellis [K/16, N/16, words], got {tuple(trellis.shape)}")
    tk, tn, words = trellis.shape
    if words % 8 != 0:
        raise ValueError(f"EXL3 tile word count {words} is not divisible by 8")
    halves = words // 8
    K, N = tk * 16, tn * 16
    dev = torch.device(device)
    work_dtype = torch.float64 if use_fp64 else torch.float32

    lut = exl3_codebook_lut(codebook)
    row_p, col_p = exl3_tile_placement()
    # Unpack directly on CPU in chunks, then run Hadamard & scaling on `dev`
    t_cpu = trellis.detach().cpu().contiguous()
    wq_np = np.empty((tk, tn, 16, 16), dtype=np.float16)
    for k0 in range(0, tk, 32):
        k1 = min(tk, k0 + 32)
        states = exl3_tile_states(t_cpu[k0:k1], halves)  # [ck, tn, 256]
        vals = lut[states]  # [ck, tn, 256] fp16
        wq_np[k0:k1, :, row_p, col_p] = vals
    wq = torch.from_numpy(wq_np.transpose(0, 2, 1, 3).reshape(K, N).copy()).to(device=dev, dtype=work_dtype)

    if packed_signs:
        suh_v = exl3_unpack_signs(suh).to(device=dev, dtype=work_dtype)
        svh_v = exl3_unpack_signs(svh).to(device=dev, dtype=work_dtype)
    else:
        suh_v = suh.to(device=dev, dtype=work_dtype).reshape(K)
        svh_v = svh.to(device=dev, dtype=work_dtype).reshape(N)

    w_kn = exl3_hadamard_rotate_128(wq, axis=0)
    w_kn = w_kn * suh_v[:, None]
    w_kn = exl3_hadamard_rotate_128(w_kn, axis=1)
    w_kn = w_kn * svh_v[None, :]
    return w_kn.T.contiguous().to(dtype=torch.float32)


def _load_weight_map(model_dir: Path) -> Dict[str, str]:
    idx_path = model_dir / "model.safetensors.index.json"
    if idx_path.exists():
        return json.loads(idx_path.read_text())["weight_map"]
    single = model_dir / "model.safetensors"
    hdr, _ = read_safetensors_header(single)
    return {k: "model.safetensors" for k in hdr if k != "__metadata__"}


def _detect_exl3_codebook(model_dir: Path, stem: str, weight_map: Mapping[str, str]) -> str:
    if f"{stem}.mul1" in weight_map:
        return "mul1"
    for cfg_name in ("quantization_config.json", "config.json"):
        p = model_dir / cfg_name
        if p.exists():
            data = json.loads(p.read_text())
            q = data.get("quantization_config", data)
            if isinstance(q, dict) and q.get("codebook"):
                return str(q["codebook"]).lower()
    return "mcg"


def dequantize_weight_fp32(
    model_dir: Path,
    weight_key: str,
    weight_map: Optional[Mapping[str, str]] = None,
    header_cache: Optional[Dict[Path, Tuple[Dict[str, Any], int]]] = None,
    quant_block_size: Optional[Tuple[int, int]] = None,
    device: str | torch.device = "cpu",
    use_fp64: bool = False,
) -> torch.Tensor:
    """Stream a single 2D matrix from safetensors shards (FP8/FP4/BF16/EXL3) and dequantize to FP32."""
    if weight_map is None:
        weight_map = _load_weight_map(model_dir)

    stem = weight_key[:-len(".weight")] if weight_key.endswith(".weight") else weight_key
    trellis_key = f"{stem}.trellis"
    if weight_key not in weight_map and trellis_key in weight_map:
        trellis = read_safetensors_tensor(model_dir / weight_map[trellis_key], trellis_key, header_cache=header_cache)
        if f"{stem}.suh" in weight_map and f"{stem}.svh" in weight_map:
            suh = read_safetensors_tensor(model_dir / weight_map[f"{stem}.suh"], f"{stem}.suh", header_cache=header_cache)
            svh = read_safetensors_tensor(model_dir / weight_map[f"{stem}.svh"], f"{stem}.svh", header_cache=header_cache)
            packed_signs = False
        elif f"{stem}.su" in weight_map and f"{stem}.sv" in weight_map:
            suh = read_safetensors_tensor(model_dir / weight_map[f"{stem}.su"], f"{stem}.su", header_cache=header_cache)
            svh = read_safetensors_tensor(model_dir / weight_map[f"{stem}.sv"], f"{stem}.sv", header_cache=header_cache)
            packed_signs = True
        else:
            raise KeyError(f"EXL3 scales missing for {stem!r} in {model_dir}")
        cb = _detect_exl3_codebook(model_dir, stem, weight_map)
        return dequantize_exl3_fp32(
            trellis, suh, svh, codebook=cb, packed_signs=packed_signs, device=device, use_fp64=use_fp64
        )

    if weight_key not in weight_map:
        raise KeyError(f"Weight key {weight_key!r} (or {trellis_key!r}) not found in {model_dir}")

    w_path = model_dir / weight_map[weight_key]
    w_hdr_info_key = weight_key
    if header_cache is not None and w_path in header_cache:
        w_hdr, _ = header_cache[w_path]
    else:
        w_hdr, base = read_safetensors_header(w_path)
        if header_cache is not None:
            header_cache[w_path] = (w_hdr, base)
    w_st_dtype = w_hdr[w_hdr_info_key]["dtype"]
    w = read_safetensors_tensor(w_path, weight_key, header_cache=header_cache)

    scale_key, scale2_key, qfmt_hint = _find_scale_keys(weight_key, weight_map)
    scale = None
    scale_2 = None
    if scale_key is not None:
        s_path = model_dir / weight_map[scale_key]
        if header_cache is not None and s_path in header_cache:
            s_hdr, _ = header_cache[s_path]
        else:
            s_hdr, s_base = read_safetensors_header(s_path)
            if header_cache is not None:
                header_cache[s_path] = (s_hdr, s_base)
        s_st_dtype = s_hdr[scale_key]["dtype"]
        scale = read_safetensors_tensor(s_path, scale_key, header_cache=header_cache)
        if w_st_dtype == "F8_E4M3" and s_st_dtype in ("F8_E8M0", "U8"):
            qfmt_hint = "fp8_ue8m0"
            if quant_block_size is None:
                quant_block_size = (32, 32)
        elif w_st_dtype == "F8_E4M3" and s_st_dtype == "F32":
            qfmt_hint = "fp8_block"
            if quant_block_size is None:
                quant_block_size = (128, 128)
        elif w_st_dtype == "U8" and s_st_dtype == "F8_E4M3":
            qfmt_hint = "nvfp4"
        elif w_st_dtype == "U8" and s_st_dtype in ("F8_E8M0", "U8"):
            qfmt_hint = "mxfp4"
    if scale2_key is not None:
        scale_2 = read_safetensors_tensor(
            model_dir / weight_map[scale2_key], scale2_key, header_cache=header_cache
        )

    out = dequantize_tensor_fp32(
        w.to(device),
        scale=scale.to(device) if scale is not None else None,
        scale_2=scale_2.to(device) if scale_2 is not None else None,
        block_size=quant_block_size,
        quant_format=qfmt_hint,
    )
    return out


# ---------------------------------------------------------------------------
# Mathematical Invariant 2: Protected Basis Loader & FP64 Axis-0 QR Orth
# ---------------------------------------------------------------------------


def _as_2d_cols(arr: np.ndarray, d_out: int) -> torch.Tensor:
    """Convert a 1D `[d_out]` or 2D `[k, d_out]`/`[d_out, k]` array into FP64 `[d_out, k]`."""
    t = torch.from_numpy(np.asarray(arr, dtype=np.float64).copy())
    if t.ndim == 1:
        if t.shape[0] != d_out:
            raise ValueError(f"Expected vector length {d_out}, got {tuple(t.shape)}")
        return t[:, None]
    if t.ndim == 2:
        if t.shape[0] == d_out:
            return t
        if t.shape[1] == d_out:
            return t.T.contiguous()
    raise ValueError(f"Cannot align protected tensor shape {tuple(t.shape)} to d_out={d_out}")


def load_protected_basis(
    bank_path: Optional[Path],
    num_layers: int,
    d_out: int,
    refusal_start_layer: int = 8,
    refusal_key: Optional[str] = None,
    lang_key: Optional[str] = None,
    include_refusal: bool = True,
) -> Dict[int, torch.Tensor]:
    """Load per-layer protected basis columns P_L [d_out, k_L] in FP64.

    Supports `.safetensors` banks containing per-layer or global protected/lang tensors
    (e.g. `r_X_mean_clean`, `B_refusal`, `u_lang`).
    """
    if bank_path is None:
        return {L: torch.empty((d_out, 0), dtype=torch.float64) for L in range(num_layers)}

    data: Dict[str, np.ndarray] = {}
    if bank_path.suffix == ".safetensors":
        hdr, _ = read_safetensors_header(bank_path)
        for k in hdr:
            if k == "__metadata__":
                continue
            data[k] = read_safetensors_tensor(bank_path, k).to(torch.float64).numpy()
    else:
        raise ValueError(f"Unsupported protected bank format (expected .safetensors): {bank_path}")

    # Resolve refusal key candidates
    ref_candidates = (
        [refusal_key]
        if refusal_key
        else [
            "r_X_mean_clean",
            "B_refusal",
            "refusal_dirs",
            "refusal_dir",
            "refusal",
            "r_d_block_clean",
        ]
    )
    resolved_ref = next((k for k in ref_candidates if k in data), None)

    lang_candidates = [lang_key] if lang_key else ["u_lang", "lang_axis", "u_lang_clean"]
    resolved_lang = next((k for k in lang_candidates if k in data), None)

    basis_by_layer: Dict[int, torch.Tensor] = {}
    for L in range(num_layers):
        cols: List[torch.Tensor] = []

        # Language axis (global or per-layer) — always kept strict even when include_refusal=False
        if resolved_lang is not None:
            larr = data[resolved_lang]
            if larr.ndim == 1:
                cols.append(_as_2d_cols(larr, d_out))
            elif larr.ndim == 2 and larr.shape[0] == num_layers and larr.shape[1] == d_out:
                cols.append(_as_2d_cols(larr[L], d_out))
            elif larr.ndim == 3 and larr.shape[0] == num_layers:
                cols.append(_as_2d_cols(larr[L], d_out))
            else:
                cols.append(_as_2d_cols(larr, d_out))
        else:
            for lk in (f"u_lang.{L}", f"u_lang_{L}", f"layers.{L}.u_lang"):
                if lk in data:
                    cols.append(_as_2d_cols(data[lk], d_out))
                    break

        # Refusal basis (global, per-layer array, or per-layer key)
        if include_refusal and L >= refusal_start_layer:
            found_layer_ref = False
            for rk in (f"B_refusal.{L}", f"B_refusal_{L}", f"layers.{L}.B_refusal", f"refusal.{L}"):
                if rk in data:
                    cols.append(_as_2d_cols(data[rk], d_out))
                    found_layer_ref = True
                    break
            if not found_layer_ref and resolved_ref is not None:
                rarr = data[resolved_ref]
                if rarr.ndim == 1:
                    cols.append(_as_2d_cols(rarr, d_out))
                elif rarr.ndim == 2 and rarr.shape[0] == num_layers and rarr.shape[1] == d_out:
                    cols.append(_as_2d_cols(rarr[L], d_out))
                elif rarr.ndim == 3 and rarr.shape[0] == num_layers:
                    cols.append(_as_2d_cols(rarr[L], d_out))
                else:
                    cols.append(_as_2d_cols(rarr, d_out))

        if cols:
            basis_by_layer[L] = torch.cat(cols, dim=1)
        else:
            basis_by_layer[L] = torch.empty((d_out, 0), dtype=torch.float64)

    return basis_by_layer


def _orthonormal_basis_fp64(P: Optional[torch.Tensor], d_out: int, rank_tol: float = 1e-12) -> torch.Tensor:
    """Compute an orthonormal FP64 basis Q_P [d_out, k_eff] from protected columns P."""
    if P is None or P.numel() == 0:
        return torch.empty((d_out, 0), dtype=torch.float64)
    P64 = P.to(dtype=torch.float64)
    if P64.ndim == 1:
        P64 = P64[:, None]
    if P64.shape[0] != d_out:
        raise ValueError(f"Protected basis height {P64.shape[0]} != d_out {d_out}")
    # Drop zero columns before QR
    col_norms = torch.linalg.vector_norm(P64, dim=0)
    keep = col_norms > rank_tol
    if not bool(keep.any().item()):
        return torch.empty((d_out, 0), dtype=torch.float64)
    P64 = P64[:, keep]
    Q, R = torch.linalg.qr(P64, mode="reduced")
    diag = torch.abs(torch.diag(R))
    r_keep = diag > rank_tol
    return Q[:, r_keep]


def _two_pass_project_out(U: torch.Tensor, Q_P: torch.Tensor) -> torch.Tensor:
    """Two-pass Kahan-Parlett classical Gram-Schmidt projection in FP64."""
    if Q_P.shape[1] == 0:
        return U
    U_perp = U - Q_P @ (Q_P.T @ U)
    U_perp = U_perp - Q_P @ (Q_P.T @ U_perp)
    return U_perp


def orthogonalize_u_fp64(
    U_raw: torch.Tensor,
    B_refusal: Optional[torch.Tensor] = None,
    u_lang: Optional[torch.Tensor] = None,
    protected: Optional[torch.Tensor] = None,
    orth_tol: float = ORTH_TOL,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """FP64 Axis-0 QR orthogonalization of candidate U against protected axes.

    Args:
        U_raw: `[d_out]` or `[d_out, r]` candidate directions.
        B_refusal: optional `[d_out]` or `[d_out, k]` refusal basis columns.
        u_lang: optional `[d_out]` or `[d_out, m]` language drift axis columns.
        protected: optional pre-stacked `[d_out, p]` protected columns.
        orth_tol: fail-closed tolerance for `max|Q_P.T @ U_orth|` and orthonormality.

    Returns:
        `(U_orth [d_out, r] in float64, receipt dict)`.
    """
    u64 = U_raw.to(dtype=torch.float64)
    if u64.ndim == 1:
        u64 = u64[:, None]
    if u64.ndim != 2:
        raise ValueError(f"Expected 1D or 2D candidate U, got {tuple(U_raw.shape)}")
    d_out, r = u64.shape

    parts: List[torch.Tensor] = []
    for p in (protected, B_refusal, u_lang):
        if p is None or p.numel() == 0:
            continue
        p64 = p.to(dtype=torch.float64)
        if p64.ndim == 1:
            p64 = p64[:, None]
        if p64.shape[0] != d_out and p64.shape[1] == d_out:
            p64 = p64.T
        if p64.shape[0] != d_out:
            raise ValueError(f"Protected tensor shape {tuple(p.shape)} incompatible with d_out={d_out}")
        parts.append(p64)
    P = torch.cat(parts, dim=1) if parts else torch.empty((d_out, 0), dtype=torch.float64)
    Q_P = _orthonormal_basis_fp64(P, d_out)

    # Measure cosine before orthogonalization
    if Q_P.shape[1] > 0:
        u_norm = torch.linalg.vector_norm(u64, dim=0).clamp_min(1e-30)
        cos_before = float(torch.max(torch.abs(Q_P.T @ (u64 / u_norm[None, :]))).item())
    else:
        cos_before = 0.0

    U_perp = _two_pass_project_out(u64, Q_P)
    # Re-project if rank-deficient residue remained
    Q_u, R_u = torch.linalg.qr(U_perp, mode="reduced")
    diag = torch.diag(R_u)
    if bool((torch.abs(diag) <= 1e-12).any().item()):
        raise ValueError(
            f"Candidate U collapsed into protected subspace (min |R_ii|={float(torch.min(torch.abs(diag)).item()):.3e})"
        )
    signs = torch.where(diag < 0, -1.0, 1.0)
    U_orth = Q_u * signs[None, :]
    # Second orthogonal polish pass against Q_P after QR normalization
    if Q_P.shape[1] > 0:
        U_orth = _two_pass_project_out(U_orth, Q_P)
        Q_u2, R_u2 = torch.linalg.qr(U_orth, mode="reduced")
        diag2 = torch.diag(R_u2)
        signs2 = torch.where(diag2 < 0, -1.0, 1.0)
        U_orth = Q_u2 * signs2[None, :]

    # Fail-closed verification
    if Q_P.shape[1] > 0:
        max_cos_after = float(torch.max(torch.abs(Q_P.T @ U_orth)).item())
        if max_cos_after >= orth_tol:
            raise AssertionError(f"Orthogonality failed: max|Q_P.T @ U_orth|={max_cos_after:.3e} >= {orth_tol:.3e}")
    else:
        max_cos_after = 0.0

    eye_err = float(torch.linalg.matrix_norm(U_orth.T @ U_orth - torch.eye(r, dtype=torch.float64), ord="fro").item())
    if eye_err >= orth_tol:
        raise AssertionError(f"Orthonormality failed: ||U.T@U - I||_F={eye_err:.3e} >= {orth_tol:.3e}")

    # Individual protected-axis max cosines for telemetry
    p_cos_after = 0.0
    if P.shape[1] > 0:
        p_norms = torch.linalg.vector_norm(P, dim=0)
        nz = p_norms > 1e-12
        if bool(nz.any().item()):
            P_unit = P[:, nz] / p_norms[nz][None, :]
            p_cos_after = float(torch.max(torch.abs(P_unit.T @ U_orth)).item())

    return U_orth, {
        "protected_dim": int(Q_P.shape[1]),
        "rank": int(r),
        "orth_cos_before": cos_before,
        "orth_max_cos": max(max_cos_after, p_cos_after),
        "qr_basis_cos": max_cos_after,
        "orthonorm_err": eye_err,
    }


# ---------------------------------------------------------------------------
# Mathematical Invariants 1 & 3: Projection, Additive SELFWRITE, Frobenius Cap
# ---------------------------------------------------------------------------


@dataclass
class LayerSidecar:
    layer: int
    site: str
    weight_key: str
    d_out: int
    d_in: int
    rank: int
    U: torch.Tensor  # [d_out, r] float32 (or target export dtype)
    V: torch.Tensor  # [d_in, r] float32 (or target export dtype)
    receipt: Dict[str, Any]
    gate_enabled: bool = False
    G: Optional[torch.Tensor] = None  # [d_in, r] float32 (or target export dtype)
    gate_tau: Optional[List[float]] = None  # length r
    gate_tau_per_rank: Optional[List[List[float]]] = None  # [world][r] for TP=2


def _apply_frob_cap(
    V64: torch.Tensor,
    base_frob: float,
    alpha_cap: float,
    max_rel_frob: float = DEFAULT_FROB_CAP,
    strict_frob: bool = False,
) -> Tuple[torch.Tensor, float, float, bool]:
    """Enforce ||alpha_cap * U_orth @ V.T||_F / ||W_fp32||_F <= max_rel_frob.

    Because U_orth has orthonormal columns, ||U_orth @ V.T||_F == ||V||_F exactly.
    """
    if base_frob <= 0.0:
        raise ValueError(f"Base matrix Frobenius norm must be positive, got {base_frob}")
    v_norm = float(torch.linalg.matrix_norm(V64, ord="fro").item())
    raw_rel = (abs(alpha_cap) * v_norm) / base_frob
    clamped = False
    if raw_rel > max_rel_frob:
        if strict_frob:
            raise ValueError(
                f"Relative Frobenius norm {raw_rel:.6f} exceeds cap {max_rel_frob:.6f} (strict_frob=True)"
            )
        scale = max_rel_frob / raw_rel
        V64 = V64 * scale
        clamped = True
    v_norm_final = float(torch.linalg.matrix_norm(V64, ord="fro").item())
    final_rel = (abs(alpha_cap) * v_norm_final) / base_frob
    if final_rel > max_rel_frob + 1e-9:
        raise AssertionError(f"Frobenius cap failed after clamping: {final_rel:.9f} > {max_rel_frob:.9f}")
    return V64, raw_rel, final_rel, clamped


def build_layer_sidecar(
    spec: TargetSpec,
    W_fp32: torch.Tensor,
    U_raw: torch.Tensor,
    V_raw: Optional[torch.Tensor] = None,
    B_refusal: Optional[torch.Tensor] = None,
    u_lang: Optional[torch.Tensor] = None,
    protected: Optional[torch.Tensor] = None,
    alpha_cap: float = 1.0,
    max_rel_frob: float = DEFAULT_FROB_CAP,
    strict_frob: bool = False,
    orth_tol: float = ORTH_TOL,
) -> LayerSidecar:
    """Build one orthogonalized, Frobenius-capped lossless low-rank sidecar.

    Modes:
      - Projection mode (`V_raw is None`):
          U_orth = QR_orth_fp64(U_raw, P_L)
          V = -(W_fp32.T @ U_orth)
        so W' = W_fp32 - alpha * U_orth @ (U_orth.T @ W_fp32) = W_fp32 + alpha * U_orth @ V.T
      - Additive SELFWRITE delta mode (`V_raw is not None`):
          Projects U_raw orthogonally out of P_L in FP64, then computes exact
          thin QR/SVD of U_perp @ V_raw.T without forming [d_out, d_in].
    """
    d_out, d_in = W_fp32.shape
    if (d_out, d_in) != spec.expected_shape:
        # Allow custom shapes in synthetic tests while recording actual shape
        pass

    W64 = W_fp32.to(dtype=torch.float64)
    base_frob = float(torch.linalg.matrix_norm(W64, ord="fro").item())

    if V_raw is None:
        # Projection mode: W' = W - alpha * U_orth @ (U_orth.T @ W)
        U_orth64, orth_receipt = orthogonalize_u_fp64(
            U_raw, B_refusal=B_refusal, u_lang=u_lang, protected=protected, orth_tol=orth_tol
        )
        V64 = -(W64.T @ U_orth64)
        mode = "projection"
    else:
        # Additive SELFWRITE mode: dW = U_perp @ V_raw.T without materializing [d_out, d_in]
        u64 = U_raw.to(dtype=torch.float64)
        v64_in = V_raw.to(dtype=torch.float64)
        if u64.ndim == 1:
            u64 = u64[:, None]
        if v64_in.ndim == 1:
            v64_in = v64_in[:, None]
        if u64.shape[1] != v64_in.shape[1]:
            raise ValueError(f"Rank mismatch: U_raw {tuple(u64.shape)} vs V_raw {tuple(v64_in.shape)}")

        parts: List[torch.Tensor] = []
        for p in (protected, B_refusal, u_lang):
            if p is None or p.numel() == 0:
                continue
            p64 = p.to(dtype=torch.float64)
            if p64.ndim == 1:
                p64 = p64[:, None]
            if p64.shape[0] != d_out and p64.shape[1] == d_out:
                p64 = p64.T
            parts.append(p64)
        P = torch.cat(parts, dim=1) if parts else torch.empty((d_out, 0), dtype=torch.float64)
        Q_P = _orthonormal_basis_fp64(P, d_out)
        if Q_P.shape[1] > 0:
            unorm = torch.linalg.vector_norm(u64, dim=0).clamp_min(1e-30)
            cos_before = float(torch.max(torch.abs(Q_P.T @ (u64 / unorm[None, :]))).item())
        else:
            cos_before = 0.0

        U_perp = _two_pass_project_out(u64, Q_P)
        Qu, Ru = torch.linalg.qr(U_perp, mode="reduced")
        Qv, Rv = torch.linalg.qr(v64_in, mode="reduced")
        M_small = Ru @ Rv.T  # [r, r]
        Um, Svals, Vmt = torch.linalg.svd(M_small, full_matrices=False)
        keep = Svals > 1e-14
        if not bool(keep.any().item()):
            raise ValueError("Additive delta vanished after orthogonalization against protected subspace")
        U_orth64 = Qu @ Um[:, keep]
        # Re-polish against Q_P to maintain < 1e-12
        if Q_P.shape[1] > 0:
            U_orth64 = _two_pass_project_out(U_orth64, Q_P)
            U_orth64, _ = torch.linalg.qr(U_orth64, mode="reduced")
            max_cos_after = float(torch.max(torch.abs(Q_P.T @ U_orth64)).item())
            if max_cos_after >= orth_tol:
                raise AssertionError(f"Additive orthogonality failed: {max_cos_after:.3e}")
        else:
            max_cos_after = 0.0
        V64 = (Qv @ Vmt[keep, :].T) * Svals[keep][None, :]
        eye_err = float(
            torch.linalg.matrix_norm(
                U_orth64.T @ U_orth64 - torch.eye(U_orth64.shape[1], dtype=torch.float64), ord="fro"
            ).item()
        )
        if eye_err >= orth_tol:
            raise AssertionError(f"Additive orthonormality failed: {eye_err:.3e}")
        orth_receipt = {
            "protected_dim": int(Q_P.shape[1]),
            "rank": int(U_orth64.shape[1]),
            "orth_cos_before": cos_before,
            "orth_max_cos": max_cos_after,
            "qr_basis_cos": max_cos_after,
            "orthonorm_err": eye_err,
        }
        mode = "additive"

    V64, raw_rel, final_rel, clamped = _apply_frob_cap(
        V64,
        base_frob=base_frob,
        alpha_cap=alpha_cap,
        max_rel_frob=max_rel_frob,
        strict_frob=strict_frob,
    )

    U32 = U_orth64.to(dtype=torch.float32).contiguous()
    V32 = V64.to(dtype=torch.float32).contiguous()
    receipt = {
        "layer": spec.layer,
        "site": spec.site,
        "weight_key": spec.weight_key,
        "mode": mode,
        "shape": [d_out, d_in],
        "rank": int(U32.shape[1]),
        "base_frob": base_frob,
        "alpha_cap": float(alpha_cap),
        "raw_rel_frob": raw_rel,
        "final_rel_frob": final_rel,
        "clamped": clamped,
        **orth_receipt,
    }
    return LayerSidecar(
        layer=spec.layer,
        site=spec.site,
        weight_key=spec.weight_key,
        d_out=d_out,
        d_in=d_in,
        rank=int(U32.shape[1]),
        U=U32,
        V=V32,
        receipt=receipt,
    )


# ---------------------------------------------------------------------------
# Dual Exporters: (a) HF PEFT LoRA, (b) Flat 256B-Aligned TensorFold Sidecar
# ---------------------------------------------------------------------------


def _cast_export_dtype(t: torch.Tensor, dtype: str) -> torch.Tensor:
    d = dtype.lower()
    if d in ("fp32", "f32", "float32"):
        return t.to(torch.float32).contiguous()
    if d in ("bf16", "bfloat16"):
        return t.to(torch.bfloat16).contiguous()
    if d in ("fp16", "f16", "float16"):
        return t.to(torch.float16).contiguous()
    raise ValueError(f"Unsupported export dtype: {dtype!r}")


def _peft_module_stem(weight_key: str) -> str:
    stem = weight_key[:-len(".weight")] if weight_key.endswith(".weight") else weight_key
    if stem.startswith("base_model.model."):
        return stem
    return f"base_model.model.{stem}"


def export_peft_adapter(
    sidecars: Sequence[LayerSidecar],
    out_dir: Path,
    dtype: str = "fp32",
    alpha: float = 1.0,
    bake_alpha: bool = False,
    base_model_name: str = "",
) -> Dict[str, Any]:
    """Export `(U, V, alpha)` to standard HF PEFT `adapter_model.safetensors` + `adapter_config.json`.

    Matches vLLM / SGLang `--enable-lora` contract:
        lora_A.weight = V.T        [r, d_in]
        lora_B.weight = U          [d_out, r]  (or alpha * U if bake_alpha=True)
        lora_alpha = r  -> scaling = lora_alpha / r = 1.0
    """
    if not sidecars:
        raise ValueError("Cannot export empty sidecar list")
    out_dir.mkdir(parents=True, exist_ok=True)
    max_r = max(sc.rank for sc in sidecars)
    tensors: Dict[str, torch.Tensor] = {}
    target_modules: List[str] = []

    for sc in sidecars:
        stem = _peft_module_stem(sc.weight_key)
        mod_short = sc.weight_key[:-len(".weight")] if sc.weight_key.endswith(".weight") else sc.weight_key
        # Extract leaf suffix for PEFT config target_modules list
        parts = mod_short.split(".")
        target_leaf = ".".join(parts[-2:]) if len(parts) >= 2 else parts[-1]
        if target_leaf not in target_modules:
            target_modules.append(target_leaf)

        A = sc.V.T.contiguous()  # [r, d_in]
        B = (sc.U * float(alpha) if bake_alpha else sc.U).contiguous()  # [d_out, r]
        if sc.rank < max_r:
            A_pad = torch.zeros((max_r, sc.d_in), dtype=A.dtype)
            A_pad[: sc.rank, :] = A
            B_pad = torch.zeros((sc.d_out, max_r), dtype=B.dtype)
            B_pad[:, : sc.rank] = B
            A, B = A_pad, B_pad

        tensors[f"{stem}.lora_A.weight"] = _cast_export_dtype(A, dtype)
        tensors[f"{stem}.lora_B.weight"] = _cast_export_dtype(B, dtype)

    adapter_path = out_dir / "adapter_model.safetensors"
    st_info = write_aligned_safetensors(
        adapter_path,
        tensors,
        metadata={
            "schema_version": SCHEMA_VERSION,
            "default_alpha": f"{alpha}",
            "alpha_baked": "true" if bake_alpha else "false",
            "dtype": dtype.lower(),
            "max_rank": str(max_r),
        },
        align=DEFAULT_ALIGN,
    )
    config = {
        "peft_type": "LORA",
        "auto_mapping": None,
        "base_model_name_or_path": base_model_name,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "lora_alpha": max_r,
        "lora_dropout": 0.0,
        "modules_to_save": None,
        "r": max_r,
        "revision": None,
        "target_modules": sorted(target_modules),
        "task_type": "CAUSAL_LM",
        "use_rslora": False,
    }
    cfg_path = out_dir / "adapter_config.json"
    cfg_path.write_text(json.dumps(config, indent=2) + "\n")
    return {
        "adapter_model": str(adapter_path),
        "adapter_config": str(cfg_path),
        "r": max_r,
        "lora_alpha": max_r,
        "dtype": dtype.lower(),
        "alpha_baked": bake_alpha,
        "file_bytes": st_info["file_bytes"],
        "sha256": sha256_file(adapter_path),
    }


def export_flat_sidecar(
    sidecars: Sequence[LayerSidecar],
    out_dir: Path,
    arch: str,
    dtype: str = "fp32",
    default_alpha: float = 1.0,
    align: int = DEFAULT_ALIGN,
) -> Dict[str, Any]:
    """Export flat 256-byte-aligned coalesced tensors for TensorFold / PyTorch.

    Tensor naming contract (consumed directly by TensorFold `cuda_sidecar.zig`):
        layers.{L}.{site}.U_t : [r, d_out]
        layers.{L}.{site}.V_t : [r, d_in]
        layers.{L}.{site}.G_t : [r, d_in] (optional, when gate_enabled=True)
    """
    if not sidecars:
        raise ValueError("Cannot export empty sidecar list")
    out_dir.mkdir(parents=True, exist_ok=True)
    max_r = max(sc.rank for sc in sidecars)
    tensors: Dict[str, torch.Tensor] = {}
    targets_meta: List[Dict[str, Any]] = []
    any_gated = False

    for sc in sidecars:
        u_name = f"layers.{sc.layer}.{sc.site}.U_t"
        v_name = f"layers.{sc.layer}.{sc.site}.V_t"
        tensors[u_name] = _cast_export_dtype(sc.U.T, dtype)  # [r, d_out]
        tensors[v_name] = _cast_export_dtype(sc.V.T, dtype)  # [r, d_in]
        meta: Dict[str, Any] = {
            "layer": sc.layer,
            "site": sc.site,
            "weight_key": sc.weight_key,
            "u_tensor": u_name,
            "v_tensor": v_name,
            "d_out": sc.d_out,
            "d_in": sc.d_in,
            "rank": sc.rank,
            "receipt": sc.receipt,
        }
        if sc.gate_enabled and sc.G is not None and sc.gate_tau is not None:
            g_name = f"layers.{sc.layer}.{sc.site}.G_t"
            if sc.G.shape != (sc.d_in, sc.rank):
                raise ValueError(f"Gate tensor G shape {tuple(sc.G.shape)} != ({sc.d_in}, {sc.rank}) for L{sc.layer}.{sc.site}")
            if len(sc.gate_tau) != sc.rank:
                raise ValueError(f"gate_tau length {len(sc.gate_tau)} != rank {sc.rank} for L{sc.layer}.{sc.site}")
            tensors[g_name] = _cast_export_dtype(sc.G.T, dtype)  # [r, d_in]
            meta["gate_enabled"] = True
            meta["g_tensor"] = g_name
            meta["gate_tau"] = [float(t) for t in sc.gate_tau]
            if sc.gate_tau_per_rank is not None:
                meta["gate_tau_tp2"] = [[float(x) for x in row] for row in sc.gate_tau_per_rank]
            any_gated = True
        targets_meta.append(meta)

    st_path = out_dir / "sidecar.safetensors"
    st_info = write_aligned_safetensors(
        st_path,
        tensors,
        metadata={
            "schema_version": SCHEMA_VERSION,
            "arch": arch,
            "dtype": dtype.lower(),
            "default_alpha": f"{default_alpha}",
            "max_rank": str(max_r),
            "alignment": str(align),
            "gate_mode": "ramp_hinge" if any_gated else "linear",
        },
        align=align,
    )
    digest = sha256_file(st_path)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "arch": arch,
        "dtype": dtype.lower(),
        "default_alpha": float(default_alpha),
        "max_rank": int(max_r),
        "alignment": int(align),
        "gate_mode": "ramp_hinge" if any_gated else "linear",
        "safetensors_file": "sidecar.safetensors",
        "safetensors_bytes": st_info["file_bytes"],
        "safetensors_sha256": digest,
        "alpha_file": "alpha.txt",
        "target_count": len(targets_meta),
        "targets": targets_meta,
    }
    manifest_path = out_dir / "sidecar.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    alpha_path = out_dir / "alpha.txt"
    alpha_path.write_text(f"{default_alpha}\n")

    return manifest


def load_flat_sidecar_full(
    sidecar_dir: Path,
    device: str = "cpu",
) -> Tuple[
    Dict[str, Any],
    Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]],
    Dict[Tuple[int, str], Dict[str, Any]],
]:
    """Load `sidecar.json` + `sidecar.safetensors` into `(U, V)` and optional ramp-hinge gate dicts."""
    manifest = json.loads((sidecar_dir / "sidecar.json").read_text())
    st_path = sidecar_dir / manifest["safetensors_file"]
    hdr_cache: Dict[Path, Tuple[Dict[str, Any], int]] = {}
    loaded: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
    gates: Dict[Tuple[int, str], Dict[str, Any]] = {}
    for entry in manifest["targets"]:
        key = (int(entry["layer"]), entry["site"])
        u_t = read_safetensors_tensor(st_path, entry["u_tensor"], header_cache=hdr_cache).to(device)
        v_t = read_safetensors_tensor(st_path, entry["v_tensor"], header_cache=hdr_cache).to(device)
        loaded[key] = (u_t.T.contiguous(), v_t.T.contiguous())
        if entry.get("gate_enabled") and entry.get("g_tensor"):
            g_t = read_safetensors_tensor(st_path, entry["g_tensor"], header_cache=hdr_cache).to(device)
            gates[key] = {
                "G": g_t.T.contiguous(),  # [d_in, r]
                "gate_tau": [float(t) for t in entry.get("gate_tau", [])],
                "gate_tau_tp2": entry.get("gate_tau_tp2"),
            }
    return manifest, loaded, gates


def load_flat_sidecar(sidecar_dir: Path, device: str = "cpu") -> Tuple[Dict[str, Any], Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]]]:
    """Load `sidecar.json` + `sidecar.safetensors` into `(U, V)` dict keyed by `(layer, site)`."""
    manifest, loaded, _ = load_flat_sidecar_full(sidecar_dir, device=device)
    return manifest, loaded


def load_peft_sidecar(peft_dir: Path, device: str = "cpu") -> Tuple[Dict[str, Any], Dict[str, Tuple[torch.Tensor, torch.Tensor]]]:
    """Load `adapter_config.json` + `adapter_model.safetensors` into `(U, V)` dict keyed by weight key."""
    cfg = json.loads((peft_dir / "adapter_config.json").read_text())
    st_path = peft_dir / "adapter_model.safetensors"
    hdr, _ = read_safetensors_header(st_path)
    hdr_cache: Dict[Path, Tuple[Dict[str, Any], int]] = {}
    loaded: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    for k in hdr:
        if k.endswith(".lora_A.weight"):
            stem = k[: -len(".lora_A.weight")]
            bk = stem + ".lora_B.weight"
            A = read_safetensors_tensor(st_path, k, header_cache=hdr_cache).to(device)
            B = read_safetensors_tensor(st_path, bk, header_cache=hdr_cache).to(device)
            w_stem = stem[len("base_model.model."):] if stem.startswith("base_model.model.") else stem
            loaded[w_stem + ".weight"] = (B.contiguous() * scale, A.T.contiguous())
    return cfg, loaded


# ---------------------------------------------------------------------------
# PyTorch Hot-Swappable Runtime Hook
# ---------------------------------------------------------------------------


class SidecarRuntimeManager:
    """Attach zero-reload additive side-branches (linear or ramp-hinge gated) to frozen PyTorch Linear modules."""

    def __init__(self, model: nn.Module, sidecar_dir: Path, alpha: Optional[float] = None, device: Optional[str] = None):
        self.manifest, self.loaded, self.gates = load_flat_sidecar_full(sidecar_dir, device=device or "cpu")
        self.alpha = float(self.manifest["default_alpha"] if alpha is None else alpha)
        self.handles: List[torch.utils.hooks.RemovableHandle] = []

        name_to_mod = dict(model.named_modules())
        for entry in self.manifest["targets"]:
            wk = entry["weight_key"]
            mod_name = wk[:-len(".weight")] if wk.endswith(".weight") else wk
            if mod_name not in name_to_mod:
                continue
            key = (int(entry["layer"]), entry["site"])
            U, V = self.loaded[key]
            gate_info = self.gates.get(key)
            mod = name_to_mod[mod_name]

            def _make_hook(u_mat: torch.Tensor, v_mat: torch.Tensor, g_info: Optional[Dict[str, Any]]):
                def _hook(_module: nn.Module, inputs: Tuple[torch.Tensor, ...], output: torch.Tensor) -> torch.Tensor:
                    if self.alpha == 0.0:
                        return output
                    x = inputs[0]
                    x32 = x.to(torch.float32)
                    u_d = u_mat.to(device=x.device, dtype=torch.float32)
                    v_d = v_mat.to(device=x.device, dtype=torch.float32)
                    proj_v = x32 @ v_d
                    if g_info is not None:
                        g_d = g_info["G"].to(device=x.device, dtype=torch.float32)
                        tau_d = torch.tensor(g_info["gate_tau"], device=x.device, dtype=torch.float32)
                        gate_val = torch.clamp(x32 @ g_d - tau_d, min=0.0, max=1.0)
                        proj_v = proj_v * gate_val
                    delta = (proj_v @ u_d.T) * float(self.alpha)
                    return output + delta.to(dtype=output.dtype)

                return _hook

            self.handles.append(mod.register_forward_hook(_make_hook(U, V, gate_info)))

    def set_alpha(self, alpha: float) -> None:
        self.alpha = float(alpha)

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _load_candidates(path: Path, specs: Sequence[TargetSpec], rank: int) -> Dict[Tuple[int, str], Tuple[torch.Tensor, Optional[torch.Tensor]]]:
    out: Dict[Tuple[int, str], Tuple[torch.Tensor, Optional[torch.Tensor]]] = {}
    if path.suffix == ".safetensors":
        hdr, _ = read_safetensors_header(path)
        cache: Dict[Path, Tuple[Dict[str, Any], int]] = {}
        for s in specs:
            uk = next(
                (k for k in (f"layers.{s.layer}.{s.site}.U", f"layers.{s.layer}.{s.site}.u", "U") if k in hdr),
                None,
            )
            if uk is None:
                raise KeyError(f"No candidate tensor found in {path} for {s.layer}/{s.site}")
            U_raw = read_safetensors_tensor(path, uk, header_cache=cache)
            vk = f"layers.{s.layer}.{s.site}.V"
            V_raw = read_safetensors_tensor(path, vk, header_cache=cache) if vk in hdr else None
            out[(s.layer, s.site)] = (U_raw, V_raw)
    else:
        raise ValueError(f"Unsupported candidate file format: {path}")
    return out


# ---------------------------------------------------------------------------
# 4-Slot Fixed-Address Sidecar Bank Manager (`universal-sidecar-bank/v2`)
# ---------------------------------------------------------------------------

BANK_SCHEMA_VERSION = "universal-sidecar-bank/v2"
MAX_BANK_SLOTS = 4
MAX_SLOT_RANK = 2
TOTAL_BANK_RANK = MAX_BANK_SLOTS * MAX_SLOT_RANK  # 8


def _atomic_write_text_advance_mtime(path: Path, text: str) -> None:
    """Atomically write `text` and ensure mtime_ns strictly increases so Zig statFile detects it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    old_ns = path.stat().st_mtime_ns if path.exists() else 0
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    now_ns = max(time.time_ns(), old_ns + 10_000_000)
    os.utime(tmp, ns=(now_ns, now_ns))
    os.replace(tmp, path)


def _empty_slot_dict(slot: int) -> Dict[str, Any]:
    return {
        "slot": int(slot),
        "enabled": False,
        "name": "",
        "alpha": 0.0,
        "rank": 0,
        "dir": "",
        "generation": 0,
        "max_orth_cos": None,
        "max_rel_frob": None,
        "target_count": 0,
        "active_target_count": 0,
        "gate_mode": "linear",
        "steady_fire_rate": None,
        "target_fire_rate": None,
        "dtype": "fp32",
    }


class SidecarBankManager:
    """Manages a 4-slot hot-swappable TensorFold sidecar bank directory (`bank.json`)."""

    def __init__(self, bank_dir: Path | str, arch: str = ""):
        self.bank_dir = Path(bank_dir)
        self.bank_json_path = self.bank_dir / "bank.json"
        self.slots_dir = self.bank_dir / "slots"
        self.captures_dir = self.bank_dir / "captures"
        self.capture_ctl_path = self.bank_dir / "capture_ctl.json"
        self.alpha_compat_path = self.bank_dir / "alpha.txt"
        self.arch = arch

    def ensure_initialized(self) -> Dict[str, Any]:
        self.slots_dir.mkdir(parents=True, exist_ok=True)
        self.captures_dir.mkdir(parents=True, exist_ok=True)
        if self.bank_json_path.exists():
            return self.read()
        data = {
            "schema_version": BANK_SCHEMA_VERSION,
            "arch": self.arch,
            "max_slots": MAX_BANK_SLOTS,
            "max_slot_rank": MAX_SLOT_RANK,
            "updated_ns": time.time_ns(),
            "slots": [_empty_slot_dict(i) for i in range(MAX_BANK_SLOTS)],
        }
        self._write(data)
        return data

    def read(self) -> Dict[str, Any]:
        if not self.bank_json_path.exists():
            return self.ensure_initialized()
        data = json.loads(self.bank_json_path.read_text(encoding="utf-8"))
        if data.get("schema_version") != BANK_SCHEMA_VERSION:
            raise ValueError(f"Unsupported bank schema_version: {data.get('schema_version')!r}")
        slots = data.get("slots")
        if not isinstance(slots, list) or len(slots) != MAX_BANK_SLOTS:
            raise ValueError(f"Expected {MAX_BANK_SLOTS} slots in {self.bank_json_path}")
        return data

    def _write(self, data: Dict[str, Any]) -> None:
        data["updated_ns"] = time.time_ns()
        _atomic_write_text_advance_mtime(self.bank_json_path, json.dumps(data, indent=2) + "\n")
        slot0 = data["slots"][0]
        a0 = float(slot0["alpha"]) if slot0.get("enabled") else 0.0
        _atomic_write_text_advance_mtime(self.alpha_compat_path, f"{a0}\n")

    @staticmethod
    def _check_slot(slot: int) -> int:
        s = int(slot)
        if s < 0 or s >= MAX_BANK_SLOTS:
            raise ValueError(f"slot must be in [0, {MAX_BANK_SLOTS - 1}], got {slot}")
        return s

    def load_slot(
        self,
        slot: int,
        source_dir: Path | str,
        name: str = "",
        alpha: float = 0.0,
        enabled: bool = True,
    ) -> Dict[str, Any]:
        import shutil

        s = self._check_slot(slot)
        src = Path(source_dir)
        manifest_p = src / "sidecar.json"
        if not manifest_p.exists():
            raise FileNotFoundError(f"Missing sidecar.json in {src}")
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        max_rank = int(manifest.get("max_rank", 1))
        if max_rank < 1 or max_rank > MAX_SLOT_RANK:
            raise ValueError(f"Sidecar max_rank={max_rank} exceeds MAX_SLOT_RANK={MAX_SLOT_RANK}")
        st_name = manifest["safetensors_file"]
        src_st = src / st_name
        if not src_st.exists():
            raise FileNotFoundError(f"Missing {st_name} in {src}")

        data = self.read()
        prev_gen = int(data["slots"][s].get("generation", 0))
        next_gen = prev_gen + 1

        dest_dir = self.slots_dir / f"slot_{s}"
        tmp_dir = self.slots_dir / f"slot_{s}.tmp.{next_gen}"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(manifest_p, tmp_dir / "sidecar.json")
        shutil.copy2(src_st, tmp_dir / st_name)
        for extra in ("surgical_receipt.json", "alpha.txt"):
            ep = src / extra
            if ep.exists():
                shutil.copy2(ep, tmp_dir / extra)
        (tmp_dir / "alpha.txt").write_text(f"{float(alpha)}\n", encoding="utf-8")

        if dest_dir.exists():
            old_dir = self.slots_dir / f"slot_{s}.old.{next_gen}"
            if old_dir.exists():
                shutil.rmtree(old_dir)
            os.replace(dest_dir, old_dir)
            os.replace(tmp_dir, dest_dir)
            shutil.rmtree(old_dir, ignore_errors=True)
        else:
            os.replace(tmp_dir, dest_dir)

        rec_path = dest_dir / "surgical_receipt.json"
        rec = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.exists() else {}
        targets = manifest.get("targets", [])
        inferred_gate_mode = manifest.get("gate_mode") or (
            "ramp_hinge" if any(t.get("gate_enabled") for t in targets) else "linear"
        )
        data["slots"][s] = {
            "slot": s,
            "enabled": bool(enabled),
            "name": name or src.name,
            "alpha": float(alpha),
            "rank": max_rank,
            "dir": f"slots/slot_{s}",
            "generation": next_gen,
            "max_orth_cos": rec.get("max_orth_cos"),
            "max_rel_frob": rec.get("max_rel_frob"),
            "target_count": int(len(targets)),
            "active_target_count": int(rec.get("active_target_count", len(targets))),
            "gate_mode": str(rec.get("gate_mode", inferred_gate_mode)),
            "steady_fire_rate": rec.get("steady_fire_rate"),
            "target_fire_rate": rec.get("target_fire_rate"),
            "dtype": str(manifest.get("dtype", "fp32")),
        }
        self._write(data)
        return data

    def set_alpha(self, slot: int, alpha: float) -> Dict[str, Any]:
        s = self._check_slot(slot)
        a = float(alpha)
        if not np.isfinite(a):
            raise ValueError(f"Non-finite alpha: {alpha}")
        data = self.read()
        entry = data["slots"][s]
        entry["alpha"] = a
        if entry.get("dir"):
            entry["enabled"] = True
            alpha_p = self.bank_dir / entry["dir"] / "alpha.txt"
            if alpha_p.parent.exists():
                _atomic_write_text_advance_mtime(alpha_p, f"{a}\n")
        self._write(data)
        return data

    def clear_slot(self, slot: int) -> Dict[str, Any]:
        s = self._check_slot(slot)
        data = self.read()
        prev_gen = int(data["slots"][s].get("generation", 0))
        cleared = _empty_slot_dict(s)
        cleared["generation"] = prev_gen + 1
        data["slots"][s] = cleared
        self._write(data)
        return data

    def write_capture_ctl(self, req_id: str, tail_k: int = 8) -> None:
        self.captures_dir.mkdir(parents=True, exist_ok=True)
        payload = {"req_id": str(req_id), "tail_k": int(tail_k)}
        _atomic_write_text_advance_mtime(self.capture_ctl_path, json.dumps(payload) + "\n")

    def clear_capture_ctl(self) -> None:
        _atomic_write_text_advance_mtime(self.capture_ctl_path, json.dumps({"req_id": "", "tail_k": 0}) + "\n")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Universal Lossless Low-Rank Sidecar Surgeon")
    ap.add_argument("--arch", choices=sorted(TARGET_REGISTRY), required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--candidate", type=Path, required=True, help=".safetensors containing U (and optional V)")
    ap.add_argument("--bank", type=Path, default=None, help="Protected basis bank (.safetensors)")
    ap.add_argument("--out-sidecar", type=Path, required=True, help="Output directory for flat aligned TensorFold sidecar")
    ap.add_argument("--out-peft", type=Path, default=None, help="Optional output directory for HF PEFT LoRA adapter")
    ap.add_argument("--start-layer", type=int, default=None)
    ap.add_argument("--end-layer", type=int, default=None)
    ap.add_argument("--refusal-start-layer", type=int, default=8)
    ap.add_argument("--rank", type=int, default=1)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--max-rel-frob", type=float, default=DEFAULT_FROB_CAP)
    ap.add_argument("--strict-frob", action="store_true")
    ap.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    ap.add_argument("--device", default="cpu", help="Device for dequantization (cpu or cuda)")
    ap.add_argument("--base-model-name", default="")
    args = ap.parse_args(argv)

    idx_path = args.model_dir / "model.safetensors.index.json"
    weight_map = json.loads(idx_path.read_text())["weight_map"]
    specs = get_target_specs(args.arch, args.start_layer, args.end_layer, weight_map=weight_map)
    arch_spec = TARGET_REGISTRY[args.arch]
    protected_by_layer = load_protected_basis(
        args.bank,
        num_layers=arch_spec.num_layers,
        d_out=arch_spec.hidden_size,
        refusal_start_layer=args.refusal_start_layer,
    )
    cands = _load_candidates(args.candidate, specs, rank=args.rank)

    header_cache: Dict[Path, Tuple[Dict[str, Any], int]] = {}
    sidecars: List[LayerSidecar] = []
    for spec in specs:
        W_fp32 = dequantize_weight_fp32(
            args.model_dir,
            spec.weight_key,
            weight_map=weight_map,
            header_cache=header_cache,
            device=args.device,
        ).cpu()
        U_raw, V_raw = cands[(spec.layer, spec.site)]
        sc = build_layer_sidecar(
            spec=spec,
            W_fp32=W_fp32,
            U_raw=U_raw,
            V_raw=V_raw,
            protected=protected_by_layer[spec.layer],
            alpha_cap=max(abs(args.alpha), 1.0),
            max_rel_frob=args.max_rel_frob,
            strict_frob=args.strict_frob,
        )
        sidecars.append(sc)

    manifest = export_flat_sidecar(
        sidecars,
        args.out_sidecar,
        arch=args.arch,
        dtype=args.dtype,
        default_alpha=args.alpha,
    )
    summary: Dict[str, Any] = {"flat_sidecar": {k: v for k, v in manifest.items() if k != "targets"}}
    if args.out_peft is not None:
        summary["peft_adapter"] = export_peft_adapter(
            sidecars,
            args.out_peft,
            dtype=args.dtype,
            alpha=args.alpha,
            base_model_name=args.base_model_name,
        )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

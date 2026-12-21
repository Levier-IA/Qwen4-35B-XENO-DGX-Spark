#!/usr/bin/env python3
"""Upgrade XNT1 shards from mode 1 (v7e) to mode 3 (v7e4) in-place with SHA-256 verification.

Designed for lossless BF16 checkpoints distributed as XNT1 containers (for example
``ichibanm/Qwen4-35B-A3B-XENO``). Each shard is upgraded independently with a single
temporary file (``<shard>.tmp.xnt``, strictly < 4 GB extra disk on 2.1–2.7 GB shards),
re-encoded to ``mode 3`` (``v7e4`` 4-stream range coding with ``mode 2`` raw fallback),
scanned for block modes, decoded and SHA-256 verified across every tensor, and only then
atomically swapped into place with ``os.replace``.

Shards that already contain only ``mode 3`` / ``mode 2`` blocks are skipped automatically.

Usage:
    # Dry-run inspection (no files modified)
    python3 upgrade_xnt_mode3.py --dir ./Qwen4-35B-A3B-XENO --dry-run

    # In-place upgrade using a checkout of bahira/xeno (CPU verification)
    python3 upgrade_xnt_mode3.py --dir ./Qwen4-35B-A3B-XENO --xeno-root /path/to/xeno

    # Faster upgrade with optional Blackwell/CUDA v3 verification library
    python3 upgrade_xnt_mode3.py --dir ./Qwen4-35B-A3B-XENO \
        --xeno-root /path/to/xeno --cuda-lib /path/to/libxeno_xnt_cuda_v3.so
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import mmap
import os
import re
import struct
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

MAGIC = b"XNT1"
_SHARD_NUM_RE = re.compile(r"model-(\d+)-of-(\d+)\.safetensors\.xnt$")
_DTYPES_NP = {
    "bfloat16": np.uint16,
    "float32": np.float32,
    "float16": np.float16,
    "int64": np.int64,
    "int32": np.int32,
    "int16": np.int16,
    "int8": np.int8,
    "uint8": np.uint8,
    "bool": np.bool_,
}
_DTYPE_BYTES = {
    "bfloat16": 2,
    "float32": 4,
    "float16": 2,
    "int64": 8,
    "int32": 4,
    "int16": 2,
    "int8": 1,
    "uint8": 1,
    "bool": 1,
}


# ---------------------------------------------------------------------------
# Optional CUDA v3 helper (libxeno_xnt_cuda_v3.so)
# ---------------------------------------------------------------------------

class _XenoXntShardStats(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("n_tensors", ctypes.c_uint32),
        ("n_bf16_tensors", ctypes.c_uint32),
        ("n_launches", ctypes.c_uint32),
        ("n_blocks", ctypes.c_uint64),
        ("raw_bytes", ctypes.c_uint64),
        ("comp_bytes", ctypes.c_uint64),
        ("parse_ms", ctypes.c_double),
        ("h2d_ms", ctypes.c_double),
        ("kernel_ms", ctypes.c_double),
        ("d2h_ms", ctypes.c_double),
        ("total_ms", ctypes.c_double),
        ("used_zero_copy", ctypes.c_int32),
    ]


_TENSOR_CB = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.POINTER(ctypes.c_int64),
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_char_p,
)


def _load_cuda_v3(lib_path: Optional[Path]):
    if lib_path is None:
        return None
    if not lib_path.is_file():
        raise FileNotFoundError(f"CUDA v3 library not found: {lib_path}")
    lib = ctypes.CDLL(str(lib_path))
    lib.xeno_xnt_stream_shard_file.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        _TENSOR_CB,
        ctypes.c_void_p,
        ctypes.POINTER(_XenoXntShardStats),
    ]
    lib.xeno_xnt_stream_shard_file.restype = ctypes.c_int
    lib.xeno_xnt_scan_modes.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.xeno_xnt_scan_modes.restype = ctypes.c_int
    lib.xeno_xnt_cuda_v3_cleanup.argtypes = []
    return lib


# ---------------------------------------------------------------------------
# xeno_py codec loader
# ---------------------------------------------------------------------------

def _load_v7_codec(xeno_root: Optional[Path]):
    if xeno_root is not None:
        root = xeno_root.resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"--xeno-root does not exist: {root}")
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))

    candidates = [
        "xeno_py.v7",
        "xeno_py.xeno_py.v7",
    ]
    errors = []
    for mod_name in candidates:
        try:
            mod = __import__(mod_name, fromlist=["compress_bf16", "decompress_bf16"])
            if hasattr(mod, "decompress_bf16"):
                return mod
        except Exception as exc:
            errors.append(f"{mod_name}: {type(exc).__name__}: {exc}")
    raise ImportError(
        "Could not import xeno_py v7 codec. Pass --xeno-root /path/to/xeno (or set XENO_ROOT). "
        f"Tried: {'; '.join(errors)}"
    )


def _compress_mode3(v7_mod, arr_u16: np.ndarray) -> Tuple[bytes, bytes]:
    if hasattr(v7_mod, "compress_bf16_v7e4"):
        return v7_mod.compress_bf16_v7e4(arr_u16)
    prev = os.environ.get("XENO_PREFER_V7E4")
    os.environ["XENO_PREFER_V7E4"] = "1"
    try:
        return v7_mod.compress_bf16(arr_u16)
    finally:
        if prev is None:
            os.environ.pop("XENO_PREFER_V7E4", None)
        else:
            os.environ["XENO_PREFER_V7E4"] = prev


def _decompress_bf16(v7_mod, payload_mv: memoryview, off_mv: memoryview, n_elems: int) -> np.ndarray:
    try:
        if hasattr(v7_mod, "decompress_bf16_into"):
            blk = int(getattr(v7_mod, "BLK", 16384))
            padded = ((n_elems + blk - 1) // blk) * blk if n_elems else 0
            out = np.empty(padded, dtype=np.uint16)
            v7_mod.decompress_bf16_into(payload_mv, off_mv, padded, out)
            return out[:n_elems] if padded != n_elems else out
        return np.asarray(v7_mod.decompress_bf16(bytes(payload_mv), bytes(off_mv), n_elems), dtype=np.uint16)
    finally:
        payload_mv.release()
        off_mv.release()


# ---------------------------------------------------------------------------
# Pure-Python XNT1 reader & mode scanner
# ---------------------------------------------------------------------------

def _read_xnt_header(fp) -> Tuple[dict, int, int]:
    fp.seek(0)
    magic = fp.read(4)
    if magic != MAGIC:
        raise ValueError(f"Invalid XNT1 magic: {magic!r}")
    raw_len = fp.read(4)
    if len(raw_len) != 4:
        raise ValueError("Truncated XNT1 header length")
    (hlen,) = struct.unpack("<I", raw_len)
    hdr_bytes = fp.read(hlen)
    if len(hdr_bytes) != hlen:
        raise ValueError("Truncated XNT1 JSON header")
    hdr = json.loads(hdr_bytes.decode("utf-8"))
    return hdr, hlen, 8 + hlen


def scan_modes_py(path: Path) -> Tuple[Dict[str, int], int, int]:
    hist = {"0_v7": 0, "1_v7e": 0, "2_raw": 0, "3_v7e4": 0, "other": 0}
    with open(path, "rb") as fp:
        hdr, _hlen, body_off = _read_xnt_header(fp)
        entries = hdr.get("entries", [])
        n_bf16 = 0
        with mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            for e in entries:
                if e.get("method") != "bf16":
                    continue
                n_bf16 += 1
                pay_start = body_off + int(e["offset"])
                off_start = pay_start + int(e["payload_len"])
                off_len = int(e["off_len"])
                nb = off_len // 8
                if nb == 0:
                    continue
                offsets = np.frombuffer(mm, dtype="<u8", count=nb, offset=off_start).copy()
                for boff in offsets:
                    m = mm[pay_start + int(boff)]
                    if m == 0:
                        hist["0_v7"] += 1
                    elif m == 1:
                        hist["1_v7e"] += 1
                    elif m == 2:
                        hist["2_raw"] += 1
                    elif m == 3:
                        hist["3_v7e4"] += 1
                    else:
                        hist["other"] += 1
    return hist, len(entries), n_bf16


def scan_modes(path: Path, cuda_lib=None) -> Tuple[Dict[str, int], int, int]:
    if cuda_lib is not None:
        hist = (ctypes.c_uint64 * 5)()
        n_t = ctypes.c_uint64(0)
        n_b = ctypes.c_uint64(0)
        rc = cuda_lib.xeno_xnt_scan_modes(str(path).encode("utf-8"), hist, ctypes.byref(n_t), ctypes.byref(n_b))
        if rc != 0:
            raise RuntimeError(f"xeno_xnt_scan_modes failed rc={rc} on {path}")
        return (
            {
                "0_v7": int(hist[0]),
                "1_v7e": int(hist[1]),
                "2_raw": int(hist[2]),
                "3_v7e4": int(hist[3]),
                "other": int(hist[4]),
            },
            int(n_t.value),
            int(n_b.value),
        )
    return scan_modes_py(path)


def _is_pure_mode3(hist: Dict[str, int]) -> bool:
    return hist["0_v7"] == 0 and hist["1_v7e"] == 0 and hist["other"] == 0


# ---------------------------------------------------------------------------
# Verification helpers
# ---------------------------------------------------------------------------

def verify_shard_gpu(cuda_lib, xnt_path: Path, expected_hashes: Dict[str, str]) -> Tuple[int, float]:
    mismatches = 0
    seen = 0

    def cb(_ctx, name, _dtype, _shape, _ndim, data_ptr, nbytes, sha_hex):
        nonlocal mismatches, seen
        nm = name.decode("utf-8")
        exp = expected_hashes.get(nm)
        if exp is None:
            mismatches += 1
            print(f"  [GPU VERIFY] unexpected tensor {nm}", flush=True)
            return 1
        buf = (ctypes.c_char * nbytes).from_address(data_ptr)
        got = hashlib.sha256(buf).hexdigest()
        hdr_sha = sha_hex.decode("utf-8")
        if got != exp or hdr_sha != exp:
            mismatches += 1
            print(f"  [GPU VERIFY] SHA-256 MISMATCH {nm}: got={got[:12]} hdr={hdr_sha[:12]} exp={exp[:12]}", flush=True)
        seen += 1
        return 0

    st = _XenoXntShardStats()
    rc = cuda_lib.xeno_xnt_stream_shard_file(
        str(xnt_path).encode("utf-8"), 0, _TENSOR_CB(cb), None, ctypes.byref(st)
    )
    if rc != 0:
        raise RuntimeError(f"GPU verify failed rc={rc} on {xnt_path}")
    if mismatches != 0 or seen != len(expected_hashes):
        raise RuntimeError(f"GPU verify failed: mismatches={mismatches} seen={seen}/{len(expected_hashes)}")
    return mismatches, st.kernel_ms


def verify_shard_cpu(v7_mod, xnt_path: Path, expected_hashes: Dict[str, str]) -> int:
    mismatches = 0
    seen = 0
    with open(xnt_path, "rb") as fp:
        hdr, _hlen, body_off = _read_xnt_header(fp)
        entries = hdr.get("entries", [])
        with mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            mv = memoryview(mm)
            try:
                for e in entries:
                    nm = e["name"]
                    exp = expected_hashes.get(nm)
                    if exp is None:
                        mismatches += 1
                        print(f"  [CPU VERIFY] unexpected tensor {nm}", flush=True)
                        continue
                    lo = body_off + int(e["offset"])
                    if e["method"] == "bf16":
                        plen = int(e["payload_len"])
                        olen = int(e["off_len"])
                        arr = _decompress_bf16(v7_mod, mv[lo : lo + plen], mv[lo + plen : lo + plen + olen], int(e["n"]))
                        got = hashlib.sha256(arr.view(np.uint8)).hexdigest()
                    else:
                        dlen = int(e["data_len"])
                        got = hashlib.sha256(mv[lo : lo + dlen]).hexdigest()
                    if got != exp or e.get("sha256") != exp:
                        mismatches += 1
                        print(f"  [CPU VERIFY] SHA-256 MISMATCH {nm}: got={got[:12]} exp={exp[:12]}", flush=True)
                    seen += 1
            finally:
                mv.release()
    if mismatches != 0 or seen != len(expected_hashes):
        raise RuntimeError(f"CPU verify failed: mismatches={mismatches} seen={seen}/{len(expected_hashes)}")
    return mismatches


# ---------------------------------------------------------------------------
# Shard upgrade
# ---------------------------------------------------------------------------

def _finalize_compact_header(body_tmp: Path, out_tmp: Path, hdr_bytes: bytes) -> None:
    """Build a zero-padding XNT1 file from a body temp file (fallback if header > reserve)."""
    with open(out_tmp, "wb") as dst, open(body_tmp, "rb") as src:
        dst.write(MAGIC)
        dst.write(struct.pack("<I", len(hdr_bytes)))
        dst.write(hdr_bytes)
        while True:
            chunk = src.read(16 * 1024 * 1024)
            if not chunk:
                break
            dst.write(chunk)


def upgrade_shard(
    shard_path: Path,
    v7_mod,
    cuda_lib=None,
    *,
    compact_header: bool = False,
    verify_source: bool = True,
) -> Dict[str, object]:
    orig_size = shard_path.stat().st_size
    hist_before, n_t, n_b = scan_modes(shard_path, cuda_lib)
    if _is_pure_mode3(hist_before):
        print(
            f"[SKIP] {shard_path.name}: already pure mode3/raw "
            f"({orig_size / 1e9:.4f} GB, m3={hist_before['3_v7e4']}, m2={hist_before['2_raw']})",
            flush=True,
        )
        return {"shard": shard_path.name, "skipped": True, "before": hist_before, "after": hist_before, "bytes": orig_size}

    tmp_path = shard_path.with_name(shard_path.name + ".tmp.xnt")
    body_tmp = shard_path.with_name(shard_path.name + ".tmp.body")
    # Clean any stale temp files from a previously aborted run.
    for stale in (tmp_path, body_tmp):
        if stale.exists():
            stale.unlink()

    t0 = time.perf_counter()
    new_entries: List[dict] = []
    expected_hashes: Dict[str, str] = {}
    raw_total_bytes = 0
    fallback_compact = False

    try:
        with open(shard_path, "rb") as src_fp:
            src_hdr, src_hlen, src_body_off = _read_xnt_header(src_fp)
            src_entries = src_hdr.get("entries", [])
            shard_label = src_hdr.get("shard") or shard_path.name.removesuffix(".xnt")
            # Reserve header space so we write strictly ONE temp file (< 2.7 GB << 4 GB).
            # Trailing ASCII spaces inside header_len are valid RFC 8259 JSON whitespace.
            hdr_reserve = 0 if compact_header else max(65536, ((src_hlen * 2 + 4095) // 4096) * 4096)
            write_target = body_tmp if compact_header else tmp_path
            base_off = 0 if compact_header else (8 + hdr_reserve)

            with mmap.mmap(src_fp.fileno(), 0, access=mmap.ACCESS_READ) as mm, open(write_target, "wb") as dst_fp:
                mv = memoryview(mm)
                try:
                    if not compact_header:
                        dst_fp.write(b"\x00" * base_off)
                    body_pos = 0

                    for e in src_entries:
                        name = e["name"]
                        dtype = e["dtype"]
                        shape = [int(d) for d in e["shape"]]
                        exp_sha = e["sha256"]
                        expected_hashes[name] = exp_sha
                        lo = src_body_off + int(e["offset"])

                        if e["method"] == "bf16":
                            n_elems = int(e["n"])
                            plen = int(e["payload_len"])
                            olen = int(e["off_len"])
                            arr_u16 = _decompress_bf16(v7_mod, mv[lo : lo + plen], mv[lo + plen : lo + plen + olen], n_elems)
                            raw_mv = memoryview(arr_u16.view(np.uint8))
                            try:
                                raw_len = len(raw_mv)
                                raw_total_bytes += raw_len
                                if verify_source:
                                    src_sha = hashlib.sha256(raw_mv).hexdigest()
                                    if src_sha != exp_sha:
                                        raise RuntimeError(
                                            f"Source SHA-256 mismatch on {shard_path.name}:{name} "
                                            f"(got {src_sha[:12]}, exp {exp_sha[:12]})"
                                        )

                                payload, off = _compress_mode3(v7_mod, arr_u16)
                                stored_len = len(payload) + len(off)
                                if stored_len < raw_len:
                                    dst_fp.write(payload)
                                    dst_fp.write(off)
                                    new_entries.append({
                                        "name": name,
                                        "dtype": dtype,
                                        "shape": shape,
                                        "raw_len": raw_len,
                                        "sha256": exp_sha,
                                        "method": "bf16",
                                        "n": n_elems,
                                        "payload_len": len(payload),
                                        "off_len": len(off),
                                        "offset": body_pos,
                                        "stored_len": stored_len,
                                    })
                                    body_pos += stored_len
                                else:
                                    dst_fp.write(raw_mv)
                                    new_entries.append({
                                        "name": name,
                                        "dtype": dtype,
                                        "shape": shape,
                                        "raw_len": raw_len,
                                        "sha256": exp_sha,
                                        "method": "raw",
                                        "data_len": raw_len,
                                        "offset": body_pos,
                                        "stored_len": raw_len,
                                    })
                                    body_pos += raw_len
                            finally:
                                raw_mv.release()
                        else:
                            dlen = int(e["data_len"])
                            raw_total_bytes += dlen
                            raw_mv = mv[lo : lo + dlen]
                            try:
                                if verify_source:
                                    src_sha = hashlib.sha256(raw_mv).hexdigest()
                                    if src_sha != exp_sha:
                                        raise RuntimeError(
                                            f"Source SHA-256 mismatch on {shard_path.name}:{name} "
                                            f"(got {src_sha[:12]}, exp {exp_sha[:12]})"
                                        )
                                dst_fp.write(raw_mv)
                                new_entries.append({
                                    "name": name,
                                    "dtype": dtype,
                                    "shape": shape,
                                    "raw_len": int(e.get("raw_len", dlen)),
                                    "sha256": exp_sha,
                                    "method": "raw",
                                    "data_len": dlen,
                                    "offset": body_pos,
                                    "stored_len": dlen,
                                })
                                body_pos += dlen
                            finally:
                                raw_mv.release()
                finally:
                    mv.release()

                dst_fp.flush()
                os.fsync(dst_fp.fileno())

        new_hdr = {k: v for k, v in src_hdr.items() if k != "entries"}
        new_hdr["format"] = "XNT1"
        new_hdr["shard"] = shard_label
        new_hdr["entries"] = new_entries
        hdr_bytes = json.dumps(new_hdr, separators=(",", ":")).encode("utf-8")

        if compact_header:
            _finalize_compact_header(body_tmp, tmp_path, hdr_bytes)
            body_tmp.unlink()
        elif len(hdr_bytes) <= hdr_reserve:
            pad = hdr_reserve - len(hdr_bytes)
            with open(tmp_path, "r+b") as dst_fp:
                dst_fp.seek(0)
                dst_fp.write(MAGIC)
                dst_fp.write(struct.pack("<I", hdr_reserve))
                dst_fp.write(hdr_bytes)
                if pad:
                    dst_fp.write(b" " * pad)
                dst_fp.flush()
                os.fsync(dst_fp.fileno())
        else:
            # Extremely unlikely fallback if header grew > 2x original.
            fallback_compact = True
            body_only = tmp_path.with_name(shard_path.name + ".tmp.body2")
            with open(tmp_path, "rb") as src_f, open(body_only, "wb") as dst_f:
                src_f.seek(base_off)
                while True:
                    chunk = src_f.read(16 * 1024 * 1024)
                    if not chunk:
                        break
                    dst_f.write(chunk)
            _finalize_compact_header(body_only, tmp_path, hdr_bytes)
            body_only.unlink()

        repack_s = time.perf_counter() - t0

        # Verify output mode histogram & bit-exact SHA-256 of EVERY tensor before swap
        hist_after, n_t_after, n_b_after = scan_modes(tmp_path, cuda_lib)
        if not _is_pure_mode3(hist_after):
            raise RuntimeError(f"Output shard contains non-mode3/raw blocks: {hist_after}")
        if n_t_after != n_t or n_b_after != n_b:
            raise RuntimeError(f"Tensor count mismatch: before=({n_t},{n_b}) after=({n_t_after},{n_b_after})")

        t1 = time.perf_counter()
        if cuda_lib is not None:
            mismatches, k_ms = verify_shard_gpu(cuda_lib, tmp_path, expected_hashes)
            verifier = f"gpu_v3 ({k_ms:.1f}ms kernel)"
        else:
            mismatches = verify_shard_cpu(v7_mod, tmp_path, expected_hashes)
            verifier = "cpu"
        ver_s = time.perf_counter() - t1

        tmp_size = tmp_path.stat().st_size
        os.replace(tmp_path, shard_path)
        diff_mb = (tmp_size - orig_size) / 1e6
        print(
            f"[DONE] {shard_path.name}: {orig_size / 1e9:.4f} -> {tmp_size / 1e9:.4f} GB ({diff_mb:+.2f} MB) "
            f"| repack={repack_s:.1f}s ({raw_total_bytes / 1e9 / max(repack_s, 1e-6):.2f} GB/s) "
            f"| verify={ver_s:.2f}s [{verifier}] (0/{len(expected_hashes)} mismatches) "
            f"| m3={hist_after['3_v7e4']} m2={hist_after['2_raw']} compact_fb={fallback_compact}",
            flush=True,
        )
        return {
            "shard": shard_path.name,
            "skipped": False,
            "before": hist_before,
            "after": hist_after,
            "orig_bytes": orig_size,
            "new_bytes": tmp_size,
            "mismatches": mismatches,
            "n_tensors": len(expected_hashes),
            "repack_s": round(repack_s, 3),
            "verify_s": round(ver_s, 3),
        }
    except Exception:
        for stale in (tmp_path, body_tmp):
            if stale.exists():
                try:
                    stale.unlink()
                except OSError:
                    pass
        raise


def _parse_shard_filter(spec: Optional[str]) -> Optional[set[int]]:
    if not spec:
        return None
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            for i in range(int(a), int(b) + 1):
                out.add(i)
        else:
            out.add(int(part))
    return out


def _select_shards(model_dir: Path, shard_filter: Optional[set[int]]) -> List[Path]:
    shards = sorted(p for p in model_dir.iterdir() if p.is_file() and p.name.endswith(".safetensors.xnt"))
    if shard_filter is None:
        return shards
    selected = []
    for p in shards:
        m = _SHARD_NUM_RE.search(p.name)
        if m and int(m.group(1)) in shard_filter:
            selected.append(p)
    return selected


def main() -> int:
    ap = argparse.ArgumentParser(description="Upgrade XNT1 shards from mode 1 (v7e) to mode 3 (v7e4) in-place.")
    ap.add_argument("--dir", type=Path, required=True, help="Directory containing *.safetensors.xnt shards.")
    ap.add_argument(
        "--xeno-root",
        type=Path,
        default=Path(os.environ["XENO_ROOT"]) if os.environ.get("XENO_ROOT") else None,
        help="Path to bahira/xeno checkout (or set XENO_ROOT). Optional if xeno_py is installed.",
    )
    ap.add_argument(
        "--cuda-lib",
        type=Path,
        default=Path(os.environ["XENO_CUDA_V3_LIB"]) if os.environ.get("XENO_CUDA_V3_LIB") else None,
        help="Optional path to libxeno_xnt_cuda_v3.so for GPU mode scan & SHA-256 verification.",
    )
    ap.add_argument("--shards", type=str, default=None, help="Optional shard filter, e.g. '33', '2,33', or '1-33'.")
    ap.add_argument("--dry-run", action="store_true", help="Inspect block mode histograms without modifying files.")
    ap.add_argument(
        "--compact-header",
        action="store_true",
        help="Write a compact unpadded header via a .body side file (uses up to 2x shard temp space).",
    )
    ap.add_argument(
        "--no-verify-source",
        action="store_true",
        help="Skip hashing decoded source tensors before re-encode (output is always SHA-256 verified).",
    )
    args = ap.parse_args()

    model_dir = args.dir.resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Directory not found: {model_dir}")

    shard_filter = _parse_shard_filter(args.shards)
    shards = _select_shards(model_dir, shard_filter)
    if not shards:
        raise FileNotFoundError(f"No matching *.safetensors.xnt shards found in {model_dir}")

    cuda_lib = _load_cuda_v3(args.cuda_lib)
    if args.dry_run:
        total = {"0_v7": 0, "1_v7e": 0, "2_raw": 0, "3_v7e4": 0, "other": 0}
        need = 0
        for p in shards:
            h, n_t, n_b = scan_modes(p, cuda_lib)
            for k in total:
                total[k] += h[k]
            status = "OK(mode3)" if _is_pure_mode3(h) else "UPGRADE"
            if status == "UPGRADE":
                need += 1
            print(f"[{status:9s}] {p.name}: {p.stat().st_size / 1e9:.4f} GB | t={n_t} bf16={n_b} | {h}", flush=True)
        print(f"Summary: {len(shards)} shards, {need} need upgrade | total blocks={total}", flush=True)
        if cuda_lib is not None:
            cuda_lib.xeno_xnt_cuda_v3_cleanup()
        return 0

    v7_mod = _load_v7_codec(args.xeno_root)
    t_all = time.perf_counter()
    upgraded = 0
    skipped = 0
    total_mismatches = 0
    try:
        for p in shards:
            res = upgrade_shard(
                p,
                v7_mod,
                cuda_lib,
                compact_header=args.compact_header,
                verify_source=not args.no_verify_source,
            )
            if res["skipped"]:
                skipped += 1
            else:
                upgraded += 1
                total_mismatches += int(res["mismatches"])
    finally:
        if cuda_lib is not None:
            cuda_lib.xeno_xnt_cuda_v3_cleanup()

    elapsed = time.perf_counter() - t_all
    print(
        f"FINISHED in {elapsed:.1f}s | upgraded={upgraded} skipped={skipped} mismatches={total_mismatches}",
        flush=True,
    )
    return 0 if total_mismatches == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

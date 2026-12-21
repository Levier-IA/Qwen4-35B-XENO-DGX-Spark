"""Unit tests for Phase 2: 4-slot SidecarBankManager, TFCAP01 capture parser/merger, and ridge SVD solver."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import selfwrite_surgeon as sw
import universal_sidecar as us


def _write_fake_sidecar(dir_path: Path, arch: str = "qwen4_moe", d_out: int = 32, d_in: int = 64, rank: int = 2):
    sp = us.TargetSpec(layer=8, site="attn_out", weight_key="k", expected_shape=(d_out, d_in))
    W = torch.randn(d_out, d_in, dtype=torch.float32) * 0.1
    U = torch.randn(d_out, rank, dtype=torch.float32)
    sc = us.build_layer_sidecar(sp, W, U, max_rel_frob=0.03)
    us.export_flat_sidecar([sc], dir_path, arch=arch, dtype="fp32", default_alpha=1.0)
    (dir_path / "surgical_receipt.json").write_text(
        json.dumps({"max_orth_cos": 1e-16, "max_rel_frob": 0.03})
    )


def _pack_tfcap(rank: int, world: int, tail_k: int, records: list[tuple[int, int, int, np.ndarray, np.ndarray]]) -> bytes:
    buf = bytearray()
    buf.extend(sw.TFCAP_MAGIC)
    buf.extend(struct.pack("<4I", rank, world, len(records), tail_k))
    for layer, site_id, rows_pooled, x, y in records:
        x32 = np.asarray(x, dtype="<f4")
        y32 = np.asarray(y, dtype="<f4")
        buf.extend(struct.pack("<5I", layer, site_id, rows_pooled, x32.size, y32.size))
        buf.extend(x32.tobytes())
        buf.extend(y32.tobytes())
    return bytes(buf)


def test_sidecar_bank_manager_4_slots(tmp_path: Path):
    src = tmp_path / "skill_a"
    _write_fake_sidecar(src, rank=2)
    mgr = us.SidecarBankManager(tmp_path / "bank", arch="qwen4_moe")
    d0 = mgr.ensure_initialized()
    assert d0["schema_version"] == us.BANK_SCHEMA_VERSION
    assert len(d0["slots"]) == 4

    d1 = mgr.load_slot(0, src, name="base_r2", alpha=0.5)
    assert d1["slots"][0]["enabled"] is True
    assert d1["slots"][0]["rank"] == 2
    assert d1["slots"][0]["alpha"] == pytest.approx(0.5)
    assert d1["slots"][0]["generation"] == 1
    assert (tmp_path / "bank/alpha.txt").read_text().strip() == "0.5"

    d2 = mgr.set_alpha(0, 1.0)
    assert d2["slots"][0]["alpha"] == pytest.approx(1.0)
    assert (tmp_path / "bank/alpha.txt").read_text().strip() == "1.0"

    d3 = mgr.clear_slot(0)
    assert d3["slots"][0]["enabled"] is False
    assert d3["slots"][0]["generation"] == 2
    assert (tmp_path / "bank/alpha.txt").read_text().strip() == "0.0"

    with pytest.raises(ValueError):
        mgr.set_alpha(4, 1.0)


def test_tfcap01_roundtrip_and_tp2_merge(tmp_path: Path):
    rng = np.random.default_rng(7)
    x0 = rng.standard_normal(16).astype(np.float32)
    x1 = rng.standard_normal(16).astype(np.float32)
    y0 = rng.standard_normal(8).astype(np.float32)
    y1 = rng.standard_normal(8).astype(np.float32)
    p0 = tmp_path / "r0.bin"
    p1 = tmp_path / "r1.bin"
    p0.write_bytes(_pack_tfcap(0, 2, 4, [(14, 0, 4, x0, y0)]))
    p1.write_bytes(_pack_tfcap(1, 2, 4, [(14, 0, 4, x1, y1)]))

    c0 = sw.read_tfcap_file(p0)
    c1 = sw.read_tfcap_file(p1)
    merged = sw.merge_tp_captures([c1, c0])  # deliberately reversed order
    entry = merged[(14, "attn_out")]
    np.testing.assert_allclose(entry["x_mean"], np.concatenate([x0, x1]), atol=1e-6)
    np.testing.assert_allclose(entry["y_mean"], y0 + y1, atol=1e-6)


def test_context_keyed_ridge_selfwrite_selective_and_orth():
    torch.manual_seed(123)
    d_out, d_in, N = 64, 96, 16
    W = torch.randn(d_out, d_in, dtype=torch.float32) * 0.2
    sp = us.TargetSpec(layer=10, site="attn_out", weight_key="k", expected_shape=(d_out, d_in))

    # Protected subspace of dim 3
    Q_prot, _ = torch.linalg.qr(torch.randn(d_out, 3, dtype=torch.float64), mode="reduced")

    # Target repair key direction & desired output shift (including component inside Q_prot that MUST be removed!)
    k_dir = torch.randn(d_in, dtype=torch.float64)
    k_dir /= torch.linalg.vector_norm(k_dir)
    u_want = torch.randn(d_out, dtype=torch.float64)
    u_want /= torch.linalg.vector_norm(u_want)
    u_leak = u_want + 0.8 * Q_prot[:, 0]

    X_neg = 2.0 * torch.randn(N, 1, dtype=torch.float64).abs() * k_dir[None, :] + 0.05 * torch.randn(N, d_in, dtype=torch.float64)
    X_pos = X_neg + 0.02 * torch.randn(N, d_in, dtype=torch.float64)
    Y_neg = torch.randn(N, d_out, dtype=torch.float64) * 0.02
    scales = (X_neg @ k_dir)[:, None]
    Y_pos = Y_neg + 0.05 * scales * u_leak[None, :]

    sc, rec = sw.solve_context_keyed_selfwrite(
        spec=sp,
        W_fp32=W,
        X_pos=X_pos.numpy(),
        Y_pos=Y_pos.numpy(),
        X_neg=X_neg.numpy(),
        Y_neg=Y_neg.numpy(),
        protected=Q_prot,
        rank=2,
        mode="repair",
        ridge_lambda=1e-2,
        max_rel_frob=0.05,
    )
    assert rec["solver"] == "ridge_svd"
    assert rec["gated_active"] is True
    assert rec["orth_max_cos"] < 1e-12
    assert rec["rel_frob"] <= 0.05 + 1e-9

    # Verify update fires strongly on target key k_dir and nearly zero on orthogonal input
    delta = sc.U.to(torch.float64) @ sc.V.to(torch.float64).T
    out_target = delta @ k_dir
    k_orth = torch.randn(d_in, dtype=torch.float64)
    k_orth = k_orth - torch.dot(k_orth, k_dir) * k_dir
    k_orth /= torch.linalg.vector_norm(k_orth)
    out_orth = delta @ k_orth
    assert float(torch.linalg.vector_norm(out_target)) > 5.0 * float(torch.linalg.vector_norm(out_orth))
    # Verify zero leakage into Q_prot
    assert float(torch.max(torch.abs(Q_prot.T @ out_target))) < 1e-6


def test_context_keyed_ridge_gates_off_noisy_layer():
    torch.manual_seed(999)
    d_out, d_in, N = 64, 96, 12
    W = torch.randn(d_out, d_in, dtype=torch.float32) * 0.2
    sp = us.TargetSpec(layer=12, site="shared_down", weight_key="k", expected_shape=(d_out, d_in))
    Q_prot, _ = torch.linalg.qr(torch.randn(d_out, 2, dtype=torch.float64), mode="reduced")
    # Pure isotropic random noise -> split-half cos near 0
    X_pos = np.random.default_rng(1).standard_normal((N, d_in))
    X_neg = np.random.default_rng(2).standard_normal((N, d_in))
    Y_pos = np.random.default_rng(3).standard_normal((N, d_out))
    Y_neg = np.random.default_rng(4).standard_normal((N, d_out))
    sc, rec = sw.solve_context_keyed_selfwrite(
        spec=sp,
        W_fp32=W,
        X_pos=X_pos,
        Y_pos=Y_pos,
        X_neg=X_neg,
        Y_neg=Y_neg,
        protected=Q_prot,
        rank=2,
        min_split_half_cos=0.35,
        min_perm_snr=2.0,
    )
    assert rec["gated_active"] is False
    assert rec["solver"] == "gated_off"
    assert float(torch.linalg.matrix_norm(sc.V, ord="fro")) == 0.0
    assert rec["orth_max_cos"] < 1e-12

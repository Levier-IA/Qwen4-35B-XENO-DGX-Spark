"""Verification suite for universal_sidecar.py (Milestone 1 Criterion 1)."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import universal_sidecar as us

def _synthetic_qwen4_weight_map() -> dict[str, str]:
    """Build synthetic Qwen4 35B-A3B layout (30 GDN + 10 QSA + 40 shared)."""
    wm: dict[str, str] = {}
    for L in range(40):
        pfx = f"model.language_model.layers.{L}"
        if L % 4 == 3:
            wm[f"{pfx}.self_attn.o_proj.weight"] = "model.safetensors"
        else:
            wm[f"{pfx}.linear_attn.out_proj.weight"] = "model.safetensors"
        wm[f"{pfx}.mlp.shared_expert.down_proj.weight"] = "model.safetensors"
    return wm


def _synthetic_deepseek_weight_map() -> dict[str, str]:
    """Build synthetic DeepSeek V4.1 layout (layers 0..39)."""
    wm: dict[str, str] = {}
    for L in range(40):
        pfx = f"layers.{L}"
        wm[f"{pfx}.attn.wo_b.weight"] = "model.safetensors"
        wm[f"{pfx}.ffn.shared_experts.w2.weight"] = "model.safetensors"
    return wm


# ---------------------------------------------------------------------------
# Helpers for realistic quantized synthetic matrices
# ---------------------------------------------------------------------------


def _quantize_fp8_block128(w_fp32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    M, K = w_fp32.shape
    bm, bk = 128, 128
    wb = w_fp32.view(M // bm, bm, K // bk, bk)
    amax = wb.abs().amax(dim=(1, 3)).clamp(min=1e-12)
    scale_inv = (amax / 448.0).to(torch.float32)
    s_exp = scale_inv.repeat_interleave(bm, dim=0).repeat_interleave(bk, dim=1)
    q = (w_fp32 / s_exp).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, scale_inv


def _quantize_fp8_block32_ue8m0(w_fp32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    M, K = w_fp32.shape
    bm, bk = 32, 32
    wb = w_fp32.view(M // bm, bm, K // bk, bk)
    amax = wb.abs().amax(dim=(1, 3)).clamp(min=1e-12)
    raw_scale = amax / 448.0
    exp = torch.ceil(torch.log2(raw_scale)).to(torch.int32).clamp(-127, 127)
    scale_u8 = (exp + 127).to(torch.uint8)
    s_f32 = torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp)
    s_exp = s_f32.repeat_interleave(bm, dim=0).repeat_interleave(bk, dim=1)
    q = (w_fp32 / s_exp).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, scale_u8


def _encode_e2m1_pair(lo_val: torch.Tensor, hi_val: torch.Tensor) -> torch.Tensor:
    mags = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)

    def _enc(v: torch.Tensor) -> torch.Tensor:
        sign = (v < 0).to(torch.uint8) << 3
        av = v.abs().unsqueeze(-1)
        idx = torch.argmin((av - mags).abs(), dim=-1).to(torch.uint8)
        return sign | idx

    return _enc(lo_val) | (_enc(hi_val) << 4)


def _quantize_mxfp4(w_fp32: torch.Tensor, gs: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    M, K = w_fp32.shape
    wg = w_fp32.view(M, K // gs, gs)
    amax = wg.abs().amax(dim=-1).clamp(min=1e-12)
    exp = torch.ceil(torch.log2(amax / 6.0)).to(torch.int32).clamp(-127, 127)
    scale_u8 = (exp + 127).to(torch.uint8)
    s_f32 = torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp)
    wn = (wg / s_f32.unsqueeze(-1)).view(M, K)
    packed = _encode_e2m1_pair(wn[:, 0::2], wn[:, 1::2])
    return packed, scale_u8


def _quantize_nvfp4(w_fp32: torch.Tensor, gs: int = 16) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    M, K = w_fp32.shape
    wg = w_fp32.view(M, K // gs, gs)
    amax_g = wg.abs().amax(dim=-1).clamp(min=1e-12)
    global_amax = amax_g.max().clamp(min=1e-12)
    scale_2 = (global_amax / (448.0 * 6.0)).to(torch.float32)
    s_fp8 = (amax_g / (6.0 * scale_2)).clamp(min=1e-6, max=448.0).to(torch.float8_e4m3fn)
    s_eff = s_fp8.to(torch.float32) * scale_2
    wn = (wg / s_eff.unsqueeze(-1)).view(M, K)
    packed = _encode_e2m1_pair(wn[:, 0::2], wn[:, 1::2])
    return packed, s_fp8, scale_2


def _assert_aligned_safetensors(path: Path, align: int = 256) -> None:
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    base = 8 + hdr_len
    assert base % align == 0, f"Base offset {base} not aligned to {align}"
    for k, info in hdr.items():
        if k == "__metadata__":
            continue
        s0, s1 = info["data_offsets"]
        assert (base + s0) % align == 0, f"Tensor {k} start {base + s0} not aligned to {align}"
        assert s1 >= s0


# ---------------------------------------------------------------------------
# 1. Registry & Real Index Resolution + Freeze Guard
# ---------------------------------------------------------------------------


def test_synthetic_indexes_resolve_all_target_keys():
    cf_wm = _synthetic_qwen4_weight_map()
    cf_targets = us.get_target_specs("qwen4_moe", start_layer=8, end_layer=39, weight_map=cf_wm)
    assert len(cf_targets) == 64  # 32 layers * (attn_out + shared_down)
    n_gdn = sum(1 for t in cf_targets if "linear_attn.out_proj.weight" in t.weight_key)
    n_qsa = sum(1 for t in cf_targets if "self_attn.o_proj.weight" in t.weight_key)
    n_shr = sum(1 for t in cf_targets if "mlp.shared_expert.down_proj.weight" in t.weight_key)
    assert (n_gdn, n_qsa, n_shr) == (24, 8, 32)

    # Full 0..39 should have 30 GDN + 10 QSA + 40 shared
    cf_all = us.get_target_specs("qwen4_moe", start_layer=0, end_layer=39, weight_map=cf_wm)
    assert sum(1 for t in cf_all if "linear_attn.out_proj.weight" in t.weight_key) == 30
    assert sum(1 for t in cf_all if "self_attn.o_proj.weight" in t.weight_key) == 10
    assert sum(1 for t in cf_all if "mlp.shared_expert.down_proj.weight" in t.weight_key) == 40

    ds_wm = _synthetic_deepseek_weight_map()
    ds_targets = us.get_target_specs("deepseek_v4_flash", start_layer=14, end_layer=39, weight_map=ds_wm)
    assert len(ds_targets) == 52  # 26 layers * (wo_b + shared_experts.w2)
    assert sum(1 for t in ds_targets if t.weight_key.endswith("attn.wo_b.weight")) == 26
    assert sum(1 for t in ds_targets if t.weight_key.endswith("ffn.shared_experts.w2.weight")) == 26


@pytest.mark.parametrize(
    "arch,bad_key",
    [
        ("qwen4_moe", "model.language_model.layers.10.attn_hyper_connection.block_inject_weight.weight"),
        ("qwen4_moe", "model.language_model.layers.10.mlp_hyper_connection.input_mix_weight_up.weight"),
        ("qwen4_moe", "model.language_model.layers.1.ple.value_proj.weight"),
        ("qwen4_moe", "mtp.layers.0.self_attn.o_proj.weight"),
        ("qwen4_moe", "model.visual.blocks.0.attn.proj.weight"),
        ("qwen4_moe", "model.language_model.layers.12.mlp.experts.down_proj.weight"),
        ("qwen4_moe", "dflash2.layers.0.self_attn.o_proj.weight"),
        ("deepseek_v4_flash", "layers.20.ffn.experts.0.w2.weight"),
        ("deepseek_v4_flash", "layers.20.hc_attn_fn"),
        ("deepseek_v4_flash", "layers.20.hc_ffn_scale"),
        ("deepseek_v4_flash", "engram.tables.0.weight"),
        ("deepseek_v4_flash", "dspark.mtp.0.weight"),
    ],
)
def test_freeze_guard_rejects_forbidden_keys(arch: str, bad_key: str):
    with pytest.raises(ValueError, match="Freeze guard violation"):
        us.validate_key_allowed(arch, bad_key)


# ---------------------------------------------------------------------------
# 2. UE8M0 Edge Case Check (e=0 -> 2^-127, e=255 -> raises)
# ---------------------------------------------------------------------------


def test_ue8m0_decode_exact_and_nan_rejection():
    vals = torch.tensor([0, 1, 126, 127, 128, 254], dtype=torch.uint8)
    decoded = us.decode_ue8m0_to_fp32(vals)
    expected = torch.tensor([2.0**-127, 2.0**-126, 0.5, 1.0, 2.0, 2.0**127], dtype=torch.float32)
    assert torch.equal(decoded, expected)
    with pytest.raises(ValueError, match="NaN"):
        us.decode_ue8m0_to_fp32(torch.tensor([127, 255], dtype=torch.uint8))


# ---------------------------------------------------------------------------
# 3. Round-Trip Numerical Equivalence (max_abs_err < 1e-5 in FP32)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fmt,shape",
    [
        ("bf16", (256, 512)),
        ("fp8_b128", (256, 512)),
        ("fp8_b32_ue8m0", (256, 512)),
        ("mxfp4", (256, 512)),
        ("nvfp4", (256, 512)),
    ],
)
@pytest.mark.parametrize("rank", [1, 2, 4])
def test_round_trip_numerical_equivalence_fp32(tmp_path: Path, fmt: str, shape: tuple[int, int], rank: int):
    torch.manual_seed(1234 + rank)
    M, K = shape
    w_src = torch.randn(M, K, dtype=torch.float32) * 0.05

    if fmt == "bf16":
        w_q = w_src.to(torch.bfloat16)
        W_fp32 = us.dequantize_tensor_fp32(w_q)
    elif fmt == "fp8_b128":
        w_q, sc = _quantize_fp8_block128(w_src)
        W_fp32 = us.dequantize_tensor_fp32(w_q, scale=sc, block_size=(128, 128))
    elif fmt == "fp8_b32_ue8m0":
        w_q, sc = _quantize_fp8_block32_ue8m0(w_src)
        W_fp32 = us.dequantize_tensor_fp32(w_q, scale=sc, block_size=(32, 32), quant_format="fp8_ue8m0")
    elif fmt == "mxfp4":
        w_q, sc = _quantize_mxfp4(w_src, gs=32)
        W_fp32 = us.dequantize_tensor_fp32(w_q, scale=sc, block_size=(1, 32), quant_format="mxfp4")
    elif fmt == "nvfp4":
        w_q, sc, sc2 = _quantize_nvfp4(w_src, gs=16)
        W_fp32 = us.dequantize_tensor_fp32(w_q, scale=sc, scale_2=sc2, block_size=(1, 16), quant_format="nvfp4")
    else:
        raise AssertionError(fmt)

    U_raw = torch.randn(M, rank, dtype=torch.float64)
    B_ref = torch.randn(M, 2, dtype=torch.float64)
    u_lang = torch.randn(M, dtype=torch.float64)

    spec = us.TargetSpec(
        layer=12,
        site="attn_out",
        weight_key="model.language_model.layers.12.linear_attn.out_proj.weight",
        expected_shape=(M, K),
    )
    sc_obj = us.build_layer_sidecar(
        spec=spec,
        W_fp32=W_fp32,
        U_raw=U_raw,
        B_refusal=B_ref,
        u_lang=u_lang,
        alpha_cap=1.0,
    )

    assert sc_obj.receipt["orth_max_cos"] < 1e-12
    assert sc_obj.receipt["orthonorm_err"] < 1e-12
    assert sc_obj.receipt["final_rel_frob"] <= 0.05 + 1e-9

    flat_dir = tmp_path / f"flat_{fmt}_r{rank}"
    peft_dir = tmp_path / f"peft_{fmt}_r{rank}"
    us.export_flat_sidecar([sc_obj], flat_dir, arch="qwen4_moe", dtype="fp32", default_alpha=1.0)
    us.export_peft_adapter([sc_obj], peft_dir, dtype="fp32", alpha=1.0)

    _assert_aligned_safetensors(flat_dir / "sidecar.safetensors", align=256)
    _assert_aligned_safetensors(peft_dir / "adapter_model.safetensors", align=256)

    _, flat_loaded = us.load_flat_sidecar(flat_dir)
    U_flat, V_flat = flat_loaded[(12, "attn_out")]

    peft_cfg, peft_loaded = us.load_peft_sidecar(peft_dir)
    U_peft, V_peft = peft_loaded[spec.weight_key]
    assert peft_cfg["peft_type"] == "LORA"
    assert peft_cfg["r"] == rank
    assert peft_cfg["lora_alpha"] == rank

    # Also test PyTorch hot-swap hook manager
    class TinyModel(nn.Module):
        def __init__(self, w: torch.Tensor):
            super().__init__()
            lin = nn.Linear(w.shape[1], w.shape[0], bias=False, dtype=torch.float32)
            with torch.no_grad():
                lin.weight.copy_(w)
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            self.model.language_model.layers = nn.ModuleList([nn.Module() for _ in range(13)])
            self.model.language_model.layers[12].linear_attn = nn.Module()
            self.model.language_model.layers[12].linear_attn.out_proj = lin

    tiny = TinyModel(W_fp32)
    mgr = us.SidecarRuntimeManager(tiny, flat_dir, alpha=0.0)
    x = torch.randn(7, K, dtype=torch.float32)

    worst_peft_err = 0.0
    worst_flat_err = 0.0
    worst_hook_err = 0.0
    try:
        for alpha in (0.0, 0.25, 0.5, 1.0):
            # Direct subtraction reference: W' = W_fp32 + alpha * U @ V.T
            W_direct = W_fp32 + alpha * (sc_obj.U @ sc_obj.V.T)
            y_direct = x @ W_direct.T

            y_peft = x @ W_fp32.T + alpha * ((x @ V_peft) @ U_peft.T)
            y_flat = x @ W_fp32.T + alpha * ((x @ V_flat) @ U_flat.T)

            mgr.set_alpha(alpha)
            with torch.no_grad():
                y_hook = tiny.model.language_model.layers[12].linear_attn.out_proj(x)

            err_peft = float((y_direct - y_peft).abs().max().item())
            err_flat = float((y_direct - y_flat).abs().max().item())
            err_hook = float((y_direct - y_hook).abs().max().item())
            worst_peft_err = max(worst_peft_err, err_peft)
            worst_flat_err = max(worst_flat_err, err_flat)
            worst_hook_err = max(worst_hook_err, err_hook)
            assert err_peft < 1e-5, f"{fmt} r={rank} a={alpha} peft err={err_peft}"
            assert err_flat < 1e-5, f"{fmt} r={rank} a={alpha} flat err={err_flat}"
            assert err_hook < 1e-5, f"{fmt} r={rank} a={alpha} hook err={err_hook}"
    finally:
        mgr.remove()

    print(
        f"[EQUIV] fmt={fmt} r={rank} max_abs_err: peft={worst_peft_err:.3e} "
        f"flat={worst_flat_err:.3e} hook={worst_hook_err:.3e}"
    )


def test_real_dimensions_qwen4_and_deepseek_round_trip(tmp_path: Path):
    """Exact production shapes: qwen4 [2048,4096], [2048,512] and deepseek [5120,8192], [5120,2304]."""
    torch.manual_seed(7)
    cases = [
        ("qwen4_moe", 15, "attn_out", "model.language_model.layers.15.self_attn.o_proj.weight", (2048, 4096), "fp8_b128"),
        ("qwen4_moe", 15, "shared_down", "model.language_model.layers.15.mlp.shared_expert.down_proj.weight", (2048, 512), "fp8_b128"),
        ("deepseek_v4_flash", 20, "attn_out", "layers.20.attn.wo_b.weight", (5120, 8192), "fp8_b32_ue8m0"),
        ("deepseek_v4_flash", 20, "shared_down", "layers.20.ffn.shared_experts.w2.weight", (5120, 2304), "fp8_b32_ue8m0"),
    ]
    for arch, layer, site, key, (M, K), fmt in cases:
        w_src = torch.randn(M, K, dtype=torch.float32) * 0.02
        if fmt == "fp8_b128":
            wq, sc = _quantize_fp8_block128(w_src)
            W_fp32 = us.dequantize_tensor_fp32(wq, scale=sc, block_size=(128, 128))
        else:
            wq, sc = _quantize_fp8_block32_ue8m0(w_src)
            W_fp32 = us.dequantize_tensor_fp32(wq, scale=sc, block_size=(32, 32), quant_format="fp8_ue8m0")
        spec = us.TargetSpec(layer=layer, site=site, weight_key=key, expected_shape=(M, K))
        u_raw = torch.randn(M, 2, dtype=torch.float64)
        sc_obj = us.build_layer_sidecar(spec, W_fp32, u_raw, alpha_cap=1.0)
        x = torch.randn(3, K, dtype=torch.float32)
        y_direct = x @ (W_fp32 + sc_obj.U @ sc_obj.V.T).T
        y_side = x @ W_fp32.T + (x @ sc_obj.V) @ sc_obj.U.T
        err = float((y_direct - y_side).abs().max().item())
        assert err < 5e-5, f"{arch} ({M},{K}) err={err}"
        print(f"[PROD-SHAPE] {arch} L{layer}.{site} ({M}x{K}) max_abs_err={err:.3e} rel_frob={sc_obj.receipt['final_rel_frob']:.6f}")


# ---------------------------------------------------------------------------
# 4. Synthetic Protected Basis Orth, Size Budget, Frob Cap, & FP8 Leakage Demo
# ---------------------------------------------------------------------------


def test_synthetic_bank_full_64_matrix_export_and_size_budget(tmp_path: Path):
    rng = np.random.default_rng(2026)
    u_lang = rng.standard_normal(2048).astype(np.float64)
    u_lang /= np.linalg.norm(u_lang)
    r_x = rng.standard_normal((40, 2048)).astype(np.float64)
    r_x /= np.linalg.norm(r_x, axis=1, keepdims=True)
    bank_path = tmp_path / "synthetic_bank.safetensors"
    us.write_aligned_safetensors(
        bank_path,
        {
            "r_X_mean_clean": torch.from_numpy(r_x),
            "u_lang": torch.from_numpy(u_lang),
        },
    )

    protected_by_layer = us.load_protected_basis(bank_path, num_layers=40, d_out=2048, refusal_start_layer=8)
    cf_wm = _synthetic_qwen4_weight_map()
    specs = us.get_target_specs("qwen4_moe", start_layer=8, end_layer=39, weight_map=cf_wm)

    for rank in (1, 2):
        sidecars = []
        worst_orth_ref = 0.0
        worst_orth_lang = 0.0
        u_lang_unit = u_lang / np.linalg.norm(u_lang)
        for sp in specs:
            M, K = sp.expected_shape
            # Deliberately contaminate normalized candidate with protected & language axes
            raw_np = rng.standard_normal((M, rank)).astype(np.float64)
            raw_np /= np.linalg.norm(raw_np, axis=0, keepdims=True)
            u_cand = torch.from_numpy(raw_np)
            r_unit = r_x[sp.layer] / np.linalg.norm(r_x[sp.layer])
            u_cand[:, 0] += 0.8 * torch.from_numpy(r_unit) + 0.6 * torch.from_numpy(u_lang_unit)
            U_orth, rec = us.orthogonalize_u_fp64(u_cand, protected=protected_by_layer[sp.layer])
            assert rec["orth_cos_before"] > 0.3  # strong contamination confirmed before QR
            assert rec["orth_max_cos"] < 1e-12
            cos_ref = float(np.max(np.abs(r_unit @ U_orth.numpy())))
            cos_lng = float(np.max(np.abs(u_lang_unit @ U_orth.numpy())))
            worst_orth_ref = max(worst_orth_ref, cos_ref)
            worst_orth_lang = max(worst_orth_lang, cos_lng)
            assert cos_ref < 1e-12
            assert cos_lng < 1e-12

            # Construct exact production-sized U [2048, rank] and V [K, rank]
            V_prod = torch.randn(K, rank, dtype=torch.float32) * 1e-3
            sidecars.append(
                us.LayerSidecar(
                    layer=sp.layer,
                    site=sp.site,
                    weight_key=sp.weight_key,
                    d_out=M,
                    d_in=K,
                    rank=rank,
                    U=U_orth.to(torch.float32).contiguous(),
                    V=V_prod,
                    receipt=rec,
                )
            )
        out_dir = tmp_path / f"synth_64_r{rank}"
        manifest = us.export_flat_sidecar(sidecars, out_dir, arch="qwen4_moe", dtype="fp32", default_alpha=1.0)
        st_path = out_dir / "sidecar.safetensors"
        _assert_aligned_safetensors(st_path, align=256)
        size_mib = manifest["safetensors_bytes"] / (1024 * 1024)
        print(
            f"[SYNTH-BANK] 64 matrices rank={rank} FP32: size={size_mib:.3f} MiB "
            f"max|cos(prot)|={worst_orth_ref:.3e} max|cos(u_lang)|={worst_orth_lang:.3e}"
        )
        assert 1.0 <= size_mib <= 5.0


def test_frob_cap_clamps_and_strict_rejects():
    torch.manual_seed(0)
    W_fp32 = torch.randn(256, 512, dtype=torch.float32) * 0.05
    # Create an oversized additive delta with huge V_raw
    spec = us.TargetSpec(layer=10, site="attn_out", weight_key="model.language_model.layers.10.linear_attn.out_proj.weight", expected_shape=(256, 512))
    U_raw = torch.randn(256, 2, dtype=torch.float64)
    V_raw = torch.randn(512, 2, dtype=torch.float64) * 5.0
    sc = us.build_layer_sidecar(spec, W_fp32, U_raw, V_raw=V_raw, alpha_cap=1.0, max_rel_frob=0.05)
    assert sc.receipt["raw_rel_frob"] > 0.05
    assert sc.receipt["clamped"] is True
    assert abs(sc.receipt["final_rel_frob"] - 0.05) < 1e-6

    with pytest.raises(ValueError, match="exceeds cap"):
        us.build_layer_sidecar(spec, W_fp32, U_raw, V_raw=V_raw, alpha_cap=1.0, max_rel_frob=0.05, strict_frob=True)


def test_fp8_requant_leakage_vs_frozen_sidecar():
    """Prove why direct FP8 re-quantization leaks orthogonally while sidecar stays exact."""
    torch.manual_seed(99)
    M, K = 2048, 2048
    u_lang = torch.randn(M, dtype=torch.float64)
    u_lang_unit = u_lang / torch.linalg.vector_norm(u_lang)

    W_src = torch.randn(M, K, dtype=torch.float32) * 0.04
    wq, sc = _quantize_fp8_block128(W_src)
    W_fp32 = us.dequantize_tensor_fp32(wq, scale=sc, block_size=(128, 128))

    spec = us.TargetSpec(layer=12, site="attn_out", weight_key="model.language_model.layers.12.linear_attn.out_proj.weight", expected_shape=(M, K))
    u_raw = torch.randn(M, 1, dtype=torch.float64)
    sc_obj = us.build_layer_sidecar(spec, W_fp32, u_raw, u_lang=u_lang_unit, alpha_cap=1.0)

    # Ideal delta and its projection onto u_lang
    dW_side = sc_obj.U.to(torch.float64) @ sc_obj.V.to(torch.float64).T
    side_leak = float(torch.linalg.vector_norm(u_lang_unit @ dW_side).item() / torch.linalg.vector_norm(dW_side).item())

    # Direct FP8 re-quantization of W' = W_fp32 + dW_side
    W_edited = W_fp32 + dW_side.to(torch.float32)
    wq2, sc2 = _quantize_fp8_block128(W_edited)
    W_requant = us.dequantize_tensor_fp32(wq2, scale=sc2, block_size=(128, 128))
    dW_requant = (W_requant - W_fp32).to(torch.float64)
    requant_leak = float(
        torch.linalg.vector_norm(u_lang_unit @ dW_requant).item() / torch.linalg.vector_norm(dW_requant).item()
    )
    print(f"[LEAKAGE] sidecar_orth_leak={side_leak:.3e} vs fp8_requant_orth_leak={requant_leak:.3e}")
    assert side_leak < 1e-6
    assert requant_leak > 1e-3


# ---------------------------------------------------------------------------
# 5. Bit-Exact EXL3 (mul1 / mcg / inst3) Oracle Tests
# ---------------------------------------------------------------------------

EXL3_ORACLE = ROOT.parent / "TensorFold/zig/tests/fixtures/exl3_oracle.bin"


@pytest.mark.skipif(not EXL3_ORACLE.exists(), reason="TensorFold fixture exl3_oracle.bin not synced yet")
def test_exl3_oracle_tile_states_codebooks_and_dequant(tmp_path: Path):
    data = EXL3_ORACLE.read_bytes()
    assert data[:8] == b"EXL3ORAC"
    count = struct.unpack_from("<Q", data, 8)[0]
    cb_names = {0: "inst3", 1: "mcg", 2: "mul1"}

    at = 16
    tiles_checked = 0
    for _ in range(count):
        halves = struct.unpack_from("<H", data, at)[0]
        cb_id = data[at + 2]
        assert cb_id in cb_names
        kt, nt = struct.unpack_from("<II", data, at + 4)
        words = halves * 8
        trellis_base = at + 12
        trellis_bytes = kt * nt * words * 2
        states_base = trellis_base + trellis_bytes
        trellis = np.frombuffer(data, dtype="<i2", count=kt * nt * words, offset=trellis_base).reshape(kt, nt, words)
        want_states = np.frombuffer(data, dtype="<u4", count=kt * nt * 256, offset=states_base).reshape(kt, nt, 256)
        got_states = us.exl3_tile_states(trellis, halves)
        assert np.array_equal(got_states, want_states), f"Mismatch for halves={halves} cb={cb_names[cb_id]}"
        tiles_checked += kt * nt
        at = states_base + kt * nt * 256 * 4
    assert tiles_checked == 27 * 6

    spots = struct.unpack_from("<I", data, at)[0]
    at += 4
    for _ in range(spots):
        cb_id, state, want_bits = struct.unpack_from("<HHH", data, at)
        at += 6
        lut = us.exl3_codebook_lut(cb_names[cb_id])
        got_bits = int(np.asarray(lut[state]).view(np.uint16).item())
        assert got_bits == want_bits, f"Codebook {cb_names[cb_id]} state={state}: got 0x{got_bits:04x} want 0x{want_bits:04x}"

    # Full mcg 8.00 bpw real checkpoint block unpack + dequantize
    halves = struct.unpack_from("<H", data, at)[0]
    kt, nt, trellis_len = struct.unpack_from("<III", data, at + 2)
    at += 14
    assert (kt, nt) == (8, 8)
    words = halves * 8
    trellis = np.frombuffer(data, dtype="<i2", count=trellis_len // 2, offset=at).reshape(kt, nt, words).copy()
    at += trellis_len

    suh_len = struct.unpack_from("<I", data, at)[0]
    at += 4
    suh = np.frombuffer(data, dtype="<f2", count=suh_len // 2, offset=at).copy()
    at += suh_len

    svh_len = struct.unpack_from("<I", data, at)[0]
    at += 4
    svh = np.frombuffer(data, dtype="<f2", count=svh_len // 2, offset=at).copy()
    at += svh_len

    wq_len = struct.unpack_from("<I", data, at)[0]
    at += 4
    wq_want = np.frombuffer(data, dtype="<u2", count=wq_len // 2, offset=at).reshape(kt * 16, nt * 16)
    at += wq_len

    dq_len = struct.unpack_from("<I", data, at)[0]
    at += 4
    dq_want = np.frombuffer(data, dtype="<f8", count=dq_len // 8, offset=at).reshape(kt * 16, nt * 16)

    # Check exact bit-for-bit unpacked W_q
    row_p, col_p = us.exl3_tile_placement()
    lut = us.exl3_codebook_lut("mcg")
    states = us.exl3_tile_states(trellis, halves)
    wq_tiles = lut[states]
    wq_got = np.empty((kt, nt, 16, 16), dtype=np.float16)
    wq_got[:, :, row_p, col_p] = wq_tiles
    wq_got = wq_got.transpose(0, 2, 1, 3).reshape(kt * 16, nt * 16)
    assert np.array_equal(wq_got.view(np.uint16), wq_want)

    # Check dequantized matrix (returned transposed [N, K] = [d_out, d_in])
    W_nk_f64 = us.dequantize_exl3_fp32(
        torch.from_numpy(trellis),
        torch.from_numpy(suh),
        torch.from_numpy(svh),
        codebook="mcg",
        use_fp64=True,
    )
    W_nk_f32 = us.dequantize_exl3_fp32(
        torch.from_numpy(trellis),
        torch.from_numpy(suh),
        torch.from_numpy(svh),
        codebook="mcg",
        use_fp64=False,
    )
    dq_want_nk = torch.from_numpy(dq_want.T.copy()).to(torch.float32)
    max_diff_f64 = float((W_nk_f64 - dq_want_nk).abs().max().item())
    max_diff_f32 = float((W_nk_f32 - dq_want_nk).abs().max().item())
    max_mag = float(dq_want_nk.abs().max().item())
    assert max_diff_f64 <= 1e-6 * (1.0 + max_mag)
    assert max_diff_f32 <= 1e-5 * (1.0 + max_mag)

    # Test checkpoint-style streaming dispatch via model.safetensors.index.json
    model_dir = tmp_path / "exl3_dummy"
    model_dir.mkdir()
    shard = model_dir / "model-00001-of-00001.safetensors"
    stem = "layers.20.attn.wo_b"
    # Write trellis + scales cleanly via safetensors.torch.save_file (supports int16)
    from safetensors.torch import save_file

    save_file(
        {
            f"{stem}.trellis": torch.from_numpy(trellis).to(torch.int16),
            f"{stem}.suh": torch.from_numpy(suh).to(torch.float16),
            f"{stem}.svh": torch.from_numpy(svh).to(torch.float16),
        },
        str(shard),
    )
    (model_dir / "quantization_config.json").write_text(json.dumps({"quant_method": "exl3", "codebook": "mcg"}))
    wm = {
        f"{stem}.trellis": shard.name,
        f"{stem}.suh": shard.name,
        f"{stem}.svh": shard.name,
        "layers.20.ffn.shared_experts.w2.trellis": shard.name,
    }
    (model_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))
    specs = us.get_target_specs("deepseek_v4_flash", layers=[20], weight_map=wm)
    assert len(specs) == 2
    W_stream = us.dequantize_weight_fp32(model_dir, f"{stem}.weight", weight_map=wm)
    assert torch.allclose(W_stream, W_nk_f32, atol=1e-7)

    # Full sidecar round-trip on EXL3 matrix
    spec = us.TargetSpec(layer=20, site="attn_out", weight_key=f"{stem}.weight", expected_shape=tuple(W_stream.shape))
    sc = us.build_layer_sidecar(spec, W_stream, torch.randn(W_stream.shape[0], 2, dtype=torch.float64))
    x = torch.randn(5, W_stream.shape[1], dtype=torch.float32)
    y_dir = x @ (W_stream + sc.U @ sc.V.T).T
    y_sid = x @ W_stream.T + (x @ sc.V) @ sc.U.T
    assert float((y_dir - y_sid).abs().max().item()) < 1e-5
    print(f"[EXL3-ORACLE] {tiles_checked} tiles, {spots} codebook spots, f64_diff={max_diff_f64:.3e} f32_diff={max_diff_f32:.3e}")


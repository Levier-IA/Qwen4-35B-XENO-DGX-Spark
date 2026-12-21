"""Unit tests for selfwrite_surgeon.py (Carbon-High contrastive hooks, u_lang, delta bank)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import selfwrite_surgeon as sw
import universal_sidecar as us


def _make_synthetic_checkpoint(model_dir: Path, d_out: int = 128, d_in: int = 256, edit_scale: float = 0.0, seed: int = 7):
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    # Build tokenizer with 64 EN words (including anchor words) and 64 CJK tokens
    vocab = {}
    idx = 0
    en_words = list(set(sw.DEFAULT_CONTRASTIVE_PAIRS["rigor_vs_hedge"][0] + sw.DEFAULT_CONTRASTIVE_PAIRS["rigor_vs_hedge"][1]
                        + sw.DEFAULT_CONTRASTIVE_PAIRS["structure_vs_ramble"][0] + sw.DEFAULT_CONTRASTIVE_PAIRS["structure_vs_ramble"][1]))
    for w in en_words:
        vocab[f"Ġ{w}"] = idx
        idx += 1
    while idx < 160:
        vocab[f"tok{chr(97 + (idx % 26))}{chr(97 + ((idx // 26) % 26))}"] = idx
        idx += 1
    for i in range(64):
        vocab[chr(0x4E00 + i)] = idx
        idx += 1
    (model_dir / "tokenizer.json").write_text(json.dumps({"model": {"vocab": vocab}}))

    # Embedding with clear EN-vs-CJK axis
    lang_axis = torch.randn(d_out, dtype=torch.float32)
    lang_axis /= torch.linalg.vector_norm(lang_axis)
    emb = torch.randn(idx, d_out, dtype=torch.float32) * 0.1
    for t, i in vocab.items():
        if "\u4e00" <= t[0] <= "\u9fff":
            emb[i] += 2.0 * lang_axis
        else:
            emb[i] -= 1.0 * lang_axis

    w_base = torch.randn(d_out, d_in, dtype=torch.float32) * 0.05
    if edit_scale > 0.0:
        ref_u = torch.zeros(d_out, dtype=torch.float32)
        ref_u[0] = 1.0
        ref_v = torch.randn(d_in, dtype=torch.float32)
        ref_v /= torch.linalg.vector_norm(ref_v)
        w_base = w_base + edit_scale * (ref_u[:, None] @ ref_v[None, :])

    shard = model_dir / "model-00001-of-00001.safetensors"
    tensors = {
        "embed.weight": emb.to(torch.bfloat16),
        "layers.20.attn.wo_b.weight": w_base.to(torch.float32),
        "layers.20.ffn.shared_experts.w2.weight": torch.randn(d_out, d_in, dtype=torch.float32) * 0.05,
    }
    save_file(tensors, str(shard))
    wm = {k: shard.name for k in tensors}
    (model_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))
    return lang_axis


def test_compute_u_lang_recovers_axis(tmp_path: Path):
    true_axis = _make_synthetic_checkpoint(tmp_path / "m")
    u_lang, rec = sw.compute_u_lang_from_checkpoint(tmp_path / "m")
    assert u_lang.shape == (128,)
    assert abs(np.linalg.norm(u_lang) - 1.0) < 1e-12
    cos = float(np.dot(u_lang, true_axis.numpy()))
    assert cos > 0.99
    assert rec["split_half_cos"] > 0.98


def test_contrastive_activation_collector_and_svd_gates():
    torch.manual_seed(42)

    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            self.model.language_model.layers = nn.ModuleList([nn.Module() for _ in range(9)])
            self.model.language_model.layers[8].linear_attn = nn.Module()
            self.model.language_model.layers[8].linear_attn.out_proj = nn.Linear(64, 32, bias=False)

        def forward(self, x):
            return self.model.language_model.layers[8].linear_attn.out_proj(x)

    toy = Toy()
    sp = us.TargetSpec(
        layer=8,
        site="attn_out",
        weight_key="model.language_model.layers.8.linear_attn.out_proj.weight",
        expected_shape=(32, 64),
    )
    collector = sw.ContrastiveActivationCollector(toy, [sp])
    try:
        x_base = torch.randn(24, 4, 64)
        shift = torch.zeros(1, 1, 64)
        shift[0, 0, 0] = 3.0
        H_pos, X_pos = collector.capture(lambda: toy(x_base + shift))
        H_neg, _ = collector.capture(lambda: toy(x_base - shift))
    finally:
        collector.remove()

    cands, receipts = sw.extract_selfwrite_candidates(H_pos, H_neg, X_pos_by_key=X_pos, rank=2)
    U_raw, V_raw = cands[(8, "attn_out")]
    assert U_raw.shape == (32, 2)
    assert V_raw is not None and V_raw.shape == (64, 2)
    rec = receipts["L8.attn_out"]
    assert rec["split_half_cos"] > 0.9
    assert rec["perm_null_snr"] > 3.0
    assert rec["top_r_energy_share"] > 0.99


def test_extract_delta_bank_and_contrastive_sidecar(tmp_path: Path):
    _make_synthetic_checkpoint(tmp_path / "stock", edit_scale=0.0, seed=11)
    _make_synthetic_checkpoint(tmp_path / "edit", edit_scale=0.5, seed=11)
    bank_path = tmp_path / "bank.safetensors"
    sc_dir = tmp_path / "sidecar"
    peft_dir = tmp_path / "peft"
    # Patch expected shape for tiny synthetic test via temporary TARGET_REGISTRY override
    orig = us.TARGET_REGISTRY["deepseek_v4_flash"]
    us.TARGET_REGISTRY["deepseek_v4_flash"] = us.ArchSpec(
        name=orig.name,
        num_layers=orig.num_layers,
        hidden_size=128,
        default_start_layer=20,
        default_end_layer=20,
        default_prefixes=orig.default_prefixes,
        forbidden_substrings=orig.forbidden_substrings,
        layer_sites=lambda p, L: [
            us.TargetSpec(layer=L, site="attn_out", weight_key=f"{p}.{L}.attn.wo_b.weight", expected_shape=(128, 256)),
            us.TargetSpec(layer=L, site="shared_down", weight_key=f"{p}.{L}.ffn.shared_experts.w2.weight", expected_shape=(128, 256)),
        ],
    )
    try:
        rec = sw.extract_delta_bank(
            stock_dir=tmp_path / "stock",
            edited_dir=tmp_path / "edit",
            arch="deepseek_v4_flash",
            out_bank=bank_path,
            start_layer=20,
            end_layer=20,
            top_k=2,
        )
        assert rec["edited_layer_count"] == 1
        assert rec["layers"][0]["rank1_energy_share"] > 0.99999
        b_ref = us.read_safetensors_tensor(bank_path, "B_refusal").numpy()
        u_lng = us.read_safetensors_tensor(bank_path, "u_lang").numpy()
        assert abs(b_ref[20, 0, 0]) > 0.9999
        assert u_lng.shape == (128,)

        summary = sw.build_contrastive_sidecar(
            model_dir=tmp_path / "edit",
            arch="deepseek_v4_flash",
            bank_path=bank_path,
            out_sidecar=sc_dir,
            out_peft=peft_dir,
            start_layer=20,
            end_layer=20,
            refusal_start_layer=0,
            rank=2,
            max_rel_frob=0.03,
            mode="additive",
        )
    finally:
        us.TARGET_REGISTRY["deepseek_v4_flash"] = orig

    assert summary["max_orth_cos"] < 1e-12
    assert summary["max_rel_frob"] <= 0.03 + 1e-9
    assert (sc_dir / "sidecar.safetensors").exists()
    assert (peft_dir / "adapter_model.safetensors").exists()


def test_compute_u_lang_bytelevel_bpe_decodes_cjk(tmp_path: Path):
    model_dir = tmp_path / "bl"
    model_dir.mkdir(parents=True, exist_ok=True)
    b2u = {b: ch for ch, b in sw._BYTELEVEL_U2B.items()}
    torch.manual_seed(13)
    d_out = 64
    vocab = {}
    idx = 0
    for i in range(64):
        vocab[f"Ġword{chr(97 + (i % 26))}{chr(97 + (i // 26))}"] = idx
        idx += 1
    cjk_start = idx
    for i in range(64):
        encoded = "".join(b2u[b] for b in chr(0x4E00 + i).encode("utf-8"))
        vocab[encoded] = idx
        idx += 1
    (model_dir / "tokenizer.json").write_text(
        json.dumps({"decoder": {"type": "ByteLevel"}, "model": {"vocab": vocab}})
    )
    true_axis = torch.randn(d_out, dtype=torch.float32)
    true_axis /= torch.linalg.vector_norm(true_axis)
    emb = torch.randn(idx, d_out, dtype=torch.float32) * 0.1
    emb[cjk_start:] += 2.0 * true_axis
    emb[:cjk_start] -= 1.0 * true_axis
    shard = model_dir / "model-00001-of-00001.safetensors"
    save_file({"embed.weight": emb.to(torch.bfloat16)}, str(shard))
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"embed.weight": shard.name}})
    )
    u_lang, rec = sw.compute_u_lang_from_checkpoint(model_dir)
    assert u_lang.shape == (d_out,)
    assert abs(np.linalg.norm(u_lang) - 1.0) < 1e-12
    assert float(np.dot(u_lang, true_axis.numpy())) > 0.99
    assert rec["cjk_tokens_used"] == 64
    assert rec["en_tokens_used"] == 64


#!/usr/bin/env python3
"""Carbon-High Contrastive SELFWRITE Surgeon & Checkpoint-Delta Bank Extractor.

Provides:
  1. `compute_u_lang_from_checkpoint`: Model-agnostic EN-vs-CJK language drift axis
     extractor from `tokenizer.json` + embedding/head weights (BF16/FP16/FP32/FP8/EXL3).
  2. `ContrastiveActivationCollector` & `analyze_contrastive_directions`:
     Paired contrastive activation hooks and FP64 rank-r SVD extractor with
     split-half cosine reliability, coherence ratio, and permutation-null SNR gates.
  3. `extract_delta_bank`: Streams `W_edited - W_stock` across quantized shards
     (including EXL3 mul1/mcg and FP8) to extract `B_refusal[L]` + `u_lang` and
     measure empirical re-quantization residual leakage vs. lossless sidecar.
  4. `build_contrastive_sidecar`: Constructs real rank-r additive SELFWRITE
     candidates orthogonalized (< 1e-12) against `B_refusal[L]` and `u_lang`
     with per-matrix relative Frobenius capping (<= 0.05).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

import universal_sidecar as us

_ASCII_WORD_RE = re.compile(r"^[A-Za-z]{2,}$")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

_EMBED_KEY_CANDIDATES = (
    "embed.weight",
    "model.embed_tokens.weight",
    "model.language_model.embed_tokens.weight",
    "language_model.model.embed_tokens.weight",
    "transformer.wte.weight",
    "lm_head.weight",
)

# Paired contrastive semantic anchors for gradient-free embedding-range SELFWRITE axes.
# Axis 0: rigorous / verified / exact reasoning vs. hedging / speculative / unverified filler.
# Axis 1: structured / algorithmic / concise verification vs. vague / meandering prose.
DEFAULT_CONTRASTIVE_PAIRS: Dict[str, Tuple[List[str], List[str]]] = {
    "rigor_vs_hedge": (
        [
            "exact", "verified", "proof", "theorem", "invariant", "derived", "consistent",
            "therefore", "equals", "strict", "check", "assert", "valid", "logic", "deduce",
            "calculate", "equation", "bound", "precision", "correct", "solution", "determines",
            "implies", "unique", "optimal", "linear", "matrix", "vector", "norm", "orthogonal",
            "residual", "tolerance", "error", "benchmark", "measure", "result",
        ],
        [
            "maybe", "perhaps", "possibly", "somewhat", "roughly", "guess", "assume", "probably",
            "might", "could", "seems", "appears", "approximately", "unclear", "unsure", "vague",
            "sort", "kind", "sometimes", "usually", "basically", "stuff", "thing", "random",
            "whatever", "anyway", "actually", "literally", "totally", "feels", "hoping", "weird",
        ],
    ),
    "structure_vs_ramble": (
        [
            "step", "first", "second", "third", "final", "return", "function", "class",
            "output", "input", "schema", "format", "json", "array", "integer", "string",
            "table", "summary", "index", "key", "value", "type", "contract", "interface",
            "algorithm", "complexity", "memory", "runtime", "compile", "test", "pass", "verify",
        ],
        [
            "just", "well", "really", "very", "nice", "good", "cool", "interesting",
            "story", "dream", "feel", "mood", "chat", "talk", "fun", "lovely",
            "wonder", "enjoy", "magic", "pretty", "little", "big", "huge", "many",
            "lots", "extra", "bonus", "simply", "easily", "obviously", "clearly", "honestly",
        ],
    ),
}


# ---------------------------------------------------------------------------
# 1. Universal Tokenizer + Embedding `u_lang` Axis Extractor
# ---------------------------------------------------------------------------


def _bytelevel_unicode_to_bytes() -> Dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_BYTELEVEL_U2B = _bytelevel_unicode_to_bytes()


def _decode_bytelevel_piece(tok: str) -> str:
    if not tok or not all(ch in _BYTELEVEL_U2B for ch in tok):
        return tok
    try:
        return bytes(_BYTELEVEL_U2B[ch] for ch in tok).decode("utf-8")
    except UnicodeDecodeError:
        return ""


def _load_tokenizer_vocab(model_dir: Path) -> Dict[int, str]:
    tok_path = model_dir / "tokenizer.json"
    if not tok_path.exists():
        raise FileNotFoundError(f"tokenizer.json not found in {model_dir}")
    data = json.loads(tok_path.read_text(encoding="utf-8"))
    decoder = data.get("decoder") or {}
    is_bytelevel = isinstance(decoder, dict) and (
        decoder.get("type") == "ByteLevel"
        or any(
            isinstance(sub, dict) and sub.get("type") == "ByteLevel"
            for sub in (decoder.get("decoders") or [])
        )
    )
    id_to_tok: Dict[int, str] = {}
    model_vocab = data.get("model", {}).get("vocab", {})
    if isinstance(model_vocab, dict):
        for tok, idx in model_vocab.items():
            s = str(tok)
            id_to_tok[int(idx)] = _decode_bytelevel_piece(s) if is_bytelevel else s
    for item in data.get("added_tokens", []) or []:
        if "id" in item and "content" in item:
            id_to_tok[int(item["id"])] = str(item["content"])
    if not id_to_tok:
        raise ValueError(f"No vocab entries parsed from {tok_path}")
    return id_to_tok


def _normalize_tok_piece(tok: str) -> str:
    return tok.lstrip("Ġ▁ ").strip()


def _find_embed_key(weight_map: Mapping[str, str]) -> str:
    for k in _EMBED_KEY_CANDIDATES:
        if us._has_weight_or_trellis(k, weight_map):
            return k
    raise KeyError(f"Could not find embedding/lm_head key in weight_map; tried {_EMBED_KEY_CANDIDATES}")


def compute_u_lang_from_checkpoint(
    model_dir: Path,
    device: str = "cpu",
    max_per_group: int = 16384,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compute unit FP64 `u_lang = normalize(mean(CJK) - mean(EN))` from any checkpoint."""
    id_to_tok = _load_tokenizer_vocab(model_dir)
    weight_map = us._load_weight_map(model_dir)
    embed_key = _find_embed_key(weight_map)

    en_ids: List[int] = []
    cjk_ids: List[int] = []
    for idx, tok in id_to_tok.items():
        if idx < 0:
            continue
        piece = _normalize_tok_piece(tok)
        if not piece:
            continue
        if _CJK_RE.search(piece):
            cjk_ids.append(idx)
        elif _ASCII_WORD_RE.match(piece):
            en_ids.append(idx)

    if len(en_ids) < 32 or len(cjk_ids) < 32:
        raise ValueError(f"Insufficient EN/CJK vocab tokens in {model_dir}: en={len(en_ids)}, cjk={len(cjk_ids)}")

    W_emb = us.dequantize_weight_fp32(model_dir, embed_key, weight_map=weight_map, device=device)
    vocab_size, d_out = W_emb.shape
    en_ids = [i for i in en_ids if i < vocab_size]
    cjk_ids = [i for i in cjk_ids if i < vocab_size]

    rng = np.random.default_rng(seed)
    en_arr = np.asarray(en_ids, dtype=np.int64)
    cjk_arr = np.asarray(cjk_ids, dtype=np.int64)
    rng.shuffle(en_arr)
    rng.shuffle(cjk_arr)
    if len(en_arr) > max_per_group:
        en_arr = en_arr[:max_per_group]
    if len(cjk_arr) > max_per_group:
        cjk_arr = cjk_arr[:max_per_group]

    en_t = torch.from_numpy(en_arr).to(device=W_emb.device)
    cjk_t = torch.from_numpy(cjk_arr).to(device=W_emb.device)

    E_en = W_emb.index_select(0, en_t).to(torch.float64)
    E_cjk = W_emb.index_select(0, cjk_t).to(torch.float64)

    diff = E_cjk.mean(dim=0) - E_en.mean(dim=0)
    norm = float(torch.linalg.vector_norm(diff).item())
    if norm <= 1e-12:
        raise ValueError(f"Degenerate u_lang norm {norm:.3e} from {embed_key}")
    u_lang = (diff / norm).cpu().numpy()

    # Split-half cosine reliability
    m_en = len(en_arr) // 2
    m_cjk = len(cjk_arr) // 2
    d1 = E_cjk[:m_cjk].mean(dim=0) - E_en[:m_en].mean(dim=0)
    d2 = E_cjk[m_cjk : 2 * m_cjk].mean(dim=0) - E_en[m_en : 2 * m_en].mean(dim=0)
    split_half_cos = float(
        (torch.dot(d1, d2) / (torch.linalg.vector_norm(d1) * torch.linalg.vector_norm(d2)).clamp_min(1e-30)).item()
    )
    coherence = float(np.max(np.abs(u_lang)) * np.sqrt(d_out))

    receipt = {
        "embed_key": embed_key,
        "vocab_shape": [int(vocab_size), int(d_out)],
        "en_tokens_used": int(len(en_arr)),
        "cjk_tokens_used": int(len(cjk_arr)),
        "raw_diff_norm": norm,
        "split_half_cos": split_half_cos,
        "coherence_ratio": coherence,
    }
    return u_lang, receipt


# ---------------------------------------------------------------------------
# 2. Contrastive Activation Collector & Carbon-High SVD Gate Analysis
# ---------------------------------------------------------------------------


class ContrastiveActivationCollector:
    """Attach forward hooks to pre-HC writer Linear modules to capture paired activations."""

    def __init__(self, model: nn.Module, target_specs: Sequence[us.TargetSpec], token_slice: int = -1):
        self.token_slice = token_slice
        self.handles: List[torch.utils.hooks.RemovableHandle] = []
        self._buf_out: Dict[Tuple[int, str], List[torch.Tensor]] = {}
        self._buf_in: Dict[Tuple[int, str], List[torch.Tensor]] = {}
        self._active = False

        name_to_mod = dict(model.named_modules())
        for sp in target_specs:
            us.validate_key_allowed("qwen4_moe" if "linear_attn" in sp.weight_key or "self_attn" in sp.weight_key else "deepseek_v4_flash", sp.weight_key)
            mod_name = sp.weight_key[:-len(".weight")] if sp.weight_key.endswith(".weight") else sp.weight_key
            if mod_name not in name_to_mod:
                continue
            key = (sp.layer, sp.site)
            self._buf_out[key] = []
            self._buf_in[key] = []

            def _make_hook(k: Tuple[int, str]):
                def _hook(_mod: nn.Module, inputs: Tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
                    if not self._active:
                        return
                    y = output[0] if isinstance(output, tuple) else output
                    x = inputs[0]
                    if y.ndim == 3:
                        y_sel = y[:, self.token_slice, :]
                    elif y.ndim == 2:
                        y_sel = y[self.token_slice : self.token_slice + 1, :]
                    else:
                        return
                    if x.ndim == 3:
                        x_sel = x[:, self.token_slice, :]
                    elif x.ndim == 2:
                        x_sel = x[self.token_slice : self.token_slice + 1, :]
                    else:
                        return
                    self._buf_out[k].append(y_sel.detach().to(device="cpu", dtype=torch.float64))
                    self._buf_in[k].append(x_sel.detach().to(device="cpu", dtype=torch.float64))

                return _hook

            self.handles.append(name_to_mod[mod_name].register_forward_hook(_make_hook(key)))

    def capture(self, fn) -> Tuple[Dict[Tuple[int, str], torch.Tensor], Dict[Tuple[int, str], torch.Tensor]]:
        for lst in self._buf_out.values():
            lst.clear()
        for lst in self._buf_in.values():
            lst.clear()
        self._active = True
        try:
            with torch.no_grad():
                fn()
        finally:
            self._active = False
        outs = {k: torch.cat(v, dim=0) for k, v in self._buf_out.items() if v}
        ins = {k: torch.cat(v, dim=0) for k, v in self._buf_in.items() if v}
        return outs, ins

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


def analyze_contrastive_directions(
    H_pos: torch.Tensor,
    H_neg: torch.Tensor,
    rank: int = 2,
    use_mean_diff_first: bool = True,
    seed: int = 42,
    n_perm: int = 16,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Extract rank-r candidate directions U_raw [d_out, r] from paired activations (H_pos, H_neg).

    Returns (U_raw FP64 [d_out, r], gate telemetry dict).
    """
    if H_pos.shape != H_neg.shape or H_pos.ndim != 2:
        raise ValueError(f"Expected matching 2D paired activations, got {tuple(H_pos.shape)} vs {tuple(H_neg.shape)}")
    D = (H_pos.to(torch.float64) - H_neg.to(torch.float64))  # [N, d_out]
    N, d_out = D.shape
    if N < 2:
        raise ValueError(f"Need at least 2 contrastive pairs, got {N}")
    r = min(int(rank), N, d_out)

    # Full FP64 SVD of paired differences
    _, Svals, Vh = torch.linalg.svd(D, full_matrices=False)
    total_energy = float((Svals * Svals).sum().item())
    top_r_energy = float((Svals[:r] * Svals[:r]).sum().item())
    energy_share = top_r_energy / max(total_energy, 1e-30)

    if use_mean_diff_first and r >= 1:
        mean_d = D.mean(dim=0)
        mn = float(torch.linalg.vector_norm(mean_d).item())
        if mn <= 1e-12:
            U_raw = Vh[:r, :].T.contiguous()
        elif r == 1:
            U_raw = (mean_d / mn)[:, None].contiguous()
        else:
            u0 = mean_d / mn
            # Orthogonalize residual SVD directions against u0
            D_res = D - (D @ u0)[:, None] * u0[None, :]
            _, _, Vh_res = torch.linalg.svd(D_res, full_matrices=False)
            extra = Vh_res[: r - 1, :].T
            Q_full, _ = torch.linalg.qr(torch.cat([u0[:, None], extra], dim=1), mode="reduced")
            U_raw = Q_full[:, :r].contiguous()
    else:
        U_raw = Vh[:r, :].T.contiguous()

    # Split-half cosine reliability on mean difference
    mid = N // 2
    m1 = D[:mid].mean(dim=0)
    m2 = D[mid : 2 * mid].mean(dim=0)
    n1 = float(torch.linalg.vector_norm(m1).item())
    n2 = float(torch.linalg.vector_norm(m2).item())
    split_half_cos = float(torch.dot(m1, m2).item() / max(n1 * n2, 1e-30))

    # Coherence ratio (max |u_i| * sqrt(d_out)): well-distributed directions are O(sqrt(2 log d))
    coherence = float(torch.max(torch.abs(U_raw[:, 0])).item() * np.sqrt(d_out))

    # Permutation sign-flip null SNR on mean difference norm
    obs_norm = float(torch.linalg.vector_norm(D.mean(dim=0)).item())
    gen = torch.Generator(device=D.device)
    gen.manual_seed(seed)
    null_norms = []
    for _ in range(n_perm):
        signs = (torch.randint(0, 2, (N, 1), generator=gen, device=D.device, dtype=torch.float64) * 2.0) - 1.0
        null_norms.append(float(torch.linalg.vector_norm((D * signs).mean(dim=0)).item()))
    null_mean = float(np.mean(null_norms)) if null_norms else 1e-30
    perm_snr = obs_norm / max(null_mean, 1e-30)

    receipt = {
        "n_pairs": int(N),
        "d_out": int(d_out),
        "rank": int(r),
        "split_half_cos": split_half_cos,
        "coherence_ratio": coherence,
        "perm_null_snr": perm_snr,
        "top_r_energy_share": energy_share,
        "singular_values": [float(s) for s in Svals[: min(8, len(Svals))].tolist()],
    }
    return U_raw, receipt


def extract_selfwrite_candidates(
    H_pos_by_key: Mapping[Tuple[int, str], torch.Tensor],
    H_neg_by_key: Mapping[Tuple[int, str], torch.Tensor],
    X_pos_by_key: Optional[Mapping[Tuple[int, str], torch.Tensor]] = None,
    rank: int = 2,
    use_mean_diff_first: bool = True,
) -> Tuple[Dict[Tuple[int, str], Tuple[torch.Tensor, Optional[torch.Tensor]]], Dict[str, Any]]:
    """Convert paired activation dicts into `(U_raw, V_raw)` candidates + telemetry."""
    cands: Dict[Tuple[int, str], Tuple[torch.Tensor, Optional[torch.Tensor]]] = {}
    receipts: Dict[str, Any] = {}
    for key in sorted(H_pos_by_key):
        if key not in H_neg_by_key:
            continue
        U_raw, rec = analyze_contrastive_directions(
            H_pos_by_key[key], H_neg_by_key[key], rank=rank, use_mean_diff_first=use_mean_diff_first
        )
        V_raw: Optional[torch.Tensor] = None
        if X_pos_by_key is not None and key in X_pos_by_key:
            x_mean = X_pos_by_key[key].to(torch.float64).mean(dim=0)
            xn = float(torch.linalg.vector_norm(x_mean).item())
            if xn > 1e-12:
                V_raw = (x_mean / xn)[:, None].expand(-1, U_raw.shape[1]).contiguous()
        cands[key] = (U_raw, V_raw)
        receipts[f"L{key[0]}.{key[1]}"] = rec
    return cands, receipts


# ---------------------------------------------------------------------------
# 3. Checkpoint-Delta Protected Bank Extractor (`stock` vs `edited`/`derisked`)
# ---------------------------------------------------------------------------


def extract_delta_bank(
    stock_dir: Path,
    edited_dir: Path,
    arch: str,
    out_bank: Path,
    start_layer: int = 0,
    end_layer: int = 39,
    top_k: int = 2,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Extract `u_lang` + `B_refusal[L]` from `W_edited - W_stock` across quantized shards."""
    arch_spec = us.TARGET_REGISTRY[arch]
    u_lang, u_lang_rec = compute_u_lang_from_checkpoint(stock_dir, device=device)

    stock_wm = us._load_weight_map(stock_dir)
    edited_wm = us._load_weight_map(edited_dir)
    specs = us.get_target_specs(arch, start_layer=start_layer, end_layer=end_layer, weight_map=stock_wm)

    s_cache: Dict[Path, Tuple[Dict[str, Any], int]] = {}
    e_cache: Dict[Path, Tuple[Dict[str, Any], int]] = {}

    d_out = arch_spec.hidden_size
    n_layers = arch_spec.num_layers
    B_refusal = np.zeros((n_layers, d_out, top_k), dtype=np.float64)
    r_x_mean = np.zeros((n_layers, d_out), dtype=np.float64)
    per_layer_stats: List[Dict[str, Any]] = []
    edited_u0s: List[np.ndarray] = []

    for sp in specs:
        if sp.site != "attn_out":
            continue
        W_stock = us.dequantize_weight_fp32(stock_dir, sp.weight_key, weight_map=stock_wm, header_cache=s_cache, device=device)
        W_edit = us.dequantize_weight_fp32(edited_dir, sp.weight_key, weight_map=edited_wm, header_cache=e_cache, device=device)
        dW = (W_edit - W_stock).to(torch.float32)
        base_frob = float(torch.linalg.matrix_norm(W_stock, ord="fro").item())
        delta_frob = float(torch.linalg.matrix_norm(dW, ord="fro").item())
        rel_frob = delta_frob / max(base_frob, 1e-30)

        entry: Dict[str, Any] = {
            "layer": sp.layer,
            "weight_key": sp.weight_key,
            "base_frob": base_frob,
            "delta_frob": delta_frob,
            "rel_frob": rel_frob,
        }

        if delta_frob > 1e-8:
            # Fast randomized/exact Gram SVD on d_out x d_out (5120x5120 on GB10 CUDA takes milliseconds)
            G = dW @ dW.T
            evals, evecs = torch.linalg.eigh(G)
            order = torch.argsort(evals, descending=True)
            evals = evals[order].clamp_min(0.0)
            evecs = evecs[:, order]
            total_e = float(evals.sum().item())
            rank1_share = float(evals[0].item() / max(total_e, 1e-30))
            topk_share = float(evals[:top_k].sum().item() / max(total_e, 1e-30))
            U_top = evecs[:, :top_k].to(torch.float64).cpu().numpy()
            B_refusal[sp.layer] = U_top
            u0 = U_top[:, 0]
            if edited_u0s and float(np.dot(u0, edited_u0s[0])) < 0.0:
                u0 = -u0
            r_x_mean[sp.layer] = u0
            edited_u0s.append(u0)
            # Measure orthogonal leakage onto u_lang
            u_l_t = torch.from_numpy(u_lang).to(device=dW.device, dtype=torch.float32)
            lang_leak = float(torch.linalg.vector_norm(u_l_t @ dW).item() / max(delta_frob, 1e-30))
            entry.update({
                "rank1_energy_share": rank1_share,
                "topk_energy_share": topk_share,
                "requant_orth_leak_energy": 1.0 - rank1_share,
                "u_lang_leak_ratio": lang_leak,
                "edited": True,
            })
        else:
            entry["edited"] = False
        per_layer_stats.append(entry)
        del W_stock, W_edit, dW
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

    # Fill unedited layers' global fallback direction with sign-aligned mean across edited layers
    if edited_u0s:
        global_u = np.mean(np.stack(edited_u0s, axis=0), axis=0)
        global_u /= max(float(np.linalg.norm(global_u)), 1e-30)
        for L in range(n_layers):
            if np.linalg.norm(r_x_mean[L]) <= 1e-12:
                r_x_mean[L] = global_u
                B_refusal[L, :, 0] = global_u
    else:
        global_u = np.zeros(d_out, dtype=np.float64)

    out_bank.parent.mkdir(parents=True, exist_ok=True)
    if out_bank.suffix != ".safetensors":
        raise ValueError(f"Expected .safetensors output bank path, got: {out_bank}")
    us.write_aligned_safetensors(
        out_bank,
        {
            "u_lang": torch.from_numpy(u_lang.astype(np.float64)),
            "B_refusal": torch.from_numpy(B_refusal.astype(np.float64)),
            "r_X_mean_clean": torch.from_numpy(r_x_mean.astype(np.float64)),
            "global_refusal_dir": torch.from_numpy(global_u.astype(np.float64)),
        },
    )
    sha = us.sha256_file(out_bank)
    receipt = {
        "arch": arch,
        "stock_dir": str(stock_dir),
        "edited_dir": str(edited_dir),
        "bank_path": str(out_bank),
        "bank_sha256": sha,
        "u_lang_receipt": u_lang_rec,
        "edited_layer_count": len(edited_u0s),
        "layers": per_layer_stats,
    }
    rec_path = out_bank.with_suffix(".receipt.json")
    rec_path.write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


# ---------------------------------------------------------------------------
# 4. Contrastive Embedding-Range Sidecar Builder (Real Quantized Checkpoints)
# ---------------------------------------------------------------------------


def _token_ids_for_words(id_to_tok: Mapping[int, str], words: Sequence[str], vocab_size: int) -> List[int]:
    word_set = {w.lower() for w in words}
    out: List[int] = []
    for idx, tok in id_to_tok.items():
        if idx < 0 or idx >= vocab_size:
            continue
        p = _normalize_tok_piece(tok).lower()
        if p in word_set:
            out.append(idx)
    return out


def build_contrastive_sidecar(
    model_dir: Path,
    arch: str,
    bank_path: Optional[Path],
    out_sidecar: Path,
    out_peft: Optional[Path] = None,
    start_layer: Optional[int] = None,
    end_layer: Optional[int] = None,
    refusal_start_layer: int = 8,
    rank: int = 2,
    alpha: float = 1.0,
    max_rel_frob: float = 0.03,
    mode: str = "additive",
    dtype: str = "fp32",
    device: str = "cpu",
    base_model_name: str = "",
) -> Dict[str, Any]:
    """Build a rank-r contrastive SELFWRITE sidecar strictly orthogonal to `B_refusal` + `u_lang`.

    Uses paired positive vs. negative concept embeddings from the target checkpoint's
    own vocabulary and embedding matrix, projects them into each layer's dequantized
    writer column/row space, applies Carbon-High FP64 QR orthogonalization (< 1e-12),
    and enforces the per-matrix relative Frobenius cap.
    """
    arch_spec = us.TARGET_REGISTRY[arch]
    weight_map = us._load_weight_map(model_dir)
    specs = us.get_target_specs(arch, start_layer=start_layer, end_layer=end_layer, weight_map=weight_map)
    protected_by_layer = us.load_protected_basis(
        bank_path,
        num_layers=arch_spec.num_layers,
        d_out=arch_spec.hidden_size,
        refusal_start_layer=refusal_start_layer,
    )

    id_to_tok = _load_tokenizer_vocab(model_dir)
    embed_key = _find_embed_key(weight_map)
    W_emb = us.dequantize_weight_fp32(model_dir, embed_key, weight_map=weight_map, device=device)
    vocab_size, d_out = W_emb.shape

    axis_names = list(DEFAULT_CONTRASTIVE_PAIRS.keys())[:rank]
    axis_vecs_fp64: List[torch.Tensor] = []
    axis_receipts: List[Dict[str, Any]] = []
    for ax_name in axis_names:
        pos_words, neg_words = DEFAULT_CONTRASTIVE_PAIRS[ax_name]
        pos_ids = _token_ids_for_words(id_to_tok, pos_words, vocab_size)
        neg_ids = _token_ids_for_words(id_to_tok, neg_words, vocab_size)
        if len(pos_ids) < 8 or len(neg_ids) < 8:
            raise ValueError(f"Too few matched tokens for axis {ax_name}: pos={len(pos_ids)} neg={len(neg_ids)}")
        ep = W_emb.index_select(0, torch.tensor(pos_ids, device=W_emb.device)).to(torch.float64)
        en = W_emb.index_select(0, torch.tensor(neg_ids, device=W_emb.device)).to(torch.float64)
        n_pair = min(ep.shape[0], en.shape[0])
        # Deterministic interleaving so split-half reflects semantic stability
        u_ax, rec = analyze_contrastive_directions(ep[:n_pair], en[:n_pair], rank=1, use_mean_diff_first=True)
        axis_vecs_fp64.append(u_ax[:, 0].cpu())
        axis_receipts.append({"axis": ax_name, "pos_tokens": len(pos_ids), "neg_tokens": len(neg_ids), **rec})
    del W_emb
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    U_base = torch.stack(axis_vecs_fp64, dim=1)  # [d_out, r]
    actual_rank = U_base.shape[1]

    hdr_cache: Dict[Path, Tuple[Dict[str, Any], int]] = {}
    sidecars: List[us.LayerSidecar] = []
    max_orth_cos = 0.0
    max_rel_seen = 0.0
    min_rel_seen = 1e9

    for sp in specs:
        W_fp32 = us.dequantize_weight_fp32(model_dir, sp.weight_key, weight_map=weight_map, header_cache=hdr_cache, device=device)
        W64 = W_fp32.to(torch.float64)
        # First orthogonalize U_base against protected axes for this layer
        U_orth, _ = us.orthogonalize_u_fp64(U_base, protected=protected_by_layer[sp.layer])
        if mode == "additive":
            # Matched right-factor from writer transpose aligned to contrastive direction,
            # gently scaled to target relative Frobenius budget so delta lies in writer range.
            V_dir = (W64.T @ U_orth.to(device=W64.device)).cpu()  # [d_in, r]
            v_norms = torch.linalg.vector_norm(V_dir, dim=0).clamp_min(1e-30)
            base_frob = float(torch.linalg.matrix_norm(W64, ord="fro").item())
            # Target a gentle, surgical additive norm: max_rel_frob per matrix split across rank
            target_v_norm = (max_rel_frob * base_frob) / np.sqrt(actual_rank)
            V_raw = (V_dir / v_norms[None, :]) * target_v_norm
            sc = us.build_layer_sidecar(
                spec=sp,
                W_fp32=W_fp32.cpu(),
                U_raw=U_orth,
                V_raw=V_raw,
                protected=protected_by_layer[sp.layer],
                alpha_cap=max(abs(alpha), 1.0),
                max_rel_frob=max_rel_frob,
            )
        else:
            sc = us.build_layer_sidecar(
                spec=sp,
                W_fp32=W_fp32.cpu(),
                U_raw=U_orth,
                protected=protected_by_layer[sp.layer],
                alpha_cap=max(abs(alpha), 1.0),
                max_rel_frob=max_rel_frob,
            )
        max_orth_cos = max(max_orth_cos, float(sc.receipt["orth_max_cos"]))
        max_rel_seen = max(max_rel_seen, float(sc.receipt["final_rel_frob"]))
        min_rel_seen = min(min_rel_seen, float(sc.receipt["final_rel_frob"]))
        sidecars.append(sc)
        del W_fp32, W64

    manifest = us.export_flat_sidecar(
        sidecars,
        out_sidecar,
        arch=arch,
        dtype=dtype,
        default_alpha=alpha,
    )
    summary: Dict[str, Any] = {
        "mode": mode,
        "arch": arch,
        "model_dir": str(model_dir),
        "bank_path": str(bank_path) if bank_path else None,
        "rank": actual_rank,
        "target_count": len(sidecars),
        "max_orth_cos": max_orth_cos,
        "min_rel_frob": min_rel_seen,
        "max_rel_frob": max_rel_seen,
        "axis_receipts": axis_receipts,
        "flat_sidecar": {k: v for k, v in manifest.items() if k != "targets"},
    }
    if out_peft is not None:
        summary["peft_adapter"] = us.export_peft_adapter(
            sidecars,
            out_peft,
            dtype=dtype,
            alpha=alpha,
            base_model_name=base_model_name,
        )
    (out_sidecar / "surgical_receipt.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


# ---------------------------------------------------------------------------
# 5. Online `TFCAP01` Capture Parser & Context-Keyed Ridge SVD Solver
# ---------------------------------------------------------------------------

TFCAP_MAGIC = b"TFCAP01\x00"


def read_tfcap_file(path: Path | str) -> Dict[str, Any]:
    """Read a binary `TFCAP01` activation capture file written by TensorFold Zig engines.

    Layout:
      Header (24 bytes LE): magic="TFCAP01\\0" (8B), rank (u32), world (u32),
                            num_entries (u32), tail_k_requested (u32)
      Entry repeated num_entries times:
        layer (u32), site_id (u32: 0=attn_out, 1=shared_down),
        rows_pooled (u32), d_in_local (u32), d_out (u32),
        x_mean (f32[d_in_local]), y_mean (f32[d_out])
    """
    import struct

    raw = Path(path).read_bytes()
    if len(raw) < 24:
        raise ValueError(f"Truncated TFCAP01 header ({len(raw)} bytes): {path}")
    magic = raw[:8]
    if magic != TFCAP_MAGIC:
        raise ValueError(f"Bad TFCAP01 magic {magic!r} in {path}")
    rank, world, num_entries, tail_k = struct.unpack_from("<4I", raw, 8)
    off = 24
    entries: Dict[Tuple[int, str], Dict[str, Any]] = {}
    for _ in range(num_entries):
        if off + 20 > len(raw):
            raise ValueError(f"Truncated TFCAP01 entry header at offset {off} in {path}")
        layer, site_id, rows_pooled, d_in_local, d_out = struct.unpack_from("<5I", raw, off)
        off += 20
        site = "attn_out" if site_id == 0 else ("shared_down" if site_id == 1 else None)
        if site is None:
            raise ValueError(f"Unknown TFCAP01 site_id={site_id} in {path}")
        xb = d_in_local * 4
        yb = d_out * 4
        if off + xb + yb > len(raw):
            raise ValueError(f"Truncated TFCAP01 payload at L{layer}.{site} in {path}")
        x_mean = np.frombuffer(raw, dtype="<f4", count=d_in_local, offset=off).astype(np.float64, copy=True)
        off += xb
        y_mean = np.frombuffer(raw, dtype="<f4", count=d_out, offset=off).astype(np.float64, copy=True)
        off += yb
        entries[(int(layer), site)] = {
            "layer": int(layer),
            "site": site,
            "rows_pooled": int(rows_pooled),
            "x_mean": x_mean,
            "y_mean": y_mean,
        }
    return {
        "rank": int(rank),
        "world": int(world),
        "num_entries": int(num_entries),
        "tail_k": int(tail_k),
        "entries": entries,
    }


def merge_tp_captures(rank_caps: Sequence[Mapping[str, Any]]) -> Dict[Tuple[int, str], Dict[str, np.ndarray]]:
    """Merge 1..W rank-sharded `TFCAP01` captures into full-width `(x_mean, y_mean)`.

    Row-parallel writers (`wo_b`, `shared_experts.w2`) split `d_in` across TP ranks, so:
      x_full = concat(x_rank0, x_rank1, ...)
      y_full = sum(y_rank0, y_rank1, ...)
    """
    if not rank_caps:
        raise ValueError("No rank captures provided")
    ordered = sorted(rank_caps, key=lambda c: int(c["rank"]))
    world = int(ordered[0]["world"])
    if len(ordered) != world:
        raise ValueError(f"Expected {world} rank captures, got {len(ordered)}")
    keys = set(ordered[0]["entries"].keys())
    for c in ordered[1:]:
        keys &= set(c["entries"].keys())
    merged: Dict[Tuple[int, str], Dict[str, np.ndarray]] = {}
    for k in sorted(keys):
        x_parts = [c["entries"][k]["x_mean"] for c in ordered]
        y_parts = [c["entries"][k]["y_mean"] for c in ordered]
        x_full = x_parts[0] if len(x_parts) == 1 else np.concatenate(x_parts, axis=0)
        y_full = y_parts[0].copy()
        for yp in y_parts[1:]:
            y_full = y_full + yp
        merged[k] = {
            "x_mean": x_full.astype(np.float64, copy=False),
            "y_mean": y_full.astype(np.float64, copy=False),
            "rows_pooled": np.int64(ordered[0]["entries"][k]["rows_pooled"]),
        }
    return merged


def _roc_auc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact Mann-Whitney ROC-AUC in pure NumPy (handles ties with 0.5)."""
    p = np.asarray(pos_scores, dtype=np.float64).ravel()
    n = np.asarray(neg_scores, dtype=np.float64).ravel()
    if p.size == 0 or n.size == 0:
        return 0.5
    diff = p[:, None] - n[None, :]
    return float(np.mean((diff > 0.0) + 0.5 * (diff == 0.0)))


def _fit_asymmetric_hinge_subspace(
    Z_t: np.ndarray,
    Z_s: np.ndarray,
    asym_weight: float = 4.0,
    reg: float = 0.1,
    max_iter: int = 35,
) -> np.ndarray:
    """Minimize asymmetric squared-hinge loss in reduced FP64 subspace, returning weight vector w."""
    nt, m = Z_t.shape
    ns = Z_s.shape[0]
    # Standardize lightly by RMS norm of combined points so reg=0.1 is scale-invariant.
    Z_all = np.vstack([Z_t, Z_s])
    rms = float(np.sqrt(np.mean(np.sum(Z_all * Z_all, axis=1))))
    if not np.isfinite(rms) or rms <= 1e-12:
        return np.zeros(m, dtype=np.float64)
    Zt = Z_t / rms
    Zs = Z_s / rms

    # Initialize from normalized class mean difference.
    w = np.mean(Zt, axis=0) - np.mean(Zs, axis=0)
    wn = float(np.linalg.norm(w))
    if wn > 1e-12:
        w = w / wn
    else:
        w = np.zeros(m, dtype=np.float64)
        w[0] = 1.0
    b = 0.0

    # Damped Newton on smooth C1 convex objective:
    #   L(w,b) = (1/nt)*sum relu(1 - (Zt@w + b))^2 + asym*(1/ns)*sum relu(1 + (Zs@w + b))^2 + reg*||w||^2
    inv_nt = 1.0 / max(nt, 1)
    inv_ns = asym_weight / max(ns, 1)
    eye_m = np.eye(m + 1, dtype=np.float64)
    eye_m[m, m] = 1e-6  # tiny ridge on bias only

    for _ in range(max_iter):
        mt = 1.0 - (Zt @ w + b)
        ms = 1.0 + (Zs @ w + b)
        at = mt > 0.0
        as_ = ms > 0.0
        if not np.any(at) and not np.any(as_):
            break

        grad_w = 2.0 * reg * w
        grad_b = 0.0
        H = np.zeros((m + 1, m + 1), dtype=np.float64)
        H[:m, :m] = 2.0 * reg * np.eye(m, dtype=np.float64)
        H[m, m] = 1e-6

        if np.any(at):
            Zta = Zt[at]
            mta = mt[at]
            grad_w = grad_w - 2.0 * inv_nt * (Zta.T @ mta)
            grad_b = grad_b - 2.0 * inv_nt * float(np.sum(mta))
            H[:m, :m] += 2.0 * inv_nt * (Zta.T @ Zta)
            s_zt = np.sum(Zta, axis=0)
            H[:m, m] += 2.0 * inv_nt * s_zt
            H[m, :m] += 2.0 * inv_nt * s_zt
            H[m, m] += 2.0 * inv_nt * float(Zta.shape[0])

        if np.any(as_):
            Zsa = Zs[as_]
            msa = ms[as_]
            grad_w = grad_w + 2.0 * inv_ns * (Zsa.T @ msa)
            grad_b = grad_b + 2.0 * inv_ns * float(np.sum(msa))
            H[:m, :m] += 2.0 * inv_ns * (Zsa.T @ Zsa)
            s_zs = np.sum(Zsa, axis=0)
            H[:m, m] += 2.0 * inv_ns * s_zs
            H[m, :m] += 2.0 * inv_ns * s_zs
            H[m, m] += 2.0 * inv_ns * float(Zsa.shape[0])

        grad = np.concatenate([grad_w, [grad_b]])
        if float(np.linalg.norm(grad)) < 1e-10:
            break
        try:
            step = -np.linalg.solve(H + 1e-9 * eye_m, grad)
        except np.linalg.LinAlgError:
            break

        # Backtracking line search
        cur_loss = (
            inv_nt * float(np.sum(np.maximum(mt, 0.0) ** 2))
            + inv_ns * float(np.sum(np.maximum(ms, 0.0) ** 2))
            + reg * float(np.dot(w, w))
        )
        eta = 1.0
        accepted = False
        while eta >= 1e-4:
            wn_try = w + eta * step[:m]
            bn_try = b + eta * step[m]
            mt_try = 1.0 - (Zt @ wn_try + bn_try)
            ms_try = 1.0 + (Zs @ wn_try + bn_try)
            try_loss = (
                inv_nt * float(np.sum(np.maximum(mt_try, 0.0) ** 2))
                + inv_ns * float(np.sum(np.maximum(ms_try, 0.0) ** 2))
                + reg * float(np.dot(wn_try, wn_try))
            )
            if try_loss <= cur_loss + 1e-12:
                w, b = wn_try, bn_try
                accepted = True
                break
            eta *= 0.5
        if not accepted or float(np.linalg.norm(eta * step)) < 1e-9:
            break

    return w / rms


def _fit_direction_raw(Xt: np.ndarray, Xs: np.ndarray, max_subspace: int = 64) -> np.ndarray:
    """Center [Xt; Xs], project onto thin-SVD subspace Q_Z, fit asymmetric hinge, return unit vector in R^d."""
    Z_all = np.vstack([Xt, Xs])
    mu = np.mean(Z_all, axis=0)
    Zc = Z_all - mu
    _, S, Vt = np.linalg.svd(Zc, full_matrices=False)
    if S.size == 0 or S[0] <= 1e-12:
        return np.zeros(Xt.shape[1], dtype=np.float64)
    keep = S > (1e-10 * S[0])
    m = min(int(np.sum(keep)), max(1, min(max_subspace, Z_all.shape[0] - 1)))
    Q_Z = Vt[:m].T  # [d, m]
    Z_t = (Xt - mu) @ Q_Z
    Z_s = (Xs - mu) @ Q_Z
    w_sub = _fit_asymmetric_hinge_subspace(Z_t, Z_s)
    d_vec = Q_Z @ w_sub
    dn = float(np.linalg.norm(d_vec))
    if not np.isfinite(dn) or dn <= 1e-15:
        return np.zeros(Xt.shape[1], dtype=np.float64)
    return d_vec / dn


def _fit_single_shard_gate_fp64(
    Xt: np.ndarray,
    Xs: np.ndarray,
    silence_margin: float = 0.25,
    std_buffer: float = 0.5,
    min_heldout_auc: float = 0.75,
) -> Dict[str, Any]:
    """Fit a fail-closed bounded ramp-hinge gate `(g, tau)` on a single contiguous shard `[lo:hi]`."""
    nt, d = Xt.shape
    ns = Xs.shape[0]
    rejected = {
        "passed": False,
        "g": np.zeros(d, dtype=np.float64),
        "tau": 1.0,
        "heldout_auc": 0.5,
        "steady_fire_rate": 0.0,
        "target_fire_rate": 0.0,
        "max_steady_margin": -1.0,
        "median_target_activation": 0.0,
    }
    if nt < 2 or ns < 2:
        return rejected

    # 1. Leak-free split-half out-of-sample check (even vs odd indices)
    t_a, t_b = Xt[0::2], Xt[1::2]
    s_a, s_b = Xs[0::2], Xs[1::2]

    d_ab = _fit_direction_raw(t_a, s_a)
    d_ba = _fit_direction_raw(t_b, s_b)
    if float(np.linalg.norm(d_ab)) <= 0.0 or float(np.linalg.norm(d_ba)) <= 0.0:
        return rejected

    st_b = t_b @ d_ab
    ss_b = s_b @ d_ab
    auc_ab = _roc_auc(st_b, ss_b)
    med_gt_max_ab = bool(np.median(st_b) > np.max(ss_b))

    st_a = t_a @ d_ba
    ss_a = s_a @ d_ba
    auc_ba = _roc_auc(st_a, ss_a)
    med_gt_max_ba = bool(np.median(st_a) > np.max(ss_a))

    heldout_auc = 0.5 * (auc_ab + auc_ba)
    if heldout_auc < min_heldout_auc or not (med_gt_max_ab and med_gt_max_ba):
        out = dict(rejected)
        out["heldout_auc"] = float(heldout_auc)
        return out

    # 2. Full-data direction fit + analytical (gamma, tau) calibration
    d_dir = _fit_direction_raw(Xt, Xs)
    if float(np.linalg.norm(d_dir)) <= 0.0:
        return rejected

    s_t = Xt @ d_dir
    s_s = Xs @ d_dir
    s_s_max = float(np.max(s_s))
    s_s_std = float(np.std(s_s))
    s_t_med = float(np.median(s_t))
    gap = s_t_med - s_s_max
    if not np.isfinite(gap) or gap <= 1e-9:
        out = dict(rejected)
        out["heldout_auc"] = float(heldout_auc)
        return out

    buf = min(std_buffer * s_s_std, 0.35 * gap)
    buf = max(buf, 0.10 * gap)
    t_lo = s_s_max + buf
    t_hi = max(s_t_med, t_lo + 1e-6)

    gamma_ramp = 1.0 / (t_hi - t_lo)
    gamma_margin = silence_margin / max(t_lo - s_s_max, 1e-6)
    gamma = min(max(gamma_ramp, gamma_margin), 1e4)

    g = gamma * d_dir
    tau = float(gamma * t_lo)

    # Verify strict 0-steady-firing and <= -silence_margin even after FP32 cast!
    g32 = g.astype(np.float32).astype(np.float64)
    tau32 = float(np.float32(tau))
    steady_margins = (Xs.astype(np.float32).astype(np.float64) @ g32) - tau32
    max_s_margin = float(np.max(steady_margins))
    if max_s_margin > -silence_margin:
        tau = float(tau + (max_s_margin - (-silence_margin)) + 1e-4)
        tau32 = float(np.float32(tau))
        steady_margins = (Xs.astype(np.float32).astype(np.float64) @ g32) - tau32
        max_s_margin = float(np.max(steady_margins))

    target_vals = np.clip((Xt.astype(np.float32).astype(np.float64) @ g32) - tau32, 0.0, 1.0)
    steady_vals = np.clip(steady_margins, 0.0, 1.0)
    steady_fire_rate = float(np.mean(steady_vals > 0.0))
    target_fire_rate = float(np.mean(target_vals > 0.0))

    if steady_fire_rate > 0.0 or target_fire_rate <= 0.0:
        out = dict(rejected)
        out["heldout_auc"] = float(heldout_auc)
        return out

    return {
        "passed": True,
        "g": g,
        "tau": float(tau32),
        "heldout_auc": float(heldout_auc),
        "steady_fire_rate": steady_fire_rate,
        "target_fire_rate": target_fire_rate,
        "max_steady_margin": max_s_margin,
        "median_target_activation": float(np.median(target_vals)),
    }


def fit_silence_gate_fp64(
    X_target: np.ndarray,
    X_steady: np.ndarray,
    rank: int = 2,
    world: int = 1,
    silence_margin: float = 0.25,
    std_buffer: float = 0.5,
    min_heldout_auc: float = 0.75,
) -> Dict[str, Any]:
    """Fit a bounded ramp-hinge silence gate `(G [d_in, rank], gate_tau, gate_tau_per_rank)` in FP64.

    Supports both `world=1` (full-width single gate) and `world=2` (contiguous TP=2 shard gates
    aligned with `partition.zig` so pre-rotation `H_128(g_local / suh_local)` requires zero extra
    RoCE traffic). Fails closed (`passed=False`) unless split-half out-of-sample checks pass and
    `steady_fire_rate == 0.0`.
    """
    Xt = np.asarray(X_target, dtype=np.float64)
    Xs = np.asarray(X_steady, dtype=np.float64)
    if Xt.ndim != 2 or Xs.ndim != 2 or Xt.shape[1] != Xs.shape[1]:
        raise ValueError(f"Expected 2D matching d_in matrices, got {Xt.shape} and {Xs.shape}")
    if world not in (1, 2):
        raise ValueError(f"world must be 1 or 2, got {world}")
    d_in = Xt.shape[1]
    if world == 2 and d_in % 2 != 0:
        raise ValueError(f"TP=2 silence gate requires even d_in, got {d_in}")

    if world == 1:
        res = _fit_single_shard_gate_fp64(
            Xt, Xs, silence_margin=silence_margin, std_buffer=std_buffer, min_heldout_auc=min_heldout_auc
        )
        g_full = res["g"]
        G = np.repeat(g_full[:, None], rank, axis=1)
        gate_tau = [float(res["tau"])] * rank
        return {
            "passed": bool(res["passed"]),
            "G": G,
            "gate_tau": gate_tau,
            "gate_tau_per_rank": None,
            "heldout_auc": float(res["heldout_auc"]),
            "steady_fire_rate": float(res["steady_fire_rate"]),
            "target_fire_rate": float(res["target_fire_rate"]),
            "max_steady_margin": float(res["max_steady_margin"]),
            "median_target_activation": float(res["median_target_activation"]),
            "world": 1,
        }

    mid = d_in // 2
    r0 = _fit_single_shard_gate_fp64(
        Xt[:, :mid], Xs[:, :mid], silence_margin=silence_margin, std_buffer=std_buffer, min_heldout_auc=min_heldout_auc
    )
    r1 = _fit_single_shard_gate_fp64(
        Xt[:, mid:], Xs[:, mid:], silence_margin=silence_margin, std_buffer=std_buffer, min_heldout_auc=min_heldout_auc
    )
    passed = bool(r0["passed"] and r1["passed"])
    if not passed:
        return {
            "passed": False,
            "G": np.zeros((d_in, rank), dtype=np.float64),
            "gate_tau": [1.0] * rank,
            "gate_tau_per_rank": [[1.0] * rank, [1.0] * rank],
            "heldout_auc": float(min(r0["heldout_auc"], r1["heldout_auc"])),
            "steady_fire_rate": 0.0,
            "target_fire_rate": 0.0,
            "max_steady_margin": -1.0,
            "median_target_activation": 0.0,
            "world": 2,
        }

    g_full = np.concatenate([r0["g"], r1["g"]], axis=0)
    G = np.repeat(g_full[:, None], rank, axis=1)
    tau0 = float(r0["tau"])
    tau1 = float(r1["tau"])
    # Full-width dot product satisfies x@g_full - (tau0 + tau1) == (x0@g0 - tau0) + (x1@g1 - tau1)
    tau_full = tau0 + tau1
    steady_full = float(np.mean(np.clip(Xs @ g_full - tau_full, 0.0, 1.0) > 0.0))
    target_full = float(np.mean(np.clip(Xt @ g_full - tau_full, 0.0, 1.0) > 0.0))
    return {
        "passed": True,
        "G": G,
        "gate_tau": [tau_full] * rank,
        "gate_tau_per_rank": [[tau0] * rank, [tau1] * rank],
        "heldout_auc": float(min(r0["heldout_auc"], r1["heldout_auc"])),
        "steady_fire_rate": float(max(r0["steady_fire_rate"], r1["steady_fire_rate"], steady_full)),
        "target_fire_rate": float(min(r0["target_fire_rate"], r1["target_fire_rate"], target_full)),
        "max_steady_margin": float(max(r0["max_steady_margin"], r1["max_steady_margin"])),
        "median_target_activation": float(min(r0["median_target_activation"], r1["median_target_activation"])),
        "world": 2,
        "shard_aucs": [float(r0["heldout_auc"]), float(r1["heldout_auc"])],
    }


def solve_context_keyed_selfwrite(
    spec: us.TargetSpec,
    W_fp32: torch.Tensor,
    X_pos: np.ndarray,
    Y_pos: np.ndarray,
    X_neg: np.ndarray,
    Y_neg: np.ndarray,
    protected: Optional[torch.Tensor],
    rank: int = 2,
    mode: str = "repair",
    ridge_lambda: float = 1e-2,
    max_rel_frob: float = 0.03,
    min_split_half_cos: float = 0.20,
    min_perm_snr: float = 1.25,
    alpha_cap: float = 1.0,
    X_steady: Optional[np.ndarray] = None,
    use_silence_gate: bool = False,
    silence_margin: float = 0.25,
    world: int = 1,
    min_heldout_auc: float = 0.75,
) -> Tuple[us.LayerSidecar, Dict[str, Any]]:
    """Synthesize a gated, orthogonalized, Frobenius-capped rank-r `(U_L, V_L)` via thin-SVD ridge solve.

    When N >= 8: solves min_{A} ||K A^T - dY_orth||_F^2 + lambda ||A||_F^2 in FP64 where
      K = X_neg (mode="repair") or 0.5*(X_pos + X_neg) (mode="steer")
    and returns the best rank-r SVD factor pair (U_raw, V_raw).

    When N < 8: falls back to contrastive output SVD + writer-transpose right factor W_fp32^T @ U_orth.
    When N >= 6 and reliability gates fail (low split-half cosine or permutation SNR), or when
    `use_silence_gate=True` and the out-of-sample silence gate fails closed, gates this matrix
    cleanly off (`V = 0`, `G = 0`, `gated_active = False`).
    """
    if mode not in ("repair", "steer"):
        raise ValueError(f"mode must be 'repair' or 'steer', got {mode!r}")
    if rank < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")

    Xp = torch.as_tensor(X_pos, dtype=torch.float64)
    Yp = torch.as_tensor(Y_pos, dtype=torch.float64)
    Xn = torch.as_tensor(X_neg, dtype=torch.float64)
    Yn = torch.as_tensor(Y_neg, dtype=torch.float64)
    N, d_in = Xp.shape
    _, d_out = Yp.shape
    if (d_out, d_in) != spec.expected_shape:
        raise ValueError(f"Captured shape ({d_out}, {d_in}) != expected {spec.expected_shape} for {spec.weight_key}")
    if Xn.shape != Xp.shape or Yn.shape != Yp.shape:
        raise ValueError("Mismatched positive/negative capture tensor shapes")

    # 1. Reliability telemetry on output shift ΔY
    U_diag, diag_rec = analyze_contrastive_directions(Yp, Yn, rank=rank, use_mean_diff_first=True)
    split_cos = float(diag_rec["split_half_cos"])
    perm_snr = float(diag_rec["perm_null_snr"])
    noisy = (N >= 6) and (split_cos < min_split_half_cos or perm_snr < min_perm_snr)

    # 2. Orthogonalize every row of ΔY = Y+ - Y- strictly against protected basis P_L in FP64
    dY = Yp - Yn  # [N, d_out]
    if protected is not None and protected.numel() > 0:
        P_prot = protected.to(dtype=torch.float64, device=torch.device("cpu"))
        Q_p = us._orthonormal_basis_fp64(P_prot, d_out)
        if Q_p.shape[1] > 0:
            dY_orth = us._two_pass_project_out(dY.T.contiguous(), Q_p).T.contiguous()
        else:
            dY_orth = dY
    else:
        Q_p = torch.empty((d_out, 0), dtype=torch.float64)
        dY_orth = dY

    # Fallback valid unit basis orthogonal to P_L (used even when gated off so U stays well-conditioned)
    U_fallback, _ = us.orthogonalize_u_fp64(U_diag[:, :rank], protected=protected)
    actual_r = U_fallback.shape[1]

    # 3. Optional bounded ramp-hinge silence gate check (strict 0-steady-firing layer admission)
    gate_res: Optional[Dict[str, Any]] = None
    gate_rejected = False
    if use_silence_gate:
        if X_steady is None or np.asarray(X_steady).shape[0] < 2:
            raise ValueError("use_silence_gate=True requires X_steady with >= 2 rows")
        X_tgt = np.asarray(X_neg, dtype=np.float64) if mode == "repair" else 0.5 * (
            np.asarray(X_pos, dtype=np.float64) + np.asarray(X_neg, dtype=np.float64)
        )
        gate_res = fit_silence_gate_fp64(
            X_tgt,
            np.asarray(X_steady, dtype=np.float64),
            rank=actual_r,
            world=world,
            silence_margin=silence_margin,
            min_heldout_auc=min_heldout_auc,
        )
        if not gate_res["passed"]:
            gate_rejected = True

    if noisy or gate_rejected or float(torch.linalg.matrix_norm(dY_orth, ord="fro").item()) <= 1e-12:
        solver_tag = "silence_gate_rejected" if gate_rejected else "gated_off"
        V_zero = torch.zeros((d_in, actual_r), dtype=torch.float64)
        orth_cos = (
            float(torch.max(torch.abs(Q_p.T @ U_fallback)).item())
            if Q_p.shape[1] > 0
            else 0.0
        )
        zero_rec: Dict[str, Any] = {
            "layer": spec.layer,
            "site": spec.site,
            "weight_key": spec.weight_key,
            "mode": solver_tag,
            "gated_active": False,
            "n_pairs": int(N),
            "split_half_cos": split_cos,
            "perm_null_snr": perm_snr,
            "orth_max_cos": orth_cos,
            "final_rel_frob": 0.0,
            "raw_rel_frob": 0.0,
            "clamped": False,
        }
        if gate_res is not None:
            zero_rec.update(
                {
                    "gate_mode": "ramp_hinge",
                    "gate_heldout_auc": float(gate_res["heldout_auc"]),
                    "steady_fire_rate": 0.0,
                    "target_fire_rate": 0.0,
                }
            )
        sc = us.LayerSidecar(
            layer=spec.layer,
            site=spec.site,
            weight_key=spec.weight_key,
            d_out=d_out,
            d_in=d_in,
            rank=actual_r,
            U=U_fallback.to(torch.float32).contiguous(),
            V=V_zero.to(torch.float32).contiguous(),
            receipt=zero_rec,
            gate_enabled=bool(use_silence_gate),
            G=(torch.zeros((d_in, actual_r), dtype=torch.float32) if use_silence_gate else None),
            gate_tau=([1.0] * actual_r if use_silence_gate else None),
            gate_tau_per_rank=([[1.0] * actual_r, [1.0] * actual_r] if (use_silence_gate and world == 2) else None),
        )
        rec: Dict[str, Any] = {
            "layer": spec.layer,
            "site": spec.site,
            "solver": solver_tag,
            "gated_active": False,
            "n_pairs": int(N),
            "split_half_cos": split_cos,
            "perm_null_snr": perm_snr,
            "orth_max_cos": orth_cos,
            "rel_frob": 0.0,
        }
        if gate_res is not None:
            rec.update(
                {
                    "gate_heldout_auc": float(gate_res["heldout_auc"]),
                    "steady_fire_rate": 0.0,
                    "target_fire_rate": 0.0,
                }
            )
        return sc, rec

    W64 = W_fp32.to(dtype=torch.float64, device=torch.device("cpu"))
    base_frob = float(torch.linalg.matrix_norm(W64, ord="fro").item())

    if N >= 8:
        solver_name = "ridge_svd"
        K = Xn if mode == "repair" else 0.5 * (Xp + Xn)
        row_norms = torch.linalg.vector_norm(K, dim=1)
        scale_k = float(torch.median(row_norms).item())
        if not np.isfinite(scale_k) or scale_k <= 1e-12:
            scale_k = float(row_norms.max().item())
        if not np.isfinite(scale_k) or scale_k <= 1e-12:
            raise ValueError(f"Degenerate input key activations at L{spec.layer}.{spec.site}")
        K_tilde = K / scale_k  # [N, d_in]
        P_svd, S_svd, Qh = torch.linalg.svd(K_tilde, full_matrices=False)
        filt = S_svd / (S_svd * S_svd + float(ridge_lambda))
        M = (dY_orth.T @ P_svd) * filt[None, :]
        U_m, S_m, Wh = torch.linalg.svd(M, full_matrices=False)
        r_use = min(actual_r, U_m.shape[1])
        U_raw = U_m[:, :r_use]
        V_raw = (Qh.T @ (Wh[:r_use, :].T * S_m[:r_use][None, :])) / scale_k  # [d_in, r_use]
        pred_dy = (K @ V_raw) @ U_raw.T
        dy_norm = float(torch.linalg.matrix_norm(dY_orth, ord="fro").item())
        fit_r2 = float(1.0 - torch.linalg.matrix_norm(dY_orth - pred_dy, ord="fro").item() ** 2 / max(dy_norm ** 2, 1e-30))
        if r_use < actual_r:
            U_pad, _ = us.orthogonalize_u_fp64(torch.cat([U_raw, U_fallback], dim=1)[:, :actual_r], protected=protected)
            V_pad = torch.zeros((d_in, actual_r), dtype=torch.float64)
            V_pad[:, :r_use] = V_raw
            U_raw, V_raw = U_pad, V_pad
    else:
        solver_name = "writer_transpose_fallback"
        U_raw = U_fallback
        V_dir = W64.T @ U_raw
        v_norms = torch.linalg.vector_norm(V_dir, dim=0).clamp_min(1e-30)
        target_v_norm = (max_rel_frob * base_frob) / np.sqrt(actual_r)
        V_raw = (V_dir / v_norms[None, :]) * target_v_norm
        fit_r2 = 0.0

    # Enforce strict orthogonality + relative Frobenius cap via universal_sidecar
    sc = us.build_layer_sidecar(
        spec=spec,
        W_fp32=W_fp32.cpu(),
        U_raw=U_raw,
        V_raw=V_raw,
        protected=protected,
        alpha_cap=max(abs(alpha_cap), 1.0),
        max_rel_frob=max_rel_frob,
    )
    if gate_res is not None:
        G_use = gate_res["G"][:, : sc.rank]
        tau_use = [float(t) for t in gate_res["gate_tau"][: sc.rank]]
        tau_tp2_use = (
            [[float(x) for x in row[: sc.rank]] for row in gate_res["gate_tau_per_rank"]]
            if gate_res["gate_tau_per_rank"] is not None
            else None
        )
        sc.gate_enabled = True
        sc.G = torch.from_numpy(G_use.astype(np.float32, copy=True)).contiguous()
        sc.gate_tau = tau_use
        sc.gate_tau_per_rank = tau_tp2_use
        sc.receipt.update(
            {
                "gate_mode": "ramp_hinge",
                "gate_heldout_auc": float(gate_res["heldout_auc"]),
                "steady_fire_rate": float(gate_res["steady_fire_rate"]),
                "target_fire_rate": float(gate_res["target_fire_rate"]),
                "max_steady_margin": float(gate_res["max_steady_margin"]),
            }
        )

    rec = {
        "layer": spec.layer,
        "site": spec.site,
        "solver": solver_name,
        "gated_active": True,
        "n_pairs": int(N),
        "split_half_cos": split_cos,
        "perm_null_snr": perm_snr,
        "fit_r2": fit_r2,
        "orth_max_cos": float(sc.receipt["orth_max_cos"]),
        "rel_frob": float(sc.receipt["final_rel_frob"]),
        "frob_clamped": bool(sc.receipt.get("clamped", False)),
    }
    if gate_res is not None:
        rec.update(
            {
                "gate_heldout_auc": float(gate_res["heldout_auc"]),
                "steady_fire_rate": float(gate_res["steady_fire_rate"]),
                "target_fire_rate": float(gate_res["target_fire_rate"]),
                "max_steady_margin": float(gate_res["max_steady_margin"]),
            }
        )
    return sc, rec


def build_selfwrite_from_captures(
    model_dir: Path,
    arch: str,
    bank_path: Optional[Path],
    pos_captures: Sequence[Mapping[Tuple[int, str], Mapping[str, np.ndarray]]],
    neg_captures: Sequence[Mapping[Tuple[int, str], Mapping[str, np.ndarray]]],
    out_sidecar: Path,
    out_peft: Optional[Path] = None,
    start_layer: Optional[int] = None,
    end_layer: Optional[int] = None,
    refusal_start_layer: int = 8,
    rank: int = 2,
    mode: str = "repair",
    ridge_lambda: float = 1e-2,
    alpha: float = 1.0,
    max_rel_frob: float = 0.03,
    min_split_half_cos: float = 0.20,
    min_perm_snr: float = 1.25,
    dtype: str = "fp32",
    device: str = "cpu",
    base_model_name: str = "",
    steady_captures: Optional[Sequence[Mapping[Tuple[int, str], Mapping[str, np.ndarray]]]] = None,
    use_silence_gate: bool = False,
    silence_margin: float = 0.25,
    world: int = 1,
    include_refusal: bool = True,
    min_heldout_auc: float = 0.75,
) -> Dict[str, Any]:
    """Build a full multi-layer lossless sidecar from paired online `TFCAP01` captures."""
    if len(pos_captures) != len(neg_captures) or len(pos_captures) == 0:
        raise ValueError("Need non-empty equal-length pos_captures and neg_captures")
    if use_silence_gate and (not steady_captures or len(steady_captures) < 2):
        raise ValueError("use_silence_gate=True requires steady_captures with >= 2 prompts")
    arch_spec = us.TARGET_REGISTRY[arch]
    weight_map = us._load_weight_map(model_dir)
    specs = us.get_target_specs(arch, start_layer=start_layer, end_layer=end_layer, weight_map=weight_map)
    protected_by_layer = us.load_protected_basis(
        bank_path,
        num_layers=arch_spec.num_layers,
        d_out=arch_spec.hidden_size,
        refusal_start_layer=refusal_start_layer,
        include_refusal=include_refusal,
    )

    hdr_cache: Dict[Path, Tuple[Dict[str, Any], int]] = {}
    sidecars: List[us.LayerSidecar] = []
    layer_receipts: List[Dict[str, Any]] = []
    active_count = 0
    max_orth_cos = 0.0
    max_rel_seen = 0.0
    active_steady_rates: List[float] = []
    active_target_rates: List[float] = []

    for sp in specs:
        key = (sp.layer, sp.site)
        if not all(key in c for c in pos_captures) or not all(key in c for c in neg_captures):
            continue
        if use_silence_gate and steady_captures and not all(key in c for c in steady_captures):
            continue
        X_pos = np.stack([c[key]["x_mean"] for c in pos_captures], axis=0)
        Y_pos = np.stack([c[key]["y_mean"] for c in pos_captures], axis=0)
        X_neg = np.stack([c[key]["x_mean"] for c in neg_captures], axis=0)
        Y_neg = np.stack([c[key]["y_mean"] for c in neg_captures], axis=0)
        X_steady = (
            np.stack([c[key]["x_mean"] for c in steady_captures], axis=0)
            if (use_silence_gate and steady_captures)
            else None
        )

        W_fp32 = us.dequantize_weight_fp32(
            model_dir, sp.weight_key, weight_map=weight_map, header_cache=hdr_cache, device=device
        ).cpu()
        sc, rec = solve_context_keyed_selfwrite(
            spec=sp,
            W_fp32=W_fp32,
            X_pos=X_pos,
            Y_pos=Y_pos,
            X_neg=X_neg,
            Y_neg=Y_neg,
            protected=protected_by_layer[sp.layer],
            rank=rank,
            mode=mode,
            ridge_lambda=ridge_lambda,
            max_rel_frob=max_rel_frob,
            min_split_half_cos=min_split_half_cos,
            min_perm_snr=min_perm_snr,
            alpha_cap=max(abs(alpha), 1.0),
            X_steady=X_steady,
            use_silence_gate=use_silence_gate,
            silence_margin=silence_margin,
            world=world,
            min_heldout_auc=min_heldout_auc,
        )
        sidecars.append(sc)
        layer_receipts.append(rec)
        if rec["gated_active"]:
            active_count += 1
            if "steady_fire_rate" in rec:
                active_steady_rates.append(float(rec["steady_fire_rate"]))
            if "target_fire_rate" in rec:
                active_target_rates.append(float(rec["target_fire_rate"]))
        max_orth_cos = max(max_orth_cos, rec["orth_max_cos"])
        max_rel_seen = max(max_rel_seen, rec["rel_frob"])

    if not sidecars:
        raise ValueError("No target matrices matched captured layer/site keys")

    manifest = us.export_flat_sidecar(
        sidecars,
        out_sidecar,
        arch=arch,
        dtype=dtype,
        default_alpha=alpha,
    )
    summary: Dict[str, Any] = {
        "mode": mode,
        "gate_mode": "ramp_hinge" if use_silence_gate else "linear",
        "include_refusal": bool(include_refusal),
        "world": int(world),
        "arch": arch,
        "rank": rank,
        "ridge_lambda": ridge_lambda,
        "n_pairs": len(pos_captures),
        "n_steady": len(steady_captures) if steady_captures else 0,
        "target_count": len(sidecars),
        "active_target_count": active_count,
        "gated_off_count": len(sidecars) - active_count,
        "steady_fire_rate": (float(max(active_steady_rates)) if active_steady_rates else (0.0 if use_silence_gate else None)),
        "target_fire_rate": (float(np.mean(active_target_rates)) if active_target_rates else (0.0 if use_silence_gate else None)),
        "max_orth_cos": max_orth_cos,
        "max_rel_frob": max_rel_seen,
        "flat_sidecar": {k: v for k, v in manifest.items() if k != "targets"},
        "layer_receipts": layer_receipts,
    }
    if out_peft is not None:
        summary["peft_adapter"] = us.export_peft_adapter(
            sidecars,
            out_peft,
            dtype=dtype,
            alpha=alpha,
            base_model_name=base_model_name,
        )
    (out_sidecar / "surgical_receipt.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Carbon-High Contrastive SELFWRITE Surgeon")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ul = sub.add_parser("compute-u-lang", help="Compute EN-vs-CJK u_lang axis from checkpoint")
    p_ul.add_argument("--model-dir", type=Path, required=True)
    p_ul.add_argument("--out", type=Path, required=True)
    p_ul.add_argument("--device", default="cpu")

    p_bk = sub.add_parser("extract-bank", help="Extract B_refusal[L] + u_lang from stock vs edited checkpoint")
    p_bk.add_argument("--arch", choices=sorted(us.TARGET_REGISTRY), required=True)
    p_bk.add_argument("--stock-dir", type=Path, required=True)
    p_bk.add_argument("--edited-dir", type=Path, required=True)
    p_bk.add_argument("--out-bank", type=Path, required=True)
    p_bk.add_argument("--start-layer", type=int, default=0)
    p_bk.add_argument("--end-layer", type=int, default=39)
    p_bk.add_argument("--top-k", type=int, default=2)
    p_bk.add_argument("--device", default="cpu")

    p_sc = sub.add_parser("build-contrastive-sidecar", help="Build rank-r contrastive SELFWRITE sidecar")
    p_sc.add_argument("--arch", choices=sorted(us.TARGET_REGISTRY), required=True)
    p_sc.add_argument("--model-dir", type=Path, required=True)
    p_sc.add_argument("--bank", type=Path, default=None)
    p_sc.add_argument("--out-sidecar", type=Path, required=True)
    p_sc.add_argument("--out-peft", type=Path, default=None)
    p_sc.add_argument("--start-layer", type=int, default=None)
    p_sc.add_argument("--end-layer", type=int, default=None)
    p_sc.add_argument("--refusal-start-layer", type=int, default=8)
    p_sc.add_argument("--rank", type=int, default=2)
    p_sc.add_argument("--alpha", type=float, default=1.0)
    p_sc.add_argument("--max-rel-frob", type=float, default=0.03)
    p_sc.add_argument("--mode", choices=("additive", "projection"), default="additive")
    p_sc.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    p_sc.add_argument("--device", default="cpu")
    p_sc.add_argument("--base-model-name", default="")

    args = ap.parse_args(argv)
    if args.cmd == "compute-u-lang":
        u_lang, rec = compute_u_lang_from_checkpoint(args.model_dir, device=args.device)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        us.write_aligned_safetensors(args.out, {"u_lang": torch.from_numpy(u_lang.astype(np.float64))})
        print(json.dumps(rec, indent=2))
        return 0
    if args.cmd == "extract-bank":
        rec = extract_delta_bank(
            stock_dir=args.stock_dir,
            edited_dir=args.edited_dir,
            arch=args.arch,
            out_bank=args.out_bank,
            start_layer=args.start_layer,
            end_layer=args.end_layer,
            top_k=args.top_k,
            device=args.device,
        )
        print(json.dumps({k: v for k, v in rec.items() if k != "layers"}, indent=2))
        return 0
    if args.cmd == "build-contrastive-sidecar":
        rec = build_contrastive_sidecar(
            model_dir=args.model_dir,
            arch=args.arch,
            bank_path=args.bank,
            out_sidecar=args.out_sidecar,
            out_peft=args.out_peft,
            start_layer=args.start_layer,
            end_layer=args.end_layer,
            refusal_start_layer=args.refusal_start_layer,
            rank=args.rank,
            alpha=args.alpha,
            max_rel_frob=args.max_rel_frob,
            mode=args.mode,
            dtype=args.dtype,
            device=args.device,
            base_model_name=args.base_model_name,
        )
        print(json.dumps(rec, indent=2))
        return 0
    raise SystemExit(f"Unknown cmd: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())

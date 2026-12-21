#!/usr/bin/env python3
"""Quickstart demo: build a synthetic low-rank style sidecar and sweep alpha.

Runs completely on CPU without GPU, model weights, or external datasets.
Exports a 256-byte-aligned flat `sidecar.safetensors` + `sidecar.json` +
`alpha.txt` directory compatible with TensorFold's `TF_FLASHNEXT_SIDECAR_PATH`.

Usage:
    python3 sidecar/demo_sidecar_quickstart.py --out-dir /tmp/demo_sidecar
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import universal_sidecar as us


def build_demo_sidecar(out_dir: Path, rank: int = 2, start_layer: int = 8, end_layer: int = 11) -> dict:
    """Create a neutral synthetic capability/style sidecar for Qwen4-35B-A3B layouts."""
    torch.manual_seed(42)
    d_out = 2048
    # Synthetic protected language axis (arbitrary unit vector for demonstration)
    u_lang = torch.randn(d_out, dtype=torch.float64)
    u_lang = u_lang / torch.linalg.vector_norm(u_lang)

    sidecars = []
    for layer in range(start_layer, end_layer + 1):
        site_key = (
            f"model.language_model.layers.{layer}.self_attn.o_proj.weight"
            if layer % 4 == 3
            else f"model.language_model.layers.{layer}.linear_attn.out_proj.weight"
        )
        d_in = 4096 if layer % 4 == 3 else 4096
        w_synth = torch.randn(d_out, d_in, dtype=torch.float32) * 0.02
        spec = us.TargetSpec(
            layer=layer,
            site="attn_out",
            weight_key=site_key,
            expected_shape=(d_out, d_in),
        )
        u_raw = torch.randn(d_out, rank, dtype=torch.float64)
        v_raw = torch.randn(d_in, rank, dtype=torch.float64) * 1e-4
        sc = us.build_layer_sidecar(
            spec,
            w_synth,
            u_raw,
            V_raw=v_raw,
            u_lang=u_lang,
            alpha_cap=1.0,
            max_rel_frob=0.02,
        )
        sidecars.append(sc)

    manifest = us.export_flat_sidecar(
        sidecars,
        out_dir,
        arch="qwen4_moe",
        dtype="fp32",
        default_alpha=0.0,
    )
    return manifest


def demo_alpha_hot_swap(out_dir: Path, alphas: list[float]) -> None:
    """Demonstrate atomic alpha hot-swap without modifying the base model."""
    alpha_file = out_dir / "alpha.txt"
    for alpha in alphas:
        tmp = alpha_file.with_suffix(".txt.tmp")
        tmp.write_text(f"{alpha:.4f}\n", encoding="utf-8")
        tmp.replace(alpha_file)
        print(f"  [alpha sweep] set {alpha_file.name} = {alpha_file.read_text(encoding='utf-8').strip()}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Synthetic sidecar quickstart + alpha sweep demo")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/levier_demo_sidecar"))
    ap.add_argument("--rank", type=int, default=2)
    args = ap.parse_args()

    manifest = build_demo_sidecar(args.out_dir, rank=args.rank)
    size_kib = manifest["safetensors_bytes"] / 1024.0
    print(f"Exported synthetic sidecar to {args.out_dir}")
    print(f"  targets : {manifest['target_count']}")
    print(f"  size    : {size_kib:.1f} KiB (256-byte aligned safetensors)")
    print("Running hot-swap alpha sweep:")
    demo_alpha_hot_swap(args.out_dir, [0.0, 0.25, 0.5, 1.0, 0.0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

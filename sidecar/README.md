# Open-Source `SELFWRITE` Low-Rank Sidecar Surgeon

This directory contains the Apache-2.0 `SELFWRITE` lossless low-rank sidecar toolchain for **TensorFold** (`Qwen4-35B-A3B` and `DeepSeek V4.1`):

- `universal_sidecar.py` — FP64 Gram-Schmidt orthogonalization against protected axes (`< 1e-12` cosine leakage), Frobenius-norm clamping, 256-byte-aligned flat `sidecar.safetensors` export, and optional PEFT LoRA export.
- `selfwrite_surgeon.py` — Contrastive low-rank sidecar extraction and ridge fitting with silence-gate checks.
- `sidecar_ctl.py` — Local HTTP control daemon (`127.0.0.1:8890`) for the 4-slot GPU sidecar bank, live `alpha` hot-swapping, and `TFCAP01` capture control.
- `demo_sidecar_quickstart.py` — CPU-only synthetic example generating a clean low-rank capability/style sidecar and performing an atomic `alpha` sweep.
- `tests/` — CPU-only unit test suite (`pytest sidecar/tests -q`, zero GPU or weights required).

> **Zero-pickle format**: This public release uses `.safetensors` exclusively for sidecars and protected basis banks. No model weights, pre-built adapters, or private banks are bundled.

## Quickstart (CPU-only)

```bash
python3 sidecar/demo_sidecar_quickstart.py --out-dir /tmp/demo_sidecar
python3 -m pytest sidecar/tests -q
```

## Live Hot-Swap with TensorFold

Start `./start.sh` with a sidecar directory mounted read-only:

```bash
SIDECAR_PATH=/tmp/demo_sidecar SIDECAR_ALPHA=0.0 ./start.sh restart
```

Update `alpha` on the fly without reloading the 75.45 GB base model:

```bash
printf '1.0\n' > /tmp/demo_sidecar/alpha.txt
```

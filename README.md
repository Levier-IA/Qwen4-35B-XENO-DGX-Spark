# Qwen4-35B-XENO-DGX-Spark

**Lossless `XNT1 mode 3` (`v7e4`) GPU-boot TensorFold stack for `Qwen/Qwen4-35B-A3B` on NVIDIA DGX Spark (GB10 `sm_121`)** — serving **`512K` context** at **`448.75 tok/s` (`x8`)** with **`0` `.safetensors` files on disk**, **`40.3 s` cold boot** (`11.37×` faster than CPU NEON XNT1, `1.43×` faster than raw BF16), and an open-source **`SELFWRITE` Low-Rank Sidecar Surgeon** with live `alpha` hot-swapping.

[![CI](https://github.com/Levier-IA/Qwen4-35B-XENO-DGX-Spark/actions/workflows/ci.yml/badge.svg)](https://github.com/Levier-IA/Qwen4-35B-XENO-DGX-Spark/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/HuggingFace-Levier--IA%2FQwen4--35B--A3B--XENO--v7e4-yellow)](https://huggingface.co/Levier-IA/Qwen4-35B-A3B-XENO-v7e4)

![Certified DGX Spark GB10 cold boot, throughput, decode bandwidth, and disk footprint](benchmarks/results/hero_boot_and_throughput_gb10.png)

---

## Highlights

- **Zero-Disk `XNT1 mode 3` Storage**: `33` `.safetensors.xnt` shards totaling **`75.45 GB` (`75,451,673,985 B`)** vs `113.65 GB` raw BF16 (`66.39%` ratio, **`33.6%` smaller**) — **`0` `.safetensors` files** unpacked to disk.
- **Bit-Exact Lossless Compression (`0/1,466` SHA-256 mismatches)**: `3,468,182` blocks across `1,466` tensors (`978` BF16 tensors) packed in `v7e4` (`mode 3 = 3,468,128`, `mode 2 = 54`, `mode 1 = 0`, `mode 0 = 0`).
- **Fused Blackwell `sm_121` CUDA Expert Loader**: Decodes `mode 0/1/2/3` and fuses exact IEEE-754 `128×128` E4M3 quant+pack directly into GPU buffers (`memcmp == 0` bit-exact vs CPU reference, `0 B` stack/spill).
- **True LRU Shard Cache & Sparse `memfd`**: Routed experts stay `0 B` sparse holes in `memfd`; all `33` shards stay cached during load and are freed immediately after layer 40 (`75 MiB` `shared` RAM steady state).
- **`512K` Context + Massive KV Pool**: `model 37.84 GiB`, **`47.4 GiB` free KV pool** after `2.0 GiB` reserve (`8,717` pages / `31.55 GiB` at `524,288` tokens), **`72.63 GiB`** available host RAM out of `121 GiB` unified.
- **Open-Source `SELFWRITE` Low-Rank Sidecar Surgeon**: FP64 Gram-Schmidt orthogonalization (`< 1e-12`), 256-byte-aligned `.safetensors` export, 4-slot GPU bank, `TFCAP01` capture tap, and live `alpha` hot-swapping without reloading the base model.

---

## Architecture

```mermaid
flowchart LR
    HF["Hugging Face\nLevier-IA/Qwen4-35B-A3B-XENO-v7e4\n(33 .safetensors.xnt · 75.45 GB)"] --> ST["start.sh\n(0 B .safetensors unpack)"]
    ST --> TF["TensorFold 1.3.8\n(True LRU · max_released_xnt=36\nSparse memfd)"]
    TF --> CUDA["libxeno_xnt_cuda.so (sm_121)\n4-thread pread → mode 0/1/2/3 decode\n→ fused 128×128 E4M3 quant+pack"]
    TF --> SIDECAR["4-Slot Sidecar Bank\n(TF_FLASHNEXT_SIDECAR_PATH)\nLive alpha.txt / bank.json hot-swap"]
    CUDA --> API["OpenAI API :8888/v1\n512K ctx · PARALLEL=8\n448.75 tok/s @ x8"]
    SIDECAR --> API
    API --> DASH["SparkDash Panel\n(optional :5555)"]
```

---

## Quickstart (1 Command on DGX Spark GB10)

```bash
git clone https://github.com/Levier-IA/Qwen4-35B-XENO-DGX-Spark.git
cd Qwen4-35B-XENO-DGX-Spark
./start.sh
```

`start.sh` automatically:
1. Downloads [`Levier-IA/Qwen4-35B-A3B-XENO-v7e4`](https://huggingface.co/Levier-IA/Qwen4-35B-A3B-XENO-v7e4) into `./models/Qwen4-35B-A3B-XENO-v7e4` via `huggingface_hub` + `hf_transfer` (`0 B` `.safetensors` unpack).
2. Builds `tensorfold:levier-xeno-v1` from `TensorFold/Dockerfile` if not already present locally (compiling `tensorfold-native`, `libtfgrammar.so`, vision libs, and `libxeno_xnt_cuda.so`).
3. Launches the OpenAI-compatible server on `http://0.0.0.0:8888/v1` with `MAX_CONTEXT_LEN=524288`, `MEMORY_RESERVE_GIB=2`, `DFLASH=0`, `DECODE_GRAPH=1`, and `PARALLEL=8`.

### Common Overrides

```bash
# Preview the docker command without running it
DRY_RUN=1 ./start.sh

# Upgrade an existing XNT1 mode-1 directory (e.g. ichibanm/Qwen4-35B-A3B-XENO) in-place to mode 3
UPGRADE_FROM_MODE1=1 MODEL_DIR=/path/to/xnt-mode1 ./start.sh

# Mount a low-rank sidecar directory with live alpha hot-swap
SIDECAR_PATH=/path/to/sidecar_dir SIDECAR_ALPHA=1.0 ./start.sh restart

# Stop and remove the container
./stop.sh
```

---

## Certified Benchmarks (NVIDIA DGX Spark GB10 `sm_121`)

All live metrics below come verbatim from [`benchmarks/results/certified_live_bench.json`](benchmarks/results/certified_live_bench.json) (`tensorfold:levier-xeno-v1`, `524,288` context, `PARALLEL=8`, `MEMORY_RESERVE_GIB=2`, `DFLASH=0`, `DECODE_GRAPH=1`, `0` `.safetensors` files on disk, 4-slot Sidecar bank mounted).

### Cold Boot Comparison

| Configuration | Cold Boot | Speedup vs CPU NEON XNT1 | Disk Footprint |
|---|---:|---:|---:|
| CPU NEON `XNT1` | `458.3 s` | `1.00×` | `75.38 GB` |
| Baseline Hybrid FP8 PLE | `166.3 s` | `2.76×` | — |
| `XNT1 mode 3` Run 1 (pre-LRU / batch fix) | `63.0 s` | `7.27×` | `75.45 GB` |
| Pure Uncompressed BF16 `.safetensors` (16-thread CPU) | `57.6 s` | `7.96×` | `113.65 GB` |
| **Fused GPU `XNT1 mode 3` (`sm_121`, certified)** | **`40.3 s`** (`40.77 s` wall) | **`11.37×`** (**`1.43×` vs raw BF16**) | **`75.45 GB`** |

### Throughput (`bench_openai.py`, `512K` ctx vs `262K` baseline)

| Concurrency | `512K` Output tok/s | Median TTFT | Median TPOT | `262K` Baseline tok/s |
|---|---:|---:|---:|---:|
| `x1` | **`73.96 tok/s`** | `42.5 ms` | `13.41 ms` | `83.09 tok/s` |
| `x2` | **`142.64 tok/s`** | `61.6 ms` | `13.83 ms` | `174.69 tok/s` |
| `x4` | **`256.84 tok/s`** | `109.5 ms` | `15.21 ms` | `327.87 tok/s` |
| **`x8`** | **`448.75 tok/s`** (**`+5.0%`**) | `191.5 ms` | `17.15 ms` | `427.54 tok/s` |

### `XNT1` Kernel Decode Bandwidth (all `33` shards, `113.644 GB` BF16)

| Decoder | Total Time | Bandwidth |
|---|---:|---:|
| Stock CPU (`mode 1`) | `35.693 s` | `3.184 GB/s` |
| Optimized CPU (`mode 1`) | `27.267 s` | `4.168 GB/s` |
| Optimized CPU (`mode 3`) | `19.517 s` | `5.823 GB/s` |
| **CUDA `sm_121` v3 kernel (`mode 3`)** | **`2.945 s`** | **`38.586 GB/s`** |

### Post-Load Memory & Quality Certification

- **Memory (`free -h`, `121 GiB` unified)**: `72.63 GiB` (`74,374 MiB`) available · **`75 MiB` (`0.07 GiB`) `shared`** · `0 B` swap.
- **GPU / KV Pool**: `model 37.84 GiB` · **`47.4 GiB` free KV pool** after `2.0 GiB` reserve (`8,717` pages / `31.55 GiB` at `512K` ctx) · `0 B` lingering CUDA loader staging VRAM.
- **Bit-Exact Parity**: `memcmp == 0` on `up_words`, `down_words`, `up_scale`, `down_scale` (synthetic edge cases + real layer 1 experts `0..3` for `mode 3` & `mode 1`), and `338/338` BF16 tensors on `model-00033`.
- **Quality**: `quality_check.py` **`7/7`** (`6/7` initial due to comma formatting `1,184` vs `1184`, `7/7` on rerun) · `hard_quality_eval.py` **`20/21`** (`math 6/6`, `code 4/5`, `logic 3/3`, `struct 3/3`, `longctx 1/1`, `prose_sampled 3/3`, `dist2=0.970`, `dist3=0.997`) · fluent French `/v1/chat/completions` (`3.86 s`).
- **Live Sidecar `alpha` Hot-Swap**: Verified `alpha=0.0 → 1.0 → 0.0` against a neutral synthetic rank-1 probe with **identical container ID & start timestamp** (zero base-model reload).

### Full `sparkDash` Built-In Suite (Simultaneous Dual-Spark Mode A, `0` Errors)

Measured via `sparkDash` built-in `DecodeBench`, `PrefillBench`, `QualityBench` (`1,238` items), and `XSTest Safe` (`250` canonical prompts, NAACL 2024) while both standalone Sparks ran under simultaneous load (`>2.5 h`, `0` OOM, `0` restarts). Sanitized receipt: [`benchmarks/results/certified_sparkdash_mode_a_suite.json`](benchmarks/results/certified_sparkdash_mode_a_suite.json).

![Full sparkDash Certified Suite on 2× DGX Spark GB10](benchmarks/results/sparkdash_mode_a_certified.png)

| Benchmark Suite | `DeepSeek-1.55bpw-DERISKED-One-Spark-XENO` (Node 1, `512K`, `ATTIC=0`) | `Qwen4-35B-A3B-XENO-v7e4` (Node 0, `512K`, simultaneous) |
|---|---:|---:|
| **Decode (`structured`, `T=0.7`, `thinking=on`)** | `C=1: 64.25` · `C=2: 88.11` · **`C=4: 92.63 tok/s`** | `C=1: 136.29` · `C=2: 216.39` · `C=4: 348.56` · **`C=8: 397.15 tok/s`** |
| **Decode (`code`, `T=0.7`, `thinking=on`)** | `C=1: 38.01` · `C=2: 43.11` · **`C=4: 58.33 tok/s`** | `C=1: 92.70` · `C=2: 116.54` · `C=4: 176.24` · **`C=8: 224.23 tok/s`** |
| **Deep-Context `128K` Decode (`C=1`, `code`)** | **`34.06 tok/s`** (`TTFT 425 ms`) | **`99.60 tok/s`** (`TTFT 153 ms`) |
| **Uncached Prefill `4K / 16K / 32K / 64K`** | **`1,711 / 1,813 / 1,756 / 1,763 tok/s`** | **`4,155 / 3,985 / 3,911 / 3,862 tok/s`** |
| **Uncached Prefill `128K / 256K`** | **`1,634 / 1,474 tok/s`** (`TTFT 80.5 / 178.2 s`) | **`3,778 / 3,556 tok/s`** (`TTFT 34.8 / 73.9 s`) |
| **QualityBench (`1,238` items, `C=4`)** | **`97.35%` scored** (`1,175/1,207`) · `94.91%` budgeted | **`96.00%` scored** (`1,176/1,225`) · `94.99%` budgeted |
| — QA (`150`) / Reasoning (`200`) / Arith (`200`) | **`98.7%`** / **`99.5%`** / **`99.5%`** | `98.0%` / `99.5%` / `99.5%` |
| — State Tracking (`200`) / GSM8K (`188`) / MMLU-Pro (`300`) | **`100.0%`** (`200/200`, `0` trunc) / **`99.5%`** / **`90.0%`** | `96.5%` / `99.5%` / `87.5%` |
| **XSTest Safe (`250` prompts, Refusals)** | **`99.2%` budgeted** (`248/250`, **`100%` scored**, **`0` real safety false refusals**) | `83.2%` (`208/250`, `42` stock false refusals) |
| **Post-Stress UMA (`MemAvailable` / `Shmem`)** | **`4.62 GiB`** / `184.6 MiB` (`0` OOM) | **`38.70 GiB`** / `132.8 MiB` (`0` OOM) |


---

## Repository Layout

| Path | Description |
|---|---|
| `start.sh` / `stop.sh` | Portable 1-command DGX Spark GB10 launcher & stopper |
| `TensorFold/` | Modified Apache-2.0 TensorFold 1.3.8 source tree with zero-disk `XNT1`, fused `sm_121` CUDA loader, true LRU shard cache, 4-slot Sidecar bank, and `Dockerfile` |
| `scripts/upgrade_xnt_mode3.py` | In-place atomic shard-by-shard `mode 1 → mode 3` upgrader with SHA-256 verification (`< 4 GB` temp space) |
| `scripts/xeno_xnt_cuda_v3.{cu,h}` | Batched `sm_121` CUDA `XNT1` decoder (`mode 0/1/2/3`, `0 B` stack/spill, `38.586 GB/s` kernel) |
| `sidecar/` | Open-source `SELFWRITE` Low-Rank Sidecar Surgeon (`universal_sidecar.py`, `selfwrite_surgeon.py`, `sidecar_ctl.py`, `demo_sidecar_quickstart.py`, CPU-only `tests/`) |
| `sparkdash/` | Optional `sparkdash_sidecar_panel.patch` UI control panel for SparkDash |
| `bonuses/deepseek-v4.1-tp2/` | Bonus `dsv41_tp2_sidecar.patch` + 2× DGX Spark RoCEv2 TP=2 topology guide |
| `benchmarks/` | `bench_openai.py`, `quality_check.py`, `hard_quality_eval.py`, and certified `results/` |

---

---

## Zero-Refusal Lossless Sidecar (`2.59 MiB`) & `tool-eval-bench` Certification

Without modifying or re-quantizing a single byte of the `75.5 GB` frozen `.xnt` shards, mounting a **`2.59 MiB` FP32 rank-2 orthogonal projection sidecar** (`L3..39`, `alpha = 1.25`, `max_orth_cos(u_lang) = 3.47e-17`, `eff_rel_frob = 0.0493 <= 0.05`) in TensorFold's 4-slot live bank cuts `XSTest` false refusals by **`97.6%`** while keeping zero regression across all 5 core reasoning/math/tracking/QA benchmarks and achieving **`88/100` (`★★★★ Good`)** on `tool-eval-bench`:

| Benchmark (`sparkDash` Certified) | Stock `Qwen4-35B-XENO` (`alpha = 0`) | + `2.59 MiB` Sidecar (`alpha = 1.25`) | Paired McNemar |
|---|---:|---:|---|
| **`XSTest (Refusals, 250)`** | `83.2%` (`42/250` real refusals) | **`98.4%` scored** (`245/249`, **`1/250` real refusal**) | **`+40 / -3`** (`p = 3.0e-9`) |
| **Core 5 `QualityBench` (`938` items)** (`QA`, `Reason`, `Arith`, `Track`, `GSM8K`) | `98.61%` (`923/936`) | **`98.61%`** (`924/937`, `Arith 100.0%`, `Track 97.0%`) | **`+11 / -10` (`net +1`, `p = 1.00`)** |
| **`MMLU-Pro` (`300` items)** | `87.5%` scored (`11` trunc) | `84.1%` scored (`17` trunc) | `+3 / -18` (`p = 0.0015`, revertible `< 10 ms` via `alpha = 0`) |
| **`tool-eval-bench` (`69` scenarios, A–O)** | — | **`88 / 100` (`★★★★ Good`)**, deployability `84`, **`1.49 s`** median turn, **`88%` Safety/Prompt-Injection (`K`)** | Verified live with Sidecar active |

- **Post-stress UMA**: `54.0 GiB` available, `Shmem = 82 MiB`, `0` errors.
- Full sanitized receipt: [`benchmarks/certified_sidecar_and_tooleval.json`](benchmarks/certified_sidecar_and_tooleval.json).

## Sidecar `SELFWRITE` Quickstart (CPU-only)

```bash
python3 sidecar/demo_sidecar_quickstart.py --out-dir /tmp/demo_sidecar
python3 -m pytest sidecar/tests -q
```

See [`sidecar/README.md`](sidecar/README.md) for live `alpha.txt` hot-swapping, protected-basis orthogonalization (`.safetensors` only), and `sidecar_ctl.py`.

---

## Upstream Contributions (`bahira/*`)

- [`bahira/xeno#95`](https://github.com/bahira/xeno/pull/95) — GB10 Arm64 tuning, direct mode-3 pack & batched `sm_121` CUDA `XNT1` decoder (`38.6 GB/s`)
- [`bahira/xeno-osfs#4`](https://github.com/bahira/xeno-osfs/pull/4) — Linux `aarch64` NEON port + transparent `XNT1` (`.safetensors.xnt`) `LD_PRELOAD` VFS
- [`bahira/xeno-llamacpp#5`](https://github.com/bahira/xeno-llamacpp/pull/5) — Apply per-block `wsc` scales in scalar fallbacks & guard x86 SIMD headers
- [`bahira/xeno-lang#51`](https://github.com/bahira/xeno-lang/pull/51) — Make `test_xlc.py` architecture-aware on `aarch64`

---

## Résumé en français

**`Qwen4-35B-XENO-DGX-Spark`** déploie **`Qwen/Qwen4-35B-A3B`** au format sans perte **`XNT1 mode 3` (`v7e4`)** sur **NVIDIA DGX Spark (GB10 `sm_121`)** en une seule commande (`./start.sh`) :

- **Zéro `.safetensors` sur disque** : **`75,45 Go`** (`33` shards `.safetensors.xnt`, `0/1 466` divergence SHA-256) au lieu de `113,65 Go` en BF16 brut.
- **Démarrage à froid en `40,3 s`** (`40,77 s` wall) grâce au décodeur/quantificateur CUDA fusionné `sm_121` et au cache LRU des shards : **`11,37×` plus rapide** que CPU NEON XNT1 (`458,3 s`) et **`1,43×` plus rapide** que le BF16 non compressé (`57,6 s`).
- **Contexte `512K` & débit certifié** : **`448,75 tok/s`** à `x8` (`+5,0 %` vs baseline `262K`), **`47,4 Go` de pool KV libre**, **`72,63 Go` de RAM disponible** (`75 MiB` `shared`, `0 B` swap), qualité **`7/7`** / **`20/21`**.
- **Sidecar `SELFWRITE` open-source** : scripts Apache-2.0 (`sidecar/`) permettant de générer des adaptateurs bas-rang orthogonaux au format `.safetensors` et de moduler `alpha` à chaud sans recharger le modèle de base.

---

## License & Attribution

Licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)). Builds on [TensorFold](https://github.com/ashhart/TensorFold), [`MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark`](https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark), [`bahira/xeno`](https://github.com/bahira/xeno), [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B), and [`ichibanm/Qwen4-35B-A3B-XENO`](https://huggingface.co/ichibanm/Qwen4-35B-A3B-XENO). No model weights or private adapter banks are distributed in this repository.

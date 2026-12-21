# Bonus: DeepSeek V4.1 TP=2 Sidecar Patch (2x DGX Spark RoCEv2)

`dsv41_tp2_sidecar.patch` ports the Universal Lossless Low-Rank Sidecar 4-slot GPU bank, ramp-hinge gating, and `TFCAP01` online capture tap to TensorFold's `deepseek_v41` family with full `TP=2` shard synchronization across two DGX Spark (GB10) nodes over RoCEv2 / ConnectX-7.

## Included Changes

- `zig/kernels/cuda/deepseek_v41/glue.cu` & `glue_sidecar.cuh` — CUDA sidecar projection and ramp-hinge gate kernels.
- `zig/src/families/deepseek_v41/sidecar.zig` & `sidecar_manifest.zig` — 4-slot GPU bank, live `bank.json` / `alpha.txt` hot-swapper, and `TFCAP01` capture writer.
- `zig/src/families/deepseek_v41/{batch,block,block_attn,block_moe,block_prefill_attn,block_prefill_moe,cuda_model,forward,forward_follow,forward_glue,kernels_ops}.zig` — Hook points across attention and MoE paths.
- `zig/src/platform/environment_dsv41_rules.zig` — Environment variable rules (`TF_DSV41_SIDECAR_PATH`, `TF_DSV41_SIDECAR_ALPHA`, etc.).
- `Dockerfile.sidecar` & `Dockerfile.sidecar.dockerignore` — Sidecar-enabled build overlay.

## Apply

```bash
cd /path/to/TensorFold
git apply /path/to/Qwen4-35B-XENO-DGX-Spark/bonuses/deepseek-v4.1-tp2/dsv41_tp2_sidecar.patch
```

## 2x DGX Spark RoCEv2 TP=2 Topology Example

Assign point-to-point addresses on each node's high-speed QSFP / ConnectX-7 link (replace placeholders with your link addresses):

- Node 0 (rank 0): `<SPARK_1_IP>` (NCCL/RoCE interface, e.g. `enp1s0f0np0`)
- Node 1 (rank 1): `<SPARK_2_IP>` (NCCL/RoCE interface, e.g. `enp1s0f0np0`)

Ensure both nodes mount identical read-only sidecar directories (same `sidecar.safetensors` SHA-256 and synchronized `bank.json` / `alpha.txt`) before toggling `alpha` or loading a slot so both TP ranks stay strictly bit-aligned.

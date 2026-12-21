// SPDX-License-Identifier: Apache-2.0
//
// Fused Blackwell CUDA (sm_121) XNT1 (modes 0/1/2/3) decoder + 128x128 E4M3 FP8G quantizer
// and TensorFold Fp8Experts packer.
//
// Exports:
// - xeno_cuda_load_xnt_expert_tensor:    pread (4-thread) -> GPU decode -> GPU 128x128 E4M3 quant+pack directly into CUdeviceptr
// - xeno_cuda_quant_pack_bf16_expert_tensor: plain BF16 HtoD -> GPU 128x128 E4M3 quant+pack directly into CUdeviceptr
// - xeno_cuda_decode_xnt_tensors_to_host: shard-wide batched GPU decode of non-expert/non-PLE BF16 tensors into host memfd
// - xeno_cuda_quant_pack_bf16_device:    device-to-device quant+pack
// - xeno_cuda_loader_set_max_bf16:       adjust reusable BF16 staging budget (default 1 GiB)
// - xeno_cuda_loader_cleanup:            free ALL temporary GPU & host staging buffers (0 B lingering VRAM)
//
// Compile WITHOUT --use_fast_math so IEEE-754 __fdiv_rn and roundf match TensorFold's
// Zig CPU quantizer (cuda_bf16_experts_load.zig) bit-for-bit.

#include <cuda_runtime.h>
#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define XENO_V7_BLK  16384u
#define XENO_V7E_TOT 4096u
#define XENO_RC_TOP  (1u << 24)
#define XENO_RC_BOT  (1u << 16)
#define XENO_CTA_BLK 32u  /* 32 XNT blocks x 4 threads/block = 128 threads/CTA */

#define FP8G_BLK     128u
#define FP8G_SMEM_LD 136u /* 16-byte aligned row stride avoiding 32-way bank conflicts */

#define XENO_PREAD_THREADS 4

typedef struct {
    uint64_t in_off;
    uint64_t out_elem;
    uint32_t valid_elems;
    uint32_t flags;
} XenoXntBlockDesc;

typedef struct {
    uint64_t payload_file_off;
    uint64_t payload_len;
    const uint64_t *offsets;
    uint64_t n_blocks;
    uint64_t n_elems;
    uint16_t *h_out_bf16;
} XenoXntTensorSpan;

/* ============================================================================
 * 1. XNT1 (modes 0/1/2/3) Blackwell Decoder Kernel (from xeno_xnt_cuda_v3.cu)
 *    0 B stack / 0 B spill, 38.59 GB/s on sm_121.
 * ============================================================================ */

__device__ __forceinline__ uint32_t d_read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
__device__ __forceinline__ uint16_t d_read_u16_le(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

__device__ __forceinline__ uint32_t d_rc_div_exact(uint32_t diff, uint32_t range) {
    float qf = __uint2float_rn(diff) * __frcp_rn(__uint2float_rn(range));
    uint32_t v = __float2uint_rz(qf);
    if (v > XENO_V7E_TOT - 1u) v = XENO_V7E_TOT - 1u;
    uint32_t prod = v * range;
    while (prod > diff) { v--; prod -= range; }
    while (diff - prod >= range) { v++; prod += range; }
    return v;
}

__device__ __forceinline__ int d_sym_lookup_soa(const uint32_t s_cf[16][XENO_CTA_BLK], uint32_t lb, uint32_t v) {
    if (v >= XENO_V7E_TOT) v = XENO_V7E_TOT - 1u;
    int s = 0;
    s += (v >= (s_cf[8][lb] & 0xFFFFu)) ? 8 : 0;
    s += (v >= (s_cf[s + 4][lb] & 0xFFFFu)) ? 4 : 0;
    s += (v >= (s_cf[s + 2][lb] & 0xFFFFu)) ? 2 : 0;
    s += (v >= (s_cf[s + 1][lb] & 0xFFFFu)) ? 1 : 0;
    return s;
}

__device__ __forceinline__ void d_apply_exc_guarded(
    const uint8_t *ex_ptr, uint32_t n_exc, const uint8_t *sm,
    uint16_t *wo, uint32_t valid_elems, int lane, int stride
) {
    for (uint32_t k = (uint32_t)lane; k < n_exc; k += (uint32_t)stride) {
        const uint8_t *ep = ex_ptr + k * 3u;
        uint16_t id = d_read_u16_le(ep);
        if (id < valid_elems) {
            uint16_t ev = ep[2];
            uint16_t s = __ldg(sm + id);
            wo[id] = (uint16_t)(((s & 0x80u) << 8) | (ev << 7) | (s & 0x7Fu));
        }
    }
}

__global__ __launch_bounds__(128)
void xeno_decode_xnt_v3_kernel(
    const uint8_t *__restrict__ in_buf,
    const XenoXntBlockDesc *__restrict__ descs,
    uint64_t nblk,
    uint16_t *__restrict__ w_out
) {
    __shared__ uint32_t s_cf[16][XENO_CTA_BLK];
    __shared__ uint32_t s_lut16[16][XENO_CTA_BLK];
    __shared__ uint32_t s_rclens[4][XENO_CTA_BLK];

    uint32_t local_b = threadIdx.x >> 2;
    int stream = (int)(threadIdx.x & 3u);
    uint64_t b = (uint64_t)blockIdx.x * XENO_CTA_BLK + local_b;
    if (b >= nblk) return;

    XenoXntBlockDesc desc = descs[b];
    const uint8_t *p = in_buf + desc.in_off;
    uint8_t mode = __ldg(p);
    const uint8_t *in = p + 8;

    uint32_t valid = desc.valid_elems;
    uint16_t *wo = w_out + desc.out_elem;
    unsigned group_mask = 0xFu << ((threadIdx.x & 31) & ~3);

    if (mode == 3) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int s = stream * 4 + k;
            s_lut16[s][local_b] = (uint32_t)__ldg(in + s) << 7;
            s_cf[s][local_b] = (uint32_t)d_read_u16_le(in + 20 + 2 * s);
        }
        uint32_t rlen = d_read_u32_le(in + 52 + 4 * stream);
        s_rclens[stream][local_b] = rlen;
        __syncwarp(group_mask);

        if (stream == 0) {
            uint32_t acc = 0;
            #pragma unroll
            for (int s = 0; s < 16; s++) {
                uint32_t fr = s_cf[s][local_b];
                s_cf[s][local_b] = acc | (fr << 16);
                acc += fr;
            }
        }
        __syncwarp(group_mask);

        uint16_t n_exc = d_read_u16_le(in + 16);
        uint32_t exc_off = d_read_u32_le(in + 68);
        uint32_t r0 = s_rclens[0][local_b];
        uint32_t r1 = s_rclens[1][local_b];
        uint32_t r2 = s_rclens[2][local_b];
        uint32_t r3 = s_rclens[3][local_b];
        uint32_t rc_total = r0 + r1 + r2 + r3;
        uint32_t s_off = (stream > 0 ? r0 : 0u) + (stream > 1 ? r1 : 0u) + (stream > 2 ? r2 : 0u);

        const uint8_t *buf = in + 72 + s_off;
        const uint8_t *sm = in + 72 + rc_total;

        uint32_t low = 0u, range = 0xFFFFFFFFu, code = 0u, pos = 0u;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            uint8_t by = (pos < rlen) ? __ldg(buf + pos++) : 0u;
            code = (code << 8) | by;
        }

        uint32_t hi_off = (uint32_t)(stream & 1) * 16u;
        uint32_t half_byte = (uint32_t)(stream >> 1);

        if (valid == XENO_V7_BLK) {
            for (uint32_t i = 0; i < XENO_V7_BLK / 4u; i++) {
                range >>= 12;
                uint32_t v = d_rc_div_exact(code - low, range);
                int s = d_sym_lookup_soa(s_cf, local_b, v);
                uint32_t cf = s_cf[s][local_b];
                low += (cf & 0xFFFFu) * range;
                range *= (cf >> 16);
                while ((low ^ (low + range)) < XENO_RC_TOP ||
                       (range < XENO_RC_BOT && ((range = (uint32_t)(-(int32_t)low) & (XENO_RC_BOT - 1u)), 1))) {
                    uint8_t by = (pos < rlen) ? __ldg(buf + pos++) : 0u;
                    code = (code << 8) | by;
                    range <<= 8;
                    low <<= 8;
                }
                uint32_t byte_pos = (i << 1) + half_byte;
                uint32_t idx = ((byte_pos >> 4) << 5) + hi_off + (byte_pos & 15u);
                uint16_t smv = __ldg(sm + idx);
                wo[idx] = (uint16_t)(((smv & 0x80u) << 8) | s_lut16[s][local_b] | (smv & 0x7Fu));
            }
        } else {
            for (uint32_t i = 0; i < XENO_V7_BLK / 4u; i++) {
                range >>= 12;
                uint32_t v = d_rc_div_exact(code - low, range);
                int s = d_sym_lookup_soa(s_cf, local_b, v);
                uint32_t cf = s_cf[s][local_b];
                low += (cf & 0xFFFFu) * range;
                range *= (cf >> 16);
                while ((low ^ (low + range)) < XENO_RC_TOP ||
                       (range < XENO_RC_BOT && ((range = (uint32_t)(-(int32_t)low) & (XENO_RC_BOT - 1u)), 1))) {
                    uint8_t by = (pos < rlen) ? __ldg(buf + pos++) : 0u;
                    code = (code << 8) | by;
                    range <<= 8;
                    low <<= 8;
                }
                uint32_t byte_pos = (i << 1) + half_byte;
                uint32_t idx = ((byte_pos >> 4) << 5) + hi_off + (byte_pos & 15u);
                if (idx < valid) {
                    uint16_t smv = __ldg(sm + idx);
                    wo[idx] = (uint16_t)(((smv & 0x80u) << 8) | s_lut16[s][local_b] | (smv & 0x7Fu));
                }
            }
        }

        if (n_exc > 0) {
            __syncwarp(group_mask);
            d_apply_exc_guarded(in + exc_off, n_exc, sm, wo, valid, stream, 4);
        }
    } else if (mode == 2) {
        if (valid == XENO_V7_BLK && (((uintptr_t)in & 7u) == 0u) && (((uintptr_t)wo & 7u) == 0u)) {
            const uint64_t *in64 = (const uint64_t *)in;
            uint64_t *out64 = (uint64_t *)wo;
            for (uint32_t idx = (uint32_t)stream; idx < XENO_V7_BLK / 4u; idx += 4u) {
                out64[idx] = __ldg(in64 + idx);
            }
        } else {
            for (uint32_t idx = (uint32_t)stream; idx < valid; idx += 4u) {
                wo[idx] = d_read_u16_le(in + idx * 2u);
            }
        }
    } else if (mode == 0) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int s = stream * 4 + k;
            s_lut16[s][local_b] = (uint32_t)__ldg(in + s) << 7;
        }
        __syncwarp(group_mask);
        uint32_t n_exc = d_read_u32_le(in + 16);
        uint32_t exc_off = d_read_u32_le(in + 20);
        const uint8_t *nib = in + 28;
        const uint8_t *sm = nib + XENO_V7_BLK / 2u;
        for (uint32_t i = (uint32_t)stream * 32u; i < XENO_V7_BLK; i += 128u) {
            for (uint32_t q = 0; q < 16u; q++) {
                uint8_t nb = __ldg(nib + (i >> 1) + q);
                uint32_t i0 = i + q, i1 = i + 16u + q;
                if (i0 < valid) {
                    uint16_t s0 = __ldg(sm + i0);
                    wo[i0] = (uint16_t)(((s0 & 0x80u) << 8) | s_lut16[nb & 15u][local_b] | (s0 & 0x7Fu));
                }
                if (i1 < valid) {
                    uint16_t s1 = __ldg(sm + i1);
                    wo[i1] = (uint16_t)(((s1 & 0x80u) << 8) | s_lut16[nb >> 4][local_b] | (s1 & 0x7Fu));
                }
            }
        }
        if (n_exc > 0) {
            __syncwarp(group_mask);
            d_apply_exc_guarded(in + exc_off, n_exc, sm, wo, valid, stream, 4);
        }
    } else if (mode == 1) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int s = stream * 4 + k;
            s_lut16[s][local_b] = (uint32_t)__ldg(in + s) << 7;
            s_cf[s][local_b] = (uint32_t)d_read_u16_le(in + 20 + 2 * s);
        }
        __syncwarp(group_mask);
        if (stream == 0) {
            uint32_t acc = 0;
            #pragma unroll
            for (int s = 0; s < 16; s++) {
                uint32_t fr = s_cf[s][local_b];
                s_cf[s][local_b] = acc | (fr << 16);
                acc += fr;
            }
            uint16_t n_exc = d_read_u16_le(in + 16);
            uint32_t rc_bytes = d_read_u32_le(in + 52);
            uint32_t exc_off = d_read_u32_le(in + 56);
            const uint8_t *buf = in + 60;
            const uint8_t *sm = buf + rc_bytes;
            uint32_t low = 0u, range = 0xFFFFFFFFu, code = 0u, pos = 0u;
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                uint8_t by = (pos < rc_bytes) ? __ldg(buf + pos++) : 0u;
                code = (code << 8) | by;
            }
            for (uint32_t i = 0; i < XENO_V7_BLK; i++) {
                range >>= 12;
                uint32_t v = d_rc_div_exact(code - low, range);
                int s = d_sym_lookup_soa(s_cf, local_b, v);
                uint32_t cf = s_cf[s][local_b];
                low += (cf & 0xFFFFu) * range;
                range *= (cf >> 16);
                while ((low ^ (low + range)) < XENO_RC_TOP ||
                       (range < XENO_RC_BOT && ((range = (uint32_t)(-(int32_t)low) & (XENO_RC_BOT - 1u)), 1))) {
                    uint8_t by = (pos < rc_bytes) ? __ldg(buf + pos++) : 0u;
                    code = (code << 8) | by;
                    range <<= 8;
                    low <<= 8;
                }
                uint32_t byte_pos = i >> 1;
                uint32_t idx = ((byte_pos >> 4) << 5) + ((i & 1u) ? 16u : 0u) + (byte_pos & 15u);
                if (idx < valid) {
                    uint16_t smv = __ldg(sm + idx);
                    wo[idx] = (uint16_t)(((smv & 0x80u) << 8) | s_lut16[s][local_b] | (smv & 0x7Fu));
                }
            }
            if (n_exc > 0) {
                d_apply_exc_guarded(in + exc_off, n_exc, sm, wo, valid, 0, 1);
            }
        }
    }
}

/* ============================================================================
 * 2. Exact Bit-Identical BF16 -> 128x128 E4M3 FP8G Quantize + Pack Kernels
 *    Matches TensorFold zig/src/families/flashnext/cuda_bf16_experts_load.zig
 *    and zig/src/cuda/experts.zig Fp8Experts.packOne / packGateUp verbatim.
 * ============================================================================ */

__device__ __forceinline__ float d_bf16_promote(uint16_t bits) {
    return __uint_as_float((uint32_t)bits << 16);
}

__device__ __forceinline__ uint8_t d_e4m3_code(float a) {
    if (!(a > 0.0f)) return 0u;
    uint32_t u = __float_as_uint(a);
    if (u >= 0x43E00000u) return 0x7Eu;
    if (u >= 0x3C800000u) {
        uint32_t c = (u - 0x3C000000u + 0x00080000u) >> 20;
        return (uint8_t)(c < 0x7Eu ? c : 0x7Eu);
    }
    return (uint8_t)roundf(a * 512.0f);
}

__device__ __forceinline__ uint8_t d_quant_bf16(uint16_t bits, float s) {
    uint8_t sign = (uint8_t)((bits >> 8) & 0x80u);
    float mag = d_bf16_promote(bits & 0x7FFFu);
    float a = __fdiv_rn(mag, s);
    return (uint8_t)(d_e4m3_code(a) | sign);
}

__device__ __forceinline__ uint16_t d_max_mag_u4(uint4 v) {
    const uint16_t *h = reinterpret_cast<const uint16_t *>(&v);
    uint16_t m = 0u;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint16_t mag = h[i] & 0x7FFFu;
        if (mag > m) m = mag;
    }
    return m;
}

__device__ __forceinline__ uint16_t d_block_reduce_max_u16(uint16_t val, uint32_t s_red[8]) {
    uint32_t v = (uint32_t)val;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (o > v) v = o;
    }
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    if (lane == 0u) s_red[warp] = v;
    __syncthreads();
    if (warp == 0u) {
        uint32_t wv = (lane < 8u) ? s_red[lane] : 0u;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            if (o > wv) wv = o;
        }
        if (lane == 0u) s_red[0] = wv;
    }
    __syncthreads();
    return (uint16_t)s_red[0];
}

template <bool IS_GATE_UP>
__global__ __launch_bounds__(256)
void bf16_to_fp8g_pack_kernel(
    const uint16_t *__restrict__ d_bf16,
    uint64_t expert_offset,
    uint32_t rows,
    uint32_t cols,
    uint32_t *__restrict__ d_out_words,
    float *__restrict__ d_out_scale,
    uint32_t *__restrict__ d_err
) {
    __shared__ __align__(16) uint16_t s_bf16[FP8G_BLK][FP8G_SMEM_LD];
    __shared__ uint32_t s_red[8];
    __shared__ float s_scale;

    uint32_t rb_n = rows / FP8G_BLK;
    uint32_t kb_n = cols / FP8G_BLK;
    uint32_t blocks_per_half = rb_n * kb_n;
    uint32_t blocks_per_exp = IS_GATE_UP ? (2u * blocks_per_half) : blocks_per_half;

    uint32_t bid = blockIdx.x;
    uint32_t local_e = bid / blocks_per_exp;
    uint32_t rem = bid - local_e * blocks_per_exp;
    uint32_t is_up = 0u;
    if (IS_GATE_UP) {
        is_up = (rem >= blocks_per_half) ? 1u : 0u;
        if (is_up) rem -= blocks_per_half;
    }
    uint32_t rb = rem / kb_n;
    uint32_t kb = rem - rb * kb_n;

    uint64_t src_mat_off = ((uint64_t)local_e * (IS_GATE_UP ? 2ull : 1ull) + (uint64_t)is_up)
                         * (uint64_t)rows * (uint64_t)cols;
    const uint16_t *src_base = d_bf16 + src_mat_off + ((uint64_t)rb * FP8G_BLK) * cols + (uint64_t)kb * FP8G_BLK;

    uint32_t tid = threadIdx.x;
    uint32_t c_u4 = tid & 15u;
    uint32_t r_base = tid >> 4;
    uint16_t my_max = 0u;

    #pragma unroll
    for (uint32_t it = 0; it < 8u; it++) {
        uint32_t r = r_base + it * 16u;
        uint4 v = *reinterpret_cast<const uint4 *>(src_base + (uint64_t)r * cols + c_u4 * 8u);
        *reinterpret_cast<uint4 *>(&s_bf16[r][c_u4 * 8u]) = v;
        uint16_t m = d_max_mag_u4(v);
        if (m > my_max) my_max = m;
    }

    uint16_t top_bits = d_block_reduce_max_u16(my_max, s_red);
    if (top_bits >= 0x7F80u) {
        if (tid == 0u) atomicOr(d_err, 1u);
        return;
    }

    uint64_t e = expert_offset + (uint64_t)local_e;
    if (tid == 0u) {
        float top = d_bf16_promote(top_bits);
        float s = (top > 0.0f) ? __fdiv_rn(top, 448.0f) : 1.0f;
        s_scale = s;
        uint64_t scale_idx = e * (uint64_t)blocks_per_exp
                           + (IS_GATE_UP ? ((uint64_t)is_up * blocks_per_half) : 0ull)
                           + (uint64_t)rb * kb_n + kb;
        d_out_scale[scale_idx] = s;
    }
    __syncthreads();
    float s = s_scale;

    uint32_t j  = tid & 3u;
    uint32_t h  = (tid >> 2) & 1u;
    uint32_t t  = (tid >> 3) & 3u;
    uint32_t gq = (tid >> 5) & 7u;
    uint32_t r_off = j * 8u + gq;
    uint32_t c_off = (h * 4u + t) * 4u;

    uint32_t k32 = cols / 32u;
    uint64_t one_words = (uint64_t)rows * (uint64_t)cols * (IS_GATE_UP ? 2ull : 1ull) / 4ull;
    uint32_t *exp_out = d_out_words + e * one_words;

    #pragma unroll
    for (uint32_t cb_l = 0; cb_l < 4u; cb_l++) {
        uint32_t r_loc = cb_l * 32u + r_off;
        uint32_t cb = rb * 4u + cb_l;
        #pragma unroll
        for (uint32_t g_l = 0; g_l < 4u; g_l++) {
            uint32_t c_loc = g_l * 32u + c_off;
            uint32_t g = kb * 4u + g_l;

            uint2 raw4 = *reinterpret_cast<const uint2 *>(&s_bf16[r_loc][c_loc]);
            uint16_t h0 = (uint16_t)(raw4.x & 0xFFFFu);
            uint16_t h1 = (uint16_t)(raw4.x >> 16);
            uint16_t h2 = (uint16_t)(raw4.y & 0xFFFFu);
            uint16_t h3 = (uint16_t)(raw4.y >> 16);

            uint32_t w = (uint32_t)d_quant_bf16(h0, s)
                       | ((uint32_t)d_quant_bf16(h1, s) << 8)
                       | ((uint32_t)d_quant_bf16(h2, s) << 16)
                       | ((uint32_t)d_quant_bf16(h3, s) << 24);

            uint64_t b = (uint64_t)cb * k32 + g;
            uint64_t tile = IS_GATE_UP ? (2ull * b + is_up) : b;
            exp_out[tile * 256ull + tid] = w;
        }
    }
}

/* ============================================================================
 * 3. Reusable Staging Pool, Parallel pread, & C ABI
 *    All buffers freed by xeno_cuda_loader_cleanup() -> 0 B lingering VRAM.
 * ============================================================================ */

static pthread_mutex_t    g_pool_mu = PTHREAD_MUTEX_INITIALIZER;
static size_t             g_max_bf16_bytes = 1024ull * 1024ull * 1024ull; /* 1 GiB default */
static uint8_t           *g_d_in = NULL;      static size_t g_d_in_cap = 0;
static XenoXntBlockDesc  *g_d_desc = NULL;    static size_t g_d_desc_cap = 0;
static uint16_t          *g_d_bf16 = NULL;    static size_t g_d_bf16_cap = 0;
static uint32_t          *g_d_err = NULL;
static uint8_t           *g_h_in = NULL;      static size_t g_h_in_cap = 0;
static XenoXntBlockDesc  *g_h_desc = NULL;    static size_t g_h_desc_cap = 0;
static uint16_t          *g_h_out = NULL;     static size_t g_h_out_cap = 0;
static cudaStream_t       g_stream = NULL;

static int ensure_resources(void) {
    if (!g_stream) {
        cudaError_t e = cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking);
        if (e != cudaSuccess) return (int)e;
    }
    if (!g_d_err) {
        cudaError_t e = cudaMalloc((void **)&g_d_err, sizeof(uint32_t));
        if (e != cudaSuccess) return (int)e;
    }
    return 0;
}

static int ensure_dev_buf(void **ptr, size_t *cap, size_t need) {
    if (need == 0) return 0;
    if (*cap >= need && *ptr != NULL) return 0;
    if (*ptr) { cudaFree(*ptr); *ptr = NULL; *cap = 0; }
    cudaError_t e = cudaMalloc(ptr, need);
    if (e != cudaSuccess) return (int)e;
    *cap = need;
    return 0;
}

static int ensure_host_buf(void **ptr, size_t *cap, size_t need) {
    if (need == 0) return 0;
    if (*cap >= need && *ptr != NULL) return 0;
    if (*ptr) { free(*ptr); *ptr = NULL; *cap = 0; }
    void *p = NULL;
    if (posix_memalign(&p, 4096, need) != 0 || !p) return -31;
    *ptr = p;
    *cap = need;
    return 0;
}

static int pread_all_seq(int fd, uint8_t *dst, size_t len, uint64_t off) {
    size_t done = 0;
    while (done < len) {
        ssize_t n = pread(fd, dst + done, len - done, (off_t)(off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return -40;
        }
        if (n == 0) return -41;
        done += (size_t)n;
    }
    return 0;
}

typedef struct {
    int fd;
    uint8_t *dst;
    size_t len;
    uint64_t off;
    int rc;
} PreadTask;

static void *pread_worker(void *arg) {
    PreadTask *t = (PreadTask *)arg;
    t->rc = pread_all_seq(t->fd, t->dst, t->len, t->off);
    return NULL;
}

static int pread_all(int fd, uint8_t *dst, size_t len, uint64_t off) {
    if (len < (64ull << 20)) return pread_all_seq(fd, dst, len, off);
    PreadTask tasks[XENO_PREAD_THREADS];
    pthread_t th[XENO_PREAD_THREADS - 1];
    size_t chunk = (len + XENO_PREAD_THREADS - 1) / XENO_PREAD_THREADS;
    /* Align chunk to 4 KiB for clean page-aligned reads */
    chunk = (chunk + 4095ull) & ~4095ull;
    int launched = 0;
    for (int i = 0; i < XENO_PREAD_THREADS; i++) {
        size_t lo = (size_t)i * chunk;
        if (lo >= len) { tasks[i].len = 0; tasks[i].rc = 0; continue; }
        size_t hi = lo + chunk;
        if (hi > len) hi = len;
        tasks[i].fd = fd;
        tasks[i].dst = dst + lo;
        tasks[i].len = hi - lo;
        tasks[i].off = off + lo;
        tasks[i].rc = 0;
        if (i > 0) {
            if (pthread_create(&th[launched], NULL, pread_worker, &tasks[i]) == 0) {
                launched++;
            } else {
                tasks[i].rc = pread_all_seq(fd, tasks[i].dst, tasks[i].len, tasks[i].off);
            }
        }
    }
    if (tasks[0].len > 0) tasks[0].rc = pread_all_seq(fd, tasks[0].dst, tasks[0].len, tasks[0].off);
    for (int i = 0; i < launched; i++) pthread_join(th[i], NULL);
    for (int i = 0; i < XENO_PREAD_THREADS; i++) {
        if (tasks[i].rc != 0) return tasks[i].rc;
    }
    return 0;
}

extern "C" void xeno_cuda_loader_set_max_bf16(size_t max_bytes) {
    if (max_bytes < (16ull << 20)) max_bytes = (16ull << 20);
    pthread_mutex_lock(&g_pool_mu);
    g_max_bf16_bytes = max_bytes;
    pthread_mutex_unlock(&g_pool_mu);
}

extern "C" void xeno_cuda_loader_cleanup(void) {
    pthread_mutex_lock(&g_pool_mu);
    if (g_stream) { cudaStreamSynchronize(g_stream); }
    if (g_d_in)   { cudaFree(g_d_in);   g_d_in = NULL;   g_d_in_cap = 0; }
    if (g_d_desc) { cudaFree(g_d_desc); g_d_desc = NULL; g_d_desc_cap = 0; }
    if (g_d_bf16) { cudaFree(g_d_bf16); g_d_bf16 = NULL; g_d_bf16_cap = 0; }
    if (g_d_err)  { cudaFree(g_d_err);  g_d_err = NULL; }
    if (g_h_in)   { free(g_h_in);       g_h_in = NULL;   g_h_in_cap = 0; }
    if (g_h_desc) { free(g_h_desc);     g_h_desc = NULL; g_h_desc_cap = 0; }
    if (g_h_out)  { free(g_h_out);      g_h_out = NULL;  g_h_out_cap = 0; }
    if (g_stream) { cudaStreamDestroy(g_stream); g_stream = NULL; }
    pthread_mutex_unlock(&g_pool_mu);
}

static int quant_pack_device_locked(
    const uint16_t *d_bf16,
    int is_gate_up,
    uint64_t expert_offset,
    uint64_t count_chunk,
    uint64_t dims,
    uint64_t width,
    uint32_t *d_out_words,
    float *d_out_scale,
    void *stream_ptr
) {
    if (count_chunk == 0) return 0;
    if (dims == 0 || width == 0 || (dims % FP8G_BLK) != 0 || (width % FP8G_BLK) != 0) return -1;
    int rc = ensure_resources();
    if (rc) return rc;
    cudaStream_t stream = stream_ptr ? (cudaStream_t)stream_ptr : g_stream;

    uint32_t rows = is_gate_up ? (uint32_t)width : (uint32_t)dims;
    uint32_t cols = is_gate_up ? (uint32_t)dims  : (uint32_t)width;
    uint64_t blocks_per_exp = (uint64_t)(rows / FP8G_BLK) * (uint64_t)(cols / FP8G_BLK) * (is_gate_up ? 2ull : 1ull);
    uint64_t total_blocks = count_chunk * blocks_per_exp;
    if (total_blocks > 0x7FFFFFFFull) return -2;

    cudaError_t ce = cudaMemsetAsync(g_d_err, 0, sizeof(uint32_t), stream);
    if (ce != cudaSuccess) return (int)ce;

    if (is_gate_up) {
        bf16_to_fp8g_pack_kernel<true><<<(uint32_t)total_blocks, 256, 0, stream>>>(
            d_bf16, expert_offset, rows, cols, d_out_words, d_out_scale, g_d_err
        );
    } else {
        bf16_to_fp8g_pack_kernel<false><<<(uint32_t)total_blocks, 256, 0, stream>>>(
            d_bf16, expert_offset, rows, cols, d_out_words, d_out_scale, g_d_err
        );
    }
    ce = cudaGetLastError();
    if (ce != cudaSuccess) return (int)ce;

    uint32_t h_err = 0;
    ce = cudaMemcpyAsync(&h_err, g_d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
    if (ce != cudaSuccess) return (int)ce;
    ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) return (int)ce;
    if (h_err != 0) return 2;
    return 0;
}

extern "C" int xeno_cuda_quant_pack_bf16_device(
    const uint16_t *d_bf16,
    int is_gate_up,
    uint64_t expert_offset,
    uint64_t count_chunk,
    uint64_t dims,
    uint64_t width,
    uint32_t *d_out_words,
    float *d_out_scale,
    void *stream_ptr
) {
    pthread_mutex_lock(&g_pool_mu);
    int rc = quant_pack_device_locked(d_bf16, is_gate_up, expert_offset, count_chunk, dims, width, d_out_words, d_out_scale, stream_ptr);
    pthread_mutex_unlock(&g_pool_mu);
    return rc;
}

extern "C" int xeno_cuda_load_xnt_expert_tensor(
    int fd,
    uint64_t payload_file_off,
    uint64_t payload_len,
    const uint64_t *offsets,
    uint64_t n_blocks,
    int is_gate_up,
    uint64_t count,
    uint64_t dims,
    uint64_t width,
    uint64_t d_out_words,
    uint64_t d_out_scale
) {
    if (count == 0) return 0;
    if (fd < 0 || !offsets || !d_out_words || !d_out_scale) return -1;
    if (dims == 0 || width == 0 || (dims % FP8G_BLK) != 0 || (width % FP8G_BLK) != 0) return -1;

    uint64_t elems_per_expert = (is_gate_up ? 2ull : 1ull) * width * dims;
    uint64_t total_elems = count * elems_per_expert;
    uint64_t expected_blocks = (total_elems + XENO_V7_BLK - 1ull) / XENO_V7_BLK;
    if (n_blocks != expected_blocks) return -3;
    if ((elems_per_expert % XENO_V7_BLK) != 0) return -4;

    uint64_t blk_per_expert = elems_per_expert / XENO_V7_BLK;
    uint64_t bytes_per_expert = elems_per_expert * 2ull;

    pthread_mutex_lock(&g_pool_mu);
    uint64_t chunk_e = g_max_bf16_bytes / bytes_per_expert;
    if (chunk_e == 0) chunk_e = 1;
    if (chunk_e > count) chunk_e = count;

    int rc = ensure_resources();
    if (!rc) rc = ensure_dev_buf((void **)&g_d_bf16, &g_d_bf16_cap, (size_t)(chunk_e * bytes_per_expert));
    size_t need_desc = (size_t)(chunk_e * blk_per_expert);
    if (!rc) rc = ensure_host_buf((void **)&g_h_desc, &g_h_desc_cap, need_desc * sizeof(XenoXntBlockDesc));
    if (!rc) rc = ensure_dev_buf((void **)&g_d_desc, &g_d_desc_cap, need_desc * sizeof(XenoXntBlockDesc));

    for (uint64_t e0 = 0; !rc && e0 < count; e0 += chunk_e) {
        uint64_t ce = (count - e0 < chunk_e) ? (count - e0) : chunk_e;
        uint64_t b0 = e0 * blk_per_expert;
        uint64_t nb = ce * blk_per_expert;
        uint64_t b1 = b0 + nb;

        uint64_t rel_lo = offsets[b0];
        uint64_t rel_hi = (b1 < n_blocks) ? offsets[b1] : payload_len;
        if (rel_hi < rel_lo || rel_hi > payload_len) { rc = -5; break; }
        size_t span = (size_t)(rel_hi - rel_lo);

        for (uint64_t i = 0; i < nb; i++) {
            uint64_t off_i = offsets[b0 + i];
            uint64_t off_next = (b0 + i + 1 < n_blocks) ? offsets[b0 + i + 1] : payload_len;
            if (off_i < rel_lo || off_next < off_i || off_next > rel_hi) { rc = -6; break; }
            g_h_desc[i].in_off = off_i - rel_lo;
            g_h_desc[i].out_elem = i * XENO_V7_BLK;
            g_h_desc[i].valid_elems = XENO_V7_BLK;
            g_h_desc[i].flags = 0u;
        }
        if (rc) break;

        rc = ensure_host_buf((void **)&g_h_in, &g_h_in_cap, span);
        if (!rc) rc = ensure_dev_buf((void **)&g_d_in, &g_d_in_cap, span);
        if (!rc) rc = pread_all(fd, g_h_in, span, payload_file_off + rel_lo);
        if (rc) break;

        cudaError_t err;
        err = cudaMemcpyAsync(g_d_in, g_h_in, span, cudaMemcpyHostToDevice, g_stream);
        if (err != cudaSuccess) { rc = (int)err; break; }
        err = cudaMemcpyAsync(g_d_desc, g_h_desc, (size_t)nb * sizeof(XenoXntBlockDesc), cudaMemcpyHostToDevice, g_stream);
        if (err != cudaSuccess) { rc = (int)err; break; }

        int grid_dec = (int)((nb + XENO_CTA_BLK - 1ull) / XENO_CTA_BLK);
        xeno_decode_xnt_v3_kernel<<<grid_dec, (int)(XENO_CTA_BLK * 4u), 0, g_stream>>>(
            g_d_in, g_d_desc, nb, g_d_bf16
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) { rc = (int)err; break; }

        rc = quant_pack_device_locked(
            g_d_bf16,
            is_gate_up,
            e0,
            ce,
            dims,
            width,
            (uint32_t *)(uintptr_t)d_out_words,
            (float *)(uintptr_t)d_out_scale,
            g_stream
        );
    }
    pthread_mutex_unlock(&g_pool_mu);
    return rc;
}

extern "C" int xeno_cuda_quant_pack_bf16_expert_tensor(
    const uint16_t *h_bf16,
    int is_gate_up,
    uint64_t count,
    uint64_t dims,
    uint64_t width,
    uint64_t d_out_words,
    uint64_t d_out_scale
) {
    if (count == 0) return 0;
    if (!h_bf16 || !d_out_words || !d_out_scale) return -1;
    if (dims == 0 || width == 0 || (dims % FP8G_BLK) != 0 || (width % FP8G_BLK) != 0) return -1;

    uint64_t elems_per_expert = (is_gate_up ? 2ull : 1ull) * width * dims;
    uint64_t bytes_per_expert = elems_per_expert * 2ull;

    pthread_mutex_lock(&g_pool_mu);
    uint64_t chunk_e = g_max_bf16_bytes / bytes_per_expert;
    if (chunk_e == 0) chunk_e = 1;
    if (chunk_e > count) chunk_e = count;

    int rc = ensure_resources();
    if (!rc) rc = ensure_dev_buf((void **)&g_d_bf16, &g_d_bf16_cap, (size_t)(chunk_e * bytes_per_expert));

    for (uint64_t e0 = 0; !rc && e0 < count; e0 += chunk_e) {
        uint64_t ce = (count - e0 < chunk_e) ? (count - e0) : chunk_e;
        size_t chunk_bytes = (size_t)(ce * bytes_per_expert);
        cudaError_t err = cudaMemcpyAsync(
            g_d_bf16, h_bf16 + e0 * elems_per_expert, chunk_bytes, cudaMemcpyHostToDevice, g_stream
        );
        if (err != cudaSuccess) { rc = (int)err; break; }
        rc = quant_pack_device_locked(
            g_d_bf16,
            is_gate_up,
            e0,
            ce,
            dims,
            width,
            (uint32_t *)(uintptr_t)d_out_words,
            (float *)(uintptr_t)d_out_scale,
            g_stream
        );
    }
    pthread_mutex_unlock(&g_pool_mu);
    return rc;
}

/* Flush one contiguous batch of XNT1 blocks [file_lo, file_hi) in 1 pread + 1 GPU launch + 1 D2H. */
static int flush_decode_batch_locked(
    int fd,
    uint64_t file_lo,
    uint64_t file_hi,
    uint64_t total_blocks,
    uint64_t total_out_elems,
    const uint64_t *dst_elem_offs,
    const uint64_t *dst_elem_counts,
    uint16_t *const *dst_ptrs,
    uint64_t n_dsts
) {
    if (total_blocks == 0 || n_dsts == 0) return 0;
    size_t span = (size_t)(file_hi - file_lo);
    size_t out_bytes = (size_t)(total_out_elems * 2ull);
    size_t desc_bytes = (size_t)(total_blocks * sizeof(XenoXntBlockDesc));

    int rc = ensure_resources();
    if (!rc) rc = ensure_host_buf((void **)&g_h_in, &g_h_in_cap, span);
    if (!rc) rc = ensure_dev_buf((void **)&g_d_in, &g_d_in_cap, span);
    if (!rc) rc = ensure_dev_buf((void **)&g_d_desc, &g_d_desc_cap, desc_bytes);
    if (!rc) rc = ensure_dev_buf((void **)&g_d_bf16, &g_d_bf16_cap, out_bytes);
    if (!rc) rc = ensure_host_buf((void **)&g_h_out, &g_h_out_cap, out_bytes);
    if (!rc) rc = pread_all(fd, g_h_in, span, file_lo);
    if (rc) return rc;

    cudaError_t err;
    err = cudaMemcpyAsync(g_d_in, g_h_in, span, cudaMemcpyHostToDevice, g_stream);
    if (err != cudaSuccess) return (int)err;
    err = cudaMemcpyAsync(g_d_desc, g_h_desc, desc_bytes, cudaMemcpyHostToDevice, g_stream);
    if (err != cudaSuccess) return (int)err;

    int grid = (int)((total_blocks + XENO_CTA_BLK - 1ull) / XENO_CTA_BLK);
    xeno_decode_xnt_v3_kernel<<<grid, (int)(XENO_CTA_BLK * 4u), 0, g_stream>>>(
        g_d_in, g_d_desc, total_blocks, g_d_bf16
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    err = cudaMemcpyAsync(g_h_out, g_d_bf16, out_bytes, cudaMemcpyDeviceToHost, g_stream);
    if (err != cudaSuccess) return (int)err;
    err = cudaStreamSynchronize(g_stream);
    if (err != cudaSuccess) return (int)err;

    for (uint64_t i = 0; i < n_dsts; i++) {
        memcpy(dst_ptrs[i], g_h_out + dst_elem_offs[i], (size_t)(dst_elem_counts[i] * 2ull));
    }
    return 0;
}

/* Shard-wide batched GPU decoder for non-expert / non-PLE BF16 tensors.
 * Decodes arbitrarily many tensors (including sub-16384-element norms) into their
 * memfd destinations using bounded reusable cudaMalloc staging. */
extern "C" int xeno_cuda_decode_xnt_tensors_to_host(
    int fd,
    const XenoXntTensorSpan *tensors,
    uint64_t n_tensors
) {
    if (n_tensors == 0) return 0;
    if (fd < 0 || !tensors) return -1;

    pthread_mutex_lock(&g_pool_mu);
    const uint64_t max_out_elems = (g_max_bf16_bytes > (256ull << 20) ? g_max_bf16_bytes : (256ull << 20)) / 2ull;
    const uint64_t max_gap_bytes = 4ull << 20; /* don't pread across >4 MiB skipped expert/PLE holes */

    /* Temporary per-batch destination arrays (max n_tensors entries) */
    uint64_t *dst_elem_offs = (uint64_t *)malloc((size_t)n_tensors * sizeof(uint64_t));
    uint64_t *dst_elem_cnts = (uint64_t *)malloc((size_t)n_tensors * sizeof(uint64_t));
    uint16_t **dst_ptrs     = (uint16_t **)malloc((size_t)n_tensors * sizeof(uint16_t *));
    if (!dst_elem_offs || !dst_elem_cnts || !dst_ptrs) {
        free(dst_elem_offs); free(dst_elem_cnts); free(dst_ptrs);
        pthread_mutex_unlock(&g_pool_mu);
        return -31;
    }

    int rc = 0;
    uint64_t b_file_lo = 0, b_file_hi = 0;
    uint64_t b_blocks = 0, b_elems = 0, b_dsts = 0;
    uint64_t desc_cap_elems = g_h_desc_cap / sizeof(XenoXntBlockDesc);

    for (uint64_t ti = 0; !rc && ti < n_tensors; ti++) {
        const XenoXntTensorSpan *t = &tensors[ti];
        if (t->n_elems == 0 || t->n_blocks == 0) continue;
        if (!t->offsets || !t->h_out_bf16) { rc = -1; break; }

        uint64_t blk_i = 0;
        while (!rc && blk_i < t->n_blocks) {
            uint64_t rem_elems = t->n_elems - blk_i * XENO_V7_BLK;
            uint64_t take_blocks = t->n_blocks - blk_i;
            uint64_t take_elems = rem_elems;
            if (take_elems > max_out_elems) {
                take_blocks = max_out_elems / XENO_V7_BLK;
                if (take_blocks == 0) take_blocks = 1;
                take_elems = take_blocks * XENO_V7_BLK;
                if (take_elems > rem_elems) take_elems = rem_elems;
            }
            uint64_t rel_lo = t->offsets[blk_i];
            uint64_t blk_end = blk_i + take_blocks;
            uint64_t rel_hi = (blk_end < t->n_blocks) ? t->offsets[blk_end] : t->payload_len;
            if (rel_hi < rel_lo || rel_hi > t->payload_len) { rc = -5; break; }
            uint64_t f_lo = t->payload_file_off + rel_lo;
            uint64_t f_hi = t->payload_file_off + rel_hi;

            int need_flush = 0;
            if (b_dsts > 0) {
                if (b_elems + take_elems > max_out_elems) need_flush = 1;
                else if (f_lo < b_file_lo || f_lo > b_file_hi + max_gap_bytes) need_flush = 1;
                else if (f_hi < b_file_hi) need_flush = 1;
            }
            if (need_flush) {
                rc = flush_decode_batch_locked(
                    fd, b_file_lo, b_file_hi, b_blocks, b_elems,
                    dst_elem_offs, dst_elem_cnts, dst_ptrs, b_dsts
                );
                b_blocks = 0; b_elems = 0; b_dsts = 0;
                if (rc) break;
            }

            if (b_dsts == 0) {
                b_file_lo = f_lo;
                b_file_hi = f_hi;
            } else {
                if (f_hi > b_file_hi) b_file_hi = f_hi;
            }

            if (b_blocks + take_blocks > desc_cap_elems) {
                size_t new_cap = (size_t)((b_blocks + take_blocks) * 2ull);
                if (new_cap < 4096) new_cap = 4096;
                uint64_t old_bytes = b_blocks * sizeof(XenoXntBlockDesc);
                XenoXntBlockDesc *nb = NULL;
                if (posix_memalign((void **)&nb, 4096, new_cap * sizeof(XenoXntBlockDesc)) != 0 || !nb) {
                    rc = -31; break;
                }
                if (g_h_desc && old_bytes > 0) memcpy(nb, g_h_desc, (size_t)old_bytes);
                if (g_h_desc) free(g_h_desc);
                g_h_desc = nb;
                g_h_desc_cap = new_cap * sizeof(XenoXntBlockDesc);
                desc_cap_elems = new_cap;
            }

            uint64_t base_elem = b_elems;
            for (uint64_t k = 0; k < take_blocks; k++) {
                uint64_t idx = blk_i + k;
                uint64_t abs_in = t->payload_file_off + t->offsets[idx];
                uint64_t valid = take_elems - k * XENO_V7_BLK;
                if (valid > XENO_V7_BLK) valid = XENO_V7_BLK;
                g_h_desc[b_blocks + k].in_off = abs_in - b_file_lo;
                g_h_desc[b_blocks + k].out_elem = base_elem + k * XENO_V7_BLK;
                g_h_desc[b_blocks + k].valid_elems = (uint32_t)valid;
                g_h_desc[b_blocks + k].flags = 0u;
            }

            dst_elem_offs[b_dsts] = base_elem;
            dst_elem_cnts[b_dsts] = take_elems;
            dst_ptrs[b_dsts] = t->h_out_bf16 + blk_i * XENO_V7_BLK;
            b_dsts++;
            b_blocks += take_blocks;
            b_elems += take_elems;
            blk_i = blk_end;
        }
    }

    if (!rc && b_dsts > 0) {
        rc = flush_decode_batch_locked(
            fd, b_file_lo, b_file_hi, b_blocks, b_elems,
            dst_elem_offs, dst_elem_cnts, dst_ptrs, b_dsts
        );
    }

    free(dst_elem_offs);
    free(dst_elem_cnts);
    free(dst_ptrs);
    pthread_mutex_unlock(&g_pool_mu);
    return rc;
}

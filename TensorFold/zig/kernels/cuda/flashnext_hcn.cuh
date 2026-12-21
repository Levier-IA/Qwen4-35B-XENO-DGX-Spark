// Flash Next's BF16 read-out on prompt tiles: the normalize folded into the down and the up+mix, the chain's bits.
#pragma once

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <stdint.h>

#include "common/fold.cuh"
#include "common/glue_math.cuh"
#include "common/qmm_frag.cuh"

namespace hcn {
using namespace qmm_frag;
using tf_glue::bf;
using tf_glue::rbf;

__device__ __forceinline__ float bsig(float x) { return rbf(tf_glue::tf_sigmoid(x)); }

// Fast hardware sigmoid/SiLU for BF16/E4M3-rounded HCN epilogues: ~22-bit accuracy (15+ bits finer than BF16),
// eliminates 40-insn software Taylor tf_exp + IEEE div CALLs that bloated HCN kernels to 217-286 KiB SASS!
__device__ __forceinline__ float fast_sig_(float x) {
    return __fdividef(1.0f, 1.0f + __expf(-x));
}
__device__ __forceinline__ float fast_silu_(float x) {
    return __fdividef(x, 1.0f + __expf(-x));
}

// fn_hc_normalize2's row scale: the stream's 256-column square sums in order, then tf_common::rms_scale
__device__ __forceinline__ float rinv_of(const float* __restrict__ pss, long long r, int st, int NC, int SS, int D, float eps) {
    const float total = tf_common::sum_rn(NC, [&](int c) { return pss[(r * NC + c) * SS + st]; });
    return tf_common::rms_scale(total, D, eps);
}

// down: [rows, K] normed streams x [N <= 336, K] bf16 weights -> fp32 [rows, N]; 16 MT rows a CTA
constexpr int DN_THREADS = 224;  // 7 warps, three n8 tiles each: columns [0, 160) and [160, 336)
constexpr int DN_SPLIT = 20;     // n8 tiles of the first column tile
constexpr int DN_SS = 8;         // streams at most

template <int MT, int STAGES>
struct DnShape {
    static constexpr int BM = 16 * MT;
    static constexpr int STAGE = BM * 128;
    static constexpr int SMEM = STAGES * STAGE + BM * DN_SS * 4;
};

// RZ rounds the normed rows toward zero: the kernel contract's planted control, never an engine kernel
template <int MT, int STAGES, bool RZ = false, bool FUSE_ACT = false>
__device__ __forceinline__ void down_body(const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS,
                                          const float* __restrict__ SCALE, const uint2* __restrict__ W,
                                          float* __restrict__ PART, int M, int N, int K, int SK, int D, int NC, int SS,
                                          float eps, __nv_bfloat16* __restrict__ ACT_OUT = nullptr,
                                          __nv_bfloat16* __restrict__ INJ_OUT = nullptr, int HAS_INJ = 0) {
    using S = DnShape<MT, STAGES>;
    constexpr int BM = S::BM;
    extern __shared__ __align__(128) unsigned char buf[];
    float* rinv_s = reinterpret_cast<float*>(buf + STAGES * S::STAGE);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g8 = lane >> 2, t4 = lane & 3;
    const int KG = K / 64, per = KG / SK;
    const int ct = blockIdx.x & 1, m0 = (blockIdx.x >> 1) * BM;
    if constexpr (FUSE_ACT) qmm_frag::grid_wait();

    for (int i = tid; i < BM * SS; i += DN_THREADS)
        rinv_s[(i / SS) * DN_SS + i % SS] = rinv_of(PSS, min(m0 + i / SS, M - 1), i % SS, NC, SS, D, eps);

    const uint2* wp[3];
    bool valid[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int n8 = ct * DN_SPLIT + warp * 3 + j;
        valid[j] = n8 * 8 < N && (ct == 1 || n8 < DN_SPLIT);
        wp[j] = W + static_cast<size_t>(n8 >> 3) * KG * 1024 + (n8 & 7) * 128 + lane;
    }

    auto stage = [&](int s) { return buf + s * S::STAGE; };
    auto load = [&](int s, int g) {
        unsigned char* p = stage(s);
        for (int c = tid; c < BM * 8; c += DN_THREADS) {
            const int r = c >> 3, ch = c & 7, row = min(m0 + r, M - 1);
            cp16z(p + r * 128 + swz<8>(r, ch) * 16, H + static_cast<size_t>(row) * K + g * 64 + ch * 8, m0 + r < M);
        }
    };
    auto loadb = [&](int g, uint2 (&b)[3][4]) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) b[j][kt] = valid[j] ? __ldg(wp[j] + static_cast<size_t>(g) * 1024 + kt * 32) : make_uint2(0u, 0u);
    };

    float acc[MT][3][4], tot[MT][3][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < KG) load(s, s);
        commit();
    }
    uint2 bufa[3][4], bufb[3][4];
    loadb(0, bufa);

    auto body = [&](int it, uint2 (&cur)[3][4], uint2 (&nxt)[3][4]) {
        wait<STAGES - 2>();
        __syncthreads();
        const int next = it + STAGES - 1;
        if (next < KG) load(next % STAGES, next);
        commit();
        if (it + 1 < KG) loadb(it + 1, nxt);
        unsigned char* p = stage(it % STAGES);
        {
            // x = bf16(h * rinv[row, stream] * scale[k]) as fn_hc_normalize2 rounds it, in place
            const int s_id = (it * 64) / D;
            for (int c = tid; c < BM * 8; c += DN_THREADS) {
                const int r = c >> 3, ch = c & 7;
                uint4* cell = reinterpret_cast<uint4*>(p + r * 128 + swz<8>(r, ch) * 16);
                const uint4 raw = *cell;
                const __nv_bfloat16* hv = reinterpret_cast<const __nv_bfloat16*>(&raw);
                const float rv = rinv_s[r * DN_SS + s_id];
                const float4 sa = __ldg(reinterpret_cast<const float4*>(SCALE + it * 64 + ch * 8));
                const float4 sb = __ldg(reinterpret_cast<const float4*>(SCALE + it * 64 + ch * 8 + 4));
                const float sv[8] = {sa.x, sa.y, sa.z, sa.w, sb.x, sb.y, sb.z, sb.w};
                __nv_bfloat16 o8[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float v = __fmul_rn(__fmul_rn(bf(hv[i]), rv), sv[i]);
                    if constexpr (RZ) o8[i] = __float2bfloat16_rz(v);
                    else o8[i] = __float2bfloat16_rn(v);
                }
                *cell = *reinterpret_cast<const uint4*>(o8);
            }
        }
        __syncthreads();
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t a[MT][4];
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                const int r = i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int ch = kt * 2 + (lane >> 4);
                ldmatrix4(a[i], p + r * 128 + swz<8>(r, ch) * 16);
            }
#pragma unroll
            for (int j = 0; j < 3; ++j)
                if (valid[j]) {
#pragma unroll
                    for (int i = 0; i < MT; ++i) mma(acc[i][j], a[i], cur[j][kt].x, cur[j][kt].y);
                }
        }
        if ((it + 1) % per == 0) {
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int j = 0; j < 3; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        tot[i][j][e] = it + 1 == per ? acc[i][j][e] : __fadd_rn(tot[i][j][e], acc[i][j][e]);
                        acc[i][j][e] = 0.0f;
                    }
        }
    };
    for (int it = 0; it < KG; it += 2) {
        body(it, bufa, bufb);
        if (it + 1 < KG) body(it + 1, bufb, bufa);
    }
    wait<0>();
    if constexpr (FUSE_ACT) {
        qmm_frag::grid_launch();
        const float inv_s = (SS == 4) ? 0.25f : __fdividef(1.0f, static_cast<float>(SS));
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                if (!valid[j]) continue;
                const int col = (ct * DN_SPLIT + warp * 3 + j) * 8 + 2 * t4;
                const bool is_inj_tile = HAS_INJ && (col >= 256);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row = m0 + i * 16 + g8 + h * 8;
                    if (row >= M) continue;
                    const float v0 = rbf(__fmul_rn(rbf(tot[i][j][2 * h]), inv_s));
                    const float v1 = rbf(__fmul_rn(rbf(tot[i][j][2 * h + 1]), inv_s));
                    if (!is_inj_tile) {
                        if (col + 1 < 256) {
                            *reinterpret_cast<__nv_bfloat162*>(ACT_OUT + static_cast<size_t>(row) * 256 + col) =
                                __floats2bfloat162_rn(fast_silu_(v0), fast_silu_(v1));
                        } else if (col < 256) {
                            ACT_OUT[static_cast<size_t>(row) * 256 + col] = __float2bfloat16_rn(fast_silu_(v0));
                        }
                    } else {
                        if (col < 256 + SS) INJ_OUT[static_cast<size_t>(row) * SS + (col - 256)] = __float2bfloat16_rn(__fmul_rn(2.0f, rbf(fast_sig_(v0))));
                        if (col + 1 < 256 + SS) INJ_OUT[static_cast<size_t>(row) * SS + (col + 1 - 256)] = __float2bfloat16_rn(__fmul_rn(2.0f, rbf(fast_sig_(v1))));
                    }
                }
            }
    } else {
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            if (!valid[j]) continue;
            const int col = (ct * DN_SPLIT + warp * 3 + j) * 8 + 2 * t4;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + i * 16 + g8 + h * 8;
                if (row >= M) continue;
                float* dst = PART + static_cast<size_t>(row) * N + col;
                if (col + 1 < N) {
                    if ((N & 1) == 0) *reinterpret_cast<float2*>(dst) = make_float2(tot[i][j][2 * h], tot[i][j][2 * h + 1]);
                    else {
                        dst[0] = tot[i][j][2 * h];
                        dst[1] = tot[i][j][2 * h + 1];
                    }
                } else if (col < N) dst[0] = tot[i][j][2 * h];
            }
        }
    }
}

// fast_sig_ / fast_silu_ defined at top of namespace hcn.

// up + mix: act times [4 D, K] bf16 weights, gated onto the normed streams, mixed; a CTA 16 MT rows by 32 columns.
template <int MT, int KG>
struct UpShape {
    static constexpr int BM = 16 * MT;
    static constexpr int K = KG * 64;
    static constexpr int A = BM * K * 2;                          // act rows, swizzled by 128-byte groups
    static constexpr int PARTS = BM * 4 * 32 * 4 + BM * 32 * 4;  // each stream's terms, then the mixed rows (on A)
    static constexpr int HS = BM * 4 * 32 * 2;                    // the streams' 32 dimensions of the CTA's rows
    static constexpr int RV = BM * 4 * 4;
    static constexpr int SMEM = (A > PARTS ? A : PARTS) + HS + RV;
};

// RAW gates the up rows before their bf16 rounding: the kernel contract's planted control, never an engine kernel
template <int MT, int KG, bool RAW = false>
__device__ __forceinline__ void upmix_body(const __nv_bfloat16* __restrict__ ACT, const uint2* __restrict__ W,
                                           const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS,
                                           const float* __restrict__ SCALE, __nv_bfloat16* __restrict__ MIXED,
                                           float* __restrict__ XSM, int M, int D, int NC, float eps) {
    using S = UpShape<MT, KG>;
    constexpr int BM = S::BM, K = S::K, SS = 4;
    extern __shared__ __align__(128) unsigned char buf[];
    unsigned char* As = buf;
    constexpr int ABYTES = S::A > S::PARTS ? S::A : S::PARTS;
    __nv_bfloat16* Hs = reinterpret_cast<__nv_bfloat16*>(buf + ABYTES);
    float* rinv_s = reinterpret_cast<float*>(buf + ABYTES + S::HS);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g8 = lane >> 2, t4 = lane & 3;
    const int dt = D / 32;
    const int m0 = (blockIdx.x / dt) * BM, d0 = (blockIdx.x % dt) * 32;
    const int sw = warp >> 1, q0 = (warp & 1) * 2;

    // this warp's weights: the stream's two n8 tiles, every k16 step, straight from memory
    uint2 b[KG][4][2];
    const uint2* wp[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int c8 = sw * D + d0 + (q0 + j) * 8;
        wp[j] = W + static_cast<size_t>(c8 >> 6) * KG * 1024 + ((c8 >> 3) & 7) * 128 + lane;
    }
#pragma unroll
    for (int g = 0; g < KG; ++g)
#pragma unroll
        for (int kt = 0; kt < 4; ++kt)
#pragma unroll
            for (int j = 0; j < 2; ++j) b[g][kt][j] = __ldg(wp[j] + g * 1024 + kt * 32);

    // Preload H and PSS before waiting on ACT from fused down_act (PDL overlap).
    for (int c = tid; c < BM * SS * 4; c += 256) {
        const int r = c / (SS * 4), s = (c >> 2) % SS, q = c & 3, row = min(m0 + r, M - 1);
        cp16z(reinterpret_cast<unsigned char*>(Hs) + ((r * SS + s) * 32 + q * 8) * 2,
              H + static_cast<size_t>(row) * (SS * D) + s * D + d0 + q * 8, m0 + r < M);
    }
    for (int i = tid; i < BM * SS; i += 256) rinv_s[i] = rinv_of(PSS, min(m0 + i / SS, M - 1), i % SS, NC, SS, D, eps);
    qmm_frag::grid_wait();
    for (int c = tid; c < BM * (K / 8); c += 256) {
        const int r = c / (K / 8), cc = c % (K / 8), g = cc >> 3, ch = cc & 7, row = min(m0 + r, M - 1);
        cp16z(As + r * (K * 2) + g * 128 + swz<8>(r, ch) * 16, ACT + static_cast<size_t>(row) * K + cc * 8, m0 + r < M);
    }
    commit();
    wait<0>();
    __syncthreads();

    float acc[MT][2][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
#pragma unroll
    for (int g = 0; g < KG; ++g)
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t a[MT][4];
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                const int r = i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int ch = kt * 2 + (lane >> 4);
                ldmatrix4(a[i], As + r * (K * 2) + g * 128 + swz<8>(r, ch) * 16);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int i = 0; i < MT; ++i) mma(acc[i][j], a[i], b[g][kt][j].x, b[g][kt][j].y);
        }
    __syncthreads();  // A is dead: its bytes now hold the terms
    qmm_frag::grid_launch();
    float* part = reinterpret_cast<float*>(As);
    float* mixed_s = part + BM * 4 * 32;
    float sc_reg[2][2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int dd0 = (q0 + j) * 8 + 2 * t4;
        const float2 sv = __ldg(reinterpret_cast<const float2*>(SCALE + sw * D + d0 + dd0));
        sc_reg[j][0] = sv.x;
        sc_reg[j][1] = sv.y;
    }
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int rr = i * 16 + g8 + 8 * (e >> 1), dd = (q0 + j) * 8 + 2 * t4 + (e & 1);
                const float nv = rbf(__fmul_rn(__fmul_rn(bf(Hs[(rr * SS + sw) * 32 + dd]), rinv_s[rr * SS + sw]), sc_reg[j][e & 1]));
                const float gate = rbf(fast_sig_(RAW ? acc[i][j][e] : rbf(acc[i][j][e])));
                part[(sw * BM + rr) * 32 + dd] = rbf(__fmul_rn(gate, nv));
            }
    __syncthreads();
    for (int e = tid; e < BM * 32; e += 256) {
        const int rr = e >> 5, dd = e & 31;
        float total = 0.0f;
#pragma unroll
        for (int s = 0; s < SS; ++s) total = __fadd_rn(total, part[(s * BM + rr) * 32 + dd]);
        const float m = rbf(__fmul_rn(total, 0.25f));
        if (XSM != nullptr) mixed_s[e] = m;
        if (m0 + rr < M) MIXED[static_cast<size_t>(m0 + rr) * D + d0 + dd] = __float2bfloat16_rn(m);
    }
    if (XSM != nullptr) {
        __syncthreads();
        if (tid < BM && m0 + tid < M) {
            float sum = 0.0f;
            for (int k = 0; k < 32; ++k) sum = __fadd_rn(sum, mixed_s[tid * 32 + k]);
            XSM[static_cast<size_t>(m0 + tid) * dt + d0 / 32] = sum;
        }
    }
}

#if __CUDA_ARCH__ >= 890
__device__ __forceinline__ float max_abs4_(float a, float b, float c, float d) {
    return fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d)));
}
__device__ __forceinline__ uint32_t f4_e4m3x4_(float a, float b, float c, float d, float inv) {
    uint16_t e0, e1;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e0) : "f"(a * inv), "f"(b * inv));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e1) : "f"(c * inv), "f"(d * inv));
    return static_cast<uint32_t>(e0) | (static_cast<uint32_t>(e1) << 16);
}
__device__ __forceinline__ void mma_fp8_z_(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    const float z = 0.0f;
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(z));
}
__device__ __forceinline__ void mma_fp8_a_(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

template <int MT, int STAGES>
struct DnFp8Shape {
    static constexpr int BM = 16 * MT;
    static constexpr int STAGE = BM * 128;
    static constexpr int XQ = BM * 64;
    static constexpr int XSC = BM * 4;
    static constexpr int SMEM = STAGES * STAGE + XQ + XSC + BM * DN_SS * 4;
};

// FP8G W8A8 fused down: normalize H on-chip, quantize 1x64 E4M3 in kin() order, FP8 Tensor Core MMA against FP8G W+WS.
template <int MT, int STAGES>
__device__ __forceinline__ void down_fp8g_body(const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS,
                                               const float* __restrict__ SCALE, const uint4* __restrict__ W,
                                               const float2* __restrict__ WS, float* __restrict__ PART, int M, int N,
                                               int K, int D, int NC, int SS, float eps) {
    using S = DnFp8Shape<MT, STAGES>;
    constexpr int BM = S::BM;
    extern __shared__ __align__(128) unsigned char buf[];
    unsigned char* xq_s = buf + STAGES * S::STAGE;
    float* xsc_s = reinterpret_cast<float*>(xq_s + S::XQ);
    float* rinv_s = xsc_s + BM;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g8 = lane >> 2, t4 = lane & 3;
    const int KG = K / 64;
    const int ct = blockIdx.x & 1, m0 = (blockIdx.x >> 1) * BM;

    for (int i = tid; i < BM * SS; i += DN_THREADS)
        rinv_s[(i / SS) * DN_SS + i % SS] = rinv_of(PSS, min(m0 + i / SS, M - 1), i % SS, NC, SS, D, eps);

    const uint4* wp[3];
    const float2* sp[3];
    bool valid[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int n8 = ct * DN_SPLIT + warp * 3 + j;
        valid[j] = n8 * 8 < N && (ct == 1 || n8 < DN_SPLIT);
        wp[j] = W + static_cast<size_t>(n8 >> 3) * KG * 256 + (n8 & 7) * 32 + lane;
        sp[j] = WS + static_cast<size_t>(n8 >> 3) * KG * 32 + (n8 & 7) * 4 + t4;
    }

    auto stage = [&](int s) { return buf + s * S::STAGE; };
    auto load = [&](int s, int g) {
        unsigned char* p = stage(s);
        for (int c = tid; c < BM * 8; c += DN_THREADS) {
            const int r = c >> 3, ch = c & 7, row = min(m0 + r, M - 1);
            cp16z(p + r * 128 + swz<8>(r, ch) * 16, H + static_cast<size_t>(row) * K + g * 64 + ch * 8, m0 + r < M);
        }
    };
    auto loadb = [&](int g, uint4 (&wb)[3], float2 (&sb)[3]) {
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            if (valid[j]) {
                wb[j] = __ldg(wp[j] + static_cast<size_t>(g) * 256);
                sb[j] = __ldg(sp[j] + static_cast<size_t>(g) * 32);
            } else {
                wb[j] = make_uint4(0u, 0u, 0u, 0u);
                sb[j] = make_float2(0.0f, 0.0f);
            }
        }
    };

    float acc[MT][3][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < KG) load(s, s);
        commit();
    }

    for (int it = 0; it < KG; ++it) {
        wait<STAGES - 2>();
        __syncthreads();
        const int next = it + STAGES - 1;
        if (next < KG) load(next % STAGES, next);
        commit();
        const unsigned char* p = stage(it % STAGES);
#if __CUDA_ARCH__ >= 890
        const int s_id = (it * 64) / D;
        for (int c = tid; c < BM * 8; c += DN_THREADS) {
            const int r = c >> 3, ch = c & 7;
            const uint4 raw = *reinterpret_cast<const uint4*>(p + r * 128 + swz<8>(r, ch) * 16);
            const __nv_bfloat16* hv = reinterpret_cast<const __nv_bfloat16*>(&raw);
            const float rv = rinv_s[r * DN_SS + s_id];
            const float4 sca = __ldg(reinterpret_cast<const float4*>(SCALE + it * 64 + ch * 8));
            const float4 scb = __ldg(reinterpret_cast<const float4*>(SCALE + it * 64 + ch * 8 + 4));
            const float v0 = __fmul_rn(__fmul_rn(bf(hv[0]), rv), sca.x);
            const float v1 = __fmul_rn(__fmul_rn(bf(hv[1]), rv), sca.y);
            const float v2 = __fmul_rn(__fmul_rn(bf(hv[2]), rv), sca.z);
            const float v3 = __fmul_rn(__fmul_rn(bf(hv[3]), rv), sca.w);
            const float v4 = __fmul_rn(__fmul_rn(bf(hv[4]), rv), scb.x);
            const float v5 = __fmul_rn(__fmul_rn(bf(hv[5]), rv), scb.y);
            const float v6 = __fmul_rn(__fmul_rn(bf(hv[6]), rv), scb.z);
            const float v7 = __fmul_rn(__fmul_rn(bf(hv[7]), rv), scb.w);
            float am = fmaxf(max_abs4_(v0, v1, v2, v3), max_abs4_(v4, v5, v6, v7));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
            const float inv = am > 0.0f ? __fdividef(448.0f, am) : 0.0f;
            const uint32_t q0 = f4_e4m3x4_(v0, v1, v2, v3, inv);
            const uint32_t q1 = f4_e4m3x4_(v4, v5, v6, v7, inv);
            const uint32_t q0p = __shfl_xor_sync(0xffffffffu, q0, 1);
            const uint32_t q1p = __shfl_xor_sync(0xffffffffu, q1, 1);
            uint32_t o0, o1;
            if ((ch & 1) == 0) {
                o0 = (q0 & 0xFFFFu) | ((q0p & 0xFFFFu) << 16);
                o1 = (q0 >> 16) | (q0p & 0xFFFF0000u);
            } else {
                o0 = (q1p & 0xFFFFu) | ((q1 & 0xFFFFu) << 16);
                o1 = (q1p >> 16) | (q1 & 0xFFFF0000u);
            }
            *reinterpret_cast<uint2*>(xq_s + r * 64 + swz<4>(r, ch >> 1) * 16 + (ch & 1) * 8) = make_uint2(o0, o1);
            if (ch == 0) xsc_s[r] = am * (1.0f / 448.0f);
        }
        __syncthreads();
        // Single-buffered L2-resident weight load AFTER quant loop keeps peak regs <= 128 (2 blocks/SM).
        uint4 wcur[3];
        float2 scur[3];
        loadb(it, wcur, scur);
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            uint32_t qa0[4], qa1[4];
            const int r = i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
            ldmatrix4(qa0, xq_s + r * 64 + swz<4>(r, 0 + (lane >> 4)) * 16);
            ldmatrix4(qa1, xq_s + r * 64 + swz<4>(r, 2 + (lane >> 4)) * 16);
            const float xa = xsc_s[i * 16 + g8];
            const float xb = xsc_s[i * 16 + g8 + 8];
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                if (!valid[j]) continue;
                float d[4];
                mma_fp8_z_(d, qa0, wcur[j].x, wcur[j].y);
                mma_fp8_a_(d, qa1, wcur[j].z, wcur[j].w);
                acc[i][j][0] = __fmaf_rn(d[0], scur[j].x * xa, acc[i][j][0]);
                acc[i][j][1] = __fmaf_rn(d[1], scur[j].y * xa, acc[i][j][1]);
                acc[i][j][2] = __fmaf_rn(d[2], scur[j].x * xb, acc[i][j][2]);
                acc[i][j][3] = __fmaf_rn(d[3], scur[j].y * xb, acc[i][j][3]);
            }
        }
#endif
    }
    wait<0>();
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            if (!valid[j]) continue;
            const int col = (ct * DN_SPLIT + warp * 3 + j) * 8 + 2 * t4;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + i * 16 + g8 + h * 8;
                if (row >= M) continue;
                float* dst = PART + static_cast<size_t>(row) * N + col;
                if (col + 1 < N) {
                    if ((N & 1) == 0) *reinterpret_cast<float2*>(dst) = make_float2(acc[i][j][2 * h], acc[i][j][2 * h + 1]);
                    else {
                        dst[0] = acc[i][j][2 * h];
                        dst[1] = acc[i][j][2 * h + 1];
                    }
                } else if (col < N) dst[0] = acc[i][j][2 * h];
            }
        }
}

// FP8G W8A8 fused down + reduce_act + 1x64 kin() E4M3 quant: 6 warps (192 threads), DN_SPLIT=16 ([0..128) / [128..260)).
// Eliminates 80 fn_hcn_reduce_act_fp8g launches + 80 s.hc_part HBM roundtrips per prefill chunk with 0 extra SMEM.
constexpr int DN_FP8_ACT_THREADS = 192;
constexpr int DN_FP8_ACT_SPLIT = 16;

template <int MT, int STAGES>
__device__ __forceinline__ void down_fp8g_act_body(
        const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS,
        const float* __restrict__ SCALE, const uint4* __restrict__ W,
        const float2* __restrict__ WS, uint8_t* __restrict__ ACT_Q, float* __restrict__ ACT_SC,
        __nv_bfloat16* __restrict__ INJ_OUT, int HAS_INJ, int M, int N,
        int K, int D, int NC, int SS, float eps) {
    using S = DnFp8Shape<MT, STAGES>;
    constexpr int BM = S::BM;
    extern __shared__ __align__(128) unsigned char buf[];
    unsigned char* xq_s = buf + STAGES * S::STAGE;
    float* xsc_s = reinterpret_cast<float*>(xq_s + S::XQ);
    float* rinv_s = xsc_s + BM;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g8 = lane >> 2, t4 = lane & 3;
    const int KG = K / 64;
    const int ct = blockIdx.x & 1, m0 = (blockIdx.x >> 1) * BM;
    qmm_frag::grid_wait();

    for (int i = tid; i < BM * SS; i += DN_FP8_ACT_THREADS)
        rinv_s[(i / SS) * DN_SS + i % SS] = rinv_of(PSS, min(m0 + i / SS, M - 1), i % SS, NC, SS, D, eps);

    const uint4* wp[3];
    const float2* sp[3];
    bool valid[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int n8 = ct * DN_FP8_ACT_SPLIT + warp * 3 + j;
        valid[j] = n8 * 8 < N && (ct == 1 || n8 < DN_FP8_ACT_SPLIT);
        wp[j] = W + static_cast<size_t>(n8 >> 3) * KG * 256 + (n8 & 7) * 32 + lane;
        sp[j] = WS + static_cast<size_t>(n8 >> 3) * KG * 32 + (n8 & 7) * 4 + t4;
    }

    auto stage = [&](int s) { return buf + s * S::STAGE; };
    auto load = [&](int s, int g) {
        unsigned char* p = stage(s);
        for (int c = tid; c < BM * 8; c += DN_FP8_ACT_THREADS) {
            const int r = c >> 3, ch = c & 7, row = min(m0 + r, M - 1);
            cp16z(p + r * 128 + swz<8>(r, ch) * 16, H + static_cast<size_t>(row) * K + g * 64 + ch * 8, m0 + r < M);
        }
    };
    auto loadb = [&](int g, uint4 (&wb)[3], float2 (&sb)[3]) {
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            if (valid[j]) {
                wb[j] = __ldg(wp[j] + static_cast<size_t>(g) * 256);
                sb[j] = __ldg(sp[j] + static_cast<size_t>(g) * 32);
            } else {
                wb[j] = make_uint4(0u, 0u, 0u, 0u);
                sb[j] = make_float2(0.0f, 0.0f);
            }
        }
    };

    float acc[MT][3][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < KG) load(s, s);
        commit();
    }

    constexpr bool DB_W = true;
    uint4 wcur[3], wnxt[DB_W ? 3 : 1];
    float2 scur[3], snxt[DB_W ? 3 : 1];
    if constexpr (DB_W) {
        if (KG > 0) loadb(0, wcur, scur);
    }

    for (int it = 0; it < KG; ++it) {
        wait<STAGES - 2>();
        __syncthreads();
        const int next = it + STAGES - 1;
        if (next < KG) load(next % STAGES, next);
        commit();
        const unsigned char* p = stage(it % STAGES);
#if __CUDA_ARCH__ >= 890
        const int s_id = (it * 64) / D;
        for (int c = tid; c < BM * 8; c += DN_FP8_ACT_THREADS) {
            const int r = c >> 3, ch = c & 7;
            const uint4 raw = *reinterpret_cast<const uint4*>(p + r * 128 + swz<8>(r, ch) * 16);
            const __nv_bfloat16* hv = reinterpret_cast<const __nv_bfloat16*>(&raw);
            const float rv = rinv_s[r * DN_SS + s_id];
            const float4 sca = __ldg(reinterpret_cast<const float4*>(SCALE + it * 64 + ch * 8));
            const float4 scb = __ldg(reinterpret_cast<const float4*>(SCALE + it * 64 + ch * 8 + 4));
            const float v0 = __fmul_rn(__fmul_rn(bf(hv[0]), rv), sca.x);
            const float v1 = __fmul_rn(__fmul_rn(bf(hv[1]), rv), sca.y);
            const float v2 = __fmul_rn(__fmul_rn(bf(hv[2]), rv), sca.z);
            const float v3 = __fmul_rn(__fmul_rn(bf(hv[3]), rv), sca.w);
            const float v4 = __fmul_rn(__fmul_rn(bf(hv[4]), rv), scb.x);
            const float v5 = __fmul_rn(__fmul_rn(bf(hv[5]), rv), scb.y);
            const float v6 = __fmul_rn(__fmul_rn(bf(hv[6]), rv), scb.z);
            const float v7 = __fmul_rn(__fmul_rn(bf(hv[7]), rv), scb.w);
            float am = fmaxf(max_abs4_(v0, v1, v2, v3), max_abs4_(v4, v5, v6, v7));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
            const float inv = am > 0.0f ? __fdividef(448.0f, am) : 0.0f;
            const uint32_t q0 = f4_e4m3x4_(v0, v1, v2, v3, inv);
            const uint32_t q1 = f4_e4m3x4_(v4, v5, v6, v7, inv);
            const uint32_t q0p = __shfl_xor_sync(0xffffffffu, q0, 1);
            const uint32_t q1p = __shfl_xor_sync(0xffffffffu, q1, 1);
            uint32_t o0, o1;
            if ((ch & 1) == 0) {
                o0 = (q0 & 0xFFFFu) | ((q0p & 0xFFFFu) << 16);
                o1 = (q0 >> 16) | (q0p & 0xFFFF0000u);
            } else {
                o0 = (q1p & 0xFFFFu) | ((q1 & 0xFFFFu) << 16);
                o1 = (q1p >> 16) | (q1 & 0xFFFF0000u);
            }
            *reinterpret_cast<uint2*>(xq_s + r * 64 + swz<4>(r, ch >> 1) * 16 + (ch & 1) * 8) = make_uint2(o0, o1);
            if (ch == 0) xsc_s[r] = am * (1.0f / 448.0f);
        }
        __syncthreads();
        if constexpr (DB_W) {
            if (it + 1 < KG) loadb(it + 1, wnxt, snxt);
        } else {
            loadb(it, wcur, scur);
        }
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            uint32_t qa0[4], qa1[4];
            const int r = i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
            ldmatrix4(qa0, xq_s + r * 64 + swz<4>(r, 0 + (lane >> 4)) * 16);
            ldmatrix4(qa1, xq_s + r * 64 + swz<4>(r, 2 + (lane >> 4)) * 16);
            const float xa = xsc_s[i * 16 + g8];
            const float xb = xsc_s[i * 16 + g8 + 8];
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                if (!valid[j]) continue;
                float d[4];
                mma_fp8_z_(d, qa0, wcur[j].x, wcur[j].y);
                mma_fp8_a_(d, qa1, wcur[j].z, wcur[j].w);
                acc[i][j][0] = __fmaf_rn(d[0], scur[j].x * xa, acc[i][j][0]);
                acc[i][j][1] = __fmaf_rn(d[1], scur[j].y * xa, acc[i][j][1]);
                acc[i][j][2] = __fmaf_rn(d[2], scur[j].x * xb, acc[i][j][2]);
                acc[i][j][3] = __fmaf_rn(d[3], scur[j].y * xb, acc[i][j][3]);
            }
        }
        if constexpr (DB_W) {
            if (it + 1 < KG) {
#pragma unroll
                for (int j = 0; j < 3; ++j) {
                    wcur[j] = wnxt[j];
                    scur[j] = snxt[j];
                }
            }
        }
#endif
    }
    wait<0>();
    __syncthreads();
    qmm_frag::grid_launch();

    // Fused epilogue: reuse buf[0..8192) as act_s[16][128] (16 rows/iter), fast hardware SiLU/sigmoid (<25 KiB SASS vs 217 KiB!).
#if __CUDA_ARCH__ >= 890
    float (*act_s)[128] = reinterpret_cast<float (*)[128]>(buf);
    const float inv_s = (SS == 4) ? 0.25f : __fdividef(1.0f, static_cast<float>(SS));
    const int cbase = ct * 128;
#pragma unroll
    for (int i = 0; i < MT; ++i) {
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            if (!valid[j]) continue;
            const int col = (ct * DN_FP8_ACT_SPLIT + warp * 3 + j) * 8 + 2 * t4;
            const bool is_inj_tile = HAS_INJ && (col >= 256);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = g8 + h * 8;
                const int row = m0 + i * 16 + lr;
                if (row >= M) continue;
                const float v0 = rbf(__fmul_rn(rbf(acc[i][j][2 * h]), inv_s));
                const float v1 = rbf(__fmul_rn(rbf(acc[i][j][2 * h + 1]), inv_s));
                if (!is_inj_tile) {
                    if (col < 256) act_s[lr][col - cbase] = rbf(fast_silu_(v0));
                    if (col + 1 < 256) act_s[lr][col + 1 - cbase] = rbf(fast_silu_(v1));
                } else {
                    if (col < 256 + SS) INJ_OUT[static_cast<size_t>(row) * SS + (col - 256)] = __float2bfloat16_rn(__fmul_rn(2.0f, rbf(fast_sig_(v0))));
                    if (col + 1 < 256 + SS) INJ_OUT[static_cast<size_t>(row) * SS + (col + 1 - 256)] = __float2bfloat16_rn(__fmul_rn(2.0f, rbf(fast_sig_(v1))));
                }
            }
        }
        __syncthreads();
        for (int grp = warp; grp < 32; grp += 6) {
            const int lr = grp >> 1, g64 = grp & 1;
            const int row = m0 + i * 16 + lr;
            if (row >= M) continue;
            const float a0 = act_s[lr][g64 * 64 + lane * 2];
            const float a1 = act_s[lr][g64 * 64 + lane * 2 + 1];
            float am = fmaxf(fabsf(a0), fabsf(a1));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
            const float inv = am > 0.0f ? __fdividef(448.0f, am) : 0.0f;
            uint16_t e2;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e2) : "f"(a0 * inv), "f"(a1 * inv));
            const uint16_t e2p = __shfl_xor_sync(0xffffffffu, e2, 4);
            const int chunk16 = lane >> 3, pair = lane & 7;
            if (pair < 4) {
                const uint32_t packed = static_cast<uint32_t>(e2) | (static_cast<uint32_t>(e2p) << 16);
                uint32_t* dst32 = reinterpret_cast<uint32_t*>(ACT_Q + static_cast<size_t>(row) * 256 + cbase + g64 * 64);
                dst32[chunk16 * 4 + pair] = packed;
            }
            if (lane == 0) ACT_SC[static_cast<size_t>(row) * 4 + ct * 2 + g64] = am * (1.0f / 448.0f);
        }
        __syncthreads();
    }
#endif
}

// 2-CTA Cluster Split-K FP8G W8A8 fused down + reduce_act + 1x64 kin() E4M3 quant: 12 warps (384 threads = exact 1-pass BM=48 norm+quant!).
// Replaces 2-CTA Split-N -> cuts 71.3 MB H reads, SCALE loads & on-chip RMSNorm+E4M3 quant ALU by 2.0x (-5.70 GB/chunk across 80 HC blocks)!
constexpr int DN_FP8_SK2_THREADS = 384;

template <int MT, int STAGES>
__device__ __forceinline__ void down_fp8g_act_sk2_body(
        const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS,
        const float* __restrict__ SCALE, const uint4* __restrict__ W,
        const float2* __restrict__ WS, uint8_t* __restrict__ ACT_Q, float* __restrict__ ACT_SC,
        __nv_bfloat16* __restrict__ INJ_OUT, int HAS_INJ, int M, int N,
        int K, int D, int NC, int SS, float eps) {
#if __CUDA_ARCH__ >= 900
    using S = DnFp8Shape<MT, STAGES>;
    constexpr int BM = S::BM;
    extern __shared__ __align__(128) unsigned char buf[];
    unsigned char* xq_s = buf + STAGES * S::STAGE;
    float* xsc_s = reinterpret_cast<float*>(xq_s + S::XQ);
    float* rinv_s = xsc_s + BM;
    auto cluster = cooperative_groups::this_cluster();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g8 = lane >> 2, t4 = lane & 3;
    const int KG = K / 64;
    const int KG_HALF = KG >> 1;
    const int z = blockIdx.z;
    const int it_start = z * KG_HALF, it_end = it_start + KG_HALF;
    const int m0 = blockIdx.x * BM;
    qmm_frag::grid_wait();

    for (int i = tid; i < BM * SS; i += DN_FP8_SK2_THREADS)
        rinv_s[(i / SS) * DN_SS + i % SS] = rinv_of(PSS, min(m0 + i / SS, M - 1), i % SS, NC, SS, D, eps);

    const uint4* wp[3];
    const float2* sp[3];
    bool valid[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int n8 = warp * 3 + j;
        valid[j] = n8 * 8 < N;
        wp[j] = W + static_cast<size_t>(n8 >> 3) * KG * 256 + (n8 & 7) * 32 + lane;
        sp[j] = WS + static_cast<size_t>(n8 >> 3) * KG * 32 + (n8 & 7) * 4 + t4;
    }

    auto stage = [&](int s) { return buf + s * S::STAGE; };
    auto load = [&](int s, int g) {
        unsigned char* p = stage(s);
        for (int c = tid; c < BM * 8; c += DN_FP8_SK2_THREADS) {
            const int r = c >> 3, ch = c & 7, row = min(m0 + r, M - 1);
            cp16z(p + r * 128 + swz<8>(r, ch) * 16, H + static_cast<size_t>(row) * K + g * 64 + ch * 8, m0 + r < M);
        }
    };
    auto loadb = [&](int g, uint4 (&wb)[3], float2 (&sb)[3]) {
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            if (valid[j]) {
                wb[j] = __ldg(wp[j] + static_cast<size_t>(g) * 256);
                sb[j] = __ldg(sp[j] + static_cast<size_t>(g) * 32);
            } else {
                wb[j] = make_uint4(0u, 0u, 0u, 0u);
                sb[j] = make_float2(0.0f, 0.0f);
            }
        }
    };

    float acc[MT][3][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (it_start + s < it_end) load(s, it_start + s);
        commit();
    }

    uint4 wcur[3], wnxt[3];
    float2 scur[3], snxt[3];
    const bool active_mma = (warp < 11);
    if (active_mma && it_start < it_end) loadb(it_start, wcur, scur);

    for (int step = 0; step < KG_HALF; ++step) {
        const int it = it_start + step;
        wait<STAGES - 2>();
        __syncthreads();
        const int next_it = it + STAGES - 1;
        if (next_it < it_end) load((step + STAGES - 1) % STAGES, next_it);
        commit();
        const unsigned char* p = stage(step % STAGES);
        const int s_id = (it * 64) / D;
        for (int c = tid; c < BM * 8; c += DN_FP8_SK2_THREADS) {
            const int r = c >> 3, ch = c & 7;
            const uint4 raw = *reinterpret_cast<const uint4*>(p + r * 128 + swz<8>(r, ch) * 16);
            const __nv_bfloat16* hv = reinterpret_cast<const __nv_bfloat16*>(&raw);
            const float rv = rinv_s[r * DN_SS + s_id];
            const float4 sca = __ldg(reinterpret_cast<const float4*>(SCALE + it * 64 + ch * 8));
            const float4 scb = __ldg(reinterpret_cast<const float4*>(SCALE + it * 64 + ch * 8 + 4));
            const float v0 = __fmul_rn(__fmul_rn(bf(hv[0]), rv), sca.x);
            const float v1 = __fmul_rn(__fmul_rn(bf(hv[1]), rv), sca.y);
            const float v2 = __fmul_rn(__fmul_rn(bf(hv[2]), rv), sca.z);
            const float v3 = __fmul_rn(__fmul_rn(bf(hv[3]), rv), sca.w);
            const float v4 = __fmul_rn(__fmul_rn(bf(hv[4]), rv), scb.x);
            const float v5 = __fmul_rn(__fmul_rn(bf(hv[5]), rv), scb.y);
            const float v6 = __fmul_rn(__fmul_rn(bf(hv[6]), rv), scb.z);
            const float v7 = __fmul_rn(__fmul_rn(bf(hv[7]), rv), scb.w);
            float am = fmaxf(max_abs4_(v0, v1, v2, v3), max_abs4_(v4, v5, v6, v7));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
            const float inv = am > 0.0f ? __fdividef(448.0f, am) : 0.0f;
            const uint32_t q0 = f4_e4m3x4_(v0, v1, v2, v3, inv);
            const uint32_t q1 = f4_e4m3x4_(v4, v5, v6, v7, inv);
            const uint32_t q0p = __shfl_xor_sync(0xffffffffu, q0, 1);
            const uint32_t q1p = __shfl_xor_sync(0xffffffffu, q1, 1);
            uint32_t o0, o1;
            if ((ch & 1) == 0) {
                o0 = (q0 & 0xFFFFu) | ((q0p & 0xFFFFu) << 16);
                o1 = (q0 >> 16) | (q0p & 0xFFFF0000u);
            } else {
                o0 = (q1p & 0xFFFFu) | ((q1 & 0xFFFFu) << 16);
                o1 = (q1p >> 16) | (q1 & 0xFFFF0000u);
            }
            *reinterpret_cast<uint2*>(xq_s + r * 64 + swz<4>(r, ch >> 1) * 16 + (ch & 1) * 8) = make_uint2(o0, o1);
            if (ch == 0) xsc_s[r] = am * (1.0f / 448.0f);
        }
        __syncthreads();
        if (active_mma) {
            if (it + 1 < it_end) loadb(it + 1, wnxt, snxt);
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                uint32_t qa0[4], qa1[4];
                const int r = i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                ldmatrix4(qa0, xq_s + r * 64 + swz<4>(r, 0 + (lane >> 4)) * 16);
                ldmatrix4(qa1, xq_s + r * 64 + swz<4>(r, 2 + (lane >> 4)) * 16);
                const float xa = xsc_s[i * 16 + g8];
                const float xb = xsc_s[i * 16 + g8 + 8];
#pragma unroll
                for (int j = 0; j < 3; ++j) {
                    if (!valid[j]) continue;
                    float d[4];
                    mma_fp8_z_(d, qa0, wcur[j].x, wcur[j].y);
                    mma_fp8_a_(d, qa1, wcur[j].z, wcur[j].w);
                    acc[i][j][0] = __fmaf_rn(d[0], scur[j].x * xa, acc[i][j][0]);
                    acc[i][j][1] = __fmaf_rn(d[1], scur[j].y * xa, acc[i][j][1]);
                    acc[i][j][2] = __fmaf_rn(d[2], scur[j].x * xb, acc[i][j][2]);
                    acc[i][j][3] = __fmaf_rn(d[3], scur[j].y * xb, acc[i][j][3]);
                }
            }
            if (it + 1 < it_end) {
#pragma unroll
                for (int j = 0; j < 3; ++j) { wcur[j] = wnxt[j]; scur[j] = snxt[j]; }
            }
        }
    }
    wait<0>();
    __syncthreads();
    qmm_frag::grid_launch();

    // Single-stage 2-way parallel DSMEM reduce-scatter epilogue: 2 cluster.sync() (vs 6) & 1 __syncthreads() (vs 6), 0 extra regs!
    float (*part_s)[132] = reinterpret_cast<float (*)[132]>(buf);
    float (*act_s)[128] = reinterpret_cast<float (*)[128]>(buf);
    const float inv_s = (SS == 4) ? 0.25f : __fdividef(1.0f, static_cast<float>(SS));
    const int own_base = z * 128;
    const int opp_base = (z ^ 1) * 128;
    // Step 1: stage ALL MT rows' opposite-half partials into part_s[BM][132].
    if (active_mma) {
#pragma unroll
        for (int i = 0; i < MT; ++i) {
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                if (!valid[j]) continue;
                const int n8 = warp * 3 + j;
                const bool is_opp = (z == 0) ? (n8 >= 16) : (n8 < 16);
                if (!is_opp) continue;
                const int col = n8 * 8 + 2 * t4 - opp_base;
                if (col >= 132) continue;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int lr = i * 16 + g8 + h * 8;
                    part_s[lr][col + 0] = acc[i][j][2 * h + 0];
                    part_s[lr][col + 1] = acc[i][j][2 * h + 1];
                }
            }
        }
    }
    cluster.sync();
    // Step 2: reduce peer's DSMEM partials for own half IN-PLACE into acc[i][j][0..3] (0 extra regs!).
    if (active_mma) {
        const float* peer_p = cluster.map_shared_rank(&part_s[0][0], z ^ 1);
#pragma unroll
        for (int i = 0; i < MT; ++i) {
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                if (!valid[j]) continue;
                const int n8 = warp * 3 + j;
                const bool is_own = (z == 0) ? (n8 < 16) : (n8 >= 16);
                if (!is_own) continue;
                const int col = n8 * 8 + 2 * t4 - own_base;
                if (col >= 132) continue;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int lr = i * 16 + g8 + h * 8;
                    acc[i][j][2 * h + 0] = __fadd_rn(acc[i][j][2 * h + 0], peer_p[lr * 132 + col + 0]);
                    acc[i][j][2 * h + 1] = __fadd_rn(acc[i][j][2 * h + 1], peer_p[lr * 132 + col + 1]);
                }
            }
        }
    }
    cluster.sync();
    // Step 3: apply SiLU/sigmoid -> act_s[BM][128] & INJ_OUT, 1 sync, then all 12 warps quantize BM*2 groups in parallel!
    if (active_mma) {
#pragma unroll
        for (int i = 0; i < MT; ++i) {
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                if (!valid[j]) continue;
                const int n8 = warp * 3 + j;
                const bool is_own = (z == 0) ? (n8 < 16) : (n8 >= 16);
                if (!is_own) continue;
                const int col = n8 * 8 + 2 * t4;
                const bool is_inj_tile = HAS_INJ && (col >= 256);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int lr = i * 16 + g8 + h * 8;
                    const int row = m0 + lr;
                    if (row >= M) continue;
                    const float v0 = rbf(__fmul_rn(rbf(acc[i][j][2 * h + 0]), inv_s));
                    const float v1 = rbf(__fmul_rn(rbf(acc[i][j][2 * h + 1]), inv_s));
                    if (!is_inj_tile) {
                        if (col < 256) act_s[lr][col - own_base] = rbf(fast_silu_(v0));
                        if (col + 1 < 256) act_s[lr][col + 1 - own_base] = rbf(fast_silu_(v1));
                    } else {
                        if (col < 256 + SS) INJ_OUT[static_cast<size_t>(row) * SS + (col - 256)] = __float2bfloat16_rn(__fmul_rn(2.0f, rbf(fast_sig_(v0))));
                        if (col + 1 < 256 + SS) INJ_OUT[static_cast<size_t>(row) * SS + (col + 1 - 256)] = __float2bfloat16_rn(__fmul_rn(2.0f, rbf(fast_sig_(v1))));
                    }
                }
            }
        }
    }
    __syncthreads();
    for (int grp = warp; grp < BM * 2; grp += 12) {
        const int lr = grp >> 1, g64 = grp & 1;
        const int row = m0 + lr;
        if (row >= M) continue;
        const float a0 = act_s[lr][g64 * 64 + lane * 2];
        const float a1 = act_s[lr][g64 * 64 + lane * 2 + 1];
        float am = fmaxf(fabsf(a0), fabsf(a1));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
        const float inv = am > 0.0f ? __fdividef(448.0f, am) : 0.0f;
        uint16_t e2;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e2) : "f"(a0 * inv), "f"(a1 * inv));
        const uint16_t e2p = __shfl_xor_sync(0xffffffffu, e2, 4);
        const int chunk16 = lane >> 3, pair = lane & 7;
        if (pair < 4) {
            const uint32_t packed = static_cast<uint32_t>(e2) | (static_cast<uint32_t>(e2p) << 16);
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(ACT_Q + static_cast<size_t>(row) * 256 + own_base + g64 * 64);
            dst32[chunk16 * 4 + pair] = packed;
        }
        if (lane == 0) ACT_SC[static_cast<size_t>(row) * 4 + z * 2 + g64] = am * (1.0f / 448.0f);
    }
#endif
}

// FP8G W8A8 fused up + mix: async-load pre-quantized kin()-layout E4M3 ACT_Q + ACT_SC (eliminates 64x redundant quant!),
// FP8 Tensor Core MMA against FP8G W+WS, gate & mix (skips dead XSM barrier/writes when XSM == nullptr).
template <int MT, int KG>
__device__ __forceinline__ void upmix_fp8g_body(const uint8_t* __restrict__ ACT_Q, const float* __restrict__ ACT_SC,
                                                const uint4* __restrict__ W, const float2* __restrict__ WS,
                                                const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS,
                                                const float* __restrict__ SCALE, __nv_bfloat16* __restrict__ MIXED,
                                                float* __restrict__ XSM, int M, int D, int NC, float eps) {
    using S = UpShape<MT, KG>;
    constexpr int BM = S::BM, K = S::K, SS = 4;
    extern __shared__ __align__(128) unsigned char buf[];
    unsigned char* As = buf;
    // BF16 part[4][BM][32] + FP32 mixed_s[BM][32] = 18,432 B (vs 30,720 B FP32 part) -> 31,488 B total SMEM (3 blocks/SM!).
    constexpr int XBYTES = BM * K + BM * KG * 4;
    constexpr int PARTS_BF16 = BM * 4 * 32 * 2 + BM * 32 * 4;
    constexpr int ABYTES = XBYTES > PARTS_BF16 ? XBYTES : PARTS_BF16;
    __nv_bfloat16* Hs = reinterpret_cast<__nv_bfloat16*>(buf + ABYTES);
    float* rinv_s = reinterpret_cast<float*>(buf + ABYTES + S::HS);
    unsigned char* xq_s = As;                         // [BM, KG * 64] E4M3 (12 KiB for MT=3, KG=4)
    float* xsc_s = reinterpret_cast<float*>(As + BM * K);  // [BM, KG] FP32 (768 B)
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g8 = lane >> 2, t4 = lane & 3;
    const int dt = D / 32;
    const int m0 = (blockIdx.x / dt) * BM, d0 = (blockIdx.x % dt) * 32;
    const int sw = warp >> 1, q0 = (warp & 1) * 2;

    const uint4* wp[2];
    const float2* sp[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int n8 = (sw * D + d0) / 8 + q0 + j;
        wp[j] = W + static_cast<size_t>(n8 >> 3) * KG * 256 + (n8 & 7) * 32 + lane;
        sp[j] = WS + static_cast<size_t>(n8 >> 3) * KG * 32 + (n8 & 7) * 4 + t4;
    }

    // Preload H, PSS, and g=0 weights while fused down_fp8g_act finishes writing ACT_Q/ACT_SC (PDL overlap).
    for (int c = tid; c < BM * SS * 4; c += 256) {
        const int r = c / (SS * 4), s = (c >> 2) % SS, q = c & 3, row = min(m0 + r, M - 1);
        cp16z(reinterpret_cast<unsigned char*>(Hs) + ((r * SS + s) * 32 + q * 8) * 2,
              H + static_cast<size_t>(row) * (SS * D) + s * D + d0 + q * 8, m0 + r < M);
    }
    for (int i = tid; i < BM * SS; i += 256) rinv_s[i] = rinv_of(PSS, min(m0 + i / SS, M - 1), i % SS, NC, SS, D, eps);
    uint4 bg_cur[2];
    float2 bsg_cur[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        bg_cur[j] = __ldg(wp[j]);
        bsg_cur[j] = __ldg(sp[j]);
    }
    qmm_frag::grid_wait();
    for (int c = tid; c < BM * KG * 4; c += 256) {
        const int rg = c >> 2, ch4 = c & 3;
        const int r = rg / KG, g = rg - r * KG, row = min(m0 + r, M - 1);
        cp16z(xq_s + (r * KG + g) * 64 + swz<4>(r, ch4) * 16,
              ACT_Q + static_cast<size_t>(row) * K + g * 64 + ch4 * 16, m0 + r < M);
    }
    commit();
    for (int i = tid; i < BM * KG; i += 256) {
        const int r = i / KG, g = i - r * KG, row = m0 + r;
        xsc_s[i] = row < M ? __ldg(ACT_SC + static_cast<size_t>(row) * KG + g) : 0.0f;
    }
    wait<0>();
    __syncthreads();

    float acc[MT][2][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
#if __CUDA_ARCH__ >= 890
    // Double-buffer weight/scale groups across g=0..3 to hide L2/HBM latency behind QMMA.
#pragma unroll
    for (int g = 0; g < KG; ++g) {
        uint4 bg_nxt[2];
        float2 bsg_nxt[2];
        if (g + 1 < KG) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                bg_nxt[j] = __ldg(wp[j] + static_cast<size_t>(g + 1) * 256);
                bsg_nxt[j] = __ldg(sp[j] + static_cast<size_t>(g + 1) * 32);
            }
        }
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            uint32_t qa0[4], qa1[4];
            const int r = i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
            ldmatrix4(qa0, xq_s + (r * KG + g) * 64 + swz<4>(r, 0 + (lane >> 4)) * 16);
            ldmatrix4(qa1, xq_s + (r * KG + g) * 64 + swz<4>(r, 2 + (lane >> 4)) * 16);
            const float xa = xsc_s[(i * 16 + g8) * KG + g];
            const float xb = xsc_s[(i * 16 + g8 + 8) * KG + g];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float d[4];
                mma_fp8_z_(d, qa0, bg_cur[j].x, bg_cur[j].y);
                mma_fp8_a_(d, qa1, bg_cur[j].z, bg_cur[j].w);
                acc[i][j][0] = __fmaf_rn(d[0], bsg_cur[j].x * xa, acc[i][j][0]);
                acc[i][j][1] = __fmaf_rn(d[1], bsg_cur[j].y * xa, acc[i][j][1]);
                acc[i][j][2] = __fmaf_rn(d[2], bsg_cur[j].x * xb, acc[i][j][2]);
                acc[i][j][3] = __fmaf_rn(d[3], bsg_cur[j].y * xb, acc[i][j][3]);
            }
        }
        if (g + 1 < KG) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                bg_cur[j] = bg_nxt[j];
                bsg_cur[j] = bsg_nxt[j];
            }
        }
    }
#endif
    __syncthreads();
    qmm_frag::grid_launch();
    __nv_bfloat16* part = reinterpret_cast<__nv_bfloat16*>(As);
    float* mixed_s = reinterpret_cast<float*>(part + BM * 4 * 32);
    float sc_reg[2][2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int dd0 = (q0 + j) * 8 + 2 * t4;
        const float2 sv = __ldg(reinterpret_cast<const float2*>(SCALE + sw * D + d0 + dd0));
        sc_reg[j][0] = sv.x;
        sc_reg[j][1] = sv.y;
    }
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int rr = i * 16 + g8 + 8 * (e >> 1), dd = (q0 + j) * 8 + 2 * t4 + (e & 1);
                const float nv = rbf(__fmul_rn(__fmul_rn(bf(Hs[(rr * SS + sw) * 32 + dd]), rinv_s[rr * SS + sw]), sc_reg[j][e & 1]));
                const float gate = rbf(fast_sig_(rbf(acc[i][j][e])));
                part[(sw * BM + rr) * 32 + dd] = __float2bfloat16_rn(__fmul_rn(gate, nv));
            }
    __syncthreads();
    for (int e = tid; e < BM * 16; e += 256) {
        const int rr = e >> 4, dd = (e & 15) << 1;
        float tot0 = 0.0f, tot1 = 0.0f;
#pragma unroll
        for (int s = 0; s < SS; ++s) {
            const float2 pv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(part + (s * BM + rr) * 32 + dd));
            tot0 = __fadd_rn(tot0, pv.x);
            tot1 = __fadd_rn(tot1, pv.y);
        }
        const float m0v = rbf(__fmul_rn(tot0, 0.25f));
        const float m1v = rbf(__fmul_rn(tot1, 0.25f));
        if (XSM != nullptr) {
            mixed_s[rr * 32 + dd] = m0v;
            mixed_s[rr * 32 + dd + 1] = m1v;
        }
        if (m0 + rr < M) {
            *reinterpret_cast<__nv_bfloat162*>(MIXED + static_cast<size_t>(m0 + rr) * D + d0 + dd) =
                __floats2bfloat162_rn(m0v, m1v);
        }
    }
    if (XSM != nullptr) {
        __syncthreads();
        if (tid < BM && m0 + tid < M) {
            float sum = 0.0f;
            for (int k = 0; k < 32; ++k) sum = __fadd_rn(sum, mixed_s[tid * 32 + k]);
            XSM[static_cast<size_t>(m0 + tid) * dt + d0 / 32] = sum;
        }
    }
}

__device__ __forceinline__ uint32_t fp8pair_hcn_(uint32_t w) {
#if TF_FP_NATIVE
    return tf_common::e4m3x2(w);
#else
    const uint32_t x = __byte_perm(w, 0u, 0x4140u);
    const uint32_t t = ((x & 0x007F007Fu) << 4) | ((x & 0x00800080u) << 8);
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(t), "r"(0x7B807B80u), "r"(0x80008000u));
    return r;
#endif
}

// Adaptive decode fused up + hcDenseMix (BM=16*MT, KG=4, 1 warp/stream, NT n8 tiles/warp, PDL):
// - NT=1 (D_TILE=8, 256 CTAs): saturates 100% of 188-SM TP4 RTX PRO 6000 (vs 128 CTAs leaving 60 SMs idle!).
// - NT=2 (D_TILE=16, 128 CTAs): 2x ACT reuse & 2x less quant work on 48-SM GB10 (LPDDR5X optimal!).
// - FP8G && MT>=2 (CONC_4/CONC_8): quantizes ACT in SMEM to 1x64 kin() E4M3 and runs W8A8 FP8 Tensor Core (mma.m16n8k32.e4m3)!
template <bool FP8G, int MT = 1, int NT = 1>
__device__ __forceinline__ void upmix_norm_decode_body(
        const __nv_bfloat16* __restrict__ ACT, const void* __restrict__ W_void, const float2* __restrict__ WS,
        const __nv_bfloat16* __restrict__ NORMED, __nv_bfloat16* __restrict__ MIXED, int M, int D) {
    constexpr int BM = 16 * MT, KG = 4, K = 256, SS = 4;
    constexpr int D_TILE = 8 * NT;
    constexpr bool USE_W8A8 = FP8G;
    constexpr int SMEM_BYTES = USE_W8A8 ? (BM * K + BM * KG * 4) : (BM * K * 2);
    __shared__ __align__(128) unsigned char smem[SMEM_BYTES];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g8 = lane >> 2, t4 = lane & 3;
    const int dt = D / D_TILE;
    const int m0 = (blockIdx.x / dt) * BM, d0 = (blockIdx.x % dt) * D_TILE;
    const int sw = warp;

    grid_launch();
    uint2 bf_cur[FP8G ? 1 : NT][FP8G ? 1 : 4], bf_nxt[FP8G ? 1 : NT][FP8G ? 1 : 4];
    uint4 fp_cur[FP8G ? NT : 1], fp_nxt[FP8G ? NT : 1];
    float2 fs_cur[FP8G ? NT : 1], fs_nxt[FP8G ? NT : 1];
    const uint2* bf_wp[NT];
    const uint4* fp_wp[NT];
    const float2* fp_sp[NT];
    if constexpr (!FP8G) {
        const uint2* W = reinterpret_cast<const uint2*>(W_void);
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int c8 = sw * D + d0 + j * 8;
            bf_wp[j] = W + static_cast<size_t>(c8 >> 6) * KG * 1024 + ((c8 >> 3) & 7) * 128 + lane;
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) bf_cur[j][kt] = __ldg(bf_wp[j] + kt * 32);
        }
    } else {
        const uint4* W = reinterpret_cast<const uint4*>(W_void);
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int n8 = (sw * D + d0 + j * 8) >> 3;
            fp_wp[j] = W + static_cast<size_t>(n8 >> 3) * KG * 256 + (n8 & 7) * 32 + lane;
            fp_sp[j] = WS + static_cast<size_t>(n8 >> 3) * KG * 32 + (n8 & 7) * 4 + t4;
            fp_cur[j] = __ldg(fp_wp[j]);
            fs_cur[j] = __ldg(fp_sp[j]);
        }
    }

    grid_wait();
    float acc[MT][NT][4] = {};

    if constexpr (USE_W8A8) {
#if __CUDA_ARCH__ >= 890
        unsigned char* xq_s = smem;
        float* xsc_s = reinterpret_cast<float*>(smem + BM * K);
        for (int c = tid; c < BM * KG * 8; c += 128) {
            const int rg = c >> 3, ch = c & 7;
            const int r = rg / KG, g = rg - r * KG, row = m0 + r;
            if (row >= M) {
                // Fast zero-fill for padded rows (skips 94% dead quant ALU at M=1 across 256 CTAs x 80 HC blocks!).
                *reinterpret_cast<uint2*>(xq_s + (r * KG + g) * 64 + swz<4>(r, ch >> 1) * 16 + (ch & 1) * 8) = make_uint2(0u, 0u);
                if (ch == 0) xsc_s[r * KG + g] = 0.0f;
                continue;
            }
            const uint4 raw = *reinterpret_cast<const uint4*>(ACT + static_cast<size_t>(row) * K + g * 64 + ch * 8);
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const float2 f0 = __bfloat1622float2(bp[0]), f1 = __bfloat1622float2(bp[1]);
            const float2 f2 = __bfloat1622float2(bp[2]), f3 = __bfloat1622float2(bp[3]);
            const float v0 = f0.x, v1 = f0.y, v2 = f1.x, v3 = f1.y;
            const float v4 = f2.x, v5 = f2.y, v6 = f3.x, v7 = f3.y;
            float am = fmaxf(max_abs4_(v0, v1, v2, v3), max_abs4_(v4, v5, v6, v7));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
            const float inv = am > 0.0f ? __fdividef(448.0f, am) : 0.0f;
            const uint32_t q0 = f4_e4m3x4_(v0, v1, v2, v3, inv);
            const uint32_t q1 = f4_e4m3x4_(v4, v5, v6, v7, inv);
            const uint32_t q0p = __shfl_xor_sync(0xffffffffu, q0, 1);
            const uint32_t q1p = __shfl_xor_sync(0xffffffffu, q1, 1);
            uint32_t o0, o1;
            if ((ch & 1) == 0) {
                o0 = (q0 & 0xFFFFu) | ((q0p & 0xFFFFu) << 16);
                o1 = (q0 >> 16) | (q0p & 0xFFFF0000u);
            } else {
                o0 = (q1p & 0xFFFFu) | ((q1 & 0xFFFFu) << 16);
                o1 = (q1p >> 16) | (q1 & 0xFFFF0000u);
            }
            *reinterpret_cast<uint2*>(xq_s + (r * KG + g) * 64 + swz<4>(r, ch >> 1) * 16 + (ch & 1) * 8) = make_uint2(o0, o1);
            if (ch == 0) xsc_s[r * KG + g] = am * (1.0f / 448.0f);
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < KG; ++g) {
            if (g + 1 < KG) {
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    fp_nxt[j] = __ldg(fp_wp[j] + (g + 1) * 256);
                    fs_nxt[j] = __ldg(fp_sp[j] + (g + 1) * 32);
                }
            }
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                uint32_t qa0[4], qa1[4];
                const int r = i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                ldmatrix4(qa0, xq_s + (r * KG + g) * 64 + swz<4>(r, 0 + (lane >> 4)) * 16);
                ldmatrix4(qa1, xq_s + (r * KG + g) * 64 + swz<4>(r, 2 + (lane >> 4)) * 16);
                const float xa = xsc_s[(i * 16 + g8) * KG + g];
                const float xb = xsc_s[(i * 16 + g8 + 8) * KG + g];
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    float d[4];
                    mma_fp8_z_(d, qa0, fp_cur[j].x, fp_cur[j].y);
                    mma_fp8_a_(d, qa1, fp_cur[j].z, fp_cur[j].w);
                    acc[i][j][0] = __fmaf_rn(d[0], fs_cur[j].x * xa, acc[i][j][0]);
                    acc[i][j][1] = __fmaf_rn(d[1], fs_cur[j].y * xa, acc[i][j][1]);
                    acc[i][j][2] = __fmaf_rn(d[2], fs_cur[j].x * xb, acc[i][j][2]);
                    acc[i][j][3] = __fmaf_rn(d[3], fs_cur[j].y * xb, acc[i][j][3]);
                }
            }
            if (g + 1 < KG) {
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    fp_cur[j] = fp_nxt[j];
                    fs_cur[j] = fs_nxt[j];
                }
            }
        }
#endif
    } else {
        for (int c = tid; c < BM * (K / 8); c += 128) {
            const int r = c >> 5, cc = c & 31, g = cc >> 3, ch = cc & 7, row = min(m0 + r, M - 1);
            cp16z(smem + r * (K * 2) + g * 128 + swz<8>(r, ch) * 16,
                  ACT + static_cast<size_t>(row) * K + cc * 8, m0 + r < M);
        }
        commit();
        wait<0>();
        __syncthreads();
#pragma unroll
        for (int g = 0; g < KG; ++g) {
            if constexpr (!FP8G) {
                if (g + 1 < KG) {
#pragma unroll
                    for (int j = 0; j < NT; ++j)
#pragma unroll
                        for (int kt = 0; kt < 4; ++kt) bf_nxt[j][kt] = __ldg(bf_wp[j] + (g + 1) * 1024 + kt * 32);
                }
#pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
#pragma unroll
                    for (int i = 0; i < MT; ++i) {
                        uint32_t a[4];
                        const int r = i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                        const int ch = kt * 2 + (lane >> 4);
                        ldmatrix4(a, smem + r * (K * 2) + g * 128 + swz<8>(r, ch) * 16);
#pragma unroll
                        for (int j = 0; j < NT; ++j) mma(acc[i][j], a, bf_cur[j][kt].x, bf_cur[j][kt].y);
                    }
                }
                if (g + 1 < KG) {
#pragma unroll
                    for (int j = 0; j < NT; ++j)
#pragma unroll
                        for (int kt = 0; kt < 4; ++kt) bf_cur[j][kt] = bf_nxt[j][kt];
                }
            } else {
                if (g + 1 < KG) {
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        fp_nxt[j] = __ldg(fp_wp[j] + (g + 1) * 256);
                        fs_nxt[j] = __ldg(fp_sp[j] + (g + 1) * 32);
                    }
                }
                float d[NT][4];
#pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    uint32_t a[4];
                    const int r = (lane & 7) + ((lane >> 3) & 1) * 8;
                    const int ch = kt * 2 + (lane >> 4);
                    ldmatrix4(a, smem + r * (K * 2) + g * 128 + swz<8>(r, ch) * 16);
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        const uint32_t word = kt == 0 ? fp_cur[j].x : (kt == 1 ? fp_cur[j].y : (kt == 2 ? fp_cur[j].z : fp_cur[j].w));
                        const uint32_t b0 = fp8pair_hcn_(word & 0xFFFFu);
                        const uint32_t b1 = fp8pair_hcn_(word >> 16);
                        if (kt == 0) mma0(d[j], a, b0, b1);
                        else mma(d[j], a, b0, b1);
                    }
                }
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    acc[0][j][0] = __fmaf_rn(d[j][0], fs_cur[j].x, acc[0][j][0]);
                    acc[0][j][1] = __fmaf_rn(d[j][1], fs_cur[j].y, acc[0][j][1]);
                    acc[0][j][2] = __fmaf_rn(d[j][2], fs_cur[j].x, acc[0][j][2]);
                    acc[0][j][3] = __fmaf_rn(d[j][3], fs_cur[j].y, acc[0][j][3]);
                }
                if (g + 1 < KG) {
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        fp_cur[j] = fp_nxt[j];
                        fs_cur[j] = fs_nxt[j];
                    }
                }
            }
        }
    }

    __syncthreads();  // smem is dead -> reuse as float part[4][BM][D_TILE] (<= SMEM_BYTES)
    float* part = reinterpret_cast<float*>(smem);
#pragma unroll
    for (int i = 0; i < MT; ++i) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int rr = i * 16 + g8 + 8 * h;
            const int r = m0 + rr;
            if (r < M) {
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const int dd0 = j * 8 + 2 * t4;
                    const size_t n_off = static_cast<size_t>(r) * (SS * D) + static_cast<size_t>(sw) * D + d0 + dd0;
                    const float2 nv2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(NORMED + n_off));
                    part[(sw * BM + rr) * D_TILE + dd0] = rbf(__fmul_rn(rbf(fast_sig_(rbf(acc[i][j][2 * h]))), nv2.x));
                    part[(sw * BM + rr) * D_TILE + dd0 + 1] = rbf(__fmul_rn(rbf(fast_sig_(rbf(acc[i][j][2 * h + 1]))), nv2.y));
                }
            }
        }
    }
    __syncthreads();
    constexpr int PAIRS = D_TILE / 2;
    constexpr int R_PER_STEP = 128 / PAIRS;
    const int dd = (tid & (PAIRS - 1)) << 1;
    const int r_step = tid / PAIRS;
    for (int r_base = 0; r_base < BM; r_base += R_PER_STEP) {
        const int rr = r_base + r_step;
        if (rr < BM && m0 + rr < M) {
            float tot0 = 0.0f, tot1 = 0.0f;
#pragma unroll
            for (int s = 0; s < SS; ++s) {
                tot0 = __fadd_rn(tot0, part[(s * BM + rr) * D_TILE + dd]);
                tot1 = __fadd_rn(tot1, part[(s * BM + rr) * D_TILE + dd + 1]);
            }
            *reinterpret_cast<__nv_bfloat162*>(MIXED + static_cast<size_t>(m0 + rr) * D + d0 + dd) =
                __floats2bfloat162_rn(rbf(__fmul_rn(tot0, 0.25f)), rbf(__fmul_rn(tot1, 0.25f)));
        }
    }
}

}  // namespace hcn

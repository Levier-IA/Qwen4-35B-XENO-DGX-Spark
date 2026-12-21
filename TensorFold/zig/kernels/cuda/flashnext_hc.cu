// Flash Next's hyper-connection and n-gram glue: each row's own fixed-order fp32 sums, IEEE division and square root.

// glue.py and qmm.py's arithmetic and bf16 rounding points, the 4-bit dots on mma tiles with K in ascending order.

#include <cuda_bf16.h>
#include <stdint.h>

#include "common/fold.cuh"
#include "common/glue_math.cuh"
#include "common/qmm_frag.cuh"

using namespace tf_glue;

namespace fn_hc {

constexpr int TILE_N = 64; // columns a stored weight tile holds ([N/64][K/32][64][4] words)

__device__ __forceinline__ float bsig(float x) { return rbf(tf_sigmoid(x)); }
__device__ __forceinline__ float bsilu(float x) { return rbf(tf_silu(x)); }

// bf16x2 of nibbles i (low half) and i + 1 (high half) of an MLX word: the integers 0..15, exact.
__device__ __forceinline__ uint32_t nibbles(uint32_t w, int i) {
    const float lo = static_cast<float>((w >> (4 * i)) & 0xFu), hi = static_cast<float>((w >> (4 * i + 4)) & 0xFu);
    return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t pack(float lo, float hi) {
    return static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(lo))) |
           (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(hi))) << 16);
}

// A [16, 32] bf16 tile at `x` (row stride `ld` elements) as the two k16 steps' A fragments.
__device__ __forceinline__ void a_frags(const __nv_bfloat16* x, int ld, uint32_t (&a)[2][4]) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const __nv_bfloat16* p = x + 16 * s + 2 * t;
        a[s][0] = *reinterpret_cast<const uint32_t*>(p + g * ld);
        a[s][1] = *reinterpret_cast<const uint32_t*>(p + (g + 8) * ld);
        a[s][2] = *reinterpret_cast<const uint32_t*>(p + g * ld + 8);
        a[s][3] = *reinterpret_cast<const uint32_t*>(p + (g + 8) * ld + 8);
    }
}

// p = x[16, 32] . q[32, 8]: one column's four words (32 nibbles), two chained k16 steps from zero.
__device__ __forceinline__ void group_dot(float (&p)[4], const uint32_t (&a)[2][4], uint4 words) {
    const int t = (threadIdx.x & 31) & 3;
    qmm_frag::mma0(p, a[0], nibbles(words.x, 2 * t), nibbles(words.y, 2 * t));
    qmm_frag::mma(p, a[1], nibbles(words.z, 2 * t), nibbles(words.w, 2 * t));
}

// A block's fixed-order sum: each warp's butterfly, then the warps' sums in warp order.
using tf_common::block_sum_serial;

}  // namespace fn_hc

using namespace fn_hc;

// glue._hc_writeback, program (row, 256 columns): MODE 0 sums only, 2 MoE slots (fp32 y and weights), 4 K slices.
template <int MODE>
__device__ __forceinline__ void hc_writeback(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* __restrict__ PSS,
                                             const float* __restrict__ BR, const __nv_bfloat16* __restrict__ INJ,
                                             const float* __restrict__ Y, const float* __restrict__ WTS, long long RS, int D,
                                             int S, int TOPK, int SLOTS, int WORLD) {
    constexpr int MAXS = 8;
    __shared__ float red[8][MAXS];
    const int r = blockIdx.x, c = blockIdx.y, nc = D / 256;
    const int d = c * 256 + threadIdx.x;
    float branch = 0.0f;
    qmm_frag::grid_wait();
    if constexpr (MODE == 4) {
        float acc = BR[static_cast<long long>(r) * D + d];
        for (int k = 1; k < WORLD; ++k) acc = __fadd_rn(acc, BR[k * RS + static_cast<long long>(r) * D + d]);
        branch = rbf(acc);
    } else if constexpr (MODE == 5) {
        branch = bf(reinterpret_cast<const __nv_bfloat16*>(BR)[static_cast<long long>(r) * D + d]);
    } else if constexpr (MODE == 2) {
        float acc = 0.0f;
        for (int k = 0; k <= TOPK; ++k) {
            const long long at = static_cast<long long>(r) * SLOTS + k;
            acc = __fmaf_rn(Y[at * D + d], WTS[at], acc);
        }
        branch = rbf(acc);
    }
    const int warp = threadIdx.x >> 5;
    for (int s = 0; s < S; ++s) {
        const long long at = static_cast<long long>(r) * S * D + static_cast<long long>(s) * D + d;
        float hv = bf(H[at]);
        if constexpr (MODE != 0) {
            hv = rbf(__fmaf_rn(branch, bf(INJ[r * S + s]), hv));
            HOUT[at] = __float2bfloat16_rn(hv);
        }
        const float ss = warp_sum(__fmul_rn(hv, hv));
        if ((threadIdx.x & 31) == 0) red[warp][s] = ss;
    }
    __syncthreads();
    if (threadIdx.x < S) {
        float total = 0.0f;
        for (int w = 0; w < 8; ++w) total = __fadd_rn(total, red[w][threadIdx.x]);
        PSS[(static_cast<long long>(r) * nc + c) * S + threadIdx.x] = total;
    }
}

extern "C" __global__ void __launch_bounds__(256) fn_hc_writeback0(const __nv_bfloat16* H, float* PSS, int D, int S) {
    hc_writeback<0>(H, nullptr, PSS, nullptr, nullptr, nullptr, nullptr, 0, D, S, 0, 1, 1);
}

extern "C" __global__ void __launch_bounds__(256) fn_hc_writeback_moe(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS,
                                                                      const __nv_bfloat16* INJ, const float* Y,
                                                                      const float* WTS, int D, int S, int TOPK, int SLOTS) {
    hc_writeback<2>(H, HOUT, PSS, nullptr, INJ, Y, WTS, 0, D, S, TOPK, SLOTS, 1);
}

extern "C" __global__ void __launch_bounds__(256) fn_hc_writeback_slices(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS,
                                                                         const float* BR, const __nv_bfloat16* INJ,
                                                                         long long RS, int D, int S, int WORLD) {
    hc_writeback<4>(H, HOUT, PSS, BR, INJ, nullptr, nullptr, RS, D, S, 0, 1, WORLD);
}

extern "C" __global__ void __launch_bounds__(256) fn_hc_writeback_bf16(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS,
                                                                       const __nv_bfloat16* BR, const __nv_bfloat16* INJ,
                                                                       int D, int S) {
    hc_writeback<5>(H, HOUT, PSS, reinterpret_cast<const float*>(BR), INJ, nullptr, nullptr, 0, D, S, 0, 1, 1);
}

// Warp-vectorized uint4/float4 hc_writeback<MODE> then fn_hc_normalize in one block a row (c = warp, 8 elems/thread).
template <int MODE, int NC, int S>
__device__ __forceinline__ void hc_writeback_norm(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* __restrict__ PSS,
                                                  const float* __restrict__ BR, const __nv_bfloat16* __restrict__ INJ,
                                                  const float* __restrict__ Y, const float* __restrict__ WTS,
                                                  const float* __restrict__ SCALE, __nv_bfloat16* __restrict__ NORM,
                                                  long long RS, float eps, int TOPK, int SLOTS, int WORLD) {
    static_assert(NC == 8, "warp-vectorized hc_writeback_norm expects NC == 8 (D == 2048)");
    constexpr int D = NC * 256;
    __shared__ float pss_s[NC][S];
    __shared__ float rinv[S];
    const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int d0 = tid * 8;

    float br[8];
    qmm_frag::grid_wait();
    if constexpr (MODE == 4) {
        float acc[8];
        const long long base = static_cast<long long>(r) * D + d0;
        const float4 a0 = *reinterpret_cast<const float4*>(BR + base);
        const float4 a1 = *reinterpret_cast<const float4*>(BR + base + 4);
        acc[0] = a0.x; acc[1] = a0.y; acc[2] = a0.z; acc[3] = a0.w;
        acc[4] = a1.x; acc[5] = a1.y; acc[6] = a1.z; acc[7] = a1.w;
        for (int k = 1; k < WORLD; ++k) {
            const float4 b0 = *reinterpret_cast<const float4*>(BR + k * RS + base);
            const float4 b1 = *reinterpret_cast<const float4*>(BR + k * RS + base + 4);
            acc[0] = __fadd_rn(acc[0], b0.x); acc[1] = __fadd_rn(acc[1], b0.y);
            acc[2] = __fadd_rn(acc[2], b0.z); acc[3] = __fadd_rn(acc[3], b0.w);
            acc[4] = __fadd_rn(acc[4], b1.x); acc[5] = __fadd_rn(acc[5], b1.y);
            acc[6] = __fadd_rn(acc[6], b1.z); acc[7] = __fadd_rn(acc[7], b1.w);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) br[i] = rbf(acc[i]);
    } else if constexpr (MODE == 5) {
        const uint4 b4 = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(BR) + static_cast<long long>(r) * D + d0);
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&b4);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __bfloat1622float2(bp[k]);
            br[2 * k] = f.x;
            br[2 * k + 1] = f.y;
        }
    } else if constexpr (MODE == 2) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = 0; k <= TOPK; ++k) {
            const long long at = static_cast<long long>(r) * SLOTS + k;
            const float w = __ldg(WTS + at);
            const float4 y0 = *reinterpret_cast<const float4*>(Y + at * D + d0);
            const float4 y1 = *reinterpret_cast<const float4*>(Y + at * D + d0 + 4);
            acc[0] = __fmaf_rn(y0.x, w, acc[0]); acc[1] = __fmaf_rn(y0.y, w, acc[1]);
            acc[2] = __fmaf_rn(y0.z, w, acc[2]); acc[3] = __fmaf_rn(y0.w, w, acc[3]);
            acc[4] = __fmaf_rn(y1.x, w, acc[4]); acc[5] = __fmaf_rn(y1.y, w, acc[5]);
            acc[6] = __fmaf_rn(y1.z, w, acc[6]); acc[7] = __fmaf_rn(y1.w, w, acc[7]);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) br[i] = rbf(acc[i]);
    }

    float hv[S][8];
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const float inj_s = (MODE != 0) ? bf(INJ[r * S + s]) : 0.0f;
        const long long at = (static_cast<long long>(r) * S + s) * D + d0;
        const uint4 h4 = *reinterpret_cast<const uint4*>(H + at);
        const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&h4);
        uint4 hout4;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&hout4);
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 hf = __bfloat1622float2(hp[k]);
            float v0 = hf.x, v1 = hf.y;
            if constexpr (MODE != 0) {
                v0 = rbf(__fmaf_rn(br[2 * k], inj_s, v0));
                v1 = rbf(__fmaf_rn(br[2 * k + 1], inj_s, v1));
                op[k] = __floats2bfloat162_rn(v0, v1);
            }
            hv[s][2 * k] = v0;
            hv[s][2 * k + 1] = v1;
            ss = __fadd_rn(ss, __fadd_rn(__fmul_rn(v0, v0), __fmul_rn(v1, v1)));
        }
        if constexpr (MODE != 0) *reinterpret_cast<uint4*>(HOUT + at) = hout4;
        ss = warp_sum(ss);
        if (lane == 0) {
            pss_s[warp][s] = ss;
            PSS[(static_cast<long long>(r) * NC + warp) * S + s] = ss;
        }
    }
    __syncthreads();
    if (tid < S) {
        float all = 0.0f;
#pragma unroll
        for (int c = 0; c < NC; ++c) all = __fadd_rn(all, pss_s[c][tid]);
        rinv[tid] = tf_common::rms_scale(all, D, eps);
    }
    __syncthreads();
    qmm_frag::grid_launch();
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const float rv = rinv[s];
        const int col = s * D + d0;
        const float4 sc0 = *reinterpret_cast<const float4*>(SCALE + col);
        const float4 sc1 = *reinterpret_cast<const float4*>(SCALE + col + 4);
        const float sc[8] = {sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w};
        uint4 n4;
        __nv_bfloat162* np = reinterpret_cast<__nv_bfloat162*>(&n4);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            np[k] = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(hv[s][2 * k], rv), sc[2 * k]),
                                          __fmul_rn(__fmul_rn(hv[s][2 * k + 1], rv), sc[2 * k + 1]));
        }
        *reinterpret_cast<uint4*>(NORM + static_cast<long long>(r) * S * D + col) = n4;
    }
}

// Flash Next's shape: 2560 columns (10 slices), 4 streams.
extern "C" __global__ void __launch_bounds__(256) fn_hc_writeback_norm0(const __nv_bfloat16* H, float* PSS, const float* SCALE, __nv_bfloat16* NORM, float eps) {
    hc_writeback_norm<0, 8, 4>(H, nullptr, PSS, nullptr, nullptr, nullptr, nullptr, SCALE, NORM, 0, eps, 0, 1, 1);
}

extern "C" __global__ void __launch_bounds__(256) fn_hc_writeback_norm_moe(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const __nv_bfloat16* INJ,
    const float* Y, const float* WTS, const float* SCALE, __nv_bfloat16* NORM, float eps, int TOPK, int SLOTS) {
    hc_writeback_norm<2, 8, 4>(H, HOUT, PSS, nullptr, INJ, Y, WTS, SCALE, NORM, 0, eps, TOPK, SLOTS, 1);
}

extern "C" __global__ void __launch_bounds__(256) fn_hc_writeback_norm_slices(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const float* BR,
    const __nv_bfloat16* INJ, long long RS, const float* SCALE, __nv_bfloat16* NORM, float eps, int WORLD) {
    hc_writeback_norm<4, 8, 4>(H, HOUT, PSS, BR, INJ, nullptr, nullptr, SCALE, NORM, RS, eps, 0, 1, WORLD);
}

extern "C" __global__ void __launch_bounds__(256) fn_hc_writeback_norm_bf16(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const __nv_bfloat16* BR,
    const __nv_bfloat16* INJ, const float* SCALE, __nv_bfloat16* NORM, float eps) {
    hc_writeback_norm<5, 8, 4>(H, HOUT, PSS, reinterpret_cast<const float*>(BR), INJ, nullptr, nullptr, SCALE, NORM, 0, eps, 0, 1, 1);
}

// Vectorized stream-parallel hc_writeback_norm (grid = (rows, S=4, 1)): uint4/float4 I/O, 1 warp_sum/CTA + PDL!
template <int MODE, int NC, int S>
__device__ __forceinline__ void hc_writeback_norm_s4(const __nv_bfloat16* __restrict__ H, __nv_bfloat16* __restrict__ HOUT, float* __restrict__ PSS,
                                                     const float* __restrict__ BR, const __nv_bfloat16* __restrict__ INJ,
                                                     const float* __restrict__ Y, const float* __restrict__ WTS,
                                                     const float* __restrict__ SCALE, __nv_bfloat16* __restrict__ NORM,
                                                     long long RS, float eps, int TOPK, int SLOTS, int WORLD) {
    constexpr int D = NC * 256;
    __shared__ float pss_s[NC];
    __shared__ float rinv_s;
    const int r = blockIdx.x, s = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int d0 = tid * 8;
    const int col = s * D + d0;
    // Prefetch SCALE (static weights) before grid_wait() so PDL overlaps prior kernel tail!
    const float4 sc0 = *reinterpret_cast<const float4*>(SCALE + col);
    const float4 sc1 = *reinterpret_cast<const float4*>(SCALE + col + 4);
    qmm_frag::grid_wait();
    float br[8] = {};
    if constexpr (MODE == 4) {
        const long long base = static_cast<long long>(r) * D + d0;
        float4 a0 = *reinterpret_cast<const float4*>(BR + base);
        float4 a1 = *reinterpret_cast<const float4*>(BR + base + 4);
        for (int k = 1; k < WORLD; ++k) {
            const float4 b0 = *reinterpret_cast<const float4*>(BR + k * RS + base);
            const float4 b1 = *reinterpret_cast<const float4*>(BR + k * RS + base + 4);
            a0.x = __fadd_rn(a0.x, b0.x); a0.y = __fadd_rn(a0.y, b0.y);
            a0.z = __fadd_rn(a0.z, b0.z); a0.w = __fadd_rn(a0.w, b0.w);
            a1.x = __fadd_rn(a1.x, b1.x); a1.y = __fadd_rn(a1.y, b1.y);
            a1.z = __fadd_rn(a1.z, b1.z); a1.w = __fadd_rn(a1.w, b1.w);
        }
        br[0] = rbf(a0.x); br[1] = rbf(a0.y); br[2] = rbf(a0.z); br[3] = rbf(a0.w);
        br[4] = rbf(a1.x); br[5] = rbf(a1.y); br[6] = rbf(a1.z); br[7] = rbf(a1.w);
    } else if constexpr (MODE == 5) {
        const uint4 b4 = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(BR) + static_cast<long long>(r) * D + d0);
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&b4);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __bfloat1622float2(bp[k]);
            br[2 * k] = f.x;
            br[2 * k + 1] = f.y;
        }
    } else if constexpr (MODE == 2) {
        float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 a1 = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int k = 0; k <= TOPK; ++k) {
            const long long at = static_cast<long long>(r) * SLOTS + k;
            const float w = WTS[at];
            const float4 y0 = *reinterpret_cast<const float4*>(Y + at * D + d0);
            const float4 y1 = *reinterpret_cast<const float4*>(Y + at * D + d0 + 4);
            a0.x = __fmaf_rn(y0.x, w, a0.x); a0.y = __fmaf_rn(y0.y, w, a0.y);
            a0.z = __fmaf_rn(y0.z, w, a0.z); a0.w = __fmaf_rn(y0.w, w, a0.w);
            a1.x = __fmaf_rn(y1.x, w, a1.x); a1.y = __fmaf_rn(y1.y, w, a1.y);
            a1.z = __fmaf_rn(y1.z, w, a1.z); a1.w = __fmaf_rn(y1.w, w, a1.w);
        }
        br[0] = rbf(a0.x); br[1] = rbf(a0.y); br[2] = rbf(a0.z); br[3] = rbf(a0.w);
        br[4] = rbf(a1.x); br[5] = rbf(a1.y); br[6] = rbf(a1.z); br[7] = rbf(a1.w);
    }
    const float inj_s = (MODE != 0) ? bf(INJ[r * S + s]) : 0.0f;
    const long long at = (static_cast<long long>(r) * S + s) * D + d0;
    const uint4 h4 = *reinterpret_cast<const uint4*>(H + at);
    const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&h4);
    uint4 hout4;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&hout4);
    float hv[8];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 hf = __bfloat1622float2(hp[k]);
        float v0 = hf.x, v1 = hf.y;
        if constexpr (MODE != 0) {
            v0 = rbf(__fmaf_rn(br[2 * k], inj_s, v0));
            v1 = rbf(__fmaf_rn(br[2 * k + 1], inj_s, v1));
            op[k] = __floats2bfloat162_rn(v0, v1);
        }
        hv[2 * k] = v0;
        hv[2 * k + 1] = v1;
        ss = __fadd_rn(ss, __fadd_rn(__fmul_rn(v0, v0), __fmul_rn(v1, v1)));
    }
    if constexpr (MODE != 0) *reinterpret_cast<uint4*>(HOUT + at) = hout4;
    ss = warp_sum(ss);
    if (lane == 0) {
        pss_s[warp] = ss;
        PSS[(static_cast<long long>(r) * NC + warp) * S + s] = ss;
    }
    __syncthreads();
    if (tid == 0) {
        float all = 0.0f;
#pragma unroll
        for (int c = 0; c < NC; ++c) all = __fadd_rn(all, pss_s[c]);
        rinv_s = tf_common::rms_scale(all, D, eps);
    }
    __syncthreads();
    qmm_frag::grid_launch();
    const float rv = rinv_s;
    const float sc[8] = {sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w};
    uint4 n4;
    __nv_bfloat162* np = reinterpret_cast<__nv_bfloat162*>(&n4);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        np[k] = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(hv[2 * k], rv), sc[2 * k]),
                                      __fmul_rn(__fmul_rn(hv[2 * k + 1], rv), sc[2 * k + 1]));
    }
    *reinterpret_cast<uint4*>(NORM + static_cast<long long>(r) * S * D + col) = n4;
}

extern "C" __global__ void __launch_bounds__(256) fn_hc_writeback_norm0_s4(const __nv_bfloat16* H, float* PSS, const float* SCALE, __nv_bfloat16* NORM, float eps) {
    hc_writeback_norm_s4<0, 8, 4>(H, nullptr, PSS, nullptr, nullptr, nullptr, nullptr, SCALE, NORM, 0, eps, 0, 1, 1);
}

extern "C" __global__ void __launch_bounds__(256) fn_hc_writeback_norm_moe_s4(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const __nv_bfloat16* INJ,
    const float* Y, const float* WTS, const float* SCALE, __nv_bfloat16* NORM, float eps, int TOPK, int SLOTS) {
    hc_writeback_norm_s4<2, 8, 4>(H, HOUT, PSS, nullptr, INJ, Y, WTS, SCALE, NORM, 0, eps, TOPK, SLOTS, 1);
}

extern "C" __global__ void __launch_bounds__(256) fn_hc_writeback_norm_slices_s4(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const float* BR,
    const __nv_bfloat16* INJ, long long RS, const float* SCALE, __nv_bfloat16* NORM, float eps, int WORLD) {
    hc_writeback_norm_s4<4, 8, 4>(H, HOUT, PSS, BR, INJ, nullptr, nullptr, SCALE, NORM, RS, eps, 0, 1, WORLD);
}

extern "C" __global__ void __launch_bounds__(256) fn_hc_writeback_norm_bf16_s4(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const __nv_bfloat16* BR,
    const __nv_bfloat16* INJ, const float* SCALE, __nv_bfloat16* NORM, float eps) {
    hc_writeback_norm_s4<5, 8, 4>(H, HOUT, PSS, reinterpret_cast<const float*>(BR), INJ, nullptr, nullptr, SCALE, NORM, 0, eps, 0, 1, 1);
}

// qmm._qmm_hcdown, block (16 rows, 64 columns, K slice): the slice's normed rows times the down rows, fp32 to PART.
extern "C" __global__ void __launch_bounds__(128) fn_hc_down(const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS,
                                                             const float* __restrict__ SCALE, __nv_bfloat16* __restrict__ NORMED,
                                                             const uint4* __restrict__ W, const __nv_bfloat16* __restrict__ S,
                                                             const __nv_bfloat16* __restrict__ B, float* __restrict__ PART,
                                                             int M, float eps, int N, int K, int D, int NC, int SS, int SK) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __shared__ float rinv[16];
    const int kg = K / 32, per = kg / SK, width = per * 32, ld = width + 8;
    __nv_bfloat16* xt = reinterpret_cast<__nv_bfloat16*>(smem_raw);  // [16][width + 8] the slice's normed rows
    float* xsum = reinterpret_cast<float*>(smem_raw + 16 * ld * 2); // [16][per] their 32-group sums
    const int m0 = blockIdx.x * 16, n0 = blockIdx.y * TILE_N, slice = blockIdx.z, k0 = slice * width;
    const int st = k0 / D;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    if (threadIdx.x < 16) {
        const int r = m0 + threadIdx.x;
        const float total = r < M ? tf_common::sum_rn(NC, [&](int c) { return PSS[(static_cast<long long>(r) * NC + c) * SS + st]; }) : 0.0f;
        rinv[threadIdx.x] = tf_common::rms_scale(total, D, eps);
    }
    __syncthreads();
    const int vecs = width / 8;
    for (int e = threadIdx.x; e < 16 * vecs; e += blockDim.x) {
        const int rr = e / vecs, v = e % vecs, r = m0 + rr;
        uint4 out = make_uint4(0, 0, 0, 0);
        if (r < M) {
            const long long at = static_cast<long long>(r) * K + k0 + 8 * v;
            const uint4 raw = *reinterpret_cast<const uint4*>(H + at);
            const __nv_bfloat16* hv = reinterpret_cast<const __nv_bfloat16*>(&raw);
            float x[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) x[i] = rbf(__fmul_rn(__fmul_rn(bf(hv[i]), rinv[rr]), SCALE[k0 + 8 * v + i]));
            out = make_uint4(pack(x[0], x[1]), pack(x[2], x[3]), pack(x[4], x[5]), pack(x[6], x[7]));
            if (blockIdx.y == 0) *reinterpret_cast<uint4*>(NORMED + at) = out;
        }
        *reinterpret_cast<uint4*>(xt + rr * ld + 8 * v) = out;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < 16 * per; e += blockDim.x) {
        const int rr = e / per, i = e % per;
        float sum = 0.0f;
        for (int k = 0; k < 32; ++k) sum = __fadd_rn(sum, bf(xt[rr * ld + 32 * i + k]));
        xsum[rr * per + i] = sum;
    }
    __syncthreads();
    float acc[2][4] = {};
    const uint4* tile = W + static_cast<long long>(n0 / TILE_N) * kg * TILE_N;
#pragma unroll 2
    for (int i = 0; i < per; ++i) {
        const int grp = slice * per + i;
        uint32_t a[2][4];
        a_frags(xt + 32 * i, ld, a);
        const float xs0 = xsum[g * per + i], xs1 = xsum[(g + 8) * per + i];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int local = warp * 16 + j * 8 + g;
            float p[4];
            group_dot(p, a, tile[static_cast<long long>(grp) * TILE_N + local]);
            const int n = n0 + warp * 16 + j * 8 + 2 * t;
            const float s0 = n < N ? bf(S[static_cast<long long>(grp) * N + n]) : 0.0f;
            const float s1 = n + 1 < N ? bf(S[static_cast<long long>(grp) * N + n + 1]) : 0.0f;
            const float b0 = n < N ? bf(B[static_cast<long long>(grp) * N + n]) : 0.0f;
            const float b1 = n + 1 < N ? bf(B[static_cast<long long>(grp) * N + n + 1]) : 0.0f;
            acc[j][0] = __fmaf_rn(xs0, b0, __fmaf_rn(p[0], s0, acc[j][0]));
            acc[j][1] = __fmaf_rn(xs0, b1, __fmaf_rn(p[1], s1, acc[j][1]));
            acc[j][2] = __fmaf_rn(xs1, b0, __fmaf_rn(p[2], s0, acc[j][2]));
            acc[j][3] = __fmaf_rn(xs1, b1, __fmaf_rn(p[3], s1, acc[j][3]));
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int n = n0 + warp * 16 + j * 8 + 2 * t;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = m0 + g + 8 * h;
            if (r >= M) continue;
            float* out = PART + (static_cast<long long>(slice) * M + r) * N;
            if (n < N) out[n] = acc[j][2 * h];
            if (n + 1 < N) out[n + 1] = acc[j][2 * h + 1];
        }
    }
}

// glue._hc_reduce_act, a thread a column: SK (<= 32) slices in order, bf16 SiLU and its sums, the inject gates.
extern "C" __global__ void __launch_bounds__(1024) fn_hc_reduce_act(const float* __restrict__ PART, __nv_bfloat16* __restrict__ ACT,
                                                                    float* __restrict__ XS, __nv_bfloat16* __restrict__ INJ,
                                                                    int SK, int M, int S, int LOW, int HAS_INJ, int NDN) {
    __shared__ float a_s[1024];
    const int r = blockIdx.x, i = threadIdx.x;
    if (i < LOW + (HAS_INJ ? S : 0)) {
        float v = PART[static_cast<long long>(r) * NDN + i];
        if (SK > 1) {
            for (int s = 1; s < SK; ++s) v = __fadd_rn(v, PART[(static_cast<long long>(s) * M + r) * NDN + i]);
        }
        v = rbf(__fdiv_rn(rbf(v), static_cast<float>(S)));
        if (i < LOW) {
            const float a = bsilu(v);
            ACT[static_cast<long long>(r) * LOW + i] = __float2bfloat16_rn(a);
            if (XS != nullptr) a_s[i] = a;
        } else {
            INJ[static_cast<long long>(r) * S + (i - LOW)] = __float2bfloat16_rn(__fmul_rn(2.0f, bsig(v)));
        }
    }
    if (XS != nullptr) {
        __syncthreads();
        if (i < LOW / 32) {
            float sum = 0.0f;
            for (int k = 0; k < 32; ++k) sum = __fadd_rn(sum, a_s[i * 32 + k]);
            XS[static_cast<long long>(r) * (LOW / 32) + i] = sum;
        }
    }
}

// fn_hc_norm's 1 / rms of each row's streams [M, SS], a thread each: the column blocks' sums in order.
extern "C" __global__ void fn_hc_rinv(const float* __restrict__ PSS, float* __restrict__ RINV, int M, float eps, int D,
                                      int NC, int SS) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, r = i / SS, st = i % SS;
    if (r >= M) return;
    const float total = tf_common::sum_rn(NC, [&](int c) { return PSS[(static_cast<long long>(r) * NC + c) * SS + st]; });
    RINV[i] = tf_common::rms_scale(total, D, eps);
}

// fn_hc_mix with each normed value recomputed from the streams as fn_hc_norm rounds it (no normed rows read).
extern "C" __global__ void __launch_bounds__(256) fn_hc_mix_h(const __nv_bfloat16* __restrict__ UP, const __nv_bfloat16* __restrict__ H,
                                                              const float* __restrict__ RINV, const float* __restrict__ SCALE,
                                                              __nv_bfloat16* __restrict__ MIXED, float* __restrict__ XSM,
                                                              int D, int SS) {
    __shared__ float ms[256];
    const int r = blockIdx.x, d = blockIdx.y * 256 + threadIdx.x;
    const long long row = static_cast<long long>(r) * SS * D;
    float m = 0.0f;
    if (d < D) {
        float total = 0.0f;
        for (int s = 0; s < SS; ++s) {
            const long long at = row + static_cast<long long>(s) * D + d;
            const float nv = rbf(__fmul_rn(__fmul_rn(bf(H[at]), RINV[r * SS + s]), SCALE[s * D + d]));
            total = __fadd_rn(total, rbf(__fmul_rn(bsig(bf(UP[at])), nv)));
        }
        m = rbf(__fdiv_rn(total, static_cast<float>(SS)));
        MIXED[static_cast<long long>(r) * D + d] = __float2bfloat16_rn(m);
    }
    ms[threadIdx.x] = m;
    __syncthreads();
    const int g = threadIdx.x;
    if (g < 8 && blockIdx.y * 256 + g * 32 < D) {
        float sum = 0.0f;
        for (int k = 0; k < 32; ++k) sum = __fadd_rn(sum, ms[g * 32 + k]);
        XSM[static_cast<long long>(r) * (D / 32) + blockIdx.y * 8 + g] = sum;
    }
}

// qmm._qmm_upmix, block (16 rows, 32 dims), two warps a stream (SS 4): the up rows, then the streams mixed in order.
extern "C" __global__ void __launch_bounds__(256) fn_hc_upmix(const __nv_bfloat16* __restrict__ X, const float* __restrict__ XS,
                                                              const uint4* __restrict__ W, const __nv_bfloat16* __restrict__ S,
                                                              const __nv_bfloat16* __restrict__ B, const __nv_bfloat16* __restrict__ NORMED,
                                                              __nv_bfloat16* __restrict__ MIXED, float* __restrict__ XSM,
                                                              int M, int N, int K, int D, int SS) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int kg = K / 32;
    const int ld = K + 8;
    __nv_bfloat16* xt = reinterpret_cast<__nv_bfloat16*>(smem_raw);  // [16][K + 8]
    float* part = reinterpret_cast<float*>(smem_raw + 16 * ld * 2); // [SS][16][32] each stream's terms
    const int m0 = blockIdx.x * 16, j = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    for (int e = threadIdx.x; e < 16 * (K / 8); e += blockDim.x) {
        const int rr = e / (K / 8), v = e % (K / 8), r = m0 + rr;
        *reinterpret_cast<uint4*>(xt + rr * ld + 8 * v) = r < M ? *reinterpret_cast<const uint4*>(X + static_cast<long long>(r) * K + 8 * v) : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
    const int st = warp >> 1;
    const int row0 = st * D + j * 32;
    const int q0 = 2 * (warp & 1);  // this warp's two of the stream's four 8-column tiles
    float acc[4][4] = {};
#pragma unroll 5
    for (int grp = 0; grp < kg; ++grp) {
        uint32_t a[2][4];
        a_frags(xt + grp * 32, ld, a);
        const float xs0 = m0 + g < M ? XS[static_cast<long long>(m0 + g) * kg + grp] : 0.0f;
        const float xs1 = m0 + g + 8 < M ? XS[static_cast<long long>(m0 + g + 8) * kg + grp] : 0.0f;
#pragma unroll
        for (int q = q0; q < q0 + 2; ++q) {
            const int col = row0 + q * 8 + g;
            float p[4];
            group_dot(p, a, W[(static_cast<long long>(col / TILE_N) * kg + grp) * TILE_N + col % TILE_N]);
            const int n = row0 + q * 8 + 2 * t;
            const float s0 = bf(S[static_cast<long long>(grp) * N + n]), s1 = bf(S[static_cast<long long>(grp) * N + n + 1]);
            const float b0 = bf(B[static_cast<long long>(grp) * N + n]), b1 = bf(B[static_cast<long long>(grp) * N + n + 1]);
            acc[q][0] = __fmaf_rn(xs0, b0, __fmaf_rn(p[0], s0, acc[q][0]));
            acc[q][1] = __fmaf_rn(xs0, b1, __fmaf_rn(p[1], s1, acc[q][1]));
            acc[q][2] = __fmaf_rn(xs1, b0, __fmaf_rn(p[2], s0, acc[q][2]));
            acc[q][3] = __fmaf_rn(xs1, b1, __fmaf_rn(p[3], s1, acc[q][3]));
        }
    }
#pragma unroll
    for (int q = q0; q < q0 + 2; ++q)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int rr = g + 8 * (e >> 1), dd = q * 8 + 2 * t + (e & 1), r = m0 + rr;
            const float nv = r < M ? bf(NORMED[static_cast<long long>(r) * N + row0 + q * 8 + 2 * t + (e & 1)]) : 0.0f;
            part[(st * 16 + rr) * 32 + dd] = rbf(__fmul_rn(bsig(rbf(acc[q][e])), nv));
        }
    __syncthreads();
    __shared__ float mixed_s[16][32];
    for (int e = threadIdx.x; e < 16 * 32; e += blockDim.x) {
        const int rr = e >> 5, dd = e & 31;
        float total = 0.0f;
        for (int s = 0; s < SS; ++s) total = __fadd_rn(total, part[(s * 16 + rr) * 32 + dd]);
        const float m = rbf(__fdiv_rn(total, static_cast<float>(SS)));
        mixed_s[rr][dd] = m;
        if (m0 + rr < M) MIXED[static_cast<long long>(m0 + rr) * D + j * 32 + dd] = __float2bfloat16_rn(m);
    }
    __syncthreads();
    if (threadIdx.x < 16 && m0 + threadIdx.x < M) {
        float sum = 0.0f;
        for (int k = 0; k < 32; ++k) sum = __fadd_rn(sum, mixed_s[threadIdx.x][k]);
        XSM[static_cast<long long>(m0 + threadIdx.x) * (D / 32) + j] = sum;
    }
}

// glue._ple_gate, a block a row: per stream normed keys and queries, their dot's signed root gating the values.
extern "C" __global__ void __launch_bounds__(512) fn_ple_gate(const __nv_bfloat16* __restrict__ KEYS, const __nv_bfloat16* __restrict__ VALS,
                                                              const __nv_bfloat16* __restrict__ H, const float* __restrict__ NK,
                                                              const float* __restrict__ NQ, __nv_bfloat16* __restrict__ GATED,
                                                              float* __restrict__ PSS, float eps, int D, int S) {
    __shared__ float scratch[32];
    const int r = blockIdx.x;
    const float fd = static_cast<float>(D);
    for (int s = 0; s < S; ++s) {
        const long long row = static_cast<long long>(r) * S * D + static_cast<long long>(s) * D;
        float kss = 0.0f, qss = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const float kv = bf(KEYS[row + d]), hv = bf(H[row + d]);
            kss = __fmaf_rn(kv, kv, kss);
            qss = __fmaf_rn(hv, hv, qss);
        }
        kss = block_sum_serial(kss, scratch);
        qss = block_sum_serial(qss, scratch);
        const float krinv = tf_common::rms_scale(kss, D, eps);
        const float qrinv = tf_common::rms_scale(qss, D, eps);
        float dot = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const float kn = rbf(__fmul_rn(__fmul_rn(bf(KEYS[row + d]), krinv), NK[s * D + d]));
            const float qn = rbf(__fmul_rn(__fmul_rn(bf(H[row + d]), qrinv), NQ[s * D + d]));
            dot = __fadd_rn(dot, rbf(__fmul_rn(kn, qn)));
        }
        dot = block_sum_serial(dot, scratch);
        float gate = rbf(__fdiv_rn(dot, __fsqrt_rn(fd)));
        const float mag = __fsqrt_rn(fmaxf(fabsf(gate), 1e-6f));
        gate = rbf(gate > 0.0f ? mag : (gate < 0.0f ? -mag : 0.0f));
        const float sg = bsig(gate);
        float gss = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const float gv = rbf(__fmul_rn(sg, bf(VALS[static_cast<long long>(r) * D + d])));
            GATED[row + d] = __float2bfloat16_rn(gv);
            gss = __fmaf_rn(gv, gv, gss);
        }
        gss = block_sum_serial(gss, scratch);
        if (threadIdx.x == 0) PSS[static_cast<long long>(r) * S + s] = gss;
    }
}

// Vectorized 1-pass uint4 fn_ple_gate for D=2048: grid=(rows, S, 1), block=256 (4x CTAs on 188 SMs, 1 read of KEYS & H).
extern "C" __global__ void __launch_bounds__(256)
fn_ple_gate_vec(const __nv_bfloat16* __restrict__ KEYS, const __nv_bfloat16* __restrict__ VALS,
                const __nv_bfloat16* __restrict__ H, const float* __restrict__ NK,
                const float* __restrict__ NQ, __nv_bfloat16* __restrict__ GATED,
                float* __restrict__ PSS, float eps, int D, int S) {
    __shared__ float scratch[32];
    const int r = blockIdx.x, s = blockIdx.y, tid = threadIdx.x;
    const int d0 = tid * 8;
    const long long row = static_cast<long long>(r) * S * D + static_cast<long long>(s) * D;
    const uint4 k4 = *reinterpret_cast<const uint4*>(KEYS + row + d0);
    const uint4 h4 = *reinterpret_cast<const uint4*>(H + row + d0);
    const uint32_t kw[4] = {k4.x, k4.y, k4.z, k4.w};
    const uint32_t hw[4] = {h4.x, h4.y, h4.z, h4.w};
    float kss = 0.0f, qss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kw[i]));
        const float2 hf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hw[i]));
        kss = __fmaf_rn(kf.x, kf.x, kss);
        kss = __fmaf_rn(kf.y, kf.y, kss);
        qss = __fmaf_rn(hf.x, hf.x, qss);
        qss = __fmaf_rn(hf.y, hf.y, qss);
    }
    kss = block_sum_serial(kss, scratch);
    qss = block_sum_serial(qss, scratch);
    const float krinv = tf_common::rms_scale(kss, D, eps);
    const float qrinv = tf_common::rms_scale(qss, D, eps);
    const float4 nk0 = *reinterpret_cast<const float4*>(NK + s * D + d0);
    const float4 nk1 = *reinterpret_cast<const float4*>(NK + s * D + d0 + 4);
    const float4 nq0 = *reinterpret_cast<const float4*>(NQ + s * D + d0);
    const float4 nq1 = *reinterpret_cast<const float4*>(NQ + s * D + d0 + 4);
    const float nka[8] = {nk0.x, nk0.y, nk0.z, nk0.w, nk1.x, nk1.y, nk1.z, nk1.w};
    const float nqa[8] = {nq0.x, nq0.y, nq0.z, nq0.w, nq1.x, nq1.y, nq1.z, nq1.w};
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kw[i]));
        const float2 hf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hw[i]));
        const float kn0 = rbf(__fmul_rn(__fmul_rn(kf.x, krinv), nka[2 * i]));
        const float qn0 = rbf(__fmul_rn(__fmul_rn(hf.x, qrinv), nqa[2 * i]));
        const float kn1 = rbf(__fmul_rn(__fmul_rn(kf.y, krinv), nka[2 * i + 1]));
        const float qn1 = rbf(__fmul_rn(__fmul_rn(hf.y, qrinv), nqa[2 * i + 1]));
        dot = __fadd_rn(dot, rbf(__fmul_rn(kn0, qn0)));
        dot = __fadd_rn(dot, rbf(__fmul_rn(kn1, qn1)));
    }
    dot = block_sum_serial(dot, scratch);
    float gate = rbf(__fdiv_rn(dot, __fsqrt_rn(static_cast<float>(D))));
    const float mag = __fsqrt_rn(fmaxf(fabsf(gate), 1e-6f));
    gate = rbf(gate > 0.0f ? mag : (gate < 0.0f ? -mag : 0.0f));
    const float sg = bsig(gate);
    const uint4 v4 = *reinterpret_cast<const uint4*>(VALS + static_cast<long long>(r) * D + d0);
    const uint32_t vw[4] = {v4.x, v4.y, v4.z, v4.w};
    uint32_t gw[4];
    float gss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162 vp = *reinterpret_cast<const __nv_bfloat162*>(&vw[i]);
        const float2 vf = __bfloat1622float2(vp);
        const float g0 = rbf(__fmul_rn(sg, vf.x));
        const float g1 = rbf(__fmul_rn(sg, vf.y));
        const __nv_bfloat162 gp = __floats2bfloat162_rn(g0, g1);
        gw[i] = *reinterpret_cast<const uint32_t*>(&gp);
        gss = __fmaf_rn(g0, g0, gss);
        gss = __fmaf_rn(g1, g1, gss);
    }
    *reinterpret_cast<uint4*>(GATED + row + d0) = make_uint4(gw[0], gw[1], gw[2], gw[3]);
    gss = block_sum_serial(gss, scratch);
    if (tid == 0) PSS[static_cast<long long>(r) * S + s] = gss;
}

// glue._ple_conv, program (row, 512 columns): precompute 4 tap rinv values once per CTA in SMEM + reuse last tap xv for NROW!
extern "C" __global__ void __launch_bounds__(512) fn_ple_conv(const __nv_bfloat16* __restrict__ GATED, const float* __restrict__ PSS,
                                                              const float* __restrict__ NC, const __nv_bfloat16* __restrict__ TAIL,
                                                              const __nv_bfloat16* __restrict__ CW, const __nv_bfloat16* H,
                                                              __nv_bfloat16* HOUT, __nv_bfloat16* __restrict__ NROW, float eps,
                                                              int D, int S, int TAPS, int DIL) {
    const int r = blockIdx.x;
    const int w = S * D, nt = (TAPS - 1) * DIL;
    const int e = blockIdx.y * blockDim.x + threadIdx.x;
    const int s = (blockIdx.y * blockDim.x) / D;
    const float fd = static_cast<float>(D);
    __shared__ float s_rinv[8];
    if (threadIdx.x < TAPS && TAPS <= 8) {
        const int at_t = r + threadIdx.x * DIL;
        if (at_t >= nt) {
            const int rr = at_t - nt;
            s_rinv[threadIdx.x] = __frsqrt_rn(__fadd_rn(__fdiv_rn(PSS[rr * S + s], fd), eps));
        }
    }
    __syncthreads();
    if (e >= w) return;
    const int es = e / D;
    const float nc_e = NC[e];
    float acc = 0.0f;
    float last_xv = 0.0f;
    float g = 0.0f;
    if (TAPS == 4) {
        const uint2 cw_raw = *reinterpret_cast<const uint2*>(CW + static_cast<long long>(e) * 4);
        const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw_raw);
        const float2 cw01 = __bfloat1622float2(cw2[0]);
        const float2 cw23 = __bfloat1622float2(cw2[1]);
        const float cw_f[4] = {cw01.x, cw01.y, cw23.x, cw23.y};
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int at = r + t * DIL;
            float xv;
            if (at < nt) {
                xv = bf(TAIL[static_cast<long long>(at) * w + e]);
            } else {
                const int rr = at - nt;
                const float rinv = (es == s) ? s_rinv[t] : __frsqrt_rn(__fadd_rn(__fdiv_rn(PSS[rr * S + es], fd), eps));
                const float gv = bf(GATED[static_cast<long long>(rr) * w + e]);
                if (t == 3) g = gv;
                xv = rbf(__fmul_rn(__fmul_rn(gv, rinv), nc_e));
            }
            if (t == 3) last_xv = xv;
            acc = __fmaf_rn(cw_f[t], xv, acc);
        }
    } else {
        for (int t = 0; t < TAPS; ++t) {
            const int at = r + t * DIL;
            float xv;
            if (at < nt) {
                xv = bf(TAIL[static_cast<long long>(at) * w + e]);
            } else {
                const int rr = at - nt;
                const float rinv = (es == s && TAPS <= 8) ? s_rinv[t] : __frsqrt_rn(__fadd_rn(__fdiv_rn(PSS[rr * S + es], fd), eps));
                const float gv = bf(GATED[static_cast<long long>(rr) * w + e]);
                if (t == TAPS - 1) g = gv;
                xv = rbf(__fmul_rn(__fmul_rn(gv, rinv), nc_e));
            }
            if (t == TAPS - 1) last_xv = xv;
            acc = __fmaf_rn(bf(CW[static_cast<long long>(e) * TAPS + t]), xv, acc);
        }
    }
    const float ra = rbf(acc);
    const float act = rbf(__fdividef(ra, 1.0f + __expf(-ra)));
    const long long at = static_cast<long long>(r) * w + e;
    const float ple = rbf(__fadd_rn(g, act));
    HOUT[at] = __float2bfloat16_rn(__fadd_rn(bf(H[at]), ple));
    NROW[at] = __float2bfloat16_rn(last_xv);
}

// glue._add_streams: out[r, s] = bf16(e[r] + hs[r, s]), the MTP head's input streams.
extern "C" __global__ void fn_add_streams(const __nv_bfloat16* __restrict__ E, const __nv_bfloat16* __restrict__ HS,
                                          __nv_bfloat16* __restrict__ OUT, int D, int S) {
    const int r = blockIdx.x, d = blockIdx.y * blockDim.x + threadIdx.x;
    if (d >= D) return;
    const float e = bf(E[static_cast<long long>(r) * D + d]);
    for (int s = 0; s < S; ++s) {
        const long long at = (static_cast<long long>(r) * S + s) * D + d;
        OUT[at] = __float2bfloat16_rn(__fadd_rn(e, bf(HS[at])));
    }
}

#include "flashnext_hc_dense.cuh"

// Shared expert uses its own BF16 projection outputs and rounding boundaries.
extern "C" __global__ void fn_shared_swiglu(const __nv_bfloat16* GATE, const __nv_bfloat16* UP,
                                             __nv_bfloat16* ACT, int W) {
    const int r = blockIdx.x, j = blockIdx.y * blockDim.x + threadIdx.x;
    if (j >= W) return;
    const long long at = static_cast<long long>(r) * W + j;
    ACT[at] = __float2bfloat16_rn(__fmul_rn(bsilu(bf(GATE[at])), bf(UP[at])));
}

// Write only the final reserved slot; routed slots retain their FP32 partial sums.
extern "C" __global__ void fn_shared_scatter(const float* SHARED, float* Y, int D, int SLOTS) {
    const int r = blockIdx.x, j = blockIdx.y * blockDim.x + threadIdx.x;
    if (j < D) Y[(static_cast<long long>(r) * SLOTS + SLOTS - 1) * D + j] = SHARED[static_cast<long long>(r) * D + j];
}

// Training alone keeps the up rows; the existing serving functions above stay byte-identical.
extern "C" __global__ void __launch_bounds__(256) fn_hc_upmix_up(const __nv_bfloat16* __restrict__ X, const float* __restrict__ XS,
                                                                 const uint4* __restrict__ W, const __nv_bfloat16* __restrict__ S,
                                                                 const __nv_bfloat16* __restrict__ B, const __nv_bfloat16* __restrict__ NORMED,
                                                                 __nv_bfloat16* __restrict__ MIXED, float* __restrict__ XSM,
                                                                 __nv_bfloat16* __restrict__ UP, int M, int N, int K, int D, int SS) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int kg = K / 32;
    const int ld = K + 8;
    __nv_bfloat16* xt = reinterpret_cast<__nv_bfloat16*>(smem_raw);  // [16][K + 8]
    float* part = reinterpret_cast<float*>(smem_raw + 16 * ld * 2); // [SS][16][32] each stream's terms
    const int m0 = blockIdx.x * 16, j = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    for (int e = threadIdx.x; e < 16 * (K / 8); e += blockDim.x) {
        const int rr = e / (K / 8), v = e % (K / 8), r = m0 + rr;
        *reinterpret_cast<uint4*>(xt + rr * ld + 8 * v) = r < M ? *reinterpret_cast<const uint4*>(X + static_cast<long long>(r) * K + 8 * v) : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
    const int st = warp >> 1;
    const int row0 = st * D + j * 32;
    const int q0 = 2 * (warp & 1);  // this warp's two of the stream's four 8-column tiles
    float acc[4][4] = {};
#pragma unroll 5
    for (int grp = 0; grp < kg; ++grp) {
        uint32_t a[2][4];
        a_frags(xt + grp * 32, ld, a);
        const float xs0 = m0 + g < M ? XS[static_cast<long long>(m0 + g) * kg + grp] : 0.0f;
        const float xs1 = m0 + g + 8 < M ? XS[static_cast<long long>(m0 + g + 8) * kg + grp] : 0.0f;
#pragma unroll
        for (int q = q0; q < q0 + 2; ++q) {
            const int col = row0 + q * 8 + g;
            float p[4];
            group_dot(p, a, W[(static_cast<long long>(col / TILE_N) * kg + grp) * TILE_N + col % TILE_N]);
            const int n = row0 + q * 8 + 2 * t;
            const float s0 = bf(S[static_cast<long long>(grp) * N + n]), s1 = bf(S[static_cast<long long>(grp) * N + n + 1]);
            const float b0 = bf(B[static_cast<long long>(grp) * N + n]), b1 = bf(B[static_cast<long long>(grp) * N + n + 1]);
            acc[q][0] = __fmaf_rn(xs0, b0, __fmaf_rn(p[0], s0, acc[q][0]));
            acc[q][1] = __fmaf_rn(xs0, b1, __fmaf_rn(p[1], s1, acc[q][1]));
            acc[q][2] = __fmaf_rn(xs1, b0, __fmaf_rn(p[2], s0, acc[q][2]));
            acc[q][3] = __fmaf_rn(xs1, b1, __fmaf_rn(p[3], s1, acc[q][3]));
        }
    }
#pragma unroll
    for (int q = q0; q < q0 + 2; ++q)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int rr = g + 8 * (e >> 1), dd = q * 8 + 2 * t + (e & 1), r = m0 + rr;
            const float nv = r < M ? bf(NORMED[static_cast<long long>(r) * N + row0 + q * 8 + 2 * t + (e & 1)]) : 0.0f;
            const float u = rbf(acc[q][e]);
            if constexpr (true) {
                if (r < M) UP[static_cast<long long>(r) * N + row0 + q * 8 + 2 * t + (e & 1)] = __float2bfloat16_rn(u);
            }
            part[(st * 16 + rr) * 32 + dd] = rbf(__fmul_rn(bsig(u), nv));
        }
    __syncthreads();
    __shared__ float mixed_s[16][32];
    for (int e = threadIdx.x; e < 16 * 32; e += blockDim.x) {
        const int rr = e >> 5, dd = e & 31;
        float total = 0.0f;
        for (int s = 0; s < SS; ++s) total = __fadd_rn(total, part[(s * 16 + rr) * 32 + dd]);
        const float m = rbf(__fdiv_rn(total, static_cast<float>(SS)));
        mixed_s[rr][dd] = m;
        if (m0 + rr < M) MIXED[static_cast<long long>(m0 + rr) * D + j * 32 + dd] = __float2bfloat16_rn(m);
    }
    __syncthreads();
    if (threadIdx.x < 16 && m0 + threadIdx.x < M) {
        float sum = 0.0f;
        for (int k = 0; k < 32; ++k) sum = __fadd_rn(sum, mixed_s[threadIdx.x][k]);
        XSM[static_cast<long long>(m0 + threadIdx.x) * (D / 32) + j] = sum;
    }
}

#include "flashnext_tap.cuh"

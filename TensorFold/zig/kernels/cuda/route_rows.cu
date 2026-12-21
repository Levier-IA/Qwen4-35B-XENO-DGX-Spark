// Softmax top-k routing rows for every CUDA family (float64 reference: core/route_ref.zig), a row's bits its own.

// Router logits on mma tiles, K ascending from zero (a row's sums never depend on the row count), and top-k rows.

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

#include "common/glue_math.cuh"
#include "common/qmm_frag.cuh"
#include "common/router_mma.cuh"

using namespace tf_glue;

namespace tf_route {

constexpr int NT = 128;
constexpr int MOST = 8;  // logits a thread holds: up to NT * MOST experts

// The block's largest (value, index), lower index on ties; slots alternate by `parity`: one barrier an iteration.
__device__ __forceinline__ void block_best(float& v, int& i, float (*sv)[NT / 32], int (*si)[NT / 32], int parity) {
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, off);
        const int oi = __shfl_xor_sync(0xffffffffu, i, off);
        if (ov > v || (ov == v && oi < i)) {
            v = ov;
            i = oi;
        }
    }
    const int warp = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) {
        sv[parity][warp] = v;
        si[parity][warp] = i;
    }
    __syncthreads();
    v = sv[parity][0];
    i = si[parity][0];
    for (int w = 1; w < NT / 32; ++w)
        if (sv[parity][w] > v || (sv[parity][w] == v && si[parity][w] < i)) {
            v = sv[parity][w];
            i = si[parity][w];
        }
}

}  // namespace tf_route

using namespace tf_route;

// route_logits over 32 experts a block (prompt chunks: the input rows are read once per 32 experts).
extern "C" __global__ void __launch_bounds__(128) tf_route_logits(const __nv_bfloat16* __restrict__ X, int x_ld,
                                                                  const __nv_bfloat16* __restrict__ W, float* __restrict__ OUT,
                                                                  int M, int D, int E) {
    tf_router_mma::logits<4, 2, 128>(X, x_ld, W, OUT, M, D, E);
}

// route_logits over 64 rows and 64 experts a block, eight warps (RT=4 -> 36.9 KiB SMEM = 2 CTAs/SM, 0 B stack spills!).
extern "C" __global__ void __launch_bounds__(256) tf_route_logits_wide(const __nv_bfloat16* __restrict__ X, int x_ld,
                                                                       const __nv_bfloat16* __restrict__ W, float* __restrict__ OUT,
                                                                       int M, int D, int E) {
    tf_router_mma::logits<8, 2, 64, 4, true>(X, x_ld, W, OUT, M, D, E);
}

// route_logits with three stages of 256 in flight (up to 16 rows, fallback when clusters unavailable).
extern "C" __global__ void __launch_bounds__(128) tf_route_logits_few(const __nv_bfloat16* __restrict__ X, int x_ld,
                                                                     const __nv_bfloat16* __restrict__ W, float* __restrict__ OUT,
                                                                     int M, int D, int E) {
    tf_router_mma::logits<4, 3, 256>(X, x_ld, W, OUT, M, D, E);
}

// Cluster Split-K decode router: 16 rows x 16 experts x SK (4 or 8) CTAs -> 136-272 CTAs on 188 SMs & GB10 (15x more CTAs!).
extern "C" __global__ void __launch_bounds__(64) tf_route_logits_sk(const __nv_bfloat16* __restrict__ X, int x_ld,
                                                                    const __nv_bfloat16* __restrict__ W, float* __restrict__ OUT,
                                                                    int M, int D, int E, int SK) {
    tf_router_mma::logits<2, 2, 128, 1, false, false, true>(X, x_ld, W, OUT, M, D, E, SK);
}

// Cluster Split-K CONC_4/CONC_8 router: 64 rows x 16 experts x SK CTAs (23 KiB SMEM -> 4 CTAs/SM, 1x-2x W reads vs 3x-5x!).
extern "C" __global__ void __launch_bounds__(64) tf_route_logits_sk64(const __nv_bfloat16* __restrict__ X, int x_ld,
                                                                      const __nv_bfloat16* __restrict__ W, float* __restrict__ OUT,
                                                                      int M, int D, int E, int SK) {
    tf_router_mma::logits<2, 2, 64, 4, false, false, true>(X, x_ld, W, OUT, M, D, E, SK);
}

template <int M_CAP>
static __device__ __forceinline__ void route_topk_body(const float* __restrict__ L, int NL, int NE, int TOPK,
                                                       int* __restrict__ PICK, float* __restrict__ WTS, int SLOTS,
                                                       int shared) {
    __shared__ float sv[2][NT / 32];
    __shared__ int si[2][NT / 32];
    const int r = blockIdx.x;
    const float* row = L + static_cast<long long>(r) * NL;
    qmm_frag::grid_wait();
    float v[M_CAP];
#pragma unroll
    for (int j = 0; j < M_CAP; ++j) {
        const int i = threadIdx.x + j * NT;
        v[j] = i < NE ? row[i] : -INFINITY;
    }
    float top = 0.0f, total = 0.0f, mine = 0.0f;
    int pick = 0;
    for (int k = 0; k < TOPK; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < M_CAP; ++j) {
            const int i = threadIdx.x + j * NT;
            if (v[j] > bv || (v[j] == bv && i < bi)) {
                bv = v[j];
                bi = i;
            }
        }
        block_best(bv, bi, sv, si, k & 1);
        if (k == 0) top = bv;
#pragma unroll
        for (int j = 0; j < M_CAP; ++j)
            if (threadIdx.x + j * NT == bi) v[j] = -INFINITY;
        const float ex = tf_exp(__fsub_rn(bv, top));
        total = __fadd_rn(total, ex);
        if (threadIdx.x == k) {
            mine = ex;
            pick = bi;
        }
    }
    if (threadIdx.x < TOPK) {
        PICK[static_cast<long long>(r) * SLOTS + threadIdx.x] = pick;
        WTS[static_cast<long long>(r) * SLOTS + threadIdx.x] = rbf(__fdiv_rn(mine, total));
    }
    if (shared && threadIdx.x == 0) {
        PICK[static_cast<long long>(r) * SLOTS + TOPK] = NE;
        WTS[static_cast<long long>(r) * SLOTS + TOPK] = rbf(tf_sigmoid(rbf(row[NE])));
    }
    qmm_frag::grid_launch();
}

// A row's TOPK largest of NE logits (lower id on ties), bf16(e^(l_k - l_0) / sum); `shared`: slot TOPK gated by NE.
extern "C" __global__ void __launch_bounds__(NT) tf_route_topk(const float* __restrict__ L, int NL, int NE, int TOPK,
                                                               int* __restrict__ PICK, float* __restrict__ WTS, int SLOTS,
                                                               int shared) {
    route_topk_body<MOST>(L, NL, NE, TOPK, PICK, WTS, SLOTS, shared);
}

// Specialized 1-warp (32-thread, 0 SMEM, 0 __syncthreads()) top-k for NE <= 256 (eliminates 320 CTA barriers/step!).
extern "C" __global__ void __launch_bounds__(32) tf_route_topk_256(const float* __restrict__ L, int NL, int NE, int TOPK,
                                                                   int* __restrict__ PICK, float* __restrict__ WTS, int SLOTS,
                                                                   int shared) {
    const int r = blockIdx.x, lane = threadIdx.x;
    const float* row = L + static_cast<long long>(r) * NL;
    qmm_frag::grid_wait();
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = lane + j * 32;
        v[j] = i < NE ? row[i] : -INFINITY;
    }
    float top = 0.0f, total = 0.0f, mine = 0.0f;
    int pick = 0;
    for (int k = 0; k < TOPK; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = lane + j * 32;
            if (v[j] > bv || (v[j] == bv && i < bi)) {
                bv = v[j];
                bi = i;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (k == 0) top = bv;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (lane + j * 32 == bi) v[j] = -INFINITY;
        const float ex = tf_exp(__fsub_rn(bv, top));
        total = __fadd_rn(total, ex);
        if (lane == k) {
            mine = ex;
            pick = bi;
        }
    }
    if (lane < TOPK) {
        PICK[static_cast<long long>(r) * SLOTS + lane] = pick;
        WTS[static_cast<long long>(r) * SLOTS + lane] = rbf(__fdiv_rn(mine, total));
    }
    if (shared && lane == 0) {
        PICK[static_cast<long long>(r) * SLOTS + TOPK] = NE;
        WTS[static_cast<long long>(r) * SLOTS + TOPK] = rbf(tf_sigmoid(rbf(row[NE])));
    }
    qmm_frag::grid_launch();
}

__device__ __forceinline__ void quant_k128_group(
    const __nv_bfloat16* __restrict__ X, int K, uint8_t* __restrict__ Xq, float* __restrict__ Xs,
    int row, int sg, int SG, int t) {
#if __CUDA_ARCH__ >= 890
    const uint4 v = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(row) * K + sg * 128 + t * 8);
    const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
    const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
    float am = fmaxf(fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a1.x), fabsf(a1.y))),
                     fmaxf(fmaxf(fabsf(b0.x), fabsf(b0.y)), fmaxf(fabsf(b1.x), fabsf(b1.y))));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
    const float inv = am > 0.0f ? __fdividef(448.0f, am) : 0.0f;
    uint16_t e0, e1, e2, e3;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e0) : "f"(__fmul_rn(a0.x, inv)), "f"(__fmul_rn(a0.y, inv)));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e1) : "f"(__fmul_rn(a1.x, inv)), "f"(__fmul_rn(a1.y, inv)));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e2) : "f"(__fmul_rn(b0.x, inv)), "f"(__fmul_rn(b0.y, inv)));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e3) : "f"(__fmul_rn(b1.x, inv)), "f"(__fmul_rn(b1.y, inv)));
    const uint32_t w0 = static_cast<uint32_t>(e0) | (static_cast<uint32_t>(e1) << 16);
    const uint32_t w1 = static_cast<uint32_t>(e2) | (static_cast<uint32_t>(e3) << 16);
    *reinterpret_cast<uint2*>(Xq + static_cast<size_t>(row) * K + sg * 128 + t * 8) = make_uint2(w0, w1);
    if (t == 0) Xs[static_cast<size_t>(row) * SG + sg] = __fmul_rn(am, 1.0f / 448.0f);
#else
    (void)X; (void)K; (void)Xq; (void)Xs; (void)row; (void)sg; (void)SG; (void)t;
#endif
}

// Multi-CTA fused 1x128 input quant + parallel s.moe_f32 clear (overlapped behind routerMany via PDL!) + exact topk_256.
// Eliminates 40 cuMemsetD8Async launches, 80 broken PDL drains, and 40 quant_k128 launches per step on CONC_4/CONC_8!
extern "C" __global__ void __launch_bounds__(128) tf_route_topk_256_quant_clear(
    const float* __restrict__ L, int NL, int NE, int TOPK, int* __restrict__ PICK, float* __restrict__ WTS,
    int SLOTS, int shared, const __nv_bfloat16* __restrict__ X, uint8_t* __restrict__ Xq, float* __restrict__ Xs,
    int K, float4* __restrict__ clear_buf) {
    const int r = blockIdx.x, tid = threadIdx.x;
    // Phase 0 (100% overlapped with routerMany BEFORE grid_wait!): quantize row r of s.mixed & zero row r of s.moe_f32!
    if (X != nullptr) {
        const int SG = K >> 7;
        const int hw = tid >> 4, t = tid & 15;
        for (int sg = hw; sg < SG; sg += 8) quant_k128_group(X, K, Xq, Xs, r, sg, SG, t);
    }
    if (clear_buf != nullptr) {
        const int f4_per_row = K >> 2;
        const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4* dst = clear_buf + static_cast<size_t>(r) * f4_per_row;
        for (int i = tid; i < f4_per_row; i += 128) dst[i] = z;
    }

    qmm_frag::grid_wait();
    if (tid < 32) {
        const int lane = tid;
        const float* row = L + static_cast<long long>(r) * NL;
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = lane + j * 32;
            v[j] = i < NE ? row[i] : -INFINITY;
        }
        float top = 0.0f, total = 0.0f, mine = 0.0f;
        int pick = 0;
        for (int k = 0; k < TOPK; ++k) {
            float bv = -INFINITY;
            int bi = 0x7fffffff;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int i = lane + j * 32;
                if (v[j] > bv || (v[j] == bv && i < bi)) { bv = v[j]; bi = i; }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (k == 0) top = bv;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if (lane + j * 32 == bi) v[j] = -INFINITY;
            const float ex = tf_exp(__fsub_rn(bv, top));
            total = __fadd_rn(total, ex);
            if (lane == k) { mine = ex; pick = bi; }
        }
        if (lane < TOPK) {
            PICK[static_cast<long long>(r) * SLOTS + lane] = pick;
            WTS[static_cast<long long>(r) * SLOTS + lane] = rbf(__fdiv_rn(mine, total));
        }
        if (shared && lane == 0) {
            PICK[static_cast<long long>(r) * SLOTS + TOPK] = NE;
            WTS[static_cast<long long>(r) * SLOTS + TOPK] = rbf(tf_sigmoid(rbf(row[NE])));
        }
    }
    __syncthreads();
    qmm_frag::grid_launch();
}

// Fused softmax top-k (NE<=256) + small EP plan (P<=1024, E<=256) + pre-wait 1x128 input quant + pre-wait clear_buf (1 CTA x 1024t, PDL).
// Eliminates 40 serial launches + 40 PDL drains + 40 global s.picks roundtrips + 40 quant_k128 + 40 memsets/step!
extern "C" __global__ void __launch_bounds__(1024) tf_route_topk_plan_ep_clear(
    const float* __restrict__ L, int NL, int NE, int TOPK, float* __restrict__ WTS, int SLOTS, int shared,
    int M, int first, int E, int T, int* __restrict__ members, int* __restrict__ items, int* __restrict__ counts,
    float4* __restrict__ clear_buf, int clear_f4,
    const __nv_bfloat16* __restrict__ X, uint8_t* __restrict__ Xq, float* __restrict__ Xs, int K) {
    constexpr int PLAN_THREADS = 1024;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int P = M * SLOTS;
    __shared__ int sm_picks[1024];
    __shared__ unsigned short wcnt[32][256];
    __shared__ int off[256];
    __shared__ int wsum[3][32];

    // Phase 0 (100% overlapped with routerMany BEFORE grid_wait!): quantize s.mixed 1x128 + zero s.moe_f32!
    if (X != nullptr) {
        const int SG = K >> 7;
        const int total_grps = M * SG;
        const int hw = tid >> 4, t = tid & 15;
        for (int grp = hw; grp < total_grps; grp += 64) {
            const int row = grp / SG, sg = grp - row * SG;
            quant_k128_group(X, K, Xq, Xs, row, sg, SG, t);
        }
    }
    if (clear_f4 > 0) {
        const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = tid; i < clear_f4; i += PLAN_THREADS) clear_buf[i] = z;
    }

    qmm_frag::grid_wait();

    // Phase 1: exact 1-warp-per-row tf_route_topk_256 into SMEM sm_picks + global WTS (bit-exact IEEE).
    for (int r = warp; r < M; r += 32) {
        const float* row = L + static_cast<long long>(r) * NL;
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = lane + j * 32;
            v[j] = i < NE ? row[i] : -INFINITY;
        }
        float top = 0.0f, total = 0.0f, mine = 0.0f;
        int pick = 0;
        for (int k = 0; k < TOPK; ++k) {
            float bv = -INFINITY;
            int bi = 0x7fffffff;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int i = lane + j * 32;
                if (v[j] > bv || (v[j] == bv && i < bi)) {
                    bv = v[j];
                    bi = i;
                }
            }
#pragma unroll
            for (int off_s = 16; off_s > 0; off_s >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off_s);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, off_s);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (k == 0) top = bv;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if (lane + j * 32 == bi) v[j] = -INFINITY;
            const float ex = tf_exp(__fsub_rn(bv, top));
            total = __fadd_rn(total, ex);
            if (lane == k) {
                mine = ex;
                pick = bi;
            }
        }
        if (lane < TOPK) {
            sm_picks[r * SLOTS + lane] = pick;
            WTS[static_cast<long long>(r) * SLOTS + lane] = rbf(__fdiv_rn(mine, total));
        }
        if (shared && lane == 0) {
            sm_picks[r * SLOTS + TOPK] = NE;
            WTS[static_cast<long long>(r) * SLOTS + TOPK] = rbf(tf_sigmoid(rbf(row[NE])));
        }
    }

    // Zero active wcnt rows in parallel before syncing Phase 1.
    const int nwarps = (P + 31) >> 5;
    const int clear_n = nwarps * E;
    for (int i = tid; i < clear_n; i += PLAN_THREADS) wcnt[i / E][i % E] = 0;
    __syncthreads();

    // Phase 2: exact plan_small_body directly from sm_picks (zero global picks write+read!).
    const int e = (tid < P) ? (sm_picks[tid] - first) : -1;
    const bool valid = (e >= 0 && e < E);
    const unsigned vmask = __ballot_sync(0xffffffffu, valid);
    int in_warp = 0;
    if (valid) {
        const unsigned m = __match_any_sync(vmask, e);
        in_warp = __popc(m & ((1u << lane) - 1u));
        if (in_warp == 0) wcnt[warp][e] = (unsigned short)__popc(m);
    }
    __syncthreads();

    int total_e = 0;
    if (tid < E) {
        for (int w = 0; w < nwarps; ++w) {
            const int c = (int)wcnt[w][tid];
            wcnt[w][tid] = (unsigned short)total_e;
            total_e += c;
        }
    }

    // place_items (2-level warp prefix scan across 1024 threads).
    const int c = (tid < E) ? total_e : 0;
    const int tiles = (c + T - 1) / T;
    int s0 = c, s1 = tiles, s2 = c > 0 ? 1 : 0;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int a0 = __shfl_up_sync(0xffffffffu, s0, d);
        const int a1 = __shfl_up_sync(0xffffffffu, s1, d);
        const int a2 = __shfl_up_sync(0xffffffffu, s2, d);
        if (lane >= d) { s0 += a0; s1 += a1; s2 += a2; }
    }
    if (lane == 31) {
        wsum[0][warp] = s0;
        wsum[1][warp] = s1;
        wsum[2][warp] = s2;
    }
    __syncthreads();
    if (warp == 0) {
        int b0 = wsum[0][lane], b1 = wsum[1][lane], b2 = wsum[2][lane];
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int a0 = __shfl_up_sync(0xffffffffu, b0, d);
            const int a1 = __shfl_up_sync(0xffffffffu, b1, d);
            const int a2 = __shfl_up_sync(0xffffffffu, b2, d);
            if (lane >= d) { b0 += a0; b1 += a1; b2 += a2; }
        }
        wsum[0][lane] = b0;
        wsum[1][lane] = b1;
        wsum[2][lane] = b2;
    }
    __syncthreads();
    const int w0 = warp > 0 ? wsum[0][warp - 1] : 0;
    const int w1 = warp > 0 ? wsum[1][warp - 1] : 0;
    const int o = w0 + s0 - c;
    const int ioff = w1 + s1 - tiles;
    if (tid == 0) {
        counts[0] = wsum[1][31];
        counts[1] = wsum[2][31];
    }
    if (tid < E) {
        for (int j = 0; j < tiles; ++j) {
            int* it = items + 3 * (ioff + j);
            it[0] = tid;
            it[1] = o + T * j;
            it[2] = min(T, c - T * j);
        }
        off[tid] = o;
    }
    __syncthreads();
    if (valid) members[off[e] + (int)wcnt[warp][e] + in_warp] = tid;

    // Phase 3: sync plan + quant + clear before launching dependent fp8_up_qq via PDL!
    __syncthreads();
    qmm_frag::grid_launch();
}

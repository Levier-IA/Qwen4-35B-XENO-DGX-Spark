// Flash Next's attention glue and its sparse indexer's pooling and scores: each row's own fixed-order sums.

// glue.py and attention.py's arithmetic and bf16 rounding points; the attention dots on mma tiles, K ascending.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

#include "common/fp_pairs.cuh"
#include "common/glue_math.cuh"
#include "common/qmm_frag.cuh"

using namespace tf_glue;

namespace fn_attn {

constexpr int TK = 32;   // keys an attention tile holds
constexpr int HD = 256;  // head width the attention tiles are built for
constexpr int QR = 16;   // query heads a KV head's tile holds (G <= 16, the rest zero)
constexpr int HD_FP8_BYTES = HD + 16;  // 256 E4M3 codes + 4B fp32 scale + 12B pad (16B aligned)
constexpr int HD_FP8_BF16 = HD_FP8_BYTES / 2;  // 136 bf16-sized units
constexpr int POOLED_FP8_BYTES = 128 + 16;  // 128 E4M3 codes + 4B fp32 scale + 12B pad (16B aligned, div by 4)
constexpr int POOLED_FP8_BF16 = POOLED_FP8_BYTES / 2;  // 72 bf16-sized units

__device__ __forceinline__ void block_max_abs2(float v0, float v1, float* scratch, float* out0, float* out1) {
    float x0 = fabsf(v0), x1 = fabsf(v1);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, off));
        x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, off));
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) {
        scratch[warp] = x0;
        scratch[16 + warp] = x1;
    }
    __syncthreads();
    if (warp == 0) {
        const int nw = static_cast<int>(blockDim.x >> 5);
        float m0 = lane < nw ? scratch[lane] : 0.0f;
        float m1 = lane < nw ? scratch[16 + lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, off));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, off));
        }
        if (lane == 0) {
            scratch[0] = m0;
            scratch[16] = m1;
        }
    }
    __syncthreads();
    *out0 = scratch[0];
    *out1 = scratch[16];
}

__device__ __forceinline__ float ex2_approx(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ uint2 fp8x4_to_bf16x4(uint32_t w, float sc) {
    const __nv_fp8x2_storage_t* p = reinterpret_cast<const __nv_fp8x2_storage_t*>(&w);
    const float2 a = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(p[0], __NV_E4M3)));
    const float2 b = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(p[1], __NV_E4M3)));
    const __nv_bfloat162 r0 = __floats2bfloat162_rn(__fmul_rn(a.x, sc), __fmul_rn(a.y, sc));
    const __nv_bfloat162 r1 = __floats2bfloat162_rn(__fmul_rn(b.x, sc), __fmul_rn(b.y, sc));
    return make_uint2(*reinterpret_cast<const uint32_t*>(&r0), *reinterpret_cast<const uint32_t*>(&r1));
}

// A block's fixed-order sum: each warp's butterfly, then the warps' sums in warp order.
using tf_common::block_sum_serial;

__device__ __forceinline__ float inv_rms(float ss, int n, float eps) { return tf_common::rms_scale(ss, n, eps); }

__device__ __forceinline__ float inv_rms_fast(float ss, int n, float eps) {
    const float inv_n = (n == 256) ? (1.0f / 256.0f) : (n == 128 ? (1.0f / 128.0f) : __fdividef(1.0f, static_cast<float>(n)));
    return rsqrtf(__fadd_rn(__fmul_rn(ss, inv_n), eps));
}

// Rotate-half RoPE over the first 2 * half features at `pos`: cos and sin of the fp32 angle (full range reduction).
__device__ __forceinline__ float rope(float xn, float xpn, int d, int half, int pos, const float* __restrict__ inv) {
    if (d >= 2 * half) return xn;
    const int i = d < half ? d : d - half;
    float s, c;
    sincosf(__fmul_rn(static_cast<float>(pos), inv[i]), &s, &c);
    return d < half ? __fsub_rn(__fmul_rn(xn, c), __fmul_rn(xpn, s)) : __fadd_rn(__fmul_rn(xpn, s), __fmul_rn(xn, c));
}

// Fast exact-range-reduced RoPE for FP8 paths: FP64 Cody-Waite mod 2*pi + hardware MUFU __sincosf (0 CALL, 0 STACK, <2e-7 err up to 16M!).
__device__ __forceinline__ float rope_fast(float xn, float xpn, int d, int half, int pos, const float* __restrict__ inv) {
    if (d >= 2 * half) return xn;
    const int i = d < half ? d : d - half;
    const double ang = static_cast<double>(pos) * static_cast<double>(inv[i]);
    constexpr double INV_2PI = 0.15915494309189533576888376337251;
    constexpr double TWO_PI_HI = 6.2831853071795862319959269370884;
    constexpr double TWO_PI_LO = 2.4492935982947064137133389984829e-16;
    const double q = rint(ang * INV_2PI);
    const float r = static_cast<float>(fma(q, -TWO_PI_LO, fma(q, -TWO_PI_HI, ang)));
    float s, c;
    __sincosf(r, &s, &c);
    return d < half ? __fsub_rn(__fmul_rn(xn, c), __fmul_rn(xpn, s)) : __fadd_rn(__fmul_rn(xpn, s), __fmul_rn(xn, c));
}

using qmm_frag::ldmatrix4t;

__device__ __forceinline__ int partner(int d, int half) {
    return d < half ? d + half : (d < 2 * half ? d - half : d);
}

#include "flashnext_pages.cuh"

// Deferred lane Pg & cache-pointer loaders (loaded after rope()/sincosf() so 0 bytes spill to local stack!).
__device__ __forceinline__ Pg load_lane_pg(const int* LI, int l) {
    constexpr int MAXL = 32;
    constexpr int ATT_ROWS = 256;
    const unsigned long long* p = reinterpret_cast<const unsigned long long*>(LI) - 2 * MAXL;
    return Pg{reinterpret_cast<const int*>(p[2 * l]), static_cast<long long>(p[2 * l + 1]), LI[4 * MAXL + ATT_ROWS + l]};
}
__device__ __forceinline__ __nv_bfloat16* load_lane_at(const unsigned long long* LP, int l, int k) {
    return reinterpret_cast<__nv_bfloat16*>(LP[4 * l + k]);
}

}  // namespace fn_attn

using namespace fn_attn;

__device__ __forceinline__ int media_pos(int pos, int d, int half, const int* rope3, int n, int delta) {
    if (!rope3) return pos;
    const int axis = (d < half ? d : d - half) % 3;
    return pos < n ? rope3[axis * n + pos] : pos + delta;
}

// glue._attn_prep (text positions, bf16 or fp8 cache), program (row, head): heads normed, rounded, roped, rounded, stored.
// When FUSE_POOL=true: head == NQ+NKV+NI also fuses race-free RATIO=4 QSA pooling (reads P for in-batch rows, IKC for prior-step rows), eliminating 10 launches/step!
template <bool PAGED, bool KV8 = false, bool RUNTIME_PAGED = false, bool FUSE_POOL = false, bool POOLED_FP8 = false>
__device__ __forceinline__ void fn_attn_prep_body(const __nv_bfloat16* __restrict__ P, const int* __restrict__ POS0,
                                                               const float* __restrict__ QW, const float* __restrict__ KW,
                                                               const float* __restrict__ IW, const float* __restrict__ INV,
                                                               __nv_bfloat16* __restrict__ Q, __nv_bfloat16* __restrict__ KC,
                                                               __nv_bfloat16* __restrict__ VC, __nv_bfloat16* __restrict__ IQ,
                                                               __nv_bfloat16* __restrict__ IKC, float eps, int PW, int NQ, int NKV,
                                                               int NI, int IHD, int HALF, const int* rope3, int n,
                                                               int delta, Pg pg, const unsigned long long* LP = nullptr, const int* LI = nullptr,
                                                               const float* __restrict__ IKW = nullptr, __nv_bfloat16* __restrict__ POOLED = nullptr) {
    __shared__ float scratch[32];
    __shared__ float sxn[128];
    const int r = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    qmm_frag::grid_wait();
    const int pos = POS0[0] + r;
    const long long row = static_cast<long long>(r) * PW;
    if (head >= NQ + NKV + NI) {
        int l_lane = 0;
        if constexpr (RUNTIME_PAGED) {
            l_lane = LI[4 * 32 + r];
            pg = load_lane_pg(LI, l_lane);
            IKC = load_lane_at(LP, l_lane, 2);
        }
        const bool use_pg = PAGED || (RUNTIME_PAGED && pg.pt != nullptr);
        const long long at = use_pg ? page_row(pg, pos, pg.ptok, IHD) : static_cast<long long>(pos) * IHD;
        const long long ik_off = NQ * 2 * HD + 2 * NKV * HD + NI * IHD;
        const __nv_bfloat16 my_ik = (d < IHD) ? P[row + ik_off + d] : __float2bfloat16_rn(0.0f);
        if constexpr (!FUSE_POOL) {
            qmm_frag::grid_launch();
            if (d < IHD) IKC[at + d] = my_ik;
            return;
        } else {
            if (d < IHD) IKC[at + d] = my_ik;
            if ((pos & 3) != 3) {
                qmm_frag::grid_launch();
                return;
            }
            const int r0 = RUNTIME_PAGED ? LI[3 * 32 + l_lane] : 0;
            float x = 0.0f;
            if (d < IHD) {
                float acc = 0.0f;
#pragma unroll
                for (int k = 0; k < 3; ++k) {
                    const int rk = r - (3 - k);
                    const __nv_bfloat16 v = (rk >= r0)
                        ? P[static_cast<long long>(rk) * PW + ik_off + d]
                        : IKC[at - static_cast<long long>(3 - k) * IHD + d];
                    acc = (k == 0) ? bf(v) : __fadd_rn(acc, bf(v));
                }
                acc = __fadd_rn(acc, bf(my_ik));
                x = rbf(__fmul_rn(acc, 0.25f));
                sxn[d] = x;
            }
            const float ss = block_sum_serial(d < IHD ? __fmul_rn(x, x) : 0.0f, scratch);
            const float rinv = POOLED_FP8 ? inv_rms_fast(ss, IHD, eps) : inv_rms(ss, IHD, eps);
            float rv = 0.0f;
            __nv_bfloat16 roped = __float2bfloat16_rn(0.0f);
            if (d < IHD) {
                const int p = partner(d, HALF);
                const float xn = rbf(__fmul_rn(__fmul_rn(x, rinv), IKW[d]));
                const float xpn = rbf(__fmul_rn(__fmul_rn(sxn[p], rinv), IKW[p]));
                const int p_blk = media_pos(pos - 3, d, HALF, rope3, n, delta);
                roped = __float2bfloat16_rn(POOLED_FP8 ? rope_fast(xn, xpn, d, HALF, p_blk, INV) : rope(xn, xpn, d, HALF, p_blk, INV));
                rv = bf(roped);
            }
            if constexpr (RUNTIME_PAGED) {
                pg = load_lane_pg(LI, l_lane);
                POOLED = load_lane_at(LP, l_lane, 3);
            }
            const bool use_pg_out = PAGED || (RUNTIME_PAGED && pg.pt != nullptr);
            const int b = pos >> 2;
            const int ptok_r = use_pg_out ? (pg.ptok >> 2) : 0;
            if constexpr (POOLED_FP8) {
                float am = (d < IHD) ? fabsf(rv) : 0.0f;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
                const int warp = d >> 5, lane = d & 31;
                if (lane == 0 && warp < 4) scratch[warp] = am;
                __syncthreads();
                if (warp == 0) {
                    float wm = (lane < 4) ? scratch[lane] : 0.0f;
#pragma unroll
                    for (int off = 2; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, off));
                    if (lane == 0) scratch[0] = wm;
                }
                __syncthreads();
                qmm_frag::grid_launch();
                if (d < IHD) {
                    const float kmax = scratch[0];
                    const float ksc = kmax > 0.0f ? __fmul_rn(kmax, 1.0f / 448.0f) : 0.0f;
                    const float kinv = kmax > 0.0f ? __fdividef(448.0f, kmax) : 0.0f;
                    const __nv_fp8_storage_t q_byte = __nv_cvt_float_to_fp8(__fmul_rn(rv, kinv), __NV_SATFINITE, __NV_E4M3);
                    const long long at_p = use_pg_out ? page_row(pg, b, ptok_r, POOLED_FP8_BF16) : static_cast<long long>(b) * POOLED_FP8_BF16;
                    uint8_t* dst = reinterpret_cast<uint8_t*>(POOLED + at_p);
                    dst[d] = static_cast<uint8_t>(q_byte);
                    if (d == 0) *reinterpret_cast<float*>(dst + 128) = ksc;
                }
            } else {
                qmm_frag::grid_launch();
                if (d < IHD) {
                    const long long at_p = use_pg_out ? page_row(pg, b, ptok_r, IHD) : static_cast<long long>(b) * IHD;
                    POOLED[at_p + d] = roped;
                }
            }
            return;
        }
    }
    const bool index = head >= NQ + NKV;
    const int width = index ? IHD : HD;
    const bool live = d < width;
    const long long src = row + (head < NQ ? head * 2 * HD : (head < NQ + NKV ? NQ * 2 * HD + (head - NQ) * HD : NQ * 2 * HD + 2 * NKV * HD + (head - NQ - NKV) * IHD));
    const float* w = head < NQ ? QW : (head < NQ + NKV ? KW : IW);
    const float x = live ? bf(P[src + d]) : 0.0f;
    const float ss = block_sum_serial(__fmul_rn(x, x), scratch);
    const float rinv = KV8 ? inv_rms_fast(ss, width, eps) : inv_rms(ss, width, eps);
    const float xn = live ? rbf(__fmul_rn(__fmul_rn(x, rinv), w[d])) : 0.0f;
    if (d < 2 * HALF) sxn[d] = xn;
    __syncthreads();
    if (!live) return;
    float roped = xn;
    if (d < 2 * HALF) {
        const float xpn = sxn[partner(d, HALF)];
        const int mp = media_pos(pos, d, HALF, rope3, n, delta);
        roped = KV8 ? rope_fast(xn, xpn, d, HALF, mp, INV) : rope(xn, xpn, d, HALF, mp, INV);
    }
    const __nv_bfloat16 out = __float2bfloat16_rn(roped);
    if (head < NQ) {
        qmm_frag::grid_launch();
        Q[(static_cast<long long>(r) * NQ + head) * HD + d] = out;
    } else if (!index) {
        if constexpr (KV8) {
            const float kv = __bfloat162float(out);
            const float vv = bf(P[row + NQ * 2 * HD + NKV * HD + (head - NQ) * HD + d]);
            float kmax, vmax;
            block_max_abs2(kv, vv, scratch, &kmax, &vmax);
            const float kscale = kmax > 0.0f ? __fmul_rn(kmax, 1.0f / 448.0f) : 1.0f;
            const float kinv = kmax > 0.0f ? __fdividef(448.0f, kmax) : 1.0f;
            const float vscale = vmax > 0.0f ? __fmul_rn(vmax, 1.0f / 448.0f) : 1.0f;
            const float vinv = vmax > 0.0f ? __fdividef(448.0f, vmax) : 1.0f;
            if constexpr (RUNTIME_PAGED) {
                const int l = LI[4 * 32 + r];
                pg = load_lane_pg(LI, l);
                KC = load_lane_at(LP, l, 0);
                VC = load_lane_at(LP, l, 1);
            }
            const bool use_pg = PAGED || (RUNTIME_PAGED && pg.pt != nullptr);
            const long long slot = static_cast<long long>(pos) * NKV + head - NQ;
            const long long at = use_pg ? page_row(pg, pos, pg.ptok, NKV * HD_FP8_BF16) + (head - NQ) * HD_FP8_BF16 : slot * HD_FP8_BF16;
            uint8_t* kc_u8 = reinterpret_cast<uint8_t*>(KC + at);
            uint8_t* vc_u8 = reinterpret_cast<uint8_t*>(VC + at);
            qmm_frag::grid_launch();
            kc_u8[d] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(__fmul_rn(kv, kinv), __NV_SATFINITE, __NV_E4M3));
            vc_u8[d] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(__fmul_rn(vv, vinv), __NV_SATFINITE, __NV_E4M3));
            if (d == 0) {
                *reinterpret_cast<float*>(kc_u8 + HD) = kscale;
                *reinterpret_cast<float*>(vc_u8 + HD) = vscale;
            }
        } else {
            if constexpr (RUNTIME_PAGED) {
                const int l = LI[4 * 32 + r];
                pg = load_lane_pg(LI, l);
                KC = load_lane_at(LP, l, 0);
                VC = load_lane_at(LP, l, 1);
            }
            const bool use_pg = PAGED || (RUNTIME_PAGED && pg.pt != nullptr);
            const long long slot = static_cast<long long>(pos) * NKV + head - NQ;
            const long long at = use_pg ? page_row(pg, pos, pg.ptok, NKV * HD) + (head - NQ) * HD : slot * HD;
            qmm_frag::grid_launch();
            KC[at + d] = out;
            VC[at + d] = P[row + NQ * 2 * HD + NKV * HD + (head - NQ) * HD + d];
        }
    } else {
        qmm_frag::grid_launch();
        IQ[(static_cast<long long>(r) * NI + head - NQ - NKV) * IHD + d] = out;
    }
}

extern "C" __global__ void __launch_bounds__(256) fn_attn_prep(const __nv_bfloat16* __restrict__ P, const int* __restrict__ POS0,
                                                               const float* __restrict__ QW, const float* __restrict__ KW,
                                                               const float* __restrict__ IW, const float* __restrict__ INV,
                                                               __nv_bfloat16* __restrict__ Q, __nv_bfloat16* __restrict__ KC,
                                                               __nv_bfloat16* __restrict__ VC, __nv_bfloat16* __restrict__ IQ,
                                                               __nv_bfloat16* __restrict__ IKC, float eps, int PW, int NQ, int NKV,
                                                               int NI, int IHD, int HALF) {
    fn_attn_prep_body<false>(P, POS0, QW, KW, IW, INV, Q, KC, VC, IQ, IKC, eps, PW, NQ, NKV, NI, IHD, HALF, nullptr, 0,
                             0, Pg{});
}

extern "C" __global__ void __launch_bounds__(256) fn_attn_prep_media(const __nv_bfloat16* __restrict__ P, const int* __restrict__ POS0,
                                                               const float* __restrict__ QW, const float* __restrict__ KW,
                                                               const float* __restrict__ IW, const float* __restrict__ INV,
                                                               __nv_bfloat16* __restrict__ Q, __nv_bfloat16* __restrict__ KC,
                                                               __nv_bfloat16* __restrict__ VC, __nv_bfloat16* __restrict__ IQ,
                                                               __nv_bfloat16* __restrict__ IKC, float eps, int PW, int NQ, int NKV,
                                                               int NI, int IHD, int HALF, const int* rope3, int n, int delta) {
    fn_attn_prep_body<false>(P, POS0, QW, KW, IW, INV, Q, KC, VC, IQ, IKC, eps, PW, NQ, NKV, NI, IHD, HALF, rope3, n,
                             delta, Pg{});
}

// fn_attn_prep through a stream's page table: KC, VC and IKC are its arena's slot in page 0.
extern "C" __global__ void __launch_bounds__(256)
    fn_attn_prep_paged(const __nv_bfloat16* __restrict__ P, const int* __restrict__ POS0, const float* __restrict__ QW,
                       const float* __restrict__ KW, const float* __restrict__ IW, const float* __restrict__ INV,
                       __nv_bfloat16* __restrict__ Q, __nv_bfloat16* __restrict__ KC, __nv_bfloat16* __restrict__ VC,
                       __nv_bfloat16* __restrict__ IQ, __nv_bfloat16* __restrict__ IKC, float eps, int PW, int NQ,
                       int NKV, int NI, int IHD, int HALF, Pg pg) {
    fn_attn_prep_body<true>(P, POS0, QW, KW, IW, INV, Q, KC, VC, IQ, IKC, eps, PW, NQ, NKV, NI, IHD, HALF, nullptr, 0,
                            0, pg);
}

extern "C" __global__ void __launch_bounds__(256)
    fn_attn_prep_media_paged(const __nv_bfloat16* __restrict__ P, const int* __restrict__ POS0,
                             const float* __restrict__ QW, const float* __restrict__ KW, const float* __restrict__ IW,
                             const float* __restrict__ INV, __nv_bfloat16* __restrict__ Q,
                             __nv_bfloat16* __restrict__ KC, __nv_bfloat16* __restrict__ VC,
                             __nv_bfloat16* __restrict__ IQ, __nv_bfloat16* __restrict__ IKC, float eps, int PW, int NQ,
                             int NKV, int NI, int IHD, int HALF, const int* rope3, int n, int delta, Pg pg) {
    fn_attn_prep_body<true>(P, POS0, QW, KW, IW, INV, Q, KC, VC, IQ, IKC, eps, PW, NQ, NKV, NI, IHD, HALF, rope3, n,
                            delta, pg);
}

extern "C" __global__ void __launch_bounds__(256) fn_attn_prep_fp8(const __nv_bfloat16* __restrict__ P, const int* __restrict__ POS0,
                                                                   const float* __restrict__ QW, const float* __restrict__ KW,
                                                                   const float* __restrict__ IW, const float* __restrict__ INV,
                                                                   __nv_bfloat16* __restrict__ Q, __nv_bfloat16* __restrict__ KC,
                                                                   __nv_bfloat16* __restrict__ VC, __nv_bfloat16* __restrict__ IQ,
                                                                   __nv_bfloat16* __restrict__ IKC, float eps, int PW, int NQ, int NKV,
                                                                   int NI, int IHD, int HALF) {
    fn_attn_prep_body<false, true>(P, POS0, QW, KW, IW, INV, Q, KC, VC, IQ, IKC, eps, PW, NQ, NKV, NI, IHD, HALF, nullptr, 0,
                                   0, Pg{});
}

extern "C" __global__ void __launch_bounds__(256) fn_attn_prep_media_fp8(const __nv_bfloat16* __restrict__ P, const int* __restrict__ POS0,
                                                                         const float* __restrict__ QW, const float* __restrict__ KW,
                                                                         const float* __restrict__ IW, const float* __restrict__ INV,
                                                                         __nv_bfloat16* __restrict__ Q, __nv_bfloat16* __restrict__ KC,
                                                                         __nv_bfloat16* __restrict__ VC, __nv_bfloat16* __restrict__ IQ,
                                                                         __nv_bfloat16* __restrict__ IKC, float eps, int PW, int NQ, int NKV,
                                                                         int NI, int IHD, int HALF, const int* rope3, int n, int delta) {
    fn_attn_prep_body<false, true>(P, POS0, QW, KW, IW, INV, Q, KC, VC, IQ, IKC, eps, PW, NQ, NKV, NI, IHD, HALF, rope3, n,
                                   delta, Pg{});
}

extern "C" __global__ void __launch_bounds__(256)
    fn_attn_prep_paged_fp8(const __nv_bfloat16* __restrict__ P, const int* __restrict__ POS0, const float* __restrict__ QW,
                           const float* __restrict__ KW, const float* __restrict__ IW, const float* __restrict__ INV,
                           __nv_bfloat16* __restrict__ Q, __nv_bfloat16* __restrict__ KC, __nv_bfloat16* __restrict__ VC,
                           __nv_bfloat16* __restrict__ IQ, __nv_bfloat16* __restrict__ IKC, float eps, int PW, int NQ,
                           int NKV, int NI, int IHD, int HALF, Pg pg) {
    fn_attn_prep_body<true, true>(P, POS0, QW, KW, IW, INV, Q, KC, VC, IQ, IKC, eps, PW, NQ, NKV, NI, IHD, HALF, nullptr, 0,
                                  0, pg);
}

extern "C" __global__ void __launch_bounds__(256)
    fn_attn_prep_media_paged_fp8(const __nv_bfloat16* __restrict__ P, const int* __restrict__ POS0,
                                 const float* __restrict__ QW, const float* __restrict__ KW, const float* __restrict__ IW,
                                 const float* __restrict__ INV, __nv_bfloat16* __restrict__ Q,
                                 __nv_bfloat16* __restrict__ KC, __nv_bfloat16* __restrict__ VC,
                                 __nv_bfloat16* __restrict__ IQ, __nv_bfloat16* __restrict__ IKC, float eps, int PW, int NQ,
                                 int NKV, int NI, int IHD, int HALF, const int* rope3, int n, int delta, Pg pg) {
    fn_attn_prep_body<true, true>(P, POS0, QW, KW, IW, INV, Q, KC, VC, IQ, IKC, eps, PW, NQ, NKV, NI, IHD, HALF, rope3, n,
                                  delta, pg);
}

// Fused attn_prep + race-free RATIO=4 QSA pooling (FP8 KV + FP8 POOLED): eliminates 10 launches + 10 PDL drains/step!
extern "C" __global__ void __launch_bounds__(256)
    fn_attn_prep_pool_fp8(const __nv_bfloat16* __restrict__ P, const int* __restrict__ POS0,
                          const float* __restrict__ QW, const float* __restrict__ KW,
                          const float* __restrict__ IW, const float* __restrict__ IKW,
                          const float* __restrict__ INV, __nv_bfloat16* __restrict__ Q,
                          __nv_bfloat16* __restrict__ KC, __nv_bfloat16* __restrict__ VC,
                          __nv_bfloat16* __restrict__ IQ, __nv_bfloat16* __restrict__ IKC,
                          __nv_bfloat16* __restrict__ POOLED, float eps, int PW, int NQ, int NKV,
                          int NI, int IHD, int HALF) {
    fn_attn_prep_body<false, true, false, true, true>(P, POS0, QW, KW, IW, INV, Q, KC, VC, IQ, IKC, eps, PW, NQ, NKV, NI,
                                                      IHD, HALF, nullptr, 0, 0, Pg{}, nullptr, nullptr, IKW, POOLED);
}

extern "C" __global__ void __launch_bounds__(256)
    fn_attn_prep_pool_paged_fp8(const __nv_bfloat16* __restrict__ P, const int* __restrict__ POS0,
                                const float* __restrict__ QW, const float* __restrict__ KW,
                                const float* __restrict__ IW, const float* __restrict__ IKW,
                                const float* __restrict__ INV, __nv_bfloat16* __restrict__ Q,
                                __nv_bfloat16* __restrict__ KC, __nv_bfloat16* __restrict__ VC,
                                __nv_bfloat16* __restrict__ IQ, __nv_bfloat16* __restrict__ IKC,
                                __nv_bfloat16* __restrict__ POOLED, float eps, int PW, int NQ, int NKV,
                                int NI, int IHD, int HALF, Pg pg) {
    fn_attn_prep_body<true, true, false, true, true>(P, POS0, QW, KW, IW, INV, Q, KC, VC, IQ, IKC, eps, PW, NQ, NKV, NI,
                                                     IHD, HALF, nullptr, 0, 0, pg, nullptr, nullptr, IKW, POOLED);
}

// glue._attn_gate, program (row, head) of HD threads: bf16(o / (1 + e^-gate)) and optional 32-group sums.
extern "C" __global__ void __launch_bounds__(256) fn_attn_gate(const __nv_bfloat16* __restrict__ O, const __nv_bfloat16* __restrict__ P,
                                                               __nv_bfloat16* __restrict__ OUT, float* __restrict__ XS, int PW, int NQ) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const float o = bf(O[(static_cast<long long>(r) * NQ + h) * HD + d]);
    const float g = bf(P[static_cast<long long>(r) * PW + h * 2 * HD + HD + d]);
    const float out = rbf(__fdividef(o, __fadd_rn(1.0f, __expf(-g))));
    OUT[static_cast<long long>(r) * NQ * HD + h * HD + d] = __float2bfloat16_rn(out);
    if (XS != nullptr) {
        const float sum = warp_sum(out);
        if ((d & 31) == 0) XS[static_cast<long long>(r) * (NQ * HD / 32) + h * (HD / 32) + d / 32] = sum;
    }
}

// attention._pool, a block a completed block of RATIO indexer keys: their mean, rounded, normed and roped at its start.
// When POOLED_FP8=true: quantizes finalized pooled key to 128 E4M3 codes + 4B FP32 scale + 12B pad (144 B/block = 1.78x less BW & VRAM!).
template <bool PAGED, bool RUNTIME_PAGED = false, bool POOLED_FP8 = false>
__device__ __forceinline__ void fn_qsa_pool_body(const __nv_bfloat16* __restrict__ IKC, __nv_bfloat16* __restrict__ POOLED,
                                                              const int* __restrict__ POS0, const float* __restrict__ W,
                                                              const float* __restrict__ INV, float eps, int R, int DI, int HALF,
                                                              int RATIO, const int* rope3, int n, int delta,
                                                              Pg pg, const unsigned long long* LP = nullptr, const int* LI = nullptr) {
    __shared__ float scratch[32];
    __shared__ float xs[128];
    const int p0 = POS0[0];
    const int b = (RATIO == 4 ? (p0 >> 2) : (p0 / RATIO)) + blockIdx.x, d = threadIdx.x;
    if (RATIO * b + RATIO > p0 + R) return;
    qmm_frag::grid_wait();
    // the block's keys: rows RATIO * b on, or (PAGED) the same rows of its one page (a page holds whole blocks)
    const __nv_bfloat16* keys = IKC;
    long long first = static_cast<long long>(RATIO) * b;
    {
        if constexpr (RUNTIME_PAGED) {
            const int l = blockIdx.y;
            pg = load_lane_pg(LI, l);
            keys = load_lane_at(LP, l, 2);
        }
        const bool use_pg = PAGED || (RUNTIME_PAGED && pg.pt != nullptr);
        if (use_pg) {
            keys = keys + page_row(pg, RATIO * b, pg.ptok, DI);
            first = 0;
        }
    }
    float acc = bf(keys[first * DI + d]);
    for (int k = 1; k < RATIO; ++k) acc = __fadd_rn(acc, bf(keys[(first + k) * DI + d]));
    const float x = rbf(RATIO == 4 ? __fmul_rn(acc, 0.25f) : (POOLED_FP8 ? __fdividef(acc, static_cast<float>(RATIO)) : __fdiv_rn(acc, static_cast<float>(RATIO))));
    xs[d] = x;
    const float ss = block_sum_serial(__fmul_rn(x, x), scratch);
    const float rinv = POOLED_FP8 ? inv_rms_fast(ss, DI, eps) : inv_rms(ss, DI, eps);
    const int p = partner(d, HALF);
    const float xn = rbf(__fmul_rn(__fmul_rn(x, rinv), W[d]));
    const float xpn = rbf(__fmul_rn(__fmul_rn(xs[p], rinv), W[p]));
    const int mp = media_pos(RATIO * b, d, HALF, rope3, n, delta);
    const __nv_bfloat16 roped = __float2bfloat16_rn(POOLED_FP8 ? rope_fast(xn, xpn, d, HALF, mp, INV) : rope(xn, xpn, d, HALF, mp, INV));
    if constexpr (RUNTIME_PAGED) {
        const int l = blockIdx.y;
        pg = load_lane_pg(LI, l);
        POOLED = load_lane_at(LP, l, 3);
    }
    const bool use_pg_out = PAGED || (RUNTIME_PAGED && pg.pt != nullptr);
    const int ptok_r = use_pg_out ? (RATIO == 4 ? (pg.ptok >> 2) : (pg.ptok / RATIO)) : 0;
    if constexpr (POOLED_FP8) {
        const float rv = bf(roped);
        float am = fabsf(rv);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
        const int warp = d >> 5, lane = d & 31;
        if (lane == 0) scratch[warp] = am;
        __syncthreads();
        if (warp == 0) {
            float wm = (lane < 4) ? scratch[lane] : 0.0f;
#pragma unroll
            for (int off = 2; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, off));
            if (lane == 0) scratch[0] = wm;
        }
        __syncthreads();
        const float kmax = scratch[0];
        const float ksc = kmax > 0.0f ? __fmul_rn(kmax, 1.0f / 448.0f) : 0.0f;
        const float kinv = kmax > 0.0f ? __fdividef(448.0f, kmax) : 0.0f;
        const __nv_fp8_storage_t q_byte = __nv_cvt_float_to_fp8(__fmul_rn(rv, kinv), __NV_SATFINITE, __NV_E4M3);
        const long long at = use_pg_out ? page_row(pg, b, ptok_r, POOLED_FP8_BF16) : static_cast<long long>(b) * POOLED_FP8_BF16;
        uint8_t* dst = reinterpret_cast<uint8_t*>(POOLED + at);
        qmm_frag::grid_launch();
        dst[d] = static_cast<uint8_t>(q_byte);
        if (d == 0) *reinterpret_cast<float*>(dst + 128) = ksc;
    } else {
        const long long at = use_pg_out ? page_row(pg, b, ptok_r, DI) : static_cast<long long>(b) * DI;
        qmm_frag::grid_launch();
        POOLED[at + d] = roped;
    }
}

extern "C" __global__ void __launch_bounds__(128) fn_qsa_pool(const __nv_bfloat16* __restrict__ IKC, __nv_bfloat16* __restrict__ POOLED,
                                                              const int* __restrict__ POS0, const float* __restrict__ W,
                                                              const float* __restrict__ INV, float eps, int R, int DI, int HALF,
                                                              int RATIO) {
    fn_qsa_pool_body<false, false, false>(IKC, POOLED, POS0, W, INV, eps, R, DI, HALF, RATIO, nullptr, 0, 0, Pg{});
}

extern "C" __global__ void __launch_bounds__(128) fn_qsa_pool_fp8(const __nv_bfloat16* __restrict__ IKC, __nv_bfloat16* __restrict__ POOLED,
                                                                  const int* __restrict__ POS0, const float* __restrict__ W,
                                                                  const float* __restrict__ INV, float eps, int R, int DI, int HALF,
                                                                  int RATIO) {
    fn_qsa_pool_body<false, false, true>(IKC, POOLED, POS0, W, INV, eps, R, DI, HALF, RATIO, nullptr, 0, 0, Pg{});
}

extern "C" __global__ void __launch_bounds__(128) fn_qsa_pool_media(const __nv_bfloat16* __restrict__ IKC, __nv_bfloat16* __restrict__ POOLED,
                                                              const int* __restrict__ POS0, const float* __restrict__ W,
                                                              const float* __restrict__ INV, float eps, int R, int DI, int HALF,
                                                              int RATIO, const int* rope3, int n, int delta) {
    fn_qsa_pool_body<false, false, false>(IKC, POOLED, POS0, W, INV, eps, R, DI, HALF, RATIO, rope3, n, delta, Pg{});
}

extern "C" __global__ void __launch_bounds__(128) fn_qsa_pool_media_fp8(const __nv_bfloat16* __restrict__ IKC, __nv_bfloat16* __restrict__ POOLED,
                                                                        const int* __restrict__ POS0, const float* __restrict__ W,
                                                                        const float* __restrict__ INV, float eps, int R, int DI, int HALF,
                                                                        int RATIO, const int* rope3, int n, int delta) {
    fn_qsa_pool_body<false, false, true>(IKC, POOLED, POS0, W, INV, eps, R, DI, HALF, RATIO, rope3, n, delta, Pg{});
}

// fn_qsa_pool through a stream's page table: IKC and POOLED are its arena's slot in page 0.
extern "C" __global__ void __launch_bounds__(128)
    fn_qsa_pool_paged(const __nv_bfloat16* __restrict__ IKC, __nv_bfloat16* __restrict__ POOLED,
                      const int* __restrict__ POS0, const float* __restrict__ W, const float* __restrict__ INV,
                      float eps, int R, int DI, int HALF, int RATIO, Pg pg) {
    fn_qsa_pool_body<true, false, false>(IKC, POOLED, POS0, W, INV, eps, R, DI, HALF, RATIO, nullptr, 0, 0, pg);
}

extern "C" __global__ void __launch_bounds__(128)
    fn_qsa_pool_paged_fp8(const __nv_bfloat16* __restrict__ IKC, __nv_bfloat16* __restrict__ POOLED,
                          const int* __restrict__ POS0, const float* __restrict__ W, const float* __restrict__ INV,
                          float eps, int R, int DI, int HALF, int RATIO, Pg pg) {
    fn_qsa_pool_body<true, false, true>(IKC, POOLED, POS0, W, INV, eps, R, DI, HALF, RATIO, nullptr, 0, 0, pg);
}

extern "C" __global__ void __launch_bounds__(128)
    fn_qsa_pool_media_paged(const __nv_bfloat16* __restrict__ IKC, __nv_bfloat16* __restrict__ POOLED,
                            const int* __restrict__ POS0, const float* __restrict__ W, const float* __restrict__ INV,
                            float eps, int R, int DI, int HALF, int RATIO, const int* rope3, int n, int delta,
                            Pg pg) {
    fn_qsa_pool_body<true, false, false>(IKC, POOLED, POS0, W, INV, eps, R, DI, HALF, RATIO, rope3, n, delta, pg);
}

extern "C" __global__ void __launch_bounds__(128)
    fn_qsa_pool_media_paged_fp8(const __nv_bfloat16* __restrict__ IKC, __nv_bfloat16* __restrict__ POOLED,
                                const int* __restrict__ POS0, const float* __restrict__ W, const float* __restrict__ INV,
                                float eps, int R, int DI, int HALF, int RATIO, const int* rope3, int n, int delta,
                                Pg pg) {
    fn_qsa_pool_body<true, false, true>(IKC, POOLED, POS0, W, INV, eps, R, DI, HALF, RATIO, rope3, n, delta, pg);
}

// attention._scores, program (row, 64 blocks): the heads' sum of relu(q . k) / sqrt(DI), rows past TOP (DI 128).
extern "C" __global__ void __launch_bounds__(256) fn_qsa_scores(const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ POOLED,
                                                                const int* __restrict__ POS0, float* __restrict__ SC, int NB, int HI,
                                                                int RATIO, int TOP) {
    constexpr int DI = 128;
    __shared__ float qs[8][DI];
    const int r = blockIdx.x, j = blockIdx.y;
    const int complete = (POS0[0] + r + 1) / RATIO;
    if (complete <= TOP || j * 64 >= complete) return;
    for (int e = threadIdx.x; e < HI * DI; e += blockDim.x) qs[e / DI][e % DI] = bf(IQ[static_cast<long long>(r) * HI * DI + e]);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float scale = __fsqrt_rn(static_cast<float>(DI));
    uint2 raw[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int b = j * 64 + warp * 8 + i;
        raw[i] = b < complete ? *reinterpret_cast<const uint2*>(POOLED + static_cast<long long>(b) * DI + 4 * lane) : make_uint2(0, 0);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int b = j * 64 + warp * 8 + i;
        if (b >= complete) break;
        const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&raw[i]);
        float total = 0.0f;
        for (int h = 0; h < HI; ++h) {
            float part = 0.0f;
#pragma unroll
            for (int e = 0; e < 4; ++e) part = __fmaf_rn(bf(kb[e]), qs[h][4 * lane + e], part);
            total = __fadd_rn(total, fmaxf(warp_sum(part), 0.0f));
        }
        if (lane == 0) SC[static_cast<long long>(r) * NB + b] = __fdiv_rn(total, scale);
    }
}

// A row, KV head and chunk: stage its key addresses once a tile, then retain the online softmax and partials.
// QPACK: 1 (standard), 2 (2-token dense causal for G <= 8), or 4 (4-token dense causal for TP4 G <= 4).
// FUSE_GATE: when FUSE=true, fuse sigmoid(P_GATE) directly into the BF16 output store (skips s.ao roundtrip & fn_attn_gate!).
// FUSE_GATE_Q: when FUSE=true && FUSE_GATE=true, also emit direct 1x64 kin() E4M3 into PO (uint8_t*) + OUT_S (skips 10 quant_fp8g + 168 MB/chunk!).
template <int NB, bool ONE = false, bool FUSE = false, bool PAGED = false, bool KV8 = false, int QPACK = 1, bool RUNTIME_PAGED = false, bool FUSE_GATE = false, bool FUSE_GATE_Q = false>
__device__ __forceinline__ void attn_chunks(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                                            const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0,
                                            float* __restrict__ PO, float* __restrict__ PM, float* __restrict__ PL,
                                            const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR,
                                            int H, int HK, int G, int CH, int NCH, float SCALE, int IDW, int QSA,
                                            Pg pg = {}, const __nv_bfloat16* __restrict__ P_GATE = nullptr, int PW_GATE = 0,
                                            float* __restrict__ OUT_S = nullptr, int OUT_M = 0, int OUT_ROW0 = 0) {
#if __CUDA_ARCH__ >= 890
    constexpr bool KV8_FP8_PV = KV8;  // Zero-SMEM-transpose W8A8 FP8 PV: 21,248 B dynamic SMEM (4 CTAs/SM), 2-stage cp.async K/V in prefill & decode!
#else
    constexpr bool KV8_FP8_PV = false;
#endif
    constexpr bool KV8_ASYNC = KV8 && (KV8_FP8_PV || !FUSE);
    constexpr bool PACKED = QPACK > 1;
    constexpr bool HAS_PG = PAGED || RUNTIME_PAGED;
    const bool use_pg = PAGED || (RUNTIME_PAGED && pg.pt != nullptr);
    extern __shared__ __align__(16) unsigned char smem_raw[];
    typedef __nv_bfloat16 Row[HD + 8];
    Row* qs = reinterpret_cast<Row*>(smem_raw);                  // [QR] BF16 Q in prologue (reused as q_fp8[QR][HD] = 4096 B for KV8)
    Row* tiles_kv = qs + QR;                                     // non-KV8_FP8_PV BF16 tile staging
    __nv_bfloat16 (*ps)[TK + 8] = reinterpret_cast<__nv_bfloat16 (*)[TK + 8]>(tiles_kv + ((ONE || KV8) ? TK : NB * 2 * TK));
    // KV8_FP8_PV layout (21,248 B total): [0..4095] q_fp8, [4096..20479] raw_kv[2][32][256], [20480..21247] p_fp8[16][48] (0 bank conflicts!)
    uint8_t* raw_kv = KV8_FP8_PV ? (smem_raw + QR * HD) : (KV8_ASYNC ? reinterpret_cast<uint8_t*>(ps + QR) : reinterpret_cast<uint8_t*>(tiles_kv));
    uint8_t (*p_fp8)[48] = reinterpret_cast<uint8_t (*)[48]>(smem_raw + QR * HD + 2 * TK * HD);
    __shared__ float red_m[4][QR], red_l[4][QR];
    __shared__ float kv_scale[KV8 ? 2 : 1][KV8 ? TK : 1];
    __shared__ float q_scale[KV8 ? QR : 1];
    constexpr int KB = KV8_ASYNC ? 2 : NB;
    __shared__ int key_ids[KB][TK];
    __shared__ long long key_at[HAS_PG ? KB : 1][HAS_PG ? TK : 1];
    const int bx = FUSE ? (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x)) : static_cast<int>(blockIdx.x);
    const int r = PACKED ? (QPACK * bx) : bx;
    const int n_tok = PACKED ? min(QPACK, max(0, IDW - r)) : 1;
    const int hk = blockIdx.y, c = blockIdx.z;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const bool need_h1 = PACKED || (G > 8);
    qmm_frag::grid_wait();
    const int n0 = POS0[0] + r + 1;
    int n = PACKED ? (n0 + n_tok - 1) : n0;
    bool sparse = false;
    if constexpr (!PACKED) {
        if (QSA) {
            sparse = SPR[r] != 0;
            if (sparse) n = NKR[r];
        }
    }
    if (!FUSE && c * CH >= n) return;
    int start = c * CH;
    if (!need_h1) {
        // Zero dead upper half of ps/p_fp8[8..15][0..TK-1] once so h==1 softmax/exp/rescale can be skipped every tile.
        if constexpr (KV8_FP8_PV) {
            for (int e = threadIdx.x; e < 8 * 8; e += blockDim.x)
                *reinterpret_cast<uint32_t*>(&p_fp8[8 + (e >> 3)][(e & 7) * 4]) = 0u;
        } else {
            for (int e = threadIdx.x; e < 8 * TK; e += blockDim.x) ps[8 + (e >> 5)][e & 31] = __float2bfloat16_rn(0.0f);
        }
    }
    for (int e = threadIdx.x; e < QR * HD / 8; e += blockDim.x) {
        const int i = e / (HD / 8), v = e % (HD / 8);
        if constexpr (QPACK == 2) {
            const int tok = i >> 3;
            const int gh = i & 7;
            const bool ok = (tok < n_tok) && (gh < G);
            const int rr = r + (ok ? tok : 0);
            qmm_frag::cp16z(&qs[i][8 * v], Q + (static_cast<long long>(rr) * H + hk * G + min(gh, G - 1)) * HD + 8 * v, ok);
        } else if constexpr (QPACK == 4) {
            const int tok = i >> 2;
            const int gh = i & 3;
            const bool ok = (tok < n_tok) && (gh < G);
            const int rr = r + (ok ? tok : 0);
            qmm_frag::cp16z(&qs[i][8 * v], Q + (static_cast<long long>(rr) * H + hk * G + min(gh, G - 1)) * HD + 8 * v, ok);
        } else {
            qmm_frag::cp16z(&qs[i][8 * v], Q + (static_cast<long long>(r) * H + hk * G + min(i, G - 1)) * HD + 8 * v, i < G);
        }
    }
    uint8_t* q_fp8 = reinterpret_cast<uint8_t*>(qs);
    if constexpr (KV8) {
        qmm_frag::commit();
        qmm_frag::wait<0>();
        __syncthreads();
#if __CUDA_ARCH__ >= 890
        // Quantize Q[QR][256] once in prologue to per-head E4M3 (in-place in qs, XOR-swizzled); fold LOG2E into q_scale for 1-inst ex2!
        const int qr_t = threadIdx.x >> 3, qc_t = threadIdx.x & 7;
        float am = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint4 raw = *reinterpret_cast<const uint4*>(&qs[qr_t][qc_t * 32 + k * 8]);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float2 f = __bfloat1622float2(p2[u]);
                am = fmaxf(am, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        constexpr float LOG2E = 1.4426950408889634f;
        if (qc_t == 0) q_scale[qr_t] = __fmul_rn(__fmul_rn(am, 1.0f / 448.0f), KV8_FP8_PV ? __fmul_rn(SCALE, LOG2E) : SCALE);
        const float qinv = am > 0.0f ? __fdividef(448.0f, am) : 0.0f;
        uint32_t qw[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint4 raw = *reinterpret_cast<const uint4*>(&qs[qr_t][qc_t * 32 + k * 8]);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            uint16_t e0, e1, e2, e3;
            const float2 f0 = __bfloat1622float2(p2[0]), f1 = __bfloat1622float2(p2[1]);
            const float2 f2 = __bfloat1622float2(p2[2]), f3 = __bfloat1622float2(p2[3]);
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e0) : "f"(f0.x * qinv), "f"(f0.y * qinv));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e1) : "f"(f1.x * qinv), "f"(f1.y * qinv));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e2) : "f"(f2.x * qinv), "f"(f2.y * qinv));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e3) : "f"(f3.x * qinv), "f"(f3.y * qinv));
            qw[2 * k + 0] = static_cast<uint32_t>(e0) | (static_cast<uint32_t>(e1) << 16);
            qw[2 * k + 1] = static_cast<uint32_t>(e2) | (static_cast<uint32_t>(e3) << 16);
        }
        __syncthreads();
        *reinterpret_cast<uint4*>(q_fp8 + qr_t * HD + ((qc_t * 2 + 0) ^ (qr_t & 7)) * 16) = make_uint4(qw[0], qw[1], qw[2], qw[3]);
        *reinterpret_cast<uint4*>(q_fp8 + qr_t * HD + ((qc_t * 2 + 1) ^ (qr_t & 7)) * 16) = make_uint4(qw[4], qw[5], qw[6], qw[7]);
        __syncthreads();
#endif
    }
    constexpr int KV_STEP = KV8 ? HD_FP8_BF16 : HD;
    auto load_keys = [&](int t0, int kbuf) {
        if (threadIdx.x < TK) {
            const int ki = start + t0 + threadIdx.x;
            const int key = ki < n ? (sparse ? IDS[static_cast<long long>(r) * IDW + ki] : ki) : -1;
            key_ids[kbuf][threadIdx.x] = key;
            if constexpr (HAS_PG) {
                if (use_pg) key_at[kbuf][threadIdx.x] = page_row(pg, max(key, 0), pg.ptok, static_cast<long long>(HK) * KV_STEP) + hk * KV_STEP;
            }
        }
    };
    auto issue_raw_fp8 = [&](int raw_buf, const __nv_bfloat16* src, int kbuf) {
        constexpr int CHUNKS16 = HD / 16;  // 16 x 16B = 256B codes (power of 2; scale hoisted to kv_scale)
        if constexpr (HAS_PG) {
#pragma unroll 1
            for (int e = threadIdx.x; e < TK * CHUNKS16; e += blockDim.x) {
                const int k = e >> 4, w = e & 15, key = key_ids[kbuf][k];
                const long long row_bf16 = use_pg ? key_at[kbuf][k] : (static_cast<long long>(max(key, 0)) * HK + hk) * HD_FP8_BF16;
                const uint8_t* base = reinterpret_cast<const uint8_t*>(src + row_bf16);
                qmm_frag::cp16z(raw_kv + (raw_buf * TK + k) * HD + ((w ^ (k & 7)) * 16), base + 16 * w, key >= 0);
            }
        } else {
            for (int e = threadIdx.x; e < TK * CHUNKS16; e += blockDim.x) {
                const int k = e >> 4, w = e & 15, key = key_ids[kbuf][k];
                const long long row_bf16 = (static_cast<long long>(max(key, 0)) * HK + hk) * HD_FP8_BF16;
                const uint8_t* base = reinterpret_cast<const uint8_t*>(src + row_bf16);
                qmm_frag::cp16z(raw_kv + (raw_buf * TK + k) * HD + ((w ^ (k & 7)) * 16), base + 16 * w, key >= 0);
            }
        }
        qmm_frag::commit();
        if (threadIdx.x < TK) {
            const int key = key_ids[kbuf][threadIdx.x];
            float sc = 0.0f;
            if (key >= 0) {
                const long long row_bf16 = use_pg ? key_at[kbuf][threadIdx.x] : (static_cast<long long>(key) * HK + hk) * HD_FP8_BF16;
                const uint8_t* base = reinterpret_cast<const uint8_t*>(src + row_bf16);
                sc = __ldg(reinterpret_cast<const float*>(base + HD));
            }
            kv_scale[raw_buf][threadIdx.x] = sc;
        }
    };
    auto fp8_to_bf16x2 = [](uint32_t raw) -> uint32_t {
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200 && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1302)
        uint32_t r;
        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(static_cast<uint16_t>(raw)));
        return r;
#else
        return tf_common::fp8pair(raw);
#endif
    };
    auto dequant_raw_fp8 = [&](Row* dst, int raw_buf, int kbuf) {
        for (int e = threadIdx.x; e < TK * (HD / 16); e += blockDim.x) {
            const int k = e >> 4, w = e & 15, key = key_ids[kbuf][k];
            uint4 o0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 o1 = make_uint4(0u, 0u, 0u, 0u);
            if (key >= 0) {
                const uint8_t* base = raw_kv + (raw_buf * TK + k) * HD;
                const uint4 packed = *reinterpret_cast<const uint4*>(base + ((w ^ (k & 7)) * 16));
                o0 = make_uint4(
                    fp8_to_bf16x2(packed.x),
                    fp8_to_bf16x2(packed.x >> 16),
                    fp8_to_bf16x2(packed.y),
                    fp8_to_bf16x2(packed.y >> 16));
                o1 = make_uint4(
                    fp8_to_bf16x2(packed.z),
                    fp8_to_bf16x2(packed.z >> 16),
                    fp8_to_bf16x2(packed.w),
                    fp8_to_bf16x2(packed.w >> 16));
            }
            *reinterpret_cast<uint4*>(&dst[k][16 * w]) = o0;
            *reinterpret_cast<uint4*>(&dst[k][16 * w + 8]) = o1;
        }
    };
    // a tile's key ids, then its keys and values staged as two cp.async groups (non-KV8)
    auto load = [&](int t0, int buf) {
        load_keys(t0, buf);
        __syncthreads();
        for (int pass = 0; pass < 2; ++pass) {
            const __nv_bfloat16* src = pass == 0 ? KC : VC;
            Row* dst = tiles_kv + (buf * 2 + pass) * TK;
            for (int e = threadIdx.x; e < TK * HD / 8; e += blockDim.x) {
                const int k = e / (HD / 8), v = e % (HD / 8), key = key_ids[buf][k];
                qmm_frag::cp16z(&dst[k][8 * v], src + (use_pg ? key_at[buf][k] : (static_cast<long long>(max(key, 0)) * HK + hk) * HD) + 8 * v, key >= 0);
            }
            qmm_frag::commit();
        }
    };
    // ONE: the keys (pass 0) or the values (pass 1) of the tile whose ids are in key_ids[0], into the one buffer
    auto load_one = [&](int pass) {
        const __nv_bfloat16* src = pass == 0 ? KC : VC;
        if constexpr (KV8 && !KV8_ASYNC) {
#if __CUDA_ARCH__ >= 890
            if (pass == 0) {
                issue_raw_fp8(0, KC, 0);
                return;
            }
#endif
            if (threadIdx.x < TK) {
                const int key = key_ids[0][threadIdx.x];
                float sc = 0.0f;
                if (key >= 0) {
                    const long long row_bf16 = use_pg ? key_at[0][threadIdx.x] : (static_cast<long long>(key) * HK + hk) * HD_FP8_BF16;
                    const uint8_t* base = reinterpret_cast<const uint8_t*>(src + row_bf16);
                    sc = __ldg(reinterpret_cast<const float*>(base + HD));
                }
                kv_scale[pass][threadIdx.x] = sc;
            }
            for (int e = threadIdx.x; e < TK * (HD / 16); e += blockDim.x) {
                const int k = e >> 4, w = e & 15, key = key_ids[0][k];
                uint4 o0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 o1 = make_uint4(0u, 0u, 0u, 0u);
                if (key >= 0) {
                    const long long row_bf16 = use_pg ? key_at[0][k] : (static_cast<long long>(key) * HK + hk) * HD_FP8_BF16;
                    const uint8_t* base = reinterpret_cast<const uint8_t*>(src + row_bf16);
                    const uint4 packed = __ldg(reinterpret_cast<const uint4*>(base + 16 * w));
                    o0 = make_uint4(
                        tf_common::fp8pair(packed.x),
                        tf_common::fp8pair(packed.x >> 16),
                        tf_common::fp8pair(packed.y),
                        tf_common::fp8pair(packed.y >> 16));
                    o1 = make_uint4(
                        tf_common::fp8pair(packed.z),
                        tf_common::fp8pair(packed.z >> 16),
                        tf_common::fp8pair(packed.w),
                        tf_common::fp8pair(packed.w >> 16));
                }
                *reinterpret_cast<uint4*>(&tiles_kv[k][16 * w]) = o0;
                *reinterpret_cast<uint4*>(&tiles_kv[k][16 * w + 8]) = o1;
            }
            return;
        }
        for (int e = threadIdx.x; e < TK * HD / 8; e += blockDim.x) {
            const int k = e / (HD / 8), v = e % (HD / 8), key = key_ids[0][k];
            qmm_frag::cp16z(&tiles_kv[k][8 * v], src + (use_pg ? key_at[0][k] : (static_cast<long long>(max(key, 0)) * HK + hk) * HD) + 8 * v, key >= 0);
        }
        qmm_frag::commit();
    };
    auto attn_exp = [](float x) -> float {
        if constexpr (KV8_FP8_PV) return ex2_approx(x);
        else if constexpr (KV8) return __expf(x);
        else return tf_exp(x);
    };
    // FUSE: single online FlashAttention pass directly over [0, n) using o/m/l (saves 32 regs/thread vs oo/mm/ll).
    start = FUSE ? 0 : (c * CH);
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    float o[8][4] = {};
    const int tiles = FUSE ? n : min(n - start, CH);
    if constexpr (KV8_ASYNC) {
        if (tiles > 0) {
            load_keys(0, 0);
            __syncthreads();
            issue_raw_fp8(0, KC, 0);
        }
    } else if (NB == 2) {
        load(0, 0);
    }
    for (int t0 = 0, it = 0; t0 < tiles; t0 += TK, ++it) {
        const int buf = (KV8_ASYNC || NB == 2) ? (it & 1) : 0;
        const bool ahead = (KV8_ASYNC || NB == 2) && t0 + TK < tiles;  // the next tile's loads go out before this tile's math
        if constexpr (KV8_ASYNC) {
            qmm_frag::wait<0>();
            __syncthreads();
            issue_raw_fp8(1, VC, buf);
#if __CUDA_ARCH__ < 890
            dequant_raw_fp8(tiles_kv, 0, buf);
            __syncthreads();
#endif
        } else if constexpr (ONE) {
            load_keys(t0, 0);
            __syncthreads();
            load_one(0);
#if __CUDA_ARCH__ >= 890
            qmm_frag::wait<0>();
#else
            if constexpr (!KV8) qmm_frag::wait<0>();
#endif
            __syncthreads();
        } else {
            if (NB == 1) load(t0, 0);
            if (ahead) load(t0 + TK, buf ^ 1);
            if (ahead) qmm_frag::wait<3>(); else qmm_frag::wait<1>();
            __syncthreads();
        }
        Row* kt = tiles_kv + ((ONE || KV8) ? 0 : buf * 2 * TK);
        Row* vt = (ONE || KV8) ? kt : kt + TK;
        const int* keys = key_ids[buf];
        constexpr int JT = TK / 32;  // a warp's 8-key tiles
        float s[JT][4] = {};
#if __CUDA_ARCH__ >= 890
        if constexpr (KV8) {
            // W8A8 FP8 Tensor Core QK^T directly on XOR-swizzled q_fp8 & raw_kv[0] (2x TC rate, 0 K software decode!).
#pragma unroll 4
            for (int ks = 0; ks < HD / 32; ++ks) {
                uint32_t a[4];
                const int qr = lane & 15;
                const int qw = (ks * 2 + (lane >> 4)) ^ (qr & 7);
                qmm_frag::ldmatrix4(a, q_fp8 + qr * HD + qw * 16);
#pragma unroll
                for (int jt = 0; jt < JT; ++jt) {
                    uint32_t b[2];
                    const int kr = warp * 8 * JT + jt * 8 + (lane & 7);
                    const int kw = (ks * 2 + ((lane >> 3) & 1)) ^ (kr & 7);
                    qmm_frag::ldmatrix2(b, raw_kv + kr * HD + kw * 16);
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(s[jt][0]), "+f"(s[jt][1]), "+f"(s[jt][2]), "+f"(s[jt][3])
                        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
                }
            }
        } else
#endif
        {
#pragma unroll 4
            for (int ks = 0; ks < HD / 16; ks += 2) {
                uint32_t a0[4], a1[4];
                qmm_frag::ldmatrix4(a0, &qs[lane % 16][ks * 16 + (lane / 16) * 8]);
                qmm_frag::ldmatrix4(a1, &qs[lane % 16][(ks + 1) * 16 + (lane / 16) * 8]);
#pragma unroll
                for (int jt = 0; jt < JT; ++jt) {
                    uint32_t b[4];  // two k16 steps of the tile's 8 keys
                    qmm_frag::ldmatrix4(b, &kt[warp * 8 * JT + jt * 8 + lane % 8][ks * 16 + (lane / 8) * 8]);
                    qmm_frag::mma(s[jt], a0, b[0], b[1]);
                    qmm_frag::mma(s[jt], a1, b[2], b[3]);
                }
            }
        }
        if constexpr (ONE && !KV8_ASYNC) {                // every warp has read the keys: the values take their place
            __syncthreads();
            load_one(1);
        }
        float tile_m[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int jt = 0; jt < JT; ++jt)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                if ((e >> 1) == 1 && !need_h1) continue;
                const int kidx = warp * 8 * JT + jt * 8 + 2 * t + (e & 1);
                const int kid = keys[kidx];
                const int qrow = g + 8 * (e >> 1);
                const bool valid = (QPACK == 2) ? (kid >= 0 && kid < n0 + (qrow >> 3))
                                 : (QPACK == 4) ? (kid >= 0 && kid < n0 + (qrow >> 2))
                                                : (kid >= 0 && qrow < G);
#if __CUDA_ARCH__ >= 890
                const float ksc = KV8 ? __fmul_rn(q_scale[qrow], kv_scale[0][kidx]) : SCALE;
#else
                const float ksc = KV8 ? __fmul_rn(SCALE, kv_scale[0][kidx]) : SCALE;
#endif
                s[jt][e] = valid ? __fmul_rn(s[jt][e], ksc) : -INFINITY;
                tile_m[e >> 1] = fmaxf(tile_m[e >> 1], s[jt][e]);
            }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (h == 1 && !need_h1) continue;
            tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 1));
            tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 2));
            if (t == 0) red_m[warp][g + 8 * h] = tile_m[h];
        }
        __syncthreads();
        float next_m[2], alpha[2], rows[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (h == 1 && !need_h1) {
                next_m[1] = -INFINITY;
                alpha[1] = 1.0f;
                rows[1] = 0.0f;
                continue;
            }
            const int row = g + 8 * h;
            const float tm = fmaxf(fmaxf(red_m[0][row], red_m[1][row]), fmaxf(red_m[2][row], red_m[3][row]));
            const bool active = tm != -INFINITY;
            next_m[h] = active ? fmaxf(m[h], tm) : m[h];
            alpha[h] = active ? (m[h] == -INFINITY ? 0.0f : attn_exp(__fsub_rn(m[h], next_m[h]))) : 1.0f;
            rows[h] = 0.0f;
        }
        if constexpr (KV8_FP8_PV) {
            // Zero-SMEM-transpose W8A8 FP8 PV: per-row p_max (reuses red_m) -> E4M3 p_fp8[16][48] -> ldmatrix4t + byte_perm -> 2x TC mma!
            float pv_w[4] = {};
            float pmax[2] = {0.0f, 0.0f};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int h = e >> 1;
                if (h == 1 && !need_h1) continue;
                const int kidx = warp * 8 + 2 * t + (e & 1);
                const float p = s[0][e] == -INFINITY ? 0.0f : ex2_approx(__fsub_rn(s[0][e], next_m[h]));
                rows[h] = __fadd_rn(rows[h], p);
                const float w = __fmul_rn(p, kv_scale[1][kidx]);
                pv_w[e] = w;
                pmax[h] = fmaxf(pmax[h], w);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                if (h == 1 && !need_h1) continue;
                rows[h] = __fadd_rn(rows[h], __shfl_xor_sync(0xffffffffu, rows[h], 1));
                rows[h] = __fadd_rn(rows[h], __shfl_xor_sync(0xffffffffu, rows[h], 2));
                pmax[h] = fmaxf(pmax[h], __shfl_xor_sync(0xffffffffu, pmax[h], 1));
                pmax[h] = fmaxf(pmax[h], __shfl_xor_sync(0xffffffffu, pmax[h], 2));
                if (t == 0) {
                    red_l[warp][g + 8 * h] = rows[h];
                    red_m[warp][g + 8 * h] = pmax[h];
                }
            }
            if (ahead) load_keys(t0 + TK, buf ^ 1);
            qmm_frag::wait<0>();
            __syncthreads();
            if (ahead) issue_raw_fp8(0, KC, buf ^ 1);
            float p_sc[2] = {0.0f, 0.0f};
            const int k0 = warp * 8 + 2 * t;
            const int k_slot0 = (k0 & 0x10) | ((k0 & 0x06) << 1) | ((k0 & 0x08) >> 2);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                if (h == 1 && !need_h1) continue;
                const int row = g + 8 * h;
                const float sum = __fadd_rn(__fadd_rn(__fadd_rn(red_l[0][row], red_l[1][row]), red_l[2][row]), red_l[3][row]);
                l[h] = __fmaf_rn(l[h], alpha[h], sum);
                m[h] = next_m[h];
                const float pm = fmaxf(fmaxf(red_m[0][row], red_m[1][row]), fmaxf(red_m[2][row], red_m[3][row]));
                p_sc[h] = __fmul_rn(pm, 1.0f / 448.0f);
                const float pinv = pm > 0.0f ? __fdividef(448.0f, pm) : 0.0f;
                uint16_t ep;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n"
                    : "=h"(ep)
                    : "f"(__fmul_rn(pv_w[2 * h], pinv)), "f"(__fmul_rn(pv_w[2 * h + 1], pinv)));
                *reinterpret_cast<uint16_t*>(&p_fp8[row][k_slot0]) = ep;
            }
            __syncthreads();
            uint32_t a[4];
            qmm_frag::ldmatrix4(a, &p_fp8[lane & 15][(lane >> 4) * 16]);
#pragma unroll
            for (int qp = 0; qp < 4; ++qp) {
                uint32_t vr[4];
                const int w = warp * 4 + qp;
                ldmatrix4t(vr, raw_kv + TK * HD + lane * HD + ((w ^ (lane & 7)) * 16));
                const uint32_t be0 = __byte_perm(vr[0], vr[1], 0x6420);
                const uint32_t be1 = __byte_perm(vr[2], vr[3], 0x6420);
                const uint32_t bo0 = __byte_perm(vr[0], vr[1], 0x7531);
                const uint32_t bo1 = __byte_perm(vr[2], vr[3], 0x7531);
                float pe[4] = {}, po[4] = {};
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(pe[0]), "+f"(pe[1]), "+f"(pe[2]), "+f"(pe[3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(be0), "r"(be1));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(po[0]), "+f"(po[1]), "+f"(po[2]), "+f"(po[3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(bo0), "r"(bo1));
                o[2 * qp][0] = __fmaf_rn(pe[0], p_sc[0], __fmul_rn(o[2 * qp][0], alpha[0]));
                o[2 * qp][1] = __fmaf_rn(pe[1], p_sc[0], __fmul_rn(o[2 * qp][1], alpha[0]));
                o[2 * qp + 1][0] = __fmaf_rn(po[0], p_sc[0], __fmul_rn(o[2 * qp + 1][0], alpha[0]));
                o[2 * qp + 1][1] = __fmaf_rn(po[1], p_sc[0], __fmul_rn(o[2 * qp + 1][1], alpha[0]));
                if (need_h1) {
                    o[2 * qp][2] = __fmaf_rn(pe[2], p_sc[1], __fmul_rn(o[2 * qp][2], alpha[1]));
                    o[2 * qp][3] = __fmaf_rn(pe[3], p_sc[1], __fmul_rn(o[2 * qp][3], alpha[1]));
                    o[2 * qp + 1][2] = __fmaf_rn(po[2], p_sc[1], __fmul_rn(o[2 * qp + 1][2], alpha[1]));
                    o[2 * qp + 1][3] = __fmaf_rn(po[3], p_sc[1], __fmul_rn(o[2 * qp + 1][3], alpha[1]));
                }
            }
        } else {
#pragma unroll
        for (int jt = 0; jt < JT; ++jt)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int h = e >> 1;
                if (h == 1 && !need_h1) continue;
                if constexpr (!KV8) {
                    const float p = s[jt][e] == -INFINITY ? 0.0f : tf_exp(__fsub_rn(s[jt][e], next_m[h]));
                    rows[h] = __fadd_rn(rows[h], p);
                    ps[g + 8 * h][warp * 8 * JT + jt * 8 + 2 * t + (e & 1)] = __float2bfloat16_rn(p);
                } else {
                    const int kidx = warp * 8 * JT + jt * 8 + 2 * t + (e & 1);
                    const float p = s[jt][e] == -INFINITY ? 0.0f : __expf(__fsub_rn(s[jt][e], next_m[h]));
                    rows[h] = __fadd_rn(rows[h], p);
                    ps[g + 8 * h][kidx] = __float2bfloat16_rn(__fmul_rn(p, kv_scale[1][kidx]));
                }
            }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (h == 1 && !need_h1) continue;
            rows[h] = __fadd_rn(rows[h], __shfl_xor_sync(0xffffffffu, rows[h], 1));
            rows[h] = __fadd_rn(rows[h], __shfl_xor_sync(0xffffffffu, rows[h], 2));
            if (t == 0) red_l[warp][g + 8 * h] = rows[h];
        }
        if constexpr (KV8_ASYNC) {
            if (ahead) load_keys(t0 + TK, buf ^ 1);
            qmm_frag::wait<0>();
            __syncthreads();
            if (ahead) issue_raw_fp8(0, KC, buf ^ 1);
            dequant_raw_fp8(tiles_kv, 1, buf);
            __syncthreads();
        } else {
            if constexpr (ONE) {
                if constexpr (!KV8) qmm_frag::wait<0>();
            } else if (ahead) qmm_frag::wait<2>(); else qmm_frag::wait<0>();
            __syncthreads();
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (h == 1 && !need_h1) continue;
            const int row = g + 8 * h;
            const float sum = __fadd_rn(__fadd_rn(__fadd_rn(red_l[0][row], red_l[1][row]), red_l[2][row]), red_l[3][row]);
            l[h] = __fmaf_rn(l[h], alpha[h], sum);
            m[h] = next_m[h];
        }
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            o[q][0] = __fmul_rn(o[q][0], alpha[0]);
            o[q][1] = __fmul_rn(o[q][1], alpha[0]);
            if (need_h1) {
                o[q][2] = __fmul_rn(o[q][2], alpha[1]);
                o[q][3] = __fmul_rn(o[q][3], alpha[1]);
            }
        }
        for (int ks = 0; ks < TK / 16; ++ks) {
            uint32_t a[4];
            qmm_frag::ldmatrix4(a, &ps[lane % 16][ks * 16 + (lane / 16) * 8]);
#pragma unroll
            for (int q = 0; q < 8; q += 2) {
                uint32_t b[4];  // two 8-column tiles of the values, transposed into the B layout
                ldmatrix4t(b, &vt[ks * 16 + lane % 16][warp * 64 + q * 8 + (lane / 16) * 8]);
                qmm_frag::mma(o[q], a, b[0], b[1]);
                qmm_frag::mma(o[q + 1], a, b[2], b[3]);
            }
        }
        __syncthreads();
        }
    }
    qmm_frag::grid_launch();
    if constexpr (FUSE) {                                  // o / l (+ optional fused attn_gate + direct 1x64 kin() E4M3 quant)
        __nv_bfloat16* OUT = reinterpret_cast<__nv_bfloat16*>(PO);
        uint8_t* OUT_Q = reinterpret_cast<uint8_t*>(PO);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (h == 1 && !need_h1) continue;
            const float inv_l = __fdividef(1.0f, l[h]);
            int tok_r = 0, head_idx = 0;
            bool row_valid = false;
            if constexpr (QPACK == 2) {
                row_valid = (h < n_tok) && (g < G);
                tok_r = r + h;
                head_idx = hk * G + g;
            } else if constexpr (QPACK == 4) {
                const int qrow = g + 8 * h;
                const int tok = qrow >> 2;
                const int gh = qrow & 3;
                row_valid = (tok < n_tok) && (gh < G);
                tok_r = r + tok;
                head_idx = hk * G + gh;
            } else {
                const int i = g + 8 * h;
                row_valid = (i < G);
                tok_r = r;
                head_idx = hk * G + i;
            }
            if constexpr (FUSE_GATE_Q && KV8_FP8_PV) {
#if __CUDA_ARCH__ >= 890
                // Convergent 4-lane (t=0..3) 1x64 kin() E4M3 quantization: each warp owns 64 contiguous cols = 1 exact GS=64 group!
                const long long row = (static_cast<long long>(tok_r) * H + head_idx) * HD;
                const long long prow = static_cast<long long>(tok_r) * PW_GATE + head_idx * 2 * HD + HD;
                float am = 0.0f;
#pragma unroll
                for (int qp = 0; qp < 4; ++qp) {
                    const int d0 = warp * 64 + qp * 16 + 4 * t;
                    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                    if (row_valid) {
                        v0 = __fmul_rn(o[2 * qp][2 * h], inv_l);
                        v1 = __fmul_rn(o[2 * qp + 1][2 * h], inv_l);
                        v2 = __fmul_rn(o[2 * qp][2 * h + 1], inv_l);
                        v3 = __fmul_rn(o[2 * qp + 1][2 * h + 1], inv_l);
                        const uint2 g4 = *reinterpret_cast<const uint2*>(&P_GATE[prow + d0]);
                        const float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g4.x));
                        const float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g4.y));
                        v0 = rbf(__fdividef(rbf(v0), __fadd_rn(1.0f, __expf(-g01.x))));
                        v1 = rbf(__fdividef(rbf(v1), __fadd_rn(1.0f, __expf(-g01.y))));
                        v2 = rbf(__fdividef(rbf(v2), __fadd_rn(1.0f, __expf(-g23.x))));
                        v3 = rbf(__fdividef(rbf(v3), __fadd_rn(1.0f, __expf(-g23.y))));
                    }
                    o[2 * qp][2 * h] = v0; o[2 * qp + 1][2 * h] = v1;
                    o[2 * qp][2 * h + 1] = v2; o[2 * qp + 1][2 * h + 1] = v3;
                    am = fmaxf(am, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
                }
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                const float inv_q = am > 0.0f ? __fdividef(448.0f, am) : 0.0f;
                const int base_lane = lane & ~3;
#pragma unroll
                for (int qp = 0; qp < 4; ++qp) {
                    uint16_t e01, e23;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e01) : "f"(__fmul_rn(o[2 * qp][2 * h], inv_q)), "f"(__fmul_rn(o[2 * qp + 1][2 * h], inv_q)));
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e23) : "f"(__fmul_rn(o[2 * qp][2 * h + 1], inv_q)), "f"(__fmul_rn(o[2 * qp + 1][2 * h + 1], inv_q)));
                    const uint32_t qv = static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16);
                    const uint32_t q_lo = __shfl_sync(0xffffffffu, qv, base_lane + (t >> 1));
                    const uint32_t q_hi = __shfl_sync(0xffffffffu, qv, base_lane + (t >> 1) + 2);
                    const uint32_t packed = ((t & 1) == 0)
                        ? ((q_lo & 0xFFFFu) | ((q_hi & 0xFFFFu) << 16))
                        : ((q_lo >> 16) | (q_hi & 0xFFFF0000u));
                    if (row_valid) {
                        *reinterpret_cast<uint32_t*>(OUT_Q + row + warp * 64 + qp * 16 + t * 4) = packed;
                    }
                }
                if (row_valid && t == 0) {
                    OUT_S[static_cast<long long>(head_idx * 4 + warp) * OUT_M + (OUT_ROW0 + tok_r)] = __fmul_rn(am, 1.0f / 448.0f);
                }
#endif
            } else {
                if (!row_valid) continue;
                const long long row = (static_cast<long long>(tok_r) * H + head_idx) * HD;
                const long long prow = static_cast<long long>(tok_r) * PW_GATE + head_idx * 2 * HD + HD;
                if constexpr (KV8_FP8_PV) {
#pragma unroll
                    for (int qp = 0; qp < 4; ++qp) {
                        const int d0 = warp * 64 + qp * 16 + 4 * t;
                        float v0 = __fmul_rn(o[2 * qp][2 * h], inv_l);
                        float v1 = __fmul_rn(o[2 * qp + 1][2 * h], inv_l);
                        float v2 = __fmul_rn(o[2 * qp][2 * h + 1], inv_l);
                        float v3 = __fmul_rn(o[2 * qp + 1][2 * h + 1], inv_l);
                        if constexpr (FUSE_GATE) {
                            const uint2 g4 = *reinterpret_cast<const uint2*>(&P_GATE[prow + d0]);
                            const float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g4.x));
                            const float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g4.y));
                            v0 = __fdividef(rbf(v0), __fadd_rn(1.0f, __expf(-g01.x)));
                            v1 = __fdividef(rbf(v1), __fadd_rn(1.0f, __expf(-g01.y)));
                            v2 = __fdividef(rbf(v2), __fadd_rn(1.0f, __expf(-g23.x)));
                            v3 = __fdividef(rbf(v3), __fadd_rn(1.0f, __expf(-g23.y)));
                        }
                        const __nv_bfloat162 b01 = __floats2bfloat162_rn(v0, v1);
                        const __nv_bfloat162 b23 = __floats2bfloat162_rn(v2, v3);
                        *reinterpret_cast<uint2*>(&OUT[row + d0]) =
                            make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
                    }
                } else {
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        const int d0 = warp * 64 + q * 8 + 2 * t;
                        float v0 = __fmul_rn(o[q][2 * h], inv_l);
                        float v1 = __fmul_rn(o[q][2 * h + 1], inv_l);
                        if constexpr (FUSE_GATE) {
                            const float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&P_GATE[prow + d0]));
                            v0 = __fdividef(rbf(v0), __fadd_rn(1.0f, __expf(-g01.x)));
                            v1 = __fdividef(rbf(v1), __fadd_rn(1.0f, __expf(-g01.y)));
                        }
                        *reinterpret_cast<__nv_bfloat162*>(&OUT[row + d0]) = __floats2bfloat162_rn(v0, v1);
                    }
                }
            }
        }
    } else {
        constexpr float LN2 = 0.6931471805599453f;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int i = g + 8 * h;
            if (i >= G) continue;
            const long long base = (static_cast<long long>(r) * NCH + c) * H + hk * G + i;
            if constexpr (KV8_FP8_PV) {
#pragma unroll
                for (int qp = 0; qp < 4; ++qp) {
                    *reinterpret_cast<float4*>(PO + base * HD + warp * 64 + qp * 16 + 4 * t) =
                        make_float4(o[2 * qp][2 * h], o[2 * qp + 1][2 * h], o[2 * qp][2 * h + 1], o[2 * qp + 1][2 * h + 1]);
                }
            } else {
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    float2 v = make_float2(o[q][2 * h], o[q][2 * h + 1]);
                    *reinterpret_cast<float2*>(PO + base * HD + warp * 64 + q * 8 + 2 * t) = v;
                }
            }
            if (warp == 0 && t == 0) {
                PM[base] = KV8_FP8_PV ? __fmul_rn(m[h], LN2) : m[h];
                PL[base] = l[h];
            }
        }
    }
}

// attn_chunks one tile at a time (prompt chunks: two blocks a multiprocessor).
extern "C" __global__ void __launch_bounds__(128) fn_attn_chunks(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                                                                 const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0,
                                                                 float* __restrict__ PO, float* __restrict__ PM, float* __restrict__ PL,
                                                                 const int* __restrict__ IDS, const int* __restrict__ NKR,
                                                                 const int* __restrict__ SPR, int H, int HK, int G, int CH, int NCH,
                                                                 float SCALE, int IDW, int QSA) {
    attn_chunks<1>(Q, KC, VC, POS0, PO, PM, PL, IDS, NKR, SPR, H, HK, G, CH, NCH, SCALE, IDW, QSA);
}

// attn_chunks on one buffer, a row's chunks merged in place (prompt rows): OUT bf16 in PO's place, no partials.
extern "C" __global__ void __launch_bounds__(128) fn_attn_fused(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                                                                const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0,
                                                                float* __restrict__ OUT, const int* __restrict__ IDS, const int* __restrict__ NKR,
                                                                const int* __restrict__ SPR, int H, int HK, int G, int CH,
                                                                float SCALE, int IDW, int QSA) {
    attn_chunks<1, true, true>(Q, KC, VC, POS0, OUT, nullptr, nullptr, IDS, NKR, SPR, H, HK, G, CH, 1, SCALE, IDW, QSA);
}

// attn_chunks with one buffer, keys then values (17 to 256 rows: prompt chunks and wide decode rounds), the same sums.
extern "C" __global__ void __launch_bounds__(128) fn_attn_chunks_one(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                                                                     const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0,
                                                                     float* __restrict__ PO, float* __restrict__ PM, float* __restrict__ PL,
                                                                     const int* __restrict__ IDS, const int* __restrict__ NKR,
                                                                     const int* __restrict__ SPR, int H, int HK, int G, int CH, int NCH,
                                                                     float SCALE, int IDW, int QSA) {
    attn_chunks<1, true>(Q, KC, VC, POS0, PO, PM, PL, IDS, NKR, SPR, H, HK, G, CH, NCH, SCALE, IDW, QSA);
}

// attn_chunks with the next tile's loads in flight (a decode round's few rows): the same sums.
extern "C" __global__ void __launch_bounds__(128) fn_attn_chunks_ahead(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                                                                       const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0,
                                                                       float* __restrict__ PO, float* __restrict__ PM, float* __restrict__ PL,
                                                                       const int* __restrict__ IDS, const int* __restrict__ NKR,
                                                                       const int* __restrict__ SPR, int H, int HK, int G, int CH, int NCH,
                                                                       float SCALE, int IDW, int QSA) {
    attn_chunks<2>(Q, KC, VC, POS0, PO, PM, PL, IDS, NKR, SPR, H, HK, G, CH, NCH, SCALE, IDW, QSA);
}

// fn_attn_fused, fn_attn_chunks_one and fn_attn_chunks_ahead through a stream's page table: the same sums.
extern "C" __global__ void __launch_bounds__(128)
    fn_attn_fused_paged(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                        const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0, float* __restrict__ OUT,
                        const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR, int H,
                        int HK, int G, int CH, float SCALE, int IDW, int QSA, Pg pg) {
    attn_chunks<1, true, true, true>(Q, KC, VC, POS0, OUT, nullptr, nullptr, IDS, NKR, SPR, H, HK, G, CH, 1, SCALE, IDW,
                                     QSA, pg);
}

extern "C" __global__ void __launch_bounds__(128)
    fn_attn_chunks_one_paged(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                             const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0, float* __restrict__ PO,
                             float* __restrict__ PM, float* __restrict__ PL, const int* __restrict__ IDS,
                             const int* __restrict__ NKR, const int* __restrict__ SPR, int H, int HK, int G, int CH,
                             int NCH, float SCALE, int IDW, int QSA, Pg pg) {
    attn_chunks<1, true, false, true>(Q, KC, VC, POS0, PO, PM, PL, IDS, NKR, SPR, H, HK, G, CH, NCH, SCALE, IDW, QSA,
                                      pg);
}

extern "C" __global__ void __launch_bounds__(128)
    fn_attn_chunks_ahead_paged(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                               const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0,
                               float* __restrict__ PO, float* __restrict__ PM, float* __restrict__ PL,
                               const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR,
                               int H, int HK, int G, int CH, int NCH, float SCALE, int IDW, int QSA, Pg pg) {
    attn_chunks<2, false, false, true>(Q, KC, VC, POS0, PO, PM, PL, IDS, NKR, SPR, H, HK, G, CH, NCH, SCALE, IDW, QSA,
                                       pg);
}

extern "C" __global__ void __launch_bounds__(128) fn_attn_chunks_fp8(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                                                                     const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0,
                                                                     float* __restrict__ PO, float* __restrict__ PM, float* __restrict__ PL,
                                                                     const int* __restrict__ IDS, const int* __restrict__ NKR,
                                                                     const int* __restrict__ SPR, int H, int HK, int G, int CH, int NCH,
                                                                     float SCALE, int IDW, int QSA) {
    attn_chunks<1, false, false, false, true>(Q, KC, VC, POS0, PO, PM, PL, IDS, NKR, SPR, H, HK, G, CH, NCH, SCALE, IDW, QSA);
}

extern "C" __global__ void __launch_bounds__(128, 4) fn_attn_fused_fp8(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                                                                    const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0,
                                                                    float* __restrict__ OUT, const int* __restrict__ IDS, const int* __restrict__ NKR,
                                                                    const int* __restrict__ SPR, int H, int HK, int G, int CH,
                                                                    float SCALE, int IDW, int QSA) {
    attn_chunks<1, true, true, false, true>(Q, KC, VC, POS0, OUT, nullptr, nullptr, IDS, NKR, SPR, H, HK, G, CH, 1, SCALE, IDW, QSA);
}

// 2-token packed dense causal fused attention for G <= 8 (eliminates 50% dead zero MMA rows & halves KV reads).
extern "C" __global__ void __launch_bounds__(128) fn_attn_fused2_fp8(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                                                                     const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0,
                                                                     float* __restrict__ OUT, const int* __restrict__ IDS, const int* __restrict__ NKR,
                                                                     const int* __restrict__ SPR, int H, int HK, int G, int CH,
                                                                     float SCALE, int ROWS, int QSA) {
    attn_chunks<1, true, true, false, true, 2>(Q, KC, VC, POS0, OUT, nullptr, nullptr, IDS, NKR, SPR, H, HK, G, CH, 1, SCALE, ROWS, QSA);
}

extern "C" __global__ void __launch_bounds__(128, 3) fn_attn_fused2(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                                                                 const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0,
                                                                 float* __restrict__ OUT, const int* __restrict__ IDS, const int* __restrict__ NKR,
                                                                 const int* __restrict__ SPR, int H, int HK, int G, int CH,
                                                                 float SCALE, int ROWS, int QSA) {
    attn_chunks<1, true, true, false, false, 2>(Q, KC, VC, POS0, OUT, nullptr, nullptr, IDS, NKR, SPR, H, HK, G, CH, 1, SCALE, ROWS, QSA);
}

// 4-token packed dense causal fused attention for TP4 G <= 4 (100% QR=16 MMA utilization & 4x fewer KV reads).
extern "C" __global__ void __launch_bounds__(128) fn_attn_fused4_fp8(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                                                                     const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0,
                                                                     float* __restrict__ OUT, const int* __restrict__ IDS, const int* __restrict__ NKR,
                                                                     const int* __restrict__ SPR, int H, int HK, int G, int CH,
                                                                     float SCALE, int ROWS, int QSA) {
    attn_chunks<1, true, true, false, true, 4>(Q, KC, VC, POS0, OUT, nullptr, nullptr, IDS, NKR, SPR, H, HK, G, CH, 1, SCALE, ROWS, QSA);
}

extern "C" __global__ void __launch_bounds__(128) fn_attn_fused4(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                                                                 const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0,
                                                                 float* __restrict__ OUT, const int* __restrict__ IDS, const int* __restrict__ NKR,
                                                                 const int* __restrict__ SPR, int H, int HK, int G, int CH,
                                                                 float SCALE, int ROWS, int QSA) {
    attn_chunks<1, true, true, false, false, 4>(Q, KC, VC, POS0, OUT, nullptr, nullptr, IDS, NKR, SPR, H, HK, G, CH, 1, SCALE, ROWS, QSA);
}

extern "C" __global__ void __launch_bounds__(128) fn_attn_chunks_one_fp8(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                                                                         const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0,
                                                                         float* __restrict__ PO, float* __restrict__ PM, float* __restrict__ PL,
                                                                         const int* __restrict__ IDS, const int* __restrict__ NKR,
                                                                         const int* __restrict__ SPR, int H, int HK, int G, int CH, int NCH,
                                                                         float SCALE, int IDW, int QSA) {
    attn_chunks<1, true, false, false, true>(Q, KC, VC, POS0, PO, PM, PL, IDS, NKR, SPR, H, HK, G, CH, NCH, SCALE, IDW, QSA);
}

extern "C" __global__ void __launch_bounds__(128) fn_attn_chunks_ahead_fp8(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                                                                           const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0,
                                                                           float* __restrict__ PO, float* __restrict__ PM, float* __restrict__ PL,
                                                                           const int* __restrict__ IDS, const int* __restrict__ NKR,
                                                                           const int* __restrict__ SPR, int H, int HK, int G, int CH, int NCH,
                                                                           float SCALE, int IDW, int QSA) {
    attn_chunks<1, false, false, false, true>(Q, KC, VC, POS0, PO, PM, PL, IDS, NKR, SPR, H, HK, G, CH, NCH, SCALE, IDW, QSA);
}

extern "C" __global__ void __launch_bounds__(128, 4)
    fn_attn_fused_paged_fp8(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                            const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0, float* __restrict__ OUT,
                            const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR, int H,
                            int HK, int G, int CH, float SCALE, int IDW, int QSA, Pg pg) {
    attn_chunks<1, true, true, true, true>(Q, KC, VC, POS0, OUT, nullptr, nullptr, IDS, NKR, SPR, H, HK, G, CH, 1, SCALE, IDW,
                                           QSA, pg);
}

extern "C" __global__ void __launch_bounds__(128)
    fn_attn_fused2_paged_fp8(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                             const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0, float* __restrict__ OUT,
                             const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR, int H,
                             int HK, int G, int CH, float SCALE, int ROWS, int QSA, Pg pg) {
    attn_chunks<1, true, true, true, true, 2>(Q, KC, VC, POS0, OUT, nullptr, nullptr, IDS, NKR, SPR, H, HK, G, CH, 1, SCALE, ROWS,
                                              QSA, pg);
}

extern "C" __global__ void __launch_bounds__(128)
    fn_attn_fused2_paged(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                         const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0, float* __restrict__ OUT,
                         const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR, int H,
                         int HK, int G, int CH, float SCALE, int ROWS, int QSA, Pg pg) {
    attn_chunks<1, true, true, true, false, 2>(Q, KC, VC, POS0, OUT, nullptr, nullptr, IDS, NKR, SPR, H, HK, G, CH, 1, SCALE, ROWS,
                                               QSA, pg);
}

extern "C" __global__ void __launch_bounds__(128)
    fn_attn_fused4_paged_fp8(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                             const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0, float* __restrict__ OUT,
                             const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR, int H,
                             int HK, int G, int CH, float SCALE, int ROWS, int QSA, Pg pg) {
    attn_chunks<1, true, true, true, true, 4>(Q, KC, VC, POS0, OUT, nullptr, nullptr, IDS, NKR, SPR, H, HK, G, CH, 1, SCALE, ROWS,
                                              QSA, pg);
}

extern "C" __global__ void __launch_bounds__(128)
    fn_attn_fused4_paged(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                         const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0, float* __restrict__ OUT,
                         const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR, int H,
                         int HK, int G, int CH, float SCALE, int ROWS, int QSA, Pg pg) {
    attn_chunks<1, true, true, true, false, 4>(Q, KC, VC, POS0, OUT, nullptr, nullptr, IDS, NKR, SPR, H, HK, G, CH, 1, SCALE, ROWS,
                                               QSA, pg);
}

extern "C" __global__ void __launch_bounds__(128)
    fn_attn_chunks_one_paged_fp8(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                                 const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0, float* __restrict__ PO,
                                 float* __restrict__ PM, float* __restrict__ PL, const int* __restrict__ IDS,
                                 const int* __restrict__ NKR, const int* __restrict__ SPR, int H, int HK, int G, int CH,
                                 int NCH, float SCALE, int IDW, int QSA, Pg pg) {
    attn_chunks<1, true, false, true, true>(Q, KC, VC, POS0, PO, PM, PL, IDS, NKR, SPR, H, HK, G, CH, NCH, SCALE, IDW, QSA,
                                            pg);
}

extern "C" __global__ void __launch_bounds__(128)
    fn_attn_chunks_ahead_paged_fp8(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                                   const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0,
                                   float* __restrict__ PO, float* __restrict__ PM, float* __restrict__ PL,
                                   const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR,
                                   int H, int HK, int G, int CH, int NCH, float SCALE, int IDW, int QSA, Pg pg) {
    attn_chunks<1, false, false, true, true>(Q, KC, VC, POS0, PO, PM, PL, IDS, NKR, SPR, H, HK, G, CH, NCH, SCALE, IDW, QSA,
                                             pg);
}

// Prefill fused attention + inline attn_gate (skips 10 launches + 480 MiB GB10 / 120 MiB TP4 s.ao HBM roundtrip!).
extern "C" __global__ void __launch_bounds__(128)
    fn_attn_fused_gate_fp8(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                           const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0, float* __restrict__ OUT,
                           const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR,
                           const __nv_bfloat16* __restrict__ P_GATE, int H, int HK, int G, int CH, float SCALE, int IDW,
                           int QSA, int PW_GATE) {
    attn_chunks<1, true, true, false, true, 1, false, true>(Q, KC, VC, POS0, OUT, nullptr, nullptr, IDS, NKR, SPR, H, HK, G,
                                                            CH, 1, SCALE, IDW, QSA, Pg{}, P_GATE, PW_GATE);
}

extern "C" __global__ void __launch_bounds__(128)
    fn_attn_fused2_gate_fp8(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                            const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0, float* __restrict__ OUT,
                            const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR,
                            const __nv_bfloat16* __restrict__ P_GATE, int H, int HK, int G, int CH, float SCALE, int ROWS,
                            int QSA, int PW_GATE) {
    attn_chunks<1, true, true, false, true, 2, false, true>(Q, KC, VC, POS0, OUT, nullptr, nullptr, IDS, NKR, SPR, H, HK, G,
                                                            CH, 1, SCALE, ROWS, QSA, Pg{}, P_GATE, PW_GATE);
}

extern "C" __global__ void __launch_bounds__(128)
    fn_attn_fused4_gate_fp8(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                            const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0, float* __restrict__ OUT,
                            const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR,
                            const __nv_bfloat16* __restrict__ P_GATE, int H, int HK, int G, int CH, float SCALE, int ROWS,
                            int QSA, int PW_GATE) {
    attn_chunks<1, true, true, false, true, 4, false, true>(Q, KC, VC, POS0, OUT, nullptr, nullptr, IDS, NKR, SPR, H, HK, G,
                                                            CH, 1, SCALE, ROWS, QSA, Pg{}, P_GATE, PW_GATE);
}

extern "C" __global__ void __launch_bounds__(128, 4)
    fn_attn_fused_gate_paged_fp8(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                                 const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0, float* __restrict__ OUT,
                                 const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR,
                                 const __nv_bfloat16* __restrict__ P_GATE, int H, int HK, int G, int CH, float SCALE, int IDW,
                                 int QSA, int PW_GATE, Pg pg) {
    attn_chunks<1, true, true, true, true, 1, false, true>(Q, KC, VC, POS0, OUT, nullptr, nullptr, IDS, NKR, SPR, H, HK, G,
                                                           CH, 1, SCALE, IDW, QSA, pg, P_GATE, PW_GATE);
}

extern "C" __global__ void __launch_bounds__(128)
    fn_attn_fused2_gate_paged_fp8(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                                  const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0, float* __restrict__ OUT,
                                  const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR,
                                  const __nv_bfloat16* __restrict__ P_GATE, int H, int HK, int G, int CH, float SCALE, int ROWS,
                                  int QSA, int PW_GATE, Pg pg) {
    attn_chunks<1, true, true, true, true, 2, false, true>(Q, KC, VC, POS0, OUT, nullptr, nullptr, IDS, NKR, SPR, H, HK, G,
                                                           CH, 1, SCALE, ROWS, QSA, pg, P_GATE, PW_GATE);
}

extern "C" __global__ void __launch_bounds__(128)
    fn_attn_fused4_gate_paged_fp8(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                                  const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0, float* __restrict__ OUT,
                                  const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR,
                                  const __nv_bfloat16* __restrict__ P_GATE, int H, int HK, int G, int CH, float SCALE, int ROWS,
                                  int QSA, int PW_GATE, Pg pg) {
    attn_chunks<1, true, true, true, true, 4, false, true>(Q, KC, VC, POS0, OUT, nullptr, nullptr, IDS, NKR, SPR, H, HK, G,
                                                           CH, 1, SCALE, ROWS, QSA, pg, P_GATE, PW_GATE);
}

// Prefill fused attention + inline attn_gate + direct 1x64 kin() FP8G quant (skips 10 quant_fp8g launches + 168 MB/chunk s.gated!).
extern "C" __global__ void __launch_bounds__(128, 4)
    fn_attn_fused_gate_fp8_q(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                             const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0, float* __restrict__ OUT_Q,
                             const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR,
                             const __nv_bfloat16* __restrict__ P_GATE, int H, int HK, int G, int CH, float SCALE, int IDW,
                             int QSA, int PW_GATE, float* __restrict__ OUT_S, int OUT_M, int OUT_ROW0) {
    attn_chunks<1, true, true, false, true, 1, false, true, true>(Q, KC, VC, POS0, OUT_Q, nullptr, nullptr, IDS, NKR, SPR, H, HK, G,
                                                                  CH, 1, SCALE, IDW, QSA, Pg{}, P_GATE, PW_GATE, OUT_S, OUT_M, OUT_ROW0);
}

extern "C" __global__ void __launch_bounds__(128)
    fn_attn_fused2_gate_fp8_q(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                              const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0, float* __restrict__ OUT_Q,
                              const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR,
                              const __nv_bfloat16* __restrict__ P_GATE, int H, int HK, int G, int CH, float SCALE, int ROWS,
                              int QSA, int PW_GATE, float* __restrict__ OUT_S, int OUT_M, int OUT_ROW0) {
    attn_chunks<1, true, true, false, true, 2, false, true, true>(Q, KC, VC, POS0, OUT_Q, nullptr, nullptr, IDS, NKR, SPR, H, HK, G,
                                                                  CH, 1, SCALE, ROWS, QSA, Pg{}, P_GATE, PW_GATE, OUT_S, OUT_M, OUT_ROW0);
}

extern "C" __global__ void __launch_bounds__(128)
    fn_attn_fused4_gate_fp8_q(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                              const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0, float* __restrict__ OUT_Q,
                              const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR,
                              const __nv_bfloat16* __restrict__ P_GATE, int H, int HK, int G, int CH, float SCALE, int ROWS,
                              int QSA, int PW_GATE, float* __restrict__ OUT_S, int OUT_M, int OUT_ROW0) {
    attn_chunks<1, true, true, false, true, 4, false, true, true>(Q, KC, VC, POS0, OUT_Q, nullptr, nullptr, IDS, NKR, SPR, H, HK, G,
                                                                  CH, 1, SCALE, ROWS, QSA, Pg{}, P_GATE, PW_GATE, OUT_S, OUT_M, OUT_ROW0);
}

extern "C" __global__ void __launch_bounds__(128)
    fn_attn_fused_gate_paged_fp8_q(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                                   const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0, float* __restrict__ OUT_Q,
                                   const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR,
                                   const __nv_bfloat16* __restrict__ P_GATE, int H, int HK, int G, int CH, float SCALE, int IDW,
                                   int QSA, int PW_GATE, float* __restrict__ OUT_S, int OUT_M, int OUT_ROW0, Pg pg) {
    attn_chunks<1, true, true, true, true, 1, false, true, true>(Q, KC, VC, POS0, OUT_Q, nullptr, nullptr, IDS, NKR, SPR, H, HK, G,
                                                                 CH, 1, SCALE, IDW, QSA, pg, P_GATE, PW_GATE, OUT_S, OUT_M, OUT_ROW0);
}

extern "C" __global__ void __launch_bounds__(128)
    fn_attn_fused2_gate_paged_fp8_q(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                                    const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0, float* __restrict__ OUT_Q,
                                    const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR,
                                    const __nv_bfloat16* __restrict__ P_GATE, int H, int HK, int G, int CH, float SCALE, int ROWS,
                                    int QSA, int PW_GATE, float* __restrict__ OUT_S, int OUT_M, int OUT_ROW0, Pg pg) {
    attn_chunks<1, true, true, true, true, 2, false, true, true>(Q, KC, VC, POS0, OUT_Q, nullptr, nullptr, IDS, NKR, SPR, H, HK, G,
                                                                 CH, 1, SCALE, ROWS, QSA, pg, P_GATE, PW_GATE, OUT_S, OUT_M, OUT_ROW0);
}

extern "C" __global__ void __launch_bounds__(128)
    fn_attn_fused4_gate_paged_fp8_q(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                                    const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0, float* __restrict__ OUT_Q,
                                    const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR,
                                    const __nv_bfloat16* __restrict__ P_GATE, int H, int HK, int G, int CH, float SCALE, int ROWS,
                                    int QSA, int PW_GATE, float* __restrict__ OUT_S, int OUT_M, int OUT_ROW0, Pg pg) {
    attn_chunks<1, true, true, true, true, 4, false, true, true>(Q, KC, VC, POS0, OUT_Q, nullptr, nullptr, IDS, NKR, SPR, H, HK, G,
                                                                 CH, 1, SCALE, ROWS, QSA, pg, P_GATE, PW_GATE, OUT_S, OUT_M, OUT_ROW0);
}

// attention._merge, program (row, head) of HD threads: the head's chunk partials merged in chunk order, o / l.
__device__ __forceinline__ void fn_attn_merge_body(const float* __restrict__ PO, const float* __restrict__ PM,
                                                   const float* __restrict__ PL, const int* __restrict__ POS0,
                                                   __nv_bfloat16* __restrict__ OUT, const int* __restrict__ NKR,
                                                   const int* __restrict__ SPR, int H, int HK, int G, int CH, int NCH, int QSA) {
    const int r = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    qmm_frag::grid_wait();
    int n = POS0[0] + r + 1;
    if (QSA && SPR[r] != 0) n = NKR[r];
    const int chunks = (n + CH - 1) / CH;
    if (chunks <= 68) {
        __shared__ float sa[68], sb[68], sl_s;
        if (d == 0) {
            float m = -INFINITY, l = 0.0f;
            for (int c = 0; c < chunks; ++c) {
                const long long base = (static_cast<long long>(r) * NCH + c) * H + head;
                const float cm = PM[base], cl = PL[base];
                const bool active = cl > 0.0f;
                const float next = active ? fmaxf(m, cm) : m;
                const float a = active ? (m == -INFINITY ? 0.0f : tf_exp(__fsub_rn(m, next))) : 1.0f;
                const float b = active ? tf_exp(__fsub_rn(cm, next)) : 0.0f;
                sa[c] = a;
                sb[c] = b;
                l = __fmaf_rn(cl, b, __fmul_rn(l, a));
                m = next;
            }
            sl_s = l;
        }
        __syncthreads();
        float o = 0.0f;
        for (int c = 0; c < chunks; ++c) {
            const long long base = (static_cast<long long>(r) * NCH + c) * H + head;
            o = __fmaf_rn(PO[base * HD + d], sb[c], __fmul_rn(o, sa[c]));
        }
        OUT[(static_cast<long long>(r) * H + head) * HD + d] = __float2bfloat16_rn(__fdiv_rn(o, sl_s));
        return;
    }
    {
        float m = -INFINITY, l = 0.0f, o = 0.0f;
        for (int c = 0; c < chunks; ++c) {
            const long long base = (static_cast<long long>(r) * NCH + c) * H + head;
            const float cm = PM[base], cl = PL[base], co = PO[base * HD + d];
            const bool active = cl > 0.0f;
            const float next = active ? fmaxf(m, cm) : m;
            const float a = active ? (m == -INFINITY ? 0.0f : tf_exp(__fsub_rn(m, next))) : 1.0f;
            const float b = active ? tf_exp(__fsub_rn(cm, next)) : 0.0f;
            o = __fmaf_rn(co, b, __fmul_rn(o, a));
            l = __fmaf_rn(cl, b, __fmul_rn(l, a));
            m = next;
        }
        OUT[(static_cast<long long>(r) * H + head) * HD + d] = __float2bfloat16_rn(__fdiv_rn(o, l));
    }
}

extern "C" __global__ void __launch_bounds__(256) fn_attn_merge(const float* __restrict__ PO, const float* __restrict__ PM,
                                                                const float* __restrict__ PL, const int* __restrict__ POS0,
                                                                __nv_bfloat16* __restrict__ OUT, const int* __restrict__ NKR,
                                                                const int* __restrict__ SPR, int H, int HK, int G, int CH, int NCH,
                                                                int QSA) {
    fn_attn_merge_body(PO, PM, PL, POS0, OUT, NKR, SPR, H, HK, G, CH, NCH, QSA);
}

// Fused attention._merge + _attn_gate, program (row, head) of HD threads: skips s.ao HBM roundtrip and 10 launches/step.
__device__ __forceinline__ void fn_attn_merge_gate_body(const float* __restrict__ PO, const float* __restrict__ PM,
                                                        const float* __restrict__ PL, const int* __restrict__ POS0,
                                                        const __nv_bfloat16* __restrict__ P, __nv_bfloat16* __restrict__ OUT,
                                                        float* __restrict__ XS, const int* __restrict__ NKR,
                                                        const int* __restrict__ SPR, int H, int HK, int G, int CH, int NCH,
                                                        int QSA, int PW) {
    const int r = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const float gv = bf(P[static_cast<long long>(r) * PW + head * 2 * HD + HD + d]);
    qmm_frag::grid_wait();
    int n = POS0[0] + r + 1;
    if (QSA && SPR[r] != 0) n = NKR[r];
    const int chunks = (n + CH - 1) / CH;
    float o_val = 0.0f;
    if (chunks <= 68) {
        // Warp-parallel softmax merge across chunks <= 68: 1 parallel tf_exp vs 130 serial tf_exp on d==0!
        __shared__ float sw[68], sm_w[4], sl_w[4], s_mmax, s_ltot;
        const int warp = d >> 5, lane = d & 31;
        float cm = -INFINITY, cl = 0.0f;
        if (d < chunks) {
            const long long base = (static_cast<long long>(r) * NCH + d) * H + head;
            cl = PL[base];
            if (cl > 0.0f) cm = PM[base];
        }
        float wm = cm;
        if (warp < 3) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, off));
            if (lane == 0) sm_w[warp] = wm;
        }
        __syncthreads();
        if (d == 0) s_mmax = fmaxf(sm_w[0], fmaxf(sm_w[1], sm_w[2]));
        __syncthreads();
        const float mmax = s_mmax;
        const float w = (d < chunks && cl > 0.0f && mmax != -INFINITY) ? __expf(__fsub_rn(cm, mmax)) : 0.0f;
        if (d < chunks) sw[d] = w;
        float wl = __fmul_rn(cl, w);
        if (warp < 3) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) wl = __fadd_rn(wl, __shfl_xor_sync(0xffffffffu, wl, off));
            if (lane == 0) sl_w[warp] = wl;
        }
        __syncthreads();
        if (d == 0) s_ltot = __fadd_rn(sl_w[0], __fadd_rn(sl_w[1], sl_w[2]));
        __syncthreads();
        float o = 0.0f;
        for (int c = 0; c < chunks; ++c) {
            const float wc = sw[c];
            if (wc != 0.0f) {
                const long long base = (static_cast<long long>(r) * NCH + c) * H + head;
                o = __fmaf_rn(PO[base * HD + d], wc, o);
            }
        }
        o_val = __fdividef(o, s_ltot);
    } else {
        float m = -INFINITY, l = 0.0f, o = 0.0f;
        for (int c = 0; c < chunks; ++c) {
            const long long base = (static_cast<long long>(r) * NCH + c) * H + head;
            const float cm = PM[base], cl = PL[base], co = PO[base * HD + d];
            const bool active = cl > 0.0f;
            const float next = active ? fmaxf(m, cm) : m;
            const float a = active ? (m == -INFINITY ? 0.0f : __expf(__fsub_rn(m, next))) : 1.0f;
            const float b = active ? __expf(__fsub_rn(cm, next)) : 0.0f;
            o = __fmaf_rn(co, b, __fmul_rn(o, a));
            l = __fmaf_rn(cl, b, __fmul_rn(l, a));
            m = next;
        }
        o_val = __fdividef(o, l);
    }
    const float obf = rbf(o_val);
    const float out = rbf(__fdividef(obf, __fadd_rn(1.0f, __expf(-gv))));
    qmm_frag::grid_launch();
    OUT[(static_cast<long long>(r) * H + head) * HD + d] = __float2bfloat16_rn(out);
    if (XS != nullptr) {
        const float sum = warp_sum(out);
        if ((d & 31) == 0) XS[static_cast<long long>(r) * (H * HD / 32) + head * (HD / 32) + d / 32] = sum;
    }
}

extern "C" __global__ void __launch_bounds__(256) fn_attn_merge_gate(const float* __restrict__ PO, const float* __restrict__ PM,
                                                                     const float* __restrict__ PL, const int* __restrict__ POS0,
                                                                     const __nv_bfloat16* __restrict__ P, __nv_bfloat16* __restrict__ OUT,
                                                                     float* __restrict__ XS, const int* __restrict__ NKR,
                                                                     const int* __restrict__ SPR, int H, int HK, int G, int CH, int NCH,
                                                                     int QSA, int PW) {
    fn_attn_merge_gate_body(PO, PM, PL, POS0, P, OUT, XS, NKR, SPR, H, HK, G, CH, NCH, QSA, PW);
}

#include "flashnext_qsa_tile.cuh"

// The indexer scores 8 rows a block, every head, the sums in fn_qsa_scores' order (its bits).
template __global__ void qsa_tile::scores<8, 4>(const __nv_bfloat16* __restrict__, const __nv_bfloat16* __restrict__,
    const int* __restrict__, float* __restrict__, int, int, int, int);

// qsa_tile::scores<8, 4> through a stream's page table: POOLED is its arena's slot in page 0, the same sums.
extern "C" __global__ void __launch_bounds__(256)
    fn_qsa_scores_paged(const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ POOLED,
                        const int* __restrict__ POS0, float* __restrict__ SC, int NB, int RATIO, int TOP, int rows,
                        Pg pg) {
    qsa_tile::scores_body<8, 4, true>(IQ, POOLED, POS0, SC, NB, RATIO, TOP, rows, pg);
}

extern "C" __global__ void __launch_bounds__(128)
    fn_qsa_scores_d4(const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ POOLED,
                     const int* __restrict__ POS0, float* __restrict__ SC, int NB, int RATIO, int TOP, int rows) {
    qsa_tile::scores_body_d4<false>(IQ, POOLED, POS0, SC, NB, RATIO, TOP, rows, Pg{});
}

extern "C" __global__ void __launch_bounds__(128)
    fn_qsa_scores_d4_paged(const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ POOLED,
                           const int* __restrict__ POS0, float* __restrict__ SC, int NB, int RATIO, int TOP, int rows,
                           Pg pg) {
    qsa_tile::scores_body_d4<true>(IQ, POOLED, POS0, SC, NB, RATIO, TOP, rows, pg);
}

// 1-pass MTP-8/CONC_1 decode QSA scorer (R=16, span=64, 256 threads): reads POOLED 1x instead of 2-3x for rows=5..16!
extern "C" __global__ void __launch_bounds__(256)
    fn_qsa_scores_d16(const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ POOLED,
                      const int* __restrict__ POS0, float* __restrict__ SC, int NB, int RATIO, int TOP, int rows) {
    qsa_tile::scores_body_d16<false>(IQ, POOLED, POS0, SC, NB, RATIO, TOP, rows, Pg{});
}

extern "C" __global__ void __launch_bounds__(256)
    fn_qsa_scores_d16_paged(const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ POOLED,
                            const int* __restrict__ POS0, float* __restrict__ SC, int NB, int RATIO, int TOP, int rows,
                            Pg pg) {
    qsa_tile::scores_body_d16<true>(IQ, POOLED, POS0, SC, NB, RATIO, TOP, rows, pg);
}

// W8A8 FP8 E4M3 QSA Scorers (144 B/block POOLED = 1.78x less HBM BW, 17 KiB SMEM -> 4-5 CTAs/SM, 4x FP8 QMMA TC!):
extern "C" __global__ void __launch_bounds__(256)
    fn_qsa_scores_fp8(const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ POOLED,
                      const int* __restrict__ POS0, float* __restrict__ SC, int NB, int RATIO, int TOP, int rows) {
    qsa_tile::scores_body_fp8<8, 256, false>(IQ, POOLED, POS0, SC, NB, RATIO, TOP, rows, Pg{});
}

extern "C" __global__ void __launch_bounds__(256)
    fn_qsa_scores_paged_fp8(const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ POOLED,
                            const int* __restrict__ POS0, float* __restrict__ SC, int NB, int RATIO, int TOP, int rows,
                            Pg pg) {
    qsa_tile::scores_body_fp8<8, 256, true>(IQ, POOLED, POS0, SC, NB, RATIO, TOP, rows, pg);
}

extern "C" __global__ void __launch_bounds__(128)
    fn_qsa_scores_d4_fp8(const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ POOLED,
                         const int* __restrict__ POS0, float* __restrict__ SC, int NB, int RATIO, int TOP, int rows) {
    qsa_tile::scores_body_fp8<4, 64, false>(IQ, POOLED, POS0, SC, NB, RATIO, TOP, rows, Pg{});
}

extern "C" __global__ void __launch_bounds__(128)
    fn_qsa_scores_d4_paged_fp8(const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ POOLED,
                               const int* __restrict__ POS0, float* __restrict__ SC, int NB, int RATIO, int TOP, int rows,
                               Pg pg) {
    qsa_tile::scores_body_fp8<4, 64, true>(IQ, POOLED, POS0, SC, NB, RATIO, TOP, rows, pg);
}

extern "C" __global__ void __launch_bounds__(256)
    fn_qsa_scores_d16_fp8(const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ POOLED,
                          const int* __restrict__ POS0, float* __restrict__ SC, int NB, int RATIO, int TOP, int rows) {
    qsa_tile::scores_body_fp8<16, 64, false>(IQ, POOLED, POS0, SC, NB, RATIO, TOP, rows, Pg{});
}

extern "C" __global__ void __launch_bounds__(256)
    fn_qsa_scores_d16_paged_fp8(const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ POOLED,
                                const int* __restrict__ POS0, float* __restrict__ SC, int NB, int RATIO, int TOP, int rows,
                                Pg pg) {
    qsa_tile::scores_body_fp8<16, 64, true>(IQ, POOLED, POS0, SC, NB, RATIO, TOP, rows, pg);
}

// Prefill R=64, SPAN=128 W8A8 FP8 QSA scorer (41.75 KiB SMEM -> 2 CTAs/SM): 4x fewer POOLED reads (-72 GB @ 1M, -9 GB @ 128K)!
extern "C" __global__ void __launch_bounds__(256, 2)
    fn_qsa_scores_p64_fp8(const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ POOLED,
                          const int* __restrict__ POS0, float* __restrict__ SC, int NB, int RATIO, int TOP, int rows) {
    qsa_tile::scores_body_fp8<64, 128, false>(IQ, POOLED, POS0, SC, NB, RATIO, TOP, rows, Pg{});
}

extern "C" __global__ void __launch_bounds__(256, 2)
    fn_qsa_scores_p64_paged_fp8(const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ POOLED,
                                const int* __restrict__ POS0, float* __restrict__ SC, int NB, int RATIO, int TOP, int rows,
                                Pg pg) {
    qsa_tile::scores_body_fp8<64, 128, true>(IQ, POOLED, POS0, SC, NB, RATIO, TOP, rows, pg);
}

// Long-context decode R=4, SPAN=256 W8A8 FP8 QSA scorer (128t, 0 idle warps at >128K for rows<=4)!
extern "C" __global__ void __launch_bounds__(128)
    fn_qsa_scores_d4_s256_fp8(const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ POOLED,
                              const int* __restrict__ POS0, float* __restrict__ SC, int NB, int RATIO, int TOP, int rows) {
    qsa_tile::scores_body_fp8<4, 256, false>(IQ, POOLED, POS0, SC, NB, RATIO, TOP, rows, Pg{});
}

extern "C" __global__ void __launch_bounds__(128)
    fn_qsa_scores_d4_s256_paged_fp8(const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ POOLED,
                                    const int* __restrict__ POS0, float* __restrict__ SC, int NB, int RATIO, int TOP, int rows,
                                    Pg pg) {
    qsa_tile::scores_body_fp8<4, 256, true>(IQ, POOLED, POS0, SC, NB, RATIO, TOP, rows, pg);
}

#include "flashnext_attn_lanes.cuh"

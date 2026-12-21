// The small device steps of Flash Next's batched prompt pass (cuda_batch.zig), built without FMA contraction.

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/reduce.cuh"
#include "common/act.cuh"

// out[i] = the sum of the sk slices' part[s][i] in order, rounded once (qmm.cu's reduce_kernel): bf16 if out_bf16.
extern "C" __global__ void fn_sum_slices(const float* __restrict__ part, void* __restrict__ out, int out_bf16,
                                         long long n, int sk) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float acc = part[i];
    for (int s = 1; s < sk; ++s) acc = acc + part[static_cast<long long>(s) * n + i];
    if (out_bf16) reinterpret_cast<__nv_bfloat16*>(out)[i] = __float2bfloat16_rn(acc);
    else reinterpret_cast<float*>(out)[i] = acc;
}

// Shifts the last-`taps`-rows window [taps, c] in place past `rows`, n rows `stride` apart (conv history, n-gram tail).
// Fully unrolled register fast paths for taps <= 10 (GDN taps=3, PLE taps=9) -> 0 B stack spills!
static __device__ __forceinline__ void shift_window(__nv_bfloat16* __restrict__ win, const __nv_bfloat16* __restrict__ rows,
                                                   long long stride, int n, int taps, int c) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= c) return;
    auto load_r = [&](int k) -> __nv_bfloat16 {
        const int s = n + k;
        return s < taps ? win[static_cast<long long>(s) * c + ch]
                        : rows[static_cast<long long>(s - taps) * stride + ch];
    };
    if (taps <= 4) {
        __nv_bfloat16 n0 = {}, n1 = {}, n2 = {}, n3 = {};
        if (taps > 0) n0 = load_r(0);
        if (taps > 1) n1 = load_r(1);
        if (taps > 2) n2 = load_r(2);
        if (taps > 3) n3 = load_r(3);
        if (taps > 0) win[static_cast<long long>(0) * c + ch] = n0;
        if (taps > 1) win[static_cast<long long>(1) * c + ch] = n1;
        if (taps > 2) win[static_cast<long long>(2) * c + ch] = n2;
        if (taps > 3) win[static_cast<long long>(3) * c + ch] = n3;
        return;
    }
    if (taps <= 10) {
        __nv_bfloat16 n0 = load_r(0), n1 = load_r(1), n2 = load_r(2), n3 = load_r(3), n4 = load_r(4);
        __nv_bfloat16 n5 = (taps > 5) ? load_r(5) : __nv_bfloat16{};
        __nv_bfloat16 n6 = (taps > 6) ? load_r(6) : __nv_bfloat16{};
        __nv_bfloat16 n7 = (taps > 7) ? load_r(7) : __nv_bfloat16{};
        __nv_bfloat16 n8 = (taps > 8) ? load_r(8) : __nv_bfloat16{};
        __nv_bfloat16 n9 = (taps > 9) ? load_r(9) : __nv_bfloat16{};
        win[static_cast<long long>(0) * c + ch] = n0;
        win[static_cast<long long>(1) * c + ch] = n1;
        win[static_cast<long long>(2) * c + ch] = n2;
        win[static_cast<long long>(3) * c + ch] = n3;
        win[static_cast<long long>(4) * c + ch] = n4;
        if (taps > 5) win[static_cast<long long>(5) * c + ch] = n5;
        if (taps > 6) win[static_cast<long long>(6) * c + ch] = n6;
        if (taps > 7) win[static_cast<long long>(7) * c + ch] = n7;
        if (taps > 8) win[static_cast<long long>(8) * c + ch] = n8;
        if (taps > 9) win[static_cast<long long>(9) * c + ch] = n9;
        return;
    }
    for (int k = 0; k < taps; ++k) win[static_cast<long long>(k) * c + ch] = load_r(k);
}

extern "C" __global__ void fn_shift_window(__nv_bfloat16* __restrict__ win, const __nv_bfloat16* __restrict__ rows,
                                           long long stride, int n, int taps, int c) {
    shift_window(win, rows, stride, n, taps, c);
}

// ---- the DeltaNet chain over a chunk: flashnext_gdn.cu's chain cut into front, rows and norm, with its bits ----

namespace fn_gdn {
constexpr int DK = 128, DV = 128, TAPS = 4;
// A layer's key and value heads (all 16 and 48, or one rank's 8 and 24): its conv channels and projection row width.
template <int NK, int NV> struct G {
    static constexpr int C = 2 * NK * DK + NV * DV;
    static constexpr int PW = C + NV * DV + 2 * NV;
};

// The whole layer's heads, for the pending-row kernels that have no _h8 twin (a template's own NK, NV hide these).
constexpr int NK = 16, NV = 32;

static __device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

using tf_common::warp_sum;

using tf_common::sigmoidf_;

using tf_common::softplusf_;

static __device__ __forceinline__ void gdn_grid_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

static __device__ __forceinline__ void gdn_grid_launch() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

template <int NK, int NV>
static __device__ __forceinline__ float conv_act(const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
                                                 const __nv_bfloat16* __restrict__ cw, int r, int c,
                                                 __nv_bfloat16* __restrict__ keep_proj = nullptr,
                                                 __nv_bfloat16* __restrict__ keep_hist = nullptr) {
    constexpr int C = G<NK, NV>::C, PW = G<NK, NV>::PW;
    // Coalesced 8-byte uint2 load for all 4 BF16 conv taps (4x fewer cw loads!).
    const uint2 cw_raw = *reinterpret_cast<const uint2*>(cw + c * TAPS);
    const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw_raw);
    const float2 cw01 = __bfloat1622float2(cw2[0]);
    const float2 cw23 = __bfloat1622float2(cw2[1]);
    const float w[4] = {cw01.x, cw01.y, cw23.x, cw23.y};
    float acc = 0.0f;
#pragma unroll
    for (int tap = 0; tap < TAPS; ++tap) {
        const int at = r + tap;
        __nv_bfloat16 raw;
        if (at < TAPS - 1) {
            raw = cs[at * C + c];
            if (r == 0 && keep_hist != nullptr) keep_hist[at * C + c] = raw;
        } else {
            const size_t pr_off = (size_t)(at - (TAPS - 1)) * PW + c;
            raw = P[pr_off];
            if (tap == TAPS - 1 && keep_proj != nullptr) keep_proj[pr_off] = raw;
        }
        acc = acc + w[tap] * __bfloat162float(raw);
    }
    return bf(__fdividef(acc, 1.0f + __expf(-acc)));
}
}  // namespace fn_gdn

// A layer's pending-row log: log_rows rows of k [NK, DK], v [NV, DV], decay and beta [NV, 2], fp32; ctl first | n << 16
namespace fn_late {
using namespace fn_gdn;
template <int NK_ = NK>
static __device__ __forceinline__ const float* vs(const float* log, int log_rows) { return log + (size_t)log_rows * NK_ * DK; }
template <int NK_ = NK, int NV_ = NV>
static __device__ __forceinline__ const float* gbs(const float* log, int log_rows) { return vs<NK_>(log, log_rows) + (size_t)log_rows * NV_ * DV; }
}  // namespace fn_late

// Program (row, unit), 256 threads: key head u's normed q and k (u < NK), else a value head's v, decay g and beta.
template <int NK, int NV, bool LOG>  // LOG: k, v and the gates go into the log's row after the pending ones
static __device__ __forceinline__ void gdn_front(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
        const float* __restrict__ a_log, const float* __restrict__ dt_bias, float* __restrict__ qn,
        float* __restrict__ kn, float* __restrict__ v, float* __restrict__ gb, const unsigned* __restrict__ ctl, int log_rows,
        __nv_bfloat16* __restrict__ keep_proj = nullptr, __nv_bfloat16* __restrict__ keep_hist = nullptr) {
    using namespace fn_gdn;
    constexpr int C = G<NK, NV>::C, PW = G<NK, NV>::PW;
    const int r = blockIdx.x, u = blockIdx.y, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    gdn_grid_launch();
    unsigned kr_u = (unsigned)r;
    if constexpr (LOG) {
        const unsigned lr = (unsigned)log_rows;
        kr_u = (*ctl & 0xffffu) + (*ctl >> 16) + (unsigned)r;
        if (kr_u >= lr) kr_u -= lr;
        if (kr_u >= lr) kr_u -= lr;
    }
    const int kr = (int)kr_u;
    gdn_grid_wait();
    if (u < NK) {
        __shared__ float x[2][DK];
        const int hk = u;
        x[t / DK][t % DK] = conv_act<NK, NV>(P, cs, cw, r, t < DK ? hk * DK + t : NK * DK + hk * DK + (t - DK), keep_proj, keep_hist);
        __syncthreads();
        if (warp < 2) {
            float v4[4], ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v4[i] = x[warp][lane * 4 + i];
                ss = ss + v4[i] * v4[i];
            }
            ss = warp_sum(ss);
            float inv = rsqrtf(ss + 1e-6f);
            if (warp == 0) inv = inv * 0.08838834764831844f; // 1 / sqrt(128)
            float* dst = warp == 0 ? qn + ((size_t)r * NK + hk) * DK : kn + ((size_t)kr * NK + hk) * DK;
            *reinterpret_cast<float4*>(dst + lane * 4) = make_float4(v4[0] * inv, v4[1] * inv, v4[2] * inv, v4[3] * inv);
        }
    } else {
        const int hv = u - NK;
        if (t < DV) v[(size_t)kr * NV * DV + hv * DV + t] = conv_act<NK, NV>(P, cs, cw, r, 2 * NK * DK + hv * DV + t, keep_proj, keep_hist);
        else if (t == DV) {
            const float b = __bfloat162float(P[(size_t)r * PW + C + NV * DV + hv]);
            const float a = __bfloat162float(P[(size_t)r * PW + C + NV * DV + NV + hv]);
            const float ax = a + dt_bias[hv];
            const float sp = ax > 20.0f ? ax : __logf(1.0f + __expf(ax));
            gb[((size_t)kr * NV + hv) * 2] = __expf(-__expf(a_log[hv]) * sp);
            gb[((size_t)kr * NV + hv) * 2 + 1] = bf(__fdividef(1.0f, 1.0f + __expf(-b)));
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) fn_gdn_front(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
        const float* __restrict__ a_log, const float* __restrict__ dt_bias, float* __restrict__ qn,
        float* __restrict__ kn, float* __restrict__ v, float* __restrict__ gb) {
    gdn_front<16, 32, false>(P, cs, cw, a_log, dt_bias, qn, kn, v, gb, nullptr, 1);
}

// fn_gdn_front_log + fused keep_proj/keep_hist (eliminates 60 cuMemcpyDtoDAsync copies/step on CONC_1 MTP + repairs gdn_proj->front PDL!).
extern "C" __global__ void __launch_bounds__(256) fn_gdn_front_log_keep(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
        const float* __restrict__ a_log, const float* __restrict__ dt_bias, float* __restrict__ qn,
        float* __restrict__ log, const unsigned* __restrict__ ctl, int log_rows,
        __nv_bfloat16* __restrict__ keep_proj, __nv_bfloat16* __restrict__ keep_hist) {
    using namespace fn_gdn;
    float* vl = log + (size_t)log_rows * NK * DK;
    gdn_front<NK, NV, true>(P, cs, cw, a_log, dt_bias, qn, log, vl, vl + (size_t)log_rows * NV * DV, ctl, log_rows, keep_proj, keep_hist);
}

extern "C" __global__ void __launch_bounds__(256) fn_gdn_front_log_keep_h8(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
        const float* __restrict__ a_log, const float* __restrict__ dt_bias, float* __restrict__ qn,
        float* __restrict__ log, const unsigned* __restrict__ ctl, int log_rows,
        __nv_bfloat16* __restrict__ keep_proj, __nv_bfloat16* __restrict__ keep_hist) {
    using namespace fn_gdn;
    float* vl = log + (size_t)log_rows * 8 * DK;
    gdn_front<8, 16, true>(P, cs, cw, a_log, dt_bias, qn, log, vl, vl + (size_t)log_rows * 16 * DV, ctl, log_rows, keep_proj, keep_hist);
}

extern "C" __global__ void __launch_bounds__(256) fn_gdn_front_log_keep_h4(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
        const float* __restrict__ a_log, const float* __restrict__ dt_bias, float* __restrict__ qn,
        float* __restrict__ log, const unsigned* __restrict__ ctl, int log_rows,
        __nv_bfloat16* __restrict__ keep_proj, __nv_bfloat16* __restrict__ keep_hist) {
    using namespace fn_gdn;
    float* vl = log + (size_t)log_rows * 4 * DK;
    gdn_front<4, 8, true>(P, cs, cw, a_log, dt_bias, qn, log, vl, vl + (size_t)log_rows * 8 * DV, ctl, log_rows, keep_proj, keep_hist);
}

// fn_gdn_front (whole heads) with the window's k, v and gates into the log after its pending rows (q as there).
extern "C" __global__ void __launch_bounds__(256) fn_gdn_front_log(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
        const float* __restrict__ a_log, const float* __restrict__ dt_bias, float* __restrict__ qn,
        float* __restrict__ log, const unsigned* __restrict__ ctl, int log_rows) {
    using namespace fn_gdn;
    float* vl = log + (size_t)log_rows * NK * DK;
    gdn_front<NK, NV, true>(P, cs, cw, a_log, dt_bias, qn, log, vl, vl + (size_t)log_rows * NV * DV, ctl, log_rows);
}

extern "C" __global__ void __launch_bounds__(256) fn_gdn_front_log_h8(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
        const float* __restrict__ a_log, const float* __restrict__ dt_bias, float* __restrict__ qn,
        float* __restrict__ log, const unsigned* __restrict__ ctl, int log_rows) {
    using namespace fn_gdn;
    float* vl = log + (size_t)log_rows * 8 * DK;
    gdn_front<8, 16, true>(P, cs, cw, a_log, dt_bias, qn, log, vl, vl + (size_t)log_rows * 16 * DV, ctl, log_rows);
}

extern "C" __global__ void __launch_bounds__(256) fn_gdn_front_log_h4(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
        const float* __restrict__ a_log, const float* __restrict__ dt_bias, float* __restrict__ qn,
        float* __restrict__ log, const unsigned* __restrict__ ctl, int log_rows) {
    using namespace fn_gdn;
    float* vl = log + (size_t)log_rows * 4 * DK;
    gdn_front<4, 8, true>(P, cs, cw, a_log, dt_bias, qn, log, vl, vl + (size_t)log_rows * 8 * DV, ctl, log_rows);
}

// fn_gdn_front on one rank's 8 key and 24 value heads (a projection row 8,240 wide, 5,120 conv channels).
extern "C" __global__ void __launch_bounds__(256) fn_gdn_front_h8(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
        const float* __restrict__ a_log, const float* __restrict__ dt_bias, float* __restrict__ qn,
        float* __restrict__ kn, float* __restrict__ v, float* __restrict__ gb) {
    gdn_front<8, 16, false>(P, cs, cw, a_log, dt_bias, qn, kn, v, gb, nullptr, 1);
}

extern "C" __global__ void __launch_bounds__(256) fn_gdn_front_h4(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
        const float* __restrict__ a_log, const float* __restrict__ dt_bias, float* __restrict__ qn,
        float* __restrict__ kn, float* __restrict__ v, float* __restrict__ gb) {
    gdn_front<4, 8, false>(P, cs, cw, a_log, dt_bias, qn, kn, v, gb, nullptr, 1);
}

// The chain through the chunk from state_in to state_out (in place, or apart for a rollback): a warp V_PER_WARP state rows.
template <int NK, int NV, int V_PER_WARP = 4, int WARPS = 4>
static __device__ __forceinline__ void gdn_rows(
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
        const float* __restrict__ gb, const float* state_in, float* state_out, int rows, float* __restrict__ ys_out) {
    using namespace fn_gdn;
    const int hv = blockIdx.x, hk = hv / (NV / NK), warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.y * (WARPS * V_PER_WARP) + warp * V_PER_WARP;
    const size_t sbase = (size_t)hv * DV * DK;
    float s[V_PER_WARP][4];
#pragma unroll
    for (int j = 0; j < V_PER_WARP; ++j) {
        const float4 s4 = *reinterpret_cast<const float4*>(state_in + sbase + (size_t)(row0 + j) * DK + lane * 4);
        s[j][0] = s4.x; s[j][1] = s4.y; s[j][2] = s4.z; s[j][3] = s4.w;
    }
    gdn_grid_wait();
    float kk[4], qq[4], vv[V_PER_WARP], g = 0.0f, beta = 0.0f;
    auto load = [&](int r, float (&k_)[4], float (&q_)[4], float (&v_)[V_PER_WARP], float& g_, float& b_) {
        const float4 k4 = *reinterpret_cast<const float4*>(kn + ((size_t)r * NK + hk) * DK + lane * 4);
        const float4 q4 = *reinterpret_cast<const float4*>(qn + ((size_t)r * NK + hk) * DK + lane * 4);
        k_[0] = k4.x; k_[1] = k4.y; k_[2] = k4.z; k_[3] = k4.w;
        q_[0] = q4.x; q_[1] = q4.y; q_[2] = q4.z; q_[3] = q4.w;
        const float* vp = v + (size_t)r * NV * DV + hv * DV + row0;
        if constexpr (V_PER_WARP == 4) {
            const float4 v4 = *reinterpret_cast<const float4*>(vp);
            v_[0] = v4.x; v_[1] = v4.y; v_[2] = v4.z; v_[3] = v4.w;
        } else if constexpr (V_PER_WARP == 2) {
            const float2 v2 = *reinterpret_cast<const float2*>(vp);
            v_[0] = v2.x; v_[1] = v2.y;
        } else {
            v_[0] = vp[0];
        }
        g_ = gb[((size_t)r * NV + hv) * 2];
        b_ = gb[((size_t)r * NV + hv) * 2 + 1];
    };
    if (rows > 0) load(0, kk, qq, vv, g, beta);
    for (int r = 0; r < rows; ++r) {
        float nk[4], nq[4], nv[V_PER_WARP], ng = 0.0f, nb = 0.0f;
        if (r + 1 < rows) load(r + 1, nk, nq, nv, ng, nb);
#pragma unroll
        for (int j = 0; j < V_PER_WARP; ++j) {
            float kv = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s[j][i] = s[j][i] * g;
                kv = kv + s[j][i] * kk[i];
            }
            kv = warp_sum(kv);
            const float delta = (vv[j] - kv) * beta;
#pragma unroll
            for (int i = 0; i < 4; ++i) s[j][i] = s[j][i] + kk[i] * delta;
        }
        float o4[V_PER_WARP];
#pragma unroll
        for (int j = 0; j < V_PER_WARP; ++j) {
            float o = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) o = o + s[j][i] * qq[i];
            o4[j] = bf(warp_sum(o));
        }
        if (lane == 0) {
            float* yp = ys_out + ((size_t)r * NV + hv) * DV + row0;
            if constexpr (V_PER_WARP == 4) *reinterpret_cast<float4*>(yp) = make_float4(o4[0], o4[1], o4[2], o4[3]);
            else if constexpr (V_PER_WARP == 2) *reinterpret_cast<float2*>(yp) = make_float2(o4[0], o4[1]);
            else yp[0] = o4[0];
        }
        if (r + 1 < rows) {
#pragma unroll
            for (int i = 0; i < 4; ++i) { kk[i] = nk[i]; qq[i] = nq[i]; }
#pragma unroll
            for (int j = 0; j < V_PER_WARP; ++j) vv[j] = nv[j];
            g = ng;
            beta = nb;
        }
    }
    gdn_grid_launch();
#pragma unroll
    for (int j = 0; j < V_PER_WARP; ++j) {
        *reinterpret_cast<float4*>(state_out + sbase + (size_t)(row0 + j) * DK + lane * 4) =
            make_float4(s[j][0], s[j][1], s[j][2], s[j][3]);
    }
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_rows(
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
        const float* __restrict__ gb, float* state, int rows, float* __restrict__ ys_out) {
    gdn_rows<16, 32, 4>(qn, kn, v, gb, state, state, rows, ys_out);
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_rows_to(
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
        const float* __restrict__ gb, const float* state_in, float* state_out, int rows, float* __restrict__ ys_out) {
    gdn_rows<16, 32, 4>(qn, kn, v, gb, state_in, state_out, rows, ys_out);
}

// A window's chain after its stream's pending rows: incremental lr (0 div/mod) + pipelined loads + tunable V_PER_WARP/WARPS.
template <int NK_ = fn_gdn::NK, int NV_ = fn_gdn::NV, int V_PER_WARP = 4, int WARPS = 4>
static __device__ __forceinline__ void gdn_rows_late(
        const float* __restrict__ qn, const float* __restrict__ log, const unsigned* __restrict__ ctl, int log_rows,
        int store_above, float* state_in, float* state_out, int rows, float* __restrict__ ys_out) {
    using namespace fn_gdn;
    const int hv = blockIdx.x, hk = hv / (NV_ / NK_), warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.y * (WARPS * V_PER_WARP) + warp * V_PER_WARP;
    const size_t sbase = (size_t)hv * DV * DK;
    const float* vl = fn_late::vs<NK_>(log, log_rows);
    const float* gl = fn_late::gbs<NK_, NV_>(log, log_rows);
    const unsigned first = *ctl & 0xffffu, np = *ctl >> 16;
    const unsigned lr_mod = (unsigned)log_rows;
    float s[V_PER_WARP][4];
#pragma unroll
    for (int j = 0; j < V_PER_WARP; ++j) {
        const float4 s4 = *reinterpret_cast<const float4*>(state_in + sbase + (size_t)(row0 + j) * DK + lane * 4);
        s[j][0] = s4.x; s[j][1] = s4.y; s[j][2] = s4.z; s[j][3] = s4.w;
    }
    gdn_grid_wait();
    const unsigned total = np + (unsigned)rows;
    auto load_step = [&](unsigned lr_idx, float (&k_)[4], float (&v_)[V_PER_WARP], float& g_, float& b_) {
        const size_t lr = (size_t)lr_idx;
        const float4 k4 = *reinterpret_cast<const float4*>(log + (lr * NK_ + hk) * DK + lane * 4);
        k_[0] = k4.x; k_[1] = k4.y; k_[2] = k4.z; k_[3] = k4.w;
        const float* vp = vl + lr * NV_ * DV + hv * DV + row0;
        if constexpr (V_PER_WARP == 4) {
            const float4 v4 = *reinterpret_cast<const float4*>(vp);
            v_[0] = v4.x; v_[1] = v4.y; v_[2] = v4.z; v_[3] = v4.w;
        } else if constexpr (V_PER_WARP == 2) {
            const float2 v2 = *reinterpret_cast<const float2*>(vp);
            v_[0] = v2.x; v_[1] = v2.y;
        } else {
            v_[0] = vp[0];
        }
        g_ = gl[(lr * NV_ + hv) * 2];
        b_ = gl[(lr * NV_ + hv) * 2 + 1];
    };
    float kk[4], vv[V_PER_WARP], g = 0.0f, beta = 0.0f;
    unsigned cur_lr = first;
    if (cur_lr >= lr_mod) cur_lr -= lr_mod;
    if (total > 0) load_step(cur_lr, kk, vv, g, beta);
    for (unsigned p = 0; p < total; ++p) {
        if (p == np && (int)np > store_above) {
#pragma unroll
            for (int j = 0; j < V_PER_WARP; ++j) {
                *reinterpret_cast<float4*>(state_in + sbase + (size_t)(row0 + j) * DK + lane * 4) =
                    make_float4(s[j][0], s[j][1], s[j][2], s[j][3]);
            }
        }
        unsigned next_lr = cur_lr + 1u;
        if (next_lr == lr_mod) next_lr = 0u;
        float nk[4], nv[V_PER_WARP], ng = 0.0f, nb = 0.0f;
        if (p + 1u < total) load_step(next_lr, nk, nv, ng, nb);
#pragma unroll
        for (int j = 0; j < V_PER_WARP; ++j) {
            float kv = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s[j][i] = s[j][i] * g;
                kv = kv + s[j][i] * kk[i];
            }
            kv = warp_sum(kv);
            const float delta = (vv[j] - kv) * beta;
#pragma unroll
            for (int i = 0; i < 4; ++i) s[j][i] = s[j][i] + kk[i] * delta;
        }
        if (p >= np) {
            const int r = (int)(p - np);
            const float4 q4 = *reinterpret_cast<const float4*>(qn + ((size_t)r * NK_ + hk) * DK + lane * 4);
            const float qq[4] = { q4.x, q4.y, q4.z, q4.w };
            float o4[V_PER_WARP];
#pragma unroll
            for (int j = 0; j < V_PER_WARP; ++j) {
                float o = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) o = o + s[j][i] * qq[i];
                o4[j] = bf(warp_sum(o));
            }
            if (lane == 0) {
                float* yp = ys_out + ((size_t)r * NV_ + hv) * DV + row0;
                if constexpr (V_PER_WARP == 4) *reinterpret_cast<float4*>(yp) = make_float4(o4[0], o4[1], o4[2], o4[3]);
                else if constexpr (V_PER_WARP == 2) *reinterpret_cast<float2*>(yp) = make_float2(o4[0], o4[1]);
                else yp[0] = o4[0];
            }
        }
        if (p + 1u < total) {
#pragma unroll
            for (int i = 0; i < 4; ++i) kk[i] = nk[i];
#pragma unroll
            for (int j = 0; j < V_PER_WARP; ++j) vv[j] = nv[j];
            g = ng;
            beta = nb;
            cur_lr = next_lr;
        }
    }
    gdn_grid_launch();
    if (state_out != nullptr) {
#pragma unroll
        for (int j = 0; j < V_PER_WARP; ++j) {
            *reinterpret_cast<float4*>(state_out + sbase + (size_t)(row0 + j) * DK + lane * 4) =
                make_float4(s[j][0], s[j][1], s[j][2], s[j][3]);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_rows_late(
        const float* __restrict__ qn, const float* __restrict__ log, const unsigned* __restrict__ ctl, int log_rows,
        int store_above, float* state_in, float* state_out, int rows, float* __restrict__ ys_out) {
    gdn_rows_late<16, 32, 4>(qn, log, ctl, log_rows, store_above, state_in, state_out, rows, ys_out);
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_rows_late_h8(
        const float* __restrict__ qn, const float* __restrict__ log, const unsigned* __restrict__ ctl, int log_rows,
        int store_above, float* state_in, float* state_out, int rows, float* __restrict__ ys_out) {
    gdn_rows_late<8, 16, 4>(qn, log, ctl, log_rows, store_above, state_in, state_out, rows, ys_out);
}

extern "C" __global__ void __launch_bounds__(32, 16) fn_gdn_rows_late_h4(
        const float* __restrict__ qn, const float* __restrict__ log, const unsigned* __restrict__ ctl, int log_rows,
        int store_above, float* state_in, float* state_out, int rows, float* __restrict__ ys_out) {
    gdn_rows_late<4, 8, 1, 1>(qn, log, ctl, log_rows, store_above, state_in, state_out, rows, ys_out);
}

// A rolled-back lane's conv windows and n-gram tail in one launch: each window is its copy moved on by `keep` rows.
namespace fn_roll {
constexpr int MAXJ = 40;
struct Job {
    __nv_bfloat16* win;
    const __nv_bfloat16* hist;
    const __nv_bfloat16* rows;
    long long stride;
    int taps, c;
};
struct Jobs {
    Job j[MAXJ];
    int n;
};
}  // namespace fn_roll

extern "C" __global__ void fn_late_roll(const fn_roll::Jobs t, int keep) {
    const fn_roll::Job& j = t.j[blockIdx.y];
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= j.c) return;
    for (int r = 0; r < j.taps; ++r) {
        const int src = r + keep;  // row src of [window (taps rows); the pass's rows]
        j.win[(long long)r * j.c + ch] = src < j.taps ? j.hist[(long long)src * j.c + ch] : j.rows[(long long)(src - j.taps) * j.stride + ch];
    }
}

// A shared pass's lanes, one launch a DeltaNet step: fn_gdn_lanes_keep / front / chain / shift.
#include "flashnext_gdn_lanes.cuh"

// fn_gdn_rows and fn_gdn_rows_to on one rank's 8 key and 24 value heads.
extern "C" __global__ void __launch_bounds__(128) fn_gdn_rows_h8(
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
        const float* __restrict__ gb, float* state, int rows, float* __restrict__ ys_out) {
    gdn_rows<8, 16>(qn, kn, v, gb, state, state, rows, ys_out);
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_rows_to_h8(
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
        const float* __restrict__ gb, const float* state_in, float* state_out, int rows, float* __restrict__ ys_out) {
    gdn_rows<8, 16>(qn, kn, v, gb, state_in, state_out, rows, ys_out);
}

extern "C" __global__ void __launch_bounds__(32) fn_gdn_rows_h4(
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
        const float* __restrict__ gb, float* state, int rows, float* __restrict__ ys_out) {
    gdn_rows<4, 8, 1, 1>(qn, kn, v, gb, state, state, rows, ys_out);
}

extern "C" __global__ void __launch_bounds__(32) fn_gdn_rows_to_h4(
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
        const float* __restrict__ gb, const float* state_in, float* state_out, int rows, float* __restrict__ ys_out) {
    gdn_rows<4, 8, 1, 1>(qn, kn, v, gb, state_in, state_out, rows, ys_out);
}

static __device__ __forceinline__ float load_ys(const float* p, size_t i) { return p[i]; }
static __device__ __forceinline__ float load_ys(const __nv_bfloat16* p, size_t i) { return __bfloat162float(p[i]); }

template <int NK, int NV, typename Yt, bool FUSE_SHIFT = false, bool FUSE_FP8Q = false>
static __device__ __forceinline__ void gdn_norm(
        const Yt* __restrict__ ys_in, const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ norm_w,
        float eps, __nv_bfloat16* __restrict__ out, float* __restrict__ xs,
        __nv_bfloat16* __restrict__ conv = nullptr, uint8_t* __restrict__ out_q = nullptr,
        float* __restrict__ out_s = nullptr) {
    using namespace fn_gdn;
    constexpr int C = G<NK, NV>::C, PW = G<NK, NV>::PW;
    const int r = blockIdx.x, hv = blockIdx.y, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    __shared__ float ys[DV];
    __shared__ float rinv;
    gdn_grid_launch();
    const float nw = __bfloat162float(norm_w[t]);
    const float z = __bfloat162float(P[(size_t)r * PW + C + hv * DV + t]);
    gdn_grid_wait();
    ys[t] = load_ys(ys_in, ((size_t)r * NV + hv) * DV + t);
    __syncthreads();
    if (warp == 0) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float y = ys[lane * 4 + i];
            ss = ss + y * y;
        }
        ss = warp_sum(ss);
        if (lane == 0) rinv = rsqrtf(ss * (1.0f / (float)DV) + eps);
    }
    __syncthreads();
    const float yn = bf(bf(ys[t] * rinv) * nw);
    const float o = bf(yn * __fdividef(1.0f, 1.0f + __expf(-z)));
    if (out != nullptr) out[(size_t)r * NV * DV + hv * DV + t] = __float2bfloat16_rn(o);
    if constexpr (FUSE_FP8Q) {
#if __CUDA_ARCH__ >= 890
        if (out_q != nullptr) {
            __shared__ float wmax[4];
            float am = fabsf(o);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
            if (lane == 0) wmax[warp] = am;
            __syncthreads();
            const int g = t >> 6;
            const float am64 = fmaxf(wmax[g * 2], wmax[g * 2 + 1]);
            const float inv = am64 > 0.0f ? __fdividef(448.0f, am64) : 0.0f;
            uint16_t e2;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e2) : "f"(o * inv), "f"(0.0f));
            uint8_t* sq = reinterpret_cast<uint8_t*>(ys);
            sq[t] = static_cast<uint8_t>(e2 & 0xFFu);
            __syncthreads();
            if (t < 32) {
                const int gg = t >> 4, chunk = (t >> 2) & 3, pair = t & 3;
                const int base = gg * 64 + chunk * 16;
                const uint32_t packed = static_cast<uint32_t>(sq[base + 2 * pair]) |
                                        (static_cast<uint32_t>(sq[base + 2 * pair + 1]) << 8) |
                                        (static_cast<uint32_t>(sq[base + 8 + 2 * pair]) << 16) |
                                        (static_cast<uint32_t>(sq[base + 8 + 2 * pair + 1]) << 24);
                reinterpret_cast<uint32_t*>(out_q + (size_t)r * (NV * DV) + hv * DV)[t] = packed;
            }
            if (t < 2) {
                const float am_t = fmaxf(wmax[t * 2], wmax[t * 2 + 1]);
                out_s[(size_t)(hv * 2 + t) * gridDim.x + r] = am_t * (1.0f / 448.0f);
            }
        }
#endif
    }
    if (xs) {
        const float gs = warp_sum(o);
        if (lane == 0) xs[(size_t)r * (NV * DV / 32) + hv * (DV / 32) + warp] = gs;
    }
    if constexpr (FUSE_SHIFT) {
        // Fused 3-tap conv shift on r==0 (eliminates 30 fn_shift_window launches/step & repairs gdn_norm -> out_proj PDL!).
        if (r == 0 && conv != nullptr) {
            const int rows = (int)gridDim.x;
            constexpr int KEEP = TAPS - 1;
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int c = (pass * NV + hv) * DV + t;
                if (rows >= KEEP) {
                    conv[(size_t)0 * C + c] = P[(size_t)(rows - 3) * PW + c];
                    conv[(size_t)1 * C + c] = P[(size_t)(rows - 2) * PW + c];
                    conv[(size_t)2 * C + c] = P[(size_t)(rows - 1) * PW + c];
                } else if (rows == 2) {
                    const __nv_bfloat16 o0 = conv[(size_t)2 * C + c];
                    conv[(size_t)0 * C + c] = o0;
                    conv[(size_t)1 * C + c] = P[(size_t)0 * PW + c];
                    conv[(size_t)2 * C + c] = P[(size_t)1 * PW + c];
                } else {
                    const __nv_bfloat16 o0 = conv[(size_t)1 * C + c];
                    const __nv_bfloat16 o1 = conv[(size_t)2 * C + c];
                    conv[(size_t)0 * C + c] = o0;
                    conv[(size_t)1 * C + c] = o1;
                    conv[(size_t)2 * C + c] = P[(size_t)0 * PW + c];
                }
            }
        }
    }
}

// Fused multi-lane fn_gdn_norm + fn_gdn_lanes_shift_tab: saves 30 launches/step on CONC_4/CONC_8 & repairs chain->norm->out_proj PDL!
template <int NK, int NV>
static __device__ __forceinline__ void gdn_norm_lanes_shift_tab(
        const float* __restrict__ ys_in, const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ norm_w,
        float eps, __nv_bfloat16* __restrict__ out, float* __restrict__ xs, const fn_lanes::Lanes* __restrict__ tp) {
    using namespace fn_gdn;
    constexpr int C = G<NK, NV>::C, PW = G<NK, NV>::PW;
    const int r = blockIdx.x, hv = blockIdx.y, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    __shared__ float ys[DV];
    __shared__ float rinv;
    gdn_grid_launch();
    const float nw = __bfloat162float(norm_w[t]);
    const float z = __bfloat162float(P[(size_t)r * PW + C + hv * DV + t]);
    gdn_grid_wait();
    ys[t] = ys_in[((size_t)r * NV + hv) * DV + t];
    __syncthreads();
    if (warp == 0) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float y = ys[lane * 4 + i];
            ss = ss + y * y;
        }
        ss = warp_sum(ss);
        if (lane == 0) rinv = rsqrtf(ss * (1.0f / (float)DV) + eps);
    }
    __syncthreads();
    const float yn = bf(bf(ys[t] * rinv) * nw);
    const float o = bf(yn * __fdividef(1.0f, 1.0f + __expf(-z)));
    out[(size_t)r * NV * DV + hv * DV + t] = __float2bfloat16_rn(o);
    if (xs) {
        const float gs = warp_sum(o);
        if (lane == 0) xs[(size_t)r * (NV * DV / 32) + hv * (DV / 32) + warp] = gs;
    }
    // Shift lane r's conv window in parallel across lanes (r < tp->n, 1 CTA per (lane, hv), 2 passes cover all C channels!).
    if (r < tp->n) {
        const fn_lanes::Lane& l = tp->l[r];
        __nv_bfloat16* conv = l.conv;
        const __nv_bfloat16* lp = l.proj;
        const int rows = l.rows;
        constexpr int KEEP = TAPS - 1;
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int c = (pass * NV + hv) * DV + t;
            if (rows >= KEEP) {
                conv[(size_t)0 * C + c] = lp[(size_t)(rows - 3) * PW + c];
                conv[(size_t)1 * C + c] = lp[(size_t)(rows - 2) * PW + c];
                conv[(size_t)2 * C + c] = lp[(size_t)(rows - 1) * PW + c];
            } else if (rows == 2) {
                const __nv_bfloat16 o0 = conv[(size_t)2 * C + c];
                conv[(size_t)0 * C + c] = o0;
                conv[(size_t)1 * C + c] = lp[(size_t)0 * PW + c];
                conv[(size_t)2 * C + c] = lp[(size_t)1 * PW + c];
            } else {
                const __nv_bfloat16 o0 = conv[(size_t)1 * C + c];
                const __nv_bfloat16 o1 = conv[(size_t)2 * C + c];
                conv[(size_t)0 * C + c] = o0;
                conv[(size_t)1 * C + c] = o1;
                conv[(size_t)2 * C + c] = lp[(size_t)0 * PW + c];
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_norm_lanes_shift_tab(
        const float* __restrict__ ys_in, const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ norm_w,
        float eps, __nv_bfloat16* __restrict__ out, float* __restrict__ xs, const fn_lanes::Lanes* __restrict__ tp) {
    gdn_norm_lanes_shift_tab<16, 32>(ys_in, P, norm_w, eps, out, xs, tp);
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_norm_lanes_shift_tab_h8(
        const float* __restrict__ ys_in, const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ norm_w,
        float eps, __nv_bfloat16* __restrict__ out, float* __restrict__ xs, const fn_lanes::Lanes* __restrict__ tp) {
    gdn_norm_lanes_shift_tab<8, 16>(ys_in, P, norm_w, eps, out, xs, tp);
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_norm_lanes_shift_tab_h4(
        const float* __restrict__ ys_in, const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ norm_w,
        float eps, __nv_bfloat16* __restrict__ out, float* __restrict__ xs, const fn_lanes::Lanes* __restrict__ tp) {
    gdn_norm_lanes_shift_tab<4, 8>(ys_in, P, norm_w, eps, out, xs, tp);
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_norm_bf16_shift(
        const __nv_bfloat16* __restrict__ ys_in, const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ norm_w,
        float eps, __nv_bfloat16* __restrict__ out, float* __restrict__ xs, __nv_bfloat16* __restrict__ conv,
        uint8_t* __restrict__ out_q, float* __restrict__ out_s) {
    gdn_norm<16, 32, __nv_bfloat16, true, true>(ys_in, P, norm_w, eps, out, xs, conv, out_q, out_s);
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_norm_shift(
        const float* __restrict__ ys_in, const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ norm_w,
        float eps, __nv_bfloat16* __restrict__ out, float* __restrict__ xs, __nv_bfloat16* __restrict__ conv) {
    gdn_norm<16, 32, float, true>(ys_in, P, norm_w, eps, out, xs, conv);
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_norm_shift_h8(
        const float* __restrict__ ys_in, const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ norm_w,
        float eps, __nv_bfloat16* __restrict__ out, float* __restrict__ xs, __nv_bfloat16* __restrict__ conv) {
    gdn_norm<8, 16, float, true>(ys_in, P, norm_w, eps, out, xs, conv);
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_norm_shift_h4(
        const float* __restrict__ ys_in, const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ norm_w,
        float eps, __nv_bfloat16* __restrict__ out, float* __restrict__ xs, __nv_bfloat16* __restrict__ conv) {
    gdn_norm<4, 8, float, true>(ys_in, P, norm_w, eps, out, xs, conv);
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_norm(
        const float* __restrict__ ys_in, const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ norm_w,
        float eps, __nv_bfloat16* __restrict__ out, float* __restrict__ xs) {
    gdn_norm<16, 32>(ys_in, P, norm_w, eps, out, xs);
}

// fn_gdn_norm on one rank's half/quarter heads.
extern "C" __global__ void __launch_bounds__(128) fn_gdn_norm_h8(
        const float* __restrict__ ys_in, const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ norm_w,
        float eps, __nv_bfloat16* __restrict__ out, float* __restrict__ xs) {
    gdn_norm<8, 16>(ys_in, P, norm_w, eps, out, xs);
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_norm_h4(
        const float* __restrict__ ys_in, const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ norm_w,
        float eps, __nv_bfloat16* __restrict__ out, float* __restrict__ xs) {
    gdn_norm<4, 8>(ys_in, P, norm_w, eps, out, xs);
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_norm_bf16(
        const __nv_bfloat16* __restrict__ ys_in, const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ norm_w,
        float eps, __nv_bfloat16* __restrict__ out, float* __restrict__ xs) {
    gdn_norm<16, 32>(ys_in, P, norm_w, eps, out, xs);
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_norm_bf16_h8(
        const __nv_bfloat16* __restrict__ ys_in, const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ norm_w,
        float eps, __nv_bfloat16* __restrict__ out, float* __restrict__ xs) {
    gdn_norm<8, 16>(ys_in, P, norm_w, eps, out, xs);
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_norm_bf16_h4(
        const __nv_bfloat16* __restrict__ ys_in, const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ norm_w,
        float eps, __nv_bfloat16* __restrict__ out, float* __restrict__ xs) {
    gdn_norm<4, 8>(ys_in, P, norm_w, eps, out, xs);
}

// ---- sparse attention (QSA): each row's blocks ----------------------------------------------------------------------

// attention._select's order-preserving key of a block score: negative floats flipped, positive ones topped.
__device__ __forceinline__ uint32_t fn_qsa_key(float v) {
    const uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// An inclusive block-wide sum of one int a thread (blockDim.x a multiple of 32, at most 1024); *total gets the sum.
__device__ __forceinline__ int fn_block_scan(int v, int* warp_sums, int* total) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    for (int o = 1; o < 32; o <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += n;
    }
    if (lane == 31) warp_sums[warp] = v;
    __syncthreads();
    if (warp == 0) {
        int w = lane < warps ? warp_sums[lane] : 0;
        for (int o = 1; o < 32; o <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, w, o);
            if (lane >= o) w += n;
        }
        if (lane < warps) warp_sums[lane] = w;
    }
    __syncthreads();
    if (warp > 0) v += warp_sums[warp - 1];
    *total = warp_sums[warps - 1];
    __syncthreads();
    return v;
}

// A radix pass's cut by one warp (8 bins a lane): the highest bin whose suffix sum reaches need, and how many it gives.
__device__ __forceinline__ void fn_qsa_bin_cut(const int* hist, int need, uint32_t cut, int shift, uint32_t* cut_s, int* need_s) {
    const int lane = threadIdx.x & 31;
    int c[8], local = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        c[j] = hist[lane * 8 + j];
        local += c[j];
    }
    int above = local;  // the bins of this lane and every lane above it
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_down_sync(0xffffffffu, above, o);
        if (lane + o < 32) above += v;
    }
    above -= local;
    int best = -1, rest = 0, s = above;  // s = S[d + 1] as d walks down the lane's bins
#pragma unroll
    for (int j = 7; j >= 0; --j) {
        const int d = lane * 8 + j;
        if (best < 0 && d >= 1 && s + c[j] >= need) {
            best = d;
            rest = need - s;
        }
        s += c[j];
    }
    const int top_d = __reduce_max_sync(0xffffffffu, best);
    if (top_d < 0) {  // no bin from 1 up reaches it: bin 0, need - S[1]
        const int s1 = __shfl_sync(0xffffffffu, s - c[0], 0);
        if (lane == 0) {
            *need_s = need - s1;
            *cut_s = cut;
        }
    } else if (best == top_d) {
        *need_s = rest;
        *cut_s = cut | (static_cast<uint32_t>(top_d) << shift);
    }
}

// attention._select and _select_tiles, a row a block: a row past `top` complete blocks lists the best, then its tail.
__device__ __forceinline__ void fn_qsa_select_body(const float* __restrict__ sc, const int* __restrict__ pos0,
                                                   int* __restrict__ ids, int* __restrict__ nkr, int* __restrict__ spr,
                                                   int nb, int idw, int top, int ratio) {
    __shared__ int hist[256];
    __shared__ int warp_sums[32];
    __shared__ uint32_t cut_s;
    __shared__ int need_s;
    const int r = blockIdx.x;
    const int end = *pos0 + r + 1;
    const int complete = end / ratio;
    if (complete <= top) {
        if (threadIdx.x == 0) {
            nkr[r] = end;
            spr[r] = 0;
        }
        return;
    }
    const float* row = sc + static_cast<long long>(r) * nb;
    int* out = ids + static_cast<long long>(r) * idw;
    uint32_t cut = 0;
    int need = top;
    const int lane = threadIdx.x & 31;
    const int warps = static_cast<int>(blockDim.x) >> 5, warp = threadIdx.x >> 5;
    const int steps = (complete + 32 * warps - 1) / (32 * warps);
    const int w0 = warp * steps * 32;
    const unsigned below = (1u << lane) - 1u;

    // Register-cache keys in 1 global read for contexts up to 32K (complete <= 8192 -> <= 8 keys/thread),
    // with warp-aggregated __match_any_sync SMEM histograms (cuts Pass-0 positive-float atomic contention up to 32x).
    constexpr int MAX_REG = 8;
    const bool cached = steps <= MAX_REG;
    uint32_t kcache[MAX_REG];
    if (cached) {
#pragma unroll
        for (int st = 0; st < MAX_REG; ++st) {
            const int b = w0 + st * 32 + lane;
            kcache[st] = (st < steps && b < complete) ? fn_qsa_key(row[b]) : 0u;
        }
    }

    for (int p = 0; p < 4; ++p) {
        const int shift = 24 - 8 * p;
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        if (cached) {
#pragma unroll
            for (int st = 0; st < MAX_REG; ++st) {
                if (st < steps) {
                    const int b = w0 + st * 32 + lane;
                    const uint32_t k = kcache[st];
                    const bool ok = (b < complete) && (p == 0 || (k >> (shift + 8)) == (cut >> (shift + 8)));
                    const unsigned vmask = __ballot_sync(0xffffffffu, ok);
                    if (ok) {
                        const int bin = (k >> shift) & 0xFF;
                        const unsigned mm = __match_any_sync(vmask, bin);
                        if (__ffs(mm) - 1 == lane) atomicAdd(&hist[bin], __popc(mm));
                    }
                }
            }
        } else {
            constexpr int U = 8;
            for (int b0 = 0; b0 < complete; b0 += U * blockDim.x) {
                float v[U];
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    const int b = b0 + u * blockDim.x + threadIdx.x;
                    v[u] = b < complete ? row[b] : 0.0f;
                }
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    const int b = b0 + u * blockDim.x + threadIdx.x;
                    const uint32_t k = fn_qsa_key(v[u]);
                    const bool ok = b < complete && (p == 0 || (k >> (shift + 8)) == (cut >> (shift + 8)));
                    const unsigned vmask = __ballot_sync(0xffffffffu, ok);
                    if (ok) {
                        const int bin = (k >> shift) & 0xFF;
                        const unsigned mm = __match_any_sync(vmask, bin);
                        if (__ffs(mm) - 1 == lane) atomicAdd(&hist[bin], __popc(mm));
                    }
                }
            }
        }
        __syncthreads();
        if (threadIdx.x < 32) fn_qsa_bin_cut(hist, need, cut, shift, &cut_s, &need_s);
        __syncthreads();
        cut = cut_s;
        need = need_s;
        __syncthreads();
    }
    // keys above the cut, then the first `need` equal ones in block order: a warp a run, ballots and two block scans
    int na = 0, ne = 0;
    if (cached) {
#pragma unroll
        for (int st = 0; st < MAX_REG; ++st) {
            if (st < steps) {
                const int b = w0 + st * 32 + lane;
                const uint32_t k = kcache[st];
                na += __popc(__ballot_sync(0xffffffffu, b < complete && k > cut));
                ne += __popc(__ballot_sync(0xffffffffu, b < complete && k == cut));
            }
        }
    } else {
        for (int st = 0; st < steps; ++st) {
            const int b = w0 + st * 32 + lane;
            const uint32_t k = b < complete ? fn_qsa_key(row[b]) : 0u;
            na += __popc(__ballot_sync(0xffffffffu, b < complete && k > cut));
            ne += __popc(__ballot_sync(0xffffffffu, b < complete && k == cut));
        }
    }
    int total = 0;
    const int eq_before = __shfl_sync(0xffffffffu, fn_block_scan(lane == 0 ? ne : 0, warp_sums, &total), 0) - ne;
    const int take = max(0, min(ne, need - eq_before));
    const int mine = na + take;
    int place = __shfl_sync(0xffffffffu, fn_block_scan(lane == 0 ? mine : 0, warp_sums, &total), 0) - mine;
    int eq_seen = 0;
    if (cached) {
#pragma unroll
        for (int st = 0; st < MAX_REG; ++st) {
            if (st < steps) {
                const int b = w0 + st * 32 + lane;
                const uint32_t k = kcache[st];
                const unsigned eq = __ballot_sync(0xffffffffu, b < complete && k == cut);
                const bool chosen = b < complete && (k > cut || (k == cut && eq_seen + __popc(eq & below) < take));
                const unsigned ch = __ballot_sync(0xffffffffu, chosen);
                if (chosen) {
                    const int at = place + __popc(ch & below);
                    if (ratio == 4) {
                        const int b4 = b * 4;
                        *reinterpret_cast<int4*>(out + at * 4) = make_int4(b4, b4 + 1, b4 + 2, b4 + 3);
                    } else {
                        for (int j = 0; j < ratio; ++j) out[at * ratio + j] = b * ratio + j;
                    }
                }
                place += __popc(ch);
                eq_seen += __popc(eq);
            }
        }
    } else {
        for (int st = 0; st < steps; ++st) {
            const int b = w0 + st * 32 + lane;
            const uint32_t k = b < complete ? fn_qsa_key(row[b]) : 0u;
            const unsigned eq = __ballot_sync(0xffffffffu, b < complete && k == cut);
            const bool chosen = b < complete && (k > cut || (k == cut && eq_seen + __popc(eq & below) < take));
            const unsigned ch = __ballot_sync(0xffffffffu, chosen);
            if (chosen) {
                const int at = place + __popc(ch & below);
                if (ratio == 4) {
                    const int b4 = b * 4;
                    *reinterpret_cast<int4*>(out + at * 4) = make_int4(b4, b4 + 1, b4 + 2, b4 + 3);
                } else {
                    for (int j = 0; j < ratio; ++j) out[at * ratio + j] = b * ratio + j;
                }
            }
            place += __popc(ch);
            eq_seen += __popc(eq);
        }
    }
    if (threadIdx.x < ratio) {
        const int tail = ratio * complete + threadIdx.x;
        if (tail < end) out[top * ratio + threadIdx.x] = tail;
    }
    if (threadIdx.x == 0) {
        nkr[r] = top * ratio + end - ratio * complete;
        spr[r] = 1;
    }
}

extern "C" __global__ void __launch_bounds__(1024) fn_qsa_select(const float* __restrict__ sc,
                                                                 const int* __restrict__ pos0, int* __restrict__ ids,
                                                                 int* __restrict__ nkr, int* __restrict__ spr, int nb,
                                                                 int idw, int top, int ratio) {
    fn_qsa_select_body(sc, pos0, ids, nkr, spr, nb, idw, top, ratio);
}

// fn_qsa_select over a shared round's rows in one launch: each row reads its lane's position from LI.
extern "C" __global__ void __launch_bounds__(1024) fn_qsa_select_lanes(const float* __restrict__ sc,
                                                                       const int* __restrict__ LI, int* __restrict__ ids,
                                                                       int* __restrict__ nkr, int* __restrict__ spr, int nb,
                                                                       int idw, int top, int ratio) {
    constexpr int MAX = 32;
    fn_qsa_select_body(sc, LI + LI[4 * MAX + blockIdx.x], ids, nkr, spr, nb, idw, top, ratio);
}

// Multi-CTA exact long-context QSA selector (12-bit 4096-bin histogram, dynamic TILES, vectorized float4 loads,
// CTA-local SMEM compaction, skip-Pass-0 + 512t warp-shuffle bitonic sort, graph-capturable, 0 extra VRAM).
namespace fn_qsa_long {
constexpr int BINS = 4096;
constexpr int MAX_ABOVE = 512;
constexpr int MAX_EQ = 8192;

static __device__ __forceinline__ int top12_bin(uint32_t k) {
    return (k >= 0x80000000u) ? static_cast<int>((k >> 19) & 0xFFFu) : 0;
}

static __device__ __forceinline__ const int* row_pos_ptr(const int* pos_or_li, int is_lanes, int r) {
    return is_lanes ? (pos_or_li + pos_or_li[4 * 32 + r]) : pos_or_li;
}
}  // namespace fn_qsa_long

// Stage 1: `tiles` CTAs/row 12-bit (4096-bin) histogram over SC[r, 0..complete) with sparse non-zero L2 atomic flush!
// Reduces global histogram traffic 16x-128x (fits 100% in L2) vs per-tile [rows, tiles, 4096] buffers.
extern "C" __global__ void __launch_bounds__(256)
fn_qsa_sel_hist(const float* __restrict__ sc, const int* __restrict__ pos_or_li, int is_lanes,
                int* __restrict__ hist_out, uint32_t* __restrict__ meta, int nb, int top, int ratio, int tiles) {
    using namespace fn_qsa_long;
    const int tile = blockIdx.x, r = blockIdx.y, tid = threadIdx.x, lane = tid & 31;
    fn_gdn::gdn_grid_wait();
    const int pos0 = *row_pos_ptr(pos_or_li, is_lanes, r);
    const int complete = (pos0 + r + 1) / ratio;
    if (complete <= top) return;

    __shared__ int sh[BINS];
#pragma unroll
    for (int i = tid; i < BINS; i += 256) sh[i] = 0;
    __syncthreads();

    const int per = ((complete + tiles - 1) / tiles + 3) & ~3;  // 4-aligned for 128-bit float4 loads
    const int b0 = tile * per;
    const int b1 = min(complete, b0 + per);
    const float* row = sc + static_cast<long long>(r) * nb;
    const int b1_vec = b1 & ~3;
    for (int base_b = b0; base_b < b1_vec; base_b += 256 * 4) {
        const int b = base_b + tid * 4;
        const bool ok = b + 3 < b1_vec;
        const unsigned vmask = __ballot_sync(0xffffffffu, ok);
        if (ok) {
            const float4 v = *reinterpret_cast<const float4*>(row + b);
            const int bins[4] = {
                top12_bin(fn_qsa_key(v.x)),
                top12_bin(fn_qsa_key(v.y)),
                top12_bin(fn_qsa_key(v.z)),
                top12_bin(fn_qsa_key(v.w)),
            };
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const unsigned mm = __match_any_sync(vmask, bins[u]);
                if (__ffs(mm) - 1 == lane) atomicAdd(&sh[bins[u]], __popc(mm));
            }
        }
    }
    if (b1_vec < b1) {
        const int b = b1_vec + tid;
        if (b < b1) atomicAdd(&sh[top12_bin(fn_qsa_key(row[b]))], 1);
    }
    __syncthreads();
    fn_gdn::gdn_grid_launch();
    int* dst = hist_out + static_cast<size_t>(r) * BINS;
#pragma unroll
    for (int i = tid; i < BINS; i += 256) {
        const int v = sh[i];
        if (v != 0) atomicAdd(&dst[i], v);
    }
}

// Stage 2: 1 CTA/row reads single L2-resident 4096-bin histogram -> exact 12-bit cutoff bin (16x-128x fewer reads!).
extern "C" __global__ void __launch_bounds__(256)
fn_qsa_sel_cut(const int* __restrict__ pos_or_li, int is_lanes, const int* __restrict__ hist_in,
               uint32_t* __restrict__ meta, int top, int ratio, int tiles) {
    using namespace fn_qsa_long;
    (void)tiles;
    const int r = blockIdx.x, tid = threadIdx.x;
    fn_gdn::gdn_grid_wait();
    const int pos0 = *row_pos_ptr(pos_or_li, is_lanes, r);
    const int complete = (pos0 + r + 1) / ratio;
    if (complete <= top) return;

    __shared__ int sh[BINS];
    __shared__ int warp_tot[8];
    const int* hbase = hist_in + static_cast<size_t>(r) * BINS;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int bin = j * 256 + tid;
        sh[bin] = hbase[bin];
    }
    __syncthreads();

    // 8-warp parallel descending suffix scan over 4096 bins (16 bins/thread).
    const int lane = tid & 31, warp = tid >> 5;
    const int hi_bin = (BINS - 1) - tid * 16;
    int c[16], local = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        c[j] = sh[hi_bin - j];
        local += c[j];
    }
    int s = local;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, s, off);
        if (lane >= off) s += n;
    }
    if (lane == 31) warp_tot[warp] = s;
    __syncthreads();
    if (warp == 0) {
        int w = (lane < 8) ? warp_tot[lane] : 0;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, w, off);
            if (lane >= off) w += n;
        }
        if (lane < 8) warp_tot[lane] = w;
    }
    __syncthreads();
    const int wbase = (warp > 0) ? warp_tot[warp - 1] : 0;
    const int incl = wbase + s;
    const int excl = incl - local;
    fn_gdn::gdn_grid_launch();
    if (excl < top && (incl >= top || tid == 255)) {
        int acc = excl;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (acc + c[j] >= top || (tid == 255 && j == 15)) {
                meta[r * 4 + 0] = static_cast<uint32_t>(hi_bin - j);
                meta[r * 4 + 1] = static_cast<uint32_t>(acc);
                break;
            }
            acc += c[j];
        }
    }
}

// Stage 3: `tiles` CTAs/row compact strictly-above block IDs and boundary-bin (key, block_id) pairs
// via CTA-local SMEM staging buffers (10 KiB SMEM -> 1 global atomicAdd per CTA vs per-warp hammering at 128K-1M!).
extern "C" __global__ void __launch_bounds__(256)
fn_qsa_sel_compact(const float* __restrict__ sc, const int* __restrict__ pos_or_li, int is_lanes,
                   uint32_t* __restrict__ meta, int* __restrict__ above_b, uint32_t* __restrict__ eq_k,
                   int* __restrict__ eq_b, int nb, int top, int ratio, int tiles) {
    using namespace fn_qsa_long;
    const int tile = blockIdx.x, r = blockIdx.y, tid = threadIdx.x, lane = tid & 31;
    fn_gdn::gdn_grid_wait();
    const int pos0 = *row_pos_ptr(pos_or_li, is_lanes, r);
    const int complete = (pos0 + r + 1) / ratio;
    if (complete <= top) return;

    __shared__ int s_ab[512];
    __shared__ uint32_t s_ek[1024];
    __shared__ int s_eb[1024];
    __shared__ uint32_t s_ab_n, s_eq_n, s_ab_base, s_eq_base;
    if (tid == 0) {
        s_ab_n = 0u;
        s_eq_n = 0u;
    }
    __syncthreads();

    const int cut_bin = static_cast<int>(meta[r * 4 + 0]);
    const int per = ((complete + tiles - 1) / tiles + 3) & ~3;
    const int b0 = tile * per;
    const int b1 = min(complete, b0 + per);
    const float* row = sc + static_cast<long long>(r) * nb;
    int* ab_out = above_b + static_cast<size_t>(r) * MAX_ABOVE;
    uint32_t* ek_out = eq_k + static_cast<size_t>(r) * MAX_EQ;
    int* eb_out = eq_b + static_cast<size_t>(r) * MAX_EQ;
    const unsigned below = (1u << lane) - 1u;

    auto emit_one = [&](bool ok, int b, uint32_t k) {
        const int bin = ok ? top12_bin(k) : -1;
        const bool is_ab = ok && (bin > cut_bin);
        const bool is_eq = ok && (bin == cut_bin);
        const unsigned mab = __ballot_sync(0xffffffffu, is_ab);
        if (mab) {
            const int leader = __ffs(mab) - 1;
            uint32_t pos = 0;
            if (lane == leader) pos = atomicAdd(&s_ab_n, static_cast<uint32_t>(__popc(mab)));
            pos = __shfl_sync(0xffffffffu, pos, leader);
            if (is_ab) {
                const uint32_t idx = pos + static_cast<uint32_t>(__popc(mab & below));
                if (idx < 512u) {
                    s_ab[idx] = b;
                } else {
                    const uint32_t gidx = atomicAdd(&meta[r * 4 + 2], 1u);
                    if (gidx < MAX_ABOVE) ab_out[gidx] = b;
                }
            }
        }
        const unsigned meq = __ballot_sync(0xffffffffu, is_eq);
        if (meq) {
            const int leader = __ffs(meq) - 1;
            uint32_t pos = 0;
            if (lane == leader) pos = atomicAdd(&s_eq_n, static_cast<uint32_t>(__popc(meq)));
            pos = __shfl_sync(0xffffffffu, pos, leader);
            if (is_eq) {
                const uint32_t idx = pos + static_cast<uint32_t>(__popc(meq & below));
                if (idx < 1024u) {
                    s_ek[idx] = k;
                    s_eb[idx] = b;
                } else {
                    const uint32_t gidx = atomicAdd(&meta[r * 4 + 3], 1u);
                    if (gidx < MAX_EQ) {
                        ek_out[gidx] = k;
                        eb_out[gidx] = b;
                    }
                }
            }
        }
    };

    const int b1_vec = b1 & ~3;
    const float cut_f = (cut_bin > 0) ? __uint_as_float(static_cast<uint32_t>(cut_bin) << 19) : -INFINITY;
    for (int base_b = b0; base_b < b1_vec; base_b += 256 * 4) {
        const int b = base_b + tid * 4;
        const bool ok = b + 3 < b1_vec;
        const float4 v = ok ? *reinterpret_cast<const float4*>(row + b) : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        const float m4 = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
        if (__any_sync(0xffffffffu, cut_bin == 0 || m4 >= cut_f)) {
            emit_one(ok, b + 0, ok ? fn_qsa_key(v.x) : 0u);
            emit_one(ok, b + 1, ok ? fn_qsa_key(v.y) : 0u);
            emit_one(ok, b + 2, ok ? fn_qsa_key(v.z) : 0u);
            emit_one(ok, b + 3, ok ? fn_qsa_key(v.w) : 0u);
        }
    }
    if (b1_vec < b1) {
        const int b = b1_vec + tid;
        const bool ok = b < b1;
        emit_one(ok, b, ok ? fn_qsa_key(row[b]) : 0u);
    }
    __syncthreads();
    const uint32_t ab_n = min(s_ab_n, 512u);
    const uint32_t eq_n = min(s_eq_n, 1024u);
    if (tid == 0) {
        s_ab_base = ab_n ? atomicAdd(&meta[r * 4 + 2], ab_n) : 0u;
        s_eq_base = eq_n ? atomicAdd(&meta[r * 4 + 3], eq_n) : 0u;
    }
    __syncthreads();
    for (uint32_t i = static_cast<uint32_t>(tid); i < ab_n; i += 256u) {
        const uint32_t gidx = s_ab_base + i;
        if (gidx < MAX_ABOVE) ab_out[gidx] = s_ab[i];
    }
    for (uint32_t i = static_cast<uint32_t>(tid); i < eq_n; i += 256u) {
        const uint32_t gidx = s_eq_base + i;
        if (gidx < MAX_EQ) {
            ek_out[gidx] = s_ek[i];
            eb_out[gidx] = s_eb[i];
        }
    }
    fn_gdn::gdn_grid_launch();
}

// Stage 4: 1 CTA/row (512t) refine boundary bin (skipping Pass 0 when cut_bin > 0!), warp-shuffle bitonic sort, emit ids.
extern "C" __global__ void __launch_bounds__(512)
fn_qsa_sel_finish(const float* __restrict__ sc, const int* __restrict__ pos_or_li, int is_lanes,
                  const uint32_t* __restrict__ meta, const int* __restrict__ above_b,
                  const uint32_t* __restrict__ eq_k, const int* __restrict__ eq_b,
                  int* __restrict__ ids, int* __restrict__ nkr, int* __restrict__ spr,
                  int nb, int idw, int top, int ratio) {
    using namespace fn_qsa_long;
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
    fn_gdn::gdn_grid_wait();
    const int* pos_ptr = row_pos_ptr(pos_or_li, is_lanes, r);
    const int end = *pos_ptr + r + 1;
    const int complete = end / ratio;
    if (complete <= top) {
        if (tid == 0) {
            nkr[r] = end;
            spr[r] = 0;
        }
        return;
    }

    const int cut_bin = static_cast<int>(meta[r * 4 + 0]);
    const int above_cnt = static_cast<int>(meta[r * 4 + 2]);
    const int eq_cnt = static_cast<int>(meta[r * 4 + 3]);
    if (top != 512 || above_cnt > top || eq_cnt > MAX_EQ || above_cnt + eq_cnt < top) {
        fn_qsa_select_body(sc, pos_ptr, ids, nkr, spr, nb, idw, top, ratio);
        return;
    }

    __shared__ int hist[256];
    __shared__ int chosen[512];
    __shared__ uint32_t cut_s;
    __shared__ int need_s;
    __shared__ int out_cnt;

    const int* ab_in = above_b + static_cast<size_t>(r) * MAX_ABOVE;
    const uint32_t* ek_in = eq_k + static_cast<size_t>(r) * MAX_EQ;
    const int* eb_in = eq_b + static_cast<size_t>(r) * MAX_EQ;

    if (tid < above_cnt) chosen[tid] = ab_in[tid];
    if (tid == 0) out_cnt = above_cnt;

    // 3-pass (skip dead Pass 0 when cut_bin > 0!) or 4-pass 8-bit exact descending radix threshold over eq_k[0..eq_cnt).
    uint32_t cut = (cut_bin > 0) ? ((0x80000000u | (static_cast<uint32_t>(cut_bin) << 19)) & 0xFF000000u) : 0u;
    const int p_start = (cut_bin > 0) ? 1 : 0;
    int need = top - above_cnt;
    if (need > 0) {
        for (int p = p_start; p < 4; ++p) {
            const int shift = 24 - 8 * p;
            if (tid < 256) hist[tid] = 0;
            __syncthreads();
            for (int i0 = 0; i0 < eq_cnt; i0 += 512) {
                const int i = i0 + tid;
                const bool in = i < eq_cnt;
                const uint32_t k = in ? ek_in[i] : 0u;
                const bool ok = in && (p == 0 || (k >> (shift + 8)) == (cut >> (shift + 8)));
                const unsigned vmask = __ballot_sync(0xffffffffu, ok);
                if (ok) {
                    const int bin = (k >> shift) & 0xFF;
                    const unsigned mm = __match_any_sync(vmask, bin);
                    if (__ffs(mm) - 1 == lane) atomicAdd(&hist[bin], __popc(mm));
                }
            }
            __syncthreads();
            if (tid < 32) fn_qsa_bin_cut(hist, need, cut, shift, &cut_s, &need_s);
            __syncthreads();
            cut = cut_s;
            need = need_s;
            __syncthreads();
        }
        for (int i = tid; i < eq_cnt; i += 512) {
            if (ek_in[i] > cut) {
                const int at = atomicAdd(&out_cnt, 1);
                if (at < 512) chosen[at] = eb_in[i];
            }
        }
        __syncthreads();
        const int need_ties = 512 - out_cnt;
        if (need_ties > 0) {
            uint32_t b_cut = 0;
            int rem = need_ties;
            for (int p = 0; p < 3; ++p) {
                const int shift = 16 - 8 * p;
                if (tid < 256) hist[tid] = 0;
                __syncthreads();
                for (int i0 = 0; i0 < eq_cnt; i0 += 512) {
                    const int i = i0 + tid;
                    const bool in = i < eq_cnt;
                    const bool ok = in && (ek_in[i] == cut) && (p == 0 || (static_cast<uint32_t>(eb_in[i]) >> (shift + 8)) == (b_cut >> (shift + 8)));
                    const unsigned vmask = __ballot_sync(0xffffffffu, ok);
                    if (ok) {
                        const int bin = (static_cast<uint32_t>(eb_in[i]) >> shift) & 0xFF;
                        const unsigned mm = __match_any_sync(vmask, bin);
                        if (__ffs(mm) - 1 == lane) atomicAdd(&hist[bin], __popc(mm));
                    }
                }
                __syncthreads();
                if (tid == 0) {
                    int cum = 0;
                    int b = 0;
                    for (; b < 255; ++b) {
                        if (cum + hist[b] >= rem) break;
                        cum += hist[b];
                    }
                    cut_s = b_cut | (static_cast<uint32_t>(b) << shift);
                    need_s = rem - cum;
                }
                __syncthreads();
                b_cut = cut_s;
                rem = need_s;
                __syncthreads();
            }
            for (int i = tid; i < eq_cnt; i += 512) {
                if (ek_in[i] == cut && static_cast<uint32_t>(eb_in[i]) <= b_cut) {
                    const int at = atomicAdd(&out_cnt, 1);
                    if (at < 512) chosen[at] = eb_in[i];
                }
            }
            __syncthreads();
        }
    } else {
        __syncthreads();
    }

    // 512-element Warp-Shuffle Bitonic Sort -> ascending block order (14 barriers vs 45!).
    auto warp_bitonic = [&](int& v, int k_size, int j_start) {
        const bool asc = ((tid & k_size) == 0);
#pragma unroll
        for (int j = j_start; j > 0; j >>= 1) {
            const int other = __shfl_xor_sync(0xffffffffu, v, j);
            const bool take_max = (asc == ((tid & j) != 0));
            v = take_max ? max(v, other) : min(v, other);
        }
    };
    int val = chosen[tid];
    warp_bitonic(val, 2, 1);
    warp_bitonic(val, 4, 2);
    warp_bitonic(val, 8, 4);
    warp_bitonic(val, 16, 8);
    warp_bitonic(val, 32, 16);
    chosen[tid] = val;
    __syncthreads();
    for (int k = 64; k <= 512; k <<= 1) {
        for (int j = k >> 1; j >= 32; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const int a = chosen[tid], b = chosen[ixj];
                const bool asc = ((tid & k) == 0);
                if ((asc && a > b) || (!asc && a < b)) {
                    chosen[tid] = b;
                    chosen[ixj] = a;
                }
            }
            __syncthreads();
        }
        val = chosen[tid];
        warp_bitonic(val, k, 16);
        if (k < 512) {
            chosen[tid] = val;
            __syncthreads();
        }
    }

    fn_gdn::gdn_grid_launch();
    int* out = ids + static_cast<long long>(r) * idw;
    if (ratio == 4) {
        const int b4 = val * 4;
        *reinterpret_cast<int4*>(out + tid * 4) = make_int4(b4, b4 + 1, b4 + 2, b4 + 3);
    } else {
        for (int j = 0; j < ratio; ++j) out[tid * ratio + j] = val * ratio + j;
    }
    if (tid < ratio) {
        const int tail = ratio * complete + tid;
        if (tail < end) out[top * ratio + tid] = tail;
    }
    if (tid == 0) {
        nkr[r] = top * ratio + end - ratio * complete;
        spr[r] = 1;
    }
}

// Training or a live pocket requests the ordered FP32 expert sum.
extern "C" __global__ void fn_moe_sum(const float* __restrict__ y, const float* __restrict__ wts, float* __restrict__ out,
                                      int d, int slots) {
    const int r = blockIdx.x, col = blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= d) return;
    float acc = 0.0f;
    for (int k = 0; k < slots; ++k)
        acc = __fmaf_rn(y[(static_cast<long long>(r) * slots + k) * d + col], wts[r * slots + k], acc);
    out[static_cast<long long>(r) * d + col] = acc;
}

// dst [rows, width] (rows dst_pitch apart) = the columns src [rows, width] (src_pitch apart), 16-bit values.
extern "C" __global__ void fn_copy_cols(const uint16_t* __restrict__ src, long long src_pitch, uint16_t* __restrict__ dst,
                                        long long dst_pitch, int width) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (col < width) dst[r * dst_pitch + col] = src[r * src_pitch + col];
}

// A rank's picks as its experts' ids: first..first+local-1 become 0..local-1, any other id (the shared slot too) local.
extern "C" __global__ void fn_ep_picks(const int* __restrict__ picks, int* __restrict__ out, int n, int first, int local) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int p = picks[i];
    out[i] = p >= first && p < first + local ? p - first : local;
}

// Convert FP32 -> BF16 (2 elements/thread) for half-bandwidth BF16 AllReduce in TP2/TP4.
extern "C" __global__ void fn_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i + 1 < n) {
        const float2 v = *reinterpret_cast<const float2*>(src + i);
        *reinterpret_cast<__nv_bfloat162*>(dst + i) = __floats2bfloat162_rn(v.x, v.y);
    } else if (i < n) {
        dst[i] = __float2bfloat16_rn(src[i]);
    }
}

// Convert BF16 -> FP32 (2 elements/thread) after BF16 AllReduce when FP32 branch buffer is expected.
extern "C" __global__ void fn_bf16_to_f32(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int n) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i + 1 < n) {
        const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + i));
        *reinterpret_cast<float2*>(dst + i) = v;
    } else if (i < n) {
        dst[i] = __bfloat162float(src[i]);
    }
}

// Unpack [world, rows, shard] gathered BF16 logits into [rows, world * shard] in one launch (2 elements/thread).
extern "C" __global__ void fn_unpack_head_gather(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst,
                                                 int world, int rows, int shard) {
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    const int r = blockIdx.y;
    const int rank = blockIdx.z;
    const long long dst_off = (static_cast<long long>(r) * world + rank) * shard + col;
    const long long src_off = (static_cast<long long>(rank) * rows + r) * shard + col;
    if (col + 1 < shard) {
        *reinterpret_cast<uint32_t*>(dst + dst_off) = *reinterpret_cast<const uint32_t*>(src + src_off);
    } else if (col < shard) {
        dst[dst_off] = src[src_off];
    }
}

// Device-table multi-lane PLE conv (replaces L per-lane pleConv launches; decouples SharedKey from per-lane l.rows!).
extern "C" __global__ void __launch_bounds__(512)
fn_ple_conv_lanes(const __nv_bfloat16* __restrict__ GATED, const float* __restrict__ PSS,
                  const float* __restrict__ NC, const unsigned long long* __restrict__ EXTRA,
                  const int* __restrict__ LI, const __nv_bfloat16* __restrict__ CW,
                  const __nv_bfloat16* __restrict__ H, __nv_bfloat16* __restrict__ HOUT,
                  __nv_bfloat16* __restrict__ NROW, float eps, int D, int S, int TAPS, int DIL) {
    constexpr int MAXL = 32;
    const int gr = blockIdx.x;
    const int lane_id = LI[4 * MAXL + gr];
    const int row0 = LI[3 * MAXL + lane_id];
    const int r = gr - row0;
    const __nv_bfloat16* TAIL = reinterpret_cast<const __nv_bfloat16*>(EXTRA[lane_id]);
    const int w = S * D, nt = (TAPS - 1) * DIL;
    const int e = blockIdx.y * blockDim.x + threadIdx.x;
    const int s0 = (blockIdx.y * blockDim.x) / D;
    const float fd = static_cast<float>(D);
    __shared__ float s_rinv[8];
    if (threadIdx.x < TAPS && TAPS <= 8) {
        const int at_t = r + threadIdx.x * DIL;
        if (at_t >= nt) {
            const int rr = row0 + (at_t - nt);
            s_rinv[threadIdx.x] = __frsqrt_rn(__fadd_rn(__fdiv_rn(PSS[rr * S + s0], fd), eps));
        }
    }
    __syncthreads();
    if (e >= w) return;
    const int s = e / D;
    const float nce = NC[e];
    float acc = 0.0f;
    float last_xv = 0.0f;
    for (int t = 0; t < TAPS; ++t) {
        const int at = r + t * DIL;
        float xv;
        if (at < nt) {
            xv = __bfloat162float(TAIL[static_cast<long long>(at) * w + e]);
        } else {
            const int rr = row0 + (at - nt);
            const float rinv = (s == s0 && TAPS <= 8) ? s_rinv[t] : __frsqrt_rn(__fadd_rn(__fdiv_rn(PSS[rr * S + s], fd), eps));
            xv = __bfloat162float(__float2bfloat16_rn(__fmul_rn(__fmul_rn(__bfloat162float(GATED[static_cast<long long>(rr) * w + e]), rinv), nce)));
        }
        if (t == TAPS - 1) last_xv = xv;
        acc = __fmaf_rn(__bfloat162float(CW[static_cast<long long>(e) * TAPS + t]), xv, acc);
    }
    const float r_acc = __bfloat162float(__float2bfloat16_rn(acc));
    const float act = __bfloat162float(__float2bfloat16_rn(__fdiv_rn(r_acc, __fadd_rn(1.0f, __expf(-r_acc)))));
    const float g = __bfloat162float(GATED[static_cast<long long>(gr) * w + e]);
    const float ple = __bfloat162float(__float2bfloat16_rn(__fadd_rn(g, act)));
    const long long at = static_cast<long long>(gr) * w + e;
    HOUT[at] = __float2bfloat16_rn(__fadd_rn(__bfloat162float(H[at]), ple));
    NROW[at] = __float2bfloat16_rn(last_xv);
}

// Device-table multi-lane PLE tail shift (replaces L per-lane shiftWindow launches; blockIdx.y = lane).
extern "C" __global__ void __launch_bounds__(256)
fn_ple_shift_lanes(const unsigned long long* __restrict__ EXTRA, const int* __restrict__ LI,
                   const __nv_bfloat16* __restrict__ NROW, int taps, int wide) {
    constexpr int MAXL = 32;
    const int l = blockIdx.y;
    const int rows = LI[2 * MAXL + l];
    const int row0 = LI[3 * MAXL + l];
    __nv_bfloat16* win = reinterpret_cast<__nv_bfloat16*>(EXTRA[l]);
    shift_window(win, NROW + static_cast<long long>(row0) * wide, wide, rows, taps, wide);
}

// Device-table multi-lane stream scatter (replaces L per-lane D2D cuMemcpyDtoDAsync nodes; grid=(n,1,1), block=256).
extern "C" __global__ void __launch_bounds__(256)
fn_scatter_lane_streams(const __nv_bfloat16* __restrict__ H, const unsigned long long* __restrict__ EXTRA,
                        const int* __restrict__ LI, int wide) {
    constexpr int MAXL = 32;
    const int gr = blockIdx.x;
    const int lane_id = LI[4 * MAXL + gr];
    const unsigned long long dst_u = EXTRA[MAXL + lane_id];
    if (dst_u == 0ull) return;
    const int row0 = LI[3 * MAXL + lane_id];
    const int lr = gr - row0;
    const int nvec = wide >> 3;  // uint4 = 8 BF16
    const uint4* src4 = reinterpret_cast<const uint4*>(H + static_cast<long long>(gr) * wide);
    uint4* dst4 = reinterpret_cast<uint4*>(dst_u) + static_cast<long long>(lr) * nvec;
    for (int v = threadIdx.x; v < nvec; v += 256) dst4[v] = src4[v];
}

#include "flashnext_gdn_tpr.cuh"

// The prompt GDN block in one kernel a value head (front, chain, gated norm; their bits), no fp32 rows through memory.
#include "flashnext_gdn_fused.cuh"

// Single-kernel fused Chunked WY Tensor-Core GDN prefill.
#include "flashnext_gdn_wy.cuh"

// 3-Stage Parallel Chunked WY Tensor-Core GDN prefill (TP2/TP4 high-SM utilization + fused norm).
#include "flashnext_gdn_wy3.cuh"

// 2-Rank / 4-Rank CUDA IPC P2P One-Shot BF16 AllReduce (CUDA-graph-capturable).
#include "flashnext_ipc.cuh"

// Looped Qwen4-35B-A3B recurrent depth kernels (HCWorkspaceEntry, HCCrossPassMixer, LoopCD-Hidden).
#include "flashnext_loop.cuh"

// Universal Lossless Low-Rank Sidecar epilogue kernels (hot-swappable fixed d_alpha).
#include "flashnext_sidecar.cuh"

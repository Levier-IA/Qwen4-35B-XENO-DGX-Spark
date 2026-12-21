// Single-kernel fused Chunked WY Tensor-Core Gated DeltaNet prefill (CS=32, 2 CTAs/head, 0 spills).
#pragma once

#include "common/qmm_frag.cuh"

namespace gdn_wy {
using namespace fn_gdn;
using namespace qmm_frag;

constexpr int CS = 32;

__device__ __forceinline__ float fast_silu(float x) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
    return x * (0.5f + 0.5f * t);
}

struct CompactSmem {
    __align__(16) __nv_bfloat16 Q_bf[CS][DK + 8];
    __align__(16) __nv_bfloat16 K_bf[CS][DK + 8];
    __align__(16) __nv_bfloat16 U_bf[CS][64 + 8];
    __align__(16) union {
        struct {
            __align__(16) __nv_bfloat16 raw_q[CS + 3][DK];
            __align__(16) __nv_bfloat16 raw_k[CS + 3][DK];
            __align__(16) __nv_bfloat16 raw_v[CS + 3][64];
        } conv;
        struct {
            __align__(16) __nv_bfloat16 S_bf[64][DK + 8];
            __align__(16) union {
                float A[CS][CS + 1];
                __nv_bfloat16 Ut[64][CS + 8];
            } sc;
        } mma_buf;
    } u;
    __align__(16) __nv_bfloat16 T_bf[CS][CS];
    __align__(16) __nv_bfloat16 QK_bf[CS][CS];
    float G_s[CS], eG_s[CS], eGd_s[CS], beta_s[CS];
};

static constexpr int SMEM = sizeof(CompactSmem);

__device__ __forceinline__ void inv16_lower(const float (*A)[CS + 1], int r0, __nv_bfloat16 (*dst)[CS], int lane, int n) {
    if (lane < 16) {
        const int j = lane;
        float T[16];
#pragma unroll
        for (int t = 0; t < 16; ++t) T[t] = (t == j) ? 1.0f : 0.0f;
#pragma unroll
        for (int t = 1; t < 16; ++t) {
            float sum = 0.0f;
#pragma unroll
            for (int m = 0; m < t; ++m) sum = __fmaf_rn(A[r0 + t][r0 + m], T[m], sum);
            if (j < t && r0 + t < n) T[t] = -sum;
        }
#pragma unroll
        for (int t = 0; t < 16; ++t) dst[r0 + t][r0 + j] = __float2bfloat16_rn(T[t]);
    }
}

template <int NK, int NV, bool FUSE_NORM = false>
__device__ __forceinline__ void run(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
        const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, const float* __restrict__ state_in, float* __restrict__ state_out,
        int rows, __nv_bfloat16* __restrict__ ys_out,
        const __nv_bfloat16* __restrict__ norm_w = nullptr, float eps = 1e-6f) {
    constexpr int C = G<NK, NV>::C, PW = G<NK, NV>::PW;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    CompactSmem& sm = *reinterpret_cast<CompactSmem*>(smem_raw);

    const int hv = blockIdx.x, v0 = blockIdx.y * 64, hk = hv / (NV / NK);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g8 = lane >> 2, t4 = lane & 3;
    const int wm = warp >> 1, wn = warp & 1;
    const int w2m = warp >> 2, w4n = warp & 3;
    const int chunks = (rows + CS - 1) / CS;

    const float nea = -expf(a_log[hv]);
    const float dtb = dt_bias[hv];
    const int q_off = hk * DK;
    const int k_off = NK * DK + hk * DK;
    const int v_off = 2 * NK * DK + hv * DV + v0;

    float wq[TAPS], wk[TAPS], wv[TAPS];
    const int ch_qk = tid & 127, half_qk = tid >> 7;
    const int ch_v = tid & 63, qtr_v = tid >> 6;
#pragma unroll
    for (int tap = 0; tap < TAPS; ++tap) {
        wq[tap] = __bfloat162float(cw[(q_off + ch_qk) * TAPS + tap]);
        wk[tap] = __bfloat162float(cw[(k_off + ch_qk) * TAPS + tap]);
        wv[tap] = __bfloat162float(cw[(v_off + ch_v) * TAPS + tap]);
    }

    float S[8][4];
    const size_t sbase = (size_t)hv * DV * DK;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int col = wn * 64 + nt * 8 + 2 * t4;
        const int r_a = v0 + wm * 16 + g8;
        const float2 fa = *reinterpret_cast<const float2*>(state_in + sbase + (size_t)r_a * DK + col);
        const float2 fb = *reinterpret_cast<const float2*>(state_in + sbase + (size_t)(r_a + 8) * DK + col);
        S[nt][0] = fa.x; S[nt][1] = fa.y; S[nt][2] = fb.x; S[nt][3] = fb.y;
    }

    for (int ci = 0; ci < chunks; ++ci) {
        const int r0 = ci * CS, n = min(CS, rows - r0);
        const int n_win = n + TAPS - 1;
        for (int e = tid; e < n_win * (DK / 8); e += 256) {
            const int j = e / (DK / 8), c8 = (e % (DK / 8)) * 8;
            const int at = r0 + j;
            const __nv_bfloat16* sq = at < TAPS - 1 ? (cs + at * C + q_off + c8) : (P + (size_t)(at - (TAPS - 1)) * PW + q_off + c8);
            const __nv_bfloat16* sk = at < TAPS - 1 ? (cs + at * C + k_off + c8) : (P + (size_t)(at - (TAPS - 1)) * PW + k_off + c8);
            cp16(&sm.u.conv.raw_q[j][c8], sq);
            cp16(&sm.u.conv.raw_k[j][c8], sk);
        }
        for (int e = tid; e < n_win * (64 / 8); e += 256) {
            const int j = e / (64 / 8), c8 = (e % (64 / 8)) * 8;
            const int at = r0 + j;
            const __nv_bfloat16* sv = at < TAPS - 1 ? (cs + at * C + v_off + c8) : (P + (size_t)(at - (TAPS - 1)) * PW + v_off + c8);
            cp16(&sm.u.conv.raw_v[j][c8], sv);
        }
        commit();
        if (tid < 32) {
            float lg = 0.0f;
            if (tid < n) {
                const int r = r0 + tid;
                const float b = __bfloat162float(P[(size_t)r * PW + C + NV * DV + hv]);
                const float a = __bfloat162float(P[(size_t)r * PW + C + NV * DV + NV + hv]);
                const float ax = a + dtb;
                const float sp = ax > 20.0f ? ax : __logf(1.0f + __expf(ax));
                lg = nea * sp;
                sm.beta_s[tid] = bf(__fdividef(1.0f, 1.0f + __expf(-b)));
            } else {
                sm.beta_s[tid] = 0.0f;
            }
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                float up = __shfl_up_sync(0xffffffffu, lg, off);
                if (tid >= off) lg += up;
            }
            const float gl_log = __shfl_sync(0xffffffffu, lg, n - 1);
            sm.G_s[tid] = lg;
            sm.eG_s[tid] = __expf(lg);
            sm.eGd_s[tid] = __expf(gl_log - lg);
        }
        wait<0>();
        __syncthreads();

        {
            const int j0 = half_qk * 16;
            float q0 = __bfloat162float(sm.u.conv.raw_q[j0][ch_qk]);
            float q1 = __bfloat162float(sm.u.conv.raw_q[j0 + 1][ch_qk]);
            float q2 = __bfloat162float(sm.u.conv.raw_q[j0 + 2][ch_qk]);
            float k0 = __bfloat162float(sm.u.conv.raw_k[j0][ch_qk]);
            float k1 = __bfloat162float(sm.u.conv.raw_k[j0 + 1][ch_qk]);
            float k2 = __bfloat162float(sm.u.conv.raw_k[j0 + 2][ch_qk]);
#pragma unroll
            for (int dj = 0; dj < 16; ++dj) {
                const int j = j0 + dj;
                if (j < n) {
                    const float q3 = __bfloat162float(sm.u.conv.raw_q[j + 3][ch_qk]);
                    const float k3 = __bfloat162float(sm.u.conv.raw_k[j + 3][ch_qk]);
                    const float aq = __fmaf_rn(wq[3], q3, __fmaf_rn(wq[2], q2, __fmaf_rn(wq[1], q1, wq[0] * q0)));
                    const float ak = __fmaf_rn(wk[3], k3, __fmaf_rn(wk[2], k2, __fmaf_rn(wk[1], k1, wk[0] * k0)));
                    sm.Q_bf[j][ch_qk] = __float2bfloat16_rn(fast_silu(aq));
                    sm.K_bf[j][ch_qk] = __float2bfloat16_rn(fast_silu(ak));
                    q0 = q1; q1 = q2; q2 = q3;
                    k0 = k1; k1 = k2; k2 = k3;
                } else {
                    sm.Q_bf[j][ch_qk] = __float2bfloat16_rn(0.0f);
                    sm.K_bf[j][ch_qk] = __float2bfloat16_rn(0.0f);
                }
            }
            const int vj0 = qtr_v * 8;
            float v0f = __bfloat162float(sm.u.conv.raw_v[vj0][ch_v]);
            float v1f = __bfloat162float(sm.u.conv.raw_v[vj0 + 1][ch_v]);
            float v2f = __bfloat162float(sm.u.conv.raw_v[vj0 + 2][ch_v]);
#pragma unroll
            for (int dj = 0; dj < 8; ++dj) {
                const int j = vj0 + dj;
                if (j < n) {
                    const float v3f = __bfloat162float(sm.u.conv.raw_v[j + 3][ch_v]);
                    const float av = __fmaf_rn(wv[3], v3f, __fmaf_rn(wv[2], v2f, __fmaf_rn(wv[1], v1f, wv[0] * v0f)));
                    sm.U_bf[j][ch_v] = __float2bfloat16_rn(fast_silu(av));
                    v0f = v1f; v1f = v2f; v2f = v3f;
                } else {
                    sm.U_bf[j][ch_v] = __float2bfloat16_rn(0.0f);
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int col = wn * 64 + nt * 8 + 2 * t4;
            const int r_a = wm * 16 + g8;
            sm.u.mma_buf.S_bf[r_a][col] = __float2bfloat16_rn(S[nt][0]);
            sm.u.mma_buf.S_bf[r_a][col + 1] = __float2bfloat16_rn(S[nt][1]);
            sm.u.mma_buf.S_bf[r_a + 8][col] = __float2bfloat16_rn(S[nt][2]);
            sm.u.mma_buf.S_bf[r_a + 8][col + 1] = __float2bfloat16_rn(S[nt][3]);
        }
        for (int task = warp; task < 2 * n; task += 8) {
            const int j = task >> 1, which = task & 1;
            __nv_bfloat16* row = which == 0 ? sm.Q_bf[j] : sm.K_bf[j];
            float v4[4], ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v4[i] = __bfloat162float(row[lane * 4 + i]);
                ss = __fmaf_rn(v4[i], v4[i], ss);
            }
            ss = warp_sum(ss);
            float inv = rsqrtf(ss + 1e-6f);
            if (which == 0) inv *= rsqrtf((float)DK);
#pragma unroll
            for (int i = 0; i < 4; ++i) row[lane * 4 + i] = __float2bfloat16_rn(v4[i] * inv);
        }
        __syncthreads();

        {
            const int is_qk = warp >> 2, qw = warp & 3;
            const int rm = (qw >> 1) * 16, rn = (qw & 1) * 16;
            float acc[2][4] = {};
            for (int k0 = 0; k0 < DK; k0 += 16) {
                uint32_t a[4], b[4];
                if (is_qk == 0) ldmatrix4(a, &sm.K_bf[rm + (lane & 15)][k0 + (lane >> 4) * 8]);
                else ldmatrix4(a, &sm.Q_bf[rm + (lane & 15)][k0 + (lane >> 4) * 8]);
                ldmatrix4(b, &sm.K_bf[rn + (lane & 7) + (lane >> 4) * 8][k0 + ((lane >> 3) & 1) * 8]);
                mma(acc[0], a, b[0], b[1]);
                mma(acc[1], a, b[2], b[3]);
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int r = rm + g8 + 8 * (e >> 1);
                    const int c = rn + nt * 8 + 2 * t4 + (e & 1);
                    const float dg = (r >= c && r < n && c < n) ? __expf(sm.G_s[r] - sm.G_s[c]) : 0.0f;
                    if (is_qk == 0) {
                        const float av = (r > c && r < n) ? (sm.beta_s[r] * dg * acc[nt][e]) : 0.0f;
                        sm.u.mma_buf.sc.A[r][c] = av;
                        if (r >= 16 && c < 16) sm.T_bf[r][c] = __float2bfloat16_rn(av);
                        else if (r < 16 && c >= 16) sm.T_bf[r][c] = __float2bfloat16_rn(0.0f);
                    } else {
                        sm.QK_bf[r][c] = __float2bfloat16_rn((r >= c && r < n && c < n) ? (dg * acc[nt][e]) : 0.0f);
                    }
                }
        }
        __syncthreads();

        if (warp == 0) inv16_lower(sm.u.mma_buf.sc.A, 0, sm.T_bf, lane, n);
        else if (warp == 1) inv16_lower(sm.u.mma_buf.sc.A, 16, sm.T_bf, lane, n);
        else if (warp >= 4) {
            const int col = (warp - 4) * 32 + lane;
            for (int j = 0; j < n; ++j)
                sm.Q_bf[j][col] = __float2bfloat16_rn(__bfloat162float(sm.Q_bf[j][col]) * sm.eG_s[j]);
        }
        __syncthreads();

        if (warp == 0) {
            uint32_t a[4], b[4];
            float m1[2][4] = {};
            ldmatrix4(a, &sm.T_bf[16 + (lane & 15)][16 + (lane >> 4) * 8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
                         : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.T_bf[16 + (lane & 15)][0 + (lane >> 4) * 8]))));
            mma(m1[0], a, b[0], b[1]);
            mma(m1[1], a, b[2], b[3]);
            __syncwarp();
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int r = 16 + g8 + 8 * (e >> 1), c = nt * 8 + 2 * t4 + (e & 1);
                    sm.T_bf[r][c] = __float2bfloat16_rn(-m1[nt][e]);
                }
            __syncwarp();
            float m2[2][4] = {};
            ldmatrix4(a, &sm.T_bf[16 + (lane & 15)][0 + (lane >> 4) * 8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
                         : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.T_bf[0 + (lane & 15)][0 + (lane >> 4) * 8]))));
            mma(m2[0], a, b[0], b[1]);
            mma(m2[1], a, b[2], b[3]);
            __syncwarp();
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int r = 16 + g8 + 8 * (e >> 1), c = nt * 8 + 2 * t4 + (e & 1);
                    sm.T_bf[r][c] = __float2bfloat16_rn(m2[nt][e]);
                }
        }
        __syncthreads();
        for (int e = tid; e < CS * CS; e += 256) {
            const int r = e >> 5, c = e & 31;
            sm.T_bf[r][c] = __float2bfloat16_rn(__bfloat162float(sm.T_bf[r][c]) * sm.beta_s[c]);
        }
        __syncthreads();

        float o_acc[2][4] = {};
        for (int k0 = 0; k0 < DK; k0 += 16) {
            uint32_t a[4], b[4];
            ldmatrix4(a, &sm.Q_bf[w2m * 16 + (lane & 15)][k0 + (lane >> 4) * 8]);
            ldmatrix4(b, &sm.u.mma_buf.S_bf[w4n * 16 + (lane & 7) + (lane >> 4) * 8][k0 + ((lane >> 3) & 1) * 8]);
            mma(o_acc[0], a, b[0], b[1]);
            mma(o_acc[1], a, b[2], b[3]);
        }
        __syncthreads();
        for (int e = tid; e < n * (DK / 2); e += 256) {
            const int j = e / (DK / 2), c2 = (e % (DK / 2)) * 2;
            const __nv_bfloat162 kv = *reinterpret_cast<const __nv_bfloat162*>(&sm.K_bf[j][c2]);
            const float2 kf = __bfloat1622float2(kv);
            const float eg = sm.eG_s[j], ed = sm.eGd_s[j];
            *reinterpret_cast<__nv_bfloat162*>(&sm.Q_bf[j][c2]) = __floats2bfloat162_rn(kf.x * eg, kf.y * eg);
            *reinterpret_cast<__nv_bfloat162*>(&sm.K_bf[j][c2]) = __floats2bfloat162_rn(kf.x * ed, kf.y * ed);
        }
        __syncthreads();

        float w_acc[4][4] = {}, u_acc[2][4] = {};
        for (int k0 = 0; k0 < CS; k0 += 16) {
            uint32_t ta[4];
            ldmatrix4(ta, &sm.T_bf[w2m * 16 + (lane & 15)][k0 + (lane >> 4) * 8]);
#pragma unroll
            for (int nt = 0; nt < 4; nt += 2) {
                uint32_t kb[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(kb[0]), "=r"(kb[1]), "=r"(kb[2]), "=r"(kb[3])
                             : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.Q_bf[k0 + (lane & 15)][w4n * 32 + nt * 8 + (lane >> 4) * 8]))));
                mma(w_acc[nt], ta, kb[0], kb[1]);
                mma(w_acc[nt + 1], ta, kb[2], kb[3]);
            }
            uint32_t vb[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(vb[0]), "=r"(vb[1]), "=r"(vb[2]), "=r"(vb[3])
                         : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.U_bf[k0 + (lane & 15)][w4n * 16 + (lane >> 4) * 8]))));
            mma(u_acc[0], ta, vb[0], vb[1]);
            mma(u_acc[1], ta, vb[2], vb[3]);
        }
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int r = w2m * 16 + g8 + 8 * (e >> 1);
                const int c = w4n * 32 + nt * 8 + 2 * t4 + (e & 1);
                sm.Q_bf[r][c] = __float2bfloat16_rn(r < n ? w_acc[nt][e] : 0.0f);
            }
        __syncthreads();

        float ws_acc[2][4] = {};
        for (int k0 = 0; k0 < DK; k0 += 16) {
            uint32_t a[4], b[4];
            ldmatrix4(a, &sm.Q_bf[w2m * 16 + (lane & 15)][k0 + (lane >> 4) * 8]);
            ldmatrix4(b, &sm.u.mma_buf.S_bf[w4n * 16 + (lane & 7) + (lane >> 4) * 8][k0 + ((lane >> 3) & 1) * 8]);
            mma(ws_acc[0], a, b[0], b[1]);
            mma(ws_acc[1], a, b[2], b[3]);
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int r = w2m * 16 + g8 + 8 * (e >> 1);
                const int c = w4n * 16 + nt * 8 + 2 * t4 + (e & 1);
                const __nv_bfloat16 un = __float2bfloat16_rn(r < n ? (u_acc[nt][e] - ws_acc[nt][e]) : 0.0f);
                sm.U_bf[r][c] = un;
                sm.u.mma_buf.sc.Ut[c][r] = un;
            }
        __syncthreads();

        for (int k0 = 0; k0 < CS; k0 += 16) {
            uint32_t a[4], b[4];
            ldmatrix4(a, &sm.QK_bf[w2m * 16 + (lane & 15)][k0 + (lane >> 4) * 8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
                         : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.U_bf[k0 + (lane & 15)][w4n * 16 + (lane >> 4) * 8]))));
            mma(o_acc[0], a, b[0], b[1]);
            mma(o_acc[1], a, b[2], b[3]);
        }
        if constexpr (FUSE_NORM) {
#if __CUDA_ARCH__ >= 900
            // 2-CTA Cluster DSMEM fused gated RMSNorm: eliminates 1.92 GiB/4K-chunk ys_out HBM roundtrip + 30 norm launches!
            __syncthreads();
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int c0 = w4n * 16 + nt * 8 + 2 * t4;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r = w2m * 16 + g8 + 8 * h;
                    if (r < n) {
                        *reinterpret_cast<__nv_bfloat162*>(&sm.U_bf[r][c0]) =
                            __floats2bfloat162_rn(o_acc[nt][2 * h + 0], o_acc[nt][2 * h + 1]);
                    }
                }
            }
            __syncthreads();
            for (int j = warp; j < n; j += 8) {
                const float2 yf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm.U_bf[j][lane * 2]));
                const float ss = warp_sum(yf.x * yf.x + yf.y * yf.y);
                if (lane == 0) sm.eGd_s[j] = ss;
            }
            auto cluster = cooperative_groups::this_cluster();
            cluster.sync();
            const float* peer_ss = cluster.map_shared_rank(sm.eGd_s, blockIdx.y ^ 1);
            const float2 nwf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(norm_w + v0 + lane * 2));
            for (int j = warp; j < n; j += 8) {
                const float ss_tot = sm.eGd_s[j] + peer_ss[j];
                const float rinv = 1.0f / sqrtf(ss_tot / (float)DV + eps);
                const float2 yf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm.U_bf[j][lane * 2]));
                const float2 zf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(P + (size_t)(r0 + j) * PW + C + hv * DV + v0 + lane * 2));
                const float o0 = bf(bf(bf(yf.x * rinv) * nwf.x) * sigmoidf_(zf.x));
                const float o1 = bf(bf(bf(yf.y * rinv) * nwf.y) * sigmoidf_(zf.y));
                *reinterpret_cast<__nv_bfloat162*>(ys_out + ((size_t)(r0 + j) * NV + hv) * DV + v0 + lane * 2) =
                    __floats2bfloat162_rn(o0, o1);
            }
            cluster.sync();
#endif
        } else {
            // Coalesced bf16x2 stores for ys_out (2x fewer store txns across 1.07 GB/4K chunk on GB10!).
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int c0 = w4n * 16 + nt * 8 + 2 * t4;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r = w2m * 16 + g8 + 8 * h;
                    if (r < n) {
                        *reinterpret_cast<__nv_bfloat162*>(ys_out + ((size_t)(r0 + r) * NV + hv) * DV + v0 + c0) =
                            __floats2bfloat162_rn(o_acc[nt][2 * h + 0], o_acc[nt][2 * h + 1]);
                    }
                }
            }
        }

        const float gl = sm.eG_s[n - 1];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) S[nt][e] *= gl;
        for (int k0 = 0; k0 < CS; k0 += 16) {
            uint32_t a[4];
            ldmatrix4(a, &sm.u.mma_buf.sc.Ut[wm * 16 + (lane & 15)][k0 + (lane >> 4) * 8]);
#pragma unroll
            for (int nt = 0; nt < 8; nt += 2) {
                uint32_t b[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
                             : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.K_bf[k0 + (lane & 15)][wn * 64 + nt * 8 + (lane >> 4) * 8]))));
                mma(S[nt], a, b[0], b[1]);
                mma(S[nt + 1], a, b[2], b[3]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int col = wn * 64 + nt * 8 + 2 * t4;
        const int r_a = v0 + wm * 16 + g8;
        *reinterpret_cast<float2*>(state_out + sbase + (size_t)r_a * DK + col) = make_float2(S[nt][0], S[nt][1]);
        *reinterpret_cast<float2*>(state_out + sbase + (size_t)(r_a + 8) * DK + col) = make_float2(S[nt][2], S[nt][3]);
    }
}
}  // namespace gdn_wy

extern "C" __global__ void __launch_bounds__(256, 2) fn_gdn_wy(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
        const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, const float* __restrict__ state_in, float* __restrict__ state_out,
        int rows, __nv_bfloat16* __restrict__ ys_out) {
    gdn_wy::run<16, 32>(P, cs, cw, a_log, dt_bias, state_in, state_out, rows, ys_out);
}

extern "C" __global__ void __launch_bounds__(256, 2) fn_gdn_wy_h8(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
        const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, const float* __restrict__ state_in, float* __restrict__ state_out,
        int rows, __nv_bfloat16* __restrict__ ys_out) {
    gdn_wy::run<8, 16>(P, cs, cw, a_log, dt_bias, state_in, state_out, rows, ys_out);
}

extern "C" __global__ void __launch_bounds__(256, 2) fn_gdn_wy_h4(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
        const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, const float* __restrict__ state_in, float* __restrict__ state_out,
        int rows, __nv_bfloat16* __restrict__ ys_out) {
    gdn_wy::run<4, 8>(P, cs, cw, a_log, dt_bias, state_in, state_out, rows, ys_out);
}

extern "C" __global__ void __launch_bounds__(256, 2) fn_gdn_wy_norm(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
        const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, const float* __restrict__ state_in, float* __restrict__ state_out,
        int rows, __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ norm_w, float eps) {
    gdn_wy::run<16, 32, true>(P, cs, cw, a_log, dt_bias, state_in, state_out, rows, out, norm_w, eps);
}

extern "C" __global__ void __launch_bounds__(256, 2) fn_gdn_wy_norm_h8(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
        const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, const float* __restrict__ state_in, float* __restrict__ state_out,
        int rows, __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ norm_w, float eps) {
    gdn_wy::run<8, 16, true>(P, cs, cw, a_log, dt_bias, state_in, state_out, rows, out, norm_w, eps);
}

extern "C" __global__ void __launch_bounds__(256, 2) fn_gdn_wy_norm_h4(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
        const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, const float* __restrict__ state_in, float* __restrict__ state_out,
        int rows, __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ norm_w, float eps) {
    gdn_wy::run<4, 8, true>(P, cs, cw, a_log, dt_bias, state_in, state_out, rows, out, norm_w, eps);
}

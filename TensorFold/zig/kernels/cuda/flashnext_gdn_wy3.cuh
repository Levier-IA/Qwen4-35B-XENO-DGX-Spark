// 3-Stage Parallel Chunked WY Tensor-Core GDN prefill for TP2/TP4 (CS=32, 1024 CTAs on 4K TP4, fused norm).
#pragma once

#include "common/qmm_frag.cuh"

namespace gdn_wy3 {
using namespace fn_gdn;
using namespace qmm_frag;

constexpr int CS = 32;
constexpr int V_TILE = 8;

// Per-(chunk, head) workspace layout in scratch (43,024 B, 16-byte aligned).
constexpr size_t OFF_W  = 0;                       // [32][128] bf16 = 8192 B
constexpr size_t OFF_U  = OFF_W  + CS * DK * 2;    // [32][128] bf16 = 8192 B (U_raw -> U_new in place)
constexpr size_t OFF_QS = OFF_U  + CS * DV * 2;    // [32][128] bf16 = 8192 B
constexpr size_t OFF_KD = OFF_QS + CS * DK * 2;    // [32][128] bf16 = 8192 B
constexpr size_t OFF_OI = OFF_KD + CS * DK * 2;    // [32][128] bf16 = 8192 B
constexpr size_t OFF_QK = OFF_OI + CS * DV * 2;    // [32][32]  bf16 = 2048 B
constexpr size_t OFF_GL = OFF_QK + CS * CS * 2;    // float (4 B, padded to 16 B)
constexpr size_t SLOT_BYTES = OFF_GL + 16;         // 43,024 B

struct PrepSmem {
    __align__(16) __nv_bfloat16 Q_bf[CS][DK + 8];
    __align__(16) __nv_bfloat16 K_bf[CS][DK + 8];
    __align__(16) __nv_bfloat16 V_bf[CS][DV + 8];
    __align__(16) union {
        struct {
            __align__(16) __nv_bfloat16 raw_a[CS + 3][DK];
            __align__(16) __nv_bfloat16 raw_b[CS + 3][DK];
        } conv;
        float A[CS][CS + 1];
    } u;
    __align__(16) __nv_bfloat16 T_bf[CS][CS];
    float G_s[CS], eG_s[CS], eGd_s[CS], beta_s[CS];
};

struct RecurSmem {
    __align__(16) __nv_bfloat16 W_bf[2][CS][DK + 8];
    __align__(16) __nv_bfloat16 QS_bf[2][CS][DK + 8];
    __align__(16) __nv_bfloat16 Kd_bf[CS][DK + 8];
    __align__(16) __nv_bfloat16 U_raw[2][CS][V_TILE + 8];
    __align__(16) __nv_bfloat16 S_bf[V_TILE][DK + 8];
    __align__(16) __nv_bfloat16 U_bf[CS][V_TILE + 8];
};

struct OutSmem {
    __align__(16) union {
        struct {
            __align__(16) __nv_bfloat16 QK_bf[CS][CS];
            __align__(16) __nv_bfloat16 U_bf[CS][DV + 8];
        } in;
        __align__(16) __nv_bfloat16 O_bf[CS][DV + 8];
    } u;
};

static_assert(sizeof(PrepSmem) <= 49152, "PrepSmem exceeds 48 KiB");
static_assert(sizeof(RecurSmem) <= 49152, "RecurSmem exceeds 48 KiB");
static_assert(sizeof(OutSmem) <= 12288, "OutSmem exceeds 12 KiB");

// Stage 1: per-(chunk, head) conv1d + SiLU + L2 norm + KK^T/QK^T + inv32 + W = T@(eG*K) + U_raw = T@V.
template <int NK, int NV>
__device__ __forceinline__ void prep(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
        const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, int rows, unsigned char* __restrict__ ws) {
    constexpr int C = G<NK, NV>::C, PW = G<NK, NV>::PW;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    PrepSmem& sm = *reinterpret_cast<PrepSmem*>(smem_raw);

    const int ci = blockIdx.x, hv = blockIdx.y, hk = hv / (NV / NK);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g8 = lane >> 2, t4 = lane & 3;
    const int w2m = warp >> 2, w4n = warp & 3;
    const int r0 = ci * CS, n = min(CS, rows - r0);
    const int n_win = n + TAPS - 1;

    unsigned char* slot = ws + ((size_t)ci * NV + hv) * SLOT_BYTES;
    __nv_bfloat16* g_W  = reinterpret_cast<__nv_bfloat16*>(slot + OFF_W);
    __nv_bfloat16* g_U  = reinterpret_cast<__nv_bfloat16*>(slot + OFF_U);
    __nv_bfloat16* g_QS = reinterpret_cast<__nv_bfloat16*>(slot + OFF_QS);
    __nv_bfloat16* g_KD = reinterpret_cast<__nv_bfloat16*>(slot + OFF_KD);
    __nv_bfloat16* g_QK = reinterpret_cast<__nv_bfloat16*>(slot + OFF_QK);
    float* g_GL = reinterpret_cast<float*>(slot + OFF_GL);

    grid_launch();
    const float nea = -__expf(a_log[hv]);
    const float dtb = dt_bias[hv];
    const int q_off = hk * DK;
    const int k_off = NK * DK + hk * DK;
    const int v_off = 2 * NK * DK + hv * DV;

    const int ch = tid & 127, half = tid >> 7;
    float wq[TAPS], wk[TAPS], wv[TAPS];
#pragma unroll
    for (int tap = 0; tap < TAPS; ++tap) {
        wq[tap] = __bfloat162float(cw[(q_off + ch) * TAPS + tap]);
        wk[tap] = __bfloat162float(cw[(k_off + ch) * TAPS + tap]);
        wv[tap] = __bfloat162float(cw[(v_off + ch) * TAPS + tap]);
    }
    grid_wait();

    for (int e = tid; e < n_win * (DK / 8); e += 256) {
        const int j = e / (DK / 8), c8 = (e % (DK / 8)) * 8;
        const int at = r0 + j;
        const __nv_bfloat16* sq = at < TAPS - 1 ? (cs + at * C + q_off + c8) : (P + (size_t)(at - (TAPS - 1)) * PW + q_off + c8);
        const __nv_bfloat16* sk = at < TAPS - 1 ? (cs + at * C + k_off + c8) : (P + (size_t)(at - (TAPS - 1)) * PW + k_off + c8);
        cp16(&sm.u.conv.raw_a[j][c8], sq);
        cp16(&sm.u.conv.raw_b[j][c8], sk);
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
        if (tid == n - 1) *g_GL = sm.eG_s[tid];
    }
    wait<0>();
    __syncthreads();

    // Conv1d + SiLU for Q and K
    {
        const int j0 = half * 16;
        float q0 = __bfloat162float(sm.u.conv.raw_a[j0][ch]);
        float q1 = __bfloat162float(sm.u.conv.raw_a[j0 + 1][ch]);
        float q2 = __bfloat162float(sm.u.conv.raw_a[j0 + 2][ch]);
        float k0 = __bfloat162float(sm.u.conv.raw_b[j0][ch]);
        float k1 = __bfloat162float(sm.u.conv.raw_b[j0 + 1][ch]);
        float k2 = __bfloat162float(sm.u.conv.raw_b[j0 + 2][ch]);
#pragma unroll
        for (int dj = 0; dj < 16; ++dj) {
            const int j = j0 + dj;
            if (j < n) {
                const float q3 = __bfloat162float(sm.u.conv.raw_a[j + 3][ch]);
                const float k3 = __bfloat162float(sm.u.conv.raw_b[j + 3][ch]);
                const float aq = __fmaf_rn(wq[3], q3, __fmaf_rn(wq[2], q2, __fmaf_rn(wq[1], q1, wq[0] * q0)));
                const float ak = __fmaf_rn(wk[3], k3, __fmaf_rn(wk[2], k2, __fmaf_rn(wk[1], k1, wk[0] * k0)));
                sm.Q_bf[j][ch] = __float2bfloat16_rn(gdn_wy::fast_silu(aq));
                sm.K_bf[j][ch] = __float2bfloat16_rn(gdn_wy::fast_silu(ak));
                q0 = q1; q1 = q2; q2 = q3;
                k0 = k1; k1 = k2; k2 = k3;
            } else {
                sm.Q_bf[j][ch] = __float2bfloat16_rn(0.0f);
                sm.K_bf[j][ch] = __float2bfloat16_rn(0.0f);
            }
        }
    }
    __syncthreads();

    // Load raw V asynchronously into raw_a while L2-normalizing Q and K
    for (int e = tid; e < n_win * (DV / 8); e += 256) {
        const int j = e / (DV / 8), c8 = (e % (DV / 8)) * 8;
        const int at = r0 + j;
        const __nv_bfloat16* sv = at < TAPS - 1 ? (cs + at * C + v_off + c8) : (P + (size_t)(at - (TAPS - 1)) * PW + v_off + c8);
        cp16(&sm.u.conv.raw_a[j][c8], sv);
    }
    commit();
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
    wait<0>();
    __syncthreads();

    // Conv1d + SiLU for full DV=128 V
    {
        const int j0 = half * 16;
        float v0f = __bfloat162float(sm.u.conv.raw_a[j0][ch]);
        float v1f = __bfloat162float(sm.u.conv.raw_a[j0 + 1][ch]);
        float v2f = __bfloat162float(sm.u.conv.raw_a[j0 + 2][ch]);
#pragma unroll
        for (int dj = 0; dj < 16; ++dj) {
            const int j = j0 + dj;
            if (j < n) {
                const float v3f = __bfloat162float(sm.u.conv.raw_a[j + 3][ch]);
                const float av = __fmaf_rn(wv[3], v3f, __fmaf_rn(wv[2], v2f, __fmaf_rn(wv[1], v1f, wv[0] * v0f)));
                sm.V_bf[j][ch] = __float2bfloat16_rn(gdn_wy::fast_silu(av));
                v0f = v1f; v1f = v2f; v2f = v3f;
            } else {
                sm.V_bf[j][ch] = __float2bfloat16_rn(0.0f);
            }
        }
    }
    __syncthreads();

    // K @ K^T -> A (and lower-left T_bf), Q @ K^T -> global g_QK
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
        if (is_qk == 0) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int r = rm + g8 + 8 * (e >> 1);
                    const int c = rn + nt * 8 + 2 * t4 + (e & 1);
                    const float dg = (r >= c && r < n && c < n) ? __expf(sm.G_s[r] - sm.G_s[c]) : 0.0f;
                    const float av = (r > c && r < n) ? (sm.beta_s[r] * dg * acc[nt][e]) : 0.0f;
                    sm.u.A[r][c] = av;
                    if (r >= 16 && c < 16) sm.T_bf[r][c] = __float2bfloat16_rn(av);
                    else if (r < 16 && c >= 16) sm.T_bf[r][c] = __float2bfloat16_rn(0.0f);
                }
        } else {
            // Pack contiguous (c, c+1) pairs into bf16x2 stores (2x fewer global store txns!).
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r = rm + g8 + 8 * h;
                    const int c = rn + nt * 8 + 2 * t4;
                    const float dg0 = (r >= c && r < n && c < n) ? __expf(sm.G_s[r] - sm.G_s[c]) : 0.0f;
                    const float dg1 = (r >= c + 1 && r < n && c + 1 < n) ? __expf(sm.G_s[r] - sm.G_s[c + 1]) : 0.0f;
                    *reinterpret_cast<__nv_bfloat162*>(g_QK + r * CS + c) =
                        __floats2bfloat162_rn(dg0 * acc[nt][2 * h], dg1 * acc[nt][2 * h + 1]);
                }
        }
    }
    __syncthreads();

    // Invert diagonal 16x16 blocks of (I + A) in warps 0..1 while warps 4..7 emit coalesced uint4 Qs, Kd, and K*eG;
    // warps 0..1 use a 64-thread named barrier so warp 0 immediately runs inv32 MMAs overlapped with warps 4..7!
    if (warp < 2) {
        if (warp == 0) gdn_wy::inv16_lower(sm.u.A, 0, sm.T_bf, lane, n);
        else gdn_wy::inv16_lower(sm.u.A, 16, sm.T_bf, lane, n);
        asm volatile("bar.sync 1, 64;" ::: "memory");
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
    } else if (warp >= 4) {
        const int r_off = (tid - 128) >> 4;
        const int v_idx = (tid - 128) & 15;
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int j = r_off; j < CS; j += 8) {
            if (j < n) {
                const uint4 q4 = *reinterpret_cast<const uint4*>(&sm.Q_bf[j][v_idx * 8]);
                const uint4 k4 = *reinterpret_cast<const uint4*>(&sm.K_bf[j][v_idx * 8]);
                const float eg = sm.eG_s[j], ed = sm.eGd_s[j];
                const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&q4);
                const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&k4);
                uint4 qs4, kd4, keg4;
                __nv_bfloat162* qsp = reinterpret_cast<__nv_bfloat162*>(&qs4);
                __nv_bfloat162* kdp = reinterpret_cast<__nv_bfloat162*>(&kd4);
                __nv_bfloat162* kegp = reinterpret_cast<__nv_bfloat162*>(&keg4);
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float2 qf = __bfloat1622float2(qp[u]);
                    const float2 kf = __bfloat1622float2(kp[u]);
                    qsp[u] = __floats2bfloat162_rn(qf.x * eg, qf.y * eg);
                    kdp[u] = __floats2bfloat162_rn(kf.x * ed, kf.y * ed);
                    kegp[u] = __floats2bfloat162_rn(kf.x * eg, kf.y * eg);
                }
                reinterpret_cast<uint4*>(g_QS + j * DK)[v_idx] = qs4;
                reinterpret_cast<uint4*>(g_KD + j * DK)[v_idx] = kd4;
                *reinterpret_cast<uint4*>(&sm.Q_bf[j][v_idx * 8]) = keg4;
            } else {
                reinterpret_cast<uint4*>(g_QS + j * DK)[v_idx] = z4;
                reinterpret_cast<uint4*>(g_KD + j * DK)[v_idx] = z4;
                *reinterpret_cast<uint4*>(&sm.Q_bf[j][v_idx * 8]) = z4;
            }
        }
    }
    __syncthreads();
    for (int e = tid; e < CS * CS; e += 256) {
        const int r = e >> 5, c = e & 31;
        sm.T_bf[r][c] = __float2bfloat16_rn(__bfloat162float(sm.T_bf[r][c]) * sm.beta_s[c]);
    }
    __syncthreads();

    // W = T @ (K * exp(G)) and U_raw = T @ V -> global scratch
    float w_acc[4][4] = {}, u_acc[4][4] = {};
    for (int k0 = 0; k0 < CS; k0 += 16) {
        uint32_t ta[4];
        ldmatrix4(ta, &sm.T_bf[w2m * 16 + (lane & 15)][k0 + (lane >> 4) * 8]);
#pragma unroll
        for (int nt = 0; nt < 4; nt += 2) {
            uint32_t kb[4], vb[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(kb[0]), "=r"(kb[1]), "=r"(kb[2]), "=r"(kb[3])
                         : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.Q_bf[k0 + (lane & 15)][w4n * 32 + nt * 8 + (lane >> 4) * 8]))));
            mma(w_acc[nt], ta, kb[0], kb[1]);
            mma(w_acc[nt + 1], ta, kb[2], kb[3]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(vb[0]), "=r"(vb[1]), "=r"(vb[2]), "=r"(vb[3])
                         : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.V_bf[k0 + (lane & 15)][w4n * 32 + nt * 8 + (lane >> 4) * 8]))));
            mma(u_acc[nt], ta, vb[0], vb[1]);
            mma(u_acc[nt + 1], ta, vb[2], vb[3]);
        }
    }
    // Coalesce g_W & g_U stores via already-free sm.Q_bf & sm.V_bf -> uint4 (16B) global stores (8x fewer store txns!).
    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = w2m * 16 + g8 + 8 * h;
            const int c = w4n * 32 + nt * 8 + 2 * t4;
            *reinterpret_cast<__nv_bfloat162*>(&sm.Q_bf[r][c]) =
                r < n ? __floats2bfloat162_rn(w_acc[nt][2 * h], w_acc[nt][2 * h + 1]) : __floats2bfloat162_rn(0.0f, 0.0f);
            *reinterpret_cast<__nv_bfloat162*>(&sm.V_bf[r][c]) =
                r < n ? __floats2bfloat162_rn(u_acc[nt][2 * h], u_acc[nt][2 * h + 1]) : __floats2bfloat162_rn(0.0f, 0.0f);
        }
    __syncthreads();
    for (int e = tid; e < CS * (DK / 8); e += 256) {
        const int r = e >> 4, c8 = (e & 15) * 8;
        *reinterpret_cast<uint4*>(g_W + r * DK + c8) = *reinterpret_cast<const uint4*>(&sm.Q_bf[r][c8]);
        *reinterpret_cast<uint4*>(g_U + r * DV + c8) = *reinterpret_cast<const uint4*>(&sm.V_bf[r][c8]);
    }
}

// Stage 2: inter-chunk recurrence (grid=(NV, 16), V_TILE=8 transposed S^T[128,8], block=128, 48 KiB SMEM -> 2 CTAs/SM).
// Parallel MMA1 (W @ S^T) + MMA2 (Qs @ S^T) across warp halves + 2-stage cross-chunk cp.async double-buffering.
template <int NV>
__device__ __forceinline__ void recur(
        const float* __restrict__ state_in, float* __restrict__ state_out,
        int rows, unsigned char* __restrict__ ws) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    RecurSmem& sm = *reinterpret_cast<RecurSmem*>(smem_raw);

    const int hv = blockIdx.x, v0 = blockIdx.y * V_TILE;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g8 = lane >> 2, t4 = lane & 3;
    const int wm = warp & 1;       // MMA 1 (warps 0..1) and MMA 2 (warps 2..3) each split CS=32 into 2x16
    const int is_oi = warp >> 1;   // 0 -> W@S^T, 1 -> Qs@S^T in parallel!
    const int chunks = (rows + CS - 1) / CS;

    // Coalesced float4 prologue load of state_in[v0..v0+7][0..127] through SMEM (4 KiB inside W_bf[0]) -> S_t[2][4] (8 regs).
    const size_t sbase = (size_t)hv * DV * DK;
    float (*S_stage)[DK] = reinterpret_cast<float (*)[DK]>(&sm.W_bf[0][0][0]);
    for (int e = tid; e < V_TILE * (DK / 4); e += 128) {
        const int vr = e / (DK / 4), k4 = (e % (DK / 4)) * 4;
        *reinterpret_cast<float4*>(&S_stage[vr][k4]) =
            *reinterpret_cast<const float4*>(state_in + sbase + (size_t)(v0 + vr) * DK + k4);
    }
    __syncthreads();
    // Each of 4 warps owns [32, V_TILE=8] of S^T (2 m16n8 tiles -> S_t[2][4] = 8 FP32 regs/thread).
    float S_t[2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int ka = warp * 32 + mt * 16 + g8;
        const int kb = ka + 8;
        S_t[mt][0] = S_stage[2 * t4 + 0][ka];
        S_t[mt][1] = S_stage[2 * t4 + 1][ka];
        S_t[mt][2] = S_stage[2 * t4 + 0][kb];
        S_t[mt][3] = S_stage[2 * t4 + 1][kb];
    }
    __syncthreads();

    auto issue_chunk = [&](int ci, int st) {
        unsigned char* slot = ws + ((size_t)ci * NV + hv) * SLOT_BYTES;
        const __nv_bfloat16* g_W  = reinterpret_cast<const __nv_bfloat16*>(slot + OFF_W);
        const __nv_bfloat16* g_U  = reinterpret_cast<const __nv_bfloat16*>(slot + OFF_U);
        const __nv_bfloat16* g_QS = reinterpret_cast<const __nv_bfloat16*>(slot + OFF_QS);
        for (int e = tid; e < CS * (DK / 8); e += 128) {
            const int r = e / (DK / 8), c8 = (e % (DK / 8)) * 8;
            cp16(&sm.W_bf[st][r][c8], g_W + r * DK + c8);
            cp16(&sm.QS_bf[st][r][c8], g_QS + r * DK + c8);
        }
        if (tid < CS) cp16(&sm.U_raw[st][tid][0], g_U + tid * DV + v0);
        commit();
    };

    grid_wait();
    grid_launch();
    if (chunks > 0) issue_chunk(0, 0);

    for (int ci = 0; ci < chunks; ++ci) {
        const int st = ci & 1;
        const int n = min(CS, rows - ci * CS);
        unsigned char* slot = ws + ((size_t)ci * NV + hv) * SLOT_BYTES;
        __nv_bfloat16* g_U        = reinterpret_cast<__nv_bfloat16*>(slot + OFF_U);
        const __nv_bfloat16* g_KD = reinterpret_cast<const __nv_bfloat16*>(slot + OFF_KD);
        __nv_bfloat16* g_OI       = reinterpret_cast<__nv_bfloat16*>(slot + OFF_OI);
        const float gl = *reinterpret_cast<const float*>(slot + OFF_GL);

        // Stage S_t -> S_bf[8][128] and issue Kd async load while waiting for current chunk's W/QS/U_raw.
        for (int e = tid; e < CS * (DK / 8); e += 128) {
            const int r = e / (DK / 8), c8 = (e % (DK / 8)) * 8;
            cp16(&sm.Kd_bf[r][c8], g_KD + r * DK + c8);
        }
        commit();
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int ka = warp * 32 + mt * 16 + g8;
            const int kb = ka + 8;
            sm.S_bf[2 * t4 + 0][ka] = __float2bfloat16_rn(S_t[mt][0]);
            sm.S_bf[2 * t4 + 1][ka] = __float2bfloat16_rn(S_t[mt][1]);
            sm.S_bf[2 * t4 + 0][kb] = __float2bfloat16_rn(S_t[mt][2]);
            sm.S_bf[2 * t4 + 1][kb] = __float2bfloat16_rn(S_t[mt][3]);
        }
        wait<1>();
        __syncthreads();

        // Parallel MMA 1 (warps 0..1: W[32,128] @ S^T[128,8]) & MMA 2 (warps 2..3: Qs[32,128] @ S^T[128,8])!
        float acc[4] = {};
        const __nv_bfloat16 (*A_src)[DK + 8] = is_oi ? sm.QS_bf[st] : sm.W_bf[st];
        for (int k0 = 0; k0 < DK; k0 += 16) {
            uint32_t a[4], b0, b1;
            ldmatrix4(a, &A_src[wm * 16 + (lane & 15)][k0 + (lane >> 4) * 8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(b0), "=r"(b1)
                         : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.S_bf[lane & 7][k0 + ((lane >> 3) & 1) * 8]))));
            mma(acc, a, b0, b1);
        }
        const int c0 = 2 * t4;
        if (!is_oi) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = wm * 16 + g8 + 8 * h;
                const __nv_bfloat162 ur2 = *reinterpret_cast<const __nv_bfloat162*>(&sm.U_raw[st][r][c0]);
                const float2 urf = __bfloat1622float2(ur2);
                const __nv_bfloat162 un2 = (r < n)
                    ? __floats2bfloat162_rn(urf.x - acc[2 * h + 0], urf.y - acc[2 * h + 1])
                    : __floats2bfloat162_rn(0.0f, 0.0f);
                *reinterpret_cast<__nv_bfloat162*>(&sm.U_bf[r][c0]) = un2;
            }
        } else {
            // Stage O_inter into already-free sm.S_bf (1088 BF16 >= 32*8) for coalesced uint4 global stores!
            __nv_bfloat16 (*oi_s)[V_TILE] = reinterpret_cast<__nv_bfloat16 (*)[V_TILE]>(&sm.S_bf[0][0]);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = wm * 16 + g8 + 8 * h;
                *reinterpret_cast<__nv_bfloat162*>(&oi_s[r][c0]) =
                    (r < n) ? __floats2bfloat162_rn(acc[2 * h + 0], acc[2 * h + 1])
                            : __floats2bfloat162_rn(0.0f, 0.0f);
            }
        }

#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int e = 0; e < 4; ++e) S_t[mt][e] *= gl;
        wait<0>();
        __syncthreads();
        // Coalesced uint4 (16B = full V_TILE=8 row) stores for both g_U and g_OI (4x fewer store txns!).
        if (tid < CS) {
            *reinterpret_cast<uint4*>(g_U + tid * DV + v0) = *reinterpret_cast<const uint4*>(&sm.U_bf[tid][0]);
        } else if (tid < 2 * CS) {
            const int r = tid - CS;
            const __nv_bfloat16 (*oi_s)[V_TILE] = reinterpret_cast<const __nv_bfloat16 (*)[V_TILE]>(&sm.S_bf[0][0]);
            *reinterpret_cast<uint4*>(g_OI + r * DV + v0) = *reinterpret_cast<const uint4*>(&oi_s[r][0]);
        }

        // Prefetch next chunk's W, QS, U_raw into alternate stage while running MMA 3!
        if (ci + 1 < chunks) issue_chunk(ci + 1, st ^ 1);

        // MMA 3: S^T[128,8] += Kd^T[128,32] @ U_new[32,8] (4 warps split DK into 4x32 = 2x m16n8/warp).
        for (int k0 = 0; k0 < CS; k0 += 16) {
            uint32_t b0, b1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(b0), "=r"(b1)
                         : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.U_bf[k0 + (lane & 15)][0]))));
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                uint32_t a[4];
                const int k_base = warp * 32 + mt * 16;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                             : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.Kd_bf[k0 + (lane & 7) + (lane >> 4) * 8][k_base + ((lane >> 3) & 1) * 8]))));
                mma(S_t[mt], a, b0, b1);
            }
        }
        __syncthreads();
    }

    // Coalesced float4 epilogue store via SMEM.
    wait<0>();
    __syncthreads();
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int ka = warp * 32 + mt * 16 + g8;
        const int kb = ka + 8;
        S_stage[2 * t4 + 0][ka] = S_t[mt][0];
        S_stage[2 * t4 + 1][ka] = S_t[mt][1];
        S_stage[2 * t4 + 0][kb] = S_t[mt][2];
        S_stage[2 * t4 + 1][kb] = S_t[mt][3];
    }
    __syncthreads();
    for (int e = tid; e < V_TILE * (DK / 4); e += 128) {
        const int vr = e / (DK / 4), k4 = (e % (DK / 4)) * 4;
        *reinterpret_cast<float4*>(state_out + sbase + (size_t)(v0 + vr) * DK + k4) =
            *reinterpret_cast<const float4*>(&S_stage[vr][k4]);
    }
}

// Stage 2b: 2-CTA Split-DK Cluster recurrence (grid=(NV, 16, 2) = 256 CTAs on TP4 -> 100% of 188 SMs!, 35.97 KiB SMEM -> 2 CTAs/SM!).
// True Kd_bf[2] double-buffering + dedicated OI_bf + padded part[V_TILE+2] float2 DSMEM: 1 commit/wait, 0 loop-bottom barrier!
struct RecurSmemC2 {
    __nv_bfloat16 W_bf[2][CS][64 + 8];      // 9,216 B
    __nv_bfloat16 QS_bf[2][CS][64 + 8];     // 9,216 B
    __nv_bfloat16 Kd_bf[2][CS][64 + 8];     // 9,216 B (true double-buffered -> 1 commit/chunk overlapped with entire chunk!)
    __nv_bfloat16 U_raw[2][CS][V_TILE];     // 1,024 B
    __nv_bfloat16 S_bf[V_TILE][64 + 8];     // 1,152 B
    __nv_bfloat16 U_bf[CS][V_TILE];         // 512 B
    __nv_bfloat16 OI_bf[CS][V_TILE];        // 512 B (dedicated, stops S_bf aliasing!)
    float part[2][2][CS][V_TILE + 2];       // 5,120 B (padded -> 0 bank conflicts & vectorized float2 DSMEM!)
};
static_assert(sizeof(RecurSmemC2) <= 36864, "RecurSmemC2 fits 36 KiB (2 CTAs/SM on sm_120)");

template <int NV>
__device__ __forceinline__ void recur_c2(
        const float* __restrict__ state_in, float* __restrict__ state_out,
        int rows, unsigned char* __restrict__ ws) {
#if __CUDA_ARCH__ >= 900
    extern __shared__ __align__(16) unsigned char smem_raw[];
    RecurSmemC2& sm = *reinterpret_cast<RecurSmemC2*>(smem_raw);
    auto cluster = cooperative_groups::this_cluster();

    const int hv = blockIdx.x, v0 = blockIdx.y * V_TILE, z = blockIdx.z;
    const int dk0 = z * 64;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g8 = lane >> 2, t4 = lane & 3;
    const int wm = warp & 1;
    const int is_oi = warp >> 1;
    const int chunks = (rows + CS - 1) / CS;

    const size_t sbase = (size_t)hv * DV * DK;
    float (*S_stage)[64] = reinterpret_cast<float (*)[64]>(&sm.W_bf[0][0][0]);
    for (int e = tid; e < V_TILE * (64 / 4); e += 128) {
        const int vr = e / (64 / 4), k4 = (e % (64 / 4)) * 4;
        *reinterpret_cast<float4*>(&S_stage[vr][k4]) =
            *reinterpret_cast<const float4*>(state_in + sbase + (size_t)(v0 + vr) * DK + dk0 + k4);
    }
    __syncthreads();
    // Each of 4 warps owns [16, V_TILE=8] of S_half^T (1 m16n8 tile -> 4 FP32 regs/thread!).
    float S_t[4];
    {
        const int ka = warp * 16 + g8;
        const int kb = ka + 8;
        S_t[0] = S_stage[2 * t4 + 0][ka];
        S_t[1] = S_stage[2 * t4 + 1][ka];
        S_t[2] = S_stage[2 * t4 + 0][kb];
        S_t[3] = S_stage[2 * t4 + 1][kb];
    }
    __syncthreads();

    auto issue_chunk = [&](int ci, int st) {
        unsigned char* slot = ws + ((size_t)ci * NV + hv) * SLOT_BYTES;
        const __nv_bfloat16* g_W  = reinterpret_cast<const __nv_bfloat16*>(slot + OFF_W);
        const __nv_bfloat16* g_U  = reinterpret_cast<const __nv_bfloat16*>(slot + OFF_U);
        const __nv_bfloat16* g_QS = reinterpret_cast<const __nv_bfloat16*>(slot + OFF_QS);
        const __nv_bfloat16* g_KD = reinterpret_cast<const __nv_bfloat16*>(slot + OFF_KD);
        for (int e = tid; e < CS * (64 / 8); e += 128) {
            const int r = e / (64 / 8), c8 = (e % (64 / 8)) * 8;
            cp16(&sm.W_bf[st][r][c8], g_W + r * DK + dk0 + c8);
            cp16(&sm.QS_bf[st][r][c8], g_QS + r * DK + dk0 + c8);
            cp16(&sm.Kd_bf[st][r][c8], g_KD + r * DK + dk0 + c8);
        }
        if (tid < CS) cp16(&sm.U_raw[st][tid][0], g_U + tid * DV + v0);
        commit();
    };

    grid_wait();
    grid_launch();
    if (chunks > 0) issue_chunk(0, 0);

    for (int ci = 0; ci < chunks; ++ci) {
        const int st = ci & 1;
        const int n = min(CS, rows - ci * CS);
        unsigned char* slot = ws + ((size_t)ci * NV + hv) * SLOT_BYTES;
        __nv_bfloat16* g_U  = reinterpret_cast<__nv_bfloat16*>(slot + OFF_U);
        __nv_bfloat16* g_OI = reinterpret_cast<__nv_bfloat16*>(slot + OFF_OI);
        const float gl = *reinterpret_cast<const float*>(slot + OFF_GL);

        {
            const int ka = warp * 16 + g8;
            const int kb = ka + 8;
            sm.S_bf[2 * t4 + 0][ka] = __float2bfloat16_rn(S_t[0]);
            sm.S_bf[2 * t4 + 1][ka] = __float2bfloat16_rn(S_t[1]);
            sm.S_bf[2 * t4 + 0][kb] = __float2bfloat16_rn(S_t[2]);
            sm.S_bf[2 * t4 + 1][kb] = __float2bfloat16_rn(S_t[3]);
        }
        wait<0>();
        __syncthreads();
        // Overlap ci+1's ENTIRE 4-matrix load (W, QS, Kd, U_raw) into st^1 behind MMA 1/2 + cluster.sync + DSMEM + MMA 3!
        if (ci + 1 < chunks) issue_chunk(ci + 1, st ^ 1);

        // Half-K MMA 1 (warps 0..1: W_half @ S_half^T) & MMA 2 (warps 2..3: QS_half @ S_half^T) — 4 k16 steps!
        float acc[4] = {};
        const __nv_bfloat16 (*A_src)[64 + 8] = is_oi ? sm.QS_bf[st] : sm.W_bf[st];
#pragma unroll
        for (int k0 = 0; k0 < 64; k0 += 16) {
            uint32_t a[4], b0, b1;
            ldmatrix4(a, &A_src[wm * 16 + (lane & 15)][k0 + (lane >> 4) * 8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(b0), "=r"(b1)
                         : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.S_bf[lane & 7][k0 + ((lane >> 3) & 1) * 8]))));
            mma(acc, a, b0, b1);
        }
        const int c0 = 2 * t4;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = wm * 16 + g8 + 8 * h;
            *reinterpret_cast<float2*>(&sm.part[st][is_oi][r][c0]) = make_float2(acc[2 * h + 0], acc[2 * h + 1]);
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) S_t[e] *= gl;
        cluster.sync();

        // Vectorized float2 DSMEM reduce on padded part[2][2][CS][V_TILE+2] (2x fewer DSMEM txns, 0 bank conflicts!).
        constexpr int PSTRIDE = V_TILE + 2;
        const float* peer_p0 = cluster.map_shared_rank(&sm.part[st][0][0][0], z ^ 1);
        const float* peer_p1 = cluster.map_shared_rank(&sm.part[st][1][0][0], z ^ 1);
        for (int idx = tid; idx < CS * (V_TILE / 2); idx += 128) {
            const int r = idx >> 2, c2 = (idx & 3) * 2;
            const int foff = r * PSTRIDE + c2;
            const __nv_bfloat162 ur2 = *reinterpret_cast<const __nv_bfloat162*>(&sm.U_raw[st][r][c2]);
            const float2 urf = __bfloat1622float2(ur2);
            const float2 l0 = *reinterpret_cast<const float2*>(&sm.part[st][0][r][c2]);
            const float2 p0 = *reinterpret_cast<const float2*>(peer_p0 + foff);
            *reinterpret_cast<__nv_bfloat162*>(&sm.U_bf[r][c2]) =
                (r < n) ? __floats2bfloat162_rn(urf.x - (l0.x + p0.x), urf.y - (l0.y + p0.y)) : __floats2bfloat162_rn(0.0f, 0.0f);
            if (z == 1) {
                const float2 l1 = *reinterpret_cast<const float2*>(&sm.part[st][1][r][c2]);
                const float2 p1 = *reinterpret_cast<const float2*>(peer_p1 + foff);
                *reinterpret_cast<__nv_bfloat162*>(&sm.OI_bf[r][c2]) =
                    (r < n) ? __floats2bfloat162_rn(l1.x + p1.x, l1.y + p1.y) : __floats2bfloat162_rn(0.0f, 0.0f);
            }
        }
        __syncthreads();
        if (tid < CS) {
            if (z == 0) {
                *reinterpret_cast<uint4*>(g_U + tid * DV + v0) = *reinterpret_cast<const uint4*>(&sm.U_bf[tid][0]);
            } else {
                *reinterpret_cast<uint4*>(g_OI + tid * DV + v0) = *reinterpret_cast<const uint4*>(&sm.OI_bf[tid][0]);
            }
        }

        // Half-K MMA 3: S_half^T[64, 8] += Kd_half^T[64, 32] @ U_bf[32, 8] (0 loop-bottom barrier!).
#pragma unroll
        for (int k0 = 0; k0 < CS; k0 += 16) {
            uint32_t b0, b1, a[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(b0), "=r"(b1)
                         : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.U_bf[k0 + (lane & 15)][0]))));
            const int k_base = warp * 16;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                         : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.Kd_bf[st][k0 + (lane & 7) + (lane >> 4) * 8][k_base + ((lane >> 3) & 1) * 8]))));
            mma(S_t, a, b0, b1);
        }
    }

    wait<0>();
    if (chunks > 0) cluster.sync();
    {
        const int ka = warp * 16 + g8;
        const int kb = ka + 8;
        S_stage[2 * t4 + 0][ka] = S_t[0];
        S_stage[2 * t4 + 1][ka] = S_t[1];
        S_stage[2 * t4 + 0][kb] = S_t[2];
        S_stage[2 * t4 + 1][kb] = S_t[3];
    }
    __syncthreads();
    for (int e = tid; e < V_TILE * (64 / 4); e += 128) {
        const int vr = e / (64 / 4), k4 = (e % (64 / 4)) * 4;
        *reinterpret_cast<float4*>(state_out + sbase + (size_t)(v0 + vr) * DK + dk0 + k4) =
            *reinterpret_cast<const float4*>(&S_stage[vr][k4]);
    }
#endif
}

// Stage 3: O = O_inter + QK @ U_new + fused gated RMSNorm + optional direct 1x64 kin() FP8G quant + conv shift.
template <int NK, int NV>
__device__ __forceinline__ void out_norm(
        const unsigned char* __restrict__ ws, const __nv_bfloat16* __restrict__ P,
        const __nv_bfloat16* __restrict__ norm_w, float eps, int rows,
        __nv_bfloat16* __restrict__ out, float* __restrict__ xs, __nv_bfloat16* __restrict__ conv,
        uint8_t* __restrict__ out_q = nullptr, float* __restrict__ out_s = nullptr) {
    constexpr int C = G<NK, NV>::C, PW = G<NK, NV>::PW;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    OutSmem& sm = *reinterpret_cast<OutSmem*>(smem_raw);

    const int ci = blockIdx.x, hv = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g8 = lane >> 2, t4 = lane & 3;
    const int w2m = warp >> 2, w4n = warp & 3;
    const int r0 = ci * CS, n = min(CS, rows - r0);

    grid_launch();
    const unsigned char* slot = ws + ((size_t)ci * NV + hv) * SLOT_BYTES;
    const __nv_bfloat16* g_U  = reinterpret_cast<const __nv_bfloat16*>(slot + OFF_U);
    const __nv_bfloat16* g_OI = reinterpret_cast<const __nv_bfloat16*>(slot + OFF_OI);
    const __nv_bfloat16* g_QK = reinterpret_cast<const __nv_bfloat16*>(slot + OFF_QK);
    // Stage g_QK (written by wy3_prep, already complete!) and preload norm_w BEFORE grid_wait() so 60 idle SMs overlap with wy3_recur!
    for (int e = tid; e < CS * (CS / 8); e += 256) {
        const int r = e / (CS / 8), c8 = (e % (CS / 8)) * 8;
        cp16(&sm.u.in.QK_bf[r][c8], g_QK + r * CS + c8);
    }
    commit();
    const uint2 nw_u = *reinterpret_cast<const uint2*>(norm_w + lane * 4);
    const float2 nw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw_u.x));
    const float2 nw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw_u.y));
    const float nw[4] = { nw0.x, nw0.y, nw1.x, nw1.y };
    grid_wait();

    for (int e = tid; e < CS * (DV / 8); e += 256) {
        const int r = e / (DV / 8), c8 = (e % (DV / 8)) * 8;
        cp16(&sm.u.in.U_bf[r][c8], g_U + r * DV + c8);
    }
    commit();

    float o_acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int c0 = w4n * 32 + nt * 8 + 2 * t4;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = w2m * 16 + g8 + 8 * h;
            if (r < n) {
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(g_OI + r * DV + c0));
                o_acc[nt][2 * h + 0] = f2.x;
                o_acc[nt][2 * h + 1] = f2.y;
            } else {
                o_acc[nt][2 * h + 0] = 0.0f;
                o_acc[nt][2 * h + 1] = 0.0f;
            }
        }
    }
    wait<0>();
    __syncthreads();

    for (int k0 = 0; k0 < CS; k0 += 16) {
        uint32_t a[4];
        ldmatrix4(a, &sm.u.in.QK_bf[w2m * 16 + (lane & 15)][k0 + (lane >> 4) * 8]);
#pragma unroll
        for (int nt = 0; nt < 4; nt += 2) {
            uint32_t b[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
                         : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.u.in.U_bf[k0 + (lane & 15)][w4n * 32 + nt * 8 + (lane >> 4) * 8]))));
            mma(o_acc[nt], a, b[0], b[1]);
            mma(o_acc[nt + 1], a, b[2], b[3]);
        }
    }
    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int c0 = w4n * 32 + nt * 8 + 2 * t4;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = w2m * 16 + g8 + 8 * h;
            if (r < n) {
                *reinterpret_cast<__nv_bfloat162*>(&sm.u.O_bf[r][c0]) =
                    __floats2bfloat162_rn(o_acc[nt][2 * h + 0], o_acc[nt][2 * h + 1]);
            }
        }
    }
    __syncthreads();

    // Fused gated RMSNorm: uint2 (4x BF16) vectorized pz / dst IO (norm_w preloaded before grid_wait).
    for (int j = warp; j < n; j += 8) {
        const int r = r0 + j;
        const uint2 y_u = *reinterpret_cast<const uint2*>(&sm.u.O_bf[j][lane * 4]);
        const float2 yf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&y_u.x));
        const float2 yf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&y_u.y));
        const float y[4] = { yf0.x, yf0.y, yf1.x, yf1.y };
        float ss = y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3];
        ss = warp_sum(ss);
        const float rinv = rsqrtf(ss * (1.0f / (float)DV) + eps);
        const uint2 z_u = *reinterpret_cast<const uint2*>(P + (size_t)r * PW + C + hv * DV + lane * 4);
        const float2 zf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&z_u.x));
        const float2 zf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&z_u.y));
        const float z[4] = { zf0.x, zf0.y, zf1.x, zf1.y };
        float o[4];
        float gs4 = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float yn = bf(bf(y[i] * rinv) * nw[i]);
            o[i] = bf(yn * __fdividef(1.0f, 1.0f + __expf(-z[i])));
            gs4 += o[i];
        }
        if (out != nullptr) {
            const __nv_bfloat162 ob0 = __floats2bfloat162_rn(o[0], o[1]);
            const __nv_bfloat162 ob1 = __floats2bfloat162_rn(o[2], o[3]);
            *reinterpret_cast<uint2*>(out + ((size_t)r * NV + hv) * DV + lane * 4) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&ob0), *reinterpret_cast<const uint32_t*>(&ob1));
        }
#if __CUDA_ARCH__ >= 890
        if (out_q != nullptr) {
            // Lanes 0..15 = exact GS=64 group hv*2+0; lanes 16..31 = exact GS=64 group hv*2+1 (1 shfl_xor(2) -> exact kin() order!).
            float am = fmaxf(fmaxf(fabsf(o[0]), fabsf(o[1])), fmaxf(fabsf(o[2]), fabsf(o[3])));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
            const float inv = am > 0.0f ? __fdividef(448.0f, am) : 0.0f;
            uint16_t e01, e23;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e01) : "f"(o[0] * inv), "f"(o[1] * inv));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e23) : "f"(o[2] * inv), "f"(o[3] * inv));
            const uint32_t q = static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16);
            const uint32_t qp = __shfl_xor_sync(0xffffffffu, q, 2);
            const int g64 = hv * 2 + (lane >> 4);
            if ((lane & 2) == 0) {
                const int chunk16 = (lane & 15) >> 2;
                const uint32_t w0 = (q & 0xFFFFu) | ((qp & 0xFFFFu) << 16);
                const uint32_t w1 = (q >> 16) | (qp & 0xFFFF0000u);
                *reinterpret_cast<uint2*>(out_q + (size_t)r * (NV * DV) + g64 * 64 + chunk16 * 16 + (lane & 1) * 8) =
                    make_uint2(w0, w1);
            }
            if ((lane & 15) == 0) out_s[(size_t)g64 * rows + r] = am * (1.0f / 448.0f);
        }
#endif
        if (xs) {
            gs4 += __shfl_xor_sync(0xffffffffu, gs4, 1);
            gs4 += __shfl_xor_sync(0xffffffffu, gs4, 2);
            gs4 += __shfl_xor_sync(0xffffffffu, gs4, 4);
            if ((lane & 7) == 0) xs[(size_t)r * (NV * (DV / 32)) + hv * (DV / 32) + (lane >> 3)] = gs4;
        }
    }

    // Fuse conv window shift into the final chunk's CTAs (prep is already finished): saves 30 launches/chunk!
    if (conv != nullptr && ci == static_cast<int>(gridDim.x) - 1) {
        constexpr int T = TAPS - 1;  // 3
        for (int ch = hv * 256 + tid; ch < C; ch += NV * 256) {
            __nv_bfloat16 n0, n1, n2;
            const int s0 = rows + 0, s1 = rows + 1, s2 = rows + 2;
            n0 = s0 < T ? conv[(size_t)s0 * C + ch] : P[(size_t)(s0 - T) * PW + ch];
            n1 = s1 < T ? conv[(size_t)s1 * C + ch] : P[(size_t)(s1 - T) * PW + ch];
            n2 = s2 < T ? conv[(size_t)s2 * C + ch] : P[(size_t)(s2 - T) * PW + ch];
            conv[(size_t)0 * C + ch] = n0;
            conv[(size_t)1 * C + ch] = n1;
            conv[(size_t)2 * C + ch] = n2;
        }
    }
}

}  // namespace gdn_wy3

extern "C" __global__ void __launch_bounds__(256, 2) fn_gdn_wy3_prep(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
        const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, int rows, unsigned char* __restrict__ ws) {
    gdn_wy3::prep<16, 32>(P, cs, cw, a_log, dt_bias, rows, ws);
}
extern "C" __global__ void __launch_bounds__(256, 2) fn_gdn_wy3_prep_h8(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
        const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, int rows, unsigned char* __restrict__ ws) {
    gdn_wy3::prep<8, 16>(P, cs, cw, a_log, dt_bias, rows, ws);
}
extern "C" __global__ void __launch_bounds__(256, 2) fn_gdn_wy3_prep_h4(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
        const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, int rows, unsigned char* __restrict__ ws) {
    gdn_wy3::prep<4, 8>(P, cs, cw, a_log, dt_bias, rows, ws);
}

extern "C" __global__ void __launch_bounds__(128, 2) fn_gdn_wy3_recur(
        const float* __restrict__ state_in, float* __restrict__ state_out,
        int rows, unsigned char* __restrict__ ws) {
    gdn_wy3::recur<32>(state_in, state_out, rows, ws);
}
extern "C" __global__ void __launch_bounds__(128, 2) fn_gdn_wy3_recur_h8(
        const float* __restrict__ state_in, float* __restrict__ state_out,
        int rows, unsigned char* __restrict__ ws) {
    gdn_wy3::recur<16>(state_in, state_out, rows, ws);
}
extern "C" __global__ void __launch_bounds__(128, 2) fn_gdn_wy3_recur_h4(
        const float* __restrict__ state_in, float* __restrict__ state_out,
        int rows, unsigned char* __restrict__ ws) {
    gdn_wy3::recur<8>(state_in, state_out, rows, ws);
}
extern "C" __global__ void __launch_bounds__(128, 2) fn_gdn_wy3_recur_h4_c2(
        const float* __restrict__ state_in, float* __restrict__ state_out,
        int rows, unsigned char* __restrict__ ws) {
    gdn_wy3::recur_c2<8>(state_in, state_out, rows, ws);
}

extern "C" __global__ void __launch_bounds__(256, 4) fn_gdn_wy3_out_norm(
        const unsigned char* __restrict__ ws, const __nv_bfloat16* __restrict__ P,
        const __nv_bfloat16* __restrict__ norm_w, float eps, int rows,
        __nv_bfloat16* __restrict__ out, float* __restrict__ xs, __nv_bfloat16* __restrict__ conv,
        uint8_t* __restrict__ out_q, float* __restrict__ out_s) {
    gdn_wy3::out_norm<16, 32>(ws, P, norm_w, eps, rows, out, xs, conv, out_q, out_s);
}
extern "C" __global__ void __launch_bounds__(256, 4) fn_gdn_wy3_out_norm_h8(
        const unsigned char* __restrict__ ws, const __nv_bfloat16* __restrict__ P,
        const __nv_bfloat16* __restrict__ norm_w, float eps, int rows,
        __nv_bfloat16* __restrict__ out, float* __restrict__ xs, __nv_bfloat16* __restrict__ conv,
        uint8_t* __restrict__ out_q, float* __restrict__ out_s) {
    gdn_wy3::out_norm<8, 16>(ws, P, norm_w, eps, rows, out, xs, conv, out_q, out_s);
}
extern "C" __global__ void __launch_bounds__(256, 4) fn_gdn_wy3_out_norm_h4(
        const unsigned char* __restrict__ ws, const __nv_bfloat16* __restrict__ P,
        const __nv_bfloat16* __restrict__ norm_w, float eps, int rows,
        __nv_bfloat16* __restrict__ out, float* __restrict__ xs, __nv_bfloat16* __restrict__ conv,
        uint8_t* __restrict__ out_q, float* __restrict__ out_s) {
    gdn_wy3::out_norm<4, 8>(ws, P, norm_w, eps, rows, out, xs, conv, out_q, out_s);
}

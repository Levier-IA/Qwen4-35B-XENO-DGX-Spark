// Flash Next's BF16 read-out prompt tiles: the down at three row tiles and the up+mix (flashnext_hcn.cuh's bodies).
#include "flashnext_hcn.cuh"

#define HCN_DOWN(NAME, MT)                                                                                                 \
    extern "C" __global__ void __launch_bounds__(hcn::DN_THREADS) NAME(                                                   \
        const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS, const float* __restrict__ SCALE,              \
        const uint2* __restrict__ W, float* __restrict__ PART, int M, int N, int K, int SK, int D, int NC, int SS,        \
        float eps) {                                                                                                       \
        hcn::down_body<MT, 3>(H, PSS, SCALE, W, PART, M, N, K, SK, D, NC, SS, eps);                                       \
    }

HCN_DOWN(fn_hcn_down2, 2)
HCN_DOWN(fn_hcn_down3, 3)
HCN_DOWN(fn_hcn_down4, 4)

#define HCN_DOWN_ACT(NAME, MT)                                                                                             \
    extern "C" __global__ void __launch_bounds__(hcn::DN_THREADS) NAME(                                                   \
        const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS, const float* __restrict__ SCALE,              \
        const uint2* __restrict__ W, __nv_bfloat16* __restrict__ ACT_OUT, __nv_bfloat16* __restrict__ INJ_OUT,            \
        int HAS_INJ, int M, int N, int K, int SK, int D, int NC, int SS, float eps) {                                     \
        hcn::down_body<MT, 3, false, true>(H, PSS, SCALE, W, nullptr, M, N, K, SK, D, NC, SS, eps, ACT_OUT, INJ_OUT,      \
                                           HAS_INJ);                                                                       \
    }

HCN_DOWN_ACT(fn_hcn_down2_act, 2)
HCN_DOWN_ACT(fn_hcn_down3_act, 3)
HCN_DOWN_ACT(fn_hcn_down4_act, 4)

extern "C" __global__ void __launch_bounds__(256) fn_hcn_up3(const __nv_bfloat16* __restrict__ ACT, const uint2* __restrict__ W,
                                                             const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS,
                                                             const float* __restrict__ SCALE, __nv_bfloat16* __restrict__ MIXED,
                                                             float* __restrict__ XSM, int M, int D, int NC, float eps) {
    hcn::upmix_body<3, 4>(ACT, W, H, PSS, SCALE, MIXED, XSM, M, D, NC, eps);
}

#define HCN_DOWN_FP8G(NAME, MT)                                                                                            \
    extern "C" __global__ void __launch_bounds__(hcn::DN_THREADS) NAME(                                                   \
        const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS, const float* __restrict__ SCALE,              \
        const uint4* __restrict__ W, const float2* __restrict__ WS, float* __restrict__ PART, int M, int N, int K, int D, \
        int NC, int SS, float eps) {                                                                                       \
        hcn::down_fp8g_body<MT, 3>(H, PSS, SCALE, W, WS, PART, M, N, K, D, NC, SS, eps);                                   \
    }

HCN_DOWN_FP8G(fn_hcn_down2_fp8g, 2)
HCN_DOWN_FP8G(fn_hcn_down3_fp8g, 3)
HCN_DOWN_FP8G(fn_hcn_down4_fp8g, 4)

#define HCN_DOWN_FP8G_ACT(NAME, MT)                                                                                        \
    extern "C" __global__ void __launch_bounds__(hcn::DN_FP8_ACT_THREADS) NAME(                                           \
        const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS, const float* __restrict__ SCALE,              \
        const uint4* __restrict__ W, const float2* __restrict__ WS, uint8_t* __restrict__ ACT_Q, float* __restrict__ ACT_SC,\
        __nv_bfloat16* __restrict__ INJ_OUT, int HAS_INJ, int M, int N, int K, int D, int NC, int SS, float eps) {        \
        hcn::down_fp8g_act_body<MT, 3>(H, PSS, SCALE, W, WS, ACT_Q, ACT_SC, INJ_OUT, HAS_INJ, M, N, K, D, NC, SS, eps);   \
    }

HCN_DOWN_FP8G_ACT(fn_hcn_down2_fp8g_act, 2)
HCN_DOWN_FP8G_ACT(fn_hcn_down3_fp8g_act, 3)
HCN_DOWN_FP8G_ACT(fn_hcn_down4_fp8g_act, 4)

#define HCN_DOWN_FP8G_ACT_SK2(NAME, MT)                                                                                    \
    extern "C" __global__ void __launch_bounds__(hcn::DN_FP8_SK2_THREADS) NAME(                                            \
        const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS, const float* __restrict__ SCALE,              \
        const uint4* __restrict__ W, const float2* __restrict__ WS, uint8_t* __restrict__ ACT_Q, float* __restrict__ ACT_SC,\
        __nv_bfloat16* __restrict__ INJ_OUT, int HAS_INJ, int M, int N, int K, int D, int NC, int SS, float eps) {        \
        hcn::down_fp8g_act_sk2_body<MT, 3>(H, PSS, SCALE, W, WS, ACT_Q, ACT_SC, INJ_OUT, HAS_INJ, M, N, K, D, NC, SS, eps);\
    }

HCN_DOWN_FP8G_ACT_SK2(fn_hcn_down2_fp8g_act_sk2, 2)
HCN_DOWN_FP8G_ACT_SK2(fn_hcn_down3_fp8g_act_sk2, 3)
HCN_DOWN_FP8G_ACT_SK2(fn_hcn_down4_fp8g_act_sk2, 4)

// Fused reduce_act + 1x64 kin()-layout E4M3 quantization (eliminates 64x redundant ACT quant in fn_hcn_up3_fp8g).
extern "C" __global__ void __launch_bounds__(256) fn_hcn_reduce_act_fp8g(
        const float* __restrict__ PART, uint8_t* __restrict__ ACT_Q, float* __restrict__ ACT_SC,
        __nv_bfloat16* __restrict__ INJ, int S, int LOW, int HAS_INJ, int NDN) {
#if __CUDA_ARCH__ >= 890
    using namespace hcn;
    __shared__ float wmax[8];
    __shared__ uint8_t sq[256];
    const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float raw = PART[static_cast<long long>(r) * NDN + tid];
    const float v = rbf(__fdiv_rn(rbf(raw), static_cast<float>(S)));
    const float a = rbf(tf_glue::tf_silu(v));
    if (HAS_INJ && tid < S) {
        const float raw_j = PART[static_cast<long long>(r) * NDN + LOW + tid];
        const float vj = rbf(__fdiv_rn(rbf(raw_j), static_cast<float>(S)));
        INJ[static_cast<long long>(r) * S + tid] = __float2bfloat16_rn(__fmul_rn(2.0f, bsig(vj)));
    }
    float am = fabsf(a);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
    if (lane == 0) wmax[warp] = am;
    __syncthreads();
    const int g = tid >> 6;  // 0..3 (groups of 64)
    const float am64 = fmaxf(wmax[g * 2], wmax[g * 2 + 1]);
    const float inv = am64 > 0.0f ? __fdividef(448.0f, am64) : 0.0f;
    uint16_t e2;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e2) : "f"(a * inv), "f"(0.0f));
    const int t16 = tid & 15;
    const int byte_pos = (t16 & 1) | ((t16 & 8) >> 2) | ((t16 & 6) << 1);
    sq[(tid & ~15) + byte_pos] = static_cast<uint8_t>(e2 & 0xFFu);
    __syncthreads();
    if (tid < 16) {
        reinterpret_cast<uint4*>(ACT_Q + static_cast<size_t>(r) * 256)[tid] = reinterpret_cast<const uint4*>(sq)[tid];
    }
    if (tid < 4) {
        ACT_SC[static_cast<size_t>(r) * 4 + tid] = fmaxf(wmax[tid * 2], wmax[tid * 2 + 1]) * (1.0f / 448.0f);
    }
#endif
}

extern "C" __global__ void __launch_bounds__(256) fn_hcn_up3_fp8g(
        const uint8_t* __restrict__ ACT_Q, const float* __restrict__ ACT_SC,
        const uint4* __restrict__ W, const float2* __restrict__ WS,
        const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS, const float* __restrict__ SCALE,
        __nv_bfloat16* __restrict__ MIXED, float* __restrict__ XSM, int M, int D, int NC, float eps) {
    hcn::upmix_fp8g_body<3, 4>(ACT_Q, ACT_SC, W, WS, H, PSS, SCALE, MIXED, XSM, M, D, NC, eps);
}

// D_TILE=16 (128 CTAs, 2x ACT reuse for <128 SMs / GB10) and D_TILE=8 (_d8, 256 CTAs for >=128 SMs / 188-SM TP4).
#define HCN_UPMIX_NORM_BF16(NAME, MT_, NT_)                                                                                \
    extern "C" __global__ void __launch_bounds__(128) NAME(                                                                \
        const __nv_bfloat16* __restrict__ ACT, const void* __restrict__ W,                                                 \
        const __nv_bfloat16* __restrict__ NORMED, __nv_bfloat16* __restrict__ MIXED, int M, int D) {                       \
        hcn::upmix_norm_decode_body<false, MT_, NT_>(ACT, W, nullptr, NORMED, MIXED, M, D);                                \
    }

#define HCN_UPMIX_NORM_FP8G(NAME, MT_, NT_)                                                                                \
    extern "C" __global__ void __launch_bounds__(128) NAME(                                                                \
        const __nv_bfloat16* __restrict__ ACT, const void* __restrict__ W, const float2* __restrict__ WS,                  \
        const __nv_bfloat16* __restrict__ NORMED, __nv_bfloat16* __restrict__ MIXED, int M, int D) {                       \
        hcn::upmix_norm_decode_body<true, MT_, NT_>(ACT, W, WS, NORMED, MIXED, M, D);                                      \
    }

HCN_UPMIX_NORM_BF16(fn_hcn_upmix_norm_bf16, 1, 2)
HCN_UPMIX_NORM_BF16(fn_hcn_upmix_norm_bf16_32, 2, 2)
HCN_UPMIX_NORM_BF16(fn_hcn_upmix_norm_bf16_64, 4, 2)
HCN_UPMIX_NORM_BF16(fn_hcn_upmix_norm_bf16_d8, 1, 1)
HCN_UPMIX_NORM_BF16(fn_hcn_upmix_norm_bf16_32_d8, 2, 1)
HCN_UPMIX_NORM_BF16(fn_hcn_upmix_norm_bf16_64_d8, 4, 1)

HCN_UPMIX_NORM_FP8G(fn_hcn_upmix_norm_fp8g, 1, 2)
HCN_UPMIX_NORM_FP8G(fn_hcn_upmix_norm_fp8g_32, 2, 2)
HCN_UPMIX_NORM_FP8G(fn_hcn_upmix_norm_fp8g_64, 4, 2)
HCN_UPMIX_NORM_FP8G(fn_hcn_upmix_norm_fp8g_d8, 1, 1)
HCN_UPMIX_NORM_FP8G(fn_hcn_upmix_norm_fp8g_32_d8, 2, 1)
HCN_UPMIX_NORM_FP8G(fn_hcn_upmix_norm_fp8g_64_d8, 4, 1)
HCN_UPMIX_NORM_FP8G(fn_hcn_upmix_norm_fp8g_96_d8, 6, 1)

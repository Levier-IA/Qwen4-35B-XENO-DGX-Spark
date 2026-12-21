// Device code of nvfp4/qmmf.cu (lines 14-298, comments and ATen dropped), its FP4, FP8 and FP8G modes plus BF16.

#include <algorithm>
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "common/glue_math.cuh"
#include "common/qmm_frag.cuh"

namespace tf_qmmf {

using namespace qmm_frag;

enum Mode : int { FP4 = 0, FP8 = 1, MXFP8 = 2, FP8G = 3, BF16 = 4 };

constexpr int GS = 64;

__device__ __forceinline__ uint32_t fp8pair(uint32_t w) {
    const uint32_t x = __byte_perm(w, 0u, 0x4140u);
    const uint32_t t = ((x & 0x007F007Fu) << 4) | ((x & 0x00800080u) << 8);
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(t), "r"(0x7B807B80u), "r"(0x80008000u));
    return r;
}

__device__ __forceinline__ void cp4z(void* dst, const void* src, bool live) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))), "l"(src), "r"(live ? 4 : 0) : "memory");
}

// UE8M0 has no zero encoding: byte 0 is 2^-127, byte 255 is NaN.
__device__ __forceinline__ float e8m0f(uint8_t b) {
    return __uint_as_float(b == 0 ? 0x00400000u : b == 255 ? 0x7FC00000u : uint32_t(b) << 23);
}

__device__ __forceinline__ uint32_t comp(const uint4& v, int c) { return c == 0 ? v.x : c == 1 ? v.y : c == 2 ? v.z : v.w; }

using tf_common::e4m3f;

template <int MODE, int BM, int BN, int WM, int WN, int STAGES>
struct Tile {
    static constexpr int THREADS = WM * WN * 32;
    static constexpr int MT = BM / WM / 16;
    static constexpr int NT = BN / WN / 8;
    static constexpr int ROW = GS * 2;
    static constexpr int CHUNKS = ROW / 16;
    static constexpr int X = BM * ROW;
    static constexpr int W = MODE == FP4 ? BN * GS / 2 : MODE == BF16 ? BN * GS * 2 : BN * GS;
    static constexpr int S = MODE == FP4 || MODE == FP8G ? BN * 4 : MODE == MXFP8 ? BN * 2 : 0;
    static constexpr int STAGE = (X + W + S + 127) / 128 * 128;
    static constexpr int PARTIALS = MT * NT * 4 * THREADS * 4;
    static constexpr int BARRIERS = MODE == BF16 && BN > 64 ? 128 : 0;
    static constexpr int SMEM = (STAGES * STAGE > PARTIALS ? STAGES * STAGE : PARTIALS) + BARRIERS;
};

template <int MODE, int BM, int BN, int WM, int WN, int STAGES, bool F32, bool CLUSTER, bool FUSE = false>
__device__ __forceinline__ void qmmf_body(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, float* __restrict__ part, int M, int N, int K, int SK, int npad, int ldx,
        int group, int ldy) {
    qmm_frag::grid_launch();
#define TF_QMMF_STRIDED
#define TF_QMMF_WFIRST
#include "qmmf_body.cuh"
#undef TF_QMMF_WFIRST
#undef TF_QMMF_STRIDED
}


template <int MODE, int BM, int BN, int WM, int WN, int STAGES, bool F32, bool CLUSTER, bool FUSE = false>
__global__ void __launch_bounds__(WM * WN * 32) qmmf_kernel(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, float* __restrict__ part, int M, int N, int K, int SK, int npad, int ldx,
        int group) {
    qmm_frag::grid_launch();  // a dependent launch: the body waits after its prologue's weight loads
#define TF_QMMF_WFIRST
#include "qmmf_body.cuh"
#undef TF_QMMF_WFIRST
}

// Grouped NVFP4 decode changes only the block's part and tile address; its arithmetic body stays the same.
struct ManyPart {
    const unsigned char* codes;
    const uint8_t* scales;
    void* out;
    float scale;
    int n, npad, tiles;
};
struct ManyParts { ManyPart p[4]; int count; };
static_assert(sizeof(ManyPart) == 40 && sizeof(ManyParts) == 168, "grouped launch ABI");

template <int BM, bool CLUSTER>
__device__ __forceinline__ void qmmf_many_body(const __nv_bfloat16* x, ManyParts parts,
                                               int M, int K, int SK, int ldx, int group) {
    constexpr int MODE = FP4, BN = 64, WM = 1, WN = 4, STAGES = 4;
    constexpr bool F32 = false, FUSE = false;
    int local_tile = int(blockIdx.x);
    const ManyPart* selected = nullptr;
    for (int i = 0; i < parts.count && i < 4; ++i) {
        if (local_tile < parts.p[i].tiles) { selected = &parts.p[i]; break; }
        local_tile -= parts.p[i].tiles;
    }
    if (selected == nullptr) return;
    const unsigned char* w = selected->codes;
    const uint8_t* bs = selected->scales;
    void* out = selected->out;
    float* part = nullptr;
    const float scale = selected->scale;
    const int N = selected->n, npad = selected->npad;
#define TF_QMMF_GROUPED
#include "qmmf_body.cuh"
#undef TF_QMMF_GROUPED
}

#define TF_QMMF_MANY(NAME, BM, CLUSTER) \
extern "C" __global__ void __launch_bounds__(128) NAME( \
        const __nv_bfloat16* x, ManyParts parts, int M, int K, int SK, int ldx, int group) { \
    qmmf_many_body<BM, CLUSTER>(x, parts, M, K, SK, ldx, group); \
}
TF_QMMF_MANY(tf_qmmf_many16, 16, false)
TF_QMMF_MANY(tf_qmmf_many16c, 16, true)
TF_QMMF_MANY(tf_qmmf_many32, 32, false)
TF_QMMF_MANY(tf_qmmf_many32c, 32, true)
TF_QMMF_MANY(tf_qmmf_many64, 64, false)
TF_QMMF_MANY(tf_qmmf_many64c, 64, true)
#undef TF_QMMF_MANY

// The shared down has one K slice; only the output address changes from the existing BF16/FP8G-weight product.
#define TF_SHARED_DOWN(NAME, BM, BN) \
extern "C" __global__ void __launch_bounds__(128) NAME( \
        const __nv_bfloat16* x, const unsigned char* w, float scale, float* out, \
        int M, int N, int K, int npad, int ldx, int group, int ldy) { \
    qmmf_body<BF16, BM, BN, 1, 4, 4, true, false, false>( \
        x, w, nullptr, scale, out, nullptr, M, N, K, 1, npad, ldx, group, ldy); \
}
TF_SHARED_DOWN(tf_qmmf_shared16_half, 16, 32)
TF_SHARED_DOWN(tf_qmmf_shared16, 16, 64)
TF_SHARED_DOWN(tf_qmmf_shared32, 32, 64)
TF_SHARED_DOWN(tf_qmmf_shared64, 64, 64)
#undef TF_SHARED_DOWN

#define TF_SHARED_DOWN_FP8G(NAME, BM, BN) \
extern "C" __global__ void __launch_bounds__(128) NAME( \
        const __nv_bfloat16* x, const unsigned char* w, const uint8_t* bs, float scale, float* out, \
        int M, int N, int K, int npad, int ldx, int group, int ldy) { \
    qmmf_body<FP8G, BM, BN, 1, 4, 4, true, false, false>( \
        x, w, bs, scale, out, nullptr, M, N, K, 1, npad, ldx, group, ldy); \
}
TF_SHARED_DOWN_FP8G(tf_qmmf_shared_fp8g16_half, 16, 32)
TF_SHARED_DOWN_FP8G(tf_qmmf_shared_fp8g16, 16, 64)
TF_SHARED_DOWN_FP8G(tf_qmmf_shared_fp8g32, 32, 64)
TF_SHARED_DOWN_FP8G(tf_qmmf_shared_fp8g64, 64, 64)
#undef TF_SHARED_DOWN_FP8G

// Fused hc_down + fn_hc_reduce_act (S=4, LOW=256, XS=nullptr): eliminates 80 launches + 80 s.hc_part roundtrips/step.
template <int MODE, int BM, int BN, int WN = 4, int WM = 1, int STAGES = 4>
__device__ __forceinline__ void qmmf_hc_act_body(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, __nv_bfloat16* __restrict__ inj_out, int has_inj,
        int M, int N, int K, int SK, int npad, int ldx, int group) {
    constexpr bool F32 = false, CLUSTER = true, FUSE = false;
    float* part = nullptr;
    qmm_frag::grid_launch();
#define TF_QMMF_WFIRST
#define TF_QMMF_HC_ACT
#include "qmmf_body.cuh"
#undef TF_QMMF_HC_ACT
#undef TF_QMMF_WFIRST
}

#define TF_HC_ACT(NAME, MODE, BM, BN) \
extern "C" __global__ void __launch_bounds__(128) NAME( \
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs, \
        float scale, void* __restrict__ out, __nv_bfloat16* __restrict__ inj_out, int has_inj, \
        int M, int N, int K, int SK, int npad, int ldx, int group) { \
    qmmf_hc_act_body<MODE, BM, BN, 4, 1, 4>(x, w, bs, scale, out, inj_out, has_inj, M, N, K, SK, npad, ldx, group); \
}
#define TF_HC_ACT_MW(NAME, MODE, BM, BN, WN, WM) \
extern "C" __global__ void __launch_bounds__((WM) * (WN) * 32) NAME( \
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs, \
        float scale, void* __restrict__ out, __nv_bfloat16* __restrict__ inj_out, int has_inj, \
        int M, int N, int K, int SK, int npad, int ldx, int group) { \
    qmmf_hc_act_body<MODE, BM, BN, WN, WM, 4>(x, w, bs, scale, out, inj_out, has_inj, M, N, K, SK, npad, ldx, group); \
}
#define TF_HC_ACT_MWS(NAME, MODE, BM, BN, WN, WM, STAGES_) \
extern "C" __global__ void __launch_bounds__((WM) * (WN) * 32) NAME( \
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs, \
        float scale, void* __restrict__ out, __nv_bfloat16* __restrict__ inj_out, int has_inj, \
        int M, int N, int K, int SK, int npad, int ldx, int group) { \
    qmmf_hc_act_body<MODE, BM, BN, WN, WM, STAGES_>(x, w, bs, scale, out, inj_out, has_inj, M, N, K, SK, npad, ldx, group); \
}
TF_HC_ACT_MW(tf_qmmf_hc_act_bf16_16q, BF16, 16, 16, 2, 1)
TF_HC_ACT_MW(tf_qmmf_hc_act_bf16_32q, BF16, 32, 16, 2, 2)
TF_HC_ACT_MW(tf_qmmf_hc_act_bf16_64q, BF16, 64, 16, 2, 4)
TF_HC_ACT_MWS(tf_qmmf_hc_act_bf16_96q, BF16, 96, 16, 2, 3, 3)
TF_HC_ACT_MW(tf_qmmf_hc_act_bf16_64h, BF16, 64, 32, 4, 2)
TF_HC_ACT(tf_qmmf_hc_act_bf16_16h, BF16, 16, 32)
TF_HC_ACT(tf_qmmf_hc_act_bf16_16, BF16, 16, 64)
TF_HC_ACT(tf_qmmf_hc_act_bf16_32h, BF16, 32, 32)
TF_HC_ACT(tf_qmmf_hc_act_bf16_32, BF16, 32, 64)
TF_HC_ACT(tf_qmmf_hc_act_bf16_64, BF16, 64, 64)
TF_HC_ACT_MW(tf_qmmf_hc_act_fp8g_16q, FP8G, 16, 16, 2, 1)
TF_HC_ACT_MW(tf_qmmf_hc_act_fp8g_32q, FP8G, 32, 16, 2, 2)
TF_HC_ACT_MW(tf_qmmf_hc_act_fp8g_64q, FP8G, 64, 16, 2, 4)
TF_HC_ACT_MWS(tf_qmmf_hc_act_fp8g_96q, FP8G, 96, 16, 2, 3, 3)
TF_HC_ACT_MW(tf_qmmf_hc_act_fp8g_64h, FP8G, 64, 32, 4, 2)
TF_HC_ACT(tf_qmmf_hc_act_fp8g_16h, FP8G, 16, 32)
TF_HC_ACT(tf_qmmf_hc_act_fp8g_16, FP8G, 16, 64)
TF_HC_ACT(tf_qmmf_hc_act_fp8g_32h, FP8G, 32, 32)
TF_HC_ACT(tf_qmmf_hc_act_fp8g_32, FP8G, 32, 64)
TF_HC_ACT(tf_qmmf_hc_act_fp8g_64, FP8G, 64, 64)
#undef TF_HC_ACT_MWS
#undef TF_HC_ACT_MW
#undef TF_HC_ACT

// Fused interleaved shared_gate + shared_up + SwiGLU (BN=64, WN=4, j=0 gate, j=1 up, full CLUSTER split-K):
// eliminates 80 launches + 80 shared_gate/up roundtrips/step and halves s.mixed reads.
template <int MODE, int BM>
__device__ __forceinline__ void qmmf_swiglu_body(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, int M, int N, int K, int SK, int npad, int ldx, int group) {
    constexpr int BN = 64, WM = 1, WN = 4, STAGES = 4;
    constexpr bool F32 = false, CLUSTER = true, FUSE = false;
    float* part = nullptr;
    qmm_frag::grid_launch();
#define TF_QMMF_WFIRST
#define TF_QMMF_SWIGLU
#include "qmmf_body.cuh"
#undef TF_QMMF_SWIGLU
#undef TF_QMMF_WFIRST
}

#define TF_SWIGLU(NAME, MODE, BM) \
extern "C" __global__ void __launch_bounds__(128) NAME( \
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs, \
        float scale, void* __restrict__ out, int M, int N, int K, int SK, int npad, int ldx, int group) { \
    qmmf_swiglu_body<MODE, BM>(x, w, bs, scale, out, M, N, K, SK, npad, ldx, group); \
}
TF_SWIGLU(tf_qmmf_swiglu_bf16_16, BF16, 16)
TF_SWIGLU(tf_qmmf_swiglu_bf16_32, BF16, 32)
TF_SWIGLU(tf_qmmf_swiglu_bf16_64, BF16, 64)
TF_SWIGLU(tf_qmmf_swiglu_fp8g_16, FP8G, 16)
TF_SWIGLU(tf_qmmf_swiglu_fp8g_32, FP8G, 32)
TF_SWIGLU(tf_qmmf_swiglu_fp8g_64, FP8G, 64)
#undef TF_SWIGLU

template <bool F32>
__global__ void reduce_kernel(const float* __restrict__ part, void* __restrict__ out, long long total, int SK,
                              float scale) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float acc = part[i];
    for (int s = 1; s < SK; ++s) acc = acc + part[s * total + i];
    acc = acc * scale;
    if (F32) reinterpret_cast<float*>(out)[i] = acc;
    else reinterpret_cast<__nv_bfloat16*>(out)[i] = __float2bfloat16_rn(acc);
}

template __global__ void qmmf_kernel<MXFP8, 16, 64, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<MXFP8, 16, 64, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<MXFP8, 32, 64, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<MXFP8, 32, 64, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<MXFP8, 64, 64, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<MXFP8, 64, 64, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<MXFP8, 64, 64, 1, 4, 4, false, false, true>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);

// The instances the Zig launchers load by name (the Python host instantiates these through its launch switch).
template __global__ void qmmf_kernel<FP8G, 16, 64, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8G, 16, 64, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8G, 32, 64, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8G, 32, 64, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8G, 64, 64, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8G, 64, 64, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8G, 64, 64, 1, 4, 4, false, false, true>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP4, 16, 64, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP4, 16, 64, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP4, 32, 64, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP4, 32, 64, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP4, 64, 64, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP4, 64, 64, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP4, 64, 64, 1, 4, 4, false, false, true>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP4, 16, 64, 1, 4, 4, true, false, false>(
    const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float,
    void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP4, 16, 64, 1, 4, 4, true, true, false>(
    const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float,
    void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP4, 32, 64, 1, 4, 4, true, false, false>(
    const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float,
    void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP4, 32, 64, 1, 4, 4, true, true, false>(
    const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float,
    void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP4, 64, 64, 1, 4, 4, true, false, false>(
    const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float,
    void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP4, 64, 64, 1, 4, 4, true, true, false>(
    const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float,
    void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP4, 64, 64, 1, 4, 4, true, false, true>(
    const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float,
    void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8, 16, 64, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8, 16, 64, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8, 32, 64, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8, 32, 64, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8, 64, 64, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8, 64, 64, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8, 64, 64, 1, 4, 4, false, false, true>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 16, 64, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 16, 64, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 32, 64, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 32, 64, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 64, 64, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 64, 64, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 64, 64, 1, 4, 4, false, false, true>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<MXFP8, 16, 64, 1, 4, 4, true, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<MXFP8, 16, 64, 1, 4, 4, true, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<MXFP8, 32, 64, 1, 4, 4, true, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<MXFP8, 32, 64, 1, 4, 4, true, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<MXFP8, 64, 64, 1, 4, 4, true, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<MXFP8, 64, 64, 1, 4, 4, true, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<MXFP8, 64, 64, 1, 4, 4, true, false, true>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8G, 16, 64, 1, 4, 4, true, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8G, 16, 64, 1, 4, 4, true, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8G, 32, 64, 1, 4, 4, true, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8G, 32, 64, 1, 4, 4, true, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8G, 64, 64, 1, 4, 4, true, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8G, 64, 64, 1, 4, 4, true, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8G, 64, 64, 1, 4, 4, true, false, true>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);







template __global__ void qmmf_kernel<BF16, 32, 32, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 32, 32, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 32, 32, 1, 4, 4, true, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 32, 32, 1, 4, 4, true, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8G, 32, 32, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8G, 32, 32, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8G, 32, 32, 1, 4, 4, true, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8G, 32, 32, 1, 4, 4, true, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);

template __global__ void qmmf_kernel<FP8, 16, 64, 1, 4, 4, true, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8, 16, 64, 1, 4, 4, true, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8, 32, 64, 1, 4, 4, true, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8, 32, 64, 1, 4, 4, true, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8, 64, 64, 1, 4, 4, true, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8, 64, 64, 1, 4, 4, true, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8, 64, 64, 1, 4, 4, true, false, true>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 16, 64, 1, 4, 4, true, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 16, 64, 1, 4, 4, true, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);

// Half tiles (32 columns a block) of the 16-row tile: the 64-column tile's sums, twice the blocks for a small grid.
template __global__ void qmmf_kernel<MXFP8, 16, 32, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<MXFP8, 16, 32, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<MXFP8, 16, 32, 1, 4, 4, true, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<MXFP8, 16, 32, 1, 4, 4, true, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 16, 32, 1, 4, 4, false, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 16, 32, 1, 4, 4, false, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 16, 32, 1, 4, 4, true, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 16, 32, 1, 4, 4, true, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
// TF_QMMF_HALF_BN: FP4, FP8 and FP8G half tiles, their n8 tiles 0-3 or 4-7 and those columns' scales.
#define HALF_N(MODE, F32, CLUSTER) \
    template __global__ void qmmf_kernel<MODE, 16, 32, 1, 4, 4, F32, CLUSTER, false>( \
        const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, \
        void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
#define HALF_N_ALL(MODE) \
    HALF_N(MODE, false, false) HALF_N(MODE, false, true) HALF_N(MODE, true, false) HALF_N(MODE, true, true)
HALF_N_ALL(FP4)
HALF_N_ALL(FP8)
HALF_N_ALL(FP8G)
#undef HALF_N_ALL
#undef HALF_N

template __global__ void qmmf_kernel<BF16, 32, 64, 1, 4, 4, true, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 32, 64, 1, 4, 4, true, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 64, 64, 1, 4, 4, true, false, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 64, 64, 1, 4, 4, true, true, false>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<BF16, 64, 64, 1, 4, 4, true, false, true>(const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
// The fused form at the decode row tiles: one block a 64-column tile adds its K slices in the cluster's slice order.
#define FUSE_DECODE(MODE, BM, F32) \
    template __global__ void qmmf_kernel<MODE, BM, 64, 1, 4, 4, F32, false, true>( \
        const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, \
        void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
FUSE_DECODE(MXFP8, 16, false)
FUSE_DECODE(MXFP8, 16, true)
FUSE_DECODE(MXFP8, 32, false)
FUSE_DECODE(MXFP8, 32, true)
FUSE_DECODE(BF16, 16, false)
FUSE_DECODE(BF16, 16, true)
FUSE_DECODE(BF16, 32, false)
FUSE_DECODE(BF16, 32, true)
FUSE_DECODE(FP8G, 16, false)
FUSE_DECODE(FP8G, 16, true)
FUSE_DECODE(FP8G, 32, false)
FUSE_DECODE(FP8G, 32, true)
#undef FUSE_DECODE
template __global__ void qmmf_kernel<FP8G, 16, 32, 1, 4, 4, false, false, true>(
    const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float,
    void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
template __global__ void qmmf_kernel<FP8G, 16, 32, 1, 4, 4, true, false, true>(
    const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float,
    void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
// Prompt tiles retain the same m16n8k16 chains and fused slice boundaries as the 64x64 instances.
#define BF16_PROMPT(F32, FUSE) \
    template __global__ void qmmf_kernel<BF16, 128, 128, 2, 4, 3, F32, false, FUSE>( \
        const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, \
        void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
BF16_PROMPT(false, false)
BF16_PROMPT(false, true)
BF16_PROMPT(true, false)
BF16_PROMPT(true, true)
#undef BF16_PROMPT

// Unsplit K32 needs no inter-slice partial buffer or bulk-copy barrier storage.
struct PromptK32Tile {
    static constexpr int THREADS = 256, MT = 4, NT = 4;
    static constexpr int ROW = 64, CHUNKS = ROW / 16;
    static constexpr int X = 128 * ROW, W = 128 * 32 * 2, S = 0;
    static constexpr int STAGE = (X + W + 127) / 128 * 128;
    static constexpr int BARRIERS = 0, SMEM = 3 * STAGE;
};

// Unsplit K32 staging keeps the parent's packed weights, K16 MMA chain and final output rounding.
static_assert(PromptK32Tile::SMEM == 49152, "K32 128x128 shared bytes");

template <bool F32>
__global__ void __launch_bounds__(256, 2) qmmf_prompt_k32_kernel(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, float* __restrict__ part, int M, int N, int K, int SK, int npad, int ldx,
        int group) {
    constexpr int MODE = BF16, BM = 128, BN = 128, WM = 2, WN = 4, STAGES = 3, BK = 32;
    constexpr bool CLUSTER = false, FUSE = false;
#define TF_QMMF_K32
#include "qmmf_body.cuh"
#undef TF_QMMF_K32
}
#define BF16_K32(F32) \
    template __global__ void qmmf_prompt_k32_kernel<F32>( \
        const __nv_bfloat16* __restrict__, const unsigned char* __restrict__, const uint8_t* __restrict__, float, \
        void* __restrict__, float* __restrict__, int, int, int, int, int, int, int);
BF16_K32(false)
BF16_K32(true)
#undef BF16_K32

// Native W8A8 FP8 Tensor Core 64x128 prompt tile for FP8G weights: 3 stages = 49.5 KiB SMEM, ~76 regs -> 2 blocks/SM, zero spills.
struct PromptFp8gTile {
    static constexpr int BM = 64, BN = 128, WM = 2, WN = 4, STAGES = 3;
    static constexpr int THREADS = WM * WN * 32;
    static constexpr int MT = BM / WM / 16;
    static constexpr int NT = BN / WN / 8;
    static constexpr int ROW = GS * 2;
    static constexpr int CHUNKS = ROW / 16;
    static constexpr int X = BM * ROW;
    static constexpr int W = BN * GS;
    static constexpr int S = BN * 4;
    static constexpr int STAGE = (X + W + S + 127) / 128 * 128;
    static constexpr int SMEM = STAGES * STAGE;
};
static_assert(PromptFp8gTile::SMEM == 50688, "FP8G 64x128 3-stage shared bytes");

#if __CUDA_ARCH__ >= 890
__device__ __forceinline__ float4 bf16x2_pair_to_f4(uint32_t u0, uint32_t u1) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1));
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}
__device__ __forceinline__ float max_abs_f4_(float4 f) {
    return fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)));
}
__device__ __forceinline__ uint32_t f4_to_e4m3x4_(float4 f, float inv) {
    uint16_t e0, e1;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e0) : "f"(f.x * inv), "f"(f.y * inv));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e1) : "f"(f.z * inv), "f"(f.w * inv));
    return static_cast<uint32_t>(e0) | (static_cast<uint32_t>(e1) << 16);
}
__device__ __forceinline__ void mma_fp8_zero_(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    const float z = 0.0f;
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(z));
}
__device__ __forceinline__ void mma_fp8_acc_(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

template <bool F32>
__device__ __forceinline__ void qmmf_prompt_fp8g_kernel(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, float* __restrict__ part, int M, int N, int K, int SK, int npad, int ldx,
        int group) {
    (void)part; (void)SK; (void)npad;
    using T = PromptFp8gTile;
    extern __shared__ __align__(128) unsigned char buf[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / T::WN, wn = warp % T::WN;
    const int KG = K / GS;
    const int2 at = tile_of(blockIdx.x, M, N, T::BM, T::BN, group);
    const int m0 = at.x, n0 = at.y;
    auto stage = [&](int s) { return buf + s * T::STAGE; };
    auto load = [&](int s, int g) {
        unsigned char* p = stage(s);
        for (int c = tid; c < T::BM * T::CHUNKS; c += T::THREADS) {
            const int r = c / T::CHUNKS, ch = c % T::CHUNKS;
            const int row = min(m0 + r, M - 1);
            cp16z(p + r * T::ROW + swz<T::CHUNKS>(r, ch) * 16, x + static_cast<size_t>(row) * ldx + g * GS + ch * 8,
                  m0 + r < M);
        }
        unsigned char* pw = p + T::X;
        constexpr int TILE_BYTES = 64 * GS;
        for (int c = tid; c < T::W / 16; c += T::THREADS) {
            const int t = c / (TILE_BYTES / 16), off = c % (TILE_BYTES / 16);
            cp16(pw + c * 16, w + (static_cast<size_t>(n0 / 64 + t) * KG + g) * TILE_BYTES + off * 16);
        }
        unsigned char* ps = pw + T::W;
        constexpr int STILE_BYTES = 64 * 4;
        for (int c = tid; c < T::S / 16; c += T::THREADS) {
            const int t = c / (STILE_BYTES / 16), off = c % (STILE_BYTES / 16);
            cp16(ps + c * 16, bs + (static_cast<size_t>(n0 / 64 + t) * KG + g) * STILE_BYTES + off * 16);
        }
    };
    float acc[T::MT][T::NT][4];
#pragma unroll
    for (int i = 0; i < T::MT; ++i)
#pragma unroll
        for (int j = 0; j < T::NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
#pragma unroll
    for (int s = 0; s < T::STAGES - 1; ++s) {
        if (s < KG) load(s, s);
        commit();
    }
    for (int it = 0; it < KG; ++it) {
        wait<T::STAGES - 2>();
        __syncthreads();
        const int next = it + T::STAGES - 1;
        if (next < KG) load(next % T::STAGES, next);
        commit();
        const unsigned char* p = stage(it % T::STAGES);
        const unsigned char* pw = p + T::X;
        const uint8_t* ps = pw + T::W;
        uint4 wq[T::NT];
        float s0[T::NT], s1[T::NT];
#pragma unroll
        for (int j = 0; j < T::NT; ++j) {
            const int jj = wn * T::NT + j;
            const int col = wn * (T::BN / T::WN) + j * 8 + (lane & 3) * 2;
            const uint2 sv = *reinterpret_cast<const uint2*>(ps + col * 4);
            s0[j] = __uint_as_float(sv.x);
            s1[j] = __uint_as_float(sv.y);
            wq[j] = reinterpret_cast<const uint4*>(pw)[jj * 32 + lane];
        }
#if __CUDA_ARCH__ >= 890
        uint32_t qa0[T::MT][4], qa1[T::MT][4];
        float xsa[T::MT], xsb[T::MT];
#pragma unroll
        for (int i = 0; i < T::MT; ++i) {
            uint32_t a0[4], a1[4], a2[4], a3[4];
            const int r = wm * (T::BM / T::WM) + i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
            ldmatrix4(a0, p + r * T::ROW + swz<T::CHUNKS>(r, 0 + (lane >> 4)) * 16);
            ldmatrix4(a1, p + r * T::ROW + swz<T::CHUNKS>(r, 2 + (lane >> 4)) * 16);
            ldmatrix4(a2, p + r * T::ROW + swz<T::CHUNKS>(r, 4 + (lane >> 4)) * 16);
            ldmatrix4(a3, p + r * T::ROW + swz<T::CHUNKS>(r, 6 + (lane >> 4)) * 16);
            const float4 fa0 = bf16x2_pair_to_f4(a0[0], a0[2]);
            const float4 fa1 = bf16x2_pair_to_f4(a1[0], a1[2]);
            const float4 fa2 = bf16x2_pair_to_f4(a2[0], a2[2]);
            const float4 fa3 = bf16x2_pair_to_f4(a3[0], a3[2]);
            const float4 fb0 = bf16x2_pair_to_f4(a0[1], a0[3]);
            const float4 fb1 = bf16x2_pair_to_f4(a1[1], a1[3]);
            const float4 fb2 = bf16x2_pair_to_f4(a2[1], a2[3]);
            const float4 fb3 = bf16x2_pair_to_f4(a3[1], a3[3]);
            float ama = fmaxf(fmaxf(max_abs_f4_(fa0), max_abs_f4_(fa1)), fmaxf(max_abs_f4_(fa2), max_abs_f4_(fa3)));
            float amb = fmaxf(fmaxf(max_abs_f4_(fb0), max_abs_f4_(fb1)), fmaxf(max_abs_f4_(fb2), max_abs_f4_(fb3)));
            ama = fmaxf(ama, __shfl_xor_sync(0xffffffffu, ama, 1));
            ama = fmaxf(ama, __shfl_xor_sync(0xffffffffu, ama, 2));
            amb = fmaxf(amb, __shfl_xor_sync(0xffffffffu, amb, 1));
            amb = fmaxf(amb, __shfl_xor_sync(0xffffffffu, amb, 2));
            const float inva = ama > 0.0f ? (448.0f / ama) : 0.0f;
            const float invb = amb > 0.0f ? (448.0f / amb) : 0.0f;
            xsa[i] = ama * (1.0f / 448.0f);
            xsb[i] = amb * (1.0f / 448.0f);
            qa0[i][0] = f4_to_e4m3x4_(fa0, inva);
            qa0[i][1] = f4_to_e4m3x4_(fb0, invb);
            qa0[i][2] = f4_to_e4m3x4_(fa1, inva);
            qa0[i][3] = f4_to_e4m3x4_(fb1, invb);
            qa1[i][0] = f4_to_e4m3x4_(fa2, inva);
            qa1[i][1] = f4_to_e4m3x4_(fb2, invb);
            qa1[i][2] = f4_to_e4m3x4_(fa3, inva);
            qa1[i][3] = f4_to_e4m3x4_(fb3, invb);
        }
#pragma unroll
        for (int j = 0; j < T::NT; ++j) {
#pragma unroll
            for (int i = 0; i < T::MT; ++i) {
                float d[4];
                mma_fp8_zero_(d, qa0[i], wq[j].x, wq[j].y);
                mma_fp8_acc_(d, qa1[i], wq[j].z, wq[j].w);
                acc[i][j][0] = __fmaf_rn(d[0], s0[j] * xsa[i], acc[i][j][0]);
                acc[i][j][1] = __fmaf_rn(d[1], s1[j] * xsa[i], acc[i][j][1]);
                acc[i][j][2] = __fmaf_rn(d[2], s0[j] * xsb[i], acc[i][j][2]);
                acc[i][j][3] = __fmaf_rn(d[3], s1[j] * xsb[i], acc[i][j][3]);
            }
        }
#endif
    }
    wait<0>();
    __syncthreads();
#pragma unroll
    for (int i = 0; i < T::MT; ++i)
#pragma unroll
        for (int j = 0; j < T::NT; ++j) {
            const int col = n0 + wn * (T::BN / T::WN) + j * 8 + (lane & 3) * 2;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * (T::BM / T::WM) + i * 16 + (lane >> 2) + h * 8;
                if (row >= M) continue;
                const float v0 = acc[i][j][2 * h] * scale, v1 = acc[i][j][2 * h + 1] * scale;
                if constexpr (F32) {
                    float* dst = reinterpret_cast<float*>(out) + static_cast<size_t>(row) * N + col;
                    if (col < N) dst[0] = v0;
                    if (col + 1 < N) dst[1] = v1;
                } else {
                    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(out) + static_cast<size_t>(row) * N + col;
                    if (col + 1 < N && (N & 1) == 0)
                        *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
                    else {
                        if (col < N) dst[0] = __float2bfloat16_rn(v0);
                        if (col + 1 < N) dst[1] = __float2bfloat16_rn(v1);
                    }
                }
            }
        }
}
extern "C" __global__ void __launch_bounds__(256, 2) tf_qmmf_prompt_fp8g_bf16(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, float* __restrict__ part, int M, int N, int K, int SK, int npad, int ldx,
        int group) {
    qmmf_prompt_fp8g_kernel<false>(x, w, bs, scale, out, part, M, N, K, SK, npad, ldx, group);
}
extern "C" __global__ void __launch_bounds__(256, 2) tf_qmmf_prompt_fp8g_f32(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, float* __restrict__ part, int M, int N, int K, int SK, int npad, int ldx,
        int group) {
    qmmf_prompt_fp8g_kernel<true>(x, w, bs, scale, out, part, M, N, K, SK, npad, ldx, group);
}

// 3-stage FP8G & BF16 64x64 cluster kernels (37.6 / 49.2 KiB SMEM -> 2 CTAs/SM on sm_120, eliminates M=33..64 1-CTA/SM 95%-idle tail cliff!).
extern "C" __global__ void __launch_bounds__(128) tf_qmmf_fp8g_64_s3_bf16_c(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, float* __restrict__ part, int M, int N, int K, int SK, int npad, int ldx,
        int group) {
    qmmf_body<FP8G, 64, 64, 1, 4, 3, false, true, false>(x, w, bs, scale, out, part, M, N, K, SK, npad, ldx, group, N);
}
extern "C" __global__ void __launch_bounds__(128) tf_qmmf_fp8g_64_s3_f32_c(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, float* __restrict__ part, int M, int N, int K, int SK, int npad, int ldx,
        int group) {
    qmmf_body<FP8G, 64, 64, 1, 4, 3, true, true, false>(x, w, bs, scale, out, part, M, N, K, SK, npad, ldx, group, N);
}
extern "C" __global__ void __launch_bounds__(128) tf_qmmf_bf16_64_s3_bf16_c(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, float* __restrict__ part, int M, int N, int K, int SK, int npad, int ldx,
        int group) {
    qmmf_body<BF16, 64, 64, 1, 4, 3, false, true, false>(x, w, bs, scale, out, part, M, N, K, SK, npad, ldx, group, N);
}
extern "C" __global__ void __launch_bounds__(128) tf_qmmf_bf16_64_s3_f32_c(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, float* __restrict__ part, int M, int N, int K, int SK, int npad, int ldx,
        int group) {
    qmmf_body<BF16, 64, 64, 1, 4, 3, true, true, false>(x, w, bs, scale, out, part, M, N, K, SK, npad, ldx, group, N);
}

// 3-stage FP8G & BF16 64x32 cluster kernels (WM=2, WN=4, 256t, 31.1/36.9 KiB SMEM -> 2-3 CTAs/SM):
// Eliminates 2x weight reads on TP4 out_proj/o_proj at M=33..64 (256 CTAs, 1x W vs 512 CTAs, 2x W = -84 MB FP8G/step!).
extern "C" __global__ void __launch_bounds__(256) tf_qmmf_fp8g_64x32_bf16_c(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, float* __restrict__ part, int M, int N, int K, int SK, int npad, int ldx,
        int group) {
    qmmf_body<FP8G, 64, 32, 2, 4, 3, false, true, false>(x, w, bs, scale, out, part, M, N, K, SK, npad, ldx, group, N);
}
extern "C" __global__ void __launch_bounds__(256) tf_qmmf_fp8g_64x32_f32_c(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, float* __restrict__ part, int M, int N, int K, int SK, int npad, int ldx,
        int group) {
    qmmf_body<FP8G, 64, 32, 2, 4, 3, true, true, false>(x, w, bs, scale, out, part, M, N, K, SK, npad, ldx, group, N);
}
extern "C" __global__ void __launch_bounds__(256) tf_qmmf_bf16_64x32_bf16_c(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, float* __restrict__ part, int M, int N, int K, int SK, int npad, int ldx,
        int group) {
    qmmf_body<BF16, 64, 32, 2, 4, 3, false, true, false>(x, w, bs, scale, out, part, M, N, K, SK, npad, ldx, group, N);
}
extern "C" __global__ void __launch_bounds__(256) tf_qmmf_bf16_64x32_f32_c(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, float* __restrict__ part, int M, int N, int K, int SK, int npad, int ldx,
        int group) {
    qmmf_body<BF16, 64, 32, 2, 4, 3, true, true, false>(x, w, bs, scale, out, part, M, N, K, SK, npad, ldx, group, N);
}

// 3-stage FP8G & BF16 96x32 cluster kernels (WM=2, WN=4, MT=3, NT=1, 256t, 43.4/49.2 KiB SMEM -> 2 CTAs/SM):
// Eliminates 2x weight reads on TP4 CONC_8 (M=65..96, e.g. M=72) across gdn_proj/out/attn/shared (~500 MB/step!).
extern "C" __global__ void __launch_bounds__(256) tf_qmmf_fp8g_96x32_bf16_c(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, float* __restrict__ part, int M, int N, int K, int SK, int npad, int ldx,
        int group) {
    qmmf_body<FP8G, 96, 32, 2, 4, 3, false, true, false>(x, w, bs, scale, out, part, M, N, K, SK, npad, ldx, group, N);
}
extern "C" __global__ void __launch_bounds__(256) tf_qmmf_fp8g_96x32_f32_c(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, float* __restrict__ part, int M, int N, int K, int SK, int npad, int ldx,
        int group) {
    qmmf_body<FP8G, 96, 32, 2, 4, 3, true, true, false>(x, w, bs, scale, out, part, M, N, K, SK, npad, ldx, group, N);
}
// 2-stage FP8G 96x32 cluster kernels (28,928 B SMEM -> 3 CTAs/SM = 564 resident CTAs on 188-SM TP4!):
// Eliminates the 40-layer CONC_8 M=72 Wave-2 spill on gdn_proj (388 CTAs) & attn_proj (400 CTAs > 376 limit of 3-stage)!
extern "C" __global__ void __launch_bounds__(256, 3) tf_qmmf_fp8g_96x32_s2_bf16_c(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, float* __restrict__ part, int M, int N, int K, int SK, int npad, int ldx,
        int group) {
    qmmf_body<FP8G, 96, 32, 2, 4, 2, false, true, false>(x, w, bs, scale, out, part, M, N, K, SK, npad, ldx, group, N);
}
extern "C" __global__ void __launch_bounds__(256, 3) tf_qmmf_fp8g_96x32_s2_f32_c(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, float* __restrict__ part, int M, int N, int K, int SK, int npad, int ldx,
        int group) {
    qmmf_body<FP8G, 96, 32, 2, 4, 2, true, true, false>(x, w, bs, scale, out, part, M, N, K, SK, npad, ldx, group, N);
}
extern "C" __global__ void __launch_bounds__(256) tf_qmmf_bf16_96x32_bf16_c(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, float* __restrict__ part, int M, int N, int K, int SK, int npad, int ldx,
        int group) {
    qmmf_body<BF16, 96, 32, 2, 4, 3, false, true, false>(x, w, bs, scale, out, part, M, N, K, SK, npad, ldx, group, N);
}
extern "C" __global__ void __launch_bounds__(256) tf_qmmf_bf16_96x32_f32_c(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, float* __restrict__ part, int M, int N, int K, int SK, int npad, int ldx,
        int group) {
    qmmf_body<BF16, 96, 32, 2, 4, 3, true, true, false>(x, w, bs, scale, out, part, M, N, K, SK, npad, ldx, group, N);
}

// Pre-quantize BF16 x [M, K] (stride ldx) once to E4M3 xq [M, K] + FP32 xs [K/64, M] (2D coalesced grid: 0 div, 100% coalesced xs!).
extern "C" __global__ void __launch_bounds__(256) tf_qmmf_quant_fp8g(
        const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ xq, float* __restrict__ xs,
        int M, int K, int ldx) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
#if __CUDA_ARCH__ >= 890
    const int row = blockIdx.x * 32 + (threadIdx.x >> 3);
    const int g = blockIdx.y;
    const int t = threadIdx.x & 7;
    if (row >= M) return;
    const uint4 v = *reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * ldx + g * GS + t * 8);
    const float4 f0 = bf16x2_pair_to_f4(v.x, v.y);
    const float4 f1 = bf16x2_pair_to_f4(v.z, v.w);
    float am = fmaxf(max_abs_f4_(f0), max_abs_f4_(f1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    const float inv = am > 0.0f ? __fdividef(448.0f, am) : 0.0f;
    const uint32_t q0 = f4_to_e4m3x4_(f0, inv);
    const uint32_t q1 = f4_to_e4m3x4_(f1, inv);
    // Permute each 16-element chunk into fp8.zig's kin() order: [e0,e1,e8,e9, e2,e3,e10,e11, e4,e5,e12,e13, e6,e7,e14,e15]
    const uint32_t q0p = __shfl_xor_sync(0xffffffffu, q0, 1);
    const uint32_t q1p = __shfl_xor_sync(0xffffffffu, q1, 1);
    uint32_t o0, o1;
    if ((t & 1) == 0) {
        o0 = (q0 & 0xFFFFu) | ((q0p & 0xFFFFu) << 16);
        o1 = (q0 >> 16) | (q0p & 0xFFFF0000u);
    } else {
        o0 = (q1p & 0xFFFFu) | ((q1 & 0xFFFFu) << 16);
        o1 = (q1p >> 16) | (q1 & 0xFFFF0000u);
    }
    *reinterpret_cast<uint2*>(xq + static_cast<size_t>(row) * K + g * GS + t * 8) = make_uint2(o0, o1);
    if (t == 0) xs[static_cast<size_t>(g) * M + row] = am * (1.0f / 448.0f);
#endif
}

// Dual-granularity 1-pass pre-quantization of BF16 x [M, K]: emits BOTH 1x64 kin() E4M3 (for qmmf shared_gu)
// AND 1x128 raw E4M3 (for fp8_experts prompt_up_q*) in 1 read pass (-40 quantK128 launches & -696 MiB/chunk s.mixed reads!).
extern "C" __global__ void __launch_bounds__(256) tf_qmmf_quant_fp8g_dual(
        const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ xq64, float* __restrict__ xs64,
        uint8_t* __restrict__ xq128, float* __restrict__ xs128, int M, int K, int ldx) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
#if __CUDA_ARCH__ >= 890
    const int row = blockIdx.x * 16 + (threadIdx.x >> 4);
    const int g128 = blockIdx.y;
    const int t16 = threadIdx.x & 15;
    const int g64 = g128 * 2 + (t16 >> 3);
    const int t8 = t16 & 7;
    if (row >= M) return;
    const uint4 v = *reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * ldx + g128 * 128 + t16 * 8);
    const float4 f0 = bf16x2_pair_to_f4(v.x, v.y);
    const float4 f1 = bf16x2_pair_to_f4(v.z, v.w);
    float am64 = fmaxf(max_abs_f4_(f0), max_abs_f4_(f1));
    am64 = fmaxf(am64, __shfl_xor_sync(0xffffffffu, am64, 1));
    am64 = fmaxf(am64, __shfl_xor_sync(0xffffffffu, am64, 2));
    am64 = fmaxf(am64, __shfl_xor_sync(0xffffffffu, am64, 4));
    const float am128 = fmaxf(am64, __shfl_xor_sync(0xffffffffu, am64, 8));
    // 1x64 kin()-permuted output for qmmf
    {
        const float inv = am64 > 0.0f ? __fdividef(448.0f, am64) : 0.0f;
        const uint32_t q0 = f4_to_e4m3x4_(f0, inv);
        const uint32_t q1 = f4_to_e4m3x4_(f1, inv);
        const uint32_t q0p = __shfl_xor_sync(0xffffffffu, q0, 1);
        const uint32_t q1p = __shfl_xor_sync(0xffffffffu, q1, 1);
        uint32_t o0, o1;
        if ((t8 & 1) == 0) {
            o0 = (q0 & 0xFFFFu) | ((q0p & 0xFFFFu) << 16);
            o1 = (q0 >> 16) | (q0p & 0xFFFF0000u);
        } else {
            o0 = (q1p & 0xFFFFu) | ((q1 & 0xFFFFu) << 16);
            o1 = (q1p >> 16) | (q1 & 0xFFFF0000u);
        }
        *reinterpret_cast<uint2*>(xq64 + static_cast<size_t>(row) * K + g64 * GS + t8 * 8) = make_uint2(o0, o1);
        if (t8 == 0) xs64[static_cast<size_t>(g64) * M + row] = am64 * (1.0f / 448.0f);
    }
    // 1x128 raw E4M3 output for fp8_experts (exact match to fn_fp8_quant_k128)
    {
        const float inv = am128 > 0.0f ? __fdividef(448.0f, am128) : 0.0f;
        const uint32_t q0 = f4_to_e4m3x4_(f0, inv);
        const uint32_t q1 = f4_to_e4m3x4_(f1, inv);
        *reinterpret_cast<uint2*>(xq128 + static_cast<size_t>(row) * K + g128 * 128 + t16 * 8) = make_uint2(q0, q1);
        if (t16 == 0) xs128[static_cast<size_t>(row) * (K >> 7) + g128] = am128 * (1.0f / 448.0f);
    }
#endif
}

// Pre-quantized W8A8 FP8 Tensor Core tiles:
// - 32x64 (3 stages = 19.6 KiB, 128 thr, 4 blks/SM)
// - 32x128 (3 stages = 32.6 KiB, 128 thr, 3 blks/SM -> 272 CTAs = 100% of 188 SMs for TP4 shared_gu + producer-packed E4M3!)
// - 64x128 (3 stages = 39.2 KiB, 256 thr, 2 blks/SM)
// - 128x128 (4 stages = 69.6 KiB, 512 thr WM=4 WN=4 MT=2 NT=4 -> 1 blk/SM = 16 w/SM, full wq[4]/s[4] hoist at ~95r STACK:0!)
template <int BM_, int BN_, int WM_, int WN_, int STAGES_, bool CACHE_SCALES_ = true>
struct PromptFp8gQTileT {
    static constexpr int BM = BM_, BN = BN_, WM = WM_, WN = WN_, STAGES = STAGES_;
    static constexpr bool CACHE_SCALES = CACHE_SCALES_;
    static constexpr int THREADS = WM * WN * 32;
    static constexpr int MT = BM / WM / 16;
    static constexpr int NT = BN / WN / 8;
    static constexpr int ROW = GS;
    static constexpr int CHUNKS = ROW / 16;
    static constexpr int X = BM * ROW;
    static constexpr int XS = CACHE_SCALES ? BM * 4 : 0;
    static constexpr int W = BN * GS;
    static constexpr int S = CACHE_SCALES ? BN * 4 : 0;
    static constexpr int STAGE = (X + XS + W + S + 127) / 128 * 128;
    static constexpr int SMEM = STAGES * STAGE;
};
using PromptFp8gQ32Tile = PromptFp8gQTileT<32, 64, 1, 4, 3, true>;
using PromptFp8gQ32x128Tile = PromptFp8gQTileT<32, 128, 1, 4, 3, true>;
using PromptFp8gQTile = PromptFp8gQTileT<64, 128, 2, 4, 3, true>;
using PromptFp8gQ96x64Tile = PromptFp8gQTileT<96, 64, 3, 2, 3, true>;
using PromptFp8gQ128Tile = PromptFp8gQTileT<128, 128, 4, 4, 4, true>;
static_assert(PromptFp8gQ32Tile::SMEM == 19584, "FP8G-Q 32x64 3-stage shared bytes");
static_assert(PromptFp8gQ32x128Tile::SMEM == 32640, "FP8G-Q 32x128 3-stage shared bytes");
static_assert(PromptFp8gQTile::SMEM == 39168, "FP8G-Q 64x128 3-stage shared bytes");
static_assert(PromptFp8gQ96x64Tile::SMEM == 32640, "FP8G-Q 96x64 3-stage shared bytes");
static_assert(PromptFp8gQ128Tile::SMEM == 69632, "FP8G-Q 128x128 4-stage 512t shared bytes");

template <bool F32, typename T = PromptFp8gQTile, bool SWIGLU = false, bool WEIGHTED = false, bool SWIGLU_Q = false>
__device__ __forceinline__ void qmmf_prompt_fp8g_q_kernel(
        const uint8_t* __restrict__ xq, const float* __restrict__ xs,
        const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, int M, int N, int K, int group,
        const float* __restrict__ wts = nullptr, int slots = 0, float* __restrict__ out_s = nullptr) {
    qmm_frag::grid_launch();
    extern __shared__ __align__(128) unsigned char buf[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / T::WN, wn = warp % T::WN;
    const int KG = K / GS;
    const int2 at = tile_of(blockIdx.x, M, N, T::BM, T::BN, group);
    const int m0 = at.x, n0 = at.y;
    auto stage = [&](int s) { return buf + s * T::STAGE; };
    auto load = [&](int s, int g, int what = 3) {
        unsigned char* p = stage(s);
        if (what & 1) {
            for (int c = tid; c < T::BM * T::CHUNKS; c += T::THREADS) {
                const int r = c / T::CHUNKS, ch = c % T::CHUNKS;
                const int row = min(m0 + r, M - 1);
                cp16z(p + r * T::ROW + swz<T::CHUNKS>(r, ch) * 16, xq + static_cast<size_t>(row) * K + g * GS + ch * 16,
                      m0 + r < M);
            }
            if constexpr (T::CACHE_SCALES) {
                float* pxs = reinterpret_cast<float*>(p + T::X);
                if (tid < T::BM) {
                    const int row = m0 + tid;
                    cp4z(pxs + tid, xs + static_cast<size_t>(g) * M + min(row, M - 1), row < M);
                }
            }
        }
        if (what & 2) {
            unsigned char* pw = p + T::X + T::XS;
            constexpr int TILE_BYTES = 64 * GS;
            for (int c = tid; c < T::W / 16; c += T::THREADS) {
                const int t = c / (TILE_BYTES / 16), off = c % (TILE_BYTES / 16);
                cp16(pw + c * 16, w + (static_cast<size_t>(n0 / 64 + t) * KG + g) * TILE_BYTES + off * 16);
            }
            if constexpr (T::CACHE_SCALES) {
                unsigned char* ps = pw + T::W;
                constexpr int STILE_BYTES = 64 * 4;
                for (int c = tid; c < T::S / 16; c += T::THREADS) {
                    const int t = c / (STILE_BYTES / 16), off = c % (STILE_BYTES / 16);
                    cp16(ps + c * 16, bs + (static_cast<size_t>(n0 / 64 + t) * KG + g) * STILE_BYTES + off * 16);
                }
            }
        }
    };
    float acc[T::MT][T::NT][4];
#pragma unroll
    for (int i = 0; i < T::MT; ++i)
#pragma unroll
        for (int j = 0; j < T::NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
    // Weight-first PDL prologue: stream weights & scales while tf_qmmf_quant_fp8g finishes writing xq/xs.
#pragma unroll
    for (int s = 0; s < T::STAGES - 1; ++s) {
        if (s < KG) load(s, s, 2);
    }
    qmm_frag::grid_wait();
#pragma unroll
    for (int s = 0; s < T::STAGES - 1; ++s) {
        if (s < KG) load(s, s, 1);
        commit();
    }
    for (int it = 0; it < KG; ++it) {
        wait<T::STAGES - 2>();
        __syncthreads();
        const int next = it + T::STAGES - 1;
        if (next < KG) load(next % T::STAGES, next);
        commit();
        const unsigned char* p = stage(it % T::STAGES);
        const unsigned char* pw = p + T::X + T::XS;
#if __CUDA_ARCH__ >= 890
        const float* pxs = reinterpret_cast<const float*>(p + T::X);
        const uint8_t* ps = pw + T::W;
        // Hoist wq[NT] + s0/s1[NT] when MT <= 2 (BM=32, 64); BM=128 (MT=4, 64 acc regs) loads inline to keep REG<=128 STACK:0 (2 CTAs/SM).
        uint4 wq[T::MT <= 2 ? T::NT : 1];
        float s0[T::MT <= 2 ? T::NT : 1], s1[T::MT <= 2 ? T::NT : 1];
        if constexpr (T::MT <= 2) {
#pragma unroll
            for (int j = 0; j < T::NT; ++j) {
                const int jj = wn * T::NT + j;
                const int col = wn * (T::BN / T::WN) + j * 8 + (lane & 3) * 2;
                const uint2 sv = *reinterpret_cast<const uint2*>(ps + col * 4);
                s0[j] = __uint_as_float(sv.x);
                s1[j] = __uint_as_float(sv.y);
                wq[j] = reinterpret_cast<const uint4*>(pw)[jj * 32 + lane];
            }
        }
#pragma unroll
        for (int i = 0; i < T::MT; ++i) {
            uint32_t qa0[4], qa1[4];
            const int r = wm * (T::BM / T::WM) + i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
            ldmatrix4(qa0, p + r * T::ROW + swz<T::CHUNKS>(r, 0 + (lane >> 4)) * 16);
            ldmatrix4(qa1, p + r * T::ROW + swz<T::CHUNKS>(r, 2 + (lane >> 4)) * 16);
            const int row_a = wm * (T::BM / T::WM) + i * 16 + (lane >> 2);
            const float xa = pxs[row_a];
            const float xb = pxs[row_a + 8];
#pragma unroll
            for (int j = 0; j < T::NT; ++j) {
                uint4 wv;
                float sj0, sj1;
                if constexpr (T::MT <= 2) {
                    wv = wq[j];
                    sj0 = s0[j];
                    sj1 = s1[j];
                } else {
                    const int jj = wn * T::NT + j;
                    const int col = wn * (T::BN / T::WN) + j * 8 + (lane & 3) * 2;
                    const uint2 sv = *reinterpret_cast<const uint2*>(ps + col * 4);
                    sj0 = __uint_as_float(sv.x);
                    sj1 = __uint_as_float(sv.y);
                    wv = reinterpret_cast<const uint4*>(pw)[jj * 32 + lane];
                }
                float d[4];
                mma_fp8_zero_(d, qa0, wv.x, wv.y);
                mma_fp8_acc_(d, qa1, wv.z, wv.w);
                acc[i][j][0] = __fmaf_rn(d[0], sj0 * xa, acc[i][j][0]);
                acc[i][j][1] = __fmaf_rn(d[1], sj1 * xa, acc[i][j][1]);
                acc[i][j][2] = __fmaf_rn(d[2], sj0 * xb, acc[i][j][2]);
                acc[i][j][3] = __fmaf_rn(d[3], sj1 * xb, acc[i][j][3]);
            }
        }
#endif
    }
    wait<0>();
    __syncthreads();
    if constexpr (SWIGLU_Q) {
        // Producer-packed 1x64 kin() E4M3 SwiGLU epilogue (BN=128 -> out_n=64 = exact 1 K=64 group inside 1 CTA!):
        // Eliminates 40 quant_fp8g launches + 89 MiB/chunk s.shared_act BF16 round-trip!
        static_assert(T::BN == 128 && (T::NT & 1) == 0, "SWIGLU_Q requires BN=128 (64 SwiGLU outputs = 1 K=64 group)");
#if __CUDA_ARCH__ >= 890
        const int out_n = N >> 1;
        const int g_out = n0 >> 7;  // exact 64-col group index in [0, out_n/64)
        float (*sw_s)[64] = reinterpret_cast<float (*)[64]>(buf);
#pragma unroll
        for (int i = 0; i < T::MT; ++i) {
#pragma unroll
            for (int jp = 0; jp < T::NT; jp += 2) {
                const int lc = wn * ((T::BN / T::WN) >> 1) + (jp >> 1) * 8 + (lane & 3) * 2;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int lr = wm * (T::BM / T::WM) + i * 16 + (lane >> 2) + h * 8;
                    const float g0 = tf_glue::rbf(acc[i][jp][2 * h] * scale);
                    const float u0 = tf_glue::rbf(acc[i][jp + 1][2 * h] * scale);
                    const float g1 = tf_glue::rbf(acc[i][jp][2 * h + 1] * scale);
                    const float u1 = tf_glue::rbf(acc[i][jp + 1][2 * h + 1] * scale);
                    sw_s[lr][lc + 0] = tf_glue::rbf(__fmul_rn(tf_glue::rbf(tf_glue::tf_silu(g0)), u0));
                    sw_s[lr][lc + 1] = tf_glue::rbf(__fmul_rn(tf_glue::rbf(tf_glue::tf_silu(g1)), u1));
                }
            }
        }
        __syncthreads();
        uint8_t* out_q = reinterpret_cast<uint8_t*>(out);
        for (int pass = 0; pass < T::BM; pass += (T::THREADS >> 3)) {
            const int lr = pass + (tid >> 3);
            const int t8 = tid & 7;
            const int row = m0 + lr;
            if (lr < T::BM && row < M) {
                const float4 f0 = *reinterpret_cast<const float4*>(&sw_s[lr][t8 * 8 + 0]);
                const float4 f1 = *reinterpret_cast<const float4*>(&sw_s[lr][t8 * 8 + 4]);
                float am = fmaxf(max_abs_f4_(f0), max_abs_f4_(f1));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
                const float inv = am > 0.0f ? __fdividef(448.0f, am) : 0.0f;
                const uint32_t q0 = f4_to_e4m3x4_(f0, inv);
                const uint32_t q1 = f4_to_e4m3x4_(f1, inv);
                const uint32_t q0p = __shfl_xor_sync(0xffffffffu, q0, 1);
                const uint32_t q1p = __shfl_xor_sync(0xffffffffu, q1, 1);
                uint32_t o0, o1;
                if ((t8 & 1) == 0) {
                    o0 = (q0 & 0xFFFFu) | ((q0p & 0xFFFFu) << 16);
                    o1 = (q0 >> 16) | (q0p & 0xFFFF0000u);
                } else {
                    o0 = (q1p & 0xFFFFu) | ((q1 & 0xFFFFu) << 16);
                    o1 = (q1p >> 16) | (q1 & 0xFFFF0000u);
                }
                *reinterpret_cast<uint2*>(out_q + static_cast<size_t>(row) * out_n + g_out * 64 + t8 * 8) = make_uint2(o0, o1);
                if (t8 == 0) out_s[static_cast<size_t>(g_out) * M + row] = am * (1.0f / 448.0f);
            }
        }
#endif
    } else if constexpr (SWIGLU) {
        static_assert((T::NT & 1) == 0, "W8A8 SwiGLU expects even NT (j=2p gate, j=2p+1 up)");
        const int out_n = N >> 1;
#pragma unroll
        for (int i = 0; i < T::MT; ++i) {
#pragma unroll
            for (int jp = 0; jp < T::NT; jp += 2) {
                const int out_col = (n0 >> 1) + wn * ((T::BN / T::WN) >> 1) + (jp >> 1) * 8 + (lane & 3) * 2;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row = m0 + wm * (T::BM / T::WM) + i * 16 + (lane >> 2) + h * 8;
                    if (row >= M || out_col >= out_n) continue;
                    const float g0 = tf_glue::rbf(acc[i][jp][2 * h] * scale);
                    const float u0 = tf_glue::rbf(acc[i][jp + 1][2 * h] * scale);
                    const float g1 = tf_glue::rbf(acc[i][jp][2 * h + 1] * scale);
                    const float u1 = tf_glue::rbf(acc[i][jp + 1][2 * h + 1] * scale);
                    const float a0 = __fmul_rn(tf_glue::rbf(tf_glue::tf_silu(g0)), u0);
                    const float a1 = __fmul_rn(tf_glue::rbf(tf_glue::tf_silu(g1)), u1);
                    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(out) + static_cast<size_t>(row) * out_n + out_col;
                    if (out_col + 1 < out_n && (out_n & 1) == 0)
                        *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(a0, a1);
                    else {
                        dst[0] = __float2bfloat16_rn(a0);
                        if (out_col + 1 < out_n) dst[1] = __float2bfloat16_rn(a1);
                    }
                }
            }
        }
    } else {
#pragma unroll
    for (int i = 0; i < T::MT; ++i)
#pragma unroll
        for (int j = 0; j < T::NT; ++j) {
            const int col = n0 + wn * (T::BN / T::WN) + j * 8 + (lane & 3) * 2;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * (T::BM / T::WM) + i * 16 + (lane >> 2) + h * 8;
                if (row >= M) continue;
                const float rw = WEIGHTED ? (__ldg(wts + static_cast<size_t>(row) * slots + (slots - 1)) * scale) : scale;
                const float v0 = acc[i][j][2 * h] * rw, v1 = acc[i][j][2 * h + 1] * rw;
                if constexpr (F32) {
                    float* dst = reinterpret_cast<float*>(out) + static_cast<size_t>(row) * N + col;
                    if (col < N) dst[0] = v0;
                    if (col + 1 < N) dst[1] = v1;
                } else {
                    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(out) + static_cast<size_t>(row) * N + col;
                    if (col + 1 < N && (N & 1) == 0)
                        *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
                    else {
                        if (col < N) dst[0] = __float2bfloat16_rn(v0);
                        if (col + 1 < N) dst[1] = __float2bfloat16_rn(v1);
                    }
                }
            }
        }
    }
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_qmmf_prompt_fp8g_q32_swiglu(
        const uint8_t* __restrict__ xq, const float* __restrict__ xs,
        const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, int M, int N, int K, int group) {
    qmmf_prompt_fp8g_q_kernel<false, PromptFp8gQ32Tile, true>(xq, xs, w, bs, scale, out, M, N, K, group);
}
extern "C" __global__ void __launch_bounds__(256, 2) tf_qmmf_prompt_fp8g_q_swiglu(
        const uint8_t* __restrict__ xq, const float* __restrict__ xs,
        const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, int M, int N, int K, int group) {
    qmmf_prompt_fp8g_q_kernel<false, PromptFp8gQTile, true>(xq, xs, w, bs, scale, out, M, N, K, group);
}
extern "C" __global__ void __launch_bounds__(128, 3) tf_qmmf_prompt_fp8g_q32x128_swiglu_q(
        const uint8_t* __restrict__ xq, const float* __restrict__ xs,
        const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out_q, float* __restrict__ out_s, int M, int N, int K, int group) {
    qmmf_prompt_fp8g_q_kernel<false, PromptFp8gQ32x128Tile, false, false, true>(xq, xs, w, bs, scale, out_q, M, N, K, group, nullptr, 0, out_s);
}
extern "C" __global__ void __launch_bounds__(256, 2) tf_qmmf_prompt_fp8g_q_swiglu_q(
        const uint8_t* __restrict__ xq, const float* __restrict__ xs,
        const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out_q, float* __restrict__ out_s, int M, int N, int K, int group) {
    qmmf_prompt_fp8g_q_kernel<false, PromptFp8gQTile, false, false, true>(xq, xs, w, bs, scale, out_q, M, N, K, group, nullptr, 0, out_s);
}
extern "C" __global__ void __launch_bounds__(512, 1) tf_qmmf_prompt_fp8g_q128_swiglu(
        const uint8_t* __restrict__ xq, const float* __restrict__ xs,
        const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, int M, int N, int K, int group) {
    qmmf_prompt_fp8g_q_kernel<false, PromptFp8gQ128Tile, true>(xq, xs, w, bs, scale, out, M, N, K, group);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_qmmf_prompt_fp8g_q32_bf16(
        const uint8_t* __restrict__ xq, const float* __restrict__ xs,
        const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, int M, int N, int K, int group) {
    qmmf_prompt_fp8g_q_kernel<false, PromptFp8gQ32Tile>(xq, xs, w, bs, scale, out, M, N, K, group);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_qmmf_prompt_fp8g_q32_f32(
        const uint8_t* __restrict__ xq, const float* __restrict__ xs,
        const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, int M, int N, int K, int group) {
    qmmf_prompt_fp8g_q_kernel<true, PromptFp8gQ32Tile>(xq, xs, w, bs, scale, out, M, N, K, group);
}
extern "C" __global__ void __launch_bounds__(256, 2) tf_qmmf_prompt_fp8g_q_bf16(
        const uint8_t* __restrict__ xq, const float* __restrict__ xs,
        const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, int M, int N, int K, int group) {
    qmmf_prompt_fp8g_q_kernel<false, PromptFp8gQTile>(xq, xs, w, bs, scale, out, M, N, K, group);
}
extern "C" __global__ void __launch_bounds__(256, 2) tf_qmmf_prompt_fp8g_q_f32(
        const uint8_t* __restrict__ xq, const float* __restrict__ xs,
        const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, int M, int N, int K, int group) {
    qmmf_prompt_fp8g_q_kernel<true, PromptFp8gQTile>(xq, xs, w, bs, scale, out, M, N, K, group);
}
// 96x64 W8A8 tile (192t, 32,640 B -> 3 CTAs/SM = 18 w/SM): cuts CONC_8 lm_head dead rows 44%->25% & boosts wave fill 64.5%->86%!
extern "C" __global__ void __launch_bounds__(192, 3) tf_qmmf_prompt_fp8g_q96x64_bf16(
        const uint8_t* __restrict__ xq, const float* __restrict__ xs,
        const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, int M, int N, int K, int group) {
    qmmf_prompt_fp8g_q_kernel<false, PromptFp8gQ96x64Tile>(xq, xs, w, bs, scale, out, M, N, K, group);
}
extern "C" __global__ void __launch_bounds__(192, 3) tf_qmmf_prompt_fp8g_q96x64_f32(
        const uint8_t* __restrict__ xq, const float* __restrict__ xs,
        const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, int M, int N, int K, int group) {
    qmmf_prompt_fp8g_q_kernel<true, PromptFp8gQ96x64Tile>(xq, xs, w, bs, scale, out, M, N, K, group);
}
extern "C" __global__ void __launch_bounds__(512, 1) tf_qmmf_prompt_fp8g_q128_bf16(
        const uint8_t* __restrict__ xq, const float* __restrict__ xs,
        const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, int M, int N, int K, int group) {
    qmmf_prompt_fp8g_q_kernel<false, PromptFp8gQ128Tile>(xq, xs, w, bs, scale, out, M, N, K, group);
}
extern "C" __global__ void __launch_bounds__(512, 1) tf_qmmf_prompt_fp8g_q128_f32(
        const uint8_t* __restrict__ xq, const float* __restrict__ xs,
        const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, int M, int N, int K, int group) {
    qmmf_prompt_fp8g_q_kernel<true, PromptFp8gQ128Tile>(xq, xs, w, bs, scale, out, M, N, K, group);
}
// Fused row-weighted FP32 epilogue for prefill shared_down -> s.moe_f32 (eliminates 40 sharedWeightedInit launches + 2.85 GB/chunk!).
extern "C" __global__ void __launch_bounds__(128, 4) tf_qmmf_prompt_fp8g_q32_f32_w(
        const uint8_t* __restrict__ xq, const float* __restrict__ xs,
        const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, int M, int N, int K, int group,
        const float* __restrict__ wts, int slots) {
    qmmf_prompt_fp8g_q_kernel<true, PromptFp8gQ32Tile, false, true>(xq, xs, w, bs, scale, out, M, N, K, group, wts, slots);
}
extern "C" __global__ void __launch_bounds__(256, 2) tf_qmmf_prompt_fp8g_q_f32_w(
        const uint8_t* __restrict__ xq, const float* __restrict__ xs,
        const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, int M, int N, int K, int group,
        const float* __restrict__ wts, int slots) {
    qmmf_prompt_fp8g_q_kernel<true, PromptFp8gQTile, false, true>(xq, xs, w, bs, scale, out, M, N, K, group, wts, slots);
}
extern "C" __global__ void __launch_bounds__(512, 1) tf_qmmf_prompt_fp8g_q128_f32_w(
        const uint8_t* __restrict__ xq, const float* __restrict__ xs,
        const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, int M, int N, int K, int group,
        const float* __restrict__ wts, int slots) {
    qmmf_prompt_fp8g_q_kernel<true, PromptFp8gQ128Tile, false, true>(xq, xs, w, bs, scale, out, M, N, K, group, wts, slots);
}

// A grouped launch's projection: weights, output, scale, shape, K slices, first block (qmmf_group.zig Seg).
struct GroupSeg {
    const unsigned char* w;
    const uint8_t* bs;
    void* out;
    float scale;
    int N, SK, npad, first, tiles;
};
struct GroupSegs {
    GroupSeg s[4];
    int count, pad;
};

// Same-input projections in one launch: a block is one tile and slice of one projection, summed as its own launch.
template <int MODE, int BN, bool CLUSTER>
__device__ __forceinline__ void qmmf_group_body(const __nv_bfloat16* __restrict__ x, const GroupSegs& segs, int M,
                                                int K) {
    constexpr int BM = 16, WM = 1, WN = 4, STAGES = 4;
    constexpr bool F32 = false, FUSE = false;
    qmm_frag::grid_launch();  // a dependent launch, as qmmf_kernel
    int si = 0;
    for (int i = 1; i < segs.count; ++i) si = static_cast<int>(blockIdx.x) >= segs.s[i].first ? i : si;
    const GroupSeg& seg = segs.s[si];
    const unsigned char* __restrict__ w = seg.w;
    const uint8_t* __restrict__ bs = seg.bs;
    void* __restrict__ out = seg.out;
    float* __restrict__ part = nullptr;
    const float scale = seg.scale;
    const int N = seg.N, SK = seg.SK, ldx = K, group = 1;
    [[maybe_unused]] const int npad = seg.npad;
    const int local = static_cast<int>(blockIdx.x) - seg.first, slice = local % SK, tile = local / SK;
    if (tile >= seg.tiles) {  // a block past the projection's tiles: only its cluster's two barriers
        if constexpr (CLUSTER) {
#if __CUDA_ARCH__ >= 900
            auto cluster = cooperative_groups::this_cluster();
            cluster.sync();
            cluster.sync();
#endif
        }
        return;
    }
#define TF_QMMF_WFIRST
#define TF_QMMF_GROUP
#include "qmmf_body.cuh"
#undef TF_QMMF_GROUP
#undef TF_QMMF_WFIRST
}

#define TF_QMMF_GROUP_ENTRY(NAME, MODE, BN, CLUSTER) \
extern "C" __global__ void __launch_bounds__(128) NAME(const __nv_bfloat16* x, const GroupSegs segs, int M, int K) { \
    qmmf_group_body<MODE, BN, CLUSTER>(x, segs, M, K); \
}
TF_QMMF_GROUP_ENTRY(tf_qmmf_group_fp4, FP4, 64, false)
TF_QMMF_GROUP_ENTRY(tf_qmmf_group_fp4_c, FP4, 64, true)
TF_QMMF_GROUP_ENTRY(tf_qmmf_group_fp8, FP8, 64, false)
TF_QMMF_GROUP_ENTRY(tf_qmmf_group_fp8_c, FP8, 64, true)
TF_QMMF_GROUP_ENTRY(tf_qmmf_group_bf16, BF16, 64, false)
TF_QMMF_GROUP_ENTRY(tf_qmmf_group_bf16_c, BF16, 64, true)
TF_QMMF_GROUP_ENTRY(tf_qmmf_group_bf16_half, BF16, 32, false)
TF_QMMF_GROUP_ENTRY(tf_qmmf_group_bf16_half_c, BF16, 32, true)
#undef TF_QMMF_GROUP_ENTRY

template __global__ void reduce_kernel<true>(const float* __restrict__, void* __restrict__, long long, int, float);
template __global__ void reduce_kernel<false>(const float* __restrict__, void* __restrict__, long long, int, float);

}

#if defined(TF_NATIVE_FP_DECODE)
// tf-cuda-test native-fp: e2m1_pairs == fp4pair on all words, codes x e4m3 scales; out: misses, first, checks
extern "C" __global__ void tf_qmmf_native_fp4_check(unsigned long long* __restrict__ out) {
#if TF_FP_NATIVE
    const unsigned long long n = 1ull << 33, step = 1ull * gridDim.x * blockDim.x;
    unsigned long long bad = 0, first = ~0ull, seen = 0;
    for (unsigned long long i = 1ull * blockIdx.x * blockDim.x + threadIdx.x; i < n; i += step) {
        const uint32_t w = static_cast<uint32_t>(i >> 1);
        const int q = static_cast<int>(i & 1);
        uint32_t b0, b1;
        tf_common::e2m1_pairs(w, q, b0, b1);
        ++seen;
        if (b0 != tf_common::fp4pair(w, 8 * q) || b1 != tf_common::fp4pair(w, 8 * q + 4)) {
            ++bad;
            first = i < first ? i : first;
        }
    }
    const unsigned long long t = 1ull * blockIdx.x * blockDim.x + threadIdx.x;
    if (t < 16 * 256) {
        const uint32_t c = static_cast<uint32_t>(t >> 8), s = static_cast<uint32_t>(t & 255);
        const uint32_t hw = tf_common::e2m1x2(c | (c << 4)), sw = tf_common::fp4pair(c | (c << 16), 0);
        const float sf = tf_common::e4m3f(s);
        const uint32_t sp = tf_common::fp8pair_unit(s | (s << 8), 0x7B807B80u);
        const float h = __uint_as_float(hw << 16) * sf, g = __uint_as_float(sw << 16) * sf;
        ++seen;
        // fp32 products compare as bits (NaN scale included); so do the bf16x2 products by the e4m3 scale pair
        if (__float_as_uint(h) != __float_as_uint(g) || tf_common::mul2(hw, sp) != tf_common::mul2(sw, sp)) {
            ++bad;
            first = ((1ull << 40) + t) < first ? (1ull << 40) + t : first;
        }
    }
    if (bad) {
        atomicAdd(&out[0], bad);
        atomicMin(&out[1], first);
    }
    atomicAdd(&out[2], seen);
#else
    if (blockIdx.x == 0 && threadIdx.x < 3) out[threadIdx.x] = ~0ull;
#endif
}
#endif

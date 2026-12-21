// Device code of fp8/experts.cu (lines 12-326, host launchers, comments and ATen dropped) and its instances.

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <stdint.h>

#include "experts.cuh"
#include "common/fp_pairs.cuh"

namespace tf_fp8_experts {

constexpr int LANE4 = 2;
constexpr int BLOCK4 = 32 * LANE4;
constexpr int PER_SCALE = 4;

__device__ __forceinline__ uint4 ld_nc(const uint4* p) { return tf_common::ld_nc(p); }

__device__ __forceinline__ void fp8_grid_launch() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void fp8_grid_wait() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ uint64_t evict_first_policy() {
#if __CUDA_ARCH__ >= 800
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
  return p;
#else
  return 0;
#endif
}

__device__ __forceinline__ uint4 ld_nc_evict(const uint4* p, uint64_t pol) {
#if __CUDA_ARCH__ >= 800
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p), "l"(pol));
  return r;
#else
  (void)pol;
  return tf_common::ld_nc(p);
#endif
}

#if __CUDA_ARCH__ >= 890
__device__ __forceinline__ float4 bf16x4_to_f4(uint2 x) {
  const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.x));
  const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.y));
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ float max_abs_f4(float4 f) {
  return fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)));
}

__device__ __forceinline__ uint32_t f4_to_e4m3x4(float4 f, float inv) {
  uint16_t e0, e1;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e0) : "f"(f.x * inv), "f"(f.y * inv));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e1) : "f"(f.z * inv), "f"(f.w * inv));
  return static_cast<uint32_t>(e0) | (static_cast<uint32_t>(e1) << 16);
}

__device__ __forceinline__ void mma_fp8_zero(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  const float z = 0.f;
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(z));
}

__device__ __forceinline__ void mma_fp8_acc(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

using tf_common::fp8pair;

template <int M>
struct Stage {
  uint4 w[M][LANE4];
  uint2 xa[2], xb[2];
};

template <int M>
__device__ __forceinline__ void load_stage(Stage<M>& st, const uint4* blk, int g, int lane, int t,
                                           const __nv_bfloat16* x0, const __nv_bfloat16* x1, bool v0, bool v1,
                                           uint64_t pol) {
  const uint4* b = blk + (size_t)g * (M * BLOCK4) + lane * LANE4;
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int h = 0; h < LANE4; ++h) st.w[m][h] = ld_nc_evict(b + m * BLOCK4 + h, pol);
  const uint2 zero = make_uint2(0u, 0u);
  const int k0 = g * 32 + 4 * t;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    st.xa[h] = v0 ? __ldg(reinterpret_cast<const uint2*>(x0 + k0 + 16 * h)) : zero;
    st.xb[h] = v1 ? __ldg(reinterpret_cast<const uint2*>(x1 + k0 + 16 * h)) : zero;
  }
}

template <int M>
__device__ __forceinline__ void compute_stage(float (&part)[M][NTW][4], const Stage<M>& st) {
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t a0 = st.xa[h].x, a2 = st.xa[h].y, a1 = st.xb[h].x, a3 = st.xb[h].y;
#pragma unroll
      for (int j = 0; j < NTW; ++j) {
        const uint32_t word = comp(st.w[m][h], j);
#if TF_FP_NATIVE
        mma(part[m][j], a0, a1, a2, a3, tf_common::e4m3x2(word), tf_common::e4m3x2(word >> 16));
#else
        mma(part[m][j], a0, a1, a2, a3, fp8pair(word), fp8pair(word >> 16));
#endif
      }
    }
}

template <int M>
__device__ __forceinline__ void k_loop_range(float (&acc)[M][1][NTW][4], const uint4* blk, const float* sc,
                                             int g_start, int g_end, int lane, int t, const __nv_bfloat16* x0,
                                             const __nv_bfloat16* x1, bool v0, bool v1, int sstride, uint64_t pol) {
  constexpr int D = (M == 1) ? 3 : 2;
  Stage<M> st[D];
  float part[M][NTW][4];
#pragma unroll
  for (int d = 0; d < D; ++d)
    if (g_start + d < g_end) load_stage<M>(st[d], blk, g_start + d, lane, t, x0, x1, v0, v1, pol);
  for (int g0 = g_start; g0 < g_end; g0 += D) {
#pragma unroll
    for (int d = 0; d < D; ++d) {
      const int g = g0 + d;
      if (g < g_end) {
        if (g % PER_SCALE == 0) {
#pragma unroll
          for (int m = 0; m < M; ++m)
#pragma unroll
            for (int j = 0; j < NTW; ++j) part[m][j][0] = part[m][j][1] = part[m][j][2] = part[m][j][3] = 0.f;
        }
        compute_stage<M>(part, st[d]);
        if (g + D < g_end) load_stage<M>(st[d], blk, g + D, lane, t, x0, x1, v0, v1, pol);
        if (g % PER_SCALE == PER_SCALE - 1) {
          const int sg = g / PER_SCALE;
#pragma unroll
          for (int m = 0; m < M; ++m) {
            const float s = __ldg(sc + m * sstride + sg);
#pragma unroll
            for (int j = 0; j < NTW; ++j)
#pragma unroll
              for (int q = 0; q < 4; ++q) acc[m][0][j][q] = fmaf(part[m][j][q], s, acc[m][0][j][q]);
          }
        }
      }
    }
  }
}

template <int M>
__device__ __forceinline__ void k_loop(float (&acc)[M][1][NTW][4], const uint4* blk, const float* sc, int KG,
                                       int lane, int t, const __nv_bfloat16* x0, const __nv_bfloat16* x1, bool v0,
                                       bool v1, int sstride, uint64_t pol) {
  k_loop_range<M>(acc, blk, sc, 0, KG, lane, t, x0, x1, v0, v1, sstride, pol);
}

// Cluster Split-K gate-up (M=2, SwiGLU, 1 warp/CTA, cluster=(1,1,SK)): 4x/8x CTAs/expert (64/128 per expert) on 188-SM TP4.
template <int SK>
__device__ __forceinline__ void fp8_up_w1_sk_body(
    const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
    const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
    const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N,
    float limit, int skip) {
#if __CUDA_ARCH__ >= 900
  constexpr int M = 2;
  __shared__ float sp[2][M][NTW][4][32];
  int sp_buf = 0;
  auto cluster = cooperative_groups::this_cluster();
  const int z = blockIdx.z;
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const uint64_t pol = evict_first_policy();
  fp8_grid_wait();
  const int units = __ldg(counts) * NB;
  const int SG = KG / PER_SCALE, NR = (NB * COLS) / 128;
  const int per = KG / SK;
  const int g_start = z * per, g_end = g_start + per;
  for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * (M * BLOCK4);
    const float* sc = scale + ((size_t)e * M * NR + (cb * COLS) / 128) * SG;
    for (int r0 = 0; r0 < cnt; r0 += 16) {
      const bool v0 = r0 + gq < cnt, v1 = r0 + gq + 8 < cnt;
      const int pr0 = v0 ? __ldg(members + first + r0 + gq) : 0;
      const int pr1 = v1 ? __ldg(members + first + r0 + gq + 8) : 0;
      const int x0r = slots ? pr0 / slots : pr0, x1r = slots ? pr1 / slots : pr1;
      const __nv_bfloat16* x0 = X + (size_t)x0r * x_stride;
      const __nv_bfloat16* x1 = X + (size_t)x1r * x_stride;
      float acc[M][1][NTW][4];
#pragma unroll
      for (int m = 0; m < M; ++m)
#pragma unroll
        for (int j = 0; j < NTW; ++j) acc[m][0][j][0] = acc[m][0][j][1] = acc[m][0][j][2] = acc[m][0][j][3] = 0.f;
      k_loop_range<M>(acc, blk, sc, g_start, g_end, lane, t, x0, x1, v0, v1, NR * SG, pol);
      const int cur = sp_buf;
      sp_buf ^= 1;
      if (z != 0) {
        if (v0) {
#pragma unroll
          for (int m = 0; m < M; ++m)
#pragma unroll
            for (int j = 0; j < NTW; ++j) {
              sp[cur][m][j][0][lane] = acc[m][0][j][0];
              sp[cur][m][j][1][lane] = acc[m][0][j][1];
            }
        }
        if (v1) {
#pragma unroll
          for (int m = 0; m < M; ++m)
#pragma unroll
            for (int j = 0; j < NTW; ++j) {
              sp[cur][m][j][2][lane] = acc[m][0][j][2];
              sp[cur][m][j][3][lane] = acc[m][0][j][3];
            }
        }
      }
      cluster.sync();
      if (z == 0) {
#pragma unroll
        for (int peer = 1; peer < SK; ++peer) {
          const float* theirs = cluster.map_shared_rank(&sp[cur][0][0][0][0], peer);
          if (v0) {
#pragma unroll
            for (int m = 0; m < M; ++m)
#pragma unroll
              for (int j = 0; j < NTW; ++j) {
                acc[m][0][j][0] += theirs[(((m * NTW + j) * 4 + 0) * 32) + lane];
                acc[m][0][j][1] += theirs[(((m * NTW + j) * 4 + 1) * 32) + lane];
              }
          }
          if (v1) {
#pragma unroll
            for (int m = 0; m < M; ++m)
#pragma unroll
              for (int j = 0; j < NTW; ++j) {
                acc[m][0][j][2] += theirs[(((m * NTW + j) * 4 + 2) * 32) + lane];
                acc[m][0][j][3] += theirs[(((m * NTW + j) * 4 + 3) * 32) + lane];
              }
          }
        }
        epilogue<2, M, 1>(acc, 0, out, N, cb * COLS + 2 * t, pr0, pr1, v0, v1, limit);
      }
      if (r0 + 16 >= cnt && unit + gridDim.x >= units) cluster.sync();
    }
  }
  fp8_grid_launch();
#endif
}

extern "C" __global__ void __launch_bounds__(32)
    fn_fp8_up_w1_sk4(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
                     const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                     const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N,
                     float limit, int skip) {
  fp8_up_w1_sk_body<4>(X, x_stride, slots, W, scale, KG, NB, items, counts, members, out, N, limit, skip);
}

extern "C" __global__ void __launch_bounds__(32)
    fn_fp8_up_w1_sk8(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
                     const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                     const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N,
                     float limit, int skip) {
  fp8_up_w1_sk_body<8>(X, x_stride, slots, W, scale, KG, NB, items, counts, members, out, N, limit, skip);
}

template <int M, int EPI, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
    fp8_expert_kernel(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
                      const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                      const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N,
                      float limit, int skip) {
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const uint64_t pol = evict_first_policy();
  fp8_grid_wait();
  const int units = __ldg(counts) * NB;
  const int SG = KG / PER_SCALE, NR = (NB * COLS) / 128;
  for (int unit = blockIdx.x * WARPS + (threadIdx.x >> 5); unit < units; unit += gridDim.x * WARPS) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * (M * BLOCK4);
    const float* sc = scale + ((size_t)e * M * NR + (cb * COLS) / 128) * SG;
    for (int r0 = 0; r0 < cnt; r0 += 16) {
      const bool v0 = r0 + gq < cnt, v1 = r0 + gq + 8 < cnt;
      const int pr0 = v0 ? __ldg(members + first + r0 + gq) : 0;
      const int pr1 = v1 ? __ldg(members + first + r0 + gq + 8) : 0;
      const int x0r = slots ? pr0 / slots : pr0, x1r = slots ? pr1 / slots : pr1;
      const __nv_bfloat16* x0 = X + (size_t)x0r * x_stride;
      const __nv_bfloat16* x1 = X + (size_t)x1r * x_stride;
      float acc[M][1][NTW][4];
#pragma unroll
      for (int m = 0; m < M; ++m)
#pragma unroll
        for (int j = 0; j < NTW; ++j) acc[m][0][j][0] = acc[m][0][j][1] = acc[m][0][j][2] = acc[m][0][j][3] = 0.f;
      k_loop<M>(acc, blk, sc, KG, lane, t, x0, x1, v0, v1, NR * SG, pol);
      epilogue<EPI, M, 1>(acc, 0, out, N, cb * COLS + 2 * t, pr0, pr1, v0, v1, limit);
    }
  }
  if constexpr (EPI == 2) fp8_grid_launch();
}

constexpr int PWARPS = 4, PSTAGES = 4, PMIN = 1;

template <int M, int RT, int CW>
struct PromptCfg {
  static constexpr int RW = PWARPS / CW;
  static_assert(RW * RT * 16 == 64, "a prompt item holds 64 pairs");
};

template <int M, int EPI, int RT, int CW>
__global__ void __launch_bounds__(PWARPS * 32, PMIN)
    fp8_expert_prompt_kernel(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                             const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                             const int* __restrict__ items, const int* __restrict__ counts,
                             const int* __restrict__ members, void* __restrict__ out, int N, float limit, int skip) {
  __shared__ uint4 sw[PSTAGES][CW][M * BLOCK4];
  __shared__ uint4 sx[PSTAGES][64][4];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const int cw = warp % CW, rw = warp / CW;
  const int groups = NB / CW;
  const int units = __ldg(counts) * groups;
  const int SG = KG / PER_SCALE, NR = (NB * COLS) / 128;
  for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const int it = unit / groups, cg = unit - it * groups;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const int cb = cg * CW + cw;
    const float* sc = scale + ((size_t)e * M * NR + (cb * COLS) / 128) * SG;
    int pr0[RT], pr1[RT];
    bool v0[RT], v1[RT];
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      const int r0 = (rw * RT + r) * 16;
      v0[r] = r0 + gq < cnt;
      v1[r] = r0 + gq + 8 < cnt;
      pr0[r] = v0[r] ? __ldg(members + first + r0 + gq) : 0;
      pr1[r] = v1[r] ? __ldg(members + first + r0 + gq + 8) : 0;
    }
    const __nv_bfloat16* xrow[2];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int p = min((threadIdx.x + c * PWARPS * 32) / 4, cnt - 1);
      const int pr = __ldg(members + first + p);
      xrow[c] = X + (size_t)(slots ? pr / slots : pr) * x_stride + ((threadIdx.x + c * PWARPS * 32) % 4) * 8;
    }
    const uint4* base = W + ((size_t)e * NB + cg * CW) * (size_t)KG * (M * BLOCK4);
    auto stage = [&](int g) {
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int i = threadIdx.x + c * PWARPS * 32;
        cp16(&sx[g % PSTAGES][i / 4][i % 4], xrow[c] + g * 32);
      }
      for (int i = threadIdx.x; i < CW * M * BLOCK4; i += PWARPS * 32) {
        const int c = i / (M * BLOCK4), j = i % (M * BLOCK4);
        cp16(&sw[g % PSTAGES][c][j], base + ((size_t)c * KG + g) * (M * BLOCK4) + j);
      }
    };
    __syncthreads();
#pragma unroll
    for (int g = 0; g < PSTAGES - 1; ++g) {
      if (g < KG) stage(g);
      cp_commit();
    }
    float acc[M][RT][NTW][4];
#if __CUDA_ARCH__ < 890
    float part[M][RT][NTW][4];
#endif
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int j = 0; j < NTW; ++j) acc[m][r][j][0] = acc[m][r][j][1] = acc[m][r][j][2] = acc[m][r][j][3] = 0.f;
    const bool live = rw * RT * 16 < cnt;
    for (int g = 0; g < KG; ++g) {
      cp_wait<PSTAGES - 2>();
      __syncthreads();
      if (g + PSTAGES - 1 < KG) stage(g + PSTAGES - 1);
      cp_commit();
      if (!live) continue;
#if __CUDA_ARCH__ >= 890
      uint32_t a[RT][4];
      float xsa[RT], xsb[RT];
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        const int r0 = (rw * RT + r) * 16 + gq;
        const uint2* pa = reinterpret_cast<const uint2*>(&sx[g % PSTAGES][r0][0]);
        const uint2* pb = reinterpret_cast<const uint2*>(&sx[g % PSTAGES][r0 + 8][0]);
        const float4 fa0 = bf16x4_to_f4(pa[t]), fa1 = bf16x4_to_f4(pa[4 + t]);
        const float4 fb0 = bf16x4_to_f4(pb[t]), fb1 = bf16x4_to_f4(pb[4 + t]);
        float ama = fmaxf(max_abs_f4(fa0), max_abs_f4(fa1));
        float amb = fmaxf(max_abs_f4(fb0), max_abs_f4(fb1));
        ama = fmaxf(ama, __shfl_xor_sync(0xffffffffu, ama, 1));
        ama = fmaxf(ama, __shfl_xor_sync(0xffffffffu, ama, 2));
        amb = fmaxf(amb, __shfl_xor_sync(0xffffffffu, amb, 1));
        amb = fmaxf(amb, __shfl_xor_sync(0xffffffffu, amb, 2));
        const float inva = ama > 0.f ? (448.f / ama) : 0.f;
        const float invb = amb > 0.f ? (448.f / amb) : 0.f;
        xsa[r] = ama * (1.f / 448.f);
        xsb[r] = amb * (1.f / 448.f);
        a[r][0] = f4_to_e4m3x4(fa0, inva);
        a[r][1] = f4_to_e4m3x4(fb0, invb);
        a[r][2] = f4_to_e4m3x4(fa1, inva);
        a[r][3] = f4_to_e4m3x4(fb1, invb);
      }
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4 wv0 = sw[g % PSTAGES][cw][m * BLOCK4 + lane * LANE4 + 0];
        const uint4 wv1 = sw[g % PSTAGES][cw][m * BLOCK4 + lane * LANE4 + 1];
        const float ws = __ldg(sc + m * NR * SG + g / PER_SCALE);
        float sa[RT], sb[RT];
#pragma unroll
        for (int r = 0; r < RT; ++r) { sa[r] = ws * xsa[r]; sb[r] = ws * xsb[r]; }
#pragma unroll
        for (int j = 0; j < NTW; ++j) {
          const uint32_t b0 = comp(wv0, j), b1 = comp(wv1, j);
#pragma unroll
          for (int r = 0; r < RT; ++r) {
            float p[4];
            mma_fp8_zero(p, a[r], b0, b1);
            acc[m][r][j][0] = fmaf(p[0], sa[r], acc[m][r][j][0]);
            acc[m][r][j][1] = fmaf(p[1], sa[r], acc[m][r][j][1]);
            acc[m][r][j][2] = fmaf(p[2], sb[r], acc[m][r][j][2]);
            acc[m][r][j][3] = fmaf(p[3], sb[r], acc[m][r][j][3]);
          }
        }
      }
#else
      if (g % PER_SCALE == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
          for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int j = 0; j < NTW; ++j)
              part[m][r][j][0] = part[m][r][j][1] = part[m][r][j][2] = part[m][r][j][3] = 0.f;
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint2 xa[RT], xb[RT];
#pragma unroll
        for (int r = 0; r < RT; ++r) {
          const int r0 = (rw * RT + r) * 16 + gq;
          xa[r] = reinterpret_cast<const uint2*>(&sx[g % PSTAGES][r0][0])[4 * h + t];
          xb[r] = reinterpret_cast<const uint2*>(&sx[g % PSTAGES][r0 + 8][0])[4 * h + t];
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
          const uint4 wv = sw[g % PSTAGES][cw][m * BLOCK4 + lane * LANE4 + h];
#pragma unroll
          for (int j = 0; j < NTW; ++j) {
            const uint32_t word = comp(wv, j);
#if TF_FP_NATIVE
            const uint32_t b0 = tf_common::e4m3x2(word), b1 = tf_common::e4m3x2(word >> 16);
#else
            const uint32_t b0 = fp8pair(word), b1 = fp8pair(word >> 16);
#endif
#pragma unroll
            for (int r = 0; r < RT; ++r) mma(part[m][r][j], xa[r].x, xb[r].x, xa[r].y, xb[r].y, b0, b1);
          }
        }
      }
      if (g % PER_SCALE == PER_SCALE - 1) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
          const float s = __ldg(sc + m * NR * SG + g / PER_SCALE);
#pragma unroll
          for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int j = 0; j < NTW; ++j)
#pragma unroll
              for (int q = 0; q < 4; ++q) acc[m][r][j][q] = fmaf(part[m][r][j][q], s, acc[m][r][j][q]);
        }
      }
#endif
    }
    cp_wait<0>();
    if (live) {
#pragma unroll
      for (int r = 0; r < RT; ++r)
        epilogue<EPI, M, RT>(acc, r, out, N, cb * COLS + 2 * t, pr0[r], pr1[r], v0[r], v1[r], limit);
    }
  }
}

// The instances fp8_experts_cuda and fp8_experts_prompt_cuda launch: SwiGLU gate-up, fp32 and bf16 down.
template __global__ void fp8_expert_kernel<2, 2, 4>(const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int);
template __global__ void fp8_expert_kernel<2, 2, 1>(const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int);
template __global__ void fp8_expert_kernel<1, 0, 4>(const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int);
template __global__ void fp8_expert_kernel<1, 3, 4>(const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int);
template __global__ void fp8_expert_prompt_kernel<2, 2, 2, 2>(const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int);
template __global__ void fp8_expert_prompt_kernel<1, 0, 4, 4>(const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int);
template __global__ void fp8_expert_prompt_kernel<1, 3, 4, 4>(const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int);

extern "C" __global__ void __launch_bounds__(256)
    fn_shared_weighted_init(const float* __restrict__ shared_out, const float* __restrict__ wts,
                            float* __restrict__ moe_f32, int n, int dims, int slots) {
  const int r = blockIdx.x;
  const int d = blockIdx.y * 256 + threadIdx.x;
  if (r >= n || d >= dims) return;
  const float w = __ldg(wts + (size_t)r * slots + (slots - 1));
  moe_f32[(size_t)r * dims + d] = shared_out[(size_t)r * dims + d] * w;
}

extern "C" __global__ void __launch_bounds__(256)
    fn_shared_weighted_add_slot(const float* __restrict__ y, const float* __restrict__ wts,
                                float* __restrict__ moe_f32, int n, int dims, int slots) {
  const int r = blockIdx.x;
  const int d = blockIdx.y * 256 + threadIdx.x;
  if (r >= n || d >= dims) return;
  const size_t slot_idx = (size_t)r * slots + (slots - 1);
  const float w = __ldg(wts + slot_idx);
  moe_f32[(size_t)r * dims + d] += y[slot_idx * dims + d] * w;
}

extern "C" __global__ void __launch_bounds__(256)
    fn_shared_weighted_add_to_bf16(const float* __restrict__ moe_f32, const float* __restrict__ shared_out,
                                   const float* __restrict__ wts, __nv_bfloat16* __restrict__ branch,
                                   int n, int dims, int slots) {
  const int r = blockIdx.x;
  const int d = blockIdx.y * 256 + threadIdx.x;
  if (r >= n || d >= dims) return;
  const float w = __ldg(wts + (size_t)r * slots + (slots - 1));
  const size_t idx = (size_t)r * dims + d;
  branch[idx] = __float2bfloat16_rn(moe_f32[idx] + shared_out[idx] * w);
}

extern "C" __global__ void __launch_bounds__(256)
    fn_shared_weighted_add_f32(float* __restrict__ moe_f32, const float* __restrict__ shared_out,
                               const float* __restrict__ wts, int n, int dims, int slots) {
  const int r = blockIdx.x;
  const int d = blockIdx.y * 256 + threadIdx.x;
  if (r >= n || d >= dims) return;
  const float w = __ldg(wts + (size_t)r * slots + (slots - 1));
  const size_t idx = (size_t)r * dims + d;
  moe_f32[idx] = fmaf(shared_out[idx], w, moe_f32[idx]);
}

template <int WARPS>
__device__ __forceinline__ void fp8_down_w_body(
    const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
    const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
    const int* __restrict__ counts, const int* __restrict__ members, const float* __restrict__ wts,
    float* __restrict__ out, int N, int skip) {
  constexpr int M = 1;
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const uint64_t pol = evict_first_policy();
  fp8_grid_wait();
  const int units = __ldg(counts) * NB;
  const int SG = KG / PER_SCALE, NR = (NB * COLS) / 128;
  for (int unit = blockIdx.x * WARPS + (threadIdx.x >> 5); unit < units; unit += gridDim.x * WARPS) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * (M * BLOCK4);
    const float* sc = scale + ((size_t)e * M * NR + (cb * COLS) / 128) * SG;
    const int col0 = cb * COLS + 2 * t;
    for (int r0 = 0; r0 < cnt; r0 += 16) {
      const bool v0 = r0 + gq < cnt, v1 = r0 + gq + 8 < cnt;
      const int pr0 = v0 ? __ldg(members + first + r0 + gq) : 0;
      const int pr1 = v1 ? __ldg(members + first + r0 + gq + 8) : 0;
      const __nv_bfloat16* x0 = X + (size_t)pr0 * x_stride;
      const __nv_bfloat16* x1 = X + (size_t)pr1 * x_stride;
      float acc[M][1][NTW][4];
#pragma unroll
      for (int j = 0; j < NTW; ++j) acc[0][0][j][0] = acc[0][0][j][1] = acc[0][0][j][2] = acc[0][0][j][3] = 0.f;
      k_loop<M>(acc, blk, sc, KG, lane, t, x0, x1, v0, v1, NR * SG, pol);
      if (v0) {
        const float w = __ldg(wts + pr0);
        const size_t row = (size_t)(pr0 / slots) * N;
#pragma unroll
        for (int j = 0; j < NTW; ++j) {
#if __CUDA_ARCH__ >= 900
          asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};"
                       :: "l"(out + row + col0 + 8 * j), "f"(acc[0][0][j][0] * w), "f"(acc[0][0][j][1] * w)
                       : "memory");
#else
          atomicAdd(out + row + col0 + 8 * j, acc[0][0][j][0] * w);
          atomicAdd(out + row + col0 + 8 * j + 1, acc[0][0][j][1] * w);
#endif
        }
      }
      if (v1) {
        const float w = __ldg(wts + pr1);
        const size_t row = (size_t)(pr1 / slots) * N;
#pragma unroll
        for (int j = 0; j < NTW; ++j) {
#if __CUDA_ARCH__ >= 900
          asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};"
                       :: "l"(out + row + col0 + 8 * j), "f"(acc[0][0][j][2] * w), "f"(acc[0][0][j][3] * w)
                       : "memory");
#else
          atomicAdd(out + row + col0 + 8 * j, acc[0][0][j][2] * w);
          atomicAdd(out + row + col0 + 8 * j + 1, acc[0][0][j][3] * w);
#endif
        }
      }
    }
  }
  fp8_grid_launch();
}

extern "C" __global__ void __launch_bounds__(4 * 32)
    fn_fp8_down_w(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
                  const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                  const int* __restrict__ counts, const int* __restrict__ members, const float* __restrict__ wts,
                  float* __restrict__ out, int N, int skip) {
  fp8_down_w_body<4>(X, x_stride, slots, W, scale, KG, NB, items, counts, members, wts, out, N, skip);
}

extern "C" __global__ void __launch_bounds__(32)
    fn_fp8_down_w_w1(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
                     const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                     const int* __restrict__ counts, const int* __restrict__ members, const float* __restrict__ wts,
                     float* __restrict__ out, int N, int skip) {
  fp8_down_w_body<1>(X, x_stride, slots, W, scale, KG, NB, items, counts, members, wts, out, N, skip);
}

// Lock-free 4-way Split-K weighted down (grid=(units, 1, 4), block=32): 0 SMEM, 0 cluster.sync, 0 DSMEM!
// Uses hardware red.relaxed.gpu.global.add.v2.f32 directly into out; lifts n=1 TP4 EP64 from 128 -> 512 warps on 188 SMs.
extern "C" __global__ void __launch_bounds__(32)
    fn_fp8_down_w_w1_sk4(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
                         const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                         const int* __restrict__ counts, const int* __restrict__ members, const float* __restrict__ wts,
                         float* __restrict__ out, int N, int skip) {
  constexpr int M = 1, SK = 4;
  const int z = blockIdx.z;
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const uint64_t pol = evict_first_policy();
  fp8_grid_wait();
  const int units = __ldg(counts) * NB;
  const int SG = KG / PER_SCALE, NR = (NB * COLS) / 128;
  const int per = KG / SK;
  const int g_start = z * per, g_end = g_start + per;
  for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * (M * BLOCK4);
    const float* sc = scale + ((size_t)e * M * NR + (cb * COLS) / 128) * SG;
    const int col0 = cb * COLS + 2 * t;
    for (int r0 = 0; r0 < cnt; r0 += 16) {
      const bool v0 = r0 + gq < cnt, v1 = r0 + gq + 8 < cnt;
      const int pr0 = v0 ? __ldg(members + first + r0 + gq) : 0;
      const int pr1 = v1 ? __ldg(members + first + r0 + gq + 8) : 0;
      const __nv_bfloat16* x0 = X + (size_t)pr0 * x_stride;
      const __nv_bfloat16* x1 = X + (size_t)pr1 * x_stride;
      float acc[M][1][NTW][4];
#pragma unroll
      for (int j = 0; j < NTW; ++j) acc[0][0][j][0] = acc[0][0][j][1] = acc[0][0][j][2] = acc[0][0][j][3] = 0.f;
      k_loop_range<M>(acc, blk, sc, g_start, g_end, lane, t, x0, x1, v0, v1, NR * SG, pol);
      if (v0) {
        const float w = __ldg(wts + pr0);
        const size_t row = (size_t)(pr0 / slots) * N;
#pragma unroll
        for (int j = 0; j < NTW; ++j) {
#if __CUDA_ARCH__ >= 900
          asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};"
                       :: "l"(out + row + col0 + 8 * j), "f"(acc[0][0][j][0] * w), "f"(acc[0][0][j][1] * w)
                       : "memory");
#else
          atomicAdd(out + row + col0 + 8 * j, acc[0][0][j][0] * w);
          atomicAdd(out + row + col0 + 8 * j + 1, acc[0][0][j][1] * w);
#endif
        }
      }
      if (v1) {
        const float w = __ldg(wts + pr1);
        const size_t row = (size_t)(pr1 / slots) * N;
#pragma unroll
        for (int j = 0; j < NTW; ++j) {
#if __CUDA_ARCH__ >= 900
          asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};"
                       :: "l"(out + row + col0 + 8 * j), "f"(acc[0][0][j][2] * w), "f"(acc[0][0][j][3] * w)
                       : "memory");
#else
          atomicAdd(out + row + col0 + 8 * j, acc[0][0][j][2] * w);
          atomicAdd(out + row + col0 + 8 * j + 1, acc[0][0][j][3] * w);
#endif
        }
      }
    }
  }
  fp8_grid_launch();
}

extern "C" __global__ void __launch_bounds__(PWARPS * 32, PMIN)
    fn_fp8_prompt_down_w(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                         const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                         const int* __restrict__ items, const int* __restrict__ counts,
                         const int* __restrict__ members, const float* __restrict__ wts,
                         float* __restrict__ out, int N, int skip) {
  constexpr int M = 1, RT = 4, CW = 4;
  __shared__ uint4 sw[PSTAGES][CW][M * BLOCK4];
  __shared__ uint4 sx[PSTAGES][64][4];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const int cw = warp % CW, rw = warp / CW;
  const int groups = NB / CW;
  const int units = __ldg(counts) * groups;
  const int SG = KG / PER_SCALE, NR = (NB * COLS) / 128;
  for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const int it = unit / groups, cg = unit - it * groups;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const int cb = cg * CW + cw;
    const float* sc = scale + ((size_t)e * M * NR + (cb * COLS) / 128) * SG;
    int pr0[RT], pr1[RT];
    bool v0[RT], v1[RT];
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      const int r0 = (rw * RT + r) * 16;
      v0[r] = r0 + gq < cnt;
      v1[r] = r0 + gq + 8 < cnt;
      pr0[r] = v0[r] ? __ldg(members + first + r0 + gq) : 0;
      pr1[r] = v1[r] ? __ldg(members + first + r0 + gq + 8) : 0;
    }
    const __nv_bfloat16* xrow[2];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int p = min((threadIdx.x + c * PWARPS * 32) / 4, cnt - 1);
      const int pr = __ldg(members + first + p);
      xrow[c] = X + (size_t)pr * x_stride + ((threadIdx.x + c * PWARPS * 32) % 4) * 8;
    }
    const uint4* base = W + ((size_t)e * NB + cg * CW) * (size_t)KG * (M * BLOCK4);
    auto stage = [&](int g) {
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int i = threadIdx.x + c * PWARPS * 32;
        cp16(&sx[g % PSTAGES][i / 4][i % 4], xrow[c] + g * 32);
      }
      for (int i = threadIdx.x; i < CW * M * BLOCK4; i += PWARPS * 32) {
        const int c = i / (M * BLOCK4), j = i % (M * BLOCK4);
        cp16(&sw[g % PSTAGES][c][j], base + ((size_t)c * KG + g) * (M * BLOCK4) + j);
      }
    };
    __syncthreads();
#pragma unroll
    for (int g = 0; g < PSTAGES - 1; ++g) {
      if (g < KG) stage(g);
      cp_commit();
    }
    float acc[RT][NTW][4];
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int j = 0; j < NTW; ++j) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;
    const bool live = rw * RT * 16 < cnt;
    for (int g = 0; g < KG; ++g) {
      cp_wait<PSTAGES - 2>();
      __syncthreads();
      if (g + PSTAGES - 1 < KG) stage(g + PSTAGES - 1);
      cp_commit();
      if (!live) continue;
#if __CUDA_ARCH__ >= 890
      uint32_t a[RT][4];
      float xsa[RT], xsb[RT];
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        const int r0 = (rw * RT + r) * 16 + gq;
        const uint2* pa = reinterpret_cast<const uint2*>(&sx[g % PSTAGES][r0][0]);
        const uint2* pb = reinterpret_cast<const uint2*>(&sx[g % PSTAGES][r0 + 8][0]);
        const float4 fa0 = bf16x4_to_f4(pa[t]), fa1 = bf16x4_to_f4(pa[4 + t]);
        const float4 fb0 = bf16x4_to_f4(pb[t]), fb1 = bf16x4_to_f4(pb[4 + t]);
        float ama = fmaxf(max_abs_f4(fa0), max_abs_f4(fa1));
        float amb = fmaxf(max_abs_f4(fb0), max_abs_f4(fb1));
        ama = fmaxf(ama, __shfl_xor_sync(0xffffffffu, ama, 1));
        ama = fmaxf(ama, __shfl_xor_sync(0xffffffffu, ama, 2));
        amb = fmaxf(amb, __shfl_xor_sync(0xffffffffu, amb, 1));
        amb = fmaxf(amb, __shfl_xor_sync(0xffffffffu, amb, 2));
        const float inva = ama > 0.f ? (448.f / ama) : 0.f;
        const float invb = amb > 0.f ? (448.f / amb) : 0.f;
        xsa[r] = ama * (1.f / 448.f);
        xsb[r] = amb * (1.f / 448.f);
        a[r][0] = f4_to_e4m3x4(fa0, inva);
        a[r][1] = f4_to_e4m3x4(fb0, invb);
        a[r][2] = f4_to_e4m3x4(fa1, inva);
        a[r][3] = f4_to_e4m3x4(fb1, invb);
      }
      const uint4 wv0 = sw[g % PSTAGES][cw][lane * LANE4 + 0];
      const uint4 wv1 = sw[g % PSTAGES][cw][lane * LANE4 + 1];
      const float ws = __ldg(sc + g / PER_SCALE);
      float sa[RT], sb[RT];
#pragma unroll
      for (int r = 0; r < RT; ++r) { sa[r] = ws * xsa[r]; sb[r] = ws * xsb[r]; }
#pragma unroll
      for (int j = 0; j < NTW; ++j) {
        const uint32_t b0 = comp(wv0, j), b1 = comp(wv1, j);
#pragma unroll
        for (int r = 0; r < RT; ++r) {
          float p[4];
          mma_fp8_zero(p, a[r], b0, b1);
          acc[r][j][0] = fmaf(p[0], sa[r], acc[r][j][0]);
          acc[r][j][1] = fmaf(p[1], sa[r], acc[r][j][1]);
          acc[r][j][2] = fmaf(p[2], sb[r], acc[r][j][2]);
          acc[r][j][3] = fmaf(p[3], sb[r], acc[r][j][3]);
        }
      }
#endif
    }
    cp_wait<0>();
    if (live) {
      const int col0 = cb * COLS + 2 * t;
#pragma unroll
      for (int r = 0; r < RT; ++r) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          if (!(h ? v1[r] : v0[r])) continue;
          const int pr = h ? pr1[r] : pr0[r];
          const float w = __ldg(wts + pr);
          const size_t row = (size_t)(pr / slots) * N;
#pragma unroll
          for (int j = 0; j < NTW; ++j) {
            const int col = col0 + 8 * j;
#if __CUDA_ARCH__ >= 900
            asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};"
                         :: "l"(out + row + col), "f"(acc[r][j][2 * h] * w), "f"(acc[r][j][2 * h + 1] * w)
                         : "memory");
#else
            atomicAdd(out + row + col, acc[r][j][2 * h] * w);
            atomicAdd(out + row + col + 1, acc[r][j][2 * h + 1] * w);
#endif
          }
        }
      }
    }
  }
  fp8_grid_launch();
}

// Pre-quantize BF16 X [rows, K] (stride x_stride) to E4M3 Xq [rows, K] + FP32 Xs [rows, K/128] (1x128 scales).
extern "C" __global__ void __launch_bounds__(256)
    fn_fp8_quant_k128(const __nv_bfloat16* __restrict__ X, int x_stride, uint8_t* __restrict__ Xq,
                      float* __restrict__ Xs, int rows, int K) {
#if __CUDA_ARCH__ >= 890
  fp8_grid_wait();
  const int SG = K / 128;
  const int grp = blockIdx.x * 16 + (threadIdx.x >> 4);
  const int t = threadIdx.x & 15;
  if (grp < rows * SG) {
    const int row = grp / SG, sg = grp - row * SG;
    const uint4 v = *reinterpret_cast<const uint4*>(X + (size_t)row * x_stride + sg * 128 + t * 8);
    const float4 f0 = bf16x4_to_f4(make_uint2(v.x, v.y));
    const float4 f1 = bf16x4_to_f4(make_uint2(v.z, v.w));
    float am = fmaxf(max_abs_f4(f0), max_abs_f4(f1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
    const float inv = am > 0.f ? __fdividef(448.f, am) : 0.f;
    *reinterpret_cast<uint2*>(Xq + (size_t)row * K + sg * 128 + t * 8) =
        make_uint2(f4_to_e4m3x4(f0, inv), f4_to_e4m3x4(f1, inv));
    if (t == 0) Xs[(size_t)row * SG + sg] = am * (1.f / 448.f);
  }
  fp8_grid_launch();
#endif
}

// Pre-quantized W8A8 prompt gate-up (M=2, SwiGLU) with 8 warps (RW=4, CW=2, RT=1 -> halves accumulator regs 128->64 for 2x warp occupancy = 16w/SM,
// 4x SMEM weight reuse, hoisted pr/slots divisions, XOR-swizzled bank-conflict-free sx, tail warp skip, and fused 1x64 E4M3 quant epilogue).
extern "C" __global__ void __launch_bounds__(8 * 32, 2)
    fn_fp8_prompt_up_q(const uint8_t* __restrict__ Xq, const float* __restrict__ Xs, int x_stride, int slots,
                       const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                       const int* __restrict__ items, const int* __restrict__ counts,
                       const int* __restrict__ members, uint8_t* __restrict__ out_q, float* __restrict__ out_s,
                       int N, float limit, int skip) {
  constexpr int M = 2, CW = 2;
  __shared__ uint4 sw[PSTAGES][CW][M][2][32];
  __shared__ uint4 sx[PSTAGES][64][2];
  __shared__ float sxs[64][17]; // caches Xs[xr][0..SG-1] (4,352 B -> 29,952 B total, still 2 CTAs/SM; kills 16 uncoalesced __ldg/unit!)
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const int cw = warp & 1, rw = warp >> 1;
  const int groups = NB / CW;
  // 256 threads = 2(cw) * 2(m) * 64(j): 1 cp16/thread for weights!
  const int sw_c = threadIdx.x >> 7, sw_m = (threadIdx.x >> 6) & 1, sw_j = threadIdx.x & 63;
  const int sw_h = sw_j & 1, sw_l = sw_j >> 1;
  const int SG = KG / PER_SCALE, NR = (NB * COLS) / 128;
  const int NS64 = N / 64;
  // Weight-first PDL: wait before reading Xq/Xs (plan counts/items/members are already finished before quantK128).
  const int units = __ldg(counts) * groups;
  bool waited = false;
  for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const int it = unit / groups, cg = unit - it * groups;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const int cb = cg * CW + cw;
    const float* sc = scale + ((size_t)e * M * NR + (cb * COLS) / 128) * SG;
    const int r0 = rw * 16;
    const bool v0 = r0 + gq < cnt;
    const bool v1 = r0 + gq + 8 < cnt;
    const int pr0 = v0 ? __ldg(members + first + r0 + gq) : 0;
    const int pr1 = v1 ? __ldg(members + first + r0 + gq + 8) : 0;
    const int xr0 = slots ? pr0 / slots : pr0;
    const int xr1 = slots ? pr1 / slots : pr1;
    const int row_t = threadIdx.x >> 1;
    const bool load_x = threadIdx.x < 128 && row_t < ((cnt + 15) & ~15);
    const int p = min(row_t, cnt - 1);
    const int pr = load_x ? __ldg(members + first + p) : 0;
    const int sx_swz = (threadIdx.x & 1) ^ ((row_t >> 2) & 1);
    const uint8_t* xrow = Xq + (size_t)(slots ? pr / slots : pr) * x_stride + (threadIdx.x & 1) * 16;
    const uint4* base = W + ((size_t)e * NB + cg * CW) * (size_t)KG * (M * BLOCK4);
    auto stageW = [&](int g) {
      cp16(&sw[g % PSTAGES][sw_c][sw_m][sw_h][sw_l], base + ((size_t)sw_c * KG + g) * (M * BLOCK4) + sw_m * BLOCK4 + sw_j);
    };
    auto stageX = [&](int g) {
      if (load_x) cp16(&sx[g % PSTAGES][row_t][sx_swz], xrow + g * 32);
    };
    auto stage = [&](int g) {
      stageX(g);
      stageW(g);
    };
    __syncthreads();
    if (!waited) {
      // Stream 3 prologue weight stages (12 KiB/CTA) while quantK128 finishes writing Xq/Xs!
#pragma unroll
      for (int g = 0; g < PSTAGES - 1; ++g) {
        if (g < KG) stageW(g);
      }
      fp8_grid_wait();
      waited = true;
#pragma unroll
      for (int g = 0; g < PSTAGES - 1; ++g) {
        if (g < KG) stageX(g);
        cp_commit();
      }
    } else {
#pragma unroll
      for (int g = 0; g < PSTAGES - 1; ++g) {
        if (g < KG) stage(g);
        cp_commit();
      }
    }
    const bool cache_xs = SG <= 16;
    __shared__ int sxr[64];
    if (cache_xs) {
      if (threadIdx.x < cnt) {
        const int pr_i = __ldg(members + first + threadIdx.x);
        sxr[threadIdx.x] = slots ? pr_i / slots : pr_i;
      }
      __syncthreads();
      for (int idx = threadIdx.x; idx < cnt * SG; idx += 256) {
        const int r_i = idx / SG, s_i = idx - r_i * SG;
        sxs[r_i][s_i] = __ldg(Xs + (size_t)sxr[r_i] * SG + s_i);
      }
    }
    float acc[M][NTW][4];
    float part[M][NTW][4];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int j = 0; j < NTW; ++j) acc[m][j][0] = acc[m][j][1] = acc[m][j][2] = acc[m][j][3] = 0.f;
    const bool live = r0 < cnt;
    const int r_a = r0 + gq, r_b = r_a + 8;
    const int sw_a0 = (r_a >> 2) & 1, sw_a1 = sw_a0 ^ 1;
    const int sw_b0 = (r_b >> 2) & 1, sw_b1 = sw_b0 ^ 1;
    for (int g = 0; g < KG; ++g) {
      cp_wait<PSTAGES - 2>();
      __syncthreads();
      if (g + PSTAGES - 1 < KG) stage(g + PSTAGES - 1);
      cp_commit();
      if (!live) continue;
#if __CUDA_ARCH__ >= 890
      uint32_t a[4];
      const uint32_t* pa0 = reinterpret_cast<const uint32_t*>(&sx[g % PSTAGES][r_a][sw_a0]);
      const uint32_t* pa1 = reinterpret_cast<const uint32_t*>(&sx[g % PSTAGES][r_a][sw_a1]);
      const uint32_t* pb0 = reinterpret_cast<const uint32_t*>(&sx[g % PSTAGES][r_b][sw_b0]);
      const uint32_t* pb1 = reinterpret_cast<const uint32_t*>(&sx[g % PSTAGES][r_b][sw_b1]);
      a[0] = pa0[t];
      a[1] = pb0[t];
      a[2] = pa1[t];
      a[3] = pb1[t];
      const bool first_k = (g % PER_SCALE) == 0;
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4 wv0 = sw[g % PSTAGES][cw][m][0][lane];
        const uint4 wv1 = sw[g % PSTAGES][cw][m][1][lane];
#pragma unroll
        for (int j = 0; j < NTW; ++j) {
          const uint32_t b0 = comp(wv0, j), b1 = comp(wv1, j);
          if (first_k) mma_fp8_zero(part[m][j], a, b0, b1);
          else mma_fp8_acc(part[m][j], a, b0, b1);
        }
      }
      if ((g % PER_SCALE) == PER_SCALE - 1) {
        const int sg = g / PER_SCALE;
        const float xsa = v0 ? (cache_xs ? sxs[r_a][sg] : __ldg(Xs + (size_t)xr0 * SG + sg)) : 0.f;
        const float xsb = v1 ? (cache_xs ? sxs[r_b][sg] : __ldg(Xs + (size_t)xr1 * SG + sg)) : 0.f;
#pragma unroll
        for (int m = 0; m < M; ++m) {
          const float ws = __ldg(sc + m * NR * SG + sg);
          const float sa = ws * xsa, sb = ws * xsb;
#pragma unroll
          for (int j = 0; j < NTW; ++j) {
            acc[m][j][0] = fmaf(part[m][j][0], sa, acc[m][j][0]);
            acc[m][j][1] = fmaf(part[m][j][1], sa, acc[m][j][1]);
            acc[m][j][2] = fmaf(part[m][j][2], sb, acc[m][j][2]);
            acc[m][j][3] = fmaf(part[m][j][3], sb, acc[m][j][3]);
          }
        }
      }
#endif
    }
    cp_wait<0>();
    __syncthreads();
#if __CUDA_ARCH__ >= 890
    // Fused SwiGLU + 1x64 E4M3 quantization epilogue (1 barrier for 64-col amax across CW=2).
    float (*smax)[2] = reinterpret_cast<float (*)[2]>(sx);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const bool v = live && (h ? v1 : v0);
      const int row64 = r0 + gq + h * 8;
      float am = 0.f;
      if (v) {
#pragma unroll
        for (int j = 0; j < NTW; ++j) {
          const float o0 = swiglu(acc[0][j][2 * h], acc[1][j][2 * h], limit);
          const float o1 = swiglu(acc[0][j][2 * h + 1], acc[1][j][2 * h + 1], limit);
          acc[0][j][2 * h] = o0;
          acc[0][j][2 * h + 1] = o1;
          am = fmaxf(am, fmaxf(fabsf(o0), fabsf(o1)));
        }
      }
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
      if (t == 0) smax[row64][cw] = am;
    }
    __syncthreads();
    // Stage 64x64 E4M3 tile into free sw SMEM (4 KiB) -> 1 coalesced uint4 (16B) global store/thread (8x fewer store txns!).
    uint8_t (*so)[64] = reinterpret_cast<uint8_t (*)[64]>(sw);
    const int lc0 = cw * 32 + 2 * t;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const bool v = live && (h ? v1 : v0);
      if (!v) continue;
      const int row64 = r0 + gq + h * 8;
      const float am64 = fmaxf(smax[row64][0], smax[row64][1]);
      const float inv = am64 > 0.f ? __fdividef(448.f, am64) : 0.f;
#pragma unroll
      for (int j = 0; j < NTW; ++j) {
        uint16_t e2;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n"
            : "=h"(e2)
            : "f"(acc[0][j][2 * h] * inv), "f"(acc[0][j][2 * h + 1] * inv));
        *reinterpret_cast<uint16_t*>(&so[row64][lc0 + 8 * j]) = e2;
      }
      if (cw == 0 && t == 0) out_s[(size_t)(first + row64) * NS64 + cg] = am64 * (1.f / 448.f);
    }
    __syncthreads();
    {
      const int out_r = threadIdx.x >> 2;
      const int oq = threadIdx.x & 3;
      if (out_r < cnt) {
        reinterpret_cast<uint4*>(out_q + (size_t)(first + out_r) * N + cg * 64)[oq] =
            reinterpret_cast<const uint4*>(so[out_r])[oq];
      }
    }
#endif
  }
  fp8_grid_launch();
}

// Pre-quantized W8A8 prompt weighted down (M=1, atomicAdd into moe_f32) with compact (first+row) activations,
// 8 warps (RW=2, CW=4, RT=2: halves accumulator regs 128->64 for 2x occupancy), XOR-swizzled bank-conflict-free sx & sxs[64][9].
extern "C" __global__ void __launch_bounds__(8 * 32, 2)
    fn_fp8_prompt_down_w_q(const uint8_t* __restrict__ Xq, const float* __restrict__ Xs, int x_stride, int slots,
                           const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                           const int* __restrict__ items, const int* __restrict__ counts,
                           const int* __restrict__ members, const float* __restrict__ wts,
                           float* __restrict__ out, int N, int skip) {
  constexpr int M = 1, RT = 2, CW = 4, DWARPS = 8;
  __shared__ uint4 sw[PSTAGES][CW][2][32];
  __shared__ uint4 sx[PSTAGES][64][2];
  __shared__ float sxs[64][9];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const int cw = warp % CW, rw = warp / CW;
  const int groups = NB / CW;
  const int units = __ldg(counts) * groups;
  const int SGW = KG / PER_SCALE, SGX = KG / 2, NR = (NB * COLS) / 128;
  const int sw_c = threadIdx.x >> 6, sw_j = threadIdx.x & 63;
  const int sw_h = sw_j & 1, sw_l = sw_j >> 1;
  bool waited = false;
  for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const int it = unit / groups, cg = unit - it * groups;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const int cb = cg * CW + cw;
    const float* sc = scale + ((size_t)e * M * NR + (cb * COLS) / 128) * SGW;
    int pr0[RT], pr1[RT];
    bool v0[RT], v1[RT];
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      const int r0 = (rw * RT + r) * 16;
      v0[r] = r0 + gq < cnt;
      v1[r] = r0 + gq + 8 < cnt;
      pr0[r] = v0[r] ? __ldg(members + first + r0 + gq) : 0;
      pr1[r] = v1[r] ? __ldg(members + first + r0 + gq + 8) : 0;
    }
    const int row_t = threadIdx.x >> 1;
    const bool load_x = threadIdx.x < 128 && row_t < ((cnt + 15) & ~15);
    const int p = min(row_t, cnt - 1);
    const int sx_swz = (threadIdx.x & 1) ^ ((row_t >> 2) & 1);
    const uint8_t* xrow = Xq + (size_t)(first + p) * x_stride + (threadIdx.x & 1) * 16;
    const uint4* base = W + ((size_t)e * NB + cg * CW) * (size_t)KG * (M * BLOCK4);
    auto stageW = [&](int g) {
      cp16(&sw[g % PSTAGES][sw_c][sw_h][sw_l], base + ((size_t)sw_c * KG + g) * (M * BLOCK4) + sw_j);
    };
    auto stageX = [&](int g) {
      if (load_x) cp16(&sx[g % PSTAGES][row_t][sx_swz], xrow + g * 32);
    };
    auto stage = [&](int g) {
      stageX(g);
      stageW(g);
    };
    __syncthreads();
    if (!waited) {
      // Weight-first PDL: stream 3 prologue weight stages while fn_fp8_prompt_up_q finishes writing Xq/Xs!
#pragma unroll
      for (int g = 0; g < PSTAGES - 1; ++g) {
        if (g < KG) stageW(g);
      }
      fp8_grid_wait();
      waited = true;
#pragma unroll
      for (int g = 0; g < PSTAGES - 1; ++g) {
        if (g < KG) stageX(g);
        cp_commit();
      }
    } else {
#pragma unroll
      for (int g = 0; g < PSTAGES - 1; ++g) {
        if (g < KG) stage(g);
        cp_commit();
      }
    }
    const bool cache_xs = SGX <= 8;
    if (cache_xs) {
      for (int idx = threadIdx.x; idx < cnt * SGX; idx += DWARPS * 32) {
        const int r_i = idx / SGX, s_i = idx - r_i * SGX;
        sxs[r_i][s_i] = __ldg(Xs + (size_t)(first + r_i) * SGX + s_i);
      }
    }
    float acc[RT][NTW][4];
    float part[RT][NTW][4];
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int j = 0; j < NTW; ++j) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;
    const bool live = rw * RT * 16 < cnt;
    for (int g = 0; g < KG; ++g) {
      cp_wait<PSTAGES - 2>();
      __syncthreads();
      if (g + PSTAGES - 1 < KG) stage(g + PSTAGES - 1);
      cp_commit();
      if (!live) continue;
#if __CUDA_ARCH__ >= 890
      uint32_t a[RT][4];
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        const int r0 = (rw * RT + r) * 16 + gq;
        const int sw_a0 = (r0 >> 2) & 1, sw_a1 = sw_a0 ^ 1;
        const int sw_b0 = ((r0 + 8) >> 2) & 1, sw_b1 = sw_b0 ^ 1;
        const uint32_t* pa0 = reinterpret_cast<const uint32_t*>(&sx[g % PSTAGES][r0][sw_a0]);
        const uint32_t* pa1 = reinterpret_cast<const uint32_t*>(&sx[g % PSTAGES][r0][sw_a1]);
        const uint32_t* pb0 = reinterpret_cast<const uint32_t*>(&sx[g % PSTAGES][r0 + 8][sw_b0]);
        const uint32_t* pb1 = reinterpret_cast<const uint32_t*>(&sx[g % PSTAGES][r0 + 8][sw_b1]);
        a[r][0] = pa0[t];
        a[r][1] = pb0[t];
        a[r][2] = pa1[t];
        a[r][3] = pb1[t];
      }
      const uint4 wv0 = sw[g % PSTAGES][cw][0][lane];
      const uint4 wv1 = sw[g % PSTAGES][cw][1][lane];
      const bool first_k = (g & 1) == 0;
#pragma unroll
      for (int j = 0; j < NTW; ++j) {
        const uint32_t b0 = comp(wv0, j), b1 = comp(wv1, j);
#pragma unroll
        for (int r = 0; r < RT; ++r) {
          if (first_k) mma_fp8_zero(part[r][j], a[r], b0, b1);
          else mma_fp8_acc(part[r][j], a[r], b0, b1);
        }
      }
      if ((g & 1) == 1) {
        const int sgw = g >> 2, sgx = g >> 1;
        const float ws = __ldg(sc + sgw);
#pragma unroll
        for (int r = 0; r < RT; ++r) {
          const int r0_idx = (rw * RT + r) * 16 + gq;
          const float xa_v = v0[r] ? (cache_xs ? sxs[r0_idx][sgx] : __ldg(Xs + (size_t)(first + r0_idx) * SGX + sgx)) : 0.f;
          const float xb_v = v1[r] ? (cache_xs ? sxs[r0_idx + 8][sgx] : __ldg(Xs + (size_t)(first + r0_idx + 8) * SGX + sgx)) : 0.f;
          const float sa = ws * xa_v;
          const float sb = ws * xb_v;
#pragma unroll
          for (int j = 0; j < NTW; ++j) {
            acc[r][j][0] = fmaf(part[r][j][0], sa, acc[r][j][0]);
            acc[r][j][1] = fmaf(part[r][j][1], sa, acc[r][j][1]);
            acc[r][j][2] = fmaf(part[r][j][2], sb, acc[r][j][2]);
            acc[r][j][3] = fmaf(part[r][j][3], sb, acc[r][j][3]);
          }
        }
      }
#endif
    }
    cp_wait<0>();
    if (live) {
      const int col0 = cb * COLS + 2 * t;
#pragma unroll
      for (int r = 0; r < RT; ++r) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          if (!(h ? v1[r] : v0[r])) continue;
          const int pr = h ? pr1[r] : pr0[r];
          const float w = __ldg(wts + pr);
          const size_t row = (size_t)(pr / slots) * N;
#pragma unroll
          for (int j = 0; j < NTW; ++j) {
            const int col = col0 + 8 * j;
#if __CUDA_ARCH__ >= 900
            asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};"
                         :: "l"(out + row + col), "f"(acc[r][j][2 * h] * w), "f"(acc[r][j][2 * h + 1] * w)
                         : "memory");
#else
            atomicAdd(out + row + col, acc[r][j][2 * h] * w);
            atomicAdd(out + row + col + 1, acc[r][j][2 * h + 1] * w);
#endif
          }
        }
      }
    }
  }
  fp8_grid_launch();
}

// ============================================================================================================
// Prefill BM=128, BK=64 (tile=128, 512t = 16 warps/SM, 1 CTA/SM, PSTAGES=3) W8A8 MoE Kernels:
// Eliminates 36% 3rd-item tail weight waste at M=4352 (~136 tok/expert on BOTH TP4 EP64 & GB10!),
// doubles weight reuse per SMEM load, halves __syncthreads()/DEPBAR (64->32 in up, 16->8 in down),
// puts 100% of threads on stageX, and eliminates the first_k branch in down!
// ============================================================================================================
constexpr int PSTAGES128 = 3;

__device__ __forceinline__ void ldmatrix4_s(uint32_t (&a)[4], const void* p) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
}

struct PromptUpQ128Smem {
  uint4 sw[PSTAGES128][2][2][2][2][32];  // 24,576 B
  uint4 sx[PSTAGES128][128][4];          // 24,576 B
  float sxs[128][17];                    // 8,704 B
  int sxr[128];                          // 512 B
};                                       // Total: 58,368 B (dynamic SMEM)
static_assert(sizeof(PromptUpQ128Smem) == 58368, "PromptUpQ128Smem size must match experts.zig");

extern "C" __global__ void __launch_bounds__(16 * 32, 1)
    fn_fp8_prompt_up_q_128(const uint8_t* __restrict__ Xq, const float* __restrict__ Xs, int x_stride, int slots,
                           const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                           const int* __restrict__ items, const int* __restrict__ counts,
                           const int* __restrict__ members, uint8_t* __restrict__ out_q, float* __restrict__ out_s,
                           int N, float limit, int skip) {
  constexpr int M = 2, CW = 2;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  PromptUpQ128Smem& sm = *reinterpret_cast<PromptUpQ128Smem*>(smem_raw);
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, gq = lane >> 2, t = lane & 3;
  const int cw = warp & 1, rw = warp >> 1;
  const int groups = NB / CW;
  // 512 threads = 2(cw) * 2(m) * 2(k2) * 64(j): exact 1 cp16/thread for weights!
  const int sw_c = tid >> 8, sw_m = (tid >> 7) & 1, sw_k = (tid >> 6) & 1, sw_j = tid & 63;
  const int sw_h = sw_j & 1, sw_l = sw_j >> 1;
  // 512 threads = 128(row_t) * 4(ch): exact 1 cp16/thread for X (100% active)!
  const int row_t = tid >> 2, x_ch = tid & 3;
  const int sx_swz = x_ch ^ (row_t & 3);
  const int SG = KG / PER_SCALE, NR = (NB * COLS) / 128, KG2 = KG >> 1;
  const int NS64 = N / 64;
  const int units = __ldg(counts) * groups;
  bool waited = false;
  for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const int it = unit / groups, cg = unit - it * groups;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const int cb = cg * CW + cw;
    const float* sc = scale + ((size_t)e * M * NR + (cb * COLS) / 128) * SG;
    const int r0 = rw * 16;
    const bool v0 = r0 + gq < cnt;
    const bool v1 = r0 + gq + 8 < cnt;
    const bool load_x = row_t < ((cnt + 15) & ~15);
    const int p = min(row_t, cnt - 1);
    const int pr = load_x ? __ldg(members + first + p) : 0;
    const int xr_t = slots ? pr / slots : pr;
    const uint8_t* xrow = Xq + (size_t)xr_t * x_stride + x_ch * 16;
    const uint4* base = W + ((size_t)e * NB + cg * CW) * (size_t)KG * (M * BLOCK4);
    auto stageW = [&](int g2) {
      cp16(&sm.sw[g2 % PSTAGES128][sw_c][sw_m][sw_k][sw_h][sw_l],
           base + ((size_t)sw_c * KG + (2 * g2 + sw_k)) * (M * BLOCK4) + sw_m * BLOCK4 + sw_j);
    };
    auto stageX = [&](int g2) {
      if (load_x) cp16(&sm.sx[g2 % PSTAGES128][row_t][sx_swz], xrow + g2 * 64);
    };
    auto stage = [&](int g2) {
      stageX(g2);
      stageW(g2);
    };
    // Fuse sxr write before existing __syncthreads() (eliminates duplicate __ldg(members), /9 div, and 1 barrier/unit!).
    if (x_ch == 0 && row_t < cnt) sm.sxr[row_t] = xr_t;
    __syncthreads();
    if (!waited) {
      // Double-depth weight-first PDL prologue (2 stages = 16 KiB/CTA overlapped behind quant)!
#pragma unroll
      for (int g2 = 0; g2 < PSTAGES128 - 1; ++g2) {
        if (g2 < KG2) stageW(g2);
      }
      fp8_grid_wait();
      waited = true;
#pragma unroll
      for (int g2 = 0; g2 < PSTAGES128 - 1; ++g2) {
        if (g2 < KG2) stageX(g2);
        cp_commit();
      }
    } else {
#pragma unroll
      for (int g2 = 0; g2 < PSTAGES128 - 1; ++g2) {
        if (g2 < KG2) stage(g2);
        cp_commit();
      }
    }
    const bool cache_xs = SG <= 16;
    if (cache_xs) {
      for (int idx = tid; idx < cnt * SG; idx += 512) {
        const int r_i = idx / SG, s_i = idx - r_i * SG;
        sm.sxs[r_i][s_i] = __ldg(Xs + (size_t)sm.sxr[r_i] * SG + s_i);
      }
    }
    float acc[M][NTW][4];
    float part[M][NTW][4];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int j = 0; j < NTW; ++j) acc[m][j][0] = acc[m][j][1] = acc[m][j][2] = acc[m][j][3] = 0.f;
    const bool live = r0 < cnt;
    const int r_a = r0 + gq, r_b = r_a + 8;
    const int r_ldm = r0 + (lane & 15);
    const int ldm_swz0 = (0 + (lane >> 4)) ^ (r_ldm & 3);
    const int ldm_swz1 = (2 + (lane >> 4)) ^ (r_ldm & 3);
    // Unroll g2 by 2 (128-K scale step) -> eliminates runtime first_k & (g2&1) branches + ldmatrix.x4 (4x fewer LDS)!
    for (int g4 = 0; g4 < KG2; g4 += 2) {
#pragma unroll
      for (int h2 = 0; h2 < 2; ++h2) {
        const int g2 = g4 + h2;
        cp_wait<PSTAGES128 - 2>();
        __syncthreads();
        if (g2 + PSTAGES128 - 1 < KG2) stage(g2 + PSTAGES128 - 1);
        cp_commit();
        if (!live) continue;
#if __CUDA_ARCH__ >= 890
        const int st_i = g2 % PSTAGES128;
#pragma unroll
        for (int k2 = 0; k2 < 2; ++k2) {
          uint32_t a[4];
          ldmatrix4_s(a, &sm.sx[st_i][r_ldm][k2 == 0 ? ldm_swz0 : ldm_swz1]);
#pragma unroll
          for (int m = 0; m < M; ++m) {
            const uint4 wv0 = sm.sw[st_i][cw][m][k2][0][lane];
            const uint4 wv1 = sm.sw[st_i][cw][m][k2][1][lane];
#pragma unroll
            for (int j = 0; j < NTW; ++j) {
              const uint32_t b0 = comp(wv0, j), b1 = comp(wv1, j);
              if (h2 == 0 && k2 == 0) mma_fp8_zero(part[m][j], a, b0, b1);
              else mma_fp8_acc(part[m][j], a, b0, b1);
            }
          }
        }
#endif
      }
      if (!live) continue;
#if __CUDA_ARCH__ >= 890
      const int sg = g4 >> 1;
      const float xsa = v0 ? (cache_xs ? sm.sxs[r_a][sg] : __ldg(Xs + (size_t)sm.sxr[r_a] * SG + sg)) : 0.f;
      const float xsb = v1 ? (cache_xs ? sm.sxs[r_b][sg] : __ldg(Xs + (size_t)sm.sxr[r_b] * SG + sg)) : 0.f;
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const float ws = __ldg(sc + m * NR * SG + sg);
        const float sa = ws * xsa, sb = ws * xsb;
#pragma unroll
        for (int j = 0; j < NTW; ++j) {
          acc[m][j][0] = fmaf(part[m][j][0], sa, acc[m][j][0]);
          acc[m][j][1] = fmaf(part[m][j][1], sa, acc[m][j][1]);
          acc[m][j][2] = fmaf(part[m][j][2], sb, acc[m][j][2]);
          acc[m][j][3] = fmaf(part[m][j][3], sb, acc[m][j][3]);
        }
      }
#endif
    }
    cp_wait<0>();
    __syncthreads();
#if __CUDA_ARCH__ >= 890
    float (*smax)[2] = reinterpret_cast<float (*)[2]>(sm.sx);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const bool v = live && (h ? v1 : v0);
      const int row128 = r0 + gq + h * 8;
      float am = 0.f;
      if (v) {
#pragma unroll
        for (int j = 0; j < NTW; ++j) {
          const float o0 = swiglu(acc[0][j][2 * h], acc[1][j][2 * h], limit);
          const float o1 = swiglu(acc[0][j][2 * h + 1], acc[1][j][2 * h + 1], limit);
          acc[0][j][2 * h] = o0;
          acc[0][j][2 * h + 1] = o1;
          am = fmaxf(am, fmaxf(fabsf(o0), fabsf(o1)));
        }
      }
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
      if (t == 0) smax[row128][cw] = am;
    }
    __syncthreads();
    uint8_t (*so)[64] = reinterpret_cast<uint8_t (*)[64]>(sm.sw);
    const int lc0 = cw * 32 + 2 * t;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const bool v = live && (h ? v1 : v0);
      if (!v) continue;
      const int row128 = r0 + gq + h * 8;
      const float am64 = fmaxf(smax[row128][0], smax[row128][1]);
      const float inv = am64 > 0.f ? __fdividef(448.f, am64) : 0.f;
#pragma unroll
      for (int j = 0; j < NTW; ++j) {
        uint16_t e2;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n"
            : "=h"(e2)
            : "f"(acc[0][j][2 * h] * inv), "f"(acc[0][j][2 * h + 1] * inv));
        *reinterpret_cast<uint16_t*>(&so[row128][lc0 + 8 * j]) = e2;
      }
      if (cw == 0 && t == 0) out_s[(size_t)(first + row128) * NS64 + cg] = am64 * (1.f / 448.f);
    }
    __syncthreads();
    {
      const int out_r = tid >> 2;
      const int oq = tid & 3;
      if (out_r < cnt) {
        reinterpret_cast<uint4*>(out_q + (size_t)(first + out_r) * N + cg * 64)[oq] =
            reinterpret_cast<const uint4*>(so[out_r])[oq];
      }
    }
#endif
  }
  fp8_grid_launch();
}

struct PromptDownQ128Smem {
  uint4 sw[PSTAGES128][4][2][2][32];  // 24,576 B
  uint4 sx[PSTAGES128][128][4];       // 24,576 B
  float sxs[128][9];                  // 4,608 B
};                                    // Total: 53,760 B (dynamic SMEM)
static_assert(sizeof(PromptDownQ128Smem) == 53760, "PromptDownQ128Smem size must match experts.zig");

extern "C" __global__ void __launch_bounds__(16 * 32, 1)
    fn_fp8_prompt_down_w_q_128(const uint8_t* __restrict__ Xq, const float* __restrict__ Xs, int x_stride, int slots,
                               const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                               const int* __restrict__ items, const int* __restrict__ counts,
                               const int* __restrict__ members, const float* __restrict__ wts,
                               float* __restrict__ out, int N, int skip) {
  constexpr int M = 1, RT = 2, CW = 4;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  PromptDownQ128Smem& sm = *reinterpret_cast<PromptDownQ128Smem*>(smem_raw);
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, gq = lane >> 2, t = lane & 3;
  const int cw = warp & 3, rw = warp >> 2;
  const int groups = NB / CW;
  const int units = __ldg(counts) * groups;
  const int SGW = KG / PER_SCALE, SGX = KG / 2, NR = (NB * COLS) / 128, KG2 = KG >> 1;
  // 512 threads = 4(cw) * 2(k2) * 64(j): exact 1 cp16/thread for weights!
  const int sw_c = tid >> 7, sw_k = (tid >> 6) & 1, sw_j = tid & 63;
  const int sw_h = sw_j & 1, sw_l = sw_j >> 1;
  // 512 threads = 128(row_t) * 4(ch): exact 1 cp16/thread for X!
  const int row_t = tid >> 2, x_ch = tid & 3;
  const int sx_swz = x_ch ^ (row_t & 3);
  bool waited = false;
  for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const int it = unit / groups, cg = unit - it * groups;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const int cb = cg * CW + cw;
    const float* sc = scale + ((size_t)e * M * NR + (cb * COLS) / 128) * SGW;
    bool v0[RT], v1[RT];
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      const int r0 = (rw * RT + r) * 16;
      v0[r] = r0 + gq < cnt;
      v1[r] = r0 + gq + 8 < cnt;
    }
    const bool load_x = row_t < ((cnt + 15) & ~15);
    const int p = min(row_t, cnt - 1);
    const uint8_t* xrow = Xq + (size_t)(first + p) * x_stride + x_ch * 16;
    const uint4* base = W + ((size_t)e * NB + cg * CW) * (size_t)KG * (M * BLOCK4);
    auto stageW = [&](int g2) {
      cp16(&sm.sw[g2 % PSTAGES128][sw_c][sw_k][sw_h][sw_l],
           base + ((size_t)sw_c * KG + (2 * g2 + sw_k)) * (M * BLOCK4) + sw_j);
    };
    auto stageX = [&](int g2) {
      if (load_x) cp16(&sm.sx[g2 % PSTAGES128][row_t][sx_swz], xrow + g2 * 64);
    };
    auto stage = [&](int g2) {
      stageX(g2);
      stageW(g2);
    };
    __syncthreads();
    if (!waited) {
#pragma unroll
      for (int g2 = 0; g2 < PSTAGES128 - 1; ++g2) {
        if (g2 < KG2) stageW(g2);
      }
      fp8_grid_wait();
      waited = true;
#pragma unroll
      for (int g2 = 0; g2 < PSTAGES128 - 1; ++g2) {
        if (g2 < KG2) stageX(g2);
        cp_commit();
      }
    } else {
#pragma unroll
      for (int g2 = 0; g2 < PSTAGES128 - 1; ++g2) {
        if (g2 < KG2) stage(g2);
        cp_commit();
      }
    }
    const bool cache_xs = SGX <= 8;
    if (cache_xs) {
      for (int idx = tid; idx < cnt * SGX; idx += 512) {
        const int r_i = idx / SGX, s_i = idx - r_i * SGX;
        sm.sxs[r_i][s_i] = __ldg(Xs + (size_t)(first + r_i) * SGX + s_i);
      }
    }
    float acc[RT][NTW][4];
    float part[RT][NTW][4];
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int j = 0; j < NTW; ++j) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;
    const bool live = rw * RT * 16 < cnt;
    for (int g2 = 0; g2 < KG2; ++g2) {
      cp_wait<PSTAGES128 - 2>();
      __syncthreads();
      if (g2 + PSTAGES128 - 1 < KG2) stage(g2 + PSTAGES128 - 1);
      cp_commit();
      if (!live) continue;
#if __CUDA_ARCH__ >= 890
      const int st_i = g2 % PSTAGES128;
#pragma unroll
      for (int k2 = 0; k2 < 2; ++k2) {
        uint32_t a[RT][4];
#pragma unroll
        for (int r = 0; r < RT; ++r) {
          const int r_ldm = (rw * RT + r) * 16 + (lane & 15);
          ldmatrix4_s(a[r], &sm.sx[st_i][r_ldm][(2 * k2 + (lane >> 4)) ^ (r_ldm & 3)]);
        }
        const uint4 wv0 = sm.sw[st_i][cw][k2][0][lane];
        const uint4 wv1 = sm.sw[st_i][cw][k2][1][lane];
#pragma unroll
        for (int j = 0; j < NTW; ++j) {
          const uint32_t b0 = comp(wv0, j), b1 = comp(wv1, j);
#pragma unroll
          for (int r = 0; r < RT; ++r) {
            if (k2 == 0) mma_fp8_zero(part[r][j], a[r], b0, b1);
            else mma_fp8_acc(part[r][j], a[r], b0, b1);
          }
        }
      }
      const float ws = __ldg(sc + (g2 >> 1));
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        const int r0_idx = (rw * RT + r) * 16 + gq;
        const float xa_v = v0[r] ? (cache_xs ? sm.sxs[r0_idx][g2] : __ldg(Xs + (size_t)(first + r0_idx) * SGX + g2)) : 0.f;
        const float xb_v = v1[r] ? (cache_xs ? sm.sxs[r0_idx + 8][g2] : __ldg(Xs + (size_t)(first + r0_idx + 8) * SGX + g2)) : 0.f;
        const float sa = ws * xa_v;
        const float sb = ws * xb_v;
#pragma unroll
        for (int j = 0; j < NTW; ++j) {
          acc[r][j][0] = fmaf(part[r][j][0], sa, acc[r][j][0]);
          acc[r][j][1] = fmaf(part[r][j][1], sa, acc[r][j][1]);
          acc[r][j][2] = fmaf(part[r][j][2], sb, acc[r][j][2]);
          acc[r][j][3] = fmaf(part[r][j][3], sb, acc[r][j][3]);
        }
      }
#endif
    }
    cp_wait<0>();
    if (live) {
      const int col0 = cb * COLS + 2 * t;
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        const int r0 = (rw * RT + r) * 16;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          if (!(h ? v1[r] : v0[r])) continue;
          const int pr = __ldg(members + first + r0 + gq + h * 8);
          const float w = __ldg(wts + pr);
          const size_t row = (size_t)(pr / slots) * N;
#pragma unroll
          for (int j = 0; j < NTW; ++j) {
            const int col = col0 + 8 * j;
#if __CUDA_ARCH__ >= 900
            asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};"
                         :: "l"(out + row + col), "f"(acc[r][j][2 * h] * w), "f"(acc[r][j][2 * h + 1] * w)
                         : "memory");
#else
            atomicAdd(out + row + col, acc[r][j][2 * h] * w);
            atomicAdd(out + row + col + 1, acc[r][j][2 * h + 1] * w);
#endif
          }
        }
      }
    }
  }
  fp8_grid_launch();
}

// ============================================================================================================
// Prefill BM=192, BK=64 (tile=192, PSTAGES=3) W8A8 MoE Tail-Killer Kernels:
// At M=4352 (~136 tok/expert, std=11.5), tile=128 spills ~76% of experts into a tiny 2nd item (8-20 tok, 87.5% idle warps!).
// tile=192 makes P(cnt > 192) < 1e-5 -> 1.00x items/expert (-43% CTAs & weight passes on BOTH TP4 & GB10!).
// ============================================================================================================
struct PromptUpQ192Smem {
  uint4 sw[PSTAGES128][2][2][2][2][32];  // 24,576 B
  uint4 sx[PSTAGES128][192][4];          // 36,864 B
  float sxs[192][17];                    // 13,056 B
  int sxr[192];                          // 768 B
};                                       // Total: 75,264 B (1 CTA/SM, 24 warps/SM!)
static_assert(sizeof(PromptUpQ192Smem) == 75264, "PromptUpQ192Smem size must match experts.zig");

extern "C" __global__ void __launch_bounds__(12 * 32, 1)
    fn_fp8_prompt_up_q_192(const uint8_t* __restrict__ Xq, const float* __restrict__ Xs, int x_stride, int slots,
                           const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                           const int* __restrict__ items, const int* __restrict__ counts,
                           const int* __restrict__ members, uint8_t* __restrict__ out_q, float* __restrict__ out_s,
                           int N, float limit, int skip) {
  constexpr int M = 2, RT = 2, CW = 2;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  PromptUpQ192Smem& sm = *reinterpret_cast<PromptUpQ192Smem*>(smem_raw);
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, gq = lane >> 2, t = lane & 3;
  const int cw = warp & 1, rw = warp >> 1;
  const int groups = NB / CW;
  // 384 threads: exact 2 cp16/thread for 192*4=768 X uint4s, 1-2 cp16/thread for 512 W uint4s!
  const int SG = KG / PER_SCALE, NR = (NB * COLS) / 128, KG2 = KG >> 1;
  const int NS64 = N / 64;
  const int units = __ldg(counts) * groups;
  bool waited = false;
  for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const int it = unit / groups, cg = unit - it * groups;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const int cb = cg * CW + cw;
    const float* sc = scale + ((size_t)e * M * NR + (cb * COLS) / 128) * SG;
    bool v0[RT], v1[RT];
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      const int r0 = (rw * RT + r) * 16;
      v0[r] = r0 + gq < cnt;
      v1[r] = r0 + gq + 8 < cnt;
    }
    const int cnt_pad = (cnt + 15) & ~15;
    const uint8_t* xrow[2];
    int row_t[2], sx_swz[2];
    bool load_x[2];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int idx = tid + c * 384;
      const int rt = idx >> 2, ch = idx & 3;
      row_t[c] = rt;
      sx_swz[c] = ch ^ (rt & 3);
      load_x[c] = rt < cnt_pad;
      const int p = min(rt, cnt - 1);
      const int pr = load_x[c] ? __ldg(members + first + p) : 0;
      const int xr_t = slots ? pr / slots : pr;
      xrow[c] = Xq + (size_t)xr_t * x_stride + ch * 16;
      if (ch == 0 && rt < cnt) sm.sxr[rt] = xr_t;
    }
    const uint4* base = W + ((size_t)e * NB + cg * CW) * (size_t)KG * (M * BLOCK4);
    auto stageW = [&](int g2) {
      const int st_i = g2 % PSTAGES128;
      for (int idx = tid; idx < 512; idx += 384) {
        const int sw_c = idx >> 8, sw_m = (idx >> 7) & 1, sw_k = (idx >> 6) & 1, sw_j = idx & 63;
        cp16(&sm.sw[st_i][sw_c][sw_m][sw_k][sw_j & 1][sw_j >> 1],
             base + ((size_t)sw_c * KG + (2 * g2 + sw_k)) * (M * BLOCK4) + sw_m * BLOCK4 + sw_j);
      }
    };
    auto stageX = [&](int g2) {
      const int st_i = g2 % PSTAGES128;
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        if (load_x[c]) cp16(&sm.sx[st_i][row_t[c]][sx_swz[c]], xrow[c] + g2 * 64);
      }
    };
    auto stage = [&](int g2) {
      stageX(g2);
      stageW(g2);
    };
    __syncthreads();
    if (!waited) {
#pragma unroll
      for (int g2 = 0; g2 < PSTAGES128 - 1; ++g2) {
        if (g2 < KG2) stageW(g2);
      }
      fp8_grid_wait();
      waited = true;
#pragma unroll
      for (int g2 = 0; g2 < PSTAGES128 - 1; ++g2) {
        if (g2 < KG2) stageX(g2);
        cp_commit();
      }
    } else {
#pragma unroll
      for (int g2 = 0; g2 < PSTAGES128 - 1; ++g2) {
        if (g2 < KG2) stage(g2);
        cp_commit();
      }
    }
    const bool cache_xs = SG <= 16;
    if (cache_xs) {
      for (int idx = tid; idx < cnt * SG; idx += 384) {
        const int r_i = idx / SG, s_i = idx - r_i * SG;
        sm.sxs[r_i][s_i] = __ldg(Xs + (size_t)sm.sxr[r_i] * SG + s_i);
      }
    }
    float acc[M][RT][NTW][4];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int j = 0; j < NTW; ++j) acc[m][r][j][0] = acc[m][r][j][1] = acc[m][r][j][2] = acc[m][r][j][3] = 0.f;
    const bool live = rw * RT * 16 < cnt;
    int r_ldm[RT], ldm_swz0[RT], ldm_swz1[RT];
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      r_ldm[r] = (rw * RT + r) * 16 + (lane & 15);
      ldm_swz0[r] = (0 + (lane >> 4)) ^ (r_ldm[r] & 3);
      ldm_swz1[r] = (2 + (lane >> 4)) ^ (r_ldm[r] & 3);
    }
    for (int g2 = 0; g2 < KG2; ++g2) {
      cp_wait<PSTAGES128 - 2>();
      __syncthreads();
      if (g2 + PSTAGES128 - 1 < KG2) stage(g2 + PSTAGES128 - 1);
      cp_commit();
      if (!live) continue;
#if __CUDA_ARCH__ >= 890
      const int st_i = g2 % PSTAGES128;
      const int sg = g2 >> 1;
      float xsa[RT], xsb[RT];
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        const int ra = (rw * RT + r) * 16 + gq;
        xsa[r] = v0[r] ? (cache_xs ? sm.sxs[ra][sg] : __ldg(Xs + (size_t)sm.sxr[ra] * SG + sg)) : 0.f;
        xsb[r] = v1[r] ? (cache_xs ? sm.sxs[ra + 8][sg] : __ldg(Xs + (size_t)sm.sxr[ra + 8] * SG + sg)) : 0.f;
      }
#pragma unroll
      for (int k2 = 0; k2 < 2; ++k2) {
        uint32_t a[RT][4];
#pragma unroll
        for (int r = 0; r < RT; ++r) {
          ldmatrix4_s(a[r], &sm.sx[st_i][r_ldm[r]][k2 == 0 ? ldm_swz0[r] : ldm_swz1[r]]);
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
          const float ws = __ldg(sc + m * NR * SG + sg);
          const uint4 wv0 = sm.sw[st_i][cw][m][k2][0][lane];
          const uint4 wv1 = sm.sw[st_i][cw][m][k2][1][lane];
#pragma unroll
          for (int j = 0; j < NTW; ++j) {
            const uint32_t b0 = comp(wv0, j), b1 = comp(wv1, j);
#pragma unroll
            for (int r = 0; r < RT; ++r) {
              float pv[4];
              mma_fp8_zero(pv, a[r], b0, b1);
              const float sa = ws * xsa[r], sb = ws * xsb[r];
              acc[m][r][j][0] = fmaf(pv[0], sa, acc[m][r][j][0]);
              acc[m][r][j][1] = fmaf(pv[1], sa, acc[m][r][j][1]);
              acc[m][r][j][2] = fmaf(pv[2], sb, acc[m][r][j][2]);
              acc[m][r][j][3] = fmaf(pv[3], sb, acc[m][r][j][3]);
            }
          }
        }
      }
#endif
    }
    cp_wait<0>();
    __syncthreads();
#if __CUDA_ARCH__ >= 890
    float (*smax)[2] = reinterpret_cast<float (*)[2]>(sm.sx);
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      const int r0 = (rw * RT + r) * 16;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const bool v = live && (h ? v1[r] : v0[r]);
        const int row192 = r0 + gq + h * 8;
        float am = 0.f;
        if (v) {
#pragma unroll
          for (int j = 0; j < NTW; ++j) {
            const float o0 = swiglu(acc[0][r][j][2 * h], acc[1][r][j][2 * h], limit);
            const float o1 = swiglu(acc[0][r][j][2 * h + 1], acc[1][r][j][2 * h + 1], limit);
            acc[0][r][j][2 * h] = o0;
            acc[0][r][j][2 * h + 1] = o1;
            am = fmaxf(am, fmaxf(fabsf(o0), fabsf(o1)));
          }
        }
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        if (t == 0) smax[row192][cw] = am;
      }
    }
    __syncthreads();
    uint8_t (*so)[64] = reinterpret_cast<uint8_t (*)[64]>(sm.sw);
    const int lc0 = cw * 32 + 2 * t;
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      const int r0 = (rw * RT + r) * 16;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const bool v = live && (h ? v1[r] : v0[r]);
        if (!v) continue;
        const int row192 = r0 + gq + h * 8;
        const float am64 = fmaxf(smax[row192][0], smax[row192][1]);
        const float inv = am64 > 0.f ? __fdividef(448.f, am64) : 0.f;
#pragma unroll
        for (int j = 0; j < NTW; ++j) {
          uint16_t e2;
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n"
              : "=h"(e2)
              : "f"(acc[0][r][j][2 * h] * inv), "f"(acc[0][r][j][2 * h + 1] * inv));
          *reinterpret_cast<uint16_t*>(&so[row192][lc0 + 8 * j]) = e2;
        }
        if (cw == 0 && t == 0) out_s[(size_t)(first + row192) * NS64 + cg] = am64 * (1.f / 448.f);
      }
    }
    __syncthreads();
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int idx = tid + c * 384;
      const int out_r = idx >> 2;
      const int oq = idx & 3;
      if (out_r < cnt) {
        reinterpret_cast<uint4*>(out_q + (size_t)(first + out_r) * N + cg * 64)[oq] =
            reinterpret_cast<const uint4*>(so[out_r])[oq];
      }
    }
#endif
  }
  fp8_grid_launch();
}

struct PromptDownQ192Smem {
  uint4 sw[PSTAGES128][4][2][2][32];  // 24,576 B
  uint4 sx[PSTAGES128][192][4];       // 36,864 B
  float sxs[192][9];                  // 6,912 B
};                                    // Total: 68,352 B (1 CTA/SM, 16 warps/SM!)
static_assert(sizeof(PromptDownQ192Smem) == 68352, "PromptDownQ192Smem size must match experts.zig");

extern "C" __global__ void __launch_bounds__(16 * 32, 1)
    fn_fp8_prompt_down_w_q_192(const uint8_t* __restrict__ Xq, const float* __restrict__ Xs, int x_stride, int slots,
                               const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                               const int* __restrict__ items, const int* __restrict__ counts,
                               const int* __restrict__ members, const float* __restrict__ wts,
                               float* __restrict__ out, int N, int skip) {
  constexpr int M = 1, RT = 3, CW = 4;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  PromptDownQ192Smem& sm = *reinterpret_cast<PromptDownQ192Smem*>(smem_raw);
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31, gq = lane >> 2, t = lane & 3;
  const int cw = warp & 3, rw = warp >> 2;
  const int groups = NB / CW;
  const int units = __ldg(counts) * groups;
  const int SGW = KG / PER_SCALE, SGX = KG / 2, NR = (NB * COLS) / 128, KG2 = KG >> 1;
  const int sw_c = tid >> 7, sw_k = (tid >> 6) & 1, sw_j = tid & 63;
  const int sw_h = sw_j & 1, sw_l = sw_j >> 1;
  const int row_t = tid >> 2, x_ch = tid & 3;
  const int sx_swz = x_ch ^ (row_t & 3);
  const int row_t2 = 128 + row_t;
  const int sx_swz2 = x_ch ^ (row_t2 & 3);
  bool waited = false;
  for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const int it = unit / groups, cg = unit - it * groups;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const int cb = cg * CW + cw;
    const float* sc = scale + ((size_t)e * M * NR + (cb * COLS) / 128) * SGW;
    const int cnt_pad = (cnt + 15) & ~15;
    const bool load_x1 = row_t < cnt_pad;
    const bool load_x2 = (tid < 256) && (row_t2 < cnt_pad);
    const uint8_t* xrow1 = Xq + (size_t)(first + min(row_t, cnt - 1)) * x_stride + x_ch * 16;
    const uint8_t* xrow2 = Xq + (size_t)(first + min(row_t2, cnt - 1)) * x_stride + x_ch * 16;
    const uint4* base = W + ((size_t)e * NB + cg * CW) * (size_t)KG * (M * BLOCK4);
    auto stageW = [&](int g2) {
      cp16(&sm.sw[g2 % PSTAGES128][sw_c][sw_k][sw_h][sw_l],
           base + ((size_t)sw_c * KG + (2 * g2 + sw_k)) * (M * BLOCK4) + sw_j);
    };
    auto stageX = [&](int g2) {
      if (load_x1) cp16(&sm.sx[g2 % PSTAGES128][row_t][sx_swz], xrow1 + g2 * 64);
      if (load_x2) cp16(&sm.sx[g2 % PSTAGES128][row_t2][sx_swz2], xrow2 + g2 * 64);
    };
    auto stage = [&](int g2) {
      stageX(g2);
      stageW(g2);
    };
    __syncthreads();
    if (!waited) {
#pragma unroll
      for (int g2 = 0; g2 < PSTAGES128 - 1; ++g2) {
        if (g2 < KG2) stageW(g2);
      }
      fp8_grid_wait();
      waited = true;
#pragma unroll
      for (int g2 = 0; g2 < PSTAGES128 - 1; ++g2) {
        if (g2 < KG2) stageX(g2);
        cp_commit();
      }
    } else {
#pragma unroll
      for (int g2 = 0; g2 < PSTAGES128 - 1; ++g2) {
        if (g2 < KG2) stage(g2);
        cp_commit();
      }
    }
    const bool cache_xs = SGX <= 8;
    if (cache_xs) {
      for (int idx = tid; idx < cnt * SGX; idx += 512) {
        const int r_i = idx / SGX, s_i = idx - r_i * SGX;
        sm.sxs[r_i][s_i] = __ldg(Xs + (size_t)(first + r_i) * SGX + s_i);
      }
    }
    float acc[RT][NTW][4];
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int j = 0; j < NTW; ++j) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;
    const bool live = rw * RT * 16 < cnt;
    for (int g2 = 0; g2 < KG2; ++g2) {
      cp_wait<PSTAGES128 - 2>();
      __syncthreads();
      if (g2 + PSTAGES128 - 1 < KG2) stage(g2 + PSTAGES128 - 1);
      cp_commit();
      if (!live) continue;
#if __CUDA_ARCH__ >= 890
      const int st_i = g2 % PSTAGES128;
      const float ws = __ldg(sc + (g2 >> 1));
      const uint4 w00 = sm.sw[st_i][cw][0][0][lane];
      const uint4 w01 = sm.sw[st_i][cw][0][1][lane];
      const uint4 w10 = sm.sw[st_i][cw][1][0][lane];
      const uint4 w11 = sm.sw[st_i][cw][1][1][lane];
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        const int r0 = (rw * RT + r) * 16;
        const int r_ldm = r0 + (lane & 15);
        uint32_t a0[4], a1[4];
        ldmatrix4_s(a0, &sm.sx[st_i][r_ldm][(0 + (lane >> 4)) ^ (r_ldm & 3)]);
        ldmatrix4_s(a1, &sm.sx[st_i][r_ldm][(2 + (lane >> 4)) ^ (r_ldm & 3)]);
        const int r0_idx = r0 + gq;
        const float xa_v = (r0_idx < cnt) ? (cache_xs ? sm.sxs[r0_idx][g2] : __ldg(Xs + (size_t)(first + r0_idx) * SGX + g2)) : 0.f;
        const float xb_v = (r0_idx + 8 < cnt) ? (cache_xs ? sm.sxs[r0_idx + 8][g2] : __ldg(Xs + (size_t)(first + r0_idx + 8) * SGX + g2)) : 0.f;
        const float sa = ws * xa_v, sb = ws * xb_v;
#pragma unroll
        for (int j = 0; j < NTW; ++j) {
          float pv[4];
          mma_fp8_zero(pv, a0, comp(w00, j), comp(w01, j));
          mma_fp8_acc(pv, a1, comp(w10, j), comp(w11, j));
          acc[r][j][0] = fmaf(pv[0], sa, acc[r][j][0]);
          acc[r][j][1] = fmaf(pv[1], sa, acc[r][j][1]);
          acc[r][j][2] = fmaf(pv[2], sb, acc[r][j][2]);
          acc[r][j][3] = fmaf(pv[3], sb, acc[r][j][3]);
        }
      }
#endif
    }
    cp_wait<0>();
    if (live) {
      const int col0 = cb * COLS + 2 * t;
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        const int r0 = (rw * RT + r) * 16;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          if (r0 + gq + h * 8 >= cnt) continue;
          const int pr = __ldg(members + first + r0 + gq + h * 8);
          const float w = __ldg(wts + pr);
          const size_t row = (size_t)(pr / slots) * N;
#pragma unroll
          for (int j = 0; j < NTW; ++j) {
            const int col = col0 + 8 * j;
#if __CUDA_ARCH__ >= 900
            asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};"
                         :: "l"(out + row + col), "f"(acc[r][j][2 * h] * w), "f"(acc[r][j][2 * h + 1] * w)
                         : "memory");
#else
            atomicAdd(out + row + col, acc[r][j][2 * h] * w);
            atomicAdd(out + row + col + 1, acc[r][j][2 * h + 1] * w);
#endif
          }
        }
      }
    }
  }
  fp8_grid_launch();
}

// ============================================================================================================
// Decode Producer-Packed Per-32 E4M3 SwiGLU (up_q / up_w1_q / sk4_q / sk8_q) -> Native W8A8 QMMA (down_*_q)
// ============================================================================================================
// Zero SMEM, zero __syncthreads(): each warp owns COLS=32 SwiGLU outputs -> 2 XOR shuffles pack 32B E4M3 + 4B FP32 scale
// (-43.75% s.moe_act traffic, eliminates all 80 software fp8pair ALU ops/k32 & ~18 regs/thr in down!).

__device__ __forceinline__ void epilogue_swiglu_q(
    const float (&acc)[2][1][NTW][4], uint8_t* __restrict__ out_q, float* __restrict__ out_s,
    int N, int cb, int t, int idx0, int idx1, bool v0, bool v1, float limit) {
#if __CUDA_ARCH__ >= 890
  const int n_groups = N >> 5;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const bool valid = h ? v1 : v0;
    __nv_bfloat162 ob[NTW];
    float am = 0.f;
    if (valid) {
#pragma unroll
      for (int j = 0; j < NTW; ++j) {
        const float v_a = bf(swiglu(acc[0][0][j][2 * h], acc[1][0][j][2 * h], limit));
        const float v_b = bf(swiglu(acc[0][0][j][2 * h + 1], acc[1][0][j][2 * h + 1], limit));
        ob[j] = __floats2bfloat162_rn(v_a, v_b);
        am = fmaxf(am, fmaxf(fabsf(v_a), fabsf(v_b)));
      }
    }
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    if (valid) {
      const float sc = am * (1.f / 448.f);
      const float inv = am > 0.f ? (448.f / am) : 0.f;
      const int idx = h ? idx1 : idx0;
      uint8_t* row_q = out_q + (size_t)idx * N + (size_t)cb * 32;
#pragma unroll
      for (int j = 0; j < NTW; ++j) {
        const float2 f = __bfloat1622float2(ob[j]);
        uint16_t e2;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e2) : "f"(f.x * inv), "f"(f.y * inv));
        *reinterpret_cast<uint16_t*>(row_q + 8 * j + 2 * t) = e2;
      }
      if (t == 0) out_s[(size_t)idx * n_groups + cb] = sc;
    }
  }
#endif
}

template <int WARPS>
__device__ __forceinline__ void fp8_up_q_body(
    const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
    const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
    const int* __restrict__ counts, const int* __restrict__ members, uint8_t* __restrict__ out_q,
    float* __restrict__ out_s, int N, float limit, int skip) {
  constexpr int M = 2;
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const uint64_t pol = evict_first_policy();
  fp8_grid_wait();
  const int units = __ldg(counts) * NB;
  const int SG = KG / PER_SCALE, NR = (NB * COLS) / 128;
  for (int unit = blockIdx.x * WARPS + (threadIdx.x >> 5); unit < units; unit += gridDim.x * WARPS) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * (M * BLOCK4);
    const float* sc = scale + ((size_t)e * M * NR + (cb * COLS) / 128) * SG;
    for (int r0 = 0; r0 < cnt; r0 += 16) {
      const bool v0 = r0 + gq < cnt, v1 = r0 + gq + 8 < cnt;
      const int pr0 = v0 ? __ldg(members + first + r0 + gq) : 0;
      const int pr1 = v1 ? __ldg(members + first + r0 + gq + 8) : 0;
      const int x0r = slots ? pr0 / slots : pr0, x1r = slots ? pr1 / slots : pr1;
      const __nv_bfloat16* x0 = X + (size_t)x0r * x_stride;
      const __nv_bfloat16* x1 = X + (size_t)x1r * x_stride;
      float acc[M][1][NTW][4];
#pragma unroll
      for (int m = 0; m < M; ++m)
#pragma unroll
        for (int j = 0; j < NTW; ++j) acc[m][0][j][0] = acc[m][0][j][1] = acc[m][0][j][2] = acc[m][0][j][3] = 0.f;
      k_loop<M>(acc, blk, sc, KG, lane, t, x0, x1, v0, v1, NR * SG, pol);
      epilogue_swiglu_q(acc, out_q, out_s, N, cb, t, first + r0 + gq, first + r0 + gq + 8, v0, v1, limit);
    }
  }
  fp8_grid_launch();
}

template <int SK>
__device__ __forceinline__ void fp8_up_w1_sk_q_body(
    const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
    const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
    const int* __restrict__ counts, const int* __restrict__ members, uint8_t* __restrict__ out_q,
    float* __restrict__ out_s, int N, float limit, int skip) {
#if __CUDA_ARCH__ >= 900
  constexpr int M = 2;
  __shared__ float sp[2][M][NTW][4][32];
  int sp_buf = 0;
  auto cluster = cooperative_groups::this_cluster();
  const int z = blockIdx.z;
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const uint64_t pol = evict_first_policy();
  fp8_grid_wait();
  const int units = __ldg(counts) * NB;
  const int SG = KG / PER_SCALE, NR = (NB * COLS) / 128;
  const int per = KG / SK;
  const int g_start = z * per, g_end = g_start + per;
  for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * (M * BLOCK4);
    const float* sc = scale + ((size_t)e * M * NR + (cb * COLS) / 128) * SG;
    for (int r0 = 0; r0 < cnt; r0 += 16) {
      const bool v0 = r0 + gq < cnt, v1 = r0 + gq + 8 < cnt;
      const int pr0 = v0 ? __ldg(members + first + r0 + gq) : 0;
      const int pr1 = v1 ? __ldg(members + first + r0 + gq + 8) : 0;
      const int x0r = slots ? pr0 / slots : pr0, x1r = slots ? pr1 / slots : pr1;
      const __nv_bfloat16* x0 = X + (size_t)x0r * x_stride;
      const __nv_bfloat16* x1 = X + (size_t)x1r * x_stride;
      float acc[M][1][NTW][4];
#pragma unroll
      for (int m = 0; m < M; ++m)
#pragma unroll
        for (int j = 0; j < NTW; ++j) acc[m][0][j][0] = acc[m][0][j][1] = acc[m][0][j][2] = acc[m][0][j][3] = 0.f;
      k_loop_range<M>(acc, blk, sc, g_start, g_end, lane, t, x0, x1, v0, v1, NR * SG, pol);
      const int cur = sp_buf;
      sp_buf ^= 1;
      if (z != 0) {
        if (v0) {
#pragma unroll
          for (int m = 0; m < M; ++m)
#pragma unroll
            for (int j = 0; j < NTW; ++j) {
              sp[cur][m][j][0][lane] = acc[m][0][j][0];
              sp[cur][m][j][1][lane] = acc[m][0][j][1];
            }
        }
        if (v1) {
#pragma unroll
          for (int m = 0; m < M; ++m)
#pragma unroll
            for (int j = 0; j < NTW; ++j) {
              sp[cur][m][j][2][lane] = acc[m][0][j][2];
              sp[cur][m][j][3][lane] = acc[m][0][j][3];
            }
        }
      }
      cluster.sync();
      if (z == 0) {
#pragma unroll
        for (int peer = 1; peer < SK; ++peer) {
          const float* theirs = cluster.map_shared_rank(&sp[cur][0][0][0][0], peer);
          if (v0) {
#pragma unroll
            for (int m = 0; m < M; ++m)
#pragma unroll
              for (int j = 0; j < NTW; ++j) {
                acc[m][0][j][0] += theirs[(((m * NTW + j) * 4 + 0) * 32) + lane];
                acc[m][0][j][1] += theirs[(((m * NTW + j) * 4 + 1) * 32) + lane];
              }
          }
          if (v1) {
#pragma unroll
            for (int m = 0; m < M; ++m)
#pragma unroll
              for (int j = 0; j < NTW; ++j) {
                acc[m][0][j][2] += theirs[(((m * NTW + j) * 4 + 2) * 32) + lane];
                acc[m][0][j][3] += theirs[(((m * NTW + j) * 4 + 3) * 32) + lane];
              }
          }
        }
        epilogue_swiglu_q(acc, out_q, out_s, N, cb, t, first + r0 + gq, first + r0 + gq + 8, v0, v1, limit);
      }
      if (r0 + 16 >= cnt && unit + gridDim.x >= units) cluster.sync();
    }
  }
  fp8_grid_launch();
#endif
}

struct StageQ {
  uint4 w[LANE4];
  uint32_t a[4];
  float xsa, xsb;
};

__device__ __forceinline__ void load_stage_q(
    StageQ& st, const uint4* blk, int g, int lane, int t,
    const uint8_t* xq0, const uint8_t* xq1, const float* xs0, const float* xs1,
    bool v0, bool v1, uint64_t pol) {
  const uint4* b = blk + (size_t)g * BLOCK4 + lane * LANE4;
  st.w[0] = ld_nc_evict(b + 0, pol);
  st.w[1] = ld_nc_evict(b + 1, pol);
  const int k0 = g * 32 + 4 * t;
  st.a[0] = v0 ? __ldg(reinterpret_cast<const uint32_t*>(xq0 + k0)) : 0u;
  st.a[1] = v1 ? __ldg(reinterpret_cast<const uint32_t*>(xq1 + k0)) : 0u;
  st.a[2] = v0 ? __ldg(reinterpret_cast<const uint32_t*>(xq0 + k0 + 16)) : 0u;
  st.a[3] = v1 ? __ldg(reinterpret_cast<const uint32_t*>(xq1 + k0 + 16)) : 0u;
  st.xsa = v0 ? __ldg(xs0 + g) : 0.f;
  st.xsb = v1 ? __ldg(xs1 + g) : 0.f;
}

template <int D = 3>
__device__ __forceinline__ void k_loop_q_range(
    float (&acc)[1][1][NTW][4], const uint4* blk, const float* sc,
    int g_start, int g_end, int lane, int t,
    const uint8_t* xq0, const uint8_t* xq1, const float* xs0, const float* xs1,
    bool v0, bool v1, uint64_t pol) {
#if __CUDA_ARCH__ >= 890
  StageQ st[D];
#pragma unroll
  for (int d = 0; d < D; ++d)
    if (g_start + d < g_end) load_stage_q(st[d], blk, g_start + d, lane, t, xq0, xq1, xs0, xs1, v0, v1, pol);
  for (int g0 = g_start; g0 < g_end; g0 += D) {
#pragma unroll
    for (int d = 0; d < D; ++d) {
      const int g = g0 + d;
      if (g < g_end) {
        const float ws = __ldg(sc + (g / PER_SCALE));
        const float sa = ws * st[d].xsa;
        const float sb = ws * st[d].xsb;
#pragma unroll
        for (int j = 0; j < NTW; ++j) {
          float p[4];
          mma_fp8_zero(p, st[d].a, comp(st[d].w[0], j), comp(st[d].w[1], j));
          acc[0][0][j][0] = fmaf(p[0], sa, acc[0][0][j][0]);
          acc[0][0][j][1] = fmaf(p[1], sa, acc[0][0][j][1]);
          acc[0][0][j][2] = fmaf(p[2], sb, acc[0][0][j][2]);
          acc[0][0][j][3] = fmaf(p[3], sb, acc[0][0][j][3]);
        }
        if (g + D < g_end) load_stage_q(st[d], blk, g + D, lane, t, xq0, xq1, xs0, xs1, v0, v1, pol);
      }
    }
  }
#endif
}

// ============================================================================================================
// Pure W8A8 FP8 Decode Gate+Up (1x128 E4M3 Xq -> QMMA.16832 -> Producer-Packed Per-32 E4M3 SwiGLU):
// Drops part[2][4][4] (-28 regs) + (g,m) ping-pong weight staging (-16 regs) -> <=128 regs (16 warps/SM, +33% occ)!
// ============================================================================================================
__device__ __forceinline__ void load_w_m(uint4 (&w)[LANE4], const uint4* blk, int g, int m, int lane, uint64_t pol) {
  const uint4* b = blk + (size_t)g * (2 * BLOCK4) + (size_t)m * BLOCK4 + lane * LANE4;
  w[0] = ld_nc_evict(b + 0, pol);
  w[1] = ld_nc_evict(b + 1, pol);
}

__device__ __forceinline__ void load_a_q(uint32_t (&a)[4], int g, int t, const uint8_t* xq0, const uint8_t* xq1, bool v0, bool v1) {
  const int k0 = g * 32 + 4 * t;
  a[0] = v0 ? __ldg(reinterpret_cast<const uint32_t*>(xq0 + k0)) : 0u;
  a[1] = v1 ? __ldg(reinterpret_cast<const uint32_t*>(xq1 + k0)) : 0u;
  a[2] = v0 ? __ldg(reinterpret_cast<const uint32_t*>(xq0 + k0 + 16)) : 0u;
  a[3] = v1 ? __ldg(reinterpret_cast<const uint32_t*>(xq1 + k0 + 16)) : 0u;
}

__device__ __forceinline__ void k_loop_qq_m2_range(
    float (&acc)[2][1][NTW][4], const uint4* blk, const float* sc,
    int g_start, int g_end, int lane, int t,
    const uint8_t* xq0, const uint8_t* xq1, const float* Xs, int x0r, int x1r, int SG,
    bool v0, bool v1, int sstride, uint64_t pol) {
#if __CUDA_ARCH__ >= 890
  if (g_start >= g_end) return;
  uint4 w0[LANE4], w1[LANE4];
  load_w_m(w0, blk, g_start, 0, lane, pol);
  load_w_m(w1, blk, g_start, 1, lane, pol);
  for (int g0 = g_start; g0 < g_end; g0 += PER_SCALE) {
    const int sg = g0 >> 2;
    const float xsa = v0 ? __ldg(Xs + (size_t)x0r * SG + sg) : 0.f;
    const float xsb = v1 ? __ldg(Xs + (size_t)x1r * SG + sg) : 0.f;
    const float ws0 = __ldg(sc + sg);
    const float ws1 = __ldg(sc + sstride + sg);
    const float sa0 = ws0 * xsa, sb0 = ws0 * xsb;
    const float sa1 = ws1 * xsa, sb1 = ws1 * xsb;
#pragma unroll 1
    for (int k = 0; k < PER_SCALE; ++k) {
      const int g = g0 + k;
      uint32_t a0[4];
      load_a_q(a0, g, t, xq0, xq1, v0, v1);
#pragma unroll
      for (int j = 0; j < NTW; ++j) {
        float p[4];
        mma_fp8_zero(p, a0, comp(w0[0], j), comp(w0[1], j));
        acc[0][0][j][0] = fmaf(p[0], sa0, acc[0][0][j][0]);
        acc[0][0][j][1] = fmaf(p[1], sa0, acc[0][0][j][1]);
        acc[0][0][j][2] = fmaf(p[2], sb0, acc[0][0][j][2]);
        acc[0][0][j][3] = fmaf(p[3], sb0, acc[0][0][j][3]);
      }
      if (g + 1 < g_end) load_w_m(w0, blk, g + 1, 0, lane, pol);
#pragma unroll
      for (int j = 0; j < NTW; ++j) {
        float p[4];
        mma_fp8_zero(p, a0, comp(w1[0], j), comp(w1[1], j));
        acc[1][0][j][0] = fmaf(p[0], sa1, acc[1][0][j][0]);
        acc[1][0][j][1] = fmaf(p[1], sa1, acc[1][0][j][1]);
        acc[1][0][j][2] = fmaf(p[2], sb1, acc[1][0][j][2]);
        acc[1][0][j][3] = fmaf(p[3], sb1, acc[1][0][j][3]);
      }
      if (g + 1 < g_end) load_w_m(w1, blk, g + 1, 1, lane, pol);
    }
  }
#endif
}

template <int WARPS>
__device__ __forceinline__ void fp8_up_qq_body(
    const uint8_t* __restrict__ Xq, const float* __restrict__ Xs, int x_stride, int slots,
    const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
    const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
    uint8_t* __restrict__ out_q, float* __restrict__ out_s, int N, float limit, int skip) {
  constexpr int M = 2;
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const uint64_t pol = evict_first_policy();
  fp8_grid_wait();
  const int units = __ldg(counts) * NB;
  const int SG = KG / PER_SCALE, NR = (NB * COLS) / 128;
  for (int unit = blockIdx.x * WARPS + (threadIdx.x >> 5); unit < units; unit += gridDim.x * WARPS) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * (M * BLOCK4);
    const float* sc = scale + ((size_t)e * M * NR + (cb * COLS) / 128) * SG;
    for (int r0 = 0; r0 < cnt; r0 += 16) {
      const bool v0 = r0 + gq < cnt, v1 = r0 + gq + 8 < cnt;
      const int pr0 = v0 ? __ldg(members + first + r0 + gq) : 0;
      const int pr1 = v1 ? __ldg(members + first + r0 + gq + 8) : 0;
      const int x0r = slots ? pr0 / slots : pr0, x1r = slots ? pr1 / slots : pr1;
      const uint8_t* xq0 = Xq + (size_t)x0r * x_stride;
      const uint8_t* xq1 = Xq + (size_t)x1r * x_stride;
      float acc[M][1][NTW][4];
#pragma unroll
      for (int m = 0; m < M; ++m)
#pragma unroll
        for (int j = 0; j < NTW; ++j) acc[m][0][j][0] = acc[m][0][j][1] = acc[m][0][j][2] = acc[m][0][j][3] = 0.f;
      k_loop_qq_m2_range(acc, blk, sc, 0, KG, lane, t, xq0, xq1, Xs, x0r, x1r, SG, v0, v1, NR * SG, pol);
      epilogue_swiglu_q(acc, out_q, out_s, N, cb, t, first + r0 + gq, first + r0 + gq + 8, v0, v1, limit);
    }
  }
  fp8_grid_launch();
}

// Intra-CTA SK=2 (block=64, 2 warps/CTA, 4 KiB SMEM, 0 cluster/DSMEM): <=128 regs (8 CTAs/SM = 16 w/SM) + v0/v1 guarded SMEM!
extern "C" __global__ void __launch_bounds__(64, 8)
    fn_fp8_up_w2_sk2_qq(const uint8_t* __restrict__ Xq, const float* __restrict__ Xs, int x_stride, int slots,
                        const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
                        uint8_t* __restrict__ out_q, float* __restrict__ out_s, int N, float limit, int skip) {
#if __CUDA_ARCH__ >= 890
  constexpr int M = 2;
  __shared__ float sp[M][NTW][4][32];  // 4,096 B -> 8 CTAs/SM = 16 warps/SM!
  const int w_id = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const uint64_t pol = evict_first_policy();
  fp8_grid_wait();
  const int units = __ldg(counts) * NB;
  const int SG = KG / PER_SCALE, NR = (NB * COLS) / 128;
  const int half = KG >> 1;
  const int g_start = w_id * half, g_end = g_start + half;
  for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * (M * BLOCK4);
    const float* sc = scale + ((size_t)e * M * NR + (cb * COLS) / 128) * SG;
    for (int r0 = 0; r0 < cnt; r0 += 16) {
      const bool v0 = r0 + gq < cnt, v1 = r0 + gq + 8 < cnt;
      const int pr0 = v0 ? __ldg(members + first + r0 + gq) : 0;
      const int pr1 = v1 ? __ldg(members + first + r0 + gq + 8) : 0;
      const int x0r = slots ? pr0 / slots : pr0, x1r = slots ? pr1 / slots : pr1;
      const uint8_t* xq0 = Xq + (size_t)x0r * x_stride;
      const uint8_t* xq1 = Xq + (size_t)x1r * x_stride;
      float acc[M][1][NTW][4];
#pragma unroll
      for (int m = 0; m < M; ++m)
#pragma unroll
        for (int j = 0; j < NTW; ++j) acc[m][0][j][0] = acc[m][0][j][1] = acc[m][0][j][2] = acc[m][0][j][3] = 0.f;
      k_loop_qq_m2_range(acc, blk, sc, g_start, g_end, lane, t, xq0, xq1, Xs, x0r, x1r, SG, v0, v1, NR * SG, pol);
      if (w_id == 1) {
        if (v0) {
#pragma unroll
          for (int m = 0; m < M; ++m)
#pragma unroll
            for (int j = 0; j < NTW; ++j) {
              sp[m][j][0][lane] = acc[m][0][j][0];
              sp[m][j][1][lane] = acc[m][0][j][1];
            }
        }
        if (v1) {
#pragma unroll
          for (int m = 0; m < M; ++m)
#pragma unroll
            for (int j = 0; j < NTW; ++j) {
              sp[m][j][2][lane] = acc[m][0][j][2];
              sp[m][j][3][lane] = acc[m][0][j][3];
            }
        }
      }
      __syncthreads();
      if (w_id == 0) {
        if (v0) {
#pragma unroll
          for (int m = 0; m < M; ++m)
#pragma unroll
            for (int j = 0; j < NTW; ++j) {
              acc[m][0][j][0] += sp[m][j][0][lane];
              acc[m][0][j][1] += sp[m][j][1][lane];
            }
        }
        if (v1) {
#pragma unroll
          for (int m = 0; m < M; ++m)
#pragma unroll
            for (int j = 0; j < NTW; ++j) {
              acc[m][0][j][2] += sp[m][j][2][lane];
              acc[m][0][j][3] += sp[m][j][3][lane];
            }
        }
        epilogue_swiglu_q(acc, out_q, out_s, N, cb, t, first + r0 + gq, first + r0 + gq + 8, v0, v1, limit);
      }
      if (r0 + 16 < cnt || unit + gridDim.x < units) __syncthreads();
    }
  }
  fp8_grid_launch();
#endif
}

// Intra-CTA SK=4 (block=128, 4 warps/CTA, 12 KiB local SMEM, 0 cluster/DSMEM): doubles CONC_4 M=36 warps/SM 7.4 -> 14.9!
extern "C" __global__ void __launch_bounds__(128, 4)
    fn_fp8_up_w4_sk4_qq(const uint8_t* __restrict__ Xq, const float* __restrict__ Xs, int x_stride, int slots,
                        const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
                        uint8_t* __restrict__ out_q, float* __restrict__ out_s, int N, float limit, int skip) {
#if __CUDA_ARCH__ >= 890
  constexpr int M = 2;
  __shared__ float sp[3][M][NTW][4][32];  // 12,288 B -> 4 CTAs/SM = 48 KiB <= 100 KiB (16 warps/SM)!
  const int w_id = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const uint64_t pol = evict_first_policy();
  fp8_grid_wait();
  const int units = __ldg(counts) * NB;
  const int SG = KG / PER_SCALE, NR = (NB * COLS) / 128;
  const int qtr = KG >> 2;
  const int g_start = w_id * qtr, g_end = g_start + qtr;
  for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * (M * BLOCK4);
    const float* sc = scale + ((size_t)e * M * NR + (cb * COLS) / 128) * SG;
    for (int r0 = 0; r0 < cnt; r0 += 16) {
      const bool v0 = r0 + gq < cnt, v1 = r0 + gq + 8 < cnt;
      const int pr0 = v0 ? __ldg(members + first + r0 + gq) : 0;
      const int pr1 = v1 ? __ldg(members + first + r0 + gq + 8) : 0;
      const int x0r = slots ? pr0 / slots : pr0, x1r = slots ? pr1 / slots : pr1;
      const uint8_t* xq0 = Xq + (size_t)x0r * x_stride;
      const uint8_t* xq1 = Xq + (size_t)x1r * x_stride;
      float acc[M][1][NTW][4];
#pragma unroll
      for (int m = 0; m < M; ++m)
#pragma unroll
        for (int j = 0; j < NTW; ++j) acc[m][0][j][0] = acc[m][0][j][1] = acc[m][0][j][2] = acc[m][0][j][3] = 0.f;
      k_loop_qq_m2_range(acc, blk, sc, g_start, g_end, lane, t, xq0, xq1, Xs, x0r, x1r, SG, v0, v1, NR * SG, pol);
      if (w_id != 0) {
        const int p = w_id - 1;
        if (v0) {
#pragma unroll
          for (int m = 0; m < M; ++m)
#pragma unroll
            for (int j = 0; j < NTW; ++j) {
              sp[p][m][j][0][lane] = acc[m][0][j][0];
              sp[p][m][j][1][lane] = acc[m][0][j][1];
            }
        }
        if (v1) {
#pragma unroll
          for (int m = 0; m < M; ++m)
#pragma unroll
            for (int j = 0; j < NTW; ++j) {
              sp[p][m][j][2][lane] = acc[m][0][j][2];
              sp[p][m][j][3][lane] = acc[m][0][j][3];
            }
        }
      }
      __syncthreads();
      if (w_id == 0) {
#pragma unroll
        for (int p = 0; p < 3; ++p) {
          if (v0) {
#pragma unroll
            for (int m = 0; m < M; ++m)
#pragma unroll
              for (int j = 0; j < NTW; ++j) {
                acc[m][0][j][0] += sp[p][m][j][0][lane];
                acc[m][0][j][1] += sp[p][m][j][1][lane];
              }
          }
          if (v1) {
#pragma unroll
            for (int m = 0; m < M; ++m)
#pragma unroll
              for (int j = 0; j < NTW; ++j) {
                acc[m][0][j][2] += sp[p][m][j][2][lane];
                acc[m][0][j][3] += sp[p][m][j][3][lane];
              }
          }
        }
        epilogue_swiglu_q(acc, out_q, out_s, N, cb, t, first + r0 + gq, first + r0 + gq + 8, v0, v1, limit);
      }
      if (r0 + 16 < cnt || unit + gridDim.x < units) __syncthreads();
    }
  }
  fp8_grid_launch();
#endif
}

template <int SK>
__device__ __forceinline__ void fp8_up_w1_sk_qq_body(
    const uint8_t* __restrict__ Xq, const float* __restrict__ Xs, int x_stride, int slots,
    const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
    const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
    uint8_t* __restrict__ out_q, float* __restrict__ out_s, int N, float limit, int skip) {
#if __CUDA_ARCH__ >= 900
  constexpr int M = 2;
  __shared__ float sp[2][M][NTW][4][32];
  int sp_buf = 0;
  auto cluster = cooperative_groups::this_cluster();
  const int z = blockIdx.z;
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const uint64_t pol = evict_first_policy();
  fp8_grid_wait();
  const int units = __ldg(counts) * NB;
  const int SG = KG / PER_SCALE, NR = (NB * COLS) / 128;
  const int per = KG / SK;
  const int g_start = z * per, g_end = g_start + per;
  for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * (M * BLOCK4);
    const float* sc = scale + ((size_t)e * M * NR + (cb * COLS) / 128) * SG;
    for (int r0 = 0; r0 < cnt; r0 += 16) {
      const bool v0 = r0 + gq < cnt, v1 = r0 + gq + 8 < cnt;
      const int pr0 = v0 ? __ldg(members + first + r0 + gq) : 0;
      const int pr1 = v1 ? __ldg(members + first + r0 + gq + 8) : 0;
      const int x0r = slots ? pr0 / slots : pr0, x1r = slots ? pr1 / slots : pr1;
      const uint8_t* xq0 = Xq + (size_t)x0r * x_stride;
      const uint8_t* xq1 = Xq + (size_t)x1r * x_stride;
      float acc[M][1][NTW][4];
#pragma unroll
      for (int m = 0; m < M; ++m)
#pragma unroll
        for (int j = 0; j < NTW; ++j) acc[m][0][j][0] = acc[m][0][j][1] = acc[m][0][j][2] = acc[m][0][j][3] = 0.f;
      k_loop_qq_m2_range(acc, blk, sc, g_start, g_end, lane, t, xq0, xq1, Xs, x0r, x1r, SG, v0, v1, NR * SG, pol);
      const int cur = sp_buf;
      sp_buf ^= 1;
      if (z != 0) {
        if (v0) {
#pragma unroll
          for (int m = 0; m < M; ++m)
#pragma unroll
            for (int j = 0; j < NTW; ++j) {
              sp[cur][m][j][0][lane] = acc[m][0][j][0];
              sp[cur][m][j][1][lane] = acc[m][0][j][1];
            }
        }
        if (v1) {
#pragma unroll
          for (int m = 0; m < M; ++m)
#pragma unroll
            for (int j = 0; j < NTW; ++j) {
              sp[cur][m][j][2][lane] = acc[m][0][j][2];
              sp[cur][m][j][3][lane] = acc[m][0][j][3];
            }
        }
      }
      cluster.sync();
      if (z == 0) {
#pragma unroll
        for (int peer = 1; peer < SK; ++peer) {
          const float* theirs = cluster.map_shared_rank(&sp[cur][0][0][0][0], peer);
          if (v0) {
#pragma unroll
            for (int m = 0; m < M; ++m)
#pragma unroll
              for (int j = 0; j < NTW; ++j) {
                acc[m][0][j][0] += theirs[(((m * NTW + j) * 4 + 0) * 32) + lane];
                acc[m][0][j][1] += theirs[(((m * NTW + j) * 4 + 1) * 32) + lane];
              }
          }
          if (v1) {
#pragma unroll
            for (int m = 0; m < M; ++m)
#pragma unroll
              for (int j = 0; j < NTW; ++j) {
                acc[m][0][j][2] += theirs[(((m * NTW + j) * 4 + 2) * 32) + lane];
                acc[m][0][j][3] += theirs[(((m * NTW + j) * 4 + 3) * 32) + lane];
              }
          }
        }
        epilogue_swiglu_q(acc, out_q, out_s, N, cb, t, first + r0 + gq, first + r0 + gq + 8, v0, v1, limit);
      }
      if (r0 + 16 >= cnt && unit + gridDim.x >= units) cluster.sync();
    }
  }
  fp8_grid_launch();
#endif
}

extern "C" __global__ void __launch_bounds__(128, 4)
    fn_fp8_up_qq(const uint8_t* __restrict__ Xq, const float* __restrict__ Xs, int x_stride, int slots,
                 const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                 const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
                 uint8_t* __restrict__ out_q, float* __restrict__ out_s, int N, float limit, int skip) {
  fp8_up_qq_body<4>(Xq, Xs, x_stride, slots, W, scale, KG, NB, items, counts, members, out_q, out_s, N, limit, skip);
}

extern "C" __global__ void __launch_bounds__(32, 16)
    fn_fp8_up_w1_qq(const uint8_t* __restrict__ Xq, const float* __restrict__ Xs, int x_stride, int slots,
                    const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                    const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
                    uint8_t* __restrict__ out_q, float* __restrict__ out_s, int N, float limit, int skip) {
  fp8_up_qq_body<1>(Xq, Xs, x_stride, slots, W, scale, KG, NB, items, counts, members, out_q, out_s, N, limit, skip);
}

extern "C" __global__ void __launch_bounds__(32, 16)
    fn_fp8_up_w1_sk4_qq(const uint8_t* __restrict__ Xq, const float* __restrict__ Xs, int x_stride, int slots,
                        const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
                        uint8_t* __restrict__ out_q, float* __restrict__ out_s, int N, float limit, int skip) {
  fp8_up_w1_sk_qq_body<4>(Xq, Xs, x_stride, slots, W, scale, KG, NB, items, counts, members, out_q, out_s, N, limit, skip);
}

extern "C" __global__ void __launch_bounds__(32, 16)
    fn_fp8_up_w1_sk8_qq(const uint8_t* __restrict__ Xq, const float* __restrict__ Xs, int x_stride, int slots,
                        const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
                        uint8_t* __restrict__ out_q, float* __restrict__ out_s, int N, float limit, int skip) {
  fp8_up_w1_sk_qq_body<8>(Xq, Xs, x_stride, slots, W, scale, KG, NB, items, counts, members, out_q, out_s, N, limit, skip);
}

extern "C" __global__ void __launch_bounds__(128)
    fn_fp8_up_q(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
                const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                const int* __restrict__ counts, const int* __restrict__ members, uint8_t* __restrict__ out_q,
                float* __restrict__ out_s, int N, float limit, int skip) {
  fp8_up_q_body<4>(X, x_stride, slots, W, scale, KG, NB, items, counts, members, out_q, out_s, N, limit, skip);
}

extern "C" __global__ void __launch_bounds__(32)
    fn_fp8_up_w1_q(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
                   const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                   const int* __restrict__ counts, const int* __restrict__ members, uint8_t* __restrict__ out_q,
                   float* __restrict__ out_s, int N, float limit, int skip) {
  fp8_up_q_body<1>(X, x_stride, slots, W, scale, KG, NB, items, counts, members, out_q, out_s, N, limit, skip);
}

extern "C" __global__ void __launch_bounds__(32)
    fn_fp8_up_w1_sk4_q(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
                       const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                       const int* __restrict__ counts, const int* __restrict__ members, uint8_t* __restrict__ out_q,
                       float* __restrict__ out_s, int N, float limit, int skip) {
  fp8_up_w1_sk_q_body<4>(X, x_stride, slots, W, scale, KG, NB, items, counts, members, out_q, out_s, N, limit, skip);
}

extern "C" __global__ void __launch_bounds__(32)
    fn_fp8_up_w1_sk8_q(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
                       const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                       const int* __restrict__ counts, const int* __restrict__ members, uint8_t* __restrict__ out_q,
                       float* __restrict__ out_s, int N, float limit, int skip) {
  fp8_up_w1_sk_q_body<8>(X, x_stride, slots, W, scale, KG, NB, items, counts, members, out_q, out_s, N, limit, skip);
}

// W8A8 decode down_f32 (GB10 world==1 decode): 0 fp8pair ALU, 2x FP8 QMMA TC, ~18 fewer regs/thr!
extern "C" __global__ void __launch_bounds__(128)
    fn_fp8_down_f32_q(const uint8_t* __restrict__ Xq, const float* __restrict__ Xs, int x_stride,
                      const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                      const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
                      float* __restrict__ out, int N, int skip) {
  constexpr int WARPS = 4;
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const uint64_t pol = evict_first_policy();
  fp8_grid_wait();
  const int units = __ldg(counts) * NB;
  const int SG = KG / PER_SCALE, NR = (NB * COLS) / 128;
  for (int unit = blockIdx.x * WARPS + (threadIdx.x >> 5); unit < units; unit += gridDim.x * WARPS) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * BLOCK4;
    const float* sc = scale + ((size_t)e * NR + (cb * COLS) / 128) * SG;
    for (int r0 = 0; r0 < cnt; r0 += 16) {
      const bool v0 = r0 + gq < cnt, v1 = r0 + gq + 8 < cnt;
      const int idx0 = first + r0 + gq;
      const int idx1 = idx0 + 8;
      const uint8_t* xq0 = Xq + (size_t)idx0 * x_stride;
      const uint8_t* xq1 = Xq + (size_t)idx1 * x_stride;
      const float* xs0 = Xs + (size_t)idx0 * KG;
      const float* xs1 = Xs + (size_t)idx1 * KG;
      float acc[1][1][NTW][4];
#pragma unroll
      for (int j = 0; j < NTW; ++j) acc[0][0][j][0] = acc[0][0][j][1] = acc[0][0][j][2] = acc[0][0][j][3] = 0.f;
      k_loop_q_range(acc, blk, sc, 0, KG, lane, t, xq0, xq1, xs0, xs1, v0, v1, pol);
      const int pr0 = v0 ? __ldg(members + idx0) : 0;
      const int pr1 = v1 ? __ldg(members + idx1) : 0;
      epilogue<0, 1, 1>(acc, 0, out, N, cb * COLS + 2 * t, pr0, pr1, v0, v1, 0.f);
    }
  }
}

template <int WARPS, int SK>
__device__ __forceinline__ void fp8_down_w_q_body(
    const uint8_t* __restrict__ Xq, const float* __restrict__ Xs, int x_stride, int slots,
    const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
    const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
    const float* __restrict__ wts, float* __restrict__ out, int N, int skip) {
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const uint64_t pol = evict_first_policy();
  fp8_grid_wait();
  const int units = __ldg(counts) * NB;
  const int SG = KG / PER_SCALE, NR = (NB * COLS) / 128;
  const int per = KG / SK;
  const int g_start = (SK > 1 ? blockIdx.z * per : 0);
  const int g_end = (SK > 1 ? g_start + per : KG);
  for (int unit = blockIdx.x * WARPS + (threadIdx.x >> 5); unit < units; unit += gridDim.x * WARPS) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * BLOCK4;
    const float* sc = scale + ((size_t)e * NR + (cb * COLS) / 128) * SG;
    const int col0 = cb * COLS + 2 * t;
    for (int r0 = 0; r0 < cnt; r0 += 16) {
      const bool v0 = r0 + gq < cnt, v1 = r0 + gq + 8 < cnt;
      const int idx0 = first + r0 + gq;
      const int idx1 = idx0 + 8;
      const uint8_t* xq0 = Xq + (size_t)idx0 * x_stride;
      const uint8_t* xq1 = Xq + (size_t)idx1 * x_stride;
      const float* xs0 = Xs + (size_t)idx0 * KG;
      const float* xs1 = Xs + (size_t)idx1 * KG;
      float acc[1][1][NTW][4];
#pragma unroll
      for (int j = 0; j < NTW; ++j) acc[0][0][j][0] = acc[0][0][j][1] = acc[0][0][j][2] = acc[0][0][j][3] = 0.f;
      k_loop_q_range<(SK > 1 ? 2 : 3)>(acc, blk, sc, g_start, g_end, lane, t, xq0, xq1, xs0, xs1, v0, v1, pol);
      if (v0) {
        const int pr0 = __ldg(members + idx0);
        const float w = __ldg(wts + pr0);
        const size_t row = (size_t)(pr0 / slots) * N;
#pragma unroll
        for (int j = 0; j < NTW; ++j) {
#if __CUDA_ARCH__ >= 900
          asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};"
                       :: "l"(out + row + col0 + 8 * j), "f"(acc[0][0][j][0] * w), "f"(acc[0][0][j][1] * w)
                       : "memory");
#else
          atomicAdd(out + row + col0 + 8 * j, acc[0][0][j][0] * w);
          atomicAdd(out + row + col0 + 8 * j + 1, acc[0][0][j][1] * w);
#endif
        }
      }
      if (v1) {
        const int pr1 = __ldg(members + idx1);
        const float w = __ldg(wts + pr1);
        const size_t row = (size_t)(pr1 / slots) * N;
#pragma unroll
        for (int j = 0; j < NTW; ++j) {
#if __CUDA_ARCH__ >= 900
          asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};"
                       :: "l"(out + row + col0 + 8 * j), "f"(acc[0][0][j][2] * w), "f"(acc[0][0][j][3] * w)
                       : "memory");
#else
          atomicAdd(out + row + col0 + 8 * j, acc[0][0][j][2] * w);
          atomicAdd(out + row + col0 + 8 * j + 1, acc[0][0][j][3] * w);
#endif
        }
      }
    }
  }
  fp8_grid_launch();
}

extern "C" __global__ void __launch_bounds__(128, 4)
    fn_fp8_down_w_q(const uint8_t* __restrict__ Xq, const float* __restrict__ Xs, int x_stride, int slots,
                    const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                    const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
                    const float* __restrict__ wts, float* __restrict__ out, int N, int skip) {
  fp8_down_w_q_body<4, 1>(Xq, Xs, x_stride, slots, W, scale, KG, NB, items, counts, members, wts, out, N, skip);
}

extern "C" __global__ void __launch_bounds__(32, 16)
    fn_fp8_down_w_w1_q(const uint8_t* __restrict__ Xq, const float* __restrict__ Xs, int x_stride, int slots,
                       const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                       const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
                       const float* __restrict__ wts, float* __restrict__ out, int N, int skip) {
  fp8_down_w_q_body<1, 1>(Xq, Xs, x_stride, slots, W, scale, KG, NB, items, counts, members, wts, out, N, skip);
}

extern "C" __global__ void __launch_bounds__(32, 16)
    fn_fp8_down_w_w1_sk2_q(const uint8_t* __restrict__ Xq, const float* __restrict__ Xs, int x_stride, int slots,
                           const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                           const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
                           const float* __restrict__ wts, float* __restrict__ out, int N, int skip) {
  fp8_down_w_q_body<1, 2>(Xq, Xs, x_stride, slots, W, scale, KG, NB, items, counts, members, wts, out, N, skip);
}

extern "C" __global__ void __launch_bounds__(32, 16)
    fn_fp8_down_w_w1_sk4_q(const uint8_t* __restrict__ Xq, const float* __restrict__ Xs, int x_stride, int slots,
                           const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                           const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
                           const float* __restrict__ wts, float* __restrict__ out, int N, int skip) {
  fp8_down_w_q_body<1, 4>(Xq, Xs, x_stride, slots, W, scale, KG, NB, items, counts, members, wts, out, N, skip);
}
}

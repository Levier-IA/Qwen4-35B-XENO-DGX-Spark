// Flash Next's MTP drafts (cuda_mtp.zig): a score row's best value, its first id and the row's log-sum-exp,
// plus single-pass online-softmax fn_row_best_1pass and coalesced uint4 parallel-scan fn_row_topk.

#include <cuda_bf16.h>
#include <math_constants.h>
#include <stdint.h>

namespace fn_mtp {

static __device__ __forceinline__ void better(float& v, int& i, float ov, int oi) {
    if (ov > v || (ov == v && oi < i)) {
        v = ov;
        i = oi;
    }
}

// A bf16 value's order as an unsigned key (larger value, larger key); -0 as +0, so equal values tie as drawRow's do.
static __device__ __forceinline__ unsigned int order_key(unsigned short u) {
    if (u == 0x8000u) u = 0;
    return (u & 0x8000u) ? (~u & 0xFFFFu) : (u | 0x8000u);
}

static __device__ __forceinline__ void hist_add_warp(unsigned int* hist, unsigned int bin) {
    const unsigned int mask = __match_any_sync(__activemask(), bin);
    const int leader = __ffs(mask) - 1;
    if ((threadIdx.x & 31) == leader) atomicAdd(&hist[bin], __popc(mask));
}

// 1024-thread parallel exclusive prefix scan via 2-level warp scan (~15 cycles vs 1024-iter serial loop).
static __device__ __forceinline__ unsigned int block_exclusive_scan_1024(
    unsigned int val, unsigned int* warp_totals, unsigned int& out_total) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    unsigned int x = val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const unsigned int n = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) x += n;
    }
    if (lane == 31) warp_totals[warp] = x;
    __syncthreads();
    if (warp == 0) {
        unsigned int w = warp_totals[lane];
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const unsigned int n = __shfl_up_sync(0xffffffffu, w, off);
            if (lane >= off) w += n;
        }
        warp_totals[lane] = w;
    }
    __syncthreads();
    out_total = warp_totals[31];
    const unsigned int warp_base = (warp > 0) ? warp_totals[warp - 1] : 0u;
    return warp_base + x - val;
}

static __device__ __forceinline__ void mtp_grid_wait() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

}  // namespace fn_mtp

// Single-pass vectorized zero-expf row argmax (PDL): out [rows, 4] fp32 = { max_v, bad?NAN:0, best_i, 0 }.
// Bit-identical to fn_row_best for greedy pickBest (lowest-column tie-break, NaN/+Inf flag across all columns).
extern "C" __global__ void __launch_bounds__(1024) fn_row_argmax(
    const __nv_bfloat16* __restrict__ L, int V, long long ld, float* __restrict__ out) {
    using namespace fn_mtp;
    const int r = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    mtp_grid_wait();
    const uint16_t* row = reinterpret_cast<const uint16_t*>(L + static_cast<long long>(r) * ld);
    float v = -CUDART_INF_F;
    int at = 0x7fffffff;
    int bad = 0;
    const int nvec = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u) ? (V >> 3) : 0;
    const uint4* row4 = reinterpret_cast<const uint4*>(row);
    for (int vi = t; vi < nvec; vi += 1024) {
        const uint4 w = row4[vi];
        const uint16_t* p = reinterpret_cast<const uint16_t*>(&w);
        const int base = vi << 3;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint16_t u = p[k];
            bad |= ((u & 0x7fffu) > 0x7f80u) | (u == 0x7f80u);
            const float x = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&u));
            if (x > v) {
                v = x;
                at = base + k;
            }
        }
    }
    for (int i = (nvec << 3) + t; i < V; i += 1024) {
        const uint16_t u = row[i];
        bad |= ((u & 0x7fffu) > 0x7f80u) | (u == 0x7f80u);
        const float x = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&u));
        if (x > v) {
            v = x;
            at = i;
        }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) better(v, at, __shfl_xor_sync(0xffffffffu, v, o), __shfl_xor_sync(0xffffffffu, at, o));
    __shared__ float sv[32];
    __shared__ int si[32];
    if (lane == 0) {
        sv[warp] = v;
        si[warp] = at;
    }
    const int row_bad = __syncthreads_or(bad);
    if (warp == 0) {
        v = sv[lane];
        at = si[lane];
#pragma unroll
        for (int o = 16; o; o >>= 1) better(v, at, __shfl_xor_sync(0xffffffffu, v, o), __shfl_xor_sync(0xffffffffu, at, o));
        if (lane == 0) {
            out[r * 4 + 0] = v;
            out[r * 4 + 1] = row_bad ? CUDART_NAN_F : 0.0f;
            out[r * 4 + 2] = __int_as_float(at);
            out[r * 4 + 3] = 0.0f;
        }
    }
}

// Multi-CTA split zero-expf row argmax (grid=(rows, splits), block=32, PDL): saturates all 48 SMs on low-row CONC_1!
// Uses existing split scratch (part[rows*splits*2], sums[rows*splits] as bad flag, done[rows] atomic counter reset to 0).
extern "C" __global__ void __launch_bounds__(32) fn_row_argmax_split(
    const __nv_bfloat16* __restrict__ L, int V, long long ld,
    float* __restrict__ part, float* __restrict__ bad_buf,
    unsigned int* __restrict__ done, float* __restrict__ out) {
    using namespace fn_mtp;
    const int r = blockIdx.x, warp = blockIdx.y, splits = gridDim.y, lane = threadIdx.x;
    const int step = splits << 5;
    mtp_grid_wait();
    const uint16_t* row = reinterpret_cast<const uint16_t*>(L + static_cast<long long>(r) * ld);
    float v = -CUDART_INF_F;
    int at = 0x7fffffff;
    int bad = 0;
    const int nvec = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u) ? (V >> 3) : 0;
    const uint4* row4 = reinterpret_cast<const uint4*>(row);
    for (int vi = warp * 32 + lane; vi < nvec; vi += step) {
        const uint4 w = row4[vi];
        const uint16_t* p = reinterpret_cast<const uint16_t*>(&w);
        const int base = vi << 3;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint16_t u = p[k];
            bad |= ((u & 0x7fffu) > 0x7f80u) | (u == 0x7f80u);
            const float x = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&u));
            if (x > v) {
                v = x;
                at = base + k;
            }
        }
    }
    for (int i = (nvec << 3) + warp * 32 + lane; i < V; i += step) {
        const uint16_t u = row[i];
        bad |= ((u & 0x7fffu) > 0x7f80u) | (u == 0x7f80u);
        const float x = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&u));
        if (x > v) {
            v = x;
            at = i;
        }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) better(v, at, __shfl_xor_sync(0xffffffffu, v, o), __shfl_xor_sync(0xffffffffu, at, o));
    const int wbad = __any_sync(0xffffffffu, bad);
    unsigned int ticket = 0;
    if (lane == 0) {
        part[(r * splits + warp) * 2 + 0] = v;
        part[(r * splits + warp) * 2 + 1] = __int_as_float(at);
        bad_buf[r * splits + warp] = wbad ? 1.0f : 0.0f;
        __threadfence();
        ticket = atomicAdd(&done[r], 1u);
    }
    if (__shfl_sync(0xffffffffu, ticket, 0) != static_cast<unsigned int>(splits - 1)) return;
    __threadfence();
    float gv = -CUDART_INF_F;
    int gat = 0x7fffffff;
    int gbad = 0;
    for (int j = lane; j < splits; j += 32) {
        const float pv = reinterpret_cast<volatile float*>(part)[(r * splits + j) * 2 + 0];
        const int pat = __float_as_int(reinterpret_cast<volatile float*>(part)[(r * splits + j) * 2 + 1]);
        const float pb = reinterpret_cast<volatile float*>(bad_buf)[r * splits + j];
        gbad |= (pb != 0.0f);
        better(gv, gat, pv, pat);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) better(gv, gat, __shfl_xor_sync(0xffffffffu, gv, o), __shfl_xor_sync(0xffffffffu, gat, o));
    const int row_bad = __any_sync(0xffffffffu, gbad);
    if (lane == 0) {
        done[r] = 0u;
        out[r * 4 + 0] = gv;
        out[r * 4 + 1] = row_bad ? CUDART_NAN_F : 0.0f;
        out[r * 4 + 2] = __int_as_float(gat);
        out[r * 4 + 3] = 0.0f;
    }
}

// Program (row), 1024 threads: out [rows, 4] fp32 holds the best of a row's first V values, its log-sum-exp, its id, 0.
extern "C" __global__ void __launch_bounds__(1024) fn_row_best(const __nv_bfloat16* __restrict__ L, int V, long long ld,
                                                               float* __restrict__ out) {
    using namespace fn_mtp;
    const int r = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const __nv_bfloat16* row = L + static_cast<long long>(r) * ld;
    float v = -CUDART_INF_F;
    int at = 0x7fffffff;
    const bool aligned16 = (reinterpret_cast<uintptr_t>(row) & 15u) == 0u;
    const int nvec = aligned16 ? (V >> 3) : 0;
    const uint4* row4 = reinterpret_cast<const uint4*>(row);
    for (int vi = t; vi < nvec; vi += blockDim.x) {
        const uint4 w = row4[vi];
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&w);
        const int base = vi << 3;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float x = __bfloat162float(p[k]);
            if (x > v) {
                v = x;
                at = base + k;
            }
        }
    }
    for (int i = (nvec << 3) + t; i < V; i += blockDim.x) {
        const float x = __bfloat162float(row[i]);
        if (x > v) {
            v = x;
            at = i;
        }
    }
    for (int o = 16; o; o >>= 1) better(v, at, __shfl_xor_sync(0xffffffffu, v, o), __shfl_xor_sync(0xffffffffu, at, o));
    __shared__ float sv[32];
    __shared__ int si[32];
    __shared__ float top;
    __shared__ int top_at;
    if (lane == 0) {
        sv[warp] = v;
        si[warp] = at;
    }
    __syncthreads();
    if (warp == 0) {
        v = lane < (int)(blockDim.x >> 5) ? sv[lane] : -CUDART_INF_F;
        at = lane < (int)(blockDim.x >> 5) ? si[lane] : 0x7fffffff;
        for (int o = 16; o; o >>= 1) better(v, at, __shfl_xor_sync(0xffffffffu, v, o), __shfl_xor_sync(0xffffffffu, at, o));
        if (lane == 0) {
            top = v;
            top_at = at;
        }
    }
    __syncthreads();
    const float m = top;
    float sum = 0.0f;
    for (int vi = t; vi < nvec; vi += blockDim.x) {
        const uint4 w = row4[vi];
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&w);
#pragma unroll
        for (int k = 0; k < 8; ++k) sum += expf(__bfloat162float(p[k]) - m);
    }
    for (int i = (nvec << 3) + t; i < V; i += blockDim.x) sum += expf(__bfloat162float(row[i]) - m);
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    __shared__ float ss[32];
    if (lane == 0) ss[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = lane < (int)(blockDim.x >> 5) ? ss[lane] : 0.0f;
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if (lane == 0) {
            out[r * 4 + 0] = m;
            out[r * 4 + 1] = m + logf(sum);
            out[r * 4 + 2] = __int_as_float(top_at);
            out[r * 4 + 3] = 0.0f;
        }
    }
}

// Single-pass 8x-ILP chunk-max online-softmax split reduction (grid=(rows, 32), block=32):
// computes max of each 8-BF16 uint4 first, rescales only when bm > v (~99.5% not taken), then runs 8 branch-free pipelined expf().
extern "C" __global__ void __launch_bounds__(32) fn_row_best_1pass(
    const __nv_bfloat16* __restrict__ L, int V, long long ld,
    float* __restrict__ part, float* __restrict__ sums,
    unsigned int* __restrict__ done, float* __restrict__ out) {
    using namespace fn_mtp;
    const int r = blockIdx.x, warp = blockIdx.y, splits = gridDim.y, lane = threadIdx.x;
    const int step = splits << 5;
    const __nv_bfloat16* row = L + static_cast<long long>(r) * ld;
    float v = -CUDART_INF_F;
    float sum = 0.0f;
    int at = 0x7fffffff;
    const bool aligned16 = (reinterpret_cast<uintptr_t>(row) & 15u) == 0u;
    const int nvec = aligned16 ? (V >> 3) : 0;
    const uint4* row4 = reinterpret_cast<const uint4*>(row);
    for (int vi = warp * 32 + lane; vi < nvec; vi += step) {
        const uint4 w = row4[vi];
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&w);
        const float2 f0 = __bfloat1622float2(p2[0]);
        const float2 f1 = __bfloat1622float2(p2[1]);
        const float2 f2 = __bfloat1622float2(p2[2]);
        const float2 f3 = __bfloat1622float2(p2[3]);
        const float x[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
        const float m01 = fmaxf(x[0], x[1]);
        const float m23 = fmaxf(x[2], x[3]);
        const float m45 = fmaxf(x[4], x[5]);
        const float m67 = fmaxf(x[6], x[7]);
        const float bm = fmaxf(fmaxf(m01, m23), fmaxf(m45, m67));
        if (bm > v) {
            sum = (v == -CUDART_INF_F) ? 0.0f : (sum * __expf(v - bm));
            const int base = vi << 3;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (x[k] > v) {
                    v = x[k];
                    at = base + k;
                }
            }
        }
        if (v != -CUDART_INF_F) {
            sum += __expf(x[0] - v) + __expf(x[1] - v) + __expf(x[2] - v) + __expf(x[3] - v)
                 + __expf(x[4] - v) + __expf(x[5] - v) + __expf(x[6] - v) + __expf(x[7] - v);
        } else {
            // Propagate NaN even if all non-NaN elements seen so far were -Inf.
            sum += (x[0] + x[1] + x[2] + x[3] + x[4] + x[5] + x[6] + x[7]) * 0.0f;
        }
    }
    for (int i = (nvec << 3) + warp * 32 + lane; i < V; i += step) {
        const float x = __bfloat162float(row[i]);
        if (x > v) {
            sum = (v == -CUDART_INF_F) ? 1.0f : (sum * __expf(v - x) + 1.0f);
            v = x;
            at = i;
        } else if (x != -CUDART_INF_F) {
            sum += __expf(x - v);
        }
    }
    float wv = v;
    int wat = at;
#pragma unroll
    for (int o = 16; o; o >>= 1) better(wv, wat, __shfl_xor_sync(0xffffffffu, wv, o), __shfl_xor_sync(0xffffffffu, wat, o));
    const float wm = __shfl_sync(0xffffffffu, wv, 0);
    const int wtop_at = __shfl_sync(0xffffffffu, wat, 0);
    if (v == -CUDART_INF_F) {
        // Only preserve NaN if sum already turned NaN; otherwise -Inf contributes 0.
        if (sum == 0.0f) sum = 0.0f;
    } else {
        sum *= __expf(v - wm);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);

    unsigned int ticket = 0;
    if (lane == 0) {
        part[(r * splits + warp) * 2 + 0] = wm;
        part[(r * splits + warp) * 2 + 1] = __int_as_float(wtop_at);
        sums[r * splits + warp] = sum;
        __threadfence();
        ticket = atomicAdd(&done[r], 1u);
    }
    if (__shfl_sync(0xffffffffu, ticket, 0) != static_cast<unsigned int>(splits - 1)) return;
    __threadfence();
    float gv = -CUDART_INF_F;
    int gat = 0x7fffffff;
    for (int j = lane; j < splits; j += 32) {
        const float pv = reinterpret_cast<volatile float*>(part)[(r * splits + j) * 2 + 0];
        const int pat = __float_as_int(reinterpret_cast<volatile float*>(part)[(r * splits + j) * 2 + 1]);
        better(gv, gat, pv, pat);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) better(gv, gat, __shfl_xor_sync(0xffffffffu, gv, o), __shfl_xor_sync(0xffffffffu, gat, o));
    const float m = __shfl_sync(0xffffffffu, gv, 0);
    const int top_at = __shfl_sync(0xffffffffu, gat, 0);
    float ps = 0.0f;
    for (int j = lane; j < splits; j += 32) {
        const float pv = reinterpret_cast<volatile float*>(part)[(r * splits + j) * 2 + 0];
        const float s0 = reinterpret_cast<volatile float*>(sums)[r * splits + j];
        ps += (pv != -CUDART_INF_F) ? (s0 * __expf(pv - m)) : s0;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o);
    if (lane == 0) {
        out[r * 4 + 0] = m;
        out[r * 4 + 1] = m + logf(ps);
        out[r * 4 + 2] = __int_as_float(top_at);
        out[r * 4 + 3] = 0.0f;
        done[r] = 0u;
    }
}

// fn_row_best's first pass, block (row, warp) as its warp: part [rows, 32, 2] = each warp's best and id bits.
extern "C" __global__ void __launch_bounds__(32) fn_row_best_max(const __nv_bfloat16* __restrict__ L, int V, long long ld,
                                                                 float* __restrict__ part) {
    using namespace fn_mtp;
    const int r = blockIdx.x, warp = blockIdx.y, lane = threadIdx.x;
    const __nv_bfloat16* row = L + static_cast<long long>(r) * ld;
    float v = -CUDART_INF_F;
    int at = 0x7fffffff;
    const bool aligned16 = (reinterpret_cast<uintptr_t>(row) & 15u) == 0u;
    const int nvec = aligned16 ? (V >> 3) : 0;
    const uint4* row4 = reinterpret_cast<const uint4*>(row);
    for (int vi = warp * 32 + lane; vi < nvec; vi += 1024) {
        const uint4 w = row4[vi];
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&w);
        const int base = vi << 3;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float x = __bfloat162float(p[k]);
            if (x > v) {
                v = x;
                at = base + k;
            }
        }
    }
    for (int i = (nvec << 3) + warp * 32 + lane; i < V; i += 1024) {
        const float x = __bfloat162float(row[i]);
        if (x > v) {
            v = x;
            at = i;
        }
    }
    for (int o = 16; o; o >>= 1) better(v, at, __shfl_xor_sync(0xffffffffu, v, o), __shfl_xor_sync(0xffffffffu, at, o));
    if (lane == 0) {
        part[(r * 32 + warp) * 2 + 0] = v;
        part[(r * 32 + warp) * 2 + 1] = __int_as_float(at);
    }
}

// fn_row_best's second pass, same bits: warp sums into sums [rows, 32]; a row's last block (done = 0) folds them.
extern "C" __global__ void __launch_bounds__(32) fn_row_best_sum(const __nv_bfloat16* __restrict__ L, int V, long long ld,
                                                                 const float* __restrict__ part, float* sums,
                                                                 unsigned int* done, float* __restrict__ out) {
    using namespace fn_mtp;
    const int r = blockIdx.x, warp = blockIdx.y, lane = threadIdx.x;
    const __nv_bfloat16* row = L + static_cast<long long>(r) * ld;
    float v = part[(r * 32 + lane) * 2 + 0];
    int at = __float_as_int(part[(r * 32 + lane) * 2 + 1]);
    for (int o = 16; o; o >>= 1) better(v, at, __shfl_xor_sync(0xffffffffu, v, o), __shfl_xor_sync(0xffffffffu, at, o));
    const float m = __shfl_sync(0xffffffffu, v, 0);
    const int top_at = __shfl_sync(0xffffffffu, at, 0);
    float sum = 0.0f;
    const bool aligned16 = (reinterpret_cast<uintptr_t>(row) & 15u) == 0u;
    const int nvec = aligned16 ? (V >> 3) : 0;
    const uint4* row4 = reinterpret_cast<const uint4*>(row);
    for (int vi = warp * 32 + lane; vi < nvec; vi += 1024) {
        const uint4 w = row4[vi];
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&w);
#pragma unroll
        for (int k = 0; k < 8; ++k) sum += expf(__bfloat162float(p[k]) - m);
    }
    for (int i = (nvec << 3) + warp * 32 + lane; i < V; i += 1024) sum += expf(__bfloat162float(row[i]) - m);
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    unsigned int ticket = 0;
    if (lane == 0) {
        sums[r * 32 + warp] = sum;
        __threadfence();
        ticket = atomicAdd(&done[r], 1u);
    }
    if (__shfl_sync(0xffffffffu, ticket, 0) != 31u) return;
    __threadfence();
    sum = reinterpret_cast<volatile float*>(sums)[r * 32 + lane];
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) {
        out[r * 4 + 0] = m;
        out[r * 4 + 1] = m + logf(sum);
        out[r * 4 + 2] = __int_as_float(top_at);
        out[r * 4 + 3] = 0.0f;
        done[r] = 0u;
    }
}

// Coalesced uint4 + warp-aggregated parallel-scan row top-K: exact ascending column order for both >kth and ==kth.
extern "C" __global__ void __launch_bounds__(1024) fn_row_topk(const __nv_bfloat16* __restrict__ L, int V, long long ld,
                                                               int K, unsigned short* __restrict__ out_v,
                                                               int* __restrict__ out_c) {
    using namespace fn_mtp;
    const int r = blockIdx.x, t = threadIdx.x;
    const unsigned short* row = reinterpret_cast<const unsigned short*>(L + static_cast<long long>(r) * ld);
    unsigned short* ov = out_v + static_cast<long long>(r) * K;
    int* oc = out_c + static_cast<long long>(r) * K;
    const int nvec = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u) ? (V >> 3) : 0;
    const uint4* row4 = reinterpret_cast<const uint4*>(row);
    const int tail0 = nvec << 3;

    __shared__ unsigned int hist[256];
    __shared__ unsigned int warp_tot[32];
    __shared__ unsigned int pick_hi, pick_lo, above;
    if (t < 256) hist[t] = 0u;
    __syncthreads();

    int bad = 0;
    for (int vi = t; vi < nvec; vi += 1024) {
        const uint4 w = row4[vi];
        const unsigned short* p = reinterpret_cast<const unsigned short*>(&w);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned short u = p[j];
            bad |= ((u & 0x7fff) > 0x7f80) | (u == 0x7f80);
            hist_add_warp(hist, order_key(u) >> 8);
        }
    }
    for (int i = tail0 + t; i < V; i += 1024) {
        const unsigned short u = row[i];
        bad |= ((u & 0x7fff) > 0x7f80) | (u == 0x7f80);
        hist_add_warp(hist, order_key(u) >> 8);
    }
    const int row_bad = __syncthreads_or(bad);
    if (t == 0) {
        unsigned int cum = 0;
        int b = 255;
        for (; b > 0; --b) {
            if (cum + hist[b] >= static_cast<unsigned int>(K)) break;
            cum += hist[b];
        }
        pick_hi = b;
        above = cum;
    }
    __syncthreads();
    const unsigned int hi = pick_hi;
    if (t < 256) hist[t] = 0u;
    __syncthreads();

    for (int vi = t; vi < nvec; vi += 1024) {
        const uint4 w = row4[vi];
        const unsigned short* p = reinterpret_cast<const unsigned short*>(&w);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned int k = order_key(p[j]);
            if ((k >> 8) == hi) atomicAdd(&hist[k & 255u], 1u);
        }
    }
    for (int i = tail0 + t; i < V; i += 1024) {
        const unsigned int k = order_key(row[i]);
        if ((k >> 8) == hi) atomicAdd(&hist[k & 255u], 1u);
    }
    __syncthreads();
    if (t == 0) {
        unsigned int cum = above;
        int b = 255;
        for (; b > 0; --b) {
            if (cum + hist[b] >= static_cast<unsigned int>(K)) break;
            cum += hist[b];
        }
        pick_lo = b;
        above = cum;
    }
    __syncthreads();

    const unsigned int kth = (hi << 8) | pick_lo;
    const unsigned int high = above;
    const unsigned int need = static_cast<unsigned int>(K) - high;

    // Single coalesced chunked uint4 emit pass: exact ascending column order for both >kth and ==kth.
    unsigned int gt_done = 0u, eq_done = 0u;
    for (int base_vi = 0; base_vi < nvec; base_vi += 1024) {
        const int vi = base_vi + t;
        uint4 w = make_uint4(0u, 0u, 0u, 0u);
        unsigned int gt_mask = 0u, eq_mask = 0u;
        if (vi < nvec) {
            w = row4[vi];
            const unsigned short* p = reinterpret_cast<const unsigned short*>(&w);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned int k = order_key(p[j]);
                if (k > kth) gt_mask |= (1u << j);
                else if (k == kth && eq_done < need) eq_mask |= (1u << j);
            }
        }
        if (gt_done < high && __syncthreads_or(gt_mask != 0u)) {
            unsigned int chunk_gt = 0u;
            unsigned int at = block_exclusive_scan_1024((unsigned int)__popc(gt_mask), warp_tot, chunk_gt);
            if (gt_mask != 0u) {
                const unsigned short* p = reinterpret_cast<const unsigned short*>(&w);
                const int c0 = vi << 3;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if ((gt_mask & (1u << j)) != 0u) {
                        ov[gt_done + at] = p[j];
                        oc[gt_done + at] = c0 + j;
                        ++at;
                    }
                }
            }
            gt_done += chunk_gt;
        }
        if (eq_done < need && __syncthreads_or(eq_mask != 0u)) {
            unsigned int chunk_eq = 0u;
            unsigned int rank = block_exclusive_scan_1024((unsigned int)__popc(eq_mask), warp_tot, chunk_eq);
            if (eq_mask != 0u && eq_done + rank < need) {
                const unsigned short* p = reinterpret_cast<const unsigned short*>(&w);
                const int c0 = vi << 3;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if ((eq_mask & (1u << j)) != 0u && eq_done + rank < need) {
                        ov[high + eq_done + rank] = p[j];
                        oc[high + eq_done + rank] = c0 + j;
                        ++rank;
                    }
                }
            }
            eq_done += chunk_eq;
        }
    }
    if (tail0 < V) {
        for (int base_i = tail0; base_i < V; base_i += 1024) {
            const int i = base_i + t;
            unsigned short u = 0u;
            unsigned int is_gt = 0u, is_eq = 0u;
            if (i < V) {
                u = row[i];
                const unsigned int k = order_key(u);
                if (k > kth) is_gt = 1u;
                else if (k == kth && eq_done < need) is_eq = 1u;
            }
            if (gt_done < high && __syncthreads_or(is_gt != 0u)) {
                unsigned int chunk_gt = 0u;
                const unsigned int at = block_exclusive_scan_1024(is_gt, warp_tot, chunk_gt);
                if (is_gt != 0u) {
                    ov[gt_done + at] = u;
                    oc[gt_done + at] = i;
                }
                gt_done += chunk_gt;
            }
            if (eq_done < need && __syncthreads_or(is_eq != 0u)) {
                unsigned int chunk_eq = 0u;
                const unsigned int rank = block_exclusive_scan_1024(is_eq, warp_tot, chunk_eq);
                if (is_eq != 0u && eq_done + rank < need) {
                    ov[high + eq_done + rank] = u;
                    oc[high + eq_done + rank] = i;
                }
                eq_done += chunk_eq;
            }
        }
    }
    __syncthreads();
    if (t == 0 && row_bad) oc[0] = -1;
}

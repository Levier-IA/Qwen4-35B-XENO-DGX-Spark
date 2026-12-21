// Universal Lossless Low-Rank Sidecar epilogue kernels for TensorFold FlashNext.
// Computes:  y[row, out_offset + col] += alpha * sum_k U_t[k, col] * (sum_j V_t[k, j] * x[row, j])
// Hot-swappable alpha lives in a fixed 4-byte device scalar `d_alpha` so CUDA graphs
// (DECODE_GRAPH=1 / WINDOW_GRAPH_PARITY=1) never recapture when alpha changes.

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace tf_sidecar {

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

template <typename WT>
__device__ __forceinline__ float to_f32(WT v);

template <>
__device__ __forceinline__ float to_f32<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ bool any_active_alpha(const float* d_alpha, int rank) {
    for (int i = 0; i < rank; ++i) {
        if (d_alpha[i] != 0.0f) return true;
    }
    return false;
}

template <typename WT>
__device__ __forceinline__ void proj_v_body(
    const __nv_bfloat16* __restrict__ x,
    const WT* __restrict__ v_t,
    const WT* __restrict__ g_t,
    float* __restrict__ z,
    const float* __restrict__ d_alpha,
    const float* __restrict__ d_gate_params,  // [2 * max_rank]: {flag_k, tau_k}
    int d_in,
    int rank,
    int max_rank
) {
    if (!any_active_alpha(d_alpha, rank)) return;

    const int row = blockIdx.x;
    const int k = blockIdx.y;
    if (k >= rank) return;

    const float alpha = d_alpha[k];
    if (alpha == 0.0f) {
        if (threadIdx.x == 0) {
            z[static_cast<long long>(row) * max_rank + k] = 0.0f;
        }
        return;
    }

    const bool gated = (d_gate_params != nullptr) && (d_gate_params[2 * k] > 0.0f);
    const float tau_k = gated ? d_gate_params[2 * k + 1] : 0.0f;

    const __nv_bfloat16* xr = x + static_cast<long long>(row) * d_in;
    const WT* vk = v_t + static_cast<long long>(k) * d_in;
    const WT* gk = gated ? (g_t + static_cast<long long>(k) * d_in) : nullptr;

    float acc_v = 0.0f;
    float acc_g = 0.0f;
    for (int j = threadIdx.x; j < d_in; j += 256) {
        const float xv = __bfloat162float(xr[j]);
        acc_v += xv * to_f32<WT>(vk[j]);
        if (gated) {
            acc_g += xv * to_f32<WT>(gk[j]);
        }
    }
    acc_v = warp_reduce_sum(acc_v);
    if (gated) {
        acc_g = warp_reduce_sum(acc_g);
    }

    __shared__ float smem_v[8];
    __shared__ float smem_g[8];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0) {
        smem_v[wid] = acc_v;
        if (gated) smem_g[wid] = acc_g;
    }
    __syncthreads();

    if (wid == 0) {
        float val_v = (lane < 8) ? smem_v[lane] : 0.0f;
        val_v = warp_reduce_sum(val_v);
        float val_g = 0.0f;
        if (gated) {
            val_g = (lane < 8) ? smem_g[lane] : 0.0f;
            val_g = warp_reduce_sum(val_g);
        }
        if (lane == 0) {
            float scale = alpha;
            if (gated) {
                scale *= fminf(fmaxf(val_g - tau_k, 0.0f), 1.0f);
            }
            z[static_cast<long long>(row) * max_rank + k] = scale * val_v;
        }
    }
}

template <typename WT>
__device__ __forceinline__ void add_u_f32_body(
    float* __restrict__ y,
    const float* __restrict__ z,
    const WT* __restrict__ u_t,
    const float* __restrict__ d_alpha,
    int d_out,
    int rank,
    int max_rank,
    int out_stride,
    int out_offset
) {
    if (!any_active_alpha(d_alpha, rank)) return;

    const int row = blockIdx.x;
    const int col = blockIdx.y * 256 + threadIdx.x;
    __shared__ float sz[32];
    if (threadIdx.x < rank) {
        sz[threadIdx.x] = z[static_cast<long long>(row) * max_rank + threadIdx.x];
    }
    __syncthreads();

    if (col >= d_out) return;
    float acc = 0.0f;
    for (int k = 0; k < rank; ++k) {
        acc += sz[k] * to_f32<WT>(u_t[static_cast<long long>(k) * d_out + col]);
    }
    if (acc != 0.0f) {
        y[static_cast<long long>(row) * out_stride + out_offset + col] += acc;
    }
}

template <typename WT>
__device__ __forceinline__ void add_u_bf16_body(
    __nv_bfloat16* __restrict__ y,
    const float* __restrict__ z,
    const WT* __restrict__ u_t,
    const float* __restrict__ d_alpha,
    int d_out,
    int rank,
    int max_rank,
    int out_stride,
    int out_offset
) {
    if (!any_active_alpha(d_alpha, rank)) return;

    const int row = blockIdx.x;
    const int col = blockIdx.y * 256 + threadIdx.x;
    __shared__ float sz[32];
    if (threadIdx.x < rank) {
        sz[threadIdx.x] = z[static_cast<long long>(row) * max_rank + threadIdx.x];
    }
    __syncthreads();

    if (col >= d_out) return;
    float acc = 0.0f;
    for (int k = 0; k < rank; ++k) {
        acc += sz[k] * to_f32<WT>(u_t[static_cast<long long>(k) * d_out + col]);
    }
    if (acc != 0.0f) {
        const long long idx = static_cast<long long>(row) * out_stride + out_offset + col;
        y[idx] = __float2bfloat16(__bfloat162float(y[idx]) + acc);
    }
}

}  // namespace tf_sidecar

extern "C" __global__ void __launch_bounds__(256)
fn_sidecar_proj_v_f32(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ v_t,
    const float* __restrict__ g_t,
    float* __restrict__ z,
    const float* __restrict__ d_alpha,
    const float* __restrict__ d_gate_params,
    int d_in,
    int rank,
    int max_rank
) {
    tf_sidecar::proj_v_body<float>(x, v_t, g_t, z, d_alpha, d_gate_params, d_in, rank, max_rank);
}

extern "C" __global__ void __launch_bounds__(256)
fn_sidecar_proj_v_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ v_t,
    const __nv_bfloat16* __restrict__ g_t,
    float* __restrict__ z,
    const float* __restrict__ d_alpha,
    const float* __restrict__ d_gate_params,
    int d_in,
    int rank,
    int max_rank
) {
    tf_sidecar::proj_v_body<__nv_bfloat16>(x, v_t, g_t, z, d_alpha, d_gate_params, d_in, rank, max_rank);
}

extern "C" __global__ void __launch_bounds__(256)
fn_sidecar_add_u_f32(
    float* __restrict__ y,
    const float* __restrict__ z,
    const float* __restrict__ u_t,
    const float* __restrict__ d_alpha,
    int d_out,
    int rank,
    int max_rank,
    int out_stride,
    int out_offset
) {
    tf_sidecar::add_u_f32_body<float>(y, z, u_t, d_alpha, d_out, rank, max_rank, out_stride, out_offset);
}

extern "C" __global__ void __launch_bounds__(256)
fn_sidecar_add_u_bf16(
    float* __restrict__ y,
    const float* __restrict__ z,
    const __nv_bfloat16* __restrict__ u_t,
    const float* __restrict__ d_alpha,
    int d_out,
    int rank,
    int max_rank,
    int out_stride,
    int out_offset
) {
    tf_sidecar::add_u_f32_body<__nv_bfloat16>(y, z, u_t, d_alpha, d_out, rank, max_rank, out_stride, out_offset);
}

extern "C" __global__ void __launch_bounds__(256)
fn_sidecar_add_u_out_bf16_f32w(
    __nv_bfloat16* __restrict__ y,
    const float* __restrict__ z,
    const float* __restrict__ u_t,
    const float* __restrict__ d_alpha,
    int d_out,
    int rank,
    int max_rank,
    int out_stride,
    int out_offset
) {
    tf_sidecar::add_u_bf16_body<float>(y, z, u_t, d_alpha, d_out, rank, max_rank, out_stride, out_offset);
}

extern "C" __global__ void __launch_bounds__(256)
fn_sidecar_add_u_out_bf16_bf16w(
    __nv_bfloat16* __restrict__ y,
    const float* __restrict__ z,
    const __nv_bfloat16* __restrict__ u_t,
    const float* __restrict__ d_alpha,
    int d_out,
    int rank,
    int max_rank,
    int out_stride,
    int out_offset
) {
    tf_sidecar::add_u_bf16_body<__nv_bfloat16>(y, z, u_t, d_alpha, d_out, rank, max_rank, out_stride, out_offset);
}

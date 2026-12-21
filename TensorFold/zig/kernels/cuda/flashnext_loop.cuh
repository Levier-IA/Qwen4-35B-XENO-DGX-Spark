// Looped Qwen4-35B-A3B recurrent depth kernels (Open-Channel v4, zero-centered 1+w RMSNorm,
// s_hat_mode rms_match / mul_ref_rms, delta_rms_match, per-stream or global LoopCD-Hidden).
// Matches `sliderforthewin/Looped-Qwen4-35B-A3B` (`mlx_sidecar.py`) in FP32.

namespace fn_loop {

static __device__ __forceinline__ float block_sum_256(float v, float* sm) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) sm[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 8) ? sm[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) w += __shfl_down_sync(0xffffffffu, w, off);
        if (lane == 0) sm[0] = w;
    }
    __syncthreads();
    const float res = sm[0];
    __syncthreads();  // prevent warp 0 from overwriting sm[0] in a back-to-back reduction
    return res;
}

}  // namespace fn_loop

// Stage 1 of HCWorkspaceEntry: per-stream zero-centered GroupedRMSNorm (1 + w) of s_prev and anchor
// into cat_out [rows, 16384] fp32, stores [a_rms, s_hat_scale] per stream into rms_out [rows, 8],
// and zeros z_out [rows, rank].
extern "C" __global__ void __launch_bounds__(256) fn_loop_entry_norm(
        const __nv_bfloat16* __restrict__ anchor,
        const __nv_bfloat16* __restrict__ s_prev,
        const float* __restrict__ norm_s_w,
        const float* __restrict__ norm_a_w,
        float* __restrict__ cat_out,
        float* __restrict__ rms_out,
        float* __restrict__ z_out,
        int rows,
        int rank,
        int s_hat_rms_match) {
    const int r = blockIdx.x;
    const int c = blockIdx.y;
    if (r >= rows || c >= 4) return;
    const int tx = threadIdx.x;
    if (c == 0 && tx < rank) z_out[(long long)r * rank + tx] = 0.0f;

    const long long base_h = (long long)r * 8192 + c * 2048;
    float af[8], sf[8];
    float sum_a = 0.0f, sum_s = 0.0f;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int j = tx + m * 256;
        af[m] = __bfloat162float(anchor[base_h + j]);
        sf[m] = __bfloat162float(s_prev[base_h + j]);
        sum_a = fmaf(af[m], af[m], sum_a);
        sum_s = fmaf(sf[m], sf[m], sum_s);
    }
    __shared__ float sm[8];
    const float a_rms = sqrtf(fn_loop::block_sum_256(sum_a, sm) * (1.0f / 2048.0f) + 1e-6f);
    const float s_rms = sqrtf(fn_loop::block_sum_256(sum_s, sm) * (1.0f / 2048.0f) + 1e-6f);

    const float inv_a = 1.0f / a_rms;
    const float inv_s = 1.0f / s_rms;
    const long long base_cat = (long long)r * 16384 + c * 2048;
    float sum_ns = 0.0f;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int j = tx + m * 256;
        const int widx = c * 2048 + j;
        const float ns = (sf[m] * inv_s) * (1.0f + norm_s_w[widx]);
        const float na = (af[m] * inv_a) * (1.0f + norm_a_w[widx]);
        cat_out[base_cat + j] = ns;
        cat_out[base_cat + 8192 + j] = na;
        sum_ns = fmaf(ns, ns, sum_ns);
    }
    float s_hat_scale = a_rms;
    if (s_hat_rms_match) {
        const float ns_rms = sqrtf(fn_loop::block_sum_256(sum_ns, sm) * (1.0f / 2048.0f) + 1e-6f);
        s_hat_scale = a_rms / ns_rms;
    }
    if (tx == 0) {
        rms_out[(long long)r * 8 + c * 2 + 0] = a_rms;
        rms_out[(long long)r * 8 + c * 2 + 1] = s_hat_scale;
    }
}

// Stage 1 of HCCrossPassMixer: per-stream zero-centered GroupedRMSNorm (1 + w) of m_prev into u_out [rows, 8192] fp32,
// stores x per-stream RMS into x_rms_out [rows, 4], and zeros z_out [rows, rank].
extern "C" __global__ void __launch_bounds__(256) fn_loop_mixer_norm(
        const __nv_bfloat16* __restrict__ x_in,
        const __nv_bfloat16* __restrict__ m_prev,
        const float* __restrict__ norm_w,
        float* __restrict__ u_out,
        float* __restrict__ x_rms_out,
        float* __restrict__ z_out,
        int rows,
        int rank) {
    const int r = blockIdx.x;
    const int c = blockIdx.y;
    if (r >= rows || c >= 4) return;
    const int tx = threadIdx.x;
    if (c == 0 && tx < rank) z_out[(long long)r * rank + tx] = 0.0f;

    const long long base_h = (long long)r * 8192 + c * 2048;
    float mf[8];
    float sum_x = 0.0f, sum_m = 0.0f;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int j = tx + m * 256;
        const float xf = __bfloat162float(x_in[base_h + j]);
        mf[m] = __bfloat162float(m_prev[base_h + j]);
        sum_x = fmaf(xf, xf, sum_x);
        sum_m = fmaf(mf[m], mf[m], sum_m);
    }
    __shared__ float sm[8];
    const float x_rms = sqrtf(fn_loop::block_sum_256(sum_x, sm) * (1.0f / 2048.0f) + 1e-6f);
    const float m_rms = sqrtf(fn_loop::block_sum_256(sum_m, sm) * (1.0f / 2048.0f) + 1e-6f);
    if (tx == 0) x_rms_out[(long long)r * 4 + c] = x_rms;

    const float inv_m = 1.0f / m_rms;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int j = tx + m * 256;
        u_out[base_h + j] = (mf[m] * inv_m) * (1.0f + norm_w[c * 2048 + j]);
    }
}

// Stage 2 (shared by WorkspaceEntry and CrossPassMixer): split-K matmul z[r, k] += sum_i x[r, i] * W_t[i, k].
// Grid: (rows, k_splits), Block: 128 (supports rank <= 128).
extern "C" __global__ void __launch_bounds__(128) fn_loop_proj_a(
        const float* __restrict__ x_in,
        const __nv_bfloat16* __restrict__ w_t,
        float* __restrict__ z_out,
        int rows,
        int K,
        int rank,
        int k_splits) {
    const int r = blockIdx.x;
    const int sp = blockIdx.y;
    const int k = threadIdx.x;
    if (r >= rows || k >= rank) return;

    const int chunk = (K + k_splits - 1) / k_splits;
    const int i0 = sp * chunk;
    const int i1 = min(K, i0 + chunk);
    if (i0 >= i1) return;

    const float* xr = x_in + (long long)r * K;
    float acc = 0.0f;
    int i = i0;
    for (; i + 3 < i1; i += 4) {
        acc = fmaf(xr[i + 0], __bfloat162float(w_t[(long long)(i + 0) * rank + k]), acc);
        acc = fmaf(xr[i + 1], __bfloat162float(w_t[(long long)(i + 1) * rank + k]), acc);
        acc = fmaf(xr[i + 2], __bfloat162float(w_t[(long long)(i + 2) * rank + k]), acc);
        acc = fmaf(xr[i + 3], __bfloat162float(w_t[(long long)(i + 3) * rank + k]), acc);
    }
    for (; i < i1; ++i) {
        acc = fmaf(xr[i], __bfloat162float(w_t[(long long)i * rank + k]), acc);
    }
    atomicAdd(&z_out[(long long)r * rank + k], acc);
}

// Stage 3 of HCWorkspaceEntry: fused (z @ entry_b_t) + per-stream delta_rms_match + gated write to out.
extern "C" __global__ void __launch_bounds__(256) fn_loop_entry_out(
        const __nv_bfloat16* __restrict__ anchor,
        const float* __restrict__ cat_in,
        const float* __restrict__ rms_in,
        const float* __restrict__ z_in,
        const __nv_bfloat16* __restrict__ entry_b_t,
        const float* __restrict__ gs_eff,
        const float* __restrict__ gm_eff,
        __nv_bfloat16* __restrict__ out,
        int rows,
        int rank,
        int delta_rms_match) {
    const int r = blockIdx.x;
    const int c = blockIdx.y;
    if (r >= rows || c >= 4) return;
    const int tx = threadIdx.x;

    __shared__ float sz[128];
    if (tx < rank) sz[tx] = z_in[(long long)r * rank + tx];
    __syncthreads();

    float d[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const int col_base = c * 2048 + tx;
    for (int k = 0; k < rank; ++k) {
        const float zv = sz[k];
        const __nv_bfloat16* brow = entry_b_t + (long long)k * 8192 + col_base;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            d[m] = fmaf(zv, __bfloat162float(brow[m * 256]), d[m]);
        }
    }

    const float a_rms = rms_in[(long long)r * 8 + c * 2 + 0];
    const float s_hat_scale = rms_in[(long long)r * 8 + c * 2 + 1];
    float d_scale = 1.0f;
    if (delta_rms_match) {
        float sum_d = 0.0f;
        #pragma unroll
        for (int m = 0; m < 8; ++m) sum_d = fmaf(d[m], d[m], sum_d);
        __shared__ float sm[8];
        const float d_rms = sqrtf(fn_loop::block_sum_256(sum_d, sm) * (1.0f / 2048.0f) + 1e-6f);
        d_scale = a_rms / d_rms;
    }

    const long long base_h = (long long)r * 8192 + c * 2048;
    const long long base_cat = (long long)r * 16384 + c * 2048;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int j = tx + m * 256;
        const int widx = c * 2048 + j;
        const float af = __bfloat162float(anchor[base_h + j]);
        const float s_hat = cat_in[base_cat + j] * s_hat_scale;
        const float val = af + gs_eff[widx] * (s_hat - af) + gm_eff[widx] * (d[m] * d_scale);
        out[base_h + j] = __float2bfloat16(val);
    }
}

// Stage 3 of HCCrossPassMixer: fused (z @ mix_b_t) + per-stream delta_rms_match + gated residual update on x_inout.
extern "C" __global__ void __launch_bounds__(256) fn_loop_mixer_out(
        __nv_bfloat16* __restrict__ x_inout,
        const float* __restrict__ x_rms_in,
        const float* __restrict__ z_in,
        const __nv_bfloat16* __restrict__ mix_b_t,
        const float* __restrict__ one_plus_dk,
        const float* __restrict__ gamma_eff,
        int rows,
        int rank,
        int delta_rms_match) {
    const int r = blockIdx.x;
    const int c = blockIdx.y;
    if (r >= rows || c >= 4) return;
    const int tx = threadIdx.x;

    __shared__ float sz[128];
    if (tx < rank) sz[tx] = z_in[(long long)r * rank + tx];
    __syncthreads();

    float d[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const int col_base = c * 2048 + tx;
    for (int k = 0; k < rank; ++k) {
        const float zv = sz[k];
        const __nv_bfloat16* brow = mix_b_t + (long long)k * 8192 + col_base;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            d[m] = fmaf(zv, __bfloat162float(brow[m * 256]), d[m]);
        }
    }

    const float x_rms = x_rms_in[(long long)r * 4 + c];
    float d_scale = 1.0f;
    if (delta_rms_match) {
        float sum_d = 0.0f;
        #pragma unroll
        for (int m = 0; m < 8; ++m) sum_d = fmaf(d[m], d[m], sum_d);
        __shared__ float sm[8];
        const float d_rms = sqrtf(fn_loop::block_sum_256(sum_d, sm) * (1.0f / 2048.0f) + 1e-6f);
        d_scale = x_rms / d_rms;
    }

    const long long base_h = (long long)r * 8192 + c * 2048;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int j = tx + m * 256;
        const int widx = c * 2048 + j;
        const float xf = __bfloat162float(x_inout[base_h + j]);
        const float val = one_plus_dk[widx] * xf + gamma_eff[widx] * (d[m] * d_scale);
        x_inout[base_h + j] = __float2bfloat16(val);
    }
}

// LoopCD-Hidden extrapolation (in-place on m_prev [rows, 8192] bf16).
// When per_stream != 0 (grid.y = 4): matches RMS independently per 2048-d stream (mlx_sidecar.py default).
// When per_stream == 0 (grid.y = 1): matches RMS globally across all 8192 coordinates.
extern "C" __global__ void __launch_bounds__(256) fn_loop_cd_hidden(
        __nv_bfloat16* __restrict__ m_prev,
        const __nv_bfloat16* __restrict__ m_ref,
        float omega,
        float outlier_thresh,
        int rms_match,
        int per_stream,
        int rows) {
    const int r = blockIdx.x;
    const int c = blockIdx.y;
    if (r >= rows) return;
    const int width = per_stream ? 2048 : 8192;
    if (per_stream && c >= 4) return;
    const int tx = threadIdx.x;
    const long long base = (long long)r * 8192 + (per_stream ? (long long)c * 2048 : 0ll);

    float sum_m2 = 0.0f;
    for (int j = tx; j < width; j += 256) {
        const float mf = __bfloat162float(m_prev[base + j]);
        sum_m2 = fmaf(mf, mf, sum_m2);
    }
    __shared__ float sm[8];
    const float rms = sqrtf(fn_loop::block_sum_256(sum_m2, sm) / (float)width + 1e-6f);
    const float lim = outlier_thresh * rms;

    float cnt = 0.0f, src_sq = 0.0f, ref_sq = 0.0f;
    for (int j = tx; j < width; j += 256) {
        const float mf = __bfloat162float(m_prev[base + j]);
        const float rf = __bfloat162float(m_ref[base + j]);
        const bool keep = (outlier_thresh <= 0.0f) || (fabsf(mf) <= lim);
        if (keep) {
            const float h_cd = mf + omega * (mf - rf);
            cnt += 1.0f;
            src_sq = fmaf(h_cd, h_cd, src_sq);
            ref_sq = fmaf(mf, mf, ref_sq);
        }
    }
    const float tot_cnt = fn_loop::block_sum_256(cnt, sm);
    const float tot_src = fn_loop::block_sum_256(src_sq, sm);
    const float tot_ref = fn_loop::block_sum_256(ref_sq, sm);

    float scale = 1.0f;
    if (rms_match && tot_cnt > 0.0f) {
        scale = sqrtf(tot_ref / tot_cnt + 1e-6f) / sqrtf(tot_src / tot_cnt + 1e-6f);
    }
    for (int j = tx; j < width; j += 256) {
        const float mf = __bfloat162float(m_prev[base + j]);
        const float rf = __bfloat162float(m_ref[base + j]);
        const bool keep = (outlier_thresh <= 0.0f) || (fabsf(mf) <= lim);
        if (keep) {
            const float h_cd = mf + omega * (mf - rf);
            m_prev[base + j] = __float2bfloat16(h_cd * scale);
        }
    }
}

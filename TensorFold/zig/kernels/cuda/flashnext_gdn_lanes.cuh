// A shared pass's lanes, one launch a DeltaNet step (blockIdx.z the lane, each its lone launch's program).
namespace fn_lanes {
constexpr int MAXL = 16;
struct Lane {
    const __nv_bfloat16* proj;  // the lane's projection rows in the pass
    __nv_bfloat16* conv;        // its conv window
    float* state;               // its DeltaNet state (the chain's start)
    float* state_out;           // the window's end state (a spare); null: in place
    float* log;                 // its pending-row log (fn_late); null: none
    const unsigned* ctl;
    __nv_bfloat16* keep_proj;   // where its rollback keeps the rows and the conv window before them; null: none
    __nv_bfloat16* keep_hist;
    int row0, rows;             // its first row in the pass, its rows
};
struct Lanes {
    Lane l[MAXL];
    int n;
};
}  // namespace fn_lanes

// Each lane's rows and conv window into its keep (the lone pass's two copies), 16 bytes a thread.
template <int NK_, int NV_>
static __device__ __forceinline__ void gdn_lanes_keep(const fn_lanes::Lanes& t) {
    using namespace fn_gdn;
    constexpr int C = G<NK_, NV_>::C, PW = G<NK_, NV_>::PW;
    gdn_grid_launch();
    const fn_lanes::Lane& l = t.l[blockIdx.y];
    const long long nproj = (long long)l.rows * PW * 2 / 16, nhist = (long long)(TAPS - 1) * C * 2 / 16;
    gdn_grid_wait();
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < nproj + nhist; i += (long long)gridDim.x * blockDim.x) {
        if (i < nproj) {
            if (l.keep_proj) reinterpret_cast<uint4*>(l.keep_proj)[i] = reinterpret_cast<const uint4*>(l.proj)[i];
        } else if (l.keep_hist) reinterpret_cast<uint4*>(l.keep_hist)[i - nproj] = reinterpret_cast<const uint4*>(l.conv)[i - nproj];
    }
}

template <int NK_, int NV_>
static __device__ __forceinline__ void gdn_lanes_front(
        const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log, const float* __restrict__ dt_bias,
        float* __restrict__ qn, float* __restrict__ kn, float* __restrict__ v, float* __restrict__ gb, int log_rows,
        const fn_lanes::Lanes& t) {
    using namespace fn_gdn;
    const fn_lanes::Lane& l = t.l[blockIdx.z];
    if ((int)blockIdx.x >= l.rows) return;
    float* q = qn + (size_t)l.row0 * NK_ * DK;
    if (l.log) {
        float* vl = l.log + (size_t)log_rows * NK_ * DK;
        gdn_front<NK_, NV_, true>(l.proj, l.conv, cw, a_log, dt_bias, q, l.log, vl, vl + (size_t)log_rows * NV_ * DV, l.ctl, log_rows, l.keep_proj, l.keep_hist);
    } else {
        gdn_front<NK_, NV_, false>(l.proj, l.conv, cw, a_log, dt_bias, q, kn + (size_t)l.row0 * NK_ * DK, v + (size_t)l.row0 * NV_ * DV,
                         gb + (size_t)l.row0 * NV_ * 2, nullptr, 1, l.keep_proj, l.keep_hist);
    }
}

// Unified single-loop chain for both logged (MTP) and unlogged lanes: eliminates dual-inlining register bloat (72 -> ~42 regs).
template <int NK_, int NV_, int V_PER_WARP = 4, int WARPS = 4>
static __device__ __forceinline__ void gdn_lanes_chain(
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v, const float* __restrict__ gb,
        float* __restrict__ ys, int log_rows, int store_above, const fn_lanes::Lanes& t) {
    using namespace fn_gdn;
    const fn_lanes::Lane& l = t.l[blockIdx.z];
    const int hv = blockIdx.x, hk = hv / (NV_ / NK_), warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.y * (WARPS * V_PER_WARP) + warp * V_PER_WARP;
    const size_t sbase = (size_t)hv * DV * DK;
    const float* q = qn + (size_t)l.row0 * NK_ * DK;
    float* y = ys + (size_t)l.row0 * NV_ * DV;
    const bool has_log = l.log != nullptr;
    const float* kl = has_log ? l.log : (kn + (size_t)l.row0 * NK_ * DK);
    const float* vl = has_log ? fn_late::vs<NK_>(l.log, log_rows) : (v + (size_t)l.row0 * NV_ * DV);
    const float* gl = has_log ? fn_late::gbs<NK_, NV_>(l.log, log_rows) : (gb + (size_t)l.row0 * NV_ * 2);
    const unsigned ctl_v = has_log ? *l.ctl : 0u;
    const unsigned first = ctl_v & 0xffffu;
    const unsigned np = ctl_v >> 16;
    const unsigned lr_mod = has_log ? (unsigned)log_rows : 0xffffffffu;
    float* state_in = l.state;
    float* state_out = has_log ? l.state_out : (l.state_out ? l.state_out : l.state);
    const int rows = l.rows;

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
        const float4 k4 = *reinterpret_cast<const float4*>(kl + (lr * NK_ + hk) * DK + lane * 4);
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
        // Pipeline q4 global/L2 load ahead of state update so latency overlaps recurrence math!
        const bool emit_y = (p >= np);
        float4 q4 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (emit_y) {
            const int r = (int)(p - np);
            q4 = *reinterpret_cast<const float4*>(q + ((size_t)r * NK_ + hk) * DK + lane * 4);
        }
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
        if (emit_y) {
            const int r = (int)(p - np);
            float o4[V_PER_WARP];
#pragma unroll
            for (int j = 0; j < V_PER_WARP; ++j) {
                const float o = s[j][0] * q4.x + s[j][1] * q4.y + s[j][2] * q4.z + s[j][3] * q4.w;
                o4[j] = bf(warp_sum(o));
            }
            if (lane == 0) {
                float* yp = y + ((size_t)r * NV_ + hv) * DV + row0;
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

template <int NK_, int NV_>
static __device__ __forceinline__ void gdn_lanes_shift(const fn_lanes::Lanes& t) {
    using namespace fn_gdn;
    constexpr int C = G<NK_, NV_>::C, PW = G<NK_, NV_>::PW;
    gdn_grid_launch();
    const fn_lanes::Lane& l = t.l[blockIdx.y];
    gdn_grid_wait();
    shift_window(l.conv, l.proj, PW, l.rows, TAPS - 1, C);
}

#define FN_GDN_LANES_INST(SUFFIX, NK_, NV_, VPW_, WARPS_, MINB_) \
extern "C" __global__ void fn_gdn_lanes_keep##SUFFIX(const fn_lanes::Lanes t) { gdn_lanes_keep<NK_, NV_>(t); } \
extern "C" __global__ void __launch_bounds__(256) fn_gdn_lanes_front##SUFFIX( \
        const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log, const float* __restrict__ dt_bias, \
        float* __restrict__ qn, float* __restrict__ kn, float* __restrict__ v, float* __restrict__ gb, int log_rows, \
        const fn_lanes::Lanes t) { gdn_lanes_front<NK_, NV_>(cw, a_log, dt_bias, qn, kn, v, gb, log_rows, t); } \
extern "C" __global__ void __launch_bounds__((WARPS_) * 32, MINB_) fn_gdn_lanes_chain##SUFFIX( \
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v, const float* __restrict__ gb, \
        float* __restrict__ ys, int log_rows, int store_above, const fn_lanes::Lanes t) { \
    gdn_lanes_chain<NK_, NV_, VPW_, WARPS_>(qn, kn, v, gb, ys, log_rows, store_above, t); } \
extern "C" __global__ void fn_gdn_lanes_shift##SUFFIX(const fn_lanes::Lanes t) { gdn_lanes_shift<NK_, NV_>(t); } \
extern "C" __global__ void fn_gdn_lanes_keep_tab##SUFFIX(const fn_lanes::Lanes* __restrict__ tp) { gdn_lanes_keep<NK_, NV_>(*tp); } \
extern "C" __global__ void __launch_bounds__(256) fn_gdn_lanes_front_tab##SUFFIX( \
        const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log, const float* __restrict__ dt_bias, \
        float* __restrict__ qn, float* __restrict__ kn, float* __restrict__ v, float* __restrict__ gb, int log_rows, \
        const fn_lanes::Lanes* __restrict__ tp) { gdn_lanes_front<NK_, NV_>(cw, a_log, dt_bias, qn, kn, v, gb, log_rows, *tp); } \
extern "C" __global__ void __launch_bounds__((WARPS_) * 32, MINB_) fn_gdn_lanes_chain_tab##SUFFIX( \
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v, const float* __restrict__ gb, \
        float* __restrict__ ys, int log_rows, int store_above, const fn_lanes::Lanes* __restrict__ tp) { \
    gdn_lanes_chain<NK_, NV_, VPW_, WARPS_>(qn, kn, v, gb, ys, log_rows, store_above, *tp); } \
extern "C" __global__ void fn_gdn_lanes_shift_tab##SUFFIX(const fn_lanes::Lanes* __restrict__ tp) { gdn_lanes_shift<NK_, NV_>(*tp); }

FN_GDN_LANES_INST(, 16, 32, 4, 4, 8)
FN_GDN_LANES_INST(_h8, 8, 16, 4, 4, 8)
FN_GDN_LANES_INST(_h4, 4, 8, 2, 2, 16)
#undef FN_GDN_LANES_INST

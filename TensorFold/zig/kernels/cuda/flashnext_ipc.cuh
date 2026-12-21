// 4-Rank / 2-Rank CUDA IPC P2P AllReduce (CUDA-graph-capturable, double-buffered ping-pong, PCIe PUSH + PULL)
// + Distributed Sharded lm_head Local Argmax & Vectorized Local Top-K Kernels (TP2 / TP4 SHARD_HEAD=1).

#pragma once

#include <math_constants.h>

namespace fn_ipc {

// Region 0: One-Shot Decode/Fallback IPC AR (n <= 64, 16 CTAs, 128 threads, 4 rank slots for PUSH or PULL).
constexpr int CTAS = 16;
constexpr int THREADS = 128;
constexpr int MAX_ELEMS = 64 * 2048;                               // 131,072 BF16 = 256 KiB/rank
constexpr size_t R0_RANK_BYTES = MAX_ELEMS * 2;                    // 262,144 B
constexpr size_t SLOT_BYTES = 4 * R0_RANK_BYTES;                   // 1,048,576 B (4 rank slots)
constexpr size_t FLAGS_OFF = 2 * SLOT_BYTES;                       // 2,097,152 B
constexpr size_t FLAG_STRIDE_U32 = 32;                             // 128 B cache line per CTA per slot

// Region 1: Fused IPC AR + hc_writeback_norm (grid=(n,4,1), block=256, n<=128, per-row disjoint slice).
// Supports 1-shot PUSH/PULL (n<28 or world==2) and 2-shot Reduce-Scatter+AllGather PUSH (world==4, n>=28 -> 2x less PCIe TX!).
constexpr int HC_MAX_ROWS = 128;
constexpr size_t HC_OFF = FLAGS_OFF + 2 * CTAS * FLAG_STRIDE_U32 * 4;  // 2,101,248 B (4 KiB aligned)
constexpr size_t HC_RANK_BYTES = HC_MAX_ROWS * 2048 * 2;               // 524,288 B per sender rank
constexpr size_t HC_RAW_SLOT_BYTES = 4 * HC_RANK_BYTES;                // 2,097,152 B
constexpr size_t HC_RED_BYTES = HC_RANK_BYTES;                         // 524,288 B (2-shot reduced output)
constexpr size_t HC_SLOT_BYTES = HC_RAW_SLOT_BYTES + HC_RED_BYTES;     // 2,621,440 B
constexpr size_t HC_FLAGS_OFF = HC_OFF + 2 * HC_SLOT_BYTES;            // Phase 0 / 1-shot flags
constexpr size_t HC_FLAGS2_OFF = HC_FLAGS_OFF + 2 * HC_MAX_ROWS * FLAG_STRIDE_U32 * 4; // Phase 1 flags (2-shot)

// Region 2: Two-Shot (Reduce-Scatter + AllGather) Prefill IPC AR (n > 64, TS_CTAS=188 = 1.0 CTA/SM on RTX PRO 6000, 17 MiB chunks = 1 exact chunk at 4352!).
// Ring-rotated PUSH in BOTH Phase 0 & Phase 1 eliminates 100% of remote PCIe reads, 3:1 RX incast, 2:1 SM imbalance, and halves barriers (4 -> 2/AR).
constexpr int TS_CTAS = 188;
constexpr int TS_THREADS = 512;
constexpr int TS_CHUNK_ELEMS = 4352 * 2048;                                        // 8,912,896 BF16 = 17 MiB/chunk (1,114,112 uint4s)
constexpr int TS_CTA_VECS = 6016;                                                  // 47 * 128 uint4s/CTA (188 * 6016 = 1,131,008 >= 1,114,112; stride_vecs=1504/3008 mult of 32)
constexpr size_t TS_RAW_BYTES = (size_t)TS_CTAS * TS_CTA_VECS * 16;                // 18,096,128 B
constexpr size_t TS_RED_BYTES = TS_RAW_BYTES;                                      // 18,096,128 B (covers world=2/4 PUSH & PULL)
constexpr size_t TS_SLOT_BYTES = TS_RAW_BYTES + TS_RED_BYTES;                      // 36,192,256 B
constexpr size_t TS_OFF = HC_FLAGS2_OFF + 2 * HC_MAX_ROWS * FLAG_STRIDE_U32 * 4;
constexpr size_t TS_FLAGS1_OFF = TS_OFF + 2 * TS_SLOT_BYTES;
constexpr size_t TS_FLAGS2_OFF = TS_FLAGS1_OFF + 2 * TS_CTAS * FLAG_STRIDE_U32 * 4;

// Region 3: Small AllGather & Rank-0-Only Fused Shard Argmax/Top-K (<= 16384 u32s = 64 KiB/rank = 128 rows * 64 u64s, 128 row flags).
constexpr int SH_MAX_U32 = 16384;
constexpr int SH_MAX_ROWS = 128;
constexpr size_t SH_RANK_BYTES = SH_MAX_U32 * 4;                                   // 32,768 B
constexpr size_t SH_SLOT_BYTES = 4 * SH_RANK_BYTES;                                // 131,072 B
constexpr size_t SH_OFF = TS_FLAGS2_OFF + 2 * TS_CTAS * FLAG_STRIDE_U32 * 4;
constexpr size_t SH_FLAGS_OFF = SH_OFF + 2 * SH_SLOT_BYTES;
constexpr size_t TOTAL_BYTES = SH_FLAGS_OFF + 2 * SH_MAX_ROWS * FLAG_STRIDE_U32 * 4; // ~72.4 MiB

// dev_seq layout (u32 indices): [0..15] Region 0, [16..271] Region 1 (4 streams * 64 rows), [272..527] Region 2 (256 CTAs), [528..591] Region 3 (64 rows).
constexpr int SEQ_HC_OFF = 16;
constexpr int SEQ_TS_OFF = 16 + 4 * HC_MAX_ROWS;
constexpr int SEQ_SH_OFF = SEQ_TS_OFF + TS_CTAS;

static __device__ __forceinline__ void ipc_grid_launch() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

static __device__ __forceinline__ void ipc_grid_wait() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

static __device__ __forceinline__ uint4 ld_cv_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

static __device__ __forceinline__ void st_cs_u4(uint4* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

static __device__ __forceinline__ void fence_acq_rel_sys() {
    asm volatile("fence.acq_rel.sys;" ::: "memory");
}

static __device__ __forceinline__ void st_rel_sys_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

static __device__ __forceinline__ uint32_t ld_acq_sys_u32(const uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}

static __device__ __forceinline__ uint4 add_u4_bf16_rank2(uint4 a, uint4 b) {
    uint4 out;
    const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&b);
    __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fa = __bfloat1622float2(pa[i]);
        const float2 fb = __bfloat1622float2(pb[i]);
        po[i] = __floats2bfloat162_rn(__fadd_rn(fa.x, fb.x), __fadd_rn(fa.y, fb.y));
    }
    return out;
}

static __device__ __forceinline__ uint4 add_u4_bf16_rank4(uint4 a, uint4 b, uint4 c, uint4 d) {
    uint4 out;
    const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&b);
    const __nv_bfloat162* pc = reinterpret_cast<const __nv_bfloat162*>(&c);
    const __nv_bfloat162* pd = reinterpret_cast<const __nv_bfloat162*>(&d);
    __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fa = __bfloat1622float2(pa[i]);
        const float2 fb = __bfloat1622float2(pb[i]);
        const float2 fc = __bfloat1622float2(pc[i]);
        const float2 fd = __bfloat1622float2(pd[i]);
        const float sx = __fadd_rn(__fadd_rn(__fadd_rn(fa.x, fb.x), fc.x), fd.x);
        const float sy = __fadd_rn(__fadd_rn(__fadd_rn(fa.y, fb.y), fc.y), fd.y);
        po[i] = __floats2bfloat162_rn(sx, sy);
    }
    return out;
}

static __device__ __forceinline__ uint4 pack_f32x8_to_bf16_u4(const float* __restrict__ src, size_t idx8) {
    const float4 a = *reinterpret_cast<const float4*>(src + idx8);
    const float4 b = *reinterpret_cast<const float4*>(src + idx8 + 4);
    uint4 packed;
    __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&packed);
    pp[0] = __floats2bfloat162_rn(a.x, a.y);
    pp[1] = __floats2bfloat162_rn(a.z, a.w);
    pp[2] = __floats2bfloat162_rn(b.x, b.y);
    pp[3] = __floats2bfloat162_rn(b.z, b.w);
    return packed;
}

static __device__ __forceinline__ uint64_t peer_at(uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3, int idx) {
    return idx == 0 ? p0 : (idx == 1 ? p1 : (idx == 2 ? p2 : p3));
}

// Split peer-flag barrier: single-warp fence.acq_rel.sys after bar.sync (7x fewer L2/PCIe drains than all-256-thread fence!).
static __device__ __forceinline__ void sync_peers_send(
    uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,
    size_t flag_byte_off, int world, int my_rank, uint32_t gen, bool need_sys_fence = false) {
    const int tid = threadIdx.x;
    __syncthreads();
    if (tid < world && tid != my_rank) {
        if (need_sys_fence) fence_acq_rel_sys();
        uint32_t* peer_flag = reinterpret_cast<uint32_t*>(peer_at(p0, p1, p2, p3, tid) + flag_byte_off) + my_rank;
        st_rel_sys_u32(peer_flag, gen);
    }
}

static __device__ __forceinline__ bool sync_peers_wait(
    uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,
    const volatile uint32_t* __restrict__ host_abort,
    size_t flag_byte_off, int world, int my_rank, uint32_t gen) {
    const int tid = threadIdx.x;
    int aborted = 0;
    if (tid < world && tid != my_rank) {
        const uint32_t* my_flag = reinterpret_cast<const uint32_t*>(peer_at(p0, p1, p2, p3, my_rank) + flag_byte_off) + tid;
        unsigned int spins = 0;
        while (ld_acq_sys_u32(my_flag) < gen) {
            ++spins;
#if __CUDA_ARCH__ >= 700
            if (spins >= 16u) __nanosleep(32u);
#endif
            if ((spins & 1023u) == 0u) {
                if (host_abort != nullptr && *host_abort != 0u) {
                    aborted = 1;
                    break;
                }
            }
        }
    }
    return !__syncthreads_or(aborted);
}

// Single-barrier peer-flag sync (skips self-flag; single-warp sys fence when need_sys_fence=true).
static __device__ __forceinline__ bool sync_peers(
    uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,
    const volatile uint32_t* __restrict__ host_abort,
    size_t flag_byte_off, int world, int my_rank, uint32_t gen, bool need_sys_fence = false) {
    sync_peers_send(p0, p1, p2, p3, flag_byte_off, world, my_rank, gen, need_sys_fence);
    return sync_peers_wait(p0, p1, p2, p3, host_abort, flag_byte_off, world, my_rank, gen);
}

static __device__ __forceinline__ uint64_t ld_cv_u64(const uint64_t* ptr) {
    uint64_t v;
    asm volatile("ld.global.cv.u64 %0, [%1];" : "=l"(v) : "l"(ptr));
    return v;
}

// Region 0 sync + reduce: supports both PUSH (local GDDR7 reads) and PULL (remote ld_cv_u4 reads).
// When self_src != nullptr (PUSH BF16), reads my_rank directly from self_src (zero self-copy).
static __device__ __forceinline__ void sync_and_reduce(
    uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,
    const volatile uint32_t* __restrict__ host_abort,
    const uint4* __restrict__ self_src, __nv_bfloat16* __restrict__ dst,
    int v0, int v1, int world, int my_rank, int push, uint32_t gen, int slot) {
    const int cta = blockIdx.x, tid = threadIdx.x;
    const size_t flag_byte_off = FLAGS_OFF + ((size_t)slot * CTAS + cta) * FLAG_STRIDE_U32 * 4;
    if (!sync_peers(p0, p1, p2, p3, host_abort, flag_byte_off, world, my_rank, gen, push != 0 && world > 1)) return;

    const size_t slot_off = (size_t)slot * SLOT_BYTES;
    const uint64_t my_base = peer_at(p0, p1, p2, p3, my_rank) + slot_off;
    const uint4* s0 = (push != 0)
        ? ((my_rank == 0 && self_src != nullptr) ? self_src : reinterpret_cast<const uint4*>(my_base + 0 * R0_RANK_BYTES))
        : reinterpret_cast<const uint4*>(p0 + slot_off + 0 * R0_RANK_BYTES);
    const uint4* s1 = (push != 0)
        ? ((my_rank == 1 && self_src != nullptr) ? self_src : reinterpret_cast<const uint4*>(my_base + 1 * R0_RANK_BYTES))
        : reinterpret_cast<const uint4*>(p1 + slot_off + 1 * R0_RANK_BYTES);
    uint4* out4 = reinterpret_cast<uint4*>(dst);
    if (world == 4) {
        const uint4* s2 = (push != 0)
            ? ((my_rank == 2 && self_src != nullptr) ? self_src : reinterpret_cast<const uint4*>(my_base + 2 * R0_RANK_BYTES))
            : reinterpret_cast<const uint4*>(p2 + slot_off + 2 * R0_RANK_BYTES);
        const uint4* s3 = (push != 0)
            ? ((my_rank == 3 && self_src != nullptr) ? self_src : reinterpret_cast<const uint4*>(my_base + 3 * R0_RANK_BYTES))
            : reinterpret_cast<const uint4*>(p3 + slot_off + 3 * R0_RANK_BYTES);
        for (int v = v0 + tid; v < v1; v += THREADS) {
            const uint4 a0 = (my_rank == 0 && (self_src != nullptr || push != 0)) ? s0[v] : ld_cv_u4(s0 + v);
            const uint4 a1 = (my_rank == 1 && (self_src != nullptr || push != 0)) ? s1[v] : ld_cv_u4(s1 + v);
            const uint4 a2 = (my_rank == 2 && (self_src != nullptr || push != 0)) ? s2[v] : ld_cv_u4(s2 + v);
            const uint4 a3 = (my_rank == 3 && (self_src != nullptr || push != 0)) ? s3[v] : ld_cv_u4(s3 + v);
            out4[v] = add_u4_bf16_rank4(a0, a1, a2, a3);
        }
    } else if (world == 2) {
        for (int v = v0 + tid; v < v1; v += THREADS) {
            const uint4 a0 = (my_rank == 0 && (self_src != nullptr || push != 0)) ? s0[v] : ld_cv_u4(s0 + v);
            const uint4 a1 = (my_rank == 1 && (self_src != nullptr || push != 0)) ? s1[v] : ld_cv_u4(s1 + v);
            out4[v] = add_u4_bf16_rank2(a0, a1);
        }
    } else {
        for (int v = v0 + tid; v < v1; v += THREADS) out4[v] = (self_src != nullptr) ? self_src[v] : ld_cv_u4(s0 + v);
    }
}

// 4-Stream Parallel Fused IPC P2P AllReduce + hc_writeback[_norm]<MODE=5, NC=8, S=4> (grid=(n,4,1), block=256).
// Stream s=0 sends peer PUSH + flags (single-warp sys fence); all 4 streams prefetch H + INJ + 32 KiB SCALE + emit PDL behind PCIe RTT!
template <bool DO_NORM = true>
static __device__ __forceinline__ void hc_wbn_scatter_and_reduce(
    uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,
    const volatile uint32_t* __restrict__ host_abort,
    uint4 my_val, int r, int s, int world, int my_rank, int push, uint32_t gen, int slot,
    const __nv_bfloat16* __restrict__ H, __nv_bfloat16* __restrict__ HOUT, float* __restrict__ PSS,
    const __nv_bfloat16* __restrict__ INJ, const float* __restrict__ SCALE,
    __nv_bfloat16* __restrict__ NORM, float eps) {
    constexpr int NC = 8, S = 4, D = NC * 256;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const size_t slot_base = HC_OFF + (size_t)slot * HC_SLOT_BYTES;
    const size_t my_row_off = slot_base + (size_t)my_rank * HC_RANK_BYTES + (size_t)r * 4096;
    const size_t flag_byte_off = HC_FLAGS_OFF + ((size_t)slot * HC_MAX_ROWS + r) * FLAG_STRIDE_U32 * 4;
    const bool use_2shot = (world == 4 && push != 0 && gridDim.y >= 20);

    if (use_2shot) {
        // Phase 0 (Parallel 3-Peer SM Reduce-Scatter PUSH): CTAs s=1,2,3 each push their 1 KiB quarter to peer (my_rank+s)&3
        // and immediately release that peer's Phase-0 flag; CTA s=0 skips TX and prefetches H/INJ/SCALE + emits PDL immediately!
        if (s > 0) {
            const int peer = (my_rank + s) & 3;
            if ((tid >> 6) == peer) {
                st_cs_u4(reinterpret_cast<uint4*>(peer_at(p0, p1, p2, p3, peer) + my_row_off) + tid, my_val);
            }
            __syncthreads();
            if (tid == 0) {
                fence_acq_rel_sys();
                uint32_t* dst_flag = reinterpret_cast<uint32_t*>(peer_at(p0, p1, p2, p3, peer) + flag_byte_off) + my_rank;
                st_rel_sys_u32(dst_flag, gen);
            }
        }
    } else if (world == 4 && push != 0) {
        // 3-Way Parallel SM PCIe PUSH (n=1..27): CTAs s=1,2,3 each push 4 KiB to peer (my_rank+s)%4 & release that peer's flag immediately!
        // CTA s=0 skips PCIe TX and immediately prefetches H/INJ/SCALE + emits PDL.
        if (s > 0) {
            const int peer = (my_rank + s) % 4;
            st_cs_u4(reinterpret_cast<uint4*>(peer_at(p0, p1, p2, p3, peer) + my_row_off) + tid, my_val);
            __syncthreads();
            if (tid == 0) {
                fence_acq_rel_sys();
                uint32_t* dst_flag = reinterpret_cast<uint32_t*>(peer_at(p0, p1, p2, p3, peer) + flag_byte_off) + my_rank;
                st_rel_sys_u32(dst_flag, gen);
            }
        }
    } else if (s == 0) {
        if (push != 0 && world > 1) {
            for (int step = 1; step < world; ++step) {
                const int peer = (my_rank + step) % world;
                st_cs_u4(reinterpret_cast<uint4*>(peer_at(p0, p1, p2, p3, peer) + my_row_off) + tid, my_val);
            }
            sync_peers_send(p0, p1, p2, p3, flag_byte_off, world, my_rank, gen, true);
        } else {
            reinterpret_cast<uint4*>(peer_at(p0, p1, p2, p3, my_rank) + my_row_off)[tid] = my_val;
            sync_peers_send(p0, p1, p2, p3, flag_byte_off, world, my_rank, gen, false);
        }
    }
    // Launch dependent qmmf_hc_act via PDL on all 4 CTAs so hc_down weights prefetch during PCIe RTT!
    if constexpr (DO_NORM) ipc_grid_launch();

    // Prefetch THIS stream's H (4 KiB), INJ, and SCALE (8 KiB -> 32 KiB across 4 CTAs) during PCIe RTT!
    const int d0 = tid * 8;
    const float inj = __bfloat162float(INJ[r * S + s]);
    const long long at = (static_cast<long long>(r) * S + s) * D + d0;
    const uint4 h4 = *reinterpret_cast<const uint4*>(H + at);
    float4 sc0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 sc1 = make_float4(0.f, 0.f, 0.f, 0.f);
    if constexpr (DO_NORM) {
        const int col = s * D + d0;
        sc0 = *reinterpret_cast<const float4*>(SCALE + col);
        sc1 = *reinterpret_cast<const float4*>(SCALE + col + 4);
    }

    const uint64_t my_base = peer_at(p0, p1, p2, p3, my_rank) + slot_base;
    uint4 reduced;
    if (use_2shot) {
        // Parallel 3-Peer Phase 1: all 4 CTAs wait on Phase 0 & reduce my_rank's quarter directly in regs (0 local red_row_off traffic, 0 local flag2 stall!);
        // CTAs s=1,2,3 each push 1 KiB reduced quarter in 3-way parallel via streaming st_cs_u4 and release their peer's flag2 immediately!
        const size_t flag2_byte_off = HC_FLAGS2_OFF + ((size_t)slot * HC_MAX_ROWS + r) * FLAG_STRIDE_U32 * 4;
        const size_t red_row_off = slot_base + HC_RAW_SLOT_BYTES + (size_t)r * 4096;
        if (!sync_peers_wait(p0, p1, p2, p3, host_abort, flag_byte_off, 4, my_rank, gen)) return;
        if ((tid >> 6) == my_rank) {
            const uint4 v0 = (my_rank == 0) ? my_val : ld_cv_u4(reinterpret_cast<const uint4*>(my_base + (size_t)0 * HC_RANK_BYTES + (size_t)r * 4096) + tid);
            const uint4 v1 = (my_rank == 1) ? my_val : ld_cv_u4(reinterpret_cast<const uint4*>(my_base + (size_t)1 * HC_RANK_BYTES + (size_t)r * 4096) + tid);
            const uint4 v2 = (my_rank == 2) ? my_val : ld_cv_u4(reinterpret_cast<const uint4*>(my_base + (size_t)2 * HC_RANK_BYTES + (size_t)r * 4096) + tid);
            const uint4 v3 = (my_rank == 3) ? my_val : ld_cv_u4(reinterpret_cast<const uint4*>(my_base + (size_t)3 * HC_RANK_BYTES + (size_t)r * 4096) + tid);
            reduced = add_u4_bf16_rank4(v0, v1, v2, v3);
            if (s > 0) {
                const int peer = (my_rank + s) & 3;
                st_cs_u4(reinterpret_cast<uint4*>(peer_at(p0, p1, p2, p3, peer) + red_row_off) + tid, reduced);
            }
        }
        if (s > 0) {
            const int peer = (my_rank + s) & 3;
            __syncthreads();
            if (tid == 0) {
                fence_acq_rel_sys();
                uint32_t* dst_flag = reinterpret_cast<uint32_t*>(peer_at(p0, p1, p2, p3, peer) + flag2_byte_off) + my_rank;
                st_rel_sys_u32(dst_flag, gen);
            }
        }
        if (!sync_peers_wait(p0, p1, p2, p3, host_abort, flag2_byte_off, 4, my_rank, gen)) return;
        if ((tid >> 6) != my_rank) {
            reduced = ld_cv_u4(reinterpret_cast<const uint4*>(peer_at(p0, p1, p2, p3, my_rank) + red_row_off) + tid);
        }
    } else {
        if (!sync_peers_wait(p0, p1, p2, p3, host_abort, flag_byte_off, world, my_rank, gen)) return;
        if (world == 4) {
            uint4 v0, v1, v2, v3;
            if (push != 0) {
                v0 = (my_rank == 0) ? my_val : ld_cv_u4(reinterpret_cast<const uint4*>(my_base + (size_t)0 * HC_RANK_BYTES + (size_t)r * 4096) + tid);
                v1 = (my_rank == 1) ? my_val : ld_cv_u4(reinterpret_cast<const uint4*>(my_base + (size_t)1 * HC_RANK_BYTES + (size_t)r * 4096) + tid);
                v2 = (my_rank == 2) ? my_val : ld_cv_u4(reinterpret_cast<const uint4*>(my_base + (size_t)2 * HC_RANK_BYTES + (size_t)r * 4096) + tid);
                v3 = (my_rank == 3) ? my_val : ld_cv_u4(reinterpret_cast<const uint4*>(my_base + (size_t)3 * HC_RANK_BYTES + (size_t)r * 4096) + tid);
            } else {
                v0 = (my_rank == 0) ? my_val : ld_cv_u4(reinterpret_cast<const uint4*>(p0 + slot_base + (size_t)0 * HC_RANK_BYTES + (size_t)r * 4096) + tid);
                v1 = (my_rank == 1) ? my_val : ld_cv_u4(reinterpret_cast<const uint4*>(p1 + slot_base + (size_t)1 * HC_RANK_BYTES + (size_t)r * 4096) + tid);
                v2 = (my_rank == 2) ? my_val : ld_cv_u4(reinterpret_cast<const uint4*>(p2 + slot_base + (size_t)2 * HC_RANK_BYTES + (size_t)r * 4096) + tid);
                v3 = (my_rank == 3) ? my_val : ld_cv_u4(reinterpret_cast<const uint4*>(p3 + slot_base + (size_t)3 * HC_RANK_BYTES + (size_t)r * 4096) + tid);
            }
            reduced = add_u4_bf16_rank4(v0, v1, v2, v3);
        } else if (world == 2) {
            uint4 v0, v1;
            if (push != 0) {
                v0 = (my_rank == 0) ? my_val : ld_cv_u4(reinterpret_cast<const uint4*>(my_base + (size_t)0 * HC_RANK_BYTES + (size_t)r * 4096) + tid);
                v1 = (my_rank == 1) ? my_val : ld_cv_u4(reinterpret_cast<const uint4*>(my_base + (size_t)1 * HC_RANK_BYTES + (size_t)r * 4096) + tid);
            } else {
                v0 = (my_rank == 0) ? my_val : ld_cv_u4(reinterpret_cast<const uint4*>(p0 + slot_base + (size_t)0 * HC_RANK_BYTES + (size_t)r * 4096) + tid);
                v1 = (my_rank == 1) ? my_val : ld_cv_u4(reinterpret_cast<const uint4*>(p1 + slot_base + (size_t)1 * HC_RANK_BYTES + (size_t)r * 4096) + tid);
            }
            reduced = add_u4_bf16_rank2(v0, v1);
        } else {
            reduced = my_val;
        }
    }

    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&reduced);
    const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&h4);
    uint4 hout4;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&hout4);
    float hv[8];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 bf = __bfloat1622float2(bp[k]);
        const float2 hf = __bfloat1622float2(hp[k]);
        const float v0 = __bfloat162float(__float2bfloat16_rn(__fmaf_rn(bf.x, inj, hf.x)));
        const float v1 = __bfloat162float(__float2bfloat16_rn(__fmaf_rn(bf.y, inj, hf.y)));
        if constexpr (DO_NORM) {
            hv[2 * k] = v0;
            hv[2 * k + 1] = v1;
            ss = __fadd_rn(ss, __fadd_rn(__fmul_rn(v0, v0), __fmul_rn(v1, v1)));
        }
        op[k] = __floats2bfloat162_rn(v0, v1);
    }
    *reinterpret_cast<uint4*>(HOUT + at) = hout4;
    if constexpr (!DO_NORM) return;

    __shared__ float pss_s[NC];
    __shared__ float rinv_s;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, off));
    if (lane == 0) {
        pss_s[warp] = ss;
        if (PSS != nullptr) PSS[(static_cast<long long>(r) * NC + warp) * S + s] = ss;
    }
    __syncthreads();
    if (tid == 0) {
        float all = 0.0f;
#pragma unroll
        for (int c = 0; c < NC; ++c) all = __fadd_rn(all, pss_s[c]);
        rinv_s = __frsqrt_rn(__fadd_rn(__fmul_rn(all, 1.0f / static_cast<float>(D)), eps));
    }
    __syncthreads();
    const float rv = rinv_s;
    const float sc[8] = {sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w};
    uint4 n4;
    __nv_bfloat162* np = reinterpret_cast<__nv_bfloat162*>(&n4);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        np[k] = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(hv[2 * k], rv), sc[2 * k]),
                                      __fmul_rn(__fmul_rn(hv[2 * k + 1], rv), sc[2 * k + 1]));
    }
    *reinterpret_cast<uint4*>(NORM + static_cast<long long>(r) * S * D + s * D + d0) = n4;
}

// Warp-local hc_writeback<MODE=5, NC=8, S=4> for 1 aligned 256-BF16 chunk (32 uint4s = 1 full warp, 0 SMEM, 0 sync).
static __device__ __forceinline__ void hc_wb_warp_u4(
    int abs_vec, uint4 reduced,
    const __nv_bfloat16* __restrict__ H, __nv_bfloat16* __restrict__ HOUT,
    float* __restrict__ PSS, const __nv_bfloat16* __restrict__ INJ) {
    constexpr int NC = 8, S = 4, D = 2048;
    const int lane = threadIdx.x & 31;
    const int chunk_idx = abs_vec >> 5;  // 32 uint4s = 256 BF16 = 1 NC chunk
    const int r = chunk_idx >> 3;        // 8 chunks per row (D=2048)
    const int c = chunk_idx & 7;
    const int d0 = c * 256 + lane * 8;
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&reduced);
#pragma unroll 1
    for (int s = 0; s < S; ++s) {
        const float inj = __bfloat162float(INJ[r * S + s]);
        const long long at = (static_cast<long long>(r) * S + s) * D + d0;
        const uint4 h4 = *reinterpret_cast<const uint4*>(H + at);
        const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&h4);
        uint4 hout4;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&hout4);
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 bf = __bfloat1622float2(bp[k]);
            const float2 hf = __bfloat1622float2(hp[k]);
            const float v0 = __bfloat162float(__float2bfloat16_rn(__fmaf_rn(bf.x, inj, hf.x)));
            const float v1 = __bfloat162float(__float2bfloat16_rn(__fmaf_rn(bf.y, inj, hf.y)));
            op[k] = __floats2bfloat162_rn(v0, v1);
            ss = __fadd_rn(ss, __fadd_rn(__fmul_rn(v0, v0), __fmul_rn(v1, v1)));
        }
        *reinterpret_cast<uint4*>(HOUT + at) = hout4;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, off));
        if (lane == 0 && PSS != nullptr) PSS[(static_cast<long long>(r) * NC + c) * S + s] = ss;
    }
}

// Two-Shot (Reduce-Scatter + AllGather) chunked IPC P2P AllReduce for n > 64 prefill (grid=(active_ctas<=256,1,1), block=256).
// Ring-rotated PUSH in BOTH Phase 0 and Phase 1 eliminates 3:1 PCIe RX incast; 17 MiB chunks give 1 exact chunk (2 barriers) at 4352!
// FUSE_HC_WB=true fuses hc_writeback<5,8,4> directly in registers (0 s.branch traffic, 25% writeback overlapped behind f2 RTT!).
template <bool FROM_F32, bool FUSE_HC_WB = false>
static __device__ __forceinline__ void two_shot_ar(
    uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,
    uint32_t* __restrict__ dev_seq, const volatile uint32_t* __restrict__ host_abort,
    const void* __restrict__ src_void, __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ H, __nv_bfloat16* __restrict__ HOUT,
    float* __restrict__ PSS, const __nv_bfloat16* __restrict__ INJ,
    int count, int world, int my_rank, int push) {
    const int cta = blockIdx.x, n_ctas = gridDim.x, tid = threadIdx.x;
    const int total_vecs = count >> 3;
    constexpr int CHUNK_VECS = TS_CHUNK_ELEMS >> 3;         // 1,114,112 uint4s = 17 MiB
    constexpr int CTA_VECS = TS_CTA_VECS;                   // 6,016 uint4s/CTA (47 * 128; stride_vecs = 1504/3008 mult of 32)
    uint32_t* seq_ptr = dev_seq + SEQ_TS_OFF + cta;
    __shared__ uint32_t s_gen;

    const float* src_f = reinterpret_cast<const float*>(src_void);
    const uint4* src4 = reinterpret_cast<const uint4*>(src_void);
    const uint64_t my_ptr = peer_at(p0, p1, p2, p3, my_rank);
    const size_t stride_vecs = (world == 4) ? (size_t)(CTA_VECS / 4) : (size_t)(CTA_VECS / 2);

    for (int base = 0; base < total_vecs; base += CHUNK_VECS) {
        if (tid == 0) {
            const uint32_t g = *seq_ptr + 1u;
            *seq_ptr = g;
            s_gen = g;
        }
        __syncthreads();
        if (base == 0) ipc_grid_wait();
        const uint32_t gen = s_gen;
        const int slot = (int)(gen & 1u);
        const int nvec = min(CHUNK_VECS, total_vecs - base);
        // Align per and sub_per to 32 uint4s (1 warp = 256 BF16 = 1 HC chunk) when FUSE_HC_WB is enabled.
        const int raw_per = (nvec + n_ctas - 1) / n_ctas;
        const int per = FUSE_HC_WB ? ((raw_per + 31) & ~31) : raw_per;
        const int v0 = min(nvec, cta * per), v1 = min(nvec, v0 + per);
        const int my_count = max(0, v1 - v0);
        const int raw_sub = (my_count + world - 1) / world;
        const int sub_per = FUSE_HC_WB ? ((raw_sub + 31) & ~31) : raw_sub;
        const int sv0 = min(v1, v0 + my_rank * sub_per);
        const int sv1 = min(v1, sv0 + sub_per);

        const size_t raw_off = TS_OFF + (size_t)slot * TS_SLOT_BYTES;
        const size_t red_off = raw_off + TS_RAW_BYTES;
        const size_t f1_off = TS_FLAGS1_OFF + ((size_t)slot * TS_CTAS + cta) * FLAG_STRIDE_U32 * 4;
        const size_t f2_off = TS_FLAGS2_OFF + ((size_t)slot * TS_CTAS + cta) * FLAG_STRIDE_U32 * 4;
        uint4* dst4 = FUSE_HC_WB ? nullptr : (reinterpret_cast<uint4*>(dst) + base);

        if (push != 0 && world > 1) {
            // Phase 0 (Ring-Rotated Direct Scatter PUSH): 1:1 bijection per step eliminates 3:1 PCIe RX incast!
            const size_t my_send_off = ((size_t)my_rank * TS_CTAS + cta) * stride_vecs;
            for (int step = 1; step < world; ++step) {
                const int peer = (my_rank + step) % world;
                const int pv0 = min(v1, v0 + peer * sub_per);
                const int pv1 = min(v1, pv0 + sub_per);
                uint4* peer_raw = reinterpret_cast<uint4*>(peer_at(p0, p1, p2, p3, peer) + raw_off) + my_send_off;
                if constexpr (FROM_F32) {
                    for (int v = pv0 + tid; v < pv1; v += TS_THREADS) {
                        st_cs_u4(peer_raw + (v - pv0), pack_f32x8_to_bf16_u4(src_f, (size_t)(base + v) * 8));
                    }
                } else {
                    for (int v = pv0 + tid; v < pv1; v += TS_THREADS) {
                        st_cs_u4(peer_raw + (v - pv0), src4[base + v]);
                    }
                }
            }
            if (!sync_peers(p0, p1, p2, p3, host_abort, f1_off, world, my_rank, gen, true)) return;

            // Phase 1a (Local GDDR7 Reduce into L2-hot pr_self) + Phase 1b (Ring-Rotated Broadcast PUSH: 1:1 bijection & full PCIe write-combining!).
            const uint4* local_raw = reinterpret_cast<const uint4*>(my_ptr + raw_off);
            uint4* pr_self = reinterpret_cast<uint4*>(my_ptr + red_off) + my_send_off;
            if (world == 4) {
                const uint4* r0 = local_raw + ((size_t)0 * TS_CTAS + cta) * stride_vecs;
                const uint4* r1 = local_raw + ((size_t)1 * TS_CTAS + cta) * stride_vecs;
                const uint4* r2 = local_raw + ((size_t)2 * TS_CTAS + cta) * stride_vecs;
                const uint4* r3 = local_raw + ((size_t)3 * TS_CTAS + cta) * stride_vecs;
                // Phase 1a (Local GDDR7 Reduce + step=1 in regs -> L2-hot pr_self) + Phase 1b (outer-loop step=2,3 -> strict 1:1 ring bijection, 0 3:1 RX incast!).
                const int peer1 = (my_rank + 1) & 3;
                uint4* pr_p1 = reinterpret_cast<uint4*>(peer_at(p0, p1, p2, p3, peer1) + red_off) + my_send_off;
                for (int v = sv0 + tid; v < sv1; v += TS_THREADS) {
                    const int idx = v - sv0;
                    const uint4 self_v = FROM_F32 ? pack_f32x8_to_bf16_u4(src_f, (size_t)(base + v) * 8) : src4[base + v];
                    const uint4 a0 = (my_rank == 0) ? self_v : ld_cv_u4(r0 + idx);
                    const uint4 a1 = (my_rank == 1) ? self_v : ld_cv_u4(r1 + idx);
                    const uint4 a2 = (my_rank == 2) ? self_v : ld_cv_u4(r2 + idx);
                    const uint4 a3 = (my_rank == 3) ? self_v : ld_cv_u4(r3 + idx);
                    const uint4 s = add_u4_bf16_rank4(a0, a1, a2, a3);
                    pr_self[idx] = s;
                    if constexpr (!FUSE_HC_WB) dst4[v] = s;
                    st_cs_u4(pr_p1 + idx, s);
                }
                for (int step = 2; step < 4; ++step) {
                    const int peer = (my_rank + step) & 3;
                    uint4* pr_peer = reinterpret_cast<uint4*>(peer_at(p0, p1, p2, p3, peer) + red_off) + my_send_off;
                    for (int v = sv0 + tid; v < sv1; v += TS_THREADS) {
                        const int idx = v - sv0;
                        st_cs_u4(pr_peer + idx, pr_self[idx]);
                    }
                }
            } else if (world == 2) {
                const uint4* r0 = local_raw + ((size_t)0 * TS_CTAS + cta) * stride_vecs;
                const uint4* r1 = local_raw + ((size_t)1 * TS_CTAS + cta) * stride_vecs;
                uint4* pr_other = reinterpret_cast<uint4*>(peer_at(p0, p1, p2, p3, 1 - my_rank) + red_off) + my_send_off;
                for (int v = sv0 + tid; v < sv1; v += TS_THREADS) {
                    const int idx = v - sv0;
                    const uint4 self_v = FROM_F32 ? pack_f32x8_to_bf16_u4(src_f, (size_t)(base + v) * 8) : src4[base + v];
                    const uint4 a0 = (my_rank == 0) ? self_v : ld_cv_u4(r0 + idx);
                    const uint4 a1 = (my_rank == 1) ? self_v : ld_cv_u4(r1 + idx);
                    const uint4 s = add_u4_bf16_rank2(a0, a1);
                    st_cs_u4(pr_other + idx, s);
                    if constexpr (FUSE_HC_WB) {
                        pr_self[idx] = s;
                    } else {
                        dst4[v] = s;
                    }
                }
            }
            if constexpr (FUSE_HC_WB) {
                // Send f2 peer flags (with single-warp sys fence), then overlap our own 1/world hc_writeback behind PCIe RTT!
                sync_peers_send(p0, p1, p2, p3, f2_off, world, my_rank, gen, true);
                for (int v = sv0 + tid; v < sv1; v += TS_THREADS) {
                    hc_wb_warp_u4(base + v, pr_self[v - sv0], H, HOUT, PSS, INJ);
                }
                if (!sync_peers_wait(p0, p1, p2, p3, host_abort, f2_off, world, my_rank, gen)) return;
                if (base + CHUNK_VECS >= total_vecs) ipc_grid_launch();
            } else {
                if (!sync_peers(p0, p1, p2, p3, host_abort, f2_off, world, my_rank, gen, true)) return;
            }

            // Phase 2 (Local GDDR7 AllGather Copy / Fused hc_writeback): read remote reduced slices from local GDDR7.
            const uint4* local_red = reinterpret_cast<const uint4*>(my_ptr + red_off);
            for (int step = 1; step < world; ++step) {
                const int peer = (my_rank + step) % world;
                const int pv0 = min(v1, v0 + peer * sub_per);
                const int pv1 = min(v1, pv0 + sub_per);
                const uint4* peer_red = local_red + ((size_t)peer * TS_CTAS + cta) * stride_vecs;
                if constexpr (FUSE_HC_WB) {
                    for (int v = pv0 + tid; v < pv1; v += TS_THREADS) {
                        hc_wb_warp_u4(base + v, ld_cv_u4(peer_red + (v - pv0)), H, HOUT, PSS, INJ);
                    }
                } else {
                    for (int v = pv0 + tid; v < pv1; v += TS_THREADS) dst4[v] = ld_cv_u4(peer_red + (v - pv0));
                }
            }
            continue;
        }

        // PULL fallback (TF_FLASHNEXT_IPC_PUSH=0): remote ld_cv_u4 reads in Phase 1 and Phase 2.
        uint4* my_raw = reinterpret_cast<uint4*>(my_ptr + raw_off);
        if constexpr (FROM_F32) {
            for (int v = v0 + tid; v < v1; v += TS_THREADS) {
                my_raw[v] = pack_f32x8_to_bf16_u4(src_f, (size_t)(base + v) * 8);
            }
        } else {
            for (int v = v0 + tid; v < v1; v += TS_THREADS) my_raw[v] = src4[base + v];
        }
        if (!sync_peers(p0, p1, p2, p3, host_abort, f1_off, world, my_rank, gen)) return;

        const uint4* r0 = reinterpret_cast<const uint4*>(p0 + raw_off);
        const uint4* r1 = reinterpret_cast<const uint4*>(p1 + raw_off);
        uint4* my_red = reinterpret_cast<uint4*>(my_ptr + red_off) + (size_t)cta * stride_vecs;
        if (world == 4) {
            const uint4* r2 = reinterpret_cast<const uint4*>(p2 + raw_off);
            const uint4* r3 = reinterpret_cast<const uint4*>(p3 + raw_off);
            for (int v = sv0 + tid; v < sv1; v += TS_THREADS) {
                const uint4 s = add_u4_bf16_rank4(ld_cv_u4(r0 + v), ld_cv_u4(r1 + v), ld_cv_u4(r2 + v), ld_cv_u4(r3 + v));
                my_red[v - sv0] = s;
                if constexpr (FUSE_HC_WB) hc_wb_warp_u4(base + v, s, H, HOUT, PSS, INJ);
                else dst4[v] = s;
            }
        } else if (world == 2) {
            for (int v = sv0 + tid; v < sv1; v += TS_THREADS) {
                const uint4 s = add_u4_bf16_rank2(ld_cv_u4(r0 + v), ld_cv_u4(r1 + v));
                my_red[v - sv0] = s;
                if constexpr (FUSE_HC_WB) hc_wb_warp_u4(base + v, s, H, HOUT, PSS, INJ);
                else dst4[v] = s;
            }
        }
        if (!sync_peers(p0, p1, p2, p3, host_abort, f2_off, world, my_rank, gen)) return;

        const size_t red_cta_off = (size_t)cta * stride_vecs;
        for (int step = 1; step < world; ++step) {
            const int peer = (my_rank + step) % world;
            const int pv0 = min(v1, v0 + peer * sub_per);
            const int pv1 = min(v1, pv0 + sub_per);
            const uint4* peer_red = reinterpret_cast<const uint4*>(peer_at(p0, p1, p2, p3, peer) + red_off) + red_cta_off;
            if constexpr (FUSE_HC_WB) {
                for (int v = pv0 + tid; v < pv1; v += TS_THREADS) {
                    hc_wb_warp_u4(base + v, ld_cv_u4(peer_red + (v - pv0)), H, HOUT, PSS, INJ);
                }
            } else {
                for (int v = pv0 + tid; v < pv1; v += TS_THREADS) dst4[v] = ld_cv_u4(peer_red + (v - pv0));
            }
        }
    }
}

}  // namespace fn_ipc

// In-place or out-of-place BF16 One-Shot IPC P2P AllReduce (grid = (16,1,1), block = (128,1,1), PUSH + PULL).
extern "C" __global__ void __launch_bounds__(fn_ipc::THREADS)
fn_ipc_ar_bf16(uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,
               uint32_t* __restrict__ dev_seq, const volatile uint32_t* __restrict__ host_abort,
               const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
               int count, int world, int my_rank, int push) {
    using namespace fn_ipc;
    const int cta = blockIdx.x, tid = threadIdx.x;
    __shared__ uint32_t s_gen;
    if (tid == 0) {
        const uint32_t g = dev_seq[cta] + 1u;
        dev_seq[cta] = g;
        s_gen = g;
    }
    __syncthreads();
    ipc_grid_wait();
    const uint32_t gen = s_gen;
    const int slot = (int)(gen & 1u);
    const int nvec = count >> 3;
    const int per = (nvec + CTAS - 1) / CTAS;
    const int v0 = cta * per, v1 = min(nvec, v0 + per);
    const uint4* in4 = reinterpret_cast<const uint4*>(src);
    const size_t my_off = (size_t)slot * SLOT_BYTES + (size_t)my_rank * R0_RANK_BYTES;
    if (push != 0 && world > 1) {
        for (int v = v0 + tid; v < v1; v += THREADS) {
            const uint4 val = in4[v];
            for (int step = 1; step < world; ++step) {
                const int peer = (my_rank + step) % world;
                st_cs_u4(reinterpret_cast<uint4*>(peer_at(p0, p1, p2, p3, peer) + my_off) + v, val);
            }
        }
        sync_and_reduce(p0, p1, p2, p3, host_abort, in4, dst, v0, v1, world, my_rank, push, gen, slot);
    } else {
        uint4* my4 = reinterpret_cast<uint4*>(peer_at(p0, p1, p2, p3, my_rank) + my_off);
        for (int v = v0 + tid; v < v1; v += THREADS) my4[v] = in4[v];
        sync_and_reduce(p0, p1, p2, p3, host_abort, nullptr, dst, v0, v1, world, my_rank, 0, gen, slot);
    }
}

// Fused FP32 -> BF16 cast + One-Shot IPC P2P AllReduce (PUSH + PULL).
extern "C" __global__ void __launch_bounds__(fn_ipc::THREADS)
fn_ipc_ar_f32_to_bf16(uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,
                      uint32_t* __restrict__ dev_seq, const volatile uint32_t* __restrict__ host_abort,
                      const float* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                      int count, int world, int my_rank, int push) {
    using namespace fn_ipc;
    const int cta = blockIdx.x, tid = threadIdx.x;
    __shared__ uint32_t s_gen;
    if (tid == 0) {
        const uint32_t g = dev_seq[cta] + 1u;
        dev_seq[cta] = g;
        s_gen = g;
    }
    __syncthreads();
    ipc_grid_wait();
    const uint32_t gen = s_gen;
    const int slot = (int)(gen & 1u);
    const int nvec = count >> 3;
    const int per = (nvec + CTAS - 1) / CTAS;
    const int v0 = cta * per, v1 = min(nvec, v0 + per);
    const size_t my_off = (size_t)slot * SLOT_BYTES + (size_t)my_rank * R0_RANK_BYTES;
    uint4* my4 = reinterpret_cast<uint4*>(peer_at(p0, p1, p2, p3, my_rank) + my_off);
    for (int v = v0 + tid; v < v1; v += THREADS) {
        const uint4 packed = pack_f32x8_to_bf16_u4(src, (size_t)v * 8);
        my4[v] = packed;
        if (push != 0 && world > 1) {
            for (int step = 1; step < world; ++step) {
                const int peer = (my_rank + step) % world;
                st_cs_u4(reinterpret_cast<uint4*>(peer_at(p0, p1, p2, p3, peer) + my_off) + v, packed);
            }
        }
    }
    sync_and_reduce(p0, p1, p2, p3, host_abort, nullptr, dst, v0, v1, world, my_rank, push, gen, slot);
}

// Fused (moe_f32 + shared_out * w) -> BF16 + One-Shot IPC P2P AllReduce (PUSH + PULL, Layer 0 MoE & fallback).
extern "C" __global__ void __launch_bounds__(fn_ipc::THREADS)
fn_ipc_ar_shared_to_bf16(uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,
                         uint32_t* __restrict__ dev_seq, const volatile uint32_t* __restrict__ host_abort,
                         const float* __restrict__ moe_f32, const float* __restrict__ shared_out,
                         const float* __restrict__ wts, __nv_bfloat16* __restrict__ dst,
                         int n, int dims, int slots, int world, int my_rank, int push) {
    using namespace fn_ipc;
    const int cta = blockIdx.x, tid = threadIdx.x;
    __shared__ uint32_t s_gen;
    if (tid == 0) {
        const uint32_t g = dev_seq[cta] + 1u;
        dev_seq[cta] = g;
        s_gen = g;
    }
    __syncthreads();
    ipc_grid_wait();
    const uint32_t gen = s_gen;
    const int slot = (int)(gen & 1u);
    const int count = n * dims;
    const int nvec = count >> 3;
    const int per = (nvec + CTAS - 1) / CTAS;
    const int v0 = cta * per, v1 = min(nvec, v0 + per);
    const size_t my_off = (size_t)slot * SLOT_BYTES + (size_t)my_rank * R0_RANK_BYTES;
    uint4* my4 = reinterpret_cast<uint4*>(peer_at(p0, p1, p2, p3, my_rank) + my_off);
    const int vecs_per_row = dims >> 3;
    const bool pow2 = (vecs_per_row == 256);
    for (int v = v0 + tid; v < v1; v += THREADS) {
        const int r = pow2 ? (v >> 8) : (v / vecs_per_row);
        const float w = __ldg(wts + (size_t)r * slots + (slots - 1));
        const float4 m0 = *reinterpret_cast<const float4*>(moe_f32 + (size_t)v * 8);
        const float4 m1 = *reinterpret_cast<const float4*>(moe_f32 + (size_t)v * 8 + 4);
        const float4 s0 = *reinterpret_cast<const float4*>(shared_out + (size_t)v * 8);
        const float4 s1 = *reinterpret_cast<const float4*>(shared_out + (size_t)v * 8 + 4);
        uint4 packed;
        __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&packed);
        pp[0] = __floats2bfloat162_rn(__fmaf_rn(s0.x, w, m0.x), __fmaf_rn(s0.y, w, m0.y));
        pp[1] = __floats2bfloat162_rn(__fmaf_rn(s0.z, w, m0.z), __fmaf_rn(s0.w, w, m0.w));
        pp[2] = __floats2bfloat162_rn(__fmaf_rn(s1.x, w, m1.x), __fmaf_rn(s1.y, w, m1.y));
        pp[3] = __floats2bfloat162_rn(__fmaf_rn(s1.z, w, m1.z), __fmaf_rn(s1.w, w, m1.w));
        my4[v] = packed;
        if (push != 0 && world > 1) {
            for (int step = 1; step < world; ++step) {
                const int peer = (my_rank + step) % world;
                st_cs_u4(reinterpret_cast<uint4*>(peer_at(p0, p1, p2, p3, peer) + my_off) + v, packed);
            }
        }
    }
    sync_and_reduce(p0, p1, p2, p3, host_abort, nullptr, dst, v0, v1, world, my_rank, push, gen, slot);
}

// 4-Stream Fused IPC P2P AllReduce (BF16) + hc_writeback_norm<5,8,4> (grid=(n,4,1), block=256, n<=64).
extern "C" __global__ void __launch_bounds__(256)
fn_ipc_ar_hc_wbn_bf16(uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,
                      uint32_t* __restrict__ dev_seq, const volatile uint32_t* __restrict__ host_abort,
                      const __nv_bfloat16* __restrict__ H, __nv_bfloat16* __restrict__ HOUT,
                      float* __restrict__ PSS, const __nv_bfloat16* __restrict__ BR,
                      const __nv_bfloat16* __restrict__ INJ, const float* __restrict__ SCALE,
                      __nv_bfloat16* __restrict__ NORM, float eps, int world, int my_rank, int push) {
    using namespace fn_ipc;
    const int s = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    __shared__ uint32_t s_gen;
    if (tid == 0) {
        const uint32_t g = dev_seq[SEQ_HC_OFF + r * 4 + s] + 1u;
        dev_seq[SEQ_HC_OFF + r * 4 + s] = g;
        s_gen = g;
    }
    __syncthreads();
    const uint32_t gen = s_gen;
    const int slot = (int)(gen & 1u);
    ipc_grid_wait();
    const bool use_2shot = (world == 4 && push != 0 && gridDim.y >= 20);
    uint4 my_val = make_uint4(0u, 0u, 0u, 0u);
    if (!use_2shot || ((tid >> 6) == ((my_rank + s) & 3)) || ((tid >> 6) == my_rank)) {
        my_val = reinterpret_cast<const uint4*>(BR + (size_t)r * 2048)[tid];
    }
    hc_wbn_scatter_and_reduce<true>(p0, p1, p2, p3, host_abort, my_val, r, s, world, my_rank, push, gen, slot, H, HOUT, PSS, INJ, SCALE, NORM, eps);
}

// 4-Stream Fused FP32->BF16 + IPC P2P AllReduce + hc_writeback_norm<5,8,4> (grid=(n,4,1), block=256, n<=128).
extern "C" __global__ void __launch_bounds__(256)
fn_ipc_ar_hc_wbn_f32(uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,
                     uint32_t* __restrict__ dev_seq, const volatile uint32_t* __restrict__ host_abort,
                     const __nv_bfloat16* __restrict__ H, __nv_bfloat16* __restrict__ HOUT,
                     float* __restrict__ PSS, const float* __restrict__ MOE_F32,
                     const __nv_bfloat16* __restrict__ INJ, const float* __restrict__ SCALE,
                     __nv_bfloat16* __restrict__ NORM, float eps, int world, int my_rank, int push) {
    using namespace fn_ipc;
    const int s = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    __shared__ uint32_t s_gen;
    if (tid == 0) {
        const uint32_t g = dev_seq[SEQ_HC_OFF + r * 4 + s] + 1u;
        dev_seq[SEQ_HC_OFF + r * 4 + s] = g;
        s_gen = g;
    }
    __syncthreads();
    const uint32_t gen = s_gen;
    const int slot = (int)(gen & 1u);
    ipc_grid_wait();
    const bool use_2shot = (world == 4 && push != 0 && gridDim.y >= 20);
    uint4 my_val = make_uint4(0u, 0u, 0u, 0u);
    if (!use_2shot || ((tid >> 6) == ((my_rank + s) & 3)) || ((tid >> 6) == my_rank)) {
        my_val = pack_f32x8_to_bf16_u4(MOE_F32, (size_t)r * 2048 + (size_t)tid * 8);
    }
    hc_wbn_scatter_and_reduce<true>(p0, p1, p2, p3, host_abort, my_val, r, s, world, my_rank, push, gen, slot, H, HOUT, PSS, INJ, SCALE, NORM, eps);
}

// 4-Stream Fused (moe_f32 + shared_out * w)->BF16 + IPC P2P AllReduce + hc_writeback_norm<5,8,4> (grid=(n,4,1), block=256, n<=128).
extern "C" __global__ void __launch_bounds__(256)
fn_ipc_ar_hc_wbn_shared(uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,
                        uint32_t* __restrict__ dev_seq, const volatile uint32_t* __restrict__ host_abort,
                        const __nv_bfloat16* __restrict__ H, __nv_bfloat16* __restrict__ HOUT,
                        float* __restrict__ PSS, const float* __restrict__ MOE_F32,
                        const float* __restrict__ SHARED_OUT, const float* __restrict__ WTS, int slots,
                        const __nv_bfloat16* __restrict__ INJ, const float* __restrict__ SCALE,
                        __nv_bfloat16* __restrict__ NORM, float eps, int world, int my_rank, int push) {
    using namespace fn_ipc;
    const int s = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    __shared__ uint32_t s_gen;
    if (tid == 0) {
        const uint32_t g = dev_seq[SEQ_HC_OFF + r * 4 + s] + 1u;
        dev_seq[SEQ_HC_OFF + r * 4 + s] = g;
        s_gen = g;
    }
    __syncthreads();
    const uint32_t gen = s_gen;
    const int slot = (int)(gen & 1u);
    ipc_grid_wait();
    const bool use_2shot = (world == 4 && push != 0 && gridDim.y >= 20);
    uint4 my_val = make_uint4(0u, 0u, 0u, 0u);
    if (!use_2shot || ((tid >> 6) == ((my_rank + s) & 3)) || ((tid >> 6) == my_rank)) {
        const float w = __ldg(WTS + (size_t)r * slots + (slots - 1));
        const size_t off = (size_t)r * 2048 + (size_t)tid * 8;
        const float4 m0 = *reinterpret_cast<const float4*>(MOE_F32 + off);
        const float4 m1 = *reinterpret_cast<const float4*>(MOE_F32 + off + 4);
        const float4 s0 = *reinterpret_cast<const float4*>(SHARED_OUT + off);
        const float4 s1 = *reinterpret_cast<const float4*>(SHARED_OUT + off + 4);
        __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&my_val);
        pp[0] = __floats2bfloat162_rn(__fmaf_rn(s0.x, w, m0.x), __fmaf_rn(s0.y, w, m0.y));
        pp[1] = __floats2bfloat162_rn(__fmaf_rn(s0.z, w, m0.z), __fmaf_rn(s0.w, w, m0.w));
        pp[2] = __floats2bfloat162_rn(__fmaf_rn(s1.x, w, m1.x), __fmaf_rn(s1.y, w, m1.y));
        pp[3] = __floats2bfloat162_rn(__fmaf_rn(s1.z, w, m1.z), __fmaf_rn(s1.w, w, m1.w));
    }
    hc_wbn_scatter_and_reduce<true>(p0, p1, p2, p3, host_abort, my_val, r, s, world, my_rank, push, gen, slot, H, HOUT, PSS, INJ, SCALE, NORM, eps);
}

// Layer 0 MoE: 4-Stream Fused (moe_f32 + shared_out * w)->BF16 + IPC P2P AllReduce + hc_writeback (no PSS/norm, grid=(n,4,1), block=256).
extern "C" __global__ void __launch_bounds__(256)
fn_ipc_ar_hc_wb_shared(uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,
                       uint32_t* __restrict__ dev_seq, const volatile uint32_t* __restrict__ host_abort,
                       const __nv_bfloat16* __restrict__ H, __nv_bfloat16* __restrict__ HOUT,
                       const float* __restrict__ MOE_F32, const float* __restrict__ SHARED_OUT,
                       const float* __restrict__ WTS, int slots, const __nv_bfloat16* __restrict__ INJ,
                       int world, int my_rank, int push) {
    using namespace fn_ipc;
    const int s = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    __shared__ uint32_t s_gen;
    if (tid == 0) {
        const uint32_t g = dev_seq[SEQ_HC_OFF + r * 4 + s] + 1u;
        dev_seq[SEQ_HC_OFF + r * 4 + s] = g;
        s_gen = g;
    }
    __syncthreads();
    const uint32_t gen = s_gen;
    const int slot = (int)(gen & 1u);
    ipc_grid_wait();
    const bool use_2shot = (world == 4 && push != 0 && gridDim.y >= 20);
    uint4 my_val = make_uint4(0u, 0u, 0u, 0u);
    if (!use_2shot || ((tid >> 6) == ((my_rank + s) & 3)) || ((tid >> 6) == my_rank)) {
        const float w = __ldg(WTS + (size_t)r * slots + (slots - 1));
        const size_t off = (size_t)r * 2048 + (size_t)tid * 8;
        const float4 m0 = *reinterpret_cast<const float4*>(MOE_F32 + off);
        const float4 m1 = *reinterpret_cast<const float4*>(MOE_F32 + off + 4);
        const float4 s0 = *reinterpret_cast<const float4*>(SHARED_OUT + off);
        const float4 s1 = *reinterpret_cast<const float4*>(SHARED_OUT + off + 4);
        __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&my_val);
        pp[0] = __floats2bfloat162_rn(__fmaf_rn(s0.x, w, m0.x), __fmaf_rn(s0.y, w, m0.y));
        pp[1] = __floats2bfloat162_rn(__fmaf_rn(s0.z, w, m0.z), __fmaf_rn(s0.w, w, m0.w));
        pp[2] = __floats2bfloat162_rn(__fmaf_rn(s1.x, w, m1.x), __fmaf_rn(s1.y, w, m1.y));
        pp[3] = __floats2bfloat162_rn(__fmaf_rn(s1.z, w, m1.z), __fmaf_rn(s1.w, w, m1.w));
    }
    hc_wbn_scatter_and_reduce<false>(p0, p1, p2, p3, host_abort, my_val, r, s, world, my_rank, push, gen, slot, H, HOUT, nullptr, INJ, nullptr, nullptr, 0.0f);
}

// Layer 0 MoE (non-split_shared follower / f32-only): 4-Stream Fused FP32->BF16 + IPC P2P AR + hc_writeback (fixes L0 cross-region deadlock!).
extern "C" __global__ void __launch_bounds__(256)
fn_ipc_ar_hc_wb_f32(uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,
                    uint32_t* __restrict__ dev_seq, const volatile uint32_t* __restrict__ host_abort,
                    const __nv_bfloat16* __restrict__ H, __nv_bfloat16* __restrict__ HOUT,
                    const float* __restrict__ MOE_F32, const __nv_bfloat16* __restrict__ INJ,
                    int world, int my_rank, int push) {
    using namespace fn_ipc;
    const int s = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    __shared__ uint32_t s_gen;
    if (tid == 0) {
        const uint32_t g = dev_seq[SEQ_HC_OFF + r * 4 + s] + 1u;
        dev_seq[SEQ_HC_OFF + r * 4 + s] = g;
        s_gen = g;
    }
    __syncthreads();
    const uint32_t gen = s_gen;
    const int slot = (int)(gen & 1u);
    ipc_grid_wait();
    const bool use_2shot = (world == 4 && push != 0 && gridDim.y >= 20);
    uint4 my_val = make_uint4(0u, 0u, 0u, 0u);
    if (!use_2shot || ((tid >> 6) == ((my_rank + s) & 3)) || ((tid >> 6) == my_rank)) {
        my_val = pack_f32x8_to_bf16_u4(MOE_F32, (size_t)r * 2048 + (size_t)tid * 8);
    }
    hc_wbn_scatter_and_reduce<false>(p0, p1, p2, p3, host_abort, my_val, r, s, world, my_rank, push, gen, slot, H, HOUT, nullptr, INJ, nullptr, nullptr, 0.0f);
}

// Rank-0-only 16-CTA parallel PCIe PUSH BF16 gather in Region 0 (chunked for any 8-aligned count, zero NCCL fallback!).
extern "C" __global__ void __launch_bounds__(fn_ipc::THREADS)
fn_ipc_gather_bf16_r0(uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,
                      uint32_t* __restrict__ dev_seq, const volatile uint32_t* __restrict__ host_abort,
                      const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                      int count, int world, int my_rank) {
    using namespace fn_ipc;
    const int cta = blockIdx.x, tid = threadIdx.x;
    const int total_nvec = count >> 3;
    constexpr int CHUNK_VECS = MAX_ELEMS >> 3;
    const uint4* src4 = reinterpret_cast<const uint4*>(src);
    uint4* out4 = reinterpret_cast<uint4*>(dst);
    __shared__ uint32_t s_gen;

    for (int base = 0; base < total_nvec; base += CHUNK_VECS) {
        if (tid == 0) {
            const uint32_t g = dev_seq[cta] + 1u;
            dev_seq[cta] = g;
            s_gen = g;
        }
        __syncthreads();
        if (base == 0) ipc_grid_wait();
        const uint32_t gen = s_gen;
        const int slot = (int)(gen & 1u);
        const int nvec = min(CHUNK_VECS, total_nvec - base);
        const int per = (nvec + CTAS - 1) / CTAS;
        const int v0 = cta * per, v1 = min(nvec, v0 + per);
        const size_t slot_off = (size_t)slot * SLOT_BYTES;
        const size_t flag_byte_off = FLAGS_OFF + ((size_t)slot * CTAS + cta) * FLAG_STRIDE_U32 * 4;

        if (my_rank != 0) {
            uint4* r0_dst = reinterpret_cast<uint4*>(p0 + slot_off + (size_t)my_rank * R0_RANK_BYTES);
            for (int v = v0 + tid; v < v1; v += THREADS) st_cs_u4(r0_dst + v, src4[base + v]);
            __syncthreads();
            if (tid == 0) {
                fence_acq_rel_sys();
                uint32_t* dst_flag = reinterpret_cast<uint32_t*>(p0 + flag_byte_off) + my_rank;
                st_rel_sys_u32(dst_flag, gen);
            }
            continue;
        }

        // Rank 0 copies its own slice while followers push over PCIe, then drains followers into dst.
        for (int v = v0 + tid; v < v1; v += THREADS) out4[base + v] = src4[base + v];

        int aborted = 0;
        if (tid >= 1 && tid < world) {
            const uint32_t* my_flag = reinterpret_cast<const uint32_t*>(p0 + flag_byte_off) + tid;
            unsigned int spins = 0;
            while (ld_acq_sys_u32(my_flag) < gen) {
                ++spins;
#if __CUDA_ARCH__ >= 700
                if (spins >= 16u) __nanosleep(32u);
#endif
                if ((spins & 1023u) == 0u && host_abort != nullptr && *host_abort != 0u) {
                    aborted = 1;
                    break;
                }
            }
        }
        if (__syncthreads_or(aborted) != 0) return;

        for (int peer = 1; peer < world; ++peer) {
            const uint4* psrc = reinterpret_cast<const uint4*>(p0 + slot_off + (size_t)peer * R0_RANK_BYTES);
            uint4* pdst = out4 + (size_t)peer * total_nvec + base;
            for (int v = v0 + tid; v < v1; v += THREADS) pdst[v] = ld_cv_u4(psrc + v);
        }
    }
}

// Two-Shot (Reduce-Scatter + AllGather) Prefill IPC P2P BF16 AllReduce (n > 64, grid=(128,1,1), block=256, PUSH + PULL).
extern "C" __global__ void __launch_bounds__(fn_ipc::TS_THREADS)
fn_ipc_ar2_bf16(uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,
                uint32_t* __restrict__ dev_seq, const volatile uint32_t* __restrict__ host_abort,
                const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                int count, int world, int my_rank, int push) {
    fn_ipc::two_shot_ar<false, false>(p0, p1, p2, p3, dev_seq, host_abort, src, dst, nullptr, nullptr, nullptr, nullptr, count, world, my_rank, push);
}

// Two-Shot Prefill Fused FP32->BF16 + IPC P2P AllReduce (n > 64 MoE, grid=(128,1,1), block=256, PUSH + PULL).
extern "C" __global__ void __launch_bounds__(fn_ipc::TS_THREADS)
fn_ipc_ar2_f32_to_bf16(uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,
                       uint32_t* __restrict__ dev_seq, const volatile uint32_t* __restrict__ host_abort,
                       const float* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                       int count, int world, int my_rank, int push) {
    fn_ipc::two_shot_ar<true, false>(p0, p1, p2, p3, dev_seq, host_abort, src, dst, nullptr, nullptr, nullptr, nullptr, count, world, my_rank, push);
}

// Two-Shot Prefill Fused BF16 IPC P2P AllReduce + hc_writeback<5,8,4> (zero s.branch traffic, 25% wb overlapped behind f2 RTT!).
extern "C" __global__ void __launch_bounds__(fn_ipc::TS_THREADS, 1)
fn_ipc_ar2_hc_wb_bf16(uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,
                      uint32_t* __restrict__ dev_seq, const volatile uint32_t* __restrict__ host_abort,
                      const __nv_bfloat16* __restrict__ src, const __nv_bfloat16* __restrict__ H,
                      __nv_bfloat16* __restrict__ HOUT, float* __restrict__ PSS,
                      const __nv_bfloat16* __restrict__ INJ, int count, int world, int my_rank, int push) {
    fn_ipc::two_shot_ar<false, true>(p0, p1, p2, p3, dev_seq, host_abort, src, nullptr, H, HOUT, PSS, INJ, count, world, my_rank, push);
}

// Two-Shot Prefill Fused FP32->BF16 IPC P2P AllReduce + hc_writeback<5,8,4> (zero s.branch traffic, 25% wb overlapped behind f2 RTT!).
extern "C" __global__ void __launch_bounds__(fn_ipc::TS_THREADS, 1)
fn_ipc_ar2_hc_wb_f32(uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,
                     uint32_t* __restrict__ dev_seq, const volatile uint32_t* __restrict__ host_abort,
                     const float* __restrict__ src, const __nv_bfloat16* __restrict__ H,
                     __nv_bfloat16* __restrict__ HOUT, float* __restrict__ PSS,
                     const __nv_bfloat16* __restrict__ INJ, int count, int world, int my_rank, int push) {
    fn_ipc::two_shot_ar<true, true>(p0, p1, p2, p3, dev_seq, host_abort, src, nullptr, H, HOUT, PSS, INJ, count, world, my_rank, push);
}

// Small IPC P2P AllGather (u32 words, count <= 8192 = 32 KiB/rank; PUSH + vectorized uint4).
extern "C" __global__ void __launch_bounds__(256)
fn_ipc_gather_u32(uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,
                  uint32_t* __restrict__ dev_seq, const volatile uint32_t* __restrict__ host_abort,
                  const uint32_t* __restrict__ src, uint32_t* __restrict__ dst,
                  int count, int world, int my_rank, int push) {
    using namespace fn_ipc;
    const int tid = threadIdx.x;
    __shared__ uint32_t s_gen;
    if (tid == 0) {
        const uint32_t g = dev_seq[SEQ_SH_OFF] + 1u;
        dev_seq[SEQ_SH_OFF] = g;
        s_gen = g;
    }
    __syncthreads();
    const uint32_t gen = s_gen;
    const int slot = (int)(gen & 1u);
    const size_t slot_base = SH_OFF + (size_t)slot * SH_SLOT_BYTES;
    const size_t my_slot_off = slot_base + (size_t)my_rank * SH_RANK_BYTES;
    const bool ptr_aligned = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
                             ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
    const bool dst_vec_ok = ptr_aligned && ((count & 3) == 0);
    const int nvec = ptr_aligned ? (count >> 2) : 0;
    const int tail0 = nvec << 2;

    if (push != 0 && world > 1) {
        if (nvec > 0) {
            const uint4* src4 = reinterpret_cast<const uint4*>(src);
            for (int v = tid; v < nvec; v += 256) {
                const uint4 val = src4[v];
                if (dst_vec_ok) {
                    reinterpret_cast<uint4*>(dst + (size_t)my_rank * count)[v] = val;
                } else {
                    const uint32_t* vp = reinterpret_cast<const uint32_t*>(&val);
                    uint32_t* md = dst + (size_t)my_rank * count + (v << 2);
                    md[0] = vp[0]; md[1] = vp[1]; md[2] = vp[2]; md[3] = vp[3];
                }
                for (int step = 1; step < world; ++step) {
                    const int peer = (my_rank + step) % world;
                    st_cs_u4(reinterpret_cast<uint4*>(peer_at(p0, p1, p2, p3, peer) + my_slot_off) + v, val);
                }
            }
        }
        for (int i = tail0 + tid; i < count; i += 256) {
            const uint32_t v = src[i];
            dst[(size_t)my_rank * count + i] = v;
            for (int step = 1; step < world; ++step) {
                const int peer = (my_rank + step) % world;
                reinterpret_cast<uint32_t*>(peer_at(p0, p1, p2, p3, peer) + my_slot_off)[i] = v;
            }
        }
        const size_t f_off = SH_FLAGS_OFF + (size_t)slot * SH_MAX_ROWS * FLAG_STRIDE_U32 * 4;
        if (!sync_peers(p0, p1, p2, p3, host_abort, f_off, world, my_rank, gen, true)) return;

        const uint64_t my_base = peer_at(p0, p1, p2, p3, my_rank) + slot_base;
        for (int step = 1; step < world; ++step) {
            const int peer = (my_rank + step) % world;
            if (nvec > 0) {
                const uint4* pbuf4 = reinterpret_cast<const uint4*>(my_base + (size_t)peer * SH_RANK_BYTES);
                for (int v = tid; v < nvec; v += 256) {
                    const uint4 val = ld_cv_u4(pbuf4 + v);
                    if (dst_vec_ok) {
                        reinterpret_cast<uint4*>(dst + (size_t)peer * count)[v] = val;
                    } else {
                        const uint32_t* vp = reinterpret_cast<const uint32_t*>(&val);
                        uint32_t* pd = dst + (size_t)peer * count + (v << 2);
                        pd[0] = vp[0]; pd[1] = vp[1]; pd[2] = vp[2]; pd[3] = vp[3];
                    }
                }
            }
            const uint32_t* pbuf = reinterpret_cast<const uint32_t*>(my_base + (size_t)peer * SH_RANK_BYTES);
            for (int i = tail0 + tid; i < count; i += 256) {
                uint32_t v;
                asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(pbuf + i));
                dst[(size_t)peer * count + i] = v;
            }
        }
        return;
    }

    // PULL fallback
    uint32_t* my_buf = reinterpret_cast<uint32_t*>(peer_at(p0, p1, p2, p3, my_rank) + my_slot_off);
    for (int i = tid; i < count; i += 256) {
        const uint32_t v = src[i];
        my_buf[i] = v;
        dst[(size_t)my_rank * count + i] = v;
    }
    const size_t f_off = SH_FLAGS_OFF + (size_t)slot * SH_MAX_ROWS * FLAG_STRIDE_U32 * 4;
    if (!sync_peers(p0, p1, p2, p3, host_abort, f_off, world, my_rank, gen)) return;
    for (int step = 1; step < world; ++step) {
        const int peer = (my_rank + step) % world;
        const size_t peer_slot_off = slot_base + (size_t)peer * SH_RANK_BYTES;
        if (dst_vec_ok) {
            const uint4* pbuf4 = reinterpret_cast<const uint4*>(peer_at(p0, p1, p2, p3, peer) + peer_slot_off);
            uint4* dst4 = reinterpret_cast<uint4*>(dst + (size_t)peer * count);
            for (int v = tid; v < nvec; v += 256) dst4[v] = ld_cv_u4(pbuf4 + v);
        } else {
            const uint32_t* pbuf = reinterpret_cast<const uint32_t*>(peer_at(p0, p1, p2, p3, peer) + peer_slot_off);
            for (int i = tid; i < count; i += 256) {
                uint32_t v;
                asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(pbuf + i));
                dst[(size_t)peer * count + i] = v;
            }
        }
    }
}

// ---------- Distributed Sharded lm_head Local Argmax & Local Top-K (TP2 / TP4 SHARD_HEAD=1) ----------

namespace fn_shard {

static __device__ __forceinline__ void better(float& v, int& i, float ov, int oi) {
    if (ov > v || (ov == v && oi < i)) {
        v = ov;
        i = oi;
    }
}

static __device__ __forceinline__ unsigned int order_key(unsigned short u) {
    if (u == 0x8000u) u = 0;
    return (u & 0x8000u) ? (~u & 0xFFFFu) : (u | 0x8000u);
}

// Warp-aggregated SMEM histogram increment (up to 32x less atomic contention on clustered logit hi-bytes).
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

}  // namespace fn_shard

// Single-pass vectorized local shard argmax (zero expf): out [rows, 4] fp32 = { max_v, bad?NAN:0, col_base+best_i, 0 }.
extern "C" __global__ void __launch_bounds__(1024)
fn_shard_argmax(const __nv_bfloat16* __restrict__ L, int shard, int col_base, float* __restrict__ out) {
    using namespace fn_shard;
    const int r = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    fn_ipc::ipc_grid_wait();
    const uint16_t* row = reinterpret_cast<const uint16_t*>(L + (size_t)r * shard);
    float v = -CUDART_INF_F;
    int at = 0x7fffffff;
    int bad = 0;
    const int nvec = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u) ? (shard >> 3) : 0;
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
    for (int i = (nvec << 3) + t; i < shard; i += 1024) {
        const uint16_t u = row[i];
        bad |= ((u & 0x7fffu) > 0x7f80u) | (u == 0x7f80u);
        const float x = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&u));
        if (x > v) {
            v = x;
            at = i;
        }
    }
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
        for (int o = 16; o; o >>= 1) better(v, at, __shfl_xor_sync(0xffffffffu, v, o), __shfl_xor_sync(0xffffffffu, at, o));
        if (lane == 0) {
            out[r * 4 + 0] = v;
            out[r * 4 + 1] = row_bad ? CUDART_NAN_F : 0.0f;
            out[r * 4 + 2] = __int_as_float(col_base + at);
            out[r * 4 + 3] = 0.0f;
        }
    }
}

// Merge [world, rows, 4] fp32 shard argmaxes into [rows, 4] fp32 global argmax (bit-identical to full-vocab pickBest).
extern "C" __global__ void __launch_bounds__(32)
fn_merge_shard_best(const float* __restrict__ in, int world, int rows, float* __restrict__ out) {
    using namespace fn_shard;
    const int r = blockIdx.x;
    if (threadIdx.x != 0 || r >= rows) return;
    float best_v = -CUDART_INF_F;
    int best_c = 0x7fffffff;
    bool any_bad = false;
    for (int w = 0; w < world; ++w) {
        const float* p = in + ((size_t)w * rows + r) * 4;
        const float v = p[0];
        const float f = p[1];
        const int c = __float_as_int(p[2]);
        if (!isfinite(v) || !isfinite(f)) any_bad = true;
        better(best_v, best_c, v, c);
    }
    out[r * 4 + 0] = best_v;
    out[r * 4 + 1] = any_bad ? CUDART_NAN_F : 0.0f;
    out[r * 4 + 2] = __int_as_float(best_c);
    out[r * 4 + 3] = 0.0f;
}

// Rank-0-only fused Sharded lm_head Argmax + PCIe PUSH Gather + Global Merge (grid=(n,1,1), block=1024, n <= 64).
// Replaces 3 launches (shard_argmax + ipc_gather_u32 + merge_shard_best) with 1 launch, 75% less head PCIe, 0 follower wait!
extern "C" __global__ void __launch_bounds__(1024)
fn_ipc_shard_argmax(uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,
                    uint32_t* __restrict__ dev_seq, const volatile uint32_t* __restrict__ host_abort,
                    const __nv_bfloat16* __restrict__ L, int shard, int col_base,
                    float* __restrict__ out, int world, int my_rank) {
    using namespace fn_shard;
    using namespace fn_ipc;
    const int r = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    ipc_grid_wait();
    const uint16_t* row = reinterpret_cast<const uint16_t*>(L + (size_t)r * shard);
    float v = -CUDART_INF_F;
    int at = 0x7fffffff;
    int bad = 0;
    const int nvec = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u) ? (shard >> 3) : 0;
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
    for (int i = (nvec << 3) + t; i < shard; i += 1024) {
        const uint16_t u = row[i];
        bad |= ((u & 0x7fffu) > 0x7f80u) | (u == 0x7f80u);
        const float x = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&u));
        if (x > v) {
            v = x;
            at = i;
        }
    }
    for (int o = 16; o; o >>= 1) better(v, at, __shfl_xor_sync(0xffffffffu, v, o), __shfl_xor_sync(0xffffffffu, at, o));
    __shared__ float sv[32];
    __shared__ int si[32];
    if (lane == 0) {
        sv[warp] = v;
        si[warp] = at;
    }
    const int row_bad = __syncthreads_or(bad);
    if (warp != 0) return;

    v = sv[lane];
    at = si[lane];
    for (int o = 16; o; o >>= 1) better(v, at, __shfl_xor_sync(0xffffffffu, v, o), __shfl_xor_sync(0xffffffffu, at, o));
    if (lane != 0) return;

    const uint32_t gen = dev_seq[SEQ_SH_OFF + r] + 1u;
    dev_seq[SEQ_SH_OFF + r] = gen;
    const int slot = (int)(gen & 1u);
    const size_t slot_base = SH_OFF + (size_t)slot * SH_SLOT_BYTES;
    const size_t f_off = SH_FLAGS_OFF + ((size_t)slot * SH_MAX_ROWS + r) * FLAG_STRIDE_U32 * 4;

    if (my_rank != 0) {
        uint4 pack;
        pack.x = __float_as_uint(v);
        pack.y = __float_as_uint(row_bad ? CUDART_NAN_F : 0.0f);
        pack.z = static_cast<uint32_t>(col_base + at);
        pack.w = 0u;
        st_cs_u4(reinterpret_cast<uint4*>(p0 + slot_base + (size_t)my_rank * SH_RANK_BYTES) + r, pack);
        fence_acq_rel_sys();
        uint32_t* r0_flag = reinterpret_cast<uint32_t*>(p0 + f_off) + my_rank;
        st_rel_sys_u32(r0_flag, gen);
        return;
    }

    float best_v = v;
    int best_c = col_base + at;
    bool any_bad = (row_bad != 0) || !isfinite(v);
    for (int peer = 1; peer < world; ++peer) {
        const uint32_t* my_flag = reinterpret_cast<const uint32_t*>(p0 + f_off) + peer;
        unsigned int spins = 0;
        while (ld_acq_sys_u32(my_flag) < gen) {
            ++spins;
#if __CUDA_ARCH__ >= 700
            if (spins >= 16u) __nanosleep(32u);
#endif
            if ((spins & 1023u) == 0u && host_abort != nullptr && *host_abort != 0u) return;
        }
        const uint4 pv = ld_cv_u4(reinterpret_cast<const uint4*>(p0 + slot_base + (size_t)peer * SH_RANK_BYTES) + r);
        const float fv = __uint_as_float(pv.x);
        const float ff = __uint_as_float(pv.y);
        const int fc = static_cast<int>(pv.z);
        if (!isfinite(fv) || !isfinite(ff)) any_bad = true;
        better(best_v, best_c, fv, fc);
    }
    out[r * 4 + 0] = best_v;
    out[r * 4 + 1] = any_bad ? CUDART_NAN_F : 0.0f;
    out[r * 4 + 2] = __int_as_float(best_c);
    out[r * 4 + 3] = 0.0f;
}

// Coalesced uint4 + warp-aggregated local shard top-K (K <= 64) packed into [rows, K] uint64_t.
// 3 coalesced passes (eliminates uncoalesced stride-61 loads and 1024-step serial scan); exact lowest-col tie-breaking.
extern "C" __global__ void __launch_bounds__(1024)
fn_shard_topk_pack(const __nv_bfloat16* __restrict__ L, int shard, int col_base, int K, uint64_t* __restrict__ out_pairs) {
    using namespace fn_shard;
    const int r = blockIdx.x, t = threadIdx.x;
    const unsigned short* row = reinterpret_cast<const unsigned short*>(L + (size_t)r * shard);
    uint64_t* op = out_pairs + (size_t)r * K;
    const int nvec = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u) ? (shard >> 3) : 0;
    const uint4* row4 = reinterpret_cast<const uint4*>(row);
    const int tail0 = nvec << 3;

    __shared__ unsigned int hist[256];
    __shared__ unsigned int warp_tot[32];
    __shared__ unsigned int pick_hi, pick_lo, above, gt_pos;
    if (t < 256) hist[t] = 0u;
    if (t == 0) gt_pos = 0u;
    __syncthreads();

    int bad = 0;
    for (int vi = t; vi < nvec; vi += 1024) {
        const uint4 w = row4[vi];
        const unsigned short* p = reinterpret_cast<const unsigned short*>(&w);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned short u = p[j];
            bad |= ((u & 0x7fffu) > 0x7f80u) | (u == 0x7f80u);
            hist_add_warp(hist, order_key(u) >> 8);
        }
    }
    for (int i = tail0 + t; i < shard; i += 1024) {
        const unsigned short u = row[i];
        bad |= ((u & 0x7fffu) > 0x7f80u) | (u == 0x7f80u);
        hist_add_warp(hist, order_key(u) >> 8);
    }
    const int row_bad = __syncthreads_or(bad);
    // 8-warp parallel descending suffix scan over 256 histogram bins (uniform __syncthreads across all 1024 threads).
    {
        const int lane = t & 31, warp = t >> 5;
        const unsigned int my_cnt = (t < 256) ? hist[255 - t] : 0u;
        unsigned int s = my_cnt;
        if (t < 256) {
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const unsigned int n = __shfl_up_sync(0xffffffffu, s, off);
                if (lane >= off) s += n;
            }
            if (lane == 31) warp_tot[warp] = s;
        }
        __syncthreads();
        if (warp == 0) {
            unsigned int w = (lane < 8) ? warp_tot[lane] : 0u;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const unsigned int n = __shfl_up_sync(0xffffffffu, w, off);
                if (lane >= off) w += n;
            }
            if (lane < 8) warp_tot[lane] = w;
        }
        __syncthreads();
        if (t < 256) {
            const unsigned int wbase = (warp > 0) ? warp_tot[warp - 1] : 0u;
            const unsigned int incl = wbase + s;
            const unsigned int excl = incl - my_cnt;
            if (excl < (unsigned int)K && (incl >= (unsigned int)K || t == 255)) {
                pick_hi = 255 - t;
                above = excl;
            }
        }
    }
    __syncthreads();
    const unsigned int hi = pick_hi;
    const unsigned int base_above = above;
    if (t < 256) hist[t] = 0u;
    __syncthreads();

    for (int vi = t; vi < nvec; vi += 1024) {
        const uint4 w = row4[vi];
        const unsigned short* p = reinterpret_cast<const unsigned short*>(&w);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned int k = order_key(p[j]);
            if ((k >> 8) == hi) hist_add_warp(hist, k & 255u);
        }
    }
    for (int i = tail0 + t; i < shard; i += 1024) {
        const unsigned int k = order_key(row[i]);
        if ((k >> 8) == hi) hist_add_warp(hist, k & 255u);
    }
    __syncthreads();
    {
        const int lane = t & 31, warp = t >> 5;
        const unsigned int my_cnt = (t < 256) ? hist[255 - t] : 0u;
        unsigned int s = my_cnt;
        if (t < 256) {
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const unsigned int n = __shfl_up_sync(0xffffffffu, s, off);
                if (lane >= off) s += n;
            }
            if (lane == 31) warp_tot[warp] = s;
        }
        __syncthreads();
        if (warp == 0) {
            unsigned int w = (lane < 8) ? warp_tot[lane] : 0u;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const unsigned int n = __shfl_up_sync(0xffffffffu, w, off);
                if (lane >= off) w += n;
            }
            if (lane < 8) warp_tot[lane] = w;
        }
        __syncthreads();
        if (t < 256) {
            const unsigned int wbase = (warp > 0) ? warp_tot[warp - 1] : 0u;
            const unsigned int incl = base_above + wbase + s;
            const unsigned int excl = incl - my_cnt;
            if (excl < (unsigned int)K && (incl >= (unsigned int)K || t == 255)) {
                pick_lo = 255 - t;
                above = excl;
            }
        }
    }
    __syncthreads();

    const unsigned int kth = (hi << 8) | pick_lo;
    const unsigned int high = above;
    const unsigned int need = (unsigned int)K - high;

    // Pass 3: coalesced chunked uint4 emit (k > kth via atomicAdd(<64 total), k == kth in exact ascending column order).
    unsigned int eq_done = 0u;
    for (int base_vi = 0; base_vi < nvec; base_vi += 1024) {
        const int vi = base_vi + t;
        uint4 w = make_uint4(0u, 0u, 0u, 0u);
        unsigned int eq_mask = 0u;
        if (vi < nvec) {
            w = row4[vi];
            const unsigned short* p = reinterpret_cast<const unsigned short*>(&w);
            const int c0 = vi << 3;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned short u = p[j];
                const unsigned int k = order_key(u);
                if (k > kth) {
                    const unsigned int idx = atomicAdd(&gt_pos, 1u);
                    op[idx] = ((uint64_t)(uint32_t)(col_base + c0 + j) << 16) | u;
                } else if (k == kth && eq_done < need) {
                    eq_mask |= (1u << j);
                }
            }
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
                        op[high + eq_done + rank] = ((uint64_t)(uint32_t)(col_base + c0 + j) << 16) | p[j];
                        ++rank;
                    }
                }
            }
            eq_done += chunk_eq;
        }
    }
    if (tail0 < shard) {
        for (int base_i = tail0; base_i < shard; base_i += 1024) {
            const int i = base_i + t;
            unsigned short u = 0u;
            unsigned int is_eq = 0u;
            if (i < shard) {
                u = row[i];
                const unsigned int k = order_key(u);
                if (k > kth) {
                    const unsigned int idx = atomicAdd(&gt_pos, 1u);
                    op[idx] = ((uint64_t)(uint32_t)(col_base + i) << 16) | u;
                } else if (k == kth && eq_done < need) {
                    is_eq = 1u;
                }
            }
            if (eq_done < need && __syncthreads_or(is_eq != 0u)) {
                unsigned int chunk_eq = 0u;
                const unsigned int rank = block_exclusive_scan_1024(is_eq, warp_tot, chunk_eq);
                if (is_eq != 0u && eq_done + rank < need) {
                    op[high + eq_done + rank] = ((uint64_t)(uint32_t)(col_base + i) << 16) | u;
                }
                eq_done += chunk_eq;
            }
        }
    }
    __syncthreads();
    if (t == 0 && row_bad) op[0] = ((uint64_t)0xffffffffu << 16);
}

// Merge [world, rows, K] packed shard top-K pairs (world * K <= 256) into exact global (out_v [rows,K], out_c [rows,K]).
extern "C" __global__ void __launch_bounds__(256)
fn_merge_shard_topk(const uint64_t* __restrict__ all_pairs, int world, int rows, int K,
                    unsigned short* __restrict__ out_v, int* __restrict__ out_c) {
    using namespace fn_shard;
    const int r = blockIdx.x, t = threadIdx.x;
    if (r >= rows) return;
    const int total = world * K;
    __shared__ unsigned int sk[256];
    __shared__ unsigned short sv[256];
    __shared__ int sc[256];
    int bad = 0;
    if (t < total) {
        const int w = t / K, j = t - w * K;
        const uint64_t packed = all_pairs[((size_t)w * rows + r) * K + j];
        const unsigned short u = (unsigned short)(packed & 0xffffu);
        const int c = (int)(uint32_t)(packed >> 16);
        if (c < 0) bad = 1;
        sv[t] = u;
        sk[t] = order_key(u);
        sc[t] = c;
    }
    const int any_bad = __syncthreads_or(bad);
    if (t < total) {
        const unsigned int mk = sk[t];
        const int mc = sc[t];
        int rank = 0;
        for (int j = 0; j < total; ++j) {
            const unsigned int ok = sk[j];
            if (ok > mk || (ok == mk && sc[j] < mc)) ++rank;
        }
        if (rank < K) {
            out_v[(size_t)r * K + rank] = sv[t];
            out_c[(size_t)r * K + rank] = mc;
        }
    }
    __syncthreads();
    if (t == 0 && any_bad) out_c[(size_t)r * K] = -1;
}

// Rank-0-only 1-launch fused Sharded lm_head Top-K + PCIe PUSH Gather + Bitonic SMEM Merge (grid=(n,1,1), block=1024, n<=64, K<=64).
// Replaces 3 launches (shard_topk_pack + all-to-all ipc_gather_u32 + O((4K)^2) merge) with 1 launch, 75% less PCIe, 0 follower wait!
extern "C" __global__ void __launch_bounds__(1024)
fn_ipc_shard_topk(uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,
                  uint32_t* __restrict__ dev_seq, const volatile uint32_t* __restrict__ host_abort,
                  const __nv_bfloat16* __restrict__ L, int shard, int col_base, int K,
                  unsigned short* __restrict__ out_v, int* __restrict__ out_c,
                  int world, int my_rank) {
    using namespace fn_shard;
    using namespace fn_ipc;
    const int r = blockIdx.x, t = threadIdx.x;
    ipc_grid_wait();
    const unsigned short* row = reinterpret_cast<const unsigned short*>(L + (size_t)r * shard);
    const int nvec = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u) ? (shard >> 3) : 0;
    const uint4* row4 = reinterpret_cast<const uint4*>(row);
    const int tail0 = nvec << 3;

    __shared__ union {
        unsigned int hist[4096];
        uint64_t eq_buf[2048];
    } sm;
    __shared__ unsigned int lo_hist[16];
    __shared__ unsigned int warp_tot[32];
    __shared__ uint64_t tie_buf[256];
    __shared__ unsigned int pick_hi, pick_lo, above, gt_pos, eq_cnt, tie_cnt;
    __shared__ uint64_t my_pairs[64];
    __shared__ uint32_t s_gen;
#pragma unroll
    for (int i = t; i < 4096; i += 1024) sm.hist[i] = 0u;
    if (t < 16) lo_hist[t] = 0u;
    if (t == 0) {
        gt_pos = 0u;
        eq_cnt = 0u;
        tie_cnt = 0u;
        const uint32_t g = dev_seq[SEQ_SH_OFF + r] + 1u;
        dev_seq[SEQ_SH_OFF + r] = g;
        s_gen = g;
    }
    __syncthreads();
    const uint32_t gen = s_gen;
    const int slot = (int)(gen & 1u);

    // Pass 1: single 12-bit (4096-bin) histogram -> eliminates Pass 2 global scan completely (-33% DRAM reads)!
    int bad = 0;
    for (int vi = t; vi < nvec; vi += 1024) {
        const uint4 w = row4[vi];
        const unsigned short* p = reinterpret_cast<const unsigned short*>(&w);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned short u = p[j];
            bad |= ((u & 0x7fffu) > 0x7f80u) | (u == 0x7f80u);
            hist_add_warp(sm.hist, order_key(u) >> 4);
        }
    }
    for (int i = tail0 + t; i < shard; i += 1024) {
        const unsigned short u = row[i];
        bad |= ((u & 0x7fffu) > 0x7f80u) | (u == 0x7f80u);
        hist_add_warp(sm.hist, order_key(u) >> 4);
    }
    const int row_bad = __syncthreads_or(bad);
    {
        const int lane = t & 31, warp = t >> 5;
        const int hi_bin = 4095 - t * 4;
        unsigned int c[4], local = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            c[j] = sm.hist[hi_bin - j];
            local += c[j];
        }
        unsigned int s = local;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const unsigned int n = __shfl_up_sync(0xffffffffu, s, off);
            if (lane >= off) s += n;
        }
        if (lane == 31) warp_tot[warp] = s;
        __syncthreads();
        if (warp == 0) {
            unsigned int w = warp_tot[lane];
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const unsigned int n = __shfl_up_sync(0xffffffffu, w, off);
                if (lane >= off) w += n;
            }
            warp_tot[lane] = w;
        }
        __syncthreads();
        const unsigned int wbase = (warp > 0) ? warp_tot[warp - 1] : 0u;
        const unsigned int incl = wbase + s;
        const unsigned int excl = incl - local;
        if (excl < (unsigned int)K && (incl >= (unsigned int)K || t == 1023)) {
            unsigned int acc = excl;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (acc + c[j] >= (unsigned int)K || (t == 1023 && j == 3)) {
                    pick_hi = (unsigned int)(hi_bin - j);
                    above = acc;
                    break;
                }
                acc += c[j];
            }
        }
    }
    __syncthreads();
    const unsigned int hi12 = pick_hi;
    const unsigned int cut12 = hi12 << 4;
    const unsigned int base_above12 = above;

    // Pass 2: fast-reject scan (skips >99.5% of uint4s!) -> directly emits >hi12 & stashes ==hi12 into SMEM eq_buf!
    for (int vi = t; vi < nvec; vi += 1024) {
        const uint4 w = row4[vi];
        const unsigned short* p = reinterpret_cast<const unsigned short*>(&w);
        unsigned int ks[8], mk = 0u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            ks[j] = order_key(p[j]);
            mk = max(mk, ks[j]);
        }
        if (mk < cut12) continue;
        const int c0 = vi << 3;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (ks[j] >= cut12) {
                const uint64_t entry = ((uint64_t)(uint32_t)(col_base + c0 + j) << 16) | p[j];
                if ((ks[j] >> 4) > hi12) {
                    const unsigned int idx = atomicAdd(&gt_pos, 1u);
                    if (idx < (unsigned int)K) my_pairs[idx] = entry;
                } else {
                    atomicAdd(&lo_hist[ks[j] & 15u], 1u);
                    const unsigned int ei = atomicAdd(&eq_cnt, 1u);
                    if (ei < 2048u) sm.eq_buf[ei] = entry;
                }
            }
        }
    }
    for (int i = tail0 + t; i < shard; i += 1024) {
        const unsigned short u = row[i];
        const unsigned int k = order_key(u);
        if (k >= cut12) {
            const uint64_t entry = ((uint64_t)(uint32_t)(col_base + i) << 16) | u;
            if ((k >> 4) > hi12) {
                const unsigned int idx = atomicAdd(&gt_pos, 1u);
                if (idx < (unsigned int)K) my_pairs[idx] = entry;
            } else {
                atomicAdd(&lo_hist[k & 15u], 1u);
                const unsigned int ei = atomicAdd(&eq_cnt, 1u);
                if (ei < 2048u) sm.eq_buf[ei] = entry;
            }
        }
    }
    __syncthreads();
    // 16-lane exact lo4 suffix scan in warp 0
    if (t < 32) {
        const unsigned int my_cnt = (t < 16) ? lo_hist[15 - t] : 0u;
        unsigned int s = my_cnt;
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const unsigned int n = __shfl_up_sync(0xffffffffu, s, off);
            if (t >= off) s += n;
        }
        if (t < 16) {
            const unsigned int incl = base_above12 + s;
            const unsigned int excl = incl - my_cnt;
            if (excl < (unsigned int)K && (incl >= (unsigned int)K || t == 15)) {
                pick_lo = 15u - (unsigned int)t;
                above = excl;
            }
        }
    }
    __syncthreads();

    const unsigned int kth = cut12 | pick_lo;
    const unsigned int high = above;
    const unsigned int need = (unsigned int)K - high;
    const unsigned int n_eq = eq_cnt;
    bool resolved_in_smem = false;
    if (n_eq <= 2048u) {
        for (unsigned int ei = (unsigned int)t; ei < n_eq; ei += 1024u) {
            const uint64_t entry = sm.eq_buf[ei];
            const unsigned int k = order_key((unsigned short)(entry & 0xffffu));
            if (k > kth) {
                const unsigned int idx = atomicAdd(&gt_pos, 1u);
                if (idx < (unsigned int)K) my_pairs[idx] = entry;
            } else if (k == kth) {
                const unsigned int ti = atomicAdd(&tie_cnt, 1u);
                if (ti < 256u) tie_buf[ti] = entry;
            }
        }
        __syncthreads();
        const unsigned int n_tie = tie_cnt;
        if (n_tie <= 256u) {
            if ((unsigned int)t < n_tie) {
                const uint64_t me = tie_buf[t];
                const uint32_t my_col = (uint32_t)(me >> 16);
                unsigned int rank = 0u;
                for (unsigned int j = 0u; j < n_tie; ++j) {
                    if ((uint32_t)(tie_buf[j] >> 16) < my_col) ++rank;
                }
                if (rank < need) my_pairs[high + rank] = me;
            }
            resolved_in_smem = true;
        }
    }
    if (!resolved_in_smem) {
        // Rare degenerate fallback (>2048 items in top-12 bin or >256 exact ties): deterministic col-order pass.
        if (t == 0) gt_pos = 0u;
        __syncthreads();
        unsigned int eq_done = 0u;
        for (int base_vi = 0; base_vi < nvec; base_vi += 1024) {
            const int vi = base_vi + t;
            uint4 w = make_uint4(0u, 0u, 0u, 0u);
            unsigned int eq_mask = 0u;
            if (vi < nvec) {
                w = row4[vi];
                const unsigned short* p = reinterpret_cast<const unsigned short*>(&w);
                const int c0 = vi << 3;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const unsigned short u = p[j];
                    const unsigned int k = order_key(u);
                    if (k > kth) {
                        const unsigned int idx = atomicAdd(&gt_pos, 1u);
                        my_pairs[idx] = ((uint64_t)(uint32_t)(col_base + c0 + j) << 16) | u;
                    } else if (k == kth && eq_done < need) {
                        eq_mask |= (1u << j);
                    }
                }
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
                            my_pairs[high + eq_done + rank] = ((uint64_t)(uint32_t)(col_base + c0 + j) << 16) | p[j];
                            ++rank;
                        }
                    }
                }
                eq_done += chunk_eq;
            }
        }
        if (tail0 < shard) {
            for (int base_i = tail0; base_i < shard; base_i += 1024) {
                const int i = base_i + t;
                unsigned short u = 0u;
                unsigned int is_eq = 0u;
                if (i < shard) {
                    u = row[i];
                    const unsigned int k = order_key(u);
                    if (k > kth) {
                        const unsigned int idx = atomicAdd(&gt_pos, 1u);
                        my_pairs[idx] = ((uint64_t)(uint32_t)(col_base + i) << 16) | u;
                    } else if (k == kth && eq_done < need) {
                        is_eq = 1u;
                    }
                }
                if (eq_done < need && __syncthreads_or(is_eq != 0u)) {
                    unsigned int chunk_eq = 0u;
                    const unsigned int rank = block_exclusive_scan_1024(is_eq, warp_tot, chunk_eq);
                    if (is_eq != 0u && eq_done + rank < need) {
                        my_pairs[high + eq_done + rank] = ((uint64_t)(uint32_t)(col_base + i) << 16) | u;
                    }
                    eq_done += chunk_eq;
                }
            }
        }
    }
    __syncthreads();
    if (t == 0 && row_bad) my_pairs[0] = ((uint64_t)0xffffffffu << 16);
    __syncthreads();

    const size_t slot_base = SH_OFF + (size_t)slot * SH_SLOT_BYTES;
    const size_t f_off = SH_FLAGS_OFF + ((size_t)slot * SH_MAX_ROWS + r) * FLAG_STRIDE_U32 * 4;

    if (my_rank != 0) {
        if (t < K) {
            uint64_t* dst_p = reinterpret_cast<uint64_t*>(p0 + slot_base + (size_t)my_rank * SH_RANK_BYTES) + (size_t)r * K;
            dst_p[t] = my_pairs[t];
        }
        __syncthreads();
        if (t == 0) {
            fence_acq_rel_sys();
            uint32_t* r0_flag = reinterpret_cast<uint32_t*>(p0 + f_off) + my_rank;
            st_rel_sys_u32(r0_flag, gen);
        }
        return;
    }

    __shared__ int s_abort;
    if (t == 0) s_abort = 0;
    __syncthreads();
    if (t >= 1 && t < world) {
        const uint32_t* my_flag = reinterpret_cast<const uint32_t*>(p0 + f_off) + t;
        unsigned int spins = 0;
        while (ld_acq_sys_u32(my_flag) < gen) {
            ++spins;
#if __CUDA_ARCH__ >= 700
            if (spins >= 16u) __nanosleep(32u);
#endif
            if ((spins & 1023u) == 0u && host_abort != nullptr && *host_abort != 0u) {
                s_abort = 1;
                break;
            }
        }
    }
    __syncthreads();
    if (s_abort != 0) return;

    __shared__ unsigned int sk[256];
    __shared__ unsigned short sv[256];
    __shared__ int sc[256];
    const int total = world * K;
    int any_bad_t = row_bad;
    if (t < 256) {
        if (t < total) {
            const int w = t / K, j = t - w * K;
            const uint64_t packed = (w == 0)
                ? my_pairs[j]
                : ld_cv_u64(reinterpret_cast<const uint64_t*>(p0 + slot_base + (size_t)w * SH_RANK_BYTES) + (size_t)r * K + j);
            const unsigned short u = (unsigned short)(packed & 0xffffu);
            const int c = (int)(uint32_t)(packed >> 16);
            if (c < 0) any_bad_t = 1;
            sv[t] = u;
            sk[t] = order_key(u);
            sc[t] = c;
        } else {
            sv[t] = 0u;
            sk[t] = 0u;
            sc[t] = 0x7fffffff;
        }
    }
    const int any_bad = __syncthreads_or(any_bad_t);
    int sort_n = 1;
    while (sort_n < total) sort_n <<= 1;
    // Dynamic pow2(world*K) parallel bitonic sort in SMEM (21-28 barriers vs 36 for K=16..20), exact descending (key, -col).
    for (int size = 2; size <= sort_n; size <<= 1) {
        const bool asc = ((t & size) != 0);
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            if (t < sort_n) {
                const int ixj = t ^ stride;
                if (ixj > t) {
                    const unsigned int ka = sk[t], kb = sk[ixj];
                    const int ca = sc[t], cb = sc[ixj];
                    const bool a_better = (ka > kb) || (ka == kb && ca < cb);
                    const bool b_better = (kb > ka) || (kb == ka && cb < ca);
                    if (asc ? a_better : b_better) {
                        sk[t] = kb; sk[ixj] = ka;
                        const unsigned short va = sv[t]; sv[t] = sv[ixj]; sv[ixj] = va;
                        sc[t] = cb; sc[ixj] = ca;
                    }
                }
            }
            __syncthreads();
        }
    }
    if (t < K) {
        out_v[(size_t)r * K + t] = sv[t];
        out_c[(size_t)r * K + t] = sc[t];
    }
    __syncthreads();
    if (t == 0 && any_bad) out_c[(size_t)r * K] = -1;
}

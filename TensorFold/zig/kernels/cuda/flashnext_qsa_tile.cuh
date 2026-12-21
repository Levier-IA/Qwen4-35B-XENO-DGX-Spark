// Tensor-Core BF16 MMA QSA indexer scorer: 8 query rows x 256 pooled blocks per CTA, coalesced cp.async loads.
namespace qsa_tile {
constexpr int DI = 128;
constexpr float INV_SCALE = 0.08838834764831844f;  // exact 1.0f / sqrtf(128.0f) — eliminates runtime IEEE CALL.REL.NOINC div/sqrt!

// PAGED: POOLED is the arena's slot in page 0, a block's row in its page (fn_attn's Pg).
// RUNTIME_PAGED: single __shared__ buffer for lanes kernel (avoids 35.8 KiB doubled-SMEM bug).
template <int R, int HI, bool PAGED, bool RUNTIME_PAGED = false>
__device__ __forceinline__ void scores_body(const __nv_bfloat16* __restrict__ IQ,
                                            const __nv_bfloat16* __restrict__ POOLED, const int* __restrict__ POS0,
                                            float* __restrict__ SC, int NB, int RATIO, int TOP, int rows,
                                            const Pg& pg) {
    static_assert(R == 8 && HI == 4 && DI == 128, "Tensor-Core qsa_tile::scores_body expects R=8, HI=4, DI=128");
    const int r0 = blockIdx.x * R;
    const int b_base = blockIdx.y * 256;
    const int pos0 = POS0[0];
    const int last = min(r0 + R, rows) - 1;
    const int cmax = (pos0 + last + 1) / RATIO;
    if (cmax <= TOP || b_base >= cmax) return;
    qmm_frag::grid_wait();

    __shared__ __align__(16) __nv_bfloat16 qs[R * HI][DI + 8];       // [32][136] = 8.7 KiB
    __shared__ __align__(16) __nv_bfloat16 ks[2][32][DI + 8];        // [2][32][136] = 17.4 KiB (26.1 KiB total -> 3 CTAs/SM!)
    __shared__ long long blk_off[(PAGED || RUNTIME_PAGED) ? 2 : 1][(PAGED || RUNTIME_PAGED) ? 32 : 1];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g8 = lane >> 2, t4 = lane & 3;
    // 8 warps = 2 warps along M=32 (wm: 16 rows = 4 query rows x 4 heads) x 4 warps along N=32 (wn: 8 pooled blocks)
    const int wm = warp >> 2, wn = warp & 3;
    const bool use_pg = PAGED || (RUNTIME_PAGED && pg.pt != nullptr);
    const int ptok_r = (PAGED || RUNTIME_PAGED) ? (pg.ptok / RATIO) : 0;

    // Load 32 query rows [R * HI, 128] into qs via coalesced cp16z
    for (int e = tid; e < (R * HI) * (DI / 8); e += 256) {
        const int rh = e >> 4, c8 = (e & 15) * 8;
        const int ri = rh >> 2;
        const int r = min(r0 + ri, rows - 1);
        qmm_frag::cp16z(&qs[rh][c8], IQ + (static_cast<long long>(r) * HI + (rh & 3)) * DI + c8, r0 + ri < rows);
    }
    qmm_frag::commit();

    auto prep_blk = [&](int b0, int sbuf) {
        if constexpr (PAGED || RUNTIME_PAGED) {
            if (use_pg && tid < 32) {
                const int b = b0 + tid;
                blk_off[sbuf][tid] = page_row(pg, min(b, cmax - 1), ptok_r, DI);
            }
        }
    };
    auto issue_ks = [&](int b0, int sbuf) {
        for (int e = tid; e < 32 * (DI / 8); e += 256) {
            const int bi = e >> 4, c8 = (e & 15) * 8;
            const int b = b0 + bi;
            const long long off = (PAGED || RUNTIME_PAGED) && use_pg
                                      ? blk_off[sbuf][bi]
                                      : static_cast<long long>(min(b, cmax - 1)) * DI;
            qmm_frag::cp16z(&ks[sbuf][bi][c8], POOLED + off + c8, b < cmax);
        }
        qmm_frag::commit();
    };

    // Prologue: pre-load tile 0 into ks[0] (and pre-resolve tile 1 page offsets into blk_off[1])
    if constexpr (PAGED || RUNTIME_PAGED) {
        if (use_pg) {
            prep_blk(b_base, 0);
            __syncthreads();
        }
    }
    issue_ks(b_base, 0);
    if (b_base + 32 < cmax) prep_blk(b_base + 32, 1);
    qmm_frag::wait<0>();
    __syncthreads();

    constexpr float inv_scale = INV_SCALE;
    const bool warp_active = (r0 + wm * 4) < rows;
    for (int bt = 0, it = 0; bt < 256; bt += 32, ++it) {
        const int b0 = b_base + bt;
        if (b0 >= cmax) break;
        const int buf = it & 1;
        const bool ahead = (bt + 32 < 256) && (b0 + 32 < cmax);
        if (ahead) issue_ks(b0 + 32, buf ^ 1);
        if (bt + 64 < 256 && b0 + 64 < cmax) prep_blk(b0 + 64, buf);

        if (warp_active) {
            float acc[4] = {};
#pragma unroll 2
            for (int k0 = 0; k0 < DI; k0 += 16) {
                uint32_t a[4], b[2];
                qmm_frag::ldmatrix4(a, &qs[wm * 16 + (lane & 15)][k0 + (lane >> 4) * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                             : "=r"(b[0]), "=r"(b[1])
                             : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&ks[buf][wn * 8 + (lane & 7)][k0 + ((lane >> 3) & 1) * 8]))));
                qmm_frag::mma(acc, a, b[0], b[1]);
            }
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                float v0 = fmaxf(acc[2 * hh], 0.0f);
                float v1 = fmaxf(acc[2 * hh + 1], 0.0f);
                v0 = __fadd_rn(v0, __shfl_xor_sync(0xffffffffu, v0, 4));
                v0 = __fadd_rn(v0, __shfl_xor_sync(0xffffffffu, v0, 8));
                v1 = __fadd_rn(v1, __shfl_xor_sync(0xffffffffu, v1, 4));
                v1 = __fadd_rn(v1, __shfl_xor_sync(0xffffffffu, v1, 8));
                if ((g8 & 3) == 0) {
                    const int ri = wm * 4 + hh * 2 + (g8 >> 2);
                    const int r = r0 + ri;
                    if (r < rows) {
                        const int complete = (pos0 + r + 1) / RATIO;
                        if (complete > TOP) {
                            const int col = b0 + wn * 8 + 2 * t4;
                            float* sc_ptr = SC + static_cast<long long>(r) * NB + col;
                            if (col + 1 < complete) {
                                *reinterpret_cast<float2*>(sc_ptr) = make_float2(v0 * inv_scale, v1 * inv_scale);
                            } else if (col < complete) {
                                *sc_ptr = v0 * inv_scale;
                            }
                        }
                    }
                }
            }
        }
        if (ahead) {
            qmm_frag::wait<0>();
            __syncthreads();
        }
    }
    qmm_frag::grid_launch();
}
template <int R, int HI>
__global__ void __launch_bounds__(256) scores(const __nv_bfloat16* __restrict__ IQ,
                                              const __nv_bfloat16* __restrict__ POOLED, const int* __restrict__ POS0,
                                              float* __restrict__ SC, int NB, int RATIO, int TOP, int rows) {
    scores_body<R, HI, false>(IQ, POOLED, POS0, SC, NB, RATIO, TOP, rows, Pg{});
}

// Decode-specialized Tensor-Core QSA indexer scorer: R=4 rows, HI=4 heads, 4 active warps (128 threads, 0 idle warps),
// span=64 pooled blocks (4x more CTAs on 4K-64K decode!), 22.3 KiB SMEM -> 4 CTAs/SM.
template <bool PAGED, bool RUNTIME_PAGED = false>
__device__ __forceinline__ void scores_body_d4(const __nv_bfloat16* __restrict__ IQ,
                                               const __nv_bfloat16* __restrict__ POOLED, const int* __restrict__ POS0,
                                               float* __restrict__ SC, int NB, int RATIO, int TOP, int rows,
                                               const Pg& pg) {
    constexpr int R = 4, HI = 4;
    const int r0 = blockIdx.x * R;
    const int b_base = blockIdx.y * 64;
    const int pos0 = POS0[0];
    const int last = min(r0 + R, rows) - 1;
    const int cmax = (pos0 + last + 1) / RATIO;
    if (cmax <= TOP || b_base >= cmax) return;
    qmm_frag::grid_wait();

    __shared__ __align__(16) __nv_bfloat16 qs[R * HI][DI + 8];       // [16][136] = 4,352 B
    __shared__ __align__(16) __nv_bfloat16 ks[2][32][DI + 8];        // [2][32][136] = 17,408 B (22.3 KiB total -> 4 CTAs/SM)
    __shared__ long long blk_off[(PAGED || RUNTIME_PAGED) ? 2 : 1][(PAGED || RUNTIME_PAGED) ? 32 : 1];

    const int tid = threadIdx.x, wn = tid >> 5, lane = tid & 31;
    const int g8 = lane >> 2, t4 = lane & 3;
    const bool use_pg = PAGED || (RUNTIME_PAGED && pg.pt != nullptr);
    const int ptok_r = (PAGED || RUNTIME_PAGED) ? (pg.ptok / RATIO) : 0;

    for (int e = tid; e < (R * HI) * (DI / 8); e += 128) {
        const int rh = e >> 4, c8 = (e & 15) * 8;
        const int ri = rh >> 2;
        const int r = min(r0 + ri, rows - 1);
        qmm_frag::cp16z(&qs[rh][c8], IQ + (static_cast<long long>(r) * HI + (rh & 3)) * DI + c8, r0 + ri < rows);
    }
    qmm_frag::commit();

    auto prep_blk = [&](int b0, int sbuf) {
        if constexpr (PAGED || RUNTIME_PAGED) {
            if (use_pg && tid < 32) {
                const int b = b0 + tid;
                blk_off[sbuf][tid] = page_row(pg, min(b, cmax - 1), ptok_r, DI);
            }
        }
    };
    auto issue_ks = [&](int b0, int sbuf) {
        for (int e = tid; e < 32 * (DI / 8); e += 128) {
            const int bi = e >> 4, c8 = (e & 15) * 8;
            const int b = b0 + bi;
            const long long off = (PAGED || RUNTIME_PAGED) && use_pg
                                      ? blk_off[sbuf][bi]
                                      : static_cast<long long>(min(b, cmax - 1)) * DI;
            qmm_frag::cp16z(&ks[sbuf][bi][c8], POOLED + off + c8, b < cmax);
        }
        qmm_frag::commit();
    };

    if constexpr (PAGED || RUNTIME_PAGED) {
        if (use_pg) {
            prep_blk(b_base, 0);
            __syncthreads();
        }
    }
    issue_ks(b_base, 0);
    if (b_base + 32 < cmax) prep_blk(b_base + 32, 1);
    qmm_frag::wait<0>();
    __syncthreads();

    constexpr float inv_scale = INV_SCALE;
    for (int bt = 0, it = 0; bt < 64; bt += 32, ++it) {
        const int b0 = b_base + bt;
        if (b0 >= cmax) break;
        const int buf = it & 1;
        const bool ahead = (bt + 32 < 64) && (b0 + 32 < cmax);
        if (ahead) issue_ks(b0 + 32, buf ^ 1);

        float acc[4] = {};
#pragma unroll 2
        for (int k0 = 0; k0 < DI; k0 += 16) {
            uint32_t a[4], b[2];
            qmm_frag::ldmatrix4(a, &qs[lane & 15][k0 + (lane >> 4) * 8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(b[0]), "=r"(b[1])
                         : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&ks[buf][wn * 8 + (lane & 7)][k0 + ((lane >> 3) & 1) * 8]))));
            qmm_frag::mma(acc, a, b[0], b[1]);
        }
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            float v0 = fmaxf(acc[2 * hh], 0.0f);
            float v1 = fmaxf(acc[2 * hh + 1], 0.0f);
            v0 = __fadd_rn(v0, __shfl_xor_sync(0xffffffffu, v0, 4));
            v0 = __fadd_rn(v0, __shfl_xor_sync(0xffffffffu, v0, 8));
            v1 = __fadd_rn(v1, __shfl_xor_sync(0xffffffffu, v1, 4));
            v1 = __fadd_rn(v1, __shfl_xor_sync(0xffffffffu, v1, 8));
            if ((g8 & 3) == 0) {
                const int ri = hh * 2 + (g8 >> 2);
                const int r = r0 + ri;
                if (r < rows) {
                    const int complete = (pos0 + r + 1) / RATIO;
                    if (complete > TOP) {
                        const int col = b0 + wn * 8 + 2 * t4;
                        float* sc_ptr = SC + static_cast<long long>(r) * NB + col;
                        if (col + 1 < complete) {
                            *reinterpret_cast<float2*>(sc_ptr) = make_float2(v0 * inv_scale, v1 * inv_scale);
                        } else if (col < complete) {
                            *sc_ptr = v0 * inv_scale;
                        }
                    }
                }
            }
        }
        if (ahead) {
            qmm_frag::wait<0>();
            __syncthreads();
        }
    }
    qmm_frag::grid_launch();
}

// MTP-8 / prefill / multi-lane 1-pass QSA scorer (R=16 rows, HI=4 heads, span=64 blocks, 256 threads, 34.8 KiB SMEM -> 2 CTAs/SM):
// reads POOLED 1x instead of 2-3x for rows=5..16 (same span=64 grid.y as d4 -> 0 graph-key change!).
template <bool PAGED, bool RUNTIME_PAGED = false>
__device__ __forceinline__ void scores_body_d16(const __nv_bfloat16* __restrict__ IQ,
                                                const __nv_bfloat16* __restrict__ POOLED, const int* __restrict__ POS0,
                                                float* __restrict__ SC, int NB, int RATIO, int TOP, int rows,
                                                const Pg& pg) {
    constexpr int R = 16, HI = 4;
    const int r0 = blockIdx.x * R;
    const int b_base = blockIdx.y * 64;
    const int pos0 = POS0[0];
    const int last = min(r0 + R, rows) - 1;
    const int cmax = (pos0 + last + 1) / RATIO;
    if (cmax <= TOP || b_base >= cmax) return;
    qmm_frag::grid_wait();

    __shared__ __align__(16) __nv_bfloat16 qs[R * HI][DI + 8];       // [64][136] = 17,408 B
    __shared__ __align__(16) __nv_bfloat16 ks[2][32][DI + 8];        // [2][32][136] = 17,408 B (34.8 KiB -> 2 CTAs/SM)
    __shared__ long long blk_off[(PAGED || RUNTIME_PAGED) ? 2 : 1][(PAGED || RUNTIME_PAGED) ? 32 : 1];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g8 = lane >> 2, t4 = lane & 3;
    const int wm = warp >> 2, wn = warp & 3;
    const bool use_pg = PAGED || (RUNTIME_PAGED && pg.pt != nullptr);
    const int ptok_r = (PAGED || RUNTIME_PAGED) ? (pg.ptok / RATIO) : 0;

    for (int e = tid; e < (R * HI) * (DI / 8); e += 256) {
        const int rh = e >> 4, c8 = (e & 15) * 8;
        const int ri = rh >> 2;
        const int r = min(r0 + ri, rows - 1);
        qmm_frag::cp16z(&qs[rh][c8], IQ + (static_cast<long long>(r) * HI + (rh & 3)) * DI + c8, r0 + ri < rows);
    }
    qmm_frag::commit();

    auto prep_blk = [&](int b0, int sbuf) {
        if constexpr (PAGED || RUNTIME_PAGED) {
            if (use_pg && tid < 32) {
                const int b = b0 + tid;
                blk_off[sbuf][tid] = page_row(pg, min(b, cmax - 1), ptok_r, DI);
            }
        }
    };
    auto issue_ks = [&](int b0, int sbuf) {
        for (int e = tid; e < 32 * (DI / 8); e += 256) {
            const int bi = e >> 4, c8 = (e & 15) * 8;
            const int b = b0 + bi;
            const long long off = (PAGED || RUNTIME_PAGED) && use_pg
                                      ? blk_off[sbuf][bi]
                                      : static_cast<long long>(min(b, cmax - 1)) * DI;
            qmm_frag::cp16z(&ks[sbuf][bi][c8], POOLED + off + c8, b < cmax);
        }
        qmm_frag::commit();
    };

    if constexpr (PAGED || RUNTIME_PAGED) {
        if (use_pg) {
            prep_blk(b_base, 0);
            __syncthreads();
        }
    }
    issue_ks(b_base, 0);
    if (b_base + 32 < cmax) prep_blk(b_base + 32, 1);
    qmm_frag::wait<0>();
    __syncthreads();

    constexpr float inv_scale = INV_SCALE;
    for (int bt = 0, it = 0; bt < 64; bt += 32, ++it) {
        const int b0 = b_base + bt;
        if (b0 >= cmax) break;
        const int buf = it & 1;
        const bool ahead = (bt + 32 < 64) && (b0 + 32 < cmax);
        if (ahead) issue_ks(b0 + 32, buf ^ 1);

#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int row_base = (mt * 2 + wm) * 4;
            if (r0 + row_base >= rows) continue;
            float acc[4] = {};
#pragma unroll 2
            for (int k0 = 0; k0 < DI; k0 += 16) {
                uint32_t a[4], b[2];
                qmm_frag::ldmatrix4(a, &qs[(mt * 2 + wm) * 16 + (lane & 15)][k0 + (lane >> 4) * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                             : "=r"(b[0]), "=r"(b[1])
                             : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&ks[buf][wn * 8 + (lane & 7)][k0 + ((lane >> 3) & 1) * 8]))));
                qmm_frag::mma(acc, a, b[0], b[1]);
            }
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                float v0 = fmaxf(acc[2 * hh], 0.0f);
                float v1 = fmaxf(acc[2 * hh + 1], 0.0f);
                v0 = __fadd_rn(v0, __shfl_xor_sync(0xffffffffu, v0, 4));
                v0 = __fadd_rn(v0, __shfl_xor_sync(0xffffffffu, v0, 8));
                v1 = __fadd_rn(v1, __shfl_xor_sync(0xffffffffu, v1, 4));
                v1 = __fadd_rn(v1, __shfl_xor_sync(0xffffffffu, v1, 8));
                if ((g8 & 3) == 0) {
                    const int ri = row_base + hh * 2 + (g8 >> 2);
                    const int r = r0 + ri;
                    if (r < rows) {
                        const int complete = (pos0 + r + 1) / RATIO;
                        if (complete > TOP) {
                            const int col = b0 + wn * 8 + 2 * t4;
                            float* sc_ptr = SC + static_cast<long long>(r) * NB + col;
                            if (col + 1 < complete) {
                                *reinterpret_cast<float2*>(sc_ptr) = make_float2(v0 * inv_scale, v1 * inv_scale);
                            } else if (col < complete) {
                                *sc_ptr = v0 * inv_scale;
                            }
                        }
                    }
                }
            }
        }
        if (ahead) {
            qmm_frag::wait<0>();
            __syncthreads();
        }
    }
    qmm_frag::grid_launch();
}

// ============================================================================================================
// Unified W8A8 FP8 E4M3 QSA Scorer (R in {4, 8, 16}, HI=4, DI=128, SPAN in {64, 256}, 144 B/block POOLED)
// - Direct-to-FP8 query quantization (0 BF16 qs in SMEM, 0 prologue barriers)
// - 17.0 KiB SMEM for d16 (down from 35.5 KiB -> 4-5 CTAs/SM!), 1 cp16z/thread (half), 4x FP8 QMMA TC!
// - Algebraically exact ReLU: s_k(b) * sum_h( ReLU(q_hat_h . k_hat_b) * (s_{q,h} * INV_SCALE) )
// ============================================================================================================
static __device__ __forceinline__ uint32_t qsa_bf16x4_to_e4m3x4(const uint2 v, float inv) {
#if __CUDA_ARCH__ >= 890
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    uint16_t e0, e1;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e0) : "f"(__fmul_rn(f0.x, inv)), "f"(__fmul_rn(f0.y, inv)));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e1) : "f"(__fmul_rn(f1.x, inv)), "f"(__fmul_rn(f1.y, inv)));
    return static_cast<uint32_t>(e0) | (static_cast<uint32_t>(e1) << 16);
#else
    return 0u;
#endif
}

static __device__ __forceinline__ float qsa_max_abs_u4(const uint4 w) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&w);
    const float2 f0 = __bfloat1622float2(p[0]);
    const float2 f1 = __bfloat1622float2(p[1]);
    const float2 f2 = __bfloat1622float2(p[2]);
    const float2 f3 = __bfloat1622float2(p[3]);
    float m = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    m = fmaxf(m, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    return m;
}

template <int R, int SPAN, bool PAGED, bool RUNTIME_PAGED = false>
__device__ __forceinline__ void scores_body_fp8(const __nv_bfloat16* __restrict__ IQ,
                                                const __nv_bfloat16* __restrict__ POOLED, const int* __restrict__ POS0,
                                                float* __restrict__ SC, int NB, int RATIO, int TOP, int rows,
                                                const Pg& pg) {
#if __CUDA_ARCH__ >= 890
    constexpr int HI = 4;
    constexpr int THREADS = (R == 4) ? 128 : 256;
    constexpr int MT = (R == 64) ? 8 : ((R == 16) ? 2 : 1);
    const int r0 = blockIdx.x * R;
    const int b_base = blockIdx.y * SPAN;
    const int pos0 = POS0[0];
    const int last = min(r0 + R, rows) - 1;
    const int cmax = (RATIO == 4) ? ((pos0 + last + 1) >> 2) : ((pos0 + last + 1) / RATIO);
    if (cmax <= TOP || b_base >= cmax) return;
    qmm_frag::grid_wait();

    __shared__ __align__(16) uint8_t qs_fp8[R * HI][128];
    __shared__ __align__(16) uint8_t ks_fp8[2][32][128];
    __shared__ float q_scale[R * HI];
    __shared__ float k_scale[2][32];
    __shared__ long long blk_off[(PAGED || RUNTIME_PAGED) ? 2 : 1][(PAGED || RUNTIME_PAGED) ? 32 : 1];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g8 = lane >> 2, t4 = lane & 3;
    const int wm = (R == 4) ? 0 : (warp >> 2);
    const int wn = (R == 4) ? warp : (warp & 3);
    const bool use_pg = PAGED || (RUNTIME_PAGED && pg.pt != nullptr);
    const int ptok_r = (PAGED || RUNTIME_PAGED) ? (RATIO == 4 ? (pg.ptok >> 2) : (pg.ptok / RATIO)) : 0;

    // Direct-to-FP8 query quantization into XOR-swizzled qs_fp8[R*HI][128] (zero BF16 qs in SMEM!).
    if constexpr (R == 64) {
        // 256 query rows = 4 passes of 64 rows x 4 threads/row (100% coalesced uint4 loads, 41.75 KiB SMEM -> 2 CTAs/SM, 4x fewer POOLED reads!).
        const int qc = tid & 3;
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
        for (int pass = 0; pass < 4; ++pass) {
            const int qr = pass * 64 + (tid >> 2);
            const int ri = qr >> 2;
            const bool valid = (r0 + ri) < rows;
            uint4 v0 = z4, v1 = z4, v2 = z4, v3 = z4;
            float am = 0.0f;
            if (valid) {
                const uint4* src = reinterpret_cast<const uint4*>(IQ + (static_cast<long long>(r0 + ri) * HI + (qr & 3)) * DI + qc * 32);
                v0 = src[0]; v1 = src[1]; v2 = src[2]; v3 = src[3];
                am = fmaxf(fmaxf(qsa_max_abs_u4(v0), qsa_max_abs_u4(v1)), fmaxf(qsa_max_abs_u4(v2), qsa_max_abs_u4(v3)));
            }
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            if (qc == 0) q_scale[qr] = valid ? __fmul_rn(__fmul_rn(am, 1.0f / 448.0f), INV_SCALE) : 0.0f;
            const float qinv = (valid && am > 0.0f) ? __fdividef(448.0f, am) : 0.0f;
            const uint4 q0 = make_uint4(
                qsa_bf16x4_to_e4m3x4(make_uint2(v0.x, v0.y), qinv), qsa_bf16x4_to_e4m3x4(make_uint2(v0.z, v0.w), qinv),
                qsa_bf16x4_to_e4m3x4(make_uint2(v1.x, v1.y), qinv), qsa_bf16x4_to_e4m3x4(make_uint2(v1.z, v1.w), qinv));
            const uint4 q1 = make_uint4(
                qsa_bf16x4_to_e4m3x4(make_uint2(v2.x, v2.y), qinv), qsa_bf16x4_to_e4m3x4(make_uint2(v2.z, v2.w), qinv),
                qsa_bf16x4_to_e4m3x4(make_uint2(v3.x, v3.y), qinv), qsa_bf16x4_to_e4m3x4(make_uint2(v3.z, v3.w), qinv));
            *reinterpret_cast<uint4*>(&qs_fp8[qr][((qc * 2 + 0) ^ (qr & 7)) * 16]) = q0;
            *reinterpret_cast<uint4*>(&qs_fp8[qr][((qc * 2 + 1) ^ (qr & 7)) * 16]) = q1;
        }
    } else if constexpr (R == 16) {
        // 256 threads / 64 query rows = 4 threads/row (32 BF16 = 4 uint4s per thread).
        const int qr = tid >> 2, qc = tid & 3;
        const int ri = qr >> 2;
        const bool valid = (r0 + ri) < rows;
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        uint4 v0 = z4, v1 = z4, v2 = z4, v3 = z4;
        float am = 0.0f;
        if (valid) {
            const uint4* src = reinterpret_cast<const uint4*>(IQ + (static_cast<long long>(r0 + ri) * HI + (qr & 3)) * DI + qc * 32);
            v0 = src[0]; v1 = src[1]; v2 = src[2]; v3 = src[3];
            am = fmaxf(fmaxf(qsa_max_abs_u4(v0), qsa_max_abs_u4(v1)), fmaxf(qsa_max_abs_u4(v2), qsa_max_abs_u4(v3)));
        }
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        if (qc == 0) q_scale[qr] = valid ? __fmul_rn(__fmul_rn(am, 1.0f / 448.0f), INV_SCALE) : 0.0f;
        const float qinv = (valid && am > 0.0f) ? __fdividef(448.0f, am) : 0.0f;
        const uint4 q0 = make_uint4(
            qsa_bf16x4_to_e4m3x4(make_uint2(v0.x, v0.y), qinv), qsa_bf16x4_to_e4m3x4(make_uint2(v0.z, v0.w), qinv),
            qsa_bf16x4_to_e4m3x4(make_uint2(v1.x, v1.y), qinv), qsa_bf16x4_to_e4m3x4(make_uint2(v1.z, v1.w), qinv));
        const uint4 q1 = make_uint4(
            qsa_bf16x4_to_e4m3x4(make_uint2(v2.x, v2.y), qinv), qsa_bf16x4_to_e4m3x4(make_uint2(v2.z, v2.w), qinv),
            qsa_bf16x4_to_e4m3x4(make_uint2(v3.x, v3.y), qinv), qsa_bf16x4_to_e4m3x4(make_uint2(v3.z, v3.w), qinv));
        *reinterpret_cast<uint4*>(&qs_fp8[qr][((qc * 2 + 0) ^ (qr & 7)) * 16]) = q0;
        *reinterpret_cast<uint4*>(&qs_fp8[qr][((qc * 2 + 1) ^ (qr & 7)) * 16]) = q1;
    } else {
        // R=8 (256t / 32 rows) or R=4 (128t / 16 rows) = 8 threads/row (16 BF16 = 2 uint4s per thread).
        const int qr = tid >> 3, qc = tid & 7;
        const int ri = qr >> 2;
        const bool valid = (r0 + ri) < rows;
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        uint4 v0 = z4, v1 = z4;
        float am = 0.0f;
        if (valid) {
            const uint4* src = reinterpret_cast<const uint4*>(IQ + (static_cast<long long>(r0 + ri) * HI + (qr & 3)) * DI + qc * 16);
            v0 = src[0]; v1 = src[1];
            am = fmaxf(qsa_max_abs_u4(v0), qsa_max_abs_u4(v1));
        }
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        if (qc == 0) q_scale[qr] = valid ? __fmul_rn(__fmul_rn(am, 1.0f / 448.0f), INV_SCALE) : 0.0f;
        const float qinv = (valid && am > 0.0f) ? __fdividef(448.0f, am) : 0.0f;
        const uint4 q0 = make_uint4(
            qsa_bf16x4_to_e4m3x4(make_uint2(v0.x, v0.y), qinv), qsa_bf16x4_to_e4m3x4(make_uint2(v0.z, v0.w), qinv),
            qsa_bf16x4_to_e4m3x4(make_uint2(v1.x, v1.y), qinv), qsa_bf16x4_to_e4m3x4(make_uint2(v1.z, v1.w), qinv));
        *reinterpret_cast<uint4*>(&qs_fp8[qr][(qc ^ (qr & 7)) * 16]) = q0;
    }

    auto prep_blk = [&](int b0, int sbuf) {
        if constexpr (PAGED || RUNTIME_PAGED) {
            if (use_pg && tid < 32) {
                const int b = b0 + tid;
                blk_off[sbuf][tid] = page_row(pg, min(b, cmax - 1), ptok_r, POOLED_FP8_BF16);
            }
        }
    };
    auto issue_ks = [&](int b0, int sbuf) {
        for (int e = tid; e < 32 * 8; e += THREADS) {
            const int bi = e >> 3, w = e & 7;
            const int b = b0 + bi;
            const long long off = (PAGED || RUNTIME_PAGED) && use_pg
                                      ? blk_off[sbuf][bi]
                                      : static_cast<long long>(min(b, cmax - 1)) * POOLED_FP8_BF16;
            const uint8_t* src = reinterpret_cast<const uint8_t*>(POOLED + off);
            qmm_frag::cp16z(&ks_fp8[sbuf][bi][(w ^ (bi & 7)) * 16], src + w * 16, b < cmax);
            if (w == 0) k_scale[sbuf][bi] = (b < cmax) ? __ldg(reinterpret_cast<const float*>(src + 128)) : 0.0f;
        }
        qmm_frag::commit();
    };

    if constexpr (PAGED || RUNTIME_PAGED) {
        if (use_pg) {
            prep_blk(b_base, 0);
            __syncthreads();
        }
    }
    issue_ks(b_base, 0);
    if (SPAN > 32 && b_base + 32 < cmax) prep_blk(b_base + 32, 1);
    qmm_frag::wait<0>();
    __syncthreads();

    for (int bt = 0, it = 0; bt < SPAN; bt += 32, ++it) {
        const int b0 = b_base + bt;
        if (b0 >= cmax) break;
        const int buf = it & 1;
        const bool ahead = (bt + 32 < SPAN) && (b0 + 32 < cmax);
        if (ahead) issue_ks(b0 + 32, buf ^ 1);
        if (bt + 64 < SPAN && b0 + 64 < cmax) prep_blk(b0 + 64, buf);

        const float ks0 = k_scale[buf][wn * 8 + 2 * t4];
        const float ks1 = k_scale[buf][wn * 8 + 2 * t4 + 1];
#pragma unroll 1
        for (int mt = 0; mt < MT; ++mt) {
            const int m_base = (mt * 2 + wm) * 16;
            const int row_base = m_base >> 2;
            if (r0 + row_base >= rows) continue;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t a[4], b[2];
                const int qr = m_base + (lane & 15);
                const int qw = (ks * 2 + (lane >> 4)) ^ (qr & 7);
                qmm_frag::ldmatrix4(a, &qs_fp8[qr][qw * 16]);
                const int kr = wn * 8 + (lane & 7);
                const int kw = (ks * 2 + ((lane >> 3) & 1)) ^ (kr & 7);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                             : "=r"(b[0]), "=r"(b[1])
                             : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&ks_fp8[buf][kr][kw * 16]))));
                asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
            }
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const float qs_h = q_scale[m_base + hh * 8 + g8];
                float v0 = __fmul_rn(fmaxf(acc[2 * hh], 0.0f), qs_h);
                float v1 = __fmul_rn(fmaxf(acc[2 * hh + 1], 0.0f), qs_h);
                v0 = __fadd_rn(v0, __shfl_xor_sync(0xffffffffu, v0, 4));
                v0 = __fadd_rn(v0, __shfl_xor_sync(0xffffffffu, v0, 8));
                v1 = __fadd_rn(v1, __shfl_xor_sync(0xffffffffu, v1, 4));
                v1 = __fadd_rn(v1, __shfl_xor_sync(0xffffffffu, v1, 8));
                if ((g8 & 3) == 0) {
                    const int ri = row_base + hh * 2 + (g8 >> 2);
                    const int r = r0 + ri;
                    if (r < rows) {
                        const int complete = (RATIO == 4) ? ((pos0 + r + 1) >> 2) : ((pos0 + r + 1) / RATIO);
                        if (complete > TOP) {
                            const int col = b0 + wn * 8 + 2 * t4;
                            float* sc_ptr = SC + static_cast<long long>(r) * NB + col;
                            if (col + 1 < complete) {
                                *reinterpret_cast<float2*>(sc_ptr) = make_float2(__fmul_rn(v0, ks0), __fmul_rn(v1, ks1));
                            } else if (col < complete) {
                                *sc_ptr = __fmul_rn(v0, ks0);
                            }
                        }
                    }
                }
            }
        }
        if (ahead) {
            qmm_frag::wait<0>();
            __syncthreads();
        }
    }
    qmm_frag::grid_launch();
#endif
}
}  // namespace qsa_tile

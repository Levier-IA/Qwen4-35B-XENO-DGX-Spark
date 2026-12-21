// One-launch lanes: LP [lane][4] cache addresses; LI positions less first rows, positions, rows, first rows, row lanes.
#pragma once

namespace fn_lanes {
constexpr int MAX = 32;
constexpr int ATT_ROWS = 256;
__device__ __forceinline__ const int* shift(const int* LI, int l) { return LI + l; }
__device__ __forceinline__ const int* pos(const int* LI, int l) { return LI + MAX + l; }
__device__ __forceinline__ int rows(const int* LI, int l) { return LI[2 * MAX + l]; }
__device__ __forceinline__ int row0(const int* LI, int l) { return LI[3 * MAX + l]; }
__device__ __forceinline__ int lane(const int* LI, int r) { return LI[4 * MAX + r]; }
__device__ __forceinline__ __nv_bfloat16* at(const unsigned long long* LP, int l, int k) {
    return reinterpret_cast<__nv_bfloat16*>(LP[4 * l + k]);
}
__device__ __forceinline__ Pg pg(const int* LI, int l) {
    const unsigned long long* p = reinterpret_cast<const unsigned long long*>(LI) - 2 * MAX;
    return Pg{reinterpret_cast<const int*>(p[2 * l]), static_cast<long long>(p[2 * l + 1]), LI[4 * MAX + ATT_ROWS + l]};
}
}  // namespace fn_lanes

// fn_attn_prep over a shared round's rows: each row's caches and position from its lane (deferred LP/Pg load -> STACK:0!).
extern "C" __global__ void __launch_bounds__(256)
    fn_attn_prep_lanes(const __nv_bfloat16* __restrict__ P, const unsigned long long* __restrict__ LP,
                       const int* __restrict__ LI, const float* __restrict__ QW, const float* __restrict__ KW,
                       const float* __restrict__ IW, const float* __restrict__ INV, __nv_bfloat16* __restrict__ Q,
                       __nv_bfloat16* __restrict__ IQ, float eps, int PW, int NQ, int NKV, int NI, int IHD, int HALF) {
    const int l = fn_lanes::lane(LI, blockIdx.x);
    fn_attn_prep_body<false, false, true>(P, fn_lanes::shift(LI, l), QW, KW, IW, INV, Q, nullptr, nullptr,
                                          IQ, nullptr, eps, PW, NQ, NKV, NI, IHD, HALF, nullptr, 0, 0, Pg{}, LP, LI);
}

extern "C" __global__ void __launch_bounds__(256)
    fn_attn_prep_lanes_fp8(const __nv_bfloat16* __restrict__ P, const unsigned long long* __restrict__ LP,
                           const int* __restrict__ LI, const float* __restrict__ QW, const float* __restrict__ KW,
                           const float* __restrict__ IW, const float* __restrict__ INV, __nv_bfloat16* __restrict__ Q,
                           __nv_bfloat16* __restrict__ IQ, float eps, int PW, int NQ, int NKV, int NI, int IHD, int HALF) {
    const int l = fn_lanes::lane(LI, blockIdx.x);
    fn_attn_prep_body<false, true, true>(P, fn_lanes::shift(LI, l), QW, KW, IW, INV, Q, nullptr, nullptr,
                                         IQ, nullptr, eps, PW, NQ, NKV, NI, IHD, HALF, nullptr, 0, 0, Pg{}, LP, LI);
}

// Fused multi-lane attn_prep + race-free RATIO=4 QSA pooling (FP8 KV + FP8 POOLED): skips 10 qsa_pool_lanes launches/step!
extern "C" __global__ void __launch_bounds__(256)
    fn_attn_prep_pool_lanes_fp8(const __nv_bfloat16* __restrict__ P, const unsigned long long* __restrict__ LP,
                                const int* __restrict__ LI, const float* __restrict__ QW, const float* __restrict__ KW,
                                const float* __restrict__ IW, const float* __restrict__ IKW, const float* __restrict__ INV,
                                __nv_bfloat16* __restrict__ Q, __nv_bfloat16* __restrict__ IQ, float eps, int PW,
                                int NQ, int NKV, int NI, int IHD, int HALF) {
    const int l = fn_lanes::lane(LI, blockIdx.x);
    fn_attn_prep_body<false, true, true, true, true>(P, fn_lanes::shift(LI, l), QW, KW, IW, INV, Q, nullptr, nullptr,
                                                     IQ, nullptr, eps, PW, NQ, NKV, NI, IHD, HALF, nullptr, 0, 0, Pg{}, LP, LI, IKW, nullptr);
}

// fn_qsa_pool over a shared round's lanes, lane blockIdx.y: its rows' completed blocks of its own indexer keys (STACK:0!).
extern "C" __global__ void __launch_bounds__(128)
    fn_qsa_pool_lanes(const unsigned long long* __restrict__ LP, const int* __restrict__ LI, const float* __restrict__ W,
                      const float* __restrict__ INV, float eps, int DI, int HALF, int RATIO) {
    const int l = blockIdx.y;
    fn_qsa_pool_body<false, true, false>(nullptr, nullptr, fn_lanes::pos(LI, l), W, INV, eps,
                                         fn_lanes::rows(LI, l), DI, HALF, RATIO, nullptr, 0, 0, Pg{}, LP, LI);
}

extern "C" __global__ void __launch_bounds__(128)
    fn_qsa_pool_lanes_fp8(const unsigned long long* __restrict__ LP, const int* __restrict__ LI, const float* __restrict__ W,
                          const float* __restrict__ INV, float eps, int DI, int HALF, int RATIO) {
    const int l = blockIdx.y;
    fn_qsa_pool_body<false, true, true>(nullptr, nullptr, fn_lanes::pos(LI, l), W, INV, eps,
                                        fn_lanes::rows(LI, l), DI, HALF, RATIO, nullptr, 0, 0, Pg{}, LP, LI);
}

// fn_attn_chunks_ahead over a shared round's rows: each row's keys and values from its lane.
extern "C" __global__ void __launch_bounds__(128)
    fn_attn_chunks_lanes(const __nv_bfloat16* __restrict__ Q, const unsigned long long* __restrict__ LP,
                         const int* __restrict__ LI, float* __restrict__ PO, float* __restrict__ PM, float* __restrict__ PL,
                         const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR, int H,
                         int HK, int G, int CH, int NCH, float SCALE, int IDW, int QSA) {
    const int l = fn_lanes::lane(LI, blockIdx.x);
    const Pg pg = fn_lanes::pg(LI, l);
    attn_chunks<2, false, false, false, false, 1, true>(Q, fn_lanes::at(LP, l, 0), fn_lanes::at(LP, l, 1), fn_lanes::shift(LI, l), PO, PM, PL, IDS, NKR, SPR,
                                                        H, HK, G, CH, NCH, SCALE, IDW, QSA, pg);
}

extern "C" __global__ void __launch_bounds__(128)
    fn_attn_chunks_lanes_fp8(const __nv_bfloat16* __restrict__ Q, const unsigned long long* __restrict__ LP,
                             const int* __restrict__ LI, float* __restrict__ PO, float* __restrict__ PM, float* __restrict__ PL,
                             const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR, int H,
                             int HK, int G, int CH, int NCH, float SCALE, int IDW, int QSA) {
    const int l = fn_lanes::lane(LI, blockIdx.x);
    const Pg pg = fn_lanes::pg(LI, l);
    attn_chunks<1, false, false, false, true, 1, true>(Q, fn_lanes::at(LP, l, 0), fn_lanes::at(LP, l, 1), fn_lanes::shift(LI, l), PO, PM, PL, IDS, NKR, SPR,
                                                       H, HK, G, CH, NCH, SCALE, IDW, QSA, pg);
}

// fn_attn_merge over a shared round's rows: each row's position from its lane.
extern "C" __global__ void __launch_bounds__(256)
    fn_attn_merge_lanes(const float* __restrict__ PO, const float* __restrict__ PM, const float* __restrict__ PL,
                        const int* __restrict__ LI, __nv_bfloat16* __restrict__ OUT, const int* __restrict__ NKR,
                        const int* __restrict__ SPR, int H, int HK, int G, int CH, int NCH, int QSA) {
    fn_attn_merge_body(PO, PM, PL, fn_lanes::shift(LI, fn_lanes::lane(LI, blockIdx.x)), OUT, NKR, SPR, H, HK, G, CH, NCH, QSA);
}

// Fused fn_attn_merge + fn_attn_gate over a shared round's rows: skips s.ao HBM roundtrip and 10 launches/step.
extern "C" __global__ void __launch_bounds__(256)
    fn_attn_merge_gate_lanes(const float* __restrict__ PO, const float* __restrict__ PM, const float* __restrict__ PL,
                             const int* __restrict__ LI, const __nv_bfloat16* __restrict__ P,
                             __nv_bfloat16* __restrict__ OUT, float* __restrict__ XS, const int* __restrict__ NKR,
                             const int* __restrict__ SPR, int H, int HK, int G, int CH, int NCH, int QSA, int PW) {
    fn_attn_merge_gate_body(PO, PM, PL, fn_lanes::shift(LI, fn_lanes::lane(LI, blockIdx.x)), P, OUT, XS, NKR, SPR, H, HK, G, CH, NCH, QSA, PW);
}

// qsa_tile::scores<8, 4> over a shared round's lanes, lane blockIdx.z, on that lane's rows and pooled keys.
extern "C" __global__ void __launch_bounds__(256)
    fn_qsa_scores_lanes(const __nv_bfloat16* __restrict__ IQ, const unsigned long long* __restrict__ LP,
                        const int* __restrict__ LI, float* __restrict__ SC, int NB, int RATIO, int TOP) {
    const int l = blockIdx.z, rows = fn_lanes::rows(LI, l), r0 = fn_lanes::row0(LI, l);
    if (static_cast<int>(blockIdx.x) * 8 >= rows) return;
    const Pg pg = fn_lanes::pg(LI, l);
    qsa_tile::scores_body<8, 4, false, true>(IQ + static_cast<long long>(r0) * 4 * 128, fn_lanes::at(LP, l, 3),
                                             fn_lanes::pos(LI, l), SC + static_cast<long long>(r0) * NB, NB, RATIO, TOP, rows,
                                             pg);
}

// Decode-specialized 4-warp span-64 scorer over a shared round's lanes (max_rows <= 4, low-concurrency 4K-32K decode).
extern "C" __global__ void __launch_bounds__(128)
    fn_qsa_scores_lanes_d4(const __nv_bfloat16* __restrict__ IQ, const unsigned long long* __restrict__ LP,
                           const int* __restrict__ LI, float* __restrict__ SC, int NB, int RATIO, int TOP) {
    const int l = blockIdx.z, rows = fn_lanes::rows(LI, l), r0 = fn_lanes::row0(LI, l);
    if (static_cast<int>(blockIdx.x) * 4 >= rows) return;
    const Pg pg = fn_lanes::pg(LI, l);
    qsa_tile::scores_body_d4<false, true>(IQ + static_cast<long long>(r0) * 4 * 128, fn_lanes::at(LP, l, 3),
                                          fn_lanes::pos(LI, l), SC + static_cast<long long>(r0) * NB, NB, RATIO, TOP, rows,
                                          pg);
}

// 1-pass MTP-8 multi-lane QSA scorer (R=16, span=64, 256 threads): 3x less POOLED reads on CONC_4/8 at 16K+ ctx!
extern "C" __global__ void __launch_bounds__(256)
    fn_qsa_scores_lanes_d16(const __nv_bfloat16* __restrict__ IQ, const unsigned long long* __restrict__ LP,
                            const int* __restrict__ LI, float* __restrict__ SC, int NB, int RATIO, int TOP) {
    const int l = blockIdx.z, rows = fn_lanes::rows(LI, l), r0 = fn_lanes::row0(LI, l);
    if (static_cast<int>(blockIdx.x) * 16 >= rows) return;
    const Pg pg = fn_lanes::pg(LI, l);
    qsa_tile::scores_body_d16<false, true>(IQ + static_cast<long long>(r0) * 4 * 128, fn_lanes::at(LP, l, 3),
                                           fn_lanes::pos(LI, l), SC + static_cast<long long>(r0) * NB, NB, RATIO, TOP, rows,
                                           pg);
}

// W8A8 FP8 E4M3 multi-lane QSA scorers (144 B/block POOLED = 1.78x less BW, 17 KiB SMEM -> 4-5 CTAs/SM!)
extern "C" __global__ void __launch_bounds__(256)
    fn_qsa_scores_lanes_fp8(const __nv_bfloat16* __restrict__ IQ, const unsigned long long* __restrict__ LP,
                            const int* __restrict__ LI, float* __restrict__ SC, int NB, int RATIO, int TOP) {
    const int l = blockIdx.z, rows = fn_lanes::rows(LI, l), r0 = fn_lanes::row0(LI, l);
    if (static_cast<int>(blockIdx.x) * 8 >= rows) return;
    const Pg pg = fn_lanes::pg(LI, l);
    qsa_tile::scores_body_fp8<8, 256, false, true>(IQ + static_cast<long long>(r0) * 4 * 128, fn_lanes::at(LP, l, 3),
                                                   fn_lanes::pos(LI, l), SC + static_cast<long long>(r0) * NB, NB, RATIO, TOP, rows,
                                                   pg);
}

extern "C" __global__ void __launch_bounds__(128)
    fn_qsa_scores_lanes_d4_fp8(const __nv_bfloat16* __restrict__ IQ, const unsigned long long* __restrict__ LP,
                               const int* __restrict__ LI, float* __restrict__ SC, int NB, int RATIO, int TOP) {
    const int l = blockIdx.z, rows = fn_lanes::rows(LI, l), r0 = fn_lanes::row0(LI, l);
    if (static_cast<int>(blockIdx.x) * 4 >= rows) return;
    const Pg pg = fn_lanes::pg(LI, l);
    qsa_tile::scores_body_fp8<4, 64, false, true>(IQ + static_cast<long long>(r0) * 4 * 128, fn_lanes::at(LP, l, 3),
                                                  fn_lanes::pos(LI, l), SC + static_cast<long long>(r0) * NB, NB, RATIO, TOP, rows,
                                                  pg);
}

extern "C" __global__ void __launch_bounds__(256)
    fn_qsa_scores_lanes_d16_fp8(const __nv_bfloat16* __restrict__ IQ, const unsigned long long* __restrict__ LP,
                                const int* __restrict__ LI, float* __restrict__ SC, int NB, int RATIO, int TOP) {
    const int l = blockIdx.z, rows = fn_lanes::rows(LI, l), r0 = fn_lanes::row0(LI, l);
    if (static_cast<int>(blockIdx.x) * 16 >= rows) return;
    const Pg pg = fn_lanes::pg(LI, l);
    qsa_tile::scores_body_fp8<16, 64, false, true>(IQ + static_cast<long long>(r0) * 4 * 128, fn_lanes::at(LP, l, 3),
                                                   fn_lanes::pos(LI, l), SC + static_cast<long long>(r0) * NB, NB, RATIO, TOP, rows,
                                                   pg);
}

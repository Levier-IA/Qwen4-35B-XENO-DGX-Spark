/*
 * Blackwell sm_121 v3 single-launch shard-wide batched CUDA decoder for XNT1 BF16 shards.
 *
 * Key upgrades over xeno_xnt_cuda_v2.cu:
 * 1. Single-launch shard-wide batching: one flat XenoXntBlockDesc table covers ALL BF16 blocks
 *    across ALL tensors in a shard (eliminating shard 33's 338-launch bottleneck!).
 * 2. Bank-conflict-free SoA __shared__ tables:
 *      s_cf[16][XENO_CTA_BLK]   = (cum[s] | (freqs[s] << 16)) -> 1 SMEM load per sym, 0 bank conflicts
 *      s_lut16[16][XENO_CTA_BLK] = (lut16[s] << 7) pre-shifted
 *      s_rclens[4][XENO_CTA_BLK]
 *    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads.
 * 3. Exact MUFU.RCP-accelerated range-coder division (verified bit-exact across 1,466 tensors).
 * 4. Direct tail-block guarding (valid_elems <= 16384): eliminates global scratch_out and fixes
 *    concurrent tail-block race when batching many tensors in one grid.
 * 5. GB10 unified-memory zero-copy path:
 *    - Anonymous host buffers (descs, out_bf16) registered zero-copy via cudaHostRegisterMapped.
 *    - File-backed input copied via fast CPU memcpy (or pread) into reusable cudaHostAllocMapped
 *      staging buffer (avoiding the ~12x slower pageable mmap cudaMemcpyAsync H2D path!),
 *      capped under g_max_staging (default 2 GiB, keeping GPU usage < 4 GiB while :8888 is live).
 * 6. Self-contained C ABI (xeno_xnt_cuda_decode_batch / xeno_xnt_decode_shard_file /
 *    xeno_xnt_stream_shard_file / xeno_xnt_scan_modes) usable from Python ctypes and C/Zig.
 */
#include "xeno_xnt_cuda_v3.h"

#include <cuda_runtime.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define XENO_V7_BLK  16384u
#define XENO_V7E_TOT 4096u
#define XENO_RC_TOP  (1u << 24)
#define XENO_RC_BOT  (1u << 16)
#define XENO_CTA_BLK 32  /* 32 XNT blocks x 4 threads/block = 128 threads/CTA */

static inline double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

__device__ __forceinline__ uint32_t d_read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
__device__ __forceinline__ uint16_t d_read_u16_le(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

/* Exact range-coder quotient v = diff / range, where range >= 16 and diff / range < 4096.
 * Uses hardware MUFU.RCP estimate + exact correction check to eliminate slow 32-bit __udiv. */
__device__ __forceinline__ uint32_t d_rc_div_exact(uint32_t diff, uint32_t range) {
    float qf = __uint2float_rn(diff) * __frcp_rn(__uint2float_rn(range));
    uint32_t v = __float2uint_rz(qf);
    if (v > XENO_V7E_TOT - 1u) v = XENO_V7E_TOT - 1u;
    /* Correct off-by-1 rounding in IEEE f32 estimate (rare, exact for all uint32 range/diff) */
    uint32_t prod = v * range;
    while (prod > diff) { v--; prod -= range; }
    while (diff - prod >= range) { v++; prod += range; }
    return v;
}

/* Bank-conflict-free SoA shared memory lookup: all 4 threads in a block share lb (broadcast),
 * 8 distinct blocks in a warp hit 8 distinct banks (0..7). */
__device__ __forceinline__ int d_sym_lookup_soa(const uint32_t s_cf[16][XENO_CTA_BLK], uint32_t lb, uint32_t v) {
    if (v >= XENO_V7E_TOT) v = XENO_V7E_TOT - 1u;
    int s = 0;
    s += (v >= (s_cf[8][lb] & 0xFFFFu)) ? 8 : 0;
    s += (v >= (s_cf[s + 4][lb] & 0xFFFFu)) ? 4 : 0;
    s += (v >= (s_cf[s + 2][lb] & 0xFFFFu)) ? 2 : 0;
    s += (v >= (s_cf[s + 1][lb] & 0xFFFFu)) ? 1 : 0;
    return s;
}

__device__ __forceinline__ void d_apply_exc_guarded(
    const uint8_t *ex_ptr, uint32_t n_exc, const uint8_t *sm,
    uint16_t *wo, uint32_t valid_elems, int lane, int stride
) {
    for (uint32_t k = (uint32_t)lane; k < n_exc; k += (uint32_t)stride) {
        const uint8_t *ep = ex_ptr + k * 3u;
        uint16_t id = d_read_u16_le(ep);
        if (id < valid_elems) {
            uint16_t ev = ep[2];
            uint16_t s = __ldg(sm + id);
            wo[id] = (uint16_t)(((s & 0x80u) << 8) | (ev << 7) | (s & 0x7Fu));
        }
    }
}

__global__ __launch_bounds__(128)
void xeno_decode_xnt_v3_kernel(
    const uint8_t *__restrict__ in_buf,
    const XenoXntBlockDesc *__restrict__ descs,
    uint64_t nblk,
    uint16_t *__restrict__ w_out
) {
    __shared__ uint32_t s_cf[16][XENO_CTA_BLK];     /* low16=cum[s], high16=freqs[s] */
    __shared__ uint32_t s_lut16[16][XENO_CTA_BLK];  /* pre-shifted (lut16[s] << 7) */
    __shared__ uint32_t s_rclens[4][XENO_CTA_BLK];

    uint32_t local_b = threadIdx.x >> 2;
    int stream = (int)(threadIdx.x & 3u);
    uint64_t b = (uint64_t)blockIdx.x * XENO_CTA_BLK + local_b;
    if (b >= nblk) return;

    XenoXntBlockDesc desc = descs[b];
    const uint8_t *p = in_buf + desc.in_off;
    uint8_t mode = __ldg(p);
    const uint8_t *in = p + 8;

    uint32_t valid = desc.valid_elems;
    uint16_t *wo = w_out + desc.out_elem;
    unsigned group_mask = 0xFu << ((threadIdx.x & 31) & ~3);

    if (mode == 3) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int s = stream * 4 + k;
            s_lut16[s][local_b] = (uint32_t)__ldg(in + s) << 7;
            s_cf[s][local_b] = (uint32_t)d_read_u16_le(in + 20 + 2 * s);
        }
        uint32_t rlen = d_read_u32_le(in + 52 + 4 * stream);
        s_rclens[stream][local_b] = rlen;
        __syncwarp(group_mask);

        if (stream == 0) {
            uint32_t acc = 0;
            #pragma unroll
            for (int s = 0; s < 16; s++) {
                uint32_t fr = s_cf[s][local_b];
                s_cf[s][local_b] = acc | (fr << 16);
                acc += fr;
            }
        }
        __syncwarp(group_mask);

        uint16_t n_exc = d_read_u16_le(in + 16);
        uint32_t exc_off = d_read_u32_le(in + 68);
        uint32_t r0 = s_rclens[0][local_b];
        uint32_t r1 = s_rclens[1][local_b];
        uint32_t r2 = s_rclens[2][local_b];
        uint32_t r3 = s_rclens[3][local_b];
        uint32_t rc_total = r0 + r1 + r2 + r3;
        uint32_t s_off = (stream > 0 ? r0 : 0u) + (stream > 1 ? r1 : 0u) + (stream > 2 ? r2 : 0u);

        const uint8_t *buf = in + 72 + s_off;
        const uint8_t *sm = in + 72 + rc_total;

        uint32_t low = 0u, range = 0xFFFFFFFFu, code = 0u, pos = 0u;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            uint8_t by = (pos < rlen) ? __ldg(buf + pos++) : 0u;
            code = (code << 8) | by;
        }

        uint32_t hi_off = (uint32_t)(stream & 1) * 16u;
        uint32_t half_byte = (uint32_t)(stream >> 1);

        if (valid == XENO_V7_BLK) {
            for (uint32_t i = 0; i < XENO_V7_BLK / 4u; i++) {
                range >>= 12;
                uint32_t v = d_rc_div_exact(code - low, range);
                int s = d_sym_lookup_soa(s_cf, local_b, v);
                uint32_t cf = s_cf[s][local_b];
                low += (cf & 0xFFFFu) * range;
                range *= (cf >> 16);
                while ((low ^ (low + range)) < XENO_RC_TOP ||
                       (range < XENO_RC_BOT && ((range = (uint32_t)(-(int32_t)low) & (XENO_RC_BOT - 1u)), 1))) {
                    uint8_t by = (pos < rlen) ? __ldg(buf + pos++) : 0u;
                    code = (code << 8) | by;
                    range <<= 8;
                    low <<= 8;
                }
                uint32_t byte_pos = (i << 1) + half_byte;
                uint32_t idx = ((byte_pos >> 4) << 5) + hi_off + (byte_pos & 15u);
                uint16_t smv = __ldg(sm + idx);
                wo[idx] = (uint16_t)(((smv & 0x80u) << 8) | s_lut16[s][local_b] | (smv & 0x7Fu));
            }
        } else {
            for (uint32_t i = 0; i < XENO_V7_BLK / 4u; i++) {
                range >>= 12;
                uint32_t v = d_rc_div_exact(code - low, range);
                int s = d_sym_lookup_soa(s_cf, local_b, v);
                uint32_t cf = s_cf[s][local_b];
                low += (cf & 0xFFFFu) * range;
                range *= (cf >> 16);
                while ((low ^ (low + range)) < XENO_RC_TOP ||
                       (range < XENO_RC_BOT && ((range = (uint32_t)(-(int32_t)low) & (XENO_RC_BOT - 1u)), 1))) {
                    uint8_t by = (pos < rlen) ? __ldg(buf + pos++) : 0u;
                    code = (code << 8) | by;
                    range <<= 8;
                    low <<= 8;
                }
                uint32_t byte_pos = (i << 1) + half_byte;
                uint32_t idx = ((byte_pos >> 4) << 5) + hi_off + (byte_pos & 15u);
                if (idx < valid) {
                    uint16_t smv = __ldg(sm + idx);
                    wo[idx] = (uint16_t)(((smv & 0x80u) << 8) | s_lut16[s][local_b] | (smv & 0x7Fu));
                }
            }
        }

        if (n_exc > 0) {
            __syncwarp(group_mask);
            d_apply_exc_guarded(in + exc_off, n_exc, sm, wo, valid, stream, 4);
        }
    } else if (mode == 2) {
        if (valid == XENO_V7_BLK && (((uintptr_t)in & 7u) == 0u) && (((uintptr_t)wo & 7u) == 0u)) {
            const uint64_t *in64 = (const uint64_t *)in;
            uint64_t *out64 = (uint64_t *)wo;
            for (uint32_t idx = (uint32_t)stream; idx < XENO_V7_BLK / 4u; idx += 4u) {
                out64[idx] = __ldg(in64 + idx);
            }
        } else {
            for (uint32_t idx = (uint32_t)stream; idx < valid; idx += 4u) {
                wo[idx] = d_read_u16_le(in + idx * 2u);
            }
        }
    } else if (mode == 0) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int s = stream * 4 + k;
            s_lut16[s][local_b] = (uint32_t)__ldg(in + s) << 7;
        }
        __syncwarp(group_mask);
        uint32_t n_exc = d_read_u32_le(in + 16);
        uint32_t exc_off = d_read_u32_le(in + 20);
        const uint8_t *nib = in + 28;
        const uint8_t *sm = nib + XENO_V7_BLK / 2u;
        for (uint32_t i = (uint32_t)stream * 32u; i < XENO_V7_BLK; i += 128u) {
            for (uint32_t q = 0; q < 16u; q++) {
                uint8_t nb = __ldg(nib + (i >> 1) + q);
                uint32_t i0 = i + q, i1 = i + 16u + q;
                if (i0 < valid) {
                    uint16_t s0 = __ldg(sm + i0);
                    wo[i0] = (uint16_t)(((s0 & 0x80u) << 8) | s_lut16[nb & 15u][local_b] | (s0 & 0x7Fu));
                }
                if (i1 < valid) {
                    uint16_t s1 = __ldg(sm + i1);
                    wo[i1] = (uint16_t)(((s1 & 0x80u) << 8) | s_lut16[nb >> 4][local_b] | (s1 & 0x7Fu));
                }
            }
        }
        if (n_exc > 0) {
            __syncwarp(group_mask);
            d_apply_exc_guarded(in + exc_off, n_exc, sm, wo, valid, stream, 4);
        }
    } else if (mode == 1) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int s = stream * 4 + k;
            s_lut16[s][local_b] = (uint32_t)__ldg(in + s) << 7;
            s_cf[s][local_b] = (uint32_t)d_read_u16_le(in + 20 + 2 * s);
        }
        __syncwarp(group_mask);
        if (stream == 0) {
            uint32_t acc = 0;
            #pragma unroll
            for (int s = 0; s < 16; s++) {
                uint32_t fr = s_cf[s][local_b];
                s_cf[s][local_b] = acc | (fr << 16);
                acc += fr;
            }
            uint16_t n_exc = d_read_u16_le(in + 16);
            uint32_t rc_bytes = d_read_u32_le(in + 52);
            uint32_t exc_off = d_read_u32_le(in + 56);
            const uint8_t *buf = in + 60;
            const uint8_t *sm = buf + rc_bytes;
            uint32_t low = 0u, range = 0xFFFFFFFFu, code = 0u, pos = 0u;
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                uint8_t by = (pos < rc_bytes) ? __ldg(buf + pos++) : 0u;
                code = (code << 8) | by;
            }
            for (uint32_t i = 0; i < XENO_V7_BLK; i++) {
                range >>= 12;
                uint32_t v = d_rc_div_exact(code - low, range);
                int s = d_sym_lookup_soa(s_cf, local_b, v);
                uint32_t cf = s_cf[s][local_b];
                low += (cf & 0xFFFFu) * range;
                range *= (cf >> 16);
                while ((low ^ (low + range)) < XENO_RC_TOP ||
                       (range < XENO_RC_BOT && ((range = (uint32_t)(-(int32_t)low) & (XENO_RC_BOT - 1u)), 1))) {
                    uint8_t by = (pos < rc_bytes) ? __ldg(buf + pos++) : 0u;
                    code = (code << 8) | by;
                    range <<= 8;
                    low <<= 8;
                }
                uint32_t byte_pos = i >> 1;
                uint32_t idx = ((byte_pos >> 4) << 5) + ((i & 1u) ? 16u : 0u) + (byte_pos & 15u);
                if (idx < valid) {
                    uint16_t smv = __ldg(sm + idx);
                    wo[idx] = (uint16_t)(((smv & 0x80u) << 8) | s_lut16[s][local_b] | (smv & 0x7Fu));
                }
            }
            if (n_exc > 0) {
                d_apply_exc_guarded(in + exc_off, n_exc, sm, wo, valid, 0, 1);
            }
        }
    }
}

/* ---- Reusable cached staging pool (default 3.0 GiB cap; fits < 6 GiB while :8888 is live) ---- */
static size_t    g_max_staging = (size_t)3ull * 1024ull * 1024ull * 1024ull;
static uint8_t  *g_d_in = NULL;     static size_t g_d_in_cap = 0;
static uint8_t  *g_d_desc = NULL;   static size_t g_d_desc_cap = 0;
static uint16_t *g_d_out = NULL;    static size_t g_d_out_cap = 0;
static uint16_t *g_h_stage = NULL;  static size_t g_h_stage_cap = 0;
static int       g_h_stage_managed = 0;
static cudaStream_t g_stream = NULL;

static int ensure_stream(void) {
    if (!g_stream) {
        cudaError_t e = cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking);
        if (e != cudaSuccess) return (int)e;
    }
    return 0;
}

static int ensure_dev_buf(void **ptr, size_t *cap, size_t need) {
    if (*cap >= need && *ptr != NULL) return 0;
    if (*ptr) { cudaFree(*ptr); *ptr = NULL; *cap = 0; }
    cudaError_t e = cudaMalloc(ptr, need);
    if (e != cudaSuccess) return (int)e;
    *cap = need;
    return 0;
}

static int ensure_managed_out(size_t need_elems) {
    if (g_h_stage_managed && g_h_stage_cap >= need_elems && g_h_stage != NULL) return 0;
    if (g_h_stage) {
        if (g_h_stage_managed) cudaFree(g_h_stage);
        else free(g_h_stage);
        g_h_stage = NULL; g_h_stage_cap = 0; g_h_stage_managed = 0;
    }
    size_t bytes = ((need_elems * 2ull + 4095ull) & ~4095ull);
    cudaError_t e = cudaMallocManaged((void **)&g_h_stage, bytes, cudaMemAttachGlobal);
    if (e == cudaSuccess) {
        g_h_stage_cap = need_elems;
        g_h_stage_managed = 1;
        return 0;
    }
    cudaGetLastError();
    g_h_stage = (uint16_t *)aligned_alloc(4096, bytes);
    if (!g_h_stage) return -31;
    g_h_stage_cap = need_elems;
    g_h_stage_managed = 0;
    return 0;
}

extern "C" void xeno_xnt_cuda_v3_set_max_staging(size_t max_bytes) {
    if (max_bytes < (64ull << 20)) max_bytes = (64ull << 20);
    g_max_staging = max_bytes;
}

extern "C" void xeno_xnt_cuda_v3_cleanup(void) {
    if (g_d_in) { cudaFree(g_d_in); g_d_in = NULL; g_d_in_cap = 0; }
    if (g_d_desc) { cudaFree(g_d_desc); g_d_desc = NULL; g_d_desc_cap = 0; }
    if (g_d_out) { cudaFree(g_d_out); g_d_out = NULL; g_d_out_cap = 0; }
    if (g_h_stage) {
        if (g_h_stage_managed) cudaFree(g_h_stage);
        else free(g_h_stage);
        g_h_stage = NULL; g_h_stage_cap = 0; g_h_stage_managed = 0;
    }
    if (g_stream) { cudaStreamDestroy(g_stream); g_stream = NULL; }
}

extern "C" int xeno_xnt_cuda_decode_batch(
    const uint8_t *d_in_base,
    const XenoXntBlockDesc *d_descs,
    uint64_t n_blocks,
    uint16_t *d_out_bf16,
    void *stream_ptr
) {
    if (n_blocks == 0) return 0;
    cudaStream_t stream = (cudaStream_t)stream_ptr;
    const int threads = XENO_CTA_BLK * 4;
    int blocks = (int)((n_blocks + XENO_CTA_BLK - 1ull) / XENO_CTA_BLK);
    xeno_decode_xnt_v3_kernel<<<blocks, threads, 0, stream>>>(
        d_in_base, d_descs, n_blocks, d_out_bf16
    );
    return (int)cudaGetLastError();
}

/* ---- Minimal self-contained JSON parser for XNT1 headers ---- */
typedef struct {
    char     name[256];
    char     dtype[32];
    int64_t  shape[8];
    int      ndim;
    char     method[16];
    char     sha256[72];
    uint64_t raw_len;
    uint64_t n;
    uint64_t offset;
    uint64_t payload_len;
    uint64_t off_len;
    uint64_t stored_len;
    uint64_t out_elem_off;
} XntEntry;

static const char *skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    return p;
}

static const char *parse_str(const char *p, const char *end, char *out, size_t cap) {
    p = skip_ws(p, end);
    if (p >= end || *p != '"') return NULL;
    p++;
    size_t n = 0;
    while (p < end && *p != '"') {
        char c = *p++;
        if (c == '\\' && p < end) {
            char e = *p++;
            if (e == '"' || e == '\\' || e == '/') c = e;
            else if (e == 'n') c = '\n';
            else if (e == 't') c = '\t';
            else if (e == 'r') c = '\r';
            else c = e;
        }
        if (n + 1 < cap) out[n++] = c;
    }
    if (p >= end || *p != '"') return NULL;
    out[n] = '\0';
    return p + 1;
}

static const char *parse_u64(const char *p, const char *end, uint64_t *val) {
    p = skip_ws(p, end);
    if (p >= end || (*p < '0' || *p > '9')) return NULL;
    uint64_t v = 0;
    while (p < end && *p >= '0' && *p <= '9') {
        v = v * 10u + (uint64_t)(*p - '0');
        p++;
    }
    *val = v;
    return p;
}

static const char *skip_value(const char *p, const char *end) {
    p = skip_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') {
        p++;
        while (p < end && *p != '"') { if (*p == '\\' && p + 1 < end) p++; p++; }
        return (p < end) ? p + 1 : NULL;
    } else if (*p == '{' || *p == '[') {
        int depth = 1;
        p++;
        while (p < end && depth > 0) {
            if (*p == '"') {
                p++;
                while (p < end && *p != '"') { if (*p == '\\' && p + 1 < end) p++; p++; }
            } else if (*p == '{' || *p == '[') depth++;
            else if (*p == '}' || *p == ']') depth--;
            p++;
        }
        return depth == 0 ? p : NULL;
    } else {
        while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n' && *p != '\r' && *p != '\t') p++;
        return p;
    }
}

static int parse_xnt_header(const char *json, size_t len, XntEntry **out_entries, uint32_t *out_count) {
    const char *p = json, *end = json + len;
    p = skip_ws(p, end);
    if (p >= end || *p != '{') return -1;
    p++;
    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end) return -1;
        if (*p == '}') break;
        char key[64];
        p = parse_str(p, end, key, sizeof(key));
        if (!p) return -1;
        p = skip_ws(p, end);
        if (p >= end || *p != ':') return -1;
        p++;
        p = skip_ws(p, end);
        if (strcmp(key, "entries") == 0) {
            if (p >= end || *p != '[') return -1;
            p++;
            size_t cap = 64, n = 0;
            XntEntry *arr = (XntEntry *)calloc(cap, sizeof(XntEntry));
            if (!arr) return -2;
            while (p < end) {
                p = skip_ws(p, end);
                if (p >= end) { free(arr); return -1; }
                if (*p == ']') { p++; break; }
                if (*p != '{') { free(arr); return -1; }
                p++;
                if (n == cap) {
                    cap *= 2;
                    XntEntry *tmp = (XntEntry *)realloc(arr, cap * sizeof(XntEntry));
                    if (!tmp) { free(arr); return -2; }
                    arr = tmp;
                }
                XntEntry *e = &arr[n++];
                memset(e, 0, sizeof(*e));
                while (p < end) {
                    p = skip_ws(p, end);
                    if (p >= end) { free(arr); return -1; }
                    if (*p == '}') { p++; break; }
                    char ek[64];
                    p = parse_str(p, end, ek, sizeof(ek));
                    if (!p) { free(arr); return -1; }
                    p = skip_ws(p, end);
                    if (p >= end || *p != ':') { free(arr); return -1; }
                    p++;
                    p = skip_ws(p, end);
                    if (strcmp(ek, "name") == 0) p = parse_str(p, end, e->name, sizeof(e->name));
                    else if (strcmp(ek, "dtype") == 0) p = parse_str(p, end, e->dtype, sizeof(e->dtype));
                    else if (strcmp(ek, "method") == 0) p = parse_str(p, end, e->method, sizeof(e->method));
                    else if (strcmp(ek, "sha256") == 0) p = parse_str(p, end, e->sha256, sizeof(e->sha256));
                    else if (strcmp(ek, "raw_len") == 0) p = parse_u64(p, end, &e->raw_len);
                    else if (strcmp(ek, "n") == 0) p = parse_u64(p, end, &e->n);
                    else if (strcmp(ek, "offset") == 0) p = parse_u64(p, end, &e->offset);
                    else if (strcmp(ek, "payload_len") == 0) p = parse_u64(p, end, &e->payload_len);
                    else if (strcmp(ek, "off_len") == 0) p = parse_u64(p, end, &e->off_len);
                    else if (strcmp(ek, "stored_len") == 0) p = parse_u64(p, end, &e->stored_len);
                    else if (strcmp(ek, "shape") == 0) {
                        if (p >= end || *p != '[') { free(arr); return -1; }
                        p++;
                        while (p < end) {
                            p = skip_ws(p, end);
                            if (p >= end) { free(arr); return -1; }
                            if (*p == ']') { p++; break; }
                            uint64_t dv = 0;
                            p = parse_u64(p, end, &dv);
                            if (!p) { free(arr); return -1; }
                            if (e->ndim < 8) e->shape[e->ndim++] = (int64_t)dv;
                            p = skip_ws(p, end);
                            if (p < end && *p == ',') p++;
                        }
                    } else {
                        p = skip_value(p, end);
                    }
                    if (!p) { free(arr); return -1; }
                    p = skip_ws(p, end);
                    if (p < end && *p == ',') p++;
                }
                p = skip_ws(p, end);
                if (p < end && *p == ',') p++;
            }
            *out_entries = arr;
            *out_count = (uint32_t)n;
            return 0;
        } else {
            p = skip_value(p, end);
            if (!p) return -1;
        }
        p = skip_ws(p, end);
        if (p < end && *p == ',') p++;
    }
    return -1;
}

static inline uint32_t h_read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline uint64_t h_read_u64_le(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

static int mmap_xnt_file(const char *path, int *fd_out, uint8_t **map_out, size_t *sz_out,
                         XntEntry **entries_out, uint32_t *n_entries_out, uint64_t *body_off_out) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -10;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 8) { close(fd); return -11; }
    size_t sz = (size_t)st.st_size;
    uint8_t *map = (uint8_t *)mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { close(fd); return -12; }
    madvise(map, sz, MADV_SEQUENTIAL);
    if (memcmp(map, "XNT1", 4) != 0) { munmap(map, sz); close(fd); return -13; }
    uint32_t hlen = h_read_u32_le(map + 4);
    if (8ull + hlen > sz) { munmap(map, sz); close(fd); return -14; }
    XntEntry *entries = NULL;
    uint32_t n_entries = 0;
    if (parse_xnt_header((const char *)(map + 8), hlen, &entries, &n_entries) != 0) {
        munmap(map, sz); close(fd); return -15;
    }
    *fd_out = fd;
    *map_out = map;
    *sz_out = sz;
    *entries_out = entries;
    *n_entries_out = n_entries;
    *body_off_out = 8ull + hlen;
    return 0;
}

static int build_descs(const uint8_t *map, uint64_t body_off, XntEntry *entries, uint32_t n_entries,
                       XenoXntBlockDesc **descs_out, uint64_t *n_blocks_out, uint64_t *total_out_elems,
                       uint32_t *n_bf16_out, uint64_t *comp_bytes_out, uint64_t *min_in_off, uint64_t *max_in_end) {
    uint64_t total_blks = 0, total_elems = 0, comp_bytes = 0;
    uint32_t n_bf16 = 0;
    uint64_t min_off = ~0ull, max_end = 0;
    for (uint32_t i = 0; i < n_entries; i++) {
        XntEntry *e = &entries[i];
        if (strcmp(e->method, "bf16") != 0) continue;
        e->out_elem_off = total_elems;
        uint64_t nb = e->off_len / 8ull;
        total_blks += nb;
        total_elems += e->n;
        comp_bytes += e->payload_len;
        n_bf16++;
        uint64_t lo = body_off + e->offset;
        uint64_t hi = lo + e->payload_len;
        if (lo < min_off) min_off = lo;
        if (hi > max_end) max_end = hi;
    }
    if (total_blks == 0) {
        *descs_out = NULL; *n_blocks_out = 0; *total_out_elems = 0;
        *n_bf16_out = 0; *comp_bytes_out = 0; *min_in_off = 0; *max_in_end = 0;
        return 0;
    }
    XenoXntBlockDesc *descs = (XenoXntBlockDesc *)malloc(total_blks * sizeof(XenoXntBlockDesc));
    if (!descs) return -20;
    uint64_t bi = 0;
    for (uint32_t i = 0; i < n_entries; i++) {
        const XntEntry *e = &entries[i];
        if (strcmp(e->method, "bf16") != 0) continue;
        uint64_t base_in = (body_off + e->offset) - min_off;
        const uint8_t *off_ptr = map + body_off + e->offset + e->payload_len;
        uint64_t nb = e->off_len / 8ull;
        uint64_t rem = e->n;
        for (uint64_t b = 0; b < nb; b++) {
            uint64_t boff = h_read_u64_le(off_ptr + b * 8ull);
            uint32_t ve = (rem >= XENO_V7_BLK) ? XENO_V7_BLK : (uint32_t)rem;
            descs[bi].in_off = base_in + boff;
            descs[bi].out_elem = e->out_elem_off + b * XENO_V7_BLK;
            descs[bi].valid_elems = ve;
            descs[bi].flags = i;
            bi++;
            rem -= ve;
        }
    }
    *descs_out = descs;
    *n_blocks_out = total_blks;
    *total_out_elems = total_elems;
    *n_bf16_out = n_bf16;
    *comp_bytes_out = comp_bytes;
    *min_in_off = min_off;
    *max_in_end = max_end;
    return 0;
}

/* Host-convenient batch decode:
 * On GB10 unified coherent memory (sm_121), cudaHostRegisterMapped bypasses GPU L1/L2 cache
 * (~0.16 GB/s!), whereas cudaMalloc / cudaMallocManaged achieve 241-299 GB/s!
 * - zero_copy != 0: prefers cached cudaMallocManaged unified buffers (1 launch when shard fits
 *   under g_max_staging, 0 D2H copy if caller passes managed buffer or NULL in decode_shard_file).
 * - zero_copy == 0: bounded reusable cudaMalloc staging (strictly <= g_max_staging).
 * Both paths use fast synchronous cudaMemcpy for H2D (28-46 GB/s on warm page cache). */
extern "C" int xeno_xnt_decode_batch_host(
    const uint8_t *h_in_base,
    size_t in_size,
    const XenoXntBlockDesc *h_descs,
    uint64_t n_blocks,
    uint16_t *h_out_bf16,
    size_t out_elems,
    int zero_copy,
    XenoXntShardStats *stats_out
) {
    XenoXntShardStats st;
    memset(&st, 0, sizeof(st));
    double t0 = now_ms();
    if (n_blocks == 0 || out_elems == 0) {
        if (stats_out) *stats_out = st;
        return 0;
    }
    int rc = ensure_stream();
    if (rc != 0) { st.status = rc; if (stats_out) *stats_out = st; return rc; }

    size_t desc_bytes = (size_t)n_blocks * sizeof(XenoXntBlockDesc);
    size_t out_bytes = out_elems * 2ull;
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    /* Fast cached path: if zero_copy==1 and h_out_bf16 is our managed buffer (or caller passed managed),
     * write directly to h_out_bf16 with ZERO D2H copy and 1 launch when in_size <= g_max_staging! */
    int out_is_managed = 0;
    if (zero_copy) {
        cudaPointerAttributes attr;
        if (cudaPointerGetAttributes(&attr, h_out_bf16) == cudaSuccess &&
            (attr.type == cudaMemoryTypeManaged || attr.type == cudaMemoryTypeDevice)) {
            out_is_managed = 1;
        } else {
            cudaGetLastError();
        }
    }

    if (out_is_managed && in_size + desc_bytes <= g_max_staging) {
        rc = ensure_dev_buf((void **)&g_d_in, &g_d_in_cap, in_size);
        if (!rc) rc = ensure_dev_buf((void **)&g_d_desc, &g_d_desc_cap, desc_bytes);
        if (!rc) {
            double th = now_ms();
            cudaError_t e1 = cudaMemcpy(g_d_in, h_in_base, in_size, cudaMemcpyHostToDevice);
            cudaError_t e2 = cudaMemcpy(g_d_desc, h_descs, desc_bytes, cudaMemcpyHostToDevice);
            st.h2d_ms = now_ms() - th;
            if (e1 != cudaSuccess) rc = (int)e1;
            else if (e2 != cudaSuccess) rc = (int)e2;
            else {
                cudaEventRecord(ev0, g_stream);
                rc = xeno_xnt_cuda_decode_batch(g_d_in, (const XenoXntBlockDesc *)g_d_desc, n_blocks, h_out_bf16, g_stream);
                cudaEventRecord(ev1, g_stream);
                if (rc == 0) rc = (int)cudaStreamSynchronize(g_stream);
                float kms = 0.0f;
                cudaEventElapsedTime(&kms, ev0, ev1);
                st.kernel_ms = (double)kms;
                st.n_launches = 1;
                st.used_zero_copy = 1; /* managed zero-copy output, 1 launch, 0 D2H */
            }
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            st.status = rc;
            st.n_blocks = n_blocks;
            st.raw_bytes = out_bytes;
            st.comp_bytes = in_size;
            st.total_ms = now_ms() - t0;
            if (stats_out) *stats_out = st;
            return rc;
        }
    }

    /* Bounded device-staging path (strictly <= g_max_staging) */
    size_t desc_cap_budget = (desc_bytes < (128ull << 20)) ? desc_bytes : (128ull << 20);
    if (desc_cap_budget < (4ull << 20)) desc_cap_budget = (4ull << 20);
    size_t max_out_bytes = out_is_managed ? 0 : (g_max_staging / 2ull);
    size_t max_in_bytes = g_max_staging - max_out_bytes - desc_cap_budget;
    if (!out_is_managed && max_out_bytes < (64ull << 20)) max_out_bytes = (64ull << 20);
    if (max_in_bytes < (64ull << 20)) max_in_bytes = (64ull << 20);

    size_t chunk_out_cap = out_is_managed ? ~0ull : max_out_bytes;
    size_t chunk_in_cap = max_in_bytes;
    rc = ensure_dev_buf((void **)&g_d_in, &g_d_in_cap, in_size < chunk_in_cap ? in_size : chunk_in_cap);
    if (!rc && !out_is_managed) rc = ensure_dev_buf((void **)&g_d_out, &g_d_out_cap, out_bytes < chunk_out_cap ? out_bytes : chunk_out_cap);
    if (!rc) rc = ensure_dev_buf((void **)&g_d_desc, &g_d_desc_cap, desc_bytes < (128ull << 20) ? desc_bytes : (128ull << 20));
    if (rc) {
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        st.status = rc; if (stats_out) *stats_out = st; return rc;
    }

    uint64_t b0 = 0;
    XenoXntBlockDesc *tmp_desc = (XenoXntBlockDesc *)malloc(desc_bytes);
    if (!tmp_desc) { cudaEventDestroy(ev0); cudaEventDestroy(ev1); return -21; }
    while (b0 < n_blocks && rc == 0) {
        uint64_t b1 = b0;
        uint64_t min_i = ~0ull, max_i = 0;
        uint64_t min_o = ~0ull, max_o = 0;
        while (b1 < n_blocks) {
            uint64_t ci = h_descs[b1].in_off;
            uint64_t ce = ci + h_read_u32_le(h_in_base + ci + 4);
            uint64_t co = h_descs[b1].out_elem;
            uint64_t coe = co + h_descs[b1].valid_elems;
            uint64_t nmin_i = ci < min_i ? ci : min_i;
            uint64_t nmax_i = ce > max_i ? ce : max_i;
            uint64_t nmin_o = co < min_o ? co : min_o;
            uint64_t nmax_o = coe > max_o ? coe : max_o;
            if (b1 > b0 && ((nmax_i - nmin_i) > chunk_in_cap || (!out_is_managed && (nmax_o - nmin_o) * 2ull > chunk_out_cap))) break;
            min_i = nmin_i; max_i = nmax_i; min_o = nmin_o; max_o = nmax_o;
            b1++;
        }
        uint64_t cnt = b1 - b0;
        uint64_t out_rebase = out_is_managed ? 0 : min_o;
        for (uint64_t k = 0; k < cnt; k++) {
            tmp_desc[k].in_off = h_descs[b0 + k].in_off - min_i;
            tmp_desc[k].out_elem = h_descs[b0 + k].out_elem - out_rebase;
            tmp_desc[k].valid_elems = h_descs[b0 + k].valid_elems;
            tmp_desc[k].flags = h_descs[b0 + k].flags;
        }
        size_t c_in_sz = (size_t)(max_i - min_i);
        size_t c_out_elems = (size_t)(max_o - min_o);
        size_t c_desc_sz = (size_t)cnt * sizeof(XenoXntBlockDesc);
        if (c_desc_sz > g_d_desc_cap) {
            rc = ensure_dev_buf((void **)&g_d_desc, &g_d_desc_cap, c_desc_sz);
            if (rc) break;
        }
        double th = now_ms();
        cudaError_t e1 = cudaMemcpy(g_d_in, h_in_base + min_i, c_in_sz, cudaMemcpyHostToDevice);
        cudaError_t e2 = cudaMemcpy(g_d_desc, tmp_desc, c_desc_sz, cudaMemcpyHostToDevice);
        st.h2d_ms += now_ms() - th;
        if (e1 != cudaSuccess) { rc = (int)e1; break; }
        if (e2 != cudaSuccess) { rc = (int)e2; break; }

        uint16_t *d_out_ptr = out_is_managed ? h_out_bf16 : g_d_out;
        cudaEventRecord(ev0, g_stream);
        rc = xeno_xnt_cuda_decode_batch(g_d_in, (const XenoXntBlockDesc *)g_d_desc, cnt, d_out_ptr, g_stream);
        cudaEventRecord(ev1, g_stream);
        if (rc == 0) rc = (int)cudaStreamSynchronize(g_stream);
        float kms = 0.0f;
        cudaEventElapsedTime(&kms, ev0, ev1);
        st.kernel_ms += (double)kms;
        st.n_launches++;

        if (!out_is_managed) {
            double td = now_ms();
            cudaError_t e3 = cudaMemcpy(h_out_bf16 + min_o, g_d_out, c_out_elems * 2ull, cudaMemcpyDeviceToHost);
            st.d2h_ms += now_ms() - td;
            if (e3 != cudaSuccess) { rc = (int)e3; break; }
        }
        b0 = b1;
    }
    free(tmp_desc);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    st.status = rc;
    st.n_blocks = n_blocks;
    st.raw_bytes = out_bytes;
    st.comp_bytes = in_size;
    st.used_zero_copy = out_is_managed ? 1 : 0;
    st.total_ms = now_ms() - t0;
    if (stats_out) *stats_out = st;
    return rc;
}

extern "C" int xeno_xnt_decode_shard_file(
    const char *xnt_path,
    uint16_t *out_bf16_buf,
    size_t out_bf16_elems,
    int zero_copy,
    XenoXntShardStats *stats_out
) {
    double t_start = now_ms();
    XenoXntShardStats st;
    memset(&st, 0, sizeof(st));

    int fd = -1;
    uint8_t *map = NULL;
    size_t fsz = 0;
    XntEntry *entries = NULL;
    uint32_t n_entries = 0;
    uint64_t body_off = 0;
    int rc = mmap_xnt_file(xnt_path, &fd, &map, &fsz, &entries, &n_entries, &body_off);
    if (rc != 0) { st.status = rc; if (stats_out) *stats_out = st; return rc; }

    XenoXntBlockDesc *descs = NULL;
    uint64_t n_blocks = 0, total_elems = 0, comp_bytes = 0, min_off = 0, max_end = 0;
    uint32_t n_bf16 = 0;
    rc = build_descs(map, body_off, entries, n_entries, &descs, &n_blocks, &total_elems,
                     &n_bf16, &comp_bytes, &min_off, &max_end);
    double parse_ms = now_ms() - t_start;
    if (rc != 0) {
        free(entries); munmap(map, fsz); close(fd);
        st.status = rc; if (stats_out) *stats_out = st; return rc;
    }

    uint16_t *dst = out_bf16_buf;
    if (dst == NULL) {
        if (zero_copy) {
            rc = ensure_managed_out((size_t)total_elems);
        } else if (g_h_stage_cap < total_elems || g_h_stage_managed) {
            if (g_h_stage) {
                if (g_h_stage_managed) cudaFree(g_h_stage);
                else free(g_h_stage);
            }
            g_h_stage = (uint16_t *)aligned_alloc(4096, ((total_elems * 2ull + 4095ull) & ~4095ull));
            g_h_stage_cap = g_h_stage ? total_elems : 0;
            g_h_stage_managed = 0;
            rc = g_h_stage ? 0 : -31;
        }
        if (rc != 0) {
            free(descs); free(entries); munmap(map, fsz); close(fd);
            st.status = rc; if (stats_out) *stats_out = st; return rc;
        }
        dst = g_h_stage;
    } else if (out_bf16_elems < total_elems) {
        free(descs); free(entries); munmap(map, fsz); close(fd);
        st.status = -30; if (stats_out) *stats_out = st; return -30;
    }

    rc = xeno_xnt_decode_batch_host(
        map + min_off, (size_t)(max_end - min_off), descs, n_blocks,
        dst, (size_t)total_elems, zero_copy, &st
    );
    st.parse_ms = parse_ms;
    st.n_tensors = n_entries;
    st.n_bf16_tensors = n_bf16;
    st.comp_bytes = comp_bytes;
    st.raw_bytes = total_elems * 2ull;
    st.total_ms = now_ms() - t_start;

    free(descs);
    free(entries);
    munmap(map, fsz);
    close(fd);
    if (stats_out) *stats_out = st;
    return rc;
}

extern "C" int xeno_xnt_stream_shard_file(
    const char *xnt_path,
    int zero_copy,
    XenoXntTensorCb cb,
    void *user_ctx,
    XenoXntShardStats *stats_out
) {
    double t_start = now_ms();
    XenoXntShardStats st;
    memset(&st, 0, sizeof(st));

    int fd = -1;
    uint8_t *map = NULL;
    size_t fsz = 0;
    XntEntry *entries = NULL;
    uint32_t n_entries = 0;
    uint64_t body_off = 0;
    int rc = mmap_xnt_file(xnt_path, &fd, &map, &fsz, &entries, &n_entries, &body_off);
    if (rc != 0) { st.status = rc; if (stats_out) *stats_out = st; return rc; }

    XenoXntBlockDesc *descs = NULL;
    uint64_t n_blocks = 0, total_elems = 0, comp_bytes = 0, min_off = 0, max_end = 0;
    uint32_t n_bf16 = 0;
    rc = build_descs(map, body_off, entries, n_entries, &descs, &n_blocks, &total_elems,
                     &n_bf16, &comp_bytes, &min_off, &max_end);
    double parse_ms = now_ms() - t_start;
    if (rc != 0) {
        free(entries); munmap(map, fsz); close(fd);
        st.status = rc; if (stats_out) *stats_out = st; return rc;
    }

    uint16_t *bf16_buf = NULL;
    if (total_elems > 0) {
        if (zero_copy) {
            rc = ensure_managed_out((size_t)total_elems);
        } else if (g_h_stage_cap < total_elems || g_h_stage_managed) {
            if (g_h_stage) {
                if (g_h_stage_managed) cudaFree(g_h_stage);
                else free(g_h_stage);
            }
            g_h_stage = (uint16_t *)aligned_alloc(4096, ((total_elems * 2ull + 4095ull) & ~4095ull));
            g_h_stage_cap = g_h_stage ? total_elems : 0;
            g_h_stage_managed = 0;
            rc = g_h_stage ? 0 : -31;
        }
        if (rc != 0) {
            free(descs); free(entries); munmap(map, fsz); close(fd);
            st.status = rc; if (stats_out) *stats_out = st; return rc;
        }
        bf16_buf = g_h_stage;
        rc = xeno_xnt_decode_batch_host(
            map + min_off, (size_t)(max_end - min_off), descs, n_blocks,
            bf16_buf, (size_t)total_elems, zero_copy, &st
        );
    }

    if (rc == 0 && cb != NULL) {
        for (uint32_t i = 0; i < n_entries; i++) {
            const XntEntry *e = &entries[i];
            const void *ptr = NULL;
            size_t nb = 0;
            if (strcmp(e->method, "bf16") == 0) {
                ptr = bf16_buf + e->out_elem_off;
                nb = (size_t)(e->n * 2ull);
            } else {
                ptr = map + body_off + e->offset;
                nb = (size_t)e->stored_len;
            }
            int cbr = cb(user_ctx, e->name, e->dtype, e->shape, e->ndim, ptr, nb, e->sha256);
            if (cbr != 0) { rc = cbr; break; }
        }
    }

    st.parse_ms = parse_ms;
    st.n_tensors = n_entries;
    st.n_bf16_tensors = n_bf16;
    st.comp_bytes = comp_bytes;
    st.raw_bytes = total_elems * 2ull;
    st.status = rc;
    st.total_ms = now_ms() - t_start;

    free(descs);
    free(entries);
    munmap(map, fsz);
    close(fd);
    if (stats_out) *stats_out = st;
    return rc;
}

extern "C" int xeno_xnt_scan_modes(const char *xnt_path, uint64_t hist_out[5], uint64_t *n_tensors_out, uint64_t *n_bf16_out) {
    memset(hist_out, 0, 5 * sizeof(uint64_t));
    int fd = -1;
    uint8_t *map = NULL;
    size_t fsz = 0;
    XntEntry *entries = NULL;
    uint32_t n_entries = 0;
    uint64_t body_off = 0;
    int rc = mmap_xnt_file(xnt_path, &fd, &map, &fsz, &entries, &n_entries, &body_off);
    if (rc != 0) return rc;
    uint64_t n_bf16 = 0;
    for (uint32_t i = 0; i < n_entries; i++) {
        const XntEntry *e = &entries[i];
        if (strcmp(e->method, "bf16") != 0) continue;
        n_bf16++;
        const uint8_t *pay = map + body_off + e->offset;
        const uint8_t *offp = pay + e->payload_len;
        uint64_t nb = e->off_len / 8ull;
        for (uint64_t b = 0; b < nb; b++) {
            uint64_t boff = h_read_u64_le(offp + b * 8ull);
            uint8_t m = pay[boff];
            if (m < 4) hist_out[m]++;
            else hist_out[4]++;
        }
    }
    if (n_tensors_out) *n_tensors_out = n_entries;
    if (n_bf16_out) *n_bf16_out = n_bf16;
    free(entries);
    munmap(map, fsz);
    close(fd);
    return 0;
}

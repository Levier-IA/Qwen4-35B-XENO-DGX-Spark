#ifndef XENO_XNT_CUDA_V3_H
#define XENO_XNT_CUDA_V3_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define XENO_XNT_BLK_ELEMS 16384u

/* Flat per-block descriptor for single-launch shard-wide GPU decode. (32 bytes) */
typedef struct {
    uint64_t in_off;      /* byte offset from shard payload base to block header [u8 mode][3 pad][u32 total][...] */
    uint64_t out_elem;    /* element offset in flat uint16 output buffer */
    uint32_t valid_elems; /* valid BF16 elements in this block (1..16384) */
    uint32_t flags;       /* optional tensor index / reserved (0) */
} XenoXntBlockDesc;

typedef struct {
    int32_t  status;         /* 0 = OK, non-zero = error code */
    uint32_t n_tensors;      /* total tensors in shard */
    uint32_t n_bf16_tensors; /* tensors decoded via XENO BF16 */
    uint32_t n_launches;     /* number of CUDA kernel grid launches executed */
    uint64_t n_blocks;       /* total XNT blocks launched */
    uint64_t raw_bytes;      /* total decoded output bytes (BF16 tensors) */
    uint64_t comp_bytes;     /* total compressed BF16 payload bytes */
    double   parse_ms;
    double   h2d_ms;
    double   kernel_ms;
    double   d2h_ms;
    double   total_ms;
    int32_t  used_zero_copy; /* 1 if cudaHostRegisterMapped zero-copy path succeeded */
} XenoXntShardStats;

/* Optional callback invoked per tensor in xeno_xnt_stream_shard_file().
 * data_ptr points to decoded/raw tensor bytes (valid for the duration of the call).
 * Return 0 to continue streaming, non-zero to abort. */
typedef int (*XenoXntTensorCb)(
    void *user_ctx,
    const char *name,
    const char *dtype,
    const int64_t *shape,
    int ndim,
    const void *data_ptr,
    size_t nbytes,
    const char *sha256_hex
);

/* Low-level: decode a batch of blocks across any number of tensors in 1 CUDA grid launch.
 * All pointers must be device-accessible (cudaMalloc, cudaMallocManaged, or cudaHostGetDevicePointer). */
int xeno_xnt_cuda_decode_batch(
    const uint8_t *d_in_base,
    const XenoXntBlockDesc *d_descs,
    uint64_t n_blocks,
    uint16_t *d_out_bf16,
    void *stream_ptr
);

/* Host-convenient batch decode using reusable staging (< XENO_XNT_MAX_STAGING_BYTES, default 2 GiB)
 * or GB10 zero-copy mapped host memory when zero_copy != 0. */
int xeno_xnt_decode_batch_host(
    const uint8_t *h_in_base,
    size_t in_size,
    const XenoXntBlockDesc *h_descs,
    uint64_t n_blocks,
    uint16_t *h_out_bf16,
    size_t out_elems,
    int zero_copy,
    XenoXntShardStats *stats_out
);

/* High-level shard decode: mmaps an .xnt shard, builds ONE flat descriptor table for ALL BF16
 * tensors/blocks, and decodes them in 1 CUDA grid launch (or chunked only if output exceeds
 * max staging budget when zero_copy == 0).
 * If out_bf16_buf != NULL, writes concatenated BF16 tensors in header order into it. */
int xeno_xnt_decode_shard_file(
    const char *xnt_path,
    uint16_t *out_bf16_buf,
    size_t out_bf16_elems,
    int zero_copy,
    XenoXntShardStats *stats_out
);

/* High-level streaming loader for C/Zig (e.g. TensorFold zero-disk boot):
 * decodes ALL BF16 tensors in the shard in 1 GPU launch (or chunked under budget), then
 * invokes cb() for every tensor (BF16 + raw) in header order. */
int xeno_xnt_stream_shard_file(
    const char *xnt_path,
    int zero_copy,
    XenoXntTensorCb cb,
    void *user_ctx,
    XenoXntShardStats *stats_out
);

/* Fast C scanner: counts block modes across an .xnt shard.
 * hist_out[0]=mode0(v7), [1]=mode1(v7e), [2]=mode2(raw), [3]=mode3(v7e4), [4]=other. */
int xeno_xnt_scan_modes(const char *xnt_path, uint64_t hist_out[5], uint64_t *n_tensors_out, uint64_t *n_bf16_out);

/* Set maximum reusable device staging budget in bytes (default 2 GiB). */
void xeno_xnt_cuda_v3_set_max_staging(size_t max_bytes);

/* Free internal reusable CUDA staging buffers and stream. */
void xeno_xnt_cuda_v3_cleanup(void);

#ifdef __cplusplus
}
#endif

#endif /* XENO_XNT_CUDA_V3_H */

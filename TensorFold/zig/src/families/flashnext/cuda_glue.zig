//! Flash Next's own glue kernels (flashnext_hc.cu, flashnext_attn.cu) with the core's shared rows: the default path.

const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const Heads = @import("cuda_heads.zig").Heads;

/// The attention tiles' head width and query heads a KV head (flashnext_attn.cu's HD and QR).
const tile_head_dim = 256;
const tile_heads = 16;
/// fn_attn_chunks' staged rows: the query heads, `buffers` 32-key tiles of keys and values (rows padded by 8), bf16 p.
fn chunkSmem(buffers: u32) u32 {
    return (tile_heads + buffers * 2 * 32) * (tile_head_dim + 8) * 2 + tile_heads * (32 + 8) * 2;
}
/// The one-buffer form: a tile's keys, then its values, in the same rows of shared memory.
fn oneSmem() u32 {
    return (tile_heads + 32) * (tile_head_dim + 8) * 2 + tile_heads * (32 + 8) * 2;
}
/// Zero-SMEM-transpose W8A8 FP8 PV layout: q_fp8 (4096 B) + raw_kv[2][32][256] (16384 B) + p_fp8[16][48] (768 B) = 21,248 B (4 CTAs/SM!).
fn kv8Smem() u32 {
    return tile_heads * tile_head_dim + 2 * 32 * tile_head_dim + tile_heads * 48;
}
/// Rows up to which attention reads the next tile ahead (fewer blocks, so latency, not occupancy, sets the time).
pub const ahead_rows = 16;

/// Dynamic decode split-K chunk size (fits existing s.po/pm/pl 20,480 head-chunk budget with zero extra VRAM):
///   - TP2/TP4 (`q_heads <= 8`): BOTH dense short-ctx (<=2051) and sparse use CH=32 (rows<=4) / CH=64 (rows<=16) -> fixes 1-16 CTA starvation on 188 SMs!
///   - TP1 (`q_heads == 16`): dense keeps CH=512 (avoids 4-16x s.po LPDDR5X roundtrips & short-ctx recaptures); sparse uses CH=32/64/128.
pub fn decodeChunkSize(rows: usize, q_heads: usize, sparse_split: bool) usize {
    if (q_heads <= 8) return if (rows <= 4) 32 else if (rows <= 16) 64 else 512;
    if (!sparse_split) return 512;
    return if (rows == 1) 32 else if (rows <= 4) 64 else if (rows <= 16) 128 else 512;
}

pub fn decodeNch(ch: usize, qsa: bool) usize {
    return if (ch == 512) (if (qsa) wt.nch else wt.dense_nch) else cdiv(wt.dense_keys, ch);
}

fn int(x: usize) c_int {
    return @intCast(x);
}

fn cdiv(a: usize, b: usize) usize {
    return (a + b - 1) / b;
}

/// flashnext_attn.cu's Pg, each cache launch's `pg`: its table, elements and positions a page (pt 0: contiguous).
pub const Pg = extern struct { pt: u64 = 0, ps: i64 = 0, ptok: c_int = 0 };

/// The native kernels, by their extern "C" names.
const Fns = struct {
    wb0: cuda.Function,
    wb_moe: cuda.Function,
    wb_slices: cuda.Function,
    wb_bf16: cuda.Function,
    // each writeback with fn_hc_normalize in one block a row (2048 columns, 4 streams): the same bits
    wbn0: cuda.Function,
    wbn_moe: cuda.Function,
    wbn_slices: cuda.Function,
    wbn_bf16: cuda.Function,
    // stream-parallel (grid = (rows, 4, 1)) for decode rows < 64
    wbn0_s4: cuda.Function,
    wbn_moe_s4: cuda.Function,
    wbn_slices_s4: cuda.Function,
    wbn_bf16_s4: cuda.Function,
    tap: cuda.Function, // fn_tap_rows: a drafter's tap of the streams into its ring
    normalize: cuda.Function,
    normalize_cols: cuda.Function, // fn_hc_normalize's bits over 256-column slices (dims a multiple of 256)
    dense_mix8: cuda.Function, // fn_hc_dense_mix's bits, a warp a 32-column group, eight a block
    dense_mix: cuda.Function,
    shared_swiglu: cuda.Function,
    shared_scatter: cuda.Function,
    down: cuda.Function,
    reduce_act: cuda.Function,
    upmix: cuda.Function,
    upmix_up: cuda.Function,
    rinv: cuda.Function,
    mix_h: cuda.Function,
    ple_gate: cuda.Function,
    ple_gate_vec: ?cuda.Function = null,
    ple_conv: cuda.Function,
    add_streams: cuda.Function,
    prep: cuda.Function,
    prep_pool: ?cuda.Function = null,
    prep_media: cuda.Function,
    pool_media: cuda.Function,
    gate: cuda.Function,
    pool: cuda.Function,
    scores: cuda.Function,
    scores_tile: cuda.Function,
    scores_d4: ?cuda.Function = null,
    scores_d4_s256: ?cuda.Function = null,
    scores_d16: ?cuda.Function = null,
    scores_p64: ?cuda.Function = null,
    chunks: cuda.Function,
    chunks_ahead: cuda.Function,
    chunks_one: cuda.Function,
    fused: cuda.Function,
    fused2: cuda.Function,
    fused4: cuda.Function,
    fused_gate: ?cuda.Function = null,
    fused2_gate: ?cuda.Function = null,
    fused4_gate: ?cuda.Function = null,
    fused_gate_q: ?cuda.Function = null,
    fused2_gate_q: ?cuda.Function = null,
    fused4_gate_q: ?cuda.Function = null,
    merge: cuda.Function,
    merge_gate: cuda.Function,
    /// The cache entries through a page table (TF_FLASHNEXT_KV_PAGES).
    prep_paged: cuda.Function,
    prep_pool_paged: ?cuda.Function = null,
    prep_media_paged: cuda.Function,
    pool_paged: cuda.Function,
    pool_media_paged: cuda.Function,
    scores_paged: cuda.Function,
    scores_d4_paged: ?cuda.Function = null,
    scores_d4_s256_paged: ?cuda.Function = null,
    scores_d16_paged: ?cuda.Function = null,
    scores_p64_paged: ?cuda.Function = null,
    chunks_ahead_paged: cuda.Function,
    /// A shared round's lanes in one launch a kernel (flashnext_attn_lanes.cuh, TF_FLASHNEXT_ATTN_LANES=1).
    prep_lanes: cuda.Function,
    prep_pool_lanes: ?cuda.Function = null,
    pool_lanes: cuda.Function,
    scores_lanes: cuda.Function,
    scores_lanes_d4: ?cuda.Function = null,
    scores_lanes_d16: ?cuda.Function = null,
    chunks_lanes: cuda.Function,
    merge_lanes: cuda.Function,
    merge_gate_lanes: cuda.Function,
    chunks_one_paged: cuda.Function,
    fused_paged: cuda.Function,
    fused2_paged: cuda.Function,
    fused4_paged: cuda.Function,
    fused_gate_paged: ?cuda.Function = null,
    fused2_gate_paged: ?cuda.Function = null,
    fused4_gate_paged: ?cuda.Function = null,
    fused_gate_paged_q: ?cuda.Function = null,
    fused2_gate_paged_q: ?cuda.Function = null,
    fused4_gate_paged_q: ?cuda.Function = null,
};

/// The captured entry points our glue replaces, by Triton name (TF_FLASHNEXT_OWNED lists them).
pub const entries = [_][]const u8{ "_embed", "_rmsnorm", "_add_streams", "_attn_prep", "_attn_gate", "_chunks", "_merge", "_pool", "_scores", "_hc_writeback", "_qmm_hcdown", "_hc_reduce_act", "_qmm_upmix", "_ple_gate", "_ple_conv", "_router", "_topk_rows" };

/// The bit of entry `name` in Glue.mixed.
pub fn entryBit(comptime name: []const u8) u32 {
    inline for (entries, 0..) |e, i| if (comptime std.mem.eql(u8, e, name)) return 1 << i;
    @compileError("no entry point " ++ name);
}

/// With a captured set loaded, the entries TF_FLASHNEXT_OWNED names ("all", or Triton names) run ours: an A/B switch.
fn mixedFromEnv() u32 {
    const v = std.mem.span(std.c.getenv("TF_FLASHNEXT_OWNED") orelse return 0);
    if (std.mem.eql(u8, v, "all")) return (1 << entries.len) - 1;
    var bits: u32 = 0;
    var it = std.mem.tokenizeAny(u8, v, ", ");
    while (it.next()) |name| for (entries, 0..) |e, i| if (std.mem.eql(u8, e, name)) {
        bits |= @as(u32, 1) << @intCast(i);
    };
    return bits;
}

pub const Glue = struct {
    /// Entries ours run even with a captured set loaded (TF_FLASHNEXT_OWNED, read once at load).
    mixed: u32 = 0,
    kv8: bool = false,
    pdl: bool = false,
    hc: cuda.Module,
    attn: cuda.Module,
    emb: cuda.embed_rows.EmbedRows,
    norms: cuda.norms.Norms,
    route: cuda.route_rows.RouteRows,
    f: Fns,

    pub fn load(d: *const cuda.Driver) !Glue {
        return loadWith(d, false);
    }

    pub fn loadWith(d: *const cuda.Driver, kv8: bool) !Glue {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var g: Glue = undefined;
        g.mixed = mixedFromEnv();
        g.kv8 = kv8;
        g.hc = try cuda.Module.load(d, cuda.kernels.flashnext_hc);
        errdefer g.hc.unload();
        g.attn = try cuda.Module.load(d, cuda.kernels.flashnext_attn);
        errdefer g.attn.unload();
        g.emb = try cuda.embed_rows.EmbedRows.load(d);
        errdefer g.emb.unload();
        g.norms = try cuda.norms.Norms.load(d);
        errdefer g.norms.unload();
        g.route = try cuda.route_rows.RouteRows.load(d);
        errdefer g.route.unload();
        g.pdl = g.route.pdl;
        g.f = .{
            .wb0 = try g.hc.function("fn_hc_writeback0"),
            .wb_moe = try g.hc.function("fn_hc_writeback_moe"),
            .wb_slices = try g.hc.function("fn_hc_writeback_slices"),
            .wb_bf16 = try g.hc.function("fn_hc_writeback_bf16"),
            .wbn0 = try g.hc.function("fn_hc_writeback_norm0"),
            .wbn_moe = try g.hc.function("fn_hc_writeback_norm_moe"),
            .wbn_slices = try g.hc.function("fn_hc_writeback_norm_slices"),
            .wbn_bf16 = try g.hc.function("fn_hc_writeback_norm_bf16"),
            .wbn0_s4 = try g.hc.function("fn_hc_writeback_norm0_s4"),
            .wbn_moe_s4 = try g.hc.function("fn_hc_writeback_norm_moe_s4"),
            .wbn_slices_s4 = try g.hc.function("fn_hc_writeback_norm_slices_s4"),
            .wbn_bf16_s4 = try g.hc.function("fn_hc_writeback_norm_bf16_s4"),
            .tap = try g.hc.function("fn_tap_rows"),
            .normalize = try g.hc.function("fn_hc_normalize"),
            .normalize_cols = try g.hc.function("fn_hc_normalize_cols"),
            .dense_mix8 = try g.hc.function("fn_hc_dense_mix8"),
            .dense_mix = try g.hc.function("fn_hc_dense_mix"),
            .shared_swiglu = try g.hc.function("fn_shared_swiglu"),
            .shared_scatter = try g.hc.function("fn_shared_scatter"),
            .down = try g.hc.function("fn_hc_down"),
            .reduce_act = try g.hc.function("fn_hc_reduce_act"),
            .upmix = try g.hc.function("fn_hc_upmix"),
            .upmix_up = try g.hc.function("fn_hc_upmix_up"),
            .rinv = try g.hc.function("fn_hc_rinv"),
            .mix_h = try g.hc.function("fn_hc_mix_h"),
            .ple_gate = try g.hc.function("fn_ple_gate"),
            .ple_gate_vec = g.hc.function("fn_ple_gate_vec") catch null,
            .ple_conv = try g.hc.function("fn_ple_conv"),
            .add_streams = try g.hc.function("fn_add_streams"),
            .prep = try g.attn.function(if (kv8) "fn_attn_prep_fp8" else "fn_attn_prep"),
            .prep_pool = if (kv8 and @import("cuda_heads.zig").pooled_fp8) (g.attn.function("fn_attn_prep_pool_fp8") catch null) else null,
            .prep_media = try g.attn.function(if (kv8) "fn_attn_prep_media_fp8" else "fn_attn_prep_media"),
            .pool_media = try g.attn.function(if (kv8 and @import("cuda_heads.zig").pooled_fp8) "fn_qsa_pool_media_fp8" else "fn_qsa_pool_media"),
            .gate = try g.attn.function("fn_attn_gate"),
            .pool = try g.attn.function(if (kv8 and @import("cuda_heads.zig").pooled_fp8) "fn_qsa_pool_fp8" else "fn_qsa_pool"),
            .scores = try g.attn.function("fn_qsa_scores"),
            .scores_tile = try g.attn.function(if (kv8 and @import("cuda_heads.zig").pooled_fp8) "fn_qsa_scores_fp8" else "_ZN8qsa_tile6scoresILi8ELi4EEEvPK13__nv_bfloat16S3_PKiPfiiii"),
            .scores_d4 = g.attn.function(if (kv8 and @import("cuda_heads.zig").pooled_fp8) "fn_qsa_scores_d4_fp8" else "fn_qsa_scores_d4") catch null,
            .scores_d4_s256 = if (kv8 and @import("cuda_heads.zig").pooled_fp8) (g.attn.function("fn_qsa_scores_d4_s256_fp8") catch null) else null,
            .scores_d16 = g.attn.function(if (kv8 and @import("cuda_heads.zig").pooled_fp8) "fn_qsa_scores_d16_fp8" else "fn_qsa_scores_d16") catch null,
            .scores_p64 = if (kv8 and @import("cuda_heads.zig").pooled_fp8) (g.attn.function("fn_qsa_scores_p64_fp8") catch null) else null,
            .chunks = try g.attn.function(if (kv8) "fn_attn_chunks_fp8" else "fn_attn_chunks"),
            .chunks_ahead = try g.attn.function(if (kv8) "fn_attn_chunks_ahead_fp8" else "fn_attn_chunks_ahead"),
            .chunks_one = try g.attn.function(if (kv8) "fn_attn_chunks_one_fp8" else "fn_attn_chunks_one"),
            .fused = try g.attn.function(if (kv8) "fn_attn_fused_fp8" else "fn_attn_fused"),
            .fused2 = try g.attn.function(if (kv8) "fn_attn_fused2_fp8" else "fn_attn_fused2"),
            .fused4 = try g.attn.function(if (kv8) "fn_attn_fused4_fp8" else "fn_attn_fused4"),
            .fused_gate = if (kv8) (g.attn.function("fn_attn_fused_gate_fp8") catch null) else null,
            .fused2_gate = if (kv8) (g.attn.function("fn_attn_fused2_gate_fp8") catch null) else null,
            .fused4_gate = if (kv8) (g.attn.function("fn_attn_fused4_gate_fp8") catch null) else null,
            .fused_gate_q = if (kv8) (g.attn.function("fn_attn_fused_gate_fp8_q") catch null) else null,
            .fused2_gate_q = if (kv8) (g.attn.function("fn_attn_fused2_gate_fp8_q") catch null) else null,
            .fused4_gate_q = if (kv8) (g.attn.function("fn_attn_fused4_gate_fp8_q") catch null) else null,
            .merge = try g.attn.function("fn_attn_merge"),
            .merge_gate = try g.attn.function("fn_attn_merge_gate"),
            .prep_paged = try g.attn.function(if (kv8) "fn_attn_prep_paged_fp8" else "fn_attn_prep_paged"),
            .prep_pool_paged = if (kv8 and @import("cuda_heads.zig").pooled_fp8) (g.attn.function("fn_attn_prep_pool_paged_fp8") catch null) else null,
            .prep_media_paged = try g.attn.function(if (kv8) "fn_attn_prep_media_paged_fp8" else "fn_attn_prep_media_paged"),
            .pool_paged = try g.attn.function(if (kv8 and @import("cuda_heads.zig").pooled_fp8) "fn_qsa_pool_paged_fp8" else "fn_qsa_pool_paged"),
            .pool_media_paged = try g.attn.function(if (kv8 and @import("cuda_heads.zig").pooled_fp8) "fn_qsa_pool_media_paged_fp8" else "fn_qsa_pool_media_paged"),
            .scores_paged = try g.attn.function(if (kv8 and @import("cuda_heads.zig").pooled_fp8) "fn_qsa_scores_paged_fp8" else "fn_qsa_scores_paged"),
            .scores_d4_paged = g.attn.function(if (kv8 and @import("cuda_heads.zig").pooled_fp8) "fn_qsa_scores_d4_paged_fp8" else "fn_qsa_scores_d4_paged") catch null,
            .scores_d4_s256_paged = if (kv8 and @import("cuda_heads.zig").pooled_fp8) (g.attn.function("fn_qsa_scores_d4_s256_paged_fp8") catch null) else null,
            .scores_d16_paged = g.attn.function(if (kv8 and @import("cuda_heads.zig").pooled_fp8) "fn_qsa_scores_d16_paged_fp8" else "fn_qsa_scores_d16_paged") catch null,
            .scores_p64_paged = if (kv8 and @import("cuda_heads.zig").pooled_fp8) (g.attn.function("fn_qsa_scores_p64_paged_fp8") catch null) else null,
            .chunks_ahead_paged = try g.attn.function(if (kv8) "fn_attn_chunks_ahead_paged_fp8" else "fn_attn_chunks_ahead_paged"),
            .prep_lanes = try g.attn.function(if (kv8) "fn_attn_prep_lanes_fp8" else "fn_attn_prep_lanes"),
            .prep_pool_lanes = if (kv8 and @import("cuda_heads.zig").pooled_fp8) (g.attn.function("fn_attn_prep_pool_lanes_fp8") catch null) else null,
            .pool_lanes = try g.attn.function(if (kv8 and @import("cuda_heads.zig").pooled_fp8) "fn_qsa_pool_lanes_fp8" else "fn_qsa_pool_lanes"),
            .scores_lanes = try g.attn.function(if (kv8 and @import("cuda_heads.zig").pooled_fp8) "fn_qsa_scores_lanes_fp8" else "fn_qsa_scores_lanes"),
            .scores_lanes_d4 = g.attn.function(if (kv8 and @import("cuda_heads.zig").pooled_fp8) "fn_qsa_scores_lanes_d4_fp8" else "fn_qsa_scores_lanes_d4") catch null,
            .scores_lanes_d16 = g.attn.function(if (kv8 and @import("cuda_heads.zig").pooled_fp8) "fn_qsa_scores_lanes_d16_fp8" else "fn_qsa_scores_lanes_d16") catch null,
            .chunks_lanes = try g.attn.function(if (kv8) "fn_attn_chunks_lanes_fp8" else "fn_attn_chunks_lanes"),
            .merge_lanes = try g.attn.function("fn_attn_merge_lanes"),
            .merge_gate_lanes = try g.attn.function("fn_attn_merge_gate_lanes"),
            .chunks_one_paged = try g.attn.function(if (kv8) "fn_attn_chunks_one_paged_fp8" else "fn_attn_chunks_one_paged"),
            .fused_paged = try g.attn.function(if (kv8) "fn_attn_fused_paged_fp8" else "fn_attn_fused_paged"),
            .fused2_paged = try g.attn.function(if (kv8) "fn_attn_fused2_paged_fp8" else "fn_attn_fused2_paged"),
            .fused4_paged = try g.attn.function(if (kv8) "fn_attn_fused4_paged_fp8" else "fn_attn_fused4_paged"),
            .fused_gate_paged = if (kv8) (g.attn.function("fn_attn_fused_gate_paged_fp8") catch null) else null,
            .fused2_gate_paged = if (kv8) (g.attn.function("fn_attn_fused2_gate_paged_fp8") catch null) else null,
            .fused4_gate_paged = if (kv8) (g.attn.function("fn_attn_fused4_gate_paged_fp8") catch null) else null,
            .fused_gate_paged_q = if (kv8) (g.attn.function("fn_attn_fused_gate_paged_fp8_q") catch null) else null,
            .fused2_gate_paged_q = if (kv8) (g.attn.function("fn_attn_fused2_gate_paged_fp8_q") catch null) else null,
            .fused4_gate_paged_q = if (kv8) (g.attn.function("fn_attn_fused4_gate_paged_fp8_q") catch null) else null,
        };
        try g.f.chunks.allowDynamicShared(if (kv8) kv8Smem() else chunkSmem(1));
        try g.f.chunks_ahead.allowDynamicShared(if (kv8) kv8Smem() else chunkSmem(2));
        try g.f.chunks_one.allowDynamicShared(if (kv8) kv8Smem() else oneSmem());
        try g.f.fused.allowDynamicShared(if (kv8) kv8Smem() else oneSmem());
        try g.f.fused2.allowDynamicShared(if (kv8) kv8Smem() else oneSmem());
        try g.f.fused4.allowDynamicShared(if (kv8) kv8Smem() else oneSmem());
        try g.f.chunks_ahead_paged.allowDynamicShared(if (kv8) kv8Smem() else chunkSmem(2));
        try g.f.chunks_lanes.allowDynamicShared(if (kv8) kv8Smem() else chunkSmem(2));
        try g.f.chunks_one_paged.allowDynamicShared(if (kv8) kv8Smem() else oneSmem());
        try g.f.fused_paged.allowDynamicShared(if (kv8) kv8Smem() else oneSmem());
        try g.f.fused2_paged.allowDynamicShared(if (kv8) kv8Smem() else oneSmem());
        try g.f.fused4_paged.allowDynamicShared(if (kv8) kv8Smem() else oneSmem());
        if (g.f.fused_gate) |fg| try fg.allowDynamicShared(kv8Smem());
        if (g.f.fused2_gate) |fg| try fg.allowDynamicShared(kv8Smem());
        if (g.f.fused4_gate) |fg| try fg.allowDynamicShared(kv8Smem());
        if (g.f.fused_gate_paged) |fg| try fg.allowDynamicShared(kv8Smem());
        if (g.f.fused2_gate_paged) |fg| try fg.allowDynamicShared(kv8Smem());
        if (g.f.fused4_gate_paged) |fg| try fg.allowDynamicShared(kv8Smem());
        if (g.f.fused_gate_q) |fg| try fg.allowDynamicShared(kv8Smem());
        if (g.f.fused2_gate_q) |fg| try fg.allowDynamicShared(kv8Smem());
        if (g.f.fused4_gate_q) |fg| try fg.allowDynamicShared(kv8Smem());
        if (g.f.fused_gate_paged_q) |fg| try fg.allowDynamicShared(kv8Smem());
        if (g.f.fused2_gate_paged_q) |fg| try fg.allowDynamicShared(kv8Smem());
        if (g.f.fused4_gate_paged_q) |fg| try fg.allowDynamicShared(kv8Smem());
        return g;
    }

    pub fn deinit(g: *Glue) void {
        g.route.unload();
        g.norms.unload();
        g.emb.unload();
        g.attn.unload();
        g.hc.unload();
    }

    fn go(f: cuda.Function, s: cuda.Stream, grid: [3]usize, block: u32, shared: u32, a: *cuda.Args) !void {
        if (grid[0] == 0 or grid[1] == 0 or grid[2] == 0) return;
        const cfg: cuda.Config = .{ .grid = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) }, .block = .{ .x = block }, .shared = shared };
        try cuda.launch.launch(f, cfg, s, a);
    }

    fn goPdl(f: cuda.Function, s: cuda.Stream, grid: [3]usize, block: u32, shared: u32, a: *cuda.Args, pdl: bool) !void {
        if (grid[0] == 0 or grid[1] == 0 or grid[2] == 0) return;
        const cfg: cuda.Config = .{ .grid = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) }, .block = .{ .x = block }, .shared = shared, .pdl = pdl };
        try cuda.launch.launch(f, cfg, s, a);
    }

    fn ptrs(a: *cuda.Args, xs: []const u64) void {
        for (xs) |x| a.add(x);
    }

    fn ints(a: *cuda.Args, xs: []const usize) void {
        for (xs) |x| a.add(int(x));
    }

    /// Token rows of the MLX 4-bit group-32 table into `copies` streams each (the core's embed rows).
    pub fn embed(g: *const Glue, s: cuda.Stream, ids: u64, w: u64, sc: u64, b: u64, out: u64, dims: usize, copies: usize, rows: usize) !void {
        try g.emb.affine4Groups(s, ids, w, sc, b, out, rows, dims, 32, copies);
    }

    pub fn embedDense(g: *const Glue, s: cuda.Stream, ids: u64, w: u64, out: u64, dims: usize, copies: usize, rows: usize) !void {
        try g.emb.bf16Copies(s, ids, w, out, rows, dims, copies);
    }

    /// One RMS norm over each row's `dims` features (rows `x_stride` apart), bf16 out and 32-group sums (core norms).
    pub fn rmsnorm(g: *const Glue, s: cuda.Stream, x: u64, w: u64, out: u64, xs: u64, eps: f32, x_stride: usize, rows: usize, dims: usize, group: usize) !void {
        if (group != dims) return error.RowShape; // the head norms each row whole
        try g.norms.rmsSums(s, x, x_stride, w, out, xs, rows, dims, 32, eps);
    }

    pub fn addStreams(g: *const Glue, s: cuda.Stream, e: u64, hs: u64, out: u64, rows: usize, dims: usize, streams: usize) !void {
        var a: cuda.Args = .{};
        ptrs(&a, &.{ e, hs, out });
        ints(&a, &.{ dims, streams });
        try go(g.f.add_streams, s, .{ rows, cdiv(dims, 256), 1 }, 256, 0, &a);
    }

    pub fn attnGate(g: *const Glue, s: cuda.Stream, o: u64, proj: u64, out: u64, xs: u64, rows: usize, pair_width: usize, q_heads: usize, head_dim: usize) !void {
        if (head_dim != tile_head_dim) return error.RowShape;
        var a: cuda.Args = .{};
        ptrs(&a, &.{ o, proj, out, xs });
        ints(&a, &.{ pair_width, q_heads });
        try go(g.f.gate, s, .{ rows, q_heads, 1 }, tile_head_dim, 0, &a);
    }

    /// Text positions, a bf16 cache: the layer's heads `h` and the whole indexer normed, roped and stored.
    pub fn attnPrep(g: *const Glue, s: cuda.Stream, proj: u64, pos: u64, q_scale: u64, k_scale: u64, i_scale: u64, inv: u64, q: u64, kc: u64, vc: u64, iq: u64, ikc: u64, eps: f32, rows: usize, h: Heads, pg: Pg) !void {
        if (wt.head_dim != tile_head_dim) return error.RowShape;
        var a: cuda.Args = .{};
        ptrs(&a, &.{ proj, pos, q_scale, k_scale, i_scale, inv, q, kc, vc, iq, ikc });
        a.add(eps);
        ints(&a, &.{ h.projN(), h.q, h.kv, wt.index_heads, wt.index_dim, wt.half });
        if (pg.pt != 0) a.add(pg);
        const f = if (pg.pt != 0) g.f.prep_paged else g.f.prep;
        try goPdl(f, s, .{ rows, h.q + h.kv + wt.index_heads + 1, 1 }, tile_head_dim, 0, &a, g.pdl);
    }

    pub fn hasPrepPool(g: *const Glue) bool {
        return wt.index_ratio == 4 and g.f.prep_pool != null and g.f.prep_pool_paged != null;
    }

    /// Fused attnPrep + race-free RATIO=4 QSA pooling (skips 10 qsaPool launches + 10 PDL drains/step).
    pub fn attnPrepPool(g: *const Glue, s: cuda.Stream, proj: u64, pos: u64, q_scale: u64, k_scale: u64, i_scale: u64, ik_scale: u64, inv: u64, q: u64, kc: u64, vc: u64, iq: u64, ikc: u64, pooled: u64, eps: f32, rows: usize, h: Heads, pg: Pg) !void {
        if (wt.head_dim != tile_head_dim or wt.index_ratio != 4) return error.RowShape;
        var a: cuda.Args = .{};
        ptrs(&a, &.{ proj, pos, q_scale, k_scale, i_scale, ik_scale, inv, q, kc, vc, iq, ikc, pooled });
        a.add(eps);
        ints(&a, &.{ h.projN(), h.q, h.kv, wt.index_heads, wt.index_dim, wt.half });
        if (pg.pt != 0) a.add(pg);
        const f = (if (pg.pt != 0) g.f.prep_pool_paged else g.f.prep_pool) orelse return error.MissingKernel;
        try goPdl(f, s, .{ rows, h.q + h.kv + wt.index_heads + 1, 1 }, tile_head_dim, 0, &a, g.pdl);
    }

    /// Attention over 512-key chunks; `qsa` the sparse form (NCH 5, rows' key lists), else dense (NCH 3).
    pub fn attnChunks(g: *const Glue, s: cuda.Stream, q: u64, kc: u64, vc: u64, pos: u64, po: u64, pm: u64, pl: u64, ids: u64, nk: u64, sparse: u64, rows: usize, h: Heads, chunks: usize, qsa: bool, pg: Pg) !void {
        return g.attnChunksCh(s, q, kc, vc, pos, po, pm, pl, ids, nk, sparse, rows, h, 512, chunks, qsa, pg);
    }

    /// Attention over `ch`-key chunks (512 dense; 64/128 on sparse long-context decode for high SM occupancy).
    pub fn attnChunksCh(g: *const Glue, s: cuda.Stream, q: u64, kc: u64, vc: u64, pos: u64, po: u64, pm: u64, pl: u64, ids: u64, nk: u64, sparse: u64, rows: usize, h: Heads, ch: usize, chunks: usize, qsa: bool, pg: Pg) !void {
        const kv: usize = h.kv;
        const group = h.q / kv;
        if (group > tile_heads) return error.RowShape;
        const nch = decodeNch(ch, qsa);
        var a: cuda.Args = .{};
        ptrs(&a, &.{ q, kc, vc, pos, po, pm, pl, ids, nk, sparse });
        ints(&a, &.{ h.q, kv, group, ch, nch });
        a.add(@as(f32, 0.0625));
        ints(&a, &.{ wt.index_idw, @intFromBool(qsa) });
        if (pg.pt != 0) a.add(pg);
        const ahead = rows <= ahead_rows;
        const f = if (ahead) g.f.chunks_ahead else g.f.chunks_one;
        const paged = if (ahead) g.f.chunks_ahead_paged else g.f.chunks_one_paged;
        try goPdl(if (pg.pt != 0) paged else f, s, .{ rows, kv, chunks }, 128, if (g.kv8) kv8Smem() else if (ahead) chunkSmem(2) else oneSmem(), &a, g.pdl);
    }

    /// Prompt rows' attention with every chunk merged in the program (fn_attn_fused): out bf16, attnChunks then
    /// When `ids == 0`: uses 4-token packed QR=16 (`fn_attn_fused4*`) for TP4 G<=4, or 2-token packed (`fn_attn_fused2*`) for G<=8.
    pub fn attnFused(g: *const Glue, s: cuda.Stream, q: u64, kc: u64, vc: u64, pos: u64, out: u64, ids: u64, nk: u64, sparse: u64, rows: usize, h: Heads, pg: Pg) !void {
        const kv: usize = h.kv;
        const group = h.q / kv;
        if (group > tile_heads) return error.RowShape;
        const dense4 = ids == 0 and group <= 4;
        const dense2 = !dense4 and ids == 0 and group <= 8;
        const packed_dense = dense4 or dense2;
        const smem = if (g.kv8) kv8Smem() else oneSmem();
        var a: cuda.Args = .{};
        ptrs(&a, &.{ q, kc, vc, pos, out, ids, nk, sparse });
        ints(&a, &.{ h.q, kv, group, 512 });
        a.add(@as(f32, 0.0625));
        ints(&a, &.{ if (packed_dense) rows else wt.index_idw, if (packed_dense) 0 else 1 });
        if (pg.pt != 0) a.add(pg);
        if (dense4) {
            try goPdl(if (pg.pt != 0) g.f.fused4_paged else g.f.fused4, s, .{ cdiv(rows, 4), kv, 1 }, 128, smem, &a, g.pdl);
            return;
        }
        if (dense2) {
            try goPdl(if (pg.pt != 0) g.f.fused2_paged else g.f.fused2, s, .{ cdiv(rows, 2), kv, 1 }, 128, smem, &a, g.pdl);
            return;
        }
        try goPdl(if (pg.pt != 0) g.f.fused_paged else g.f.fused, s, .{ rows, kv, 1 }, 128, smem, &a, g.pdl);
    }

    pub fn hasFusedGate(g: *const Glue) bool {
        return g.kv8 and g.f.fused_gate != null and g.f.fused2_gate != null and g.f.fused4_gate != null;
    }

    pub fn hasFusedGateQ(g: *const Glue) bool {
        return g.kv8 and g.f.fused_gate_q != null and g.f.fused2_gate_q != null and g.f.fused4_gate_q != null;
    }

    /// Prompt rows' FP8 fused attention + inline attn_gate + direct 1x64 kin() FP8G quant into (out_q, out_s)!
    pub fn attnFusedGateQ(g: *const Glue, s: cuda.Stream, q: u64, kc: u64, vc: u64, pos: u64, proj: u64, out_q: u64, out_s: u64, out_m: usize, out_row0: usize, ids: u64, nk: u64, sparse: u64, rows: usize, h: Heads, pg: Pg) !void {
        const kv: usize = h.kv;
        const group = h.q / kv;
        if (group > tile_heads) return error.RowShape;
        const dense4 = ids == 0 and group <= 4;
        const dense2 = !dense4 and ids == 0 and group <= 8;
        const packed_dense = dense4 or dense2;
        const smem = kv8Smem();
        var a: cuda.Args = .{};
        ptrs(&a, &.{ q, kc, vc, pos, out_q, ids, nk, sparse, proj });
        ints(&a, &.{ h.q, kv, group, 512 });
        a.add(@as(f32, 0.0625));
        ints(&a, &.{ if (packed_dense) rows else wt.index_idw, if (packed_dense) 0 else 1, h.projN() });
        a.add(out_s);
        ints(&a, &.{ out_m, out_row0 });
        if (pg.pt != 0) a.add(pg);
        if (dense4) {
            const f = (if (pg.pt != 0) g.f.fused4_gate_paged_q else g.f.fused4_gate_q) orelse return error.MissingKernel;
            try goPdl(f, s, .{ cdiv(rows, 4), kv, 1 }, 128, smem, &a, g.pdl);
            return;
        }
        if (dense2) {
            const f = (if (pg.pt != 0) g.f.fused2_gate_paged_q else g.f.fused2_gate_q) orelse return error.MissingKernel;
            try goPdl(f, s, .{ cdiv(rows, 2), kv, 1 }, 128, smem, &a, g.pdl);
            return;
        }
        const f = (if (pg.pt != 0) g.f.fused_gate_paged_q else g.f.fused_gate_q) orelse return error.MissingKernel;
        try goPdl(f, s, .{ rows, kv, 1 }, 128, smem, &a, g.pdl);
    }

    /// Prompt rows' FP8 fused attention + inline attn_gate (skips s.ao HBM roundtrip & 10 fn_attn_gate launches/chunk!).
    pub fn attnFusedGate(g: *const Glue, s: cuda.Stream, q: u64, kc: u64, vc: u64, pos: u64, proj: u64, out: u64, ids: u64, nk: u64, sparse: u64, rows: usize, h: Heads, pg: Pg) !void {
        const kv: usize = h.kv;
        const group = h.q / kv;
        if (group > tile_heads) return error.RowShape;
        const dense4 = ids == 0 and group <= 4;
        const dense2 = !dense4 and ids == 0 and group <= 8;
        const packed_dense = dense4 or dense2;
        const smem = kv8Smem();
        var a: cuda.Args = .{};
        ptrs(&a, &.{ q, kc, vc, pos, out, ids, nk, sparse, proj });
        ints(&a, &.{ h.q, kv, group, 512 });
        a.add(@as(f32, 0.0625));
        ints(&a, &.{ if (packed_dense) rows else wt.index_idw, if (packed_dense) 0 else 1, h.projN() });
        if (pg.pt != 0) a.add(pg);
        if (dense4) {
            const f = (if (pg.pt != 0) g.f.fused4_gate_paged else g.f.fused4_gate) orelse return error.MissingKernel;
            try goPdl(f, s, .{ cdiv(rows, 4), kv, 1 }, 128, smem, &a, g.pdl);
            return;
        }
        if (dense2) {
            const f = (if (pg.pt != 0) g.f.fused2_gate_paged else g.f.fused2_gate) orelse return error.MissingKernel;
            try goPdl(f, s, .{ cdiv(rows, 2), kv, 1 }, 128, smem, &a, g.pdl);
            return;
        }
        const f = (if (pg.pt != 0) g.f.fused_gate_paged else g.f.fused_gate) orelse return error.MissingKernel;
        try goPdl(f, s, .{ rows, kv, 1 }, 128, smem, &a, g.pdl);
    }

    pub fn attnMerge(g: *const Glue, s: cuda.Stream, po: u64, pm: u64, pl: u64, pos: u64, out: u64, nk: u64, sparse: u64, rows: usize, h: Heads, qsa: bool) !void {
        return g.attnMergeCh(s, po, pm, pl, pos, out, nk, sparse, rows, h, 512, qsa);
    }

    pub fn attnMergeCh(g: *const Glue, s: cuda.Stream, po: u64, pm: u64, pl: u64, pos: u64, out: u64, nk: u64, sparse: u64, rows: usize, h: Heads, ch: usize, qsa: bool) !void {
        const nch = decodeNch(ch, qsa);
        var a: cuda.Args = .{};
        ptrs(&a, &.{ po, pm, pl, pos, out, nk, sparse });
        ints(&a, &.{ h.q, h.kv, h.q / h.kv, ch, nch, @intFromBool(qsa) });
        try goPdl(g.f.merge, s, .{ rows, h.q, 1 }, tile_head_dim, 0, &a, g.pdl);
    }

    pub fn attnMergeGateCh(g: *const Glue, s: cuda.Stream, po: u64, pm: u64, pl: u64, pos: u64, proj: u64, out: u64, xs: u64, nk: u64, sparse: u64, rows: usize, h: Heads, ch: usize, qsa: bool) !void {
        const nch = decodeNch(ch, qsa);
        var a: cuda.Args = .{};
        ptrs(&a, &.{ po, pm, pl, pos, proj, out, xs, nk, sparse });
        ints(&a, &.{ h.q, h.kv, h.q / h.kv, ch, nch, @intFromBool(qsa), h.projN() });
        try goPdl(g.f.merge_gate, s, .{ rows, h.q, 1 }, tile_head_dim, 0, &a, g.pdl);
    }

    pub fn qsaPool(g: *const Glue, s: cuda.Stream, ikc: u64, pooled: u64, pos: u64, k_scale: u64, inv: u64, eps: f32, rows: usize, pg: Pg) !void {
        var a: cuda.Args = .{};
        ptrs(&a, &.{ ikc, pooled, pos, k_scale, inv });
        a.add(eps);
        ints(&a, &.{ rows, wt.index_dim, wt.half, wt.index_ratio });
        if (pg.pt != 0) a.add(pg);
        const f = if (pg.pt != 0) g.f.pool_paged else g.f.pool;
        try goPdl(f, s, .{ rows / wt.index_ratio + 2, 1, 1 }, wt.index_dim, 0, &a, g.pdl);
    }

    pub fn qsaScores(g: *const Glue, s: cuda.Stream, iq: u64, pooled: u64, pos: u64, sc: u64, nb: usize, rows: usize, blocks: usize, pg: Pg) !void {
        if (wt.index_dim != 128 or wt.index_heads > 8) return error.RowShape;
        var a: cuda.Args = .{};
        ptrs(&a, &.{ iq, pooled, pos, sc });
        if (wt.index_heads == 4) {
            // Decode & prefill Tensor-Core QSA scorers:
            // - d16 (R=16, span=64): 2x less POOLED reads for prefill (rows>=16, blocks>=4096) and MTP-8 decode (rows=5..16, blocks=4096..32768)!
            // - d4 (R=4, span=64): high CTA count for decode rows<=16, blocks<=32768.
            ints(&a, &.{ nb, wt.index_ratio, wt.index_top, rows });
            if (pg.pt != 0) a.add(pg);
            const wg = @import("cuda_window_graph.zig");
            if (rows >= 48 and blocks >= 4096) {
                if (if (pg.pt != 0) g.f.scores_p64_paged else g.f.scores_p64) |fp64| {
                    return goPdl(fp64, s, .{ cdiv(rows, 64), wg.bucketScoreTiles(cdiv(blocks, 128)), 1 }, 256, 0, &a, g.pdl);
                }
            }
            if (rows > 4 and blocks >= 4096) {
                if (if (pg.pt != 0) g.f.scores_d16_paged else g.f.scores_d16) |fd16| {
                    return goPdl(fd16, s, .{ cdiv(rows, 16), wg.bucketScoreTiles(cdiv(blocks, 64)), 1 }, 256, 0, &a, g.pdl);
                }
            }
            if (rows <= 4 and blocks > 32768) {
                if (if (pg.pt != 0) g.f.scores_d4_s256_paged else g.f.scores_d4_s256) |fd4_256| {
                    return goPdl(fd4_256, s, .{ 1, wg.bucketScoreTiles(cdiv(blocks, 256)), 1 }, 128, 0, &a, g.pdl);
                }
            }
            if (rows <= 16 and blocks <= 32768) {
                if (if (pg.pt != 0) g.f.scores_d4_paged else g.f.scores_d4) |fd4| {
                    return goPdl(fd4, s, .{ cdiv(rows, 4), wg.bucketScoreTiles(cdiv(blocks, 64)), 1 }, 128, 0, &a, g.pdl);
                }
            }
            const f = if (pg.pt != 0) g.f.scores_paged else g.f.scores_tile;
            return goPdl(f, s, .{ cdiv(rows, 8), wg.bucketScoreTiles(cdiv(blocks, 256)), 1 }, 256, 0, &a, g.pdl);
        }
        if (pg.pt != 0) return error.RowShape; // pages hold the tiles' four indexer heads only
        ints(&a, &.{ nb, wt.index_heads, wt.index_ratio, wt.index_top });
        try go(g.f.scores, s, .{ rows, cdiv(blocks, 64), 1 }, 256, 0, &a);
    }

    // ---- a shared round's lanes in one launch (flashnext_attn_lanes.cuh): lp [lane][4] addresses, li the ints

    /// attnPrep over the round's `rows` rows, each into its lane's caches at its lane's positions.
    pub fn attnPrepLanes(g: *const Glue, s: cuda.Stream, proj: u64, lp: u64, li: u64, q_scale: u64, k_scale: u64, i_scale: u64, inv: u64, q: u64, iq: u64, eps: f32, rows: usize, h: Heads) !void {
        if (wt.head_dim != tile_head_dim) return error.RowShape;
        var a: cuda.Args = .{};
        ptrs(&a, &.{ proj, lp, li, q_scale, k_scale, i_scale, inv, q, iq });
        a.add(eps);
        ints(&a, &.{ h.projN(), h.q, h.kv, wt.index_heads, wt.index_dim, wt.half });
        try goPdl(g.f.prep_lanes, s, .{ rows, h.q + h.kv + wt.index_heads + 1, 1 }, tile_head_dim, 0, &a, g.pdl);
    }

    pub fn hasPrepPoolLanes(g: *const Glue) bool {
        return wt.index_ratio == 4 and g.f.prep_pool_lanes != null;
    }

    /// Fused multi-lane attnPrep + race-free RATIO=4 QSA pooling (skips 10 qsaPoolLanes launches/step).
    pub fn attnPrepPoolLanes(g: *const Glue, s: cuda.Stream, proj: u64, lp: u64, li: u64, q_scale: u64, k_scale: u64, i_scale: u64, ik_scale: u64, inv: u64, q: u64, iq: u64, eps: f32, rows: usize, h: Heads) !void {
        if (wt.head_dim != tile_head_dim or wt.index_ratio != 4) return error.RowShape;
        const f = g.f.prep_pool_lanes orelse return error.MissingKernel;
        var a: cuda.Args = .{};
        ptrs(&a, &.{ proj, lp, li, q_scale, k_scale, i_scale, ik_scale, inv, q, iq });
        a.add(eps);
        ints(&a, &.{ h.projN(), h.q, h.kv, wt.index_heads, wt.index_dim, wt.half });
        try goPdl(f, s, .{ rows, h.q + h.kv + wt.index_heads + 1, 1 }, tile_head_dim, 0, &a, g.pdl);
    }

    /// qsaPool for `lanes` lanes of up to `max_rows` rows each.
    pub fn qsaPoolLanes(g: *const Glue, s: cuda.Stream, lp: u64, li: u64, k_scale: u64, inv: u64, eps: f32, lanes: usize, max_rows: usize) !void {
        var a: cuda.Args = .{};
        ptrs(&a, &.{ lp, li, k_scale, inv });
        a.add(eps);
        ints(&a, &.{ wt.index_dim, wt.half, wt.index_ratio });
        try goPdl(g.f.pool_lanes, s, .{ max_rows / wt.index_ratio + 2, lanes, 1 }, wt.index_dim, 0, &a, g.pdl);
    }

    /// qsaScores (four indexer heads) for `lanes` lanes, each lane's rows at its first row of sc, rows nb apart.
    pub fn qsaScoresLanes(g: *const Glue, s: cuda.Stream, iq: u64, lp: u64, li: u64, sc: u64, nb: usize, lanes: usize, max_rows: usize, max_blocks: usize) !void {
        if (wt.index_dim != 128 or wt.index_heads != 4) return error.RowShape;
        var a: cuda.Args = .{};
        ptrs(&a, &.{ iq, lp, li, sc });
        ints(&a, &.{ nb, wt.index_ratio, wt.index_top });
        const wg = @import("cuda_window_graph.zig");
        const d16_tiles = wg.bucketScoreTiles(cdiv(max_blocks, 64));
        if (max_rows > 4 and max_rows <= 16 and lanes <= 16 and (max_blocks >= 4096 or lanes * d16_tiles >= 128)) {
            if (g.f.scores_lanes_d16) |fd16| {
                return goPdl(fd16, s, .{ 1, d16_tiles, lanes }, 256, 0, &a, g.pdl);
            }
        }
        if (max_rows <= 9 and max_blocks <= 16384 and lanes <= 8) {
            if (g.f.scores_lanes_d4) |fd4| {
                return goPdl(fd4, s, .{ cdiv(max_rows, 4), wg.bucketScoreTiles(cdiv(max_blocks, 64)), lanes }, 128, 0, &a, g.pdl);
            }
        }
        try goPdl(g.f.scores_lanes, s, .{ cdiv(max_rows, 8), wg.bucketScoreTiles(cdiv(max_blocks, 256)), lanes }, 256, 0, &a, g.pdl);
    }

    /// attnChunks (sparse or dense, dynamic split-K) over the round's rows, up to `chunks` chunks a row.
    pub fn attnChunksLanes(g: *const Glue, s: cuda.Stream, q: u64, lp: u64, li: u64, po: u64, pm: u64, pl: u64, ids: u64, nk: u64, sparse: u64, rows: usize, h: Heads, chunks: usize) !void {
        return g.attnChunksLanesCh(s, q, lp, li, po, pm, pl, ids, nk, sparse, rows, h, 512, chunks, true);
    }

    pub fn attnChunksLanesCh(g: *const Glue, s: cuda.Stream, q: u64, lp: u64, li: u64, po: u64, pm: u64, pl: u64, ids: u64, nk: u64, sparse: u64, rows: usize, h: Heads, ch: usize, chunks: usize, qsa: bool) !void {
        const group = h.q / h.kv;
        if (group > tile_heads) return error.RowShape;
        const nch = decodeNch(ch, qsa);
        var a: cuda.Args = .{};
        ptrs(&a, &.{ q, lp, li, po, pm, pl, ids, nk, sparse });
        ints(&a, &.{ h.q, h.kv, group, ch, nch });
        a.add(@as(f32, 0.0625));
        ints(&a, &.{ wt.index_idw, @intFromBool(qsa) });
        try goPdl(g.f.chunks_lanes, s, .{ rows, h.kv, chunks }, 128, if (g.kv8) kv8Smem() else chunkSmem(2), &a, g.pdl);
    }

    /// attnMerge (sparse or dense, dynamic split-K) over the round's rows.
    pub fn attnMergeLanes(g: *const Glue, s: cuda.Stream, po: u64, pm: u64, pl: u64, li: u64, out: u64, nk: u64, sparse: u64, rows: usize, h: Heads) !void {
        return g.attnMergeLanesCh(s, po, pm, pl, li, out, nk, sparse, rows, h, 512, true);
    }

    pub fn attnMergeLanesCh(g: *const Glue, s: cuda.Stream, po: u64, pm: u64, pl: u64, li: u64, out: u64, nk: u64, sparse: u64, rows: usize, h: Heads, ch: usize, qsa: bool) !void {
        const nch = decodeNch(ch, qsa);
        var a: cuda.Args = .{};
        ptrs(&a, &.{ po, pm, pl, li, out, nk, sparse });
        ints(&a, &.{ h.q, h.kv, h.q / h.kv, ch, nch, @intFromBool(qsa) });
        try goPdl(g.f.merge_lanes, s, .{ rows, h.q, 1 }, tile_head_dim, 0, &a, g.pdl);
    }

    pub fn attnMergeGateLanesCh(g: *const Glue, s: cuda.Stream, po: u64, pm: u64, pl: u64, li: u64, proj: u64, out: u64, xs: u64, nk: u64, sparse: u64, rows: usize, h: Heads, ch: usize, qsa: bool) !void {
        const nch = decodeNch(ch, qsa);
        var a: cuda.Args = .{};
        ptrs(&a, &.{ po, pm, pl, li, proj, out, xs, nk, sparse });
        ints(&a, &.{ h.q, h.kv, h.q / h.kv, ch, nch, @intFromBool(qsa), h.projN() });
        try goPdl(g.f.merge_gate_lanes, s, .{ rows, h.q, 1 }, tile_head_dim, 0, &a, g.pdl);
    }

    pub fn hcNormalize(g: *const Glue, s: cuda.Stream, h: u64, pss: u64, scale: u64, out: u64, eps: f32, rows: usize, dims: usize, streams: usize) !void {
        var args: cuda.Args = .{};
        for ([_]u64{ h, pss, scale, out }) |v| args.add(v);
        args.add(eps);
        args.add(int(dims));
        args.add(int(streams));
        // a block a 256-column slice: the same stream sum in each, so fn_hc_normalize's bits with more blocks
        if (dims % 256 == 0) return cuda.launch.launch(g.f.normalize_cols, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(streams), .z = @intCast(dims / 256) }, .block = .{ .x = 256 } }, s, &args);
        try cuda.launch.launch(g.f.normalize, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(streams) }, .block = .{ .x = 256 } }, s, &args);
    }

    pub fn hcDenseMix(g: *const Glue, s: cuda.Stream, up: u64, norm: u64, mixed: u64, sums: u64, rows: usize, dims: usize, streams: usize) !void {
        var args: cuda.Args = .{};
        for ([_]u64{ up, norm, mixed, sums }) |v| args.add(v);
        args.add(int(dims));
        args.add(int(streams));
        // eight 32-column groups a block, a warp each: fn_hc_dense_mix's bits with an eighth of its blocks
        try cuda.launch.launch(g.f.dense_mix8, .{ .grid = .{ .x = @intCast(rows), .y = @intCast((dims / 32 + 7) / 8) }, .block = .{ .x = 256 } }, s, &args);
    }

    pub fn sharedSwiGLU(g: *const Glue, s: cuda.Stream, gate: u64, up: u64, act: u64, rows: usize, width: usize) !void {
        var a: cuda.Args = .{};
        ptrs(&a, &.{ gate, up, act });
        ints(&a, &.{width});
        try go(g.f.shared_swiglu, s, .{ rows, cdiv(width, 256), 1 }, 256, 0, &a);
    }

    pub fn sharedScatter(g: *const Glue, s: cuda.Stream, shared: u64, out: u64, rows: usize, dims: usize, slots: usize) !void {
        if (slots == 0) return error.RowShape;
        var a: cuda.Args = .{};
        ptrs(&a, &.{ shared, out });
        ints(&a, &.{ dims, slots });
        try go(g.f.shared_scatter, s, .{ rows, cdiv(dims, 256), 1 }, 256, 0, &a);
    }

    pub fn hcReduceAct(g: *const Glue, s: cuda.Stream, part: u64, act: u64, xs: u64, inj: u64, sk: usize, rows: usize, streams: usize, low: usize, ndn: usize, has_inj: usize) !void {
        const cols = low + has_inj * streams;
        if (cols > 1024 or sk > 32) return error.RowShape;
        var a: cuda.Args = .{};
        ptrs(&a, &.{ part, act, xs, inj });
        ints(&a, &.{ sk, rows, streams, low, has_inj, ndn });
        try go(g.f.reduce_act, s, .{ rows, 1, 1 }, @intCast(cdiv(@max(cols, low / 32), 32) * 32), 0, &a);
    }

    /// fn_hc_norm's 1 / rms of each row's streams [rows, streams].
    pub fn hcRinv(g: *const Glue, s: cuda.Stream, pss: u64, rinv: u64, eps: f32, rows: usize, dims: usize, nc: usize, streams: usize) !void {
        var a: cuda.Args = .{};
        ptrs(&a, &.{ pss, rinv });
        a.add(int(rows));
        a.add(eps);
        ints(&a, &.{ dims, nc, streams });
        try go(g.f.rinv, s, .{ cdiv(rows * streams, 256), 1, 1 }, 256, 0, &a);
    }

    /// hcMix with the normed values recomputed from the streams h, rinv and scale.
    pub fn hcMixH(g: *const Glue, s: cuda.Stream, up: u64, h: u64, rinv: u64, scale: u64, mixed: u64, xsm: u64, rows: usize, dims: usize, streams: usize) !void {
        if (dims % 32 != 0) return error.RowShape;
        var a: cuda.Args = .{};
        ptrs(&a, &.{ up, h, rinv, scale, mixed, xsm });
        ints(&a, &.{ dims, streams });
        try go(g.f.mix_h, s, .{ rows, cdiv(dims, 256), 1 }, 256, 0, &a);
    }

    pub fn hcUpmix(g: *const Glue, s: cuda.Stream, act: u64, xs: u64, w: u64, sc: u64, b: u64, normed: u64, mixed: u64, xs_mixed: u64, rows: usize, n: usize, k: usize, dims: usize, streams: usize) !void {
        if (streams != 4 or dims % 32 != 0 or k % 32 != 0) return error.RowShape;
        var a: cuda.Args = .{};
        ptrs(&a, &.{ act, xs, w, sc, b, normed, mixed, xs_mixed });
        ints(&a, &.{ rows, n, k, dims, streams });
        const shared: u32 = @intCast(16 * (k + 8) * 2 + streams * 16 * 32 * 4);
        try go(g.f.upmix, s, .{ cdiv(rows, 16), dims / 32, 1 }, 256, shared, &a);
    }

    /// hcUpmix that also keeps the up rows `up` [rows, n] bf16 the mix read, the same mixed bits.
    pub fn hcUpmixUp(g: *const Glue, s: cuda.Stream, act: u64, xs: u64, w: u64, sc: u64, b: u64, normed: u64, mixed: u64, xs_mixed: u64, up: u64, rows: usize, n: usize, k: usize, dims: usize, streams: usize) !void {
        if (streams != 4 or dims % 32 != 0 or k % 32 != 0) return error.RowShape;
        var a: cuda.Args = .{};
        ptrs(&a, &.{ act, xs, w, sc, b, normed, mixed, xs_mixed, up });
        ints(&a, &.{ rows, n, k, dims, streams });
        const shared: u32 = @intCast(16 * (k + 8) * 2 + streams * 16 * 32 * 4);
        try go(g.f.upmix_up, s, .{ cdiv(rows, 16), dims / 32, 1 }, 256, shared, &a);
    }

    /// The normed streams times the down rows, each K slice's fp32 sums to `part` [sk, rows, n] (sk > 1).
    pub fn hcDown(g: *const Glue, s: cuda.Stream, h: u64, pss: u64, scale: u64, normed: u64, w: u64, sc: u64, b: u64, out: u64, part: u64, eps: f32, rows: usize, n: usize, k: usize, dims: usize, nc: usize, streams: usize, sk: usize) !void {
        _ = out;
        const per = k / 32 / sk;
        if (sk < 2 or k % (32 * sk) != 0 or dims % (per * 32) != 0) return error.RowShape;
        var a: cuda.Args = .{};
        ptrs(&a, &.{ h, pss, scale, normed, w, sc, b, part });
        a.add(int(rows));
        a.add(eps);
        ints(&a, &.{ n, k, dims, nc, streams, sk });
        const shared: u32 = @intCast(16 * (per * 32 + 8) * 2 + 16 * per * 4);
        try go(g.f.down, s, .{ cdiv(rows, 16), cdiv(n, 64), sk }, 128, shared, &a);
    }

    /// A drafter's tap: `rows` rows of `ss` streams at `h` reduced (`mode`) into ring slot `at` of each row's position.
    pub fn tapRows(g: *const Glue, s: cuda.Stream, h: u64, pos: u64, ring: u64, ring_rows: usize, width: usize, at: usize, rows: usize, d: usize, ss: usize, mode: usize) !void {
        var a: cuda.Args = .{};
        a.add(h);
        a.add(pos);
        a.add(ring);
        ints(&a, &.{ ring_rows, width, at, d, ss, mode });
        try go(g.f.tap, s, .{ rows, 1, 1 }, 256, 0, &a);
    }

    /// hcWriteback then hcNormalize with `scale` into `norm`: vectorized stream-parallel (rows, 4) for MODE 0/4/5 < sms (min 64) + PDL!
    pub fn hcWritebackNorm(g: *const Glue, s: cuda.Stream, h: u64, hout: u64, pss: u64, branch: u64, inj: u64, y: u64, wts: u64, scale: u64, norm: u64, eps: f32, rs: usize, rows: usize, dims: usize, streams: usize, mode: usize, topk: usize, slots: usize, world: usize) !void {
        if (dims != 2048 or streams != 4) return error.RowShape;
        var a: cuda.Args = .{};
        const s4_cap: usize = @max(@as(usize, 64), g.route.sms);
        const use_s4 = rows < s4_cap and mode != 2;
        const grid: [3]usize = if (use_s4) .{ rows, 4, 1 } else .{ rows, 1, 1 };
        const pdl = g.route.pdl;
        switch (mode) {
            0 => {
                ptrs(&a, &.{ h, pss, scale, norm });
                a.add(eps);
                try goPdl(if (use_s4) g.f.wbn0_s4 else g.f.wbn0, s, grid, 256, 0, &a, pdl);
            },
            2 => {
                ptrs(&a, &.{ h, hout, pss, inj, y, wts, scale, norm });
                a.add(eps);
                ints(&a, &.{ topk, slots });
                try goPdl(if (use_s4) g.f.wbn_moe_s4 else g.f.wbn_moe, s, grid, 256, 0, &a, pdl);
            },
            4 => {
                ptrs(&a, &.{ h, hout, pss, branch, inj });
                a.add(@as(i64, @intCast(rs)));
                ptrs(&a, &.{ scale, norm });
                a.add(eps);
                ints(&a, &.{world});
                try goPdl(if (use_s4) g.f.wbn_slices_s4 else g.f.wbn_slices, s, grid, 256, 0, &a, pdl);
            },
            5 => {
                ptrs(&a, &.{ h, hout, pss, branch, inj, scale, norm });
                a.add(eps);
                try goPdl(if (use_s4) g.f.wbn_bf16_s4 else g.f.wbn_bf16, s, grid, 256, 0, &a, pdl);
            },
            else => return error.RowShape,
        }
    }

    /// Mode 0: the streams' sums; 2: the MoE slots (fp32 y and weights) written back; 4: `world` fp32 K slices.
    pub fn hcWriteback(g: *const Glue, s: cuda.Stream, h: u64, hout: u64, pss: u64, branch: u64, inj: u64, y: u64, wts: u64, rs: usize, rows: usize, dims: usize, streams: usize, mode: usize, topk: usize, slots: usize, world: usize) !void {
        if (dims % 256 != 0 or streams > 8) return error.RowShape;
        var a: cuda.Args = .{};
        const grid: [3]usize = .{ rows, dims / 256, 1 };
        switch (mode) {
            0 => {
                ptrs(&a, &.{ h, pss });
                ints(&a, &.{ dims, streams });
                try go(g.f.wb0, s, grid, 256, 0, &a);
            },
            2 => {
                ptrs(&a, &.{ h, hout, pss, inj, y, wts });
                ints(&a, &.{ dims, streams, topk, slots });
                try go(g.f.wb_moe, s, grid, 256, 0, &a);
            },
            4 => {
                ptrs(&a, &.{ h, hout, pss, branch, inj });
                a.add(@as(i64, @intCast(rs)));
                ints(&a, &.{ dims, streams, world });
                try go(g.f.wb_slices, s, grid, 256, 0, &a);
            },
            5 => {
                ptrs(&a, &.{ h, hout, pss, branch, inj });
                ints(&a, &.{ dims, streams });
                try go(g.f.wb_bf16, s, grid, 256, 0, &a);
            },
            else => return error.RowShape,
        }
    }

    pub fn pleGate(g: *const Glue, s: cuda.Stream, keys: u64, vals: u64, h: u64, norm_key: u64, norm_query: u64, gated: u64, pss: u64, eps: f32, rows: usize, dims: usize, streams: usize) !void {
        var a: cuda.Args = .{};
        ptrs(&a, &.{ keys, vals, h, norm_key, norm_query, gated, pss });
        a.add(eps);
        ints(&a, &.{ dims, streams });
        if (dims == 2048) if (g.f.ple_gate_vec) |fv| {
            return go(fv, s, .{ rows, streams, 1 }, 256, 0, &a);
        };
        try go(g.f.ple_gate, s, .{ rows, 1, 1 }, 512, 0, &a);
    }

    pub fn pleConv(g: *const Glue, s: cuda.Stream, gated: u64, pss: u64, norm_conv: u64, tail: u64, conv_w: u64, h: u64, hout: u64, nrow: u64, eps: f32, rows: usize, dims: usize, streams: usize, taps: usize, dilation: usize) !void {
        var a: cuda.Args = .{};
        ptrs(&a, &.{ gated, pss, norm_conv, tail, conv_w, h, hout, nrow });
        a.add(eps);
        ints(&a, &.{ dims, streams, taps, dilation });
        try go(g.f.ple_conv, s, .{ rows, cdiv(streams * dims, 512), 1 }, 512, 0, &a);
    }

    /// Router logits [rows, experts + 1] fp32: the experts' rows, then the shared expert's gate row (core route rows).
    pub fn routerMany(g: *const Glue, s: cuda.Stream, x: u64, w: u64, out: u64, x_stride: usize, rows: usize) !void {
        try g.route.logits(s, x, x_stride, w, out, rows, wt.dims, wt.experts_n + 1);
    }

    /// Each row's top-k experts and the shared one: picks and weights [rows, slots] (core route rows).
    pub fn topkMany(g: *const Glue, s: cuda.Stream, logits: u64, pick: u64, wts: u64, rows: usize, slots: usize) !void {
        try g.route.topk(s, logits, wt.experts_n + 1, wt.experts_n, slots - 1, pick, wts, slots, rows, true);
    }
};

test "every entry point has its own bit" {
    try std.testing.expectEqual(@as(u32, 1), entryBit("_embed"));
    try std.testing.expectEqual(@as(u32, 1) << 16, entryBit("_topk_rows"));
}

test "the attention tiles hold the model's heads" {
    try std.testing.expect(wt.head_dim == tile_head_dim and wt.q_heads / wt.kv_heads <= tile_heads);
}

test "Pg lays out as flashnext_attn.cu's: the table, elements a page at 8, positions a page at 16, 24 bytes" {
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(Pg));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(Pg, "ps"));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(Pg, "ptok"));
}

test {
    _ = @import("cuda_paging_launch_test.zig");
}

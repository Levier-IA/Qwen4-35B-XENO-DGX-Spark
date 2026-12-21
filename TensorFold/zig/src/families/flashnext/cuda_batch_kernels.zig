//! Flash Next CUDA module ownership and optional expert staging are kept together.
const std = @import("std");
const cuda = @import("cuda");
const tk = @import("cuda_tile_kernels.zig");
const state = @import("cuda_batch_state.zig");
const cubin_qmm = state.cubin_qmm;
const qmm_smem = state.qmm_smem;
const chain_tpr_smem = state.chain_tpr_smem;
const gdn_fused_smem = state.gdn_fused_smem;
const gdn_wy_smem = state.gdn_wy_smem;
const gdn_wy3_prep_smem = state.gdn_wy3_prep_smem;
const gdn_wy3_recur_smem = state.gdn_wy3_recur_smem;
const gdn_wy3_out_smem = state.gdn_wy3_out_smem;
const Heads = @import("cuda_heads.zig").Heads;

/// The DeltaNet kernels of one head geometry: the full heads', `_h8` (TP2), or `_h4` (TP4).
pub const Gdn = struct {
    front: cuda.Function,
    chain: cuda.Function,
    chain_to: cuda.Function,
    chain_tpr: cuda.Function,
    /// front + chain + gated norm in one kernel a value head (prompt passes of 64 rows or more).
    fused: cuda.Function,
    /// Chunked WY Tensor-Core GDN prefill (2 CTAs/head, 49,152 B SMEM, BF16 ys_out).
    wy: cuda.Function,
    /// Chunked WY Tensor-Core GDN prefill + 2-CTA Cluster DSMEM fused gated RMSNorm (0 ys_out roundtrip).
    wy_norm: cuda.Function,
    /// 3-stage parallel WY GDN prefill (TP2/TP4 high-SM utilization + fused gated RMSNorm).
    wy3_prep: cuda.Function,
    wy3_recur: cuda.Function,
    wy3_recur_c2: ?cuda.Function = null, // 2-CTA Split-DK Cluster recurrence (256 CTAs on TP4 -> 100% of 188 SMs!)
    wy3_out: cuda.Function,
    norm: cuda.Function,
    norm_bf16: cuda.Function,
    norm_bf16_shift: ?cuda.Function = null,

    /// The entry point of `field` for the full heads (suffix "") or a twin set (suffix "_h8" / "_h4").
    pub fn symbol(comptime field: []const u8, comptime suffix: [:0]const u8) [:0]const u8 {
        const names = .{
            .front = "fn_gdn_front",
            .chain = "fn_gdn_rows",
            .chain_to = "fn_gdn_rows_to",
            .chain_tpr = "fn_gdn_chain_tpr",
            .fused = "fn_gdn_fused",
            .wy = "fn_gdn_wy",
            .wy_norm = "fn_gdn_wy_norm",
            .wy3_prep = "fn_gdn_wy3_prep",
            .wy3_recur = "fn_gdn_wy3_recur",
            .wy3_out = "fn_gdn_wy3_out_norm",
            .norm = "fn_gdn_norm",
            .norm_bf16 = "fn_gdn_norm_bf16",
        };
        return @field(names, field) ++ suffix;
    }

    fn load(m: cuda.Module, comptime suffix: [:0]const u8) !Gdn {
        var g: Gdn = undefined;
        g.wy3_recur_c2 = null;
        g.norm_bf16_shift = null;
        inline for (@typeInfo(Gdn).@"struct".field_names) |name| {
            if (comptime std.mem.eql(u8, name, "wy3_recur_c2") or std.mem.eql(u8, name, "norm_bf16_shift")) continue;
            @field(g, name) = try m.function(symbol(name, suffix));
        }
        try g.chain_tpr.allowDynamicShared(chain_tpr_smem);
        try g.fused.allowDynamicShared(gdn_fused_smem);
        try g.wy.allowDynamicShared(gdn_wy_smem);
        try g.wy_norm.allowDynamicShared(gdn_wy_smem);
        try g.wy3_prep.allowDynamicShared(gdn_wy3_prep_smem);
        try g.wy3_recur.allowDynamicShared(gdn_wy3_recur_smem);
        try g.wy3_out.allowDynamicShared(gdn_wy3_out_smem);
        if (comptime std.mem.eql(u8, suffix, "_h4")) {
            if (m.function("fn_gdn_wy3_recur" ++ suffix ++ "_c2")) |f| {
                try f.allowDynamicShared(36864);
                g.wy3_recur_c2 = f;
            } else |_| {}
        }
        if (comptime std.mem.eql(u8, suffix, "")) {
            g.norm_bf16_shift = m.function("fn_gdn_norm_bf16_shift") catch null;
        }
        return g;
    }
};

/// Per-head-geometry pending-row log and multi-lane GDN kernels (full, `_h8`, `_h4`).
pub const GdnExtra = struct {
    front_log: cuda.Function,
    front_log_keep: ?cuda.Function = null,
    chain_late: cuda.Function,
    lanes_keep: cuda.Function,
    lanes_front: cuda.Function,
    lanes_chain: cuda.Function,
    lanes_shift: cuda.Function,
    lanes_keep_tab: ?cuda.Function = null,
    lanes_front_tab: ?cuda.Function = null,
    lanes_chain_tab: ?cuda.Function = null,
    lanes_shift_tab: ?cuda.Function = null,
    norm_shift: ?cuda.Function = null,
    norm_lanes_shift_tab: ?cuda.Function = null,

    fn load(m: cuda.Module, comptime suffix: [:0]const u8) !GdnExtra {
        return .{
            .front_log = try m.function("fn_gdn_front_log" ++ suffix),
            .front_log_keep = m.function("fn_gdn_front_log_keep" ++ suffix) catch null,
            .chain_late = try m.function("fn_gdn_rows_late" ++ suffix),
            .lanes_keep = try m.function("fn_gdn_lanes_keep" ++ suffix),
            .lanes_front = try m.function("fn_gdn_lanes_front" ++ suffix),
            .lanes_chain = try m.function("fn_gdn_lanes_chain" ++ suffix),
            .lanes_shift = try m.function("fn_gdn_lanes_shift" ++ suffix),
            .lanes_keep_tab = m.function("fn_gdn_lanes_keep_tab" ++ suffix) catch null,
            .lanes_front_tab = m.function("fn_gdn_lanes_front_tab" ++ suffix) catch null,
            .lanes_chain_tab = m.function("fn_gdn_lanes_chain_tab" ++ suffix) catch null,
            .lanes_shift_tab = m.function("fn_gdn_lanes_shift_tab" ++ suffix) catch null,
            .norm_shift = m.function("fn_gdn_norm_shift" ++ suffix) catch null,
            .norm_lanes_shift_tab = m.function("fn_gdn_norm_lanes_shift_tab" ++ suffix) catch null,
        };
    }
};

/// The prompt pass's kernel forms, each switch read once at load: the pass and the disk key read these.
pub const Forms = struct {
    gdn_fused: bool = true, // TF_FLASHNEXT_GDN_FUSED
    gdn_chain_tpr: bool = false, // TF_FLASHNEXT_GDN_CHAIN_TPR
    hc_fuse: bool = true, // TF_FLASHNEXT_HC_FUSE
    in_pass: bool = true, // TF_FLASHNEXT_KEEP_INPASS
    readout_rows: usize = 64, // TF_FLASHNEXT_READOUT_ROWS (maxInt: never)
    fact_rows: usize = 64, // TF_FLASHNEXT_FACT_ROWS (maxInt: never)
    readout_fused: bool = true, // TF_FLASHNEXT_READOUT_FUSED

    pub fn resolve() Forms {
        return .{
            .gdn_fused = @import("cuda_gdn_fused.zig").on(),
            .gdn_chain_tpr = @import("cuda_gdn.zig").chainTpr(),
            .hc_fuse = @import("cuda_batch_hc.zig").on(),
            .in_pass = @import("cuda_lanes_snap.zig").keepInPass(),
            .readout_rows = @import("cuda_chunk.zig").readoutTileRows(),
            .fact_rows = @import("cuda_nvfp4_tile.zig").factRows(),
            .readout_fused = @import("readout_fused.zig").on(),
        };
    }
};

fn currentSmCount(d: *const cuda.Driver) !c_int {
    var device: cuda.abi.Device = 0;
    try d.check(d.api.cuCtxGetDevice(&device), "cuCtxGetDevice");
    var sms: c_int = 0;
    try d.check(d.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, device), "cuDeviceGetAttribute");
    return sms;
}

pub const Kernels = struct {
    forms: Forms = .{},
    qmm: cuda.Module,
    experts: cuda.Module,
    rows: cuda.Module,
    batch: cuda.Module,
    /// The core's expert plan and its rows kernels.
    router: cuda.grouped.Router,
    moe: cuda.experts.RowsExperts,
    lane: cuda.Function,
    /// The prompt tiles that keep #952's bits (cuda_tile_kernels.zig).
    tiles: tk.TileKernels,
    /// qmmf's lane, BF16 projections from qmmf.prompt_rows rows on its 128-row tile (TF_FLASHNEXT_PROMPT_BF16=0: off).
    native_lane: cuda.qmmf.Lane,
    nvfp4: cuda.experts.Nvfp4Experts,
    /// Block-FP8 routed experts (the MTP head of NVIDIA's NVFP4 checkpoint; cuda_moe_native.zig).
    fp8: cuda.experts.Fp8Experts,
    /// TFQ3 routed experts (3/4/5-bit 2D-FWHT) when serving a TFQ3 checkpoint.
    tfq3: ?cuda.tfq3.Kernels = null,
    /// TFQ5 routed experts (1.5..5.0 bpw Gaussian Trellis) when serving a TFQ5 checkpoint.
    tfq5: ?cuda.tfq5.Kernels = null,
    expert_tile: ?cuda.experts_tile.Tile = null,
    /// The DeltaNet kernels for the whole layer's heads, half (TP2), and quarter (TP4).
    gdn: Gdn,
    gdn_h8: Gdn,
    gdn_h4: Gdn,
    gdn_extra: GdnExtra,
    gdn_extra_h8: GdnExtra,
    gdn_extra_h4: GdnExtra,
    /// Legacy full-head aliases (kept for tests/callers).
    front_log: cuda.Function,
    chain_late: cuda.Function,
    /// A shared pass's lanes in one launch a DeltaNet step (TF_FLASHNEXT_GDN_LANES).
    lanes_keep: cuda.Function,
    lanes_front: cuda.Function,
    lanes_chain: cuda.Function,
    lanes_shift: cuda.Function,
    /// A rolled-back lane's conv windows and n-gram tail in one launch (pending rows).
    late_roll: cuda.Function,
    loop: ?@import("cuda_loop.zig").Kernels = null,
    sidecar: ?@import("cuda_sidecar.zig").Kernels = null,
    sum: cuda.Function,
    moe_sum: cuda.Function,
    copy_cols: cuda.Function,
    ep_picks: cuda.Function,
    f32_to_bf16: cuda.Function,
    bf16_to_f32: cuda.Function,
    unpack_head: cuda.Function,
    shard_argmax: cuda.Function,
    merge_shard_best: cuda.Function,
    shard_topk_pack: cuda.Function,
    merge_shard_topk: cuda.Function,
    ple_conv_lanes: ?cuda.Function = null,
    ple_shift_lanes: ?cuda.Function = null,
    scatter_lane_streams: ?cuda.Function = null,
    sms: usize = 0,
    shift: cuda.Function,
    /// Each sparse row's top blocks (attention._select / _select_tiles), native.
    select: cuda.Function,
    select_lanes: cuda.Function,
    sel_hist: ?cuda.Function = null,
    sel_cut: ?cuda.Function = null,
    sel_compact: ?cuda.Function = null,
    sel_finish: ?cuda.Function = null,

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        // the setting's words 0, 1 and 2 are Mode's off, up and both, in order
        const tile_mode: cuda.experts_tile.Mode = @fromBackingInt(@intCast(try @import("sys").environment.read(u32, "TF_FLASHNEXT_PROMPT_EXPERT_TILE", 0)));
        var k: Kernels = undefined;
        k.forms = Forms.resolve();
        k.tfq3 = null;
        k.tfq5 = null;
        k.expert_tile = null;
        k.qmm = try cuda.Module.load(d, cuda.kernels.qmm);
        errdefer k.qmm.unload();
        k.experts = try cuda.Module.load(d, cuda.kernels.experts);
        errdefer k.experts.unload();
        k.rows = try cuda.Module.load(d, cuda.kernels.experts_rows);
        errdefer k.rows.unload();
        k.batch = try cuda.Module.load(d, cuda.kernels.flashnext_batch);
        errdefer k.batch.unload();
        k.lane = try k.qmm.function(cubin_qmm);
        try k.lane.allowDynamicShared(qmm_smem);
        k.tiles = try tk.TileKernels.load(d);
        errdefer k.tiles.unload();
        k.router = try cuda.grouped.Router.resolve(k.experts);
        k.moe = try cuda.experts.RowsExperts.resolve(k.rows);
        const cap_major = (try d.currentCapability()) / 10;
        k.native_lane = try cuda.qmmf.Lane.load(d, cap_major); // the current device: its tiles
        errdefer k.native_lane.unload();
        if (cap_major >= 12) {
            k.native_lane.pdl = true;
            k.router.pdl = true;
        }
        const bf16 = try @import("sys").environment.read(bool, "TF_FLASHNEXT_PROMPT_BF16", true);
        if (bf16) try k.native_lane.loadPrompt(d); // the shapes qmmf-prompt-bench times
        const sms = try currentSmCount(d);
        k.sms = @intCast(@max(sms, 1));
        k.nvfp4 = try cuda.experts.Nvfp4Experts.load(d, @intCast(sms));
        errdefer k.nvfp4.unload();
        k.fp8 = try cuda.experts.Fp8Experts.load(d, @intCast(sms));
        errdefer k.fp8.unload();
        if (tile_mode != .off) k.expert_tile = try cuda.experts_tile.Tile.load(d, @intCast(sms), tile_mode);
        errdefer if (k.expert_tile) |*tile| tile.unload();
        k.sum = try k.batch.function("fn_sum_slices");
        k.moe_sum = try k.batch.function("fn_moe_sum");
        k.copy_cols = try k.batch.function("fn_copy_cols");
        k.ep_picks = try k.batch.function("fn_ep_picks");
        k.f32_to_bf16 = try k.batch.function("fn_f32_to_bf16");
        k.bf16_to_f32 = try k.batch.function("fn_bf16_to_f32");
        k.unpack_head = try k.batch.function("fn_unpack_head_gather");
        k.shard_argmax = try k.batch.function("fn_shard_argmax");
        k.merge_shard_best = try k.batch.function("fn_merge_shard_best");
        k.shard_topk_pack = try k.batch.function("fn_shard_topk_pack");
        k.merge_shard_topk = try k.batch.function("fn_merge_shard_topk");
        k.ple_conv_lanes = k.batch.function("fn_ple_conv_lanes") catch null;
        k.ple_shift_lanes = k.batch.function("fn_ple_shift_lanes") catch null;
        k.scatter_lane_streams = k.batch.function("fn_scatter_lane_streams") catch null;
        k.shift = try k.batch.function("fn_shift_window");
        k.select = try k.batch.function("fn_qsa_select");
        k.select_lanes = try k.batch.function("fn_qsa_select_lanes");
        k.sel_hist = k.batch.function("fn_qsa_sel_hist") catch null;
        k.sel_cut = k.batch.function("fn_qsa_sel_cut") catch null;
        k.sel_compact = k.batch.function("fn_qsa_sel_compact") catch null;
        k.sel_finish = k.batch.function("fn_qsa_sel_finish") catch null;
        k.gdn = try Gdn.load(k.batch, "");
        k.gdn_h8 = try Gdn.load(k.batch, "_h8");
        k.gdn_h4 = try Gdn.load(k.batch, "_h4");
        k.gdn_extra = try GdnExtra.load(k.batch, "");
        k.gdn_extra_h8 = try GdnExtra.load(k.batch, "_h8");
        k.gdn_extra_h4 = try GdnExtra.load(k.batch, "_h4");
        k.front_log = k.gdn_extra.front_log;
        k.chain_late = k.gdn_extra.chain_late;
        k.lanes_keep = k.gdn_extra.lanes_keep;
        k.lanes_front = k.gdn_extra.lanes_front;
        k.lanes_chain = k.gdn_extra.lanes_chain;
        k.lanes_shift = k.gdn_extra.lanes_shift;
        k.late_roll = try k.batch.function("fn_late_roll");
        k.loop = @import("cuda_loop.zig").Kernels.load(&k.batch) catch null;
        k.sidecar = @import("cuda_sidecar.zig").Kernels.load(&k.batch) catch null;
        return k;
    }

    /// Multi-CTA exact long-context QSA selector (12-bit 4096-bin histogram, SMEM compaction, dynamic TILES, 512t finish + PDL, 64K-1M ctx); returns true if launched.
    pub fn trySelectLong(k: *const Kernels, stream: cuda.Stream, sc: u64, pos_or_li: u64, is_lanes: bool, ids: u64, nkr: u64, spr: u64, nb: usize, idw: usize, top: usize, ratio: usize, rows: usize, max_complete: usize, scratch_y: u64, scratch_bytes: usize) !bool {
        if (rows == 0 or rows > 256 or max_complete <= 8192 or top != 512) return false;
        const f_hist = k.sel_hist orelse return false;
        const f_cut = k.sel_cut orelse return false;
        const f_comp = k.sel_compact orelse return false;
        const f_fin = k.sel_finish orelse return false;
        const tiles: usize = @import("cuda_window_graph.zig").selectLongTiles(rows, max_complete);
        // Single L2-resident atomic 4096-bin histogram per row (16 KiB/row vs tiles*16 KiB/row -> 16x-128x less HBM!).
        const hist_bytes = rows * 4096 * 4;
        const meta_bytes = (rows * 16 + 255) / 256 * 256;
        const ab_bytes = rows * 512 * 4;
        const eq_bytes = rows * 8192 * 4;
        if (hist_bytes + meta_bytes + ab_bytes + 2 * eq_bytes > scratch_bytes) return false;
        const hist = scratch_y;
        const meta = hist + hist_bytes;
        const ab_b = meta + meta_bytes;
        const eq_k = ab_b + ab_bytes;
        const eq_b = eq_k + eq_bytes;
        try stream.d.check(stream.d.api.cuMemsetD8Async(hist, 0, hist_bytes + meta_bytes, stream.handle), "cuMemsetD8Async");
        const il: c_int = @intFromBool(is_lanes);
        const pdl = k.native_lane.pdl;
        var a1: cuda.Args = .{};
        a1.add(sc);
        a1.add(pos_or_li);
        a1.add(il);
        a1.add(hist);
        a1.add(meta);
        inline for (.{ nb, top, ratio, tiles }) |v| a1.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(f_hist, .{ .grid = .{ .x = @intCast(tiles), .y = @intCast(rows) }, .block = .{ .x = 256 }, .pdl = pdl }, stream, &a1);

        var a2: cuda.Args = .{};
        a2.add(pos_or_li);
        a2.add(il);
        a2.add(hist);
        a2.add(meta);
        inline for (.{ top, ratio, tiles }) |v| a2.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(f_cut, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 }, .pdl = pdl }, stream, &a2);

        var a3: cuda.Args = .{};
        a3.add(sc);
        a3.add(pos_or_li);
        a3.add(il);
        a3.add(meta);
        a3.add(ab_b);
        a3.add(eq_k);
        a3.add(eq_b);
        inline for (.{ nb, top, ratio, tiles }) |v| a3.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(f_comp, .{ .grid = .{ .x = @intCast(tiles), .y = @intCast(rows) }, .block = .{ .x = 256 }, .pdl = pdl }, stream, &a3);

        var a4: cuda.Args = .{};
        a4.add(sc);
        a4.add(pos_or_li);
        a4.add(il);
        a4.add(meta);
        a4.add(ab_b);
        a4.add(eq_k);
        a4.add(eq_b);
        a4.add(ids);
        a4.add(nkr);
        a4.add(spr);
        inline for (.{ nb, idw, top, ratio }) |v| a4.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(f_fin, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 512 }, .pdl = pdl }, stream, &a4);
        return true;
    }

    /// A native projection over m rows on the lane (its 128-row tile for BF16 from qmmf.prompt_rows rows).
    pub fn nativeMatmul(k: *const Kernels, s: cuda.Stream, x: u64, ldx: usize, m: usize, w: cuda.qmmf.Weight, y: u64, part: u64, out: cuda.qmmf.Out) !void {
        return k.native_lane.matmulOut(s, x, ldx, m, w, y, out, part);
    }

    pub fn nativeMatmulReuse(k: *const Kernels, s: cuda.Stream, x: u64, ldx: usize, m: usize, w: cuda.qmmf.Weight, y: u64, part: u64, out: cuda.qmmf.Out) !void {
        return k.native_lane.matmulOutReuse(s, x, ldx, m, w, y, out, part);
    }

    /// TF_FLASHNEXT_PROFILE=1: each chunk's wall time (synchronized) and its host n-gram gather on stderr.
    pub fn profile() bool {
        // the startup check refused every malformed value already, so a plain default stands here
        return @import("sys").environment.read(bool, "TF_FLASHNEXT_PROFILE", false) catch false;
    }

    /// The DeltaNet kernels for a layer's heads `h`: full, `_h8` (half), or `_h4` (quarter).
    pub fn gdnSet(k: *const Kernels, h: Heads) error{RowShape}!*const Gdn {
        if (h.eql(.full)) return &k.gdn;
        if (h.eql(.half)) return &k.gdn_h8;
        if (h.eql(.quarter)) return &k.gdn_h4;
        return error.RowShape;
    }

    pub fn gdnExtra(k: *const Kernels, h: Heads) error{RowShape}!*const GdnExtra {
        if (h.eql(.full)) return &k.gdn_extra;
        if (h.eql(.half)) return &k.gdn_extra_h8;
        if (h.eql(.quarter)) return &k.gdn_extra_h4;
        return error.RowShape;
    }

    pub fn loadTfq3(k: *Kernels, d: *const cuda.Driver) !void {
        if (k.tfq3 == null) {
            var tk_mod = try cuda.tfq3.Kernels.load(d);
            errdefer tk_mod.unload();
            try tk_mod.reserve(512 * 2560, 0, 64 * 10 * 640);
            k.tfq3 = tk_mod;
        }
        if (k.tfq5 == null) {
            var tk5 = try cuda.tfq5.Kernels.load(d);
            errdefer tk5.unload();
            try tk5.reserveMoe(64 * 10 * 640);
            k.tfq5 = tk5;
        }
    }

    pub fn deinit(k: *Kernels) void {
        if (k.tfq5) |*t| t.unload();
        if (k.tfq3) |*t| t.unload();
        if (k.expert_tile) |*tile| tile.unload();
        k.fp8.unload();
        k.nvfp4.unload();
        k.native_lane.unload();
        k.batch.unload();
        k.rows.unload();
        k.experts.unload();
        k.tiles.unload();
        k.qmm.unload();
    }
};

test "a split layer's DeltaNet launches, the rollback replay's front and chain too, take the _h8/_h4 twins; a whole one today's" {
    const req = [_]struct { []const u8, [:0]const u8 }{
        .{ "front", "fn_gdn_front_h8" },
        .{ "chain", "fn_gdn_rows_h8" },
        .{ "chain_to", "fn_gdn_rows_to_h8" },
        .{ "chain_tpr", "fn_gdn_chain_tpr_h8" },
        .{ "fused", "fn_gdn_fused_h8" },
        .{ "wy", "fn_gdn_wy_h8" },
        .{ "wy_norm", "fn_gdn_wy_norm_h8" },
        .{ "wy3_prep", "fn_gdn_wy3_prep_h8" },
        .{ "wy3_recur", "fn_gdn_wy3_recur_h8" },
        .{ "wy3_out", "fn_gdn_wy3_out_norm_h8" },
        .{ "norm", "fn_gdn_norm_h8" },
        .{ "norm_bf16", "fn_gdn_norm_bf16_h8" },
    };
    inline for (req) |pair| {
        const field = pair[0];
        const name = pair[1];
        try std.testing.expectEqualStrings(name, Gdn.symbol(field, "_h8"));
        try std.testing.expectEqualStrings(name[0 .. name.len - 3], Gdn.symbol(field, ""));
    }
    var driver: cuda.Driver = undefined;
    var k: Kernels = undefined;
    inline for (req, 0..) |pair, i| {
        const field = pair[0];
        @field(k.gdn, field) = .{ .d = &driver, .handle = @ptrFromInt(0x100 + i) };
        @field(k.gdn_h8, field) = .{ .d = &driver, .handle = @ptrFromInt(0x200 + i) };
        @field(k.gdn_h4, field) = .{ .d = &driver, .handle = @ptrFromInt(0x300 + i) };
    }
    const half = try k.gdnSet(.half);
    const quarter = try k.gdnSet(.quarter);
    const full = try k.gdnSet(.full);
    try std.testing.expectEqual(k.gdn_h8.front.handle, half.front.handle);
    try std.testing.expectEqual(k.gdn_h8.chain.handle, half.chain.handle);
    try std.testing.expectEqual(k.gdn_h4.front.handle, quarter.front.handle);
    try std.testing.expectEqual(k.gdn_h4.wy.handle, quarter.wy.handle);
    try std.testing.expectEqual(k.gdn.front.handle, full.front.handle);
    try std.testing.expectEqual(k.gdn.chain.handle, full.chain.handle);
    inline for (req) |pair| try std.testing.expect(@field(half, pair[0]).handle != @field(full, pair[0]).handle);
    try std.testing.expectError(error.RowShape, k.gdnSet(.{ .nk = 4, .nv = 12, .q = 6, .kv = 1 }));
}

var caps_attribute_device: ?cuda.abi.Device = null;
var caps_ordinal_zero_queries: usize = 0;

fn capsCurrentDevice(out: *cuda.abi.Device) callconv(.c) cuda.abi.Result {
    out.* = 7;
    return 0;
}

fn capsOrdinalDevice(out: *cuda.abi.Device, ordinal: c_int) callconv(.c) cuda.abi.Result {
    std.debug.assert(ordinal == 0);
    caps_ordinal_zero_queries += 1;
    out.* = 0;
    return 0;
}

fn capsAttribute(out: *c_int, attribute: cuda.abi.DeviceAttribute, device: cuda.abi.Device) callconv(.c) cuda.abi.Result {
    std.debug.assert(attribute == .multiprocessor_count);
    caps_attribute_device = device;
    out.* = switch (device) {
        0 => 11,
        7 => 73,
        else => 0,
    };
    return 0;
}

test "Flash Next expert caps: SM count follows the current context" {
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuCtxGetDevice = capsCurrentDevice;
    d.api.cuDeviceGet = capsOrdinalDevice;
    d.api.cuDeviceGetAttribute = capsAttribute;
    caps_attribute_device = null;
    caps_ordinal_zero_queries = 0;
    const sms = try currentSmCount(&d);
    try std.testing.expectEqual(@as(c_int, 73), sms);
    try std.testing.expectEqual(@as(cuda.abi.Device, 7), caps_attribute_device.?);
    try std.testing.expectEqual(@as(usize, 0), caps_ordinal_zero_queries);
}

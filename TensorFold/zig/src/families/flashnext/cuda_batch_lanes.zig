//! A shared pass's lanes: what a lane may hold, what its rollback may keep, and attention in one launch a kernel.
const std = @import("std");
const cuda = @import("cuda");
const state = @import("cuda_batch_state.zig");
const glue = @import("cuda_glue.zig");
const wt = @import("cuda_prompt_wt.zig");
const loop = @import("cuda_loop.zig");

const Keep = state.Keep;
const HcKeep = state.HcKeep;
const LayerKeep = state.LayerKeep;
const Lane = state.Lane;
const att_rows = state.att_rows;
const lanes_n = state.attn_lanes;

/// Lanes whose rows add up to `n`, each window within its cache and the attention block, keeping a rollback at most.
pub fn checkLanes(lanes: []const Lane, n: usize) error{UnexpectedTensor}!void {
    var total: usize = 0;
    for (lanes) |l| {
        if (l.rows == 0 or l.rows > att_rows or l.pos + l.rows > l.seq.cap) return error.UnexpectedTensor;
        if (l.keep) |kp| if (!rollbackOnly(kp)) return error.UnexpectedTensor;
        total += l.rows;
    }
    if (total != n) return error.UnexpectedTensor;
}

/// A drafted window's rollback (the DeltaNet rows, history and end states alone), not a training pass's tensors.
pub fn rollbackOnly(k: *const Keep) bool {
    if (!std.meta.eql(k.mixer, HcKeep{})) return false;
    for (k.layers) |lk| {
        var rest = lk;
        rest.proj = 0;
        rest.hist = 0;
        rest.state_out = 0;
        rest.log = 0;
        rest.log_ctl = 0;
        if (!std.meta.eql(rest, LayerKeep{})) return false;
    }
    for (k.extra_linear) |lk| {
        var rest = lk;
        rest.proj = 0;
        rest.hist = 0;
        rest.state_out = 0;
        rest.log = 0;
        rest.log_ctl = 0;
        if (!std.meta.eql(rest, LayerKeep{})) return false;
    }
    return true;
}

/// TF_FLASHNEXT_ATTN_LANES=1: a shared round's attention in one launch a kernel for every lane (else a lane at a time).
fn attnLanesOn() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_ATTN_LANES", true) catch true;
}

fn cdiv(a: usize, b: usize) usize {
    return (a + b - 1) / b;
}

/// Layer `ai`'s cache addresses for lane `i` in a lane table.
pub fn putCaches(tab: []u8, ai: usize, i: usize, kc: u64, vc: u64, ikc: u64, pooled: u64) void {
    const ptrs: []u64 = @alignCast(std.mem.bytesAsSlice(u64, tab[state.lanes_ptrs_off..]));
    ptrs[(ai * lanes_n + i) * 4 ..][0..4].* = .{ kc, vc, ikc, pooled };
}

/// Lane `i`'s position, rows and first round row in a lane table.
pub fn putLane(tab: []u8, i: usize, row0: usize, pos: usize, rows: usize) void {
    const ints: []i32 = @alignCast(std.mem.bytesAsSlice(i32, tab[state.lanes_ints_off..state.lanes_extra_off]));
    ints[i] = @as(i32, @intCast(pos)) - @as(i32, @intCast(row0));
    ints[lanes_n + i] = @intCast(pos);
    ints[2 * lanes_n + i] = @intCast(rows);
    ints[3 * lanes_n + i] = @intCast(row0);
    for (0..rows) |r| ints[4 * lanes_n + row0 + r] = @intCast(i);
}

/// Lane `i`'s page table descriptor (pt, ps, ptok); pt == 0 means contiguous.
pub fn putPg(tab: []u8, i: usize, pg: glue.Pg) void {
    const pg_u64: []u64 = @alignCast(std.mem.bytesAsSlice(u64, tab[0..state.lanes_pg]));
    pg_u64[2 * i] = pg.pt;
    pg_u64[2 * i + 1] = @bitCast(pg.ps);
    const ints: []i32 = @alignCast(std.mem.bytesAsSlice(i32, tab[state.lanes_ints_off..state.lanes_extra_off]));
    ints[4 * lanes_n + att_rows + i] = pg.ptok;
}

/// Lane `i`'s PLE tail pointer and hidden-stream output pointer (device-table PLE conv/shift & stream scatter).
pub fn putExtra(tab: []u8, i: usize, tail_ptr: u64, streams_ptr: u64) void {
    const extra: []u64 = @alignCast(std.mem.bytesAsSlice(u64, tab[state.lanes_extra_off..state.lanes_ptrs_off]));
    extra[i] = tail_ptr;
    extra[lanes_n + i] = streams_ptr;
}

/// Canonical max-rows bucket so variable per-lane `l.rows` tuples reuse the exact same CUDA graph grids!
pub fn widestBucket(max_rows: usize) usize {
    if (max_rows <= 1) return 1;
    if (max_rows <= 4) return 4;
    if (max_rows <= 9) return 9;
    if (max_rows <= 16) return 16;
    return max_rows;
}

/// Whether a round's `n` rows take attn: 2 to 32 lanes of decode rows, text on contiguous whole-head caches, our glue.
pub fn useAttn(pass: anytype, n: usize) bool {
    if (comptime !@hasDecl(@TypeOf(pass.tri), "lanesGlue")) return false;
    if (!attnLanesOn() or pass.lanes.len < 2 or pass.lanes.len > lanes_n or n > att_rows) return false;
    if (wt.index_heads != 4 or pass.tri.lanesGlue() == null) return false;
    const h = pass.m.layers[0].heads;
    if (!h.eql(.full) and !h.eql(.half) and !h.eql(.quarter)) return false;
    for (pass.lanes) |l| {
        if (l.seq.media != null or l.rows == 0 or l.rows > glue.ahead_rows) return false;
        if (l.seq.kc.len > loop.max_attn_slots or l.seq.scores != pass.lanes[0].seq.scores or l.pos + l.rows > l.seq.cap) return false;
    }
    return true;
}

/// Uploads the lane table attn/PLE/scatter reads, plus the device-resident GDN lane table when applicable.
pub fn stageAttn(pass: anytype) !void {
    var max_slots: usize = 0;
    for (pass.lanes) |l| max_slots = @max(max_slots, l.seq.kc.len);
    const used_bytes = state.lanes_ptrs_off + max_slots * state.lanes_slot_bytes;
    const tab = pass.s.hostLanes()[0..used_bytes];
    @memset(tab, 0);
    var row0: usize = 0;
    for (pass.lanes, 0..) |l, i| {
        for (0..l.seq.kc.len) |ai| putCaches(tab, ai, i, l.seq.kc[ai].ptr, l.seq.vc[ai].ptr, l.seq.ikc[ai].ptr, l.seq.pooled[ai].ptr);
        putLane(tab, i, row0, l.pos, l.rows);
        putPg(tab, i, l.seq.pg);
        putExtra(tab, i, l.seq.tail.ptr, l.streams);
        row0 += l.rows;
    }
    try pass.upload(pass.s.lanes_tab, tab);
    const gdn_lanes = @import("cuda_batch_gdn_lanes.zig");
    if (pass.s.gdn_lanes_tab != 0 and pass.lanes.len >= 2 and pass.lanes.len <= gdn_lanes.gdn_lanes_max and pass.m.layers.len > 1) {
        const gbuf = pass.s.hostGdnLanes();
        const tables: []gdn_lanes.GdnLanes = @alignCast(std.mem.bytesAsSlice(gdn_lanes.GdnLanes, gbuf));
        const lin = @min(loop.linearSlots(), tables.len);
        for (0..lin) |li| {
            const layer = loop.gdnPhysicalLayer(li);
            const lw = &pass.m.layers[layer];
            const pw = lw.heads.projWidth();
            var t: gdn_lanes.GdnLanes = .{ .n = @intCast(pass.lanes.len) };
            var gr0: usize = 0;
            for (pass.lanes, t.l[0..pass.lanes.len]) |l, *x| {
                const lk: LayerKeep = if (l.keep) |kp| kp.gdnAt(layer, li) else .{};
                x.* = .{
                    .proj = pass.s.proj + gr0 * pw * 2,
                    .conv = l.seq.conv[li].ptr,
                    .state = l.seq.state[li].ptr,
                    .state_out = lk.state_out,
                    .log = lk.log,
                    .ctl = lk.log_ctl,
                    .keep_proj = lk.proj,
                    .keep_hist = lk.hist,
                    .row0 = @intCast(gr0),
                    .rows = @intCast(l.rows),
                };
                gr0 += l.rows;
            }
            tables[li] = t;
        }
        if (lin > 0) try pass.upload(pass.s.gdn_lanes_tab, gbuf[0 .. lin * @sizeOf(gdn_lanes.GdnLanes)]);
    }
}

/// The round's attention (including fused merge + gate) in one launch a kernel.
pub fn attn(pass: anytype, lw: anytype, ai: usize, pa: u64, gated_out: u64, xs_ptr: u64) !void {
    if (comptime !@hasDecl(@TypeOf(pass.tri), "lanesGlue")) return error.NativeGlueRequired;
    const s = pass.s;
    const g = pass.tri.lanesGlue() orelse return error.NativeGlueRequired;
    const n = pass.rows;
    const lp = s.lanes_tab + state.lanes_ptrs_off + ai * lanes_n * 4 * 8;
    const li = s.lanes_tab + state.lanes_ints_off;
    var max_rows: usize = 0;
    var max_blocks: usize = 0;
    var chunks: usize = 0;
    var cap: usize = 0;
    for (pass.lanes) |l| {
        const ends = l.pos + l.rows;
        max_rows = @max(max_rows, l.rows);
        if (ends / wt.index_ratio > wt.index_top) max_blocks = @max(max_blocks, @min(state.scoreStride(l.seq.cap), cdiv(ends, wt.index_ratio)));
        chunks = @max(chunks, cdiv(@min(ends, wt.dense_keys), 512));
        cap = @max(cap, l.seq.cap);
    }
    // one stride for every lane's rows of the engine's block scores (reserved for the longest cache)
    const nb = state.scoreStride(cap);
    const scores = pass.lanes[0].seq.scores;
    const h = lw.heads;
    const has_sparse = max_blocks > 0;
    const sms = if (@hasField(@TypeOf(pass.k.*), "sms")) pass.k.sms else 0;
    // Dynamic split-K on multi-lane decode (fits existing 20,480 head-chunk s.po budget with zero extra VRAM):
    // - TP4 (h.q<=4): CH=32 (n<=8, saturates 188 SMs at CONC_4!) / CH=64 (n<=32) / CH=128 (n<=128, halves s.po traffic at CONC_8!).
    // - TP2 (h.q<=8): CH=32 (n<=3) / CH=64 (n<=64) / CH=512.
    // - TP1 (h.q==16): CH=128 when sparse and low-n (n < 10 on <=64 SMs; >=10 already launches 240-480 CTAs at CH=512).
    const ch: usize = if (h.q <= 4)
        (if (n <= 8) @as(usize, 32) else if (n <= 32) 64 else if (n <= 128) 128 else 512)
    else if (h.q <= 8)
        (if (n <= 3) @as(usize, 32) else if (n <= 64) 64 else 512)
    else if (n <= 64 and has_sparse and (sms >= 96 or n < 10))
        128
    else
        512;
    if (ch != 512) {
        chunks = 0;
        for (pass.lanes) |l| {
            const ends = l.pos + l.rows;
            chunks = @max(chunks, cdiv(@min(ends, wt.dense_keys), ch));
        }
    }
    const wg = @import("cuda_window_graph.zig");
    chunks = wg.bucketChunks(chunks, glue.decodeNch(ch, has_sparse));
    const max_rows_b = widestBucket(max_rows);
    if (g.hasPrepPoolLanes()) {
        try g.attnPrepPoolLanes(pass.stream, pa, lp, li, lw.q_scale.ptr, lw.k_scale.ptr, lw.i_scale.ptr, lw.ik_scale.ptr, s.inv, s.q, s.iq, wt.eps, n, h);
    } else {
        try g.attnPrepLanes(pass.stream, pa, lp, li, lw.q_scale.ptr, lw.k_scale.ptr, lw.i_scale.ptr, s.inv, s.q, s.iq, wt.eps, n, h);
        try g.qsaPoolLanes(pass.stream, lp, li, lw.ik_scale.ptr, s.inv, wt.eps, pass.lanes.len, max_rows_b);
    }
    if (has_sparse) {
        try g.qsaScoresLanes(pass.stream, s.iq, lp, li, scores, nb, pass.lanes.len, max_rows_b, max_blocks);
        const y_bytes = (s.cap * s.slots + s.slots) * wt.dims * 4;
        if (!try pass.k.trySelectLong(pass.stream, scores, li, true, s.qids, s.qnk, s.qspr, nb, wt.index_idw, wt.index_top, wt.index_ratio, n, max_blocks, s.y, y_bytes)) {
            var a: cuda.Args = .{};
            inline for (.{ scores, li, s.qids, s.qnk, s.qspr, cint(nb), cint(wt.index_idw), cint(wt.index_top), cint(wt.index_ratio) }) |v| a.add(v);
            try cuda.launch.launch(pass.k.select_lanes, .{ .grid = .{ .x = @intCast(n) }, .block = .{ .x = 1024 } }, pass.stream, &a);
        }
    }
    try g.attnChunksLanesCh(pass.stream, s.q, lp, li, s.po, s.pm, s.pl, s.qids, s.qnk, s.qspr, n, h, ch, chunks, has_sparse);
    try g.attnMergeGateLanesCh(pass.stream, s.po, s.pm, s.pl, li, pa, gated_out, xs_ptr, s.qnk, s.qspr, n, h, ch, has_sparse);
}

fn cint(v: usize) c_int {
    return @intCast(v);
}

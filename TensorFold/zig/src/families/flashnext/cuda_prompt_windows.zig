//! Several streams' drafted windows in one batched pass (Engine.windows), each row's bits its lone pass's.
const std = @import("std");
const cuda = @import("cuda");
const prompt = @import("cuda_prompt.zig");
const batch = prompt.batch;
const pocket = @import("cuda_pocket.zig");
const vocab = @import("cuda_prompt_wt.zig").vocab;
const window_graph = @import("cuda_window_graph.zig");
const Engine = prompt.Engine;
const Seq = prompt.Seq;

/// TF_FLASHNEXT_TP_WINDOW_GRAPH=0 disables CUDA window graphs on multi-rank TP (default: enabled).
fn tpWindowGraphOn() bool {
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_TP_WINDOW_GRAPH", true) catch true;
}

/// A drafted window as a graph (one chunk, scores left on the device, no media or adds); works on TP1/TP2/TP4.
pub fn forwardGraph(e: *Engine, comptime Tri: type, p: *batch.Pass(Tri), seq: *Seq, ids: []const u32, hooks: batch.Hooks) !bool {
    if (!window_graph.enabled() or hooks.logits != .all or hooks.host_logits or hooks.moe_add != null) return false;
    if (ids.len > @import("cuda_mtp.zig").max_rows or ids.len > p.s.cap or seq.media != null or p.m.pocket != null) return false;
    if (e.collective != null and !tpWindowGraphOn()) return false;
    const key = window_graph.Key.init(seq, seq.fed, ids.len, p.s, p.seq.scores, @intFromPtr(p.m.layers.ptr), hooks);
    try window_graph.stageWindow(p, ids, seq.fed);
    try e.graphs.window.run(e.gpa, e.stream.*, key, window_graph.Chunk(batch.Pass(Tri)){ .p = p, .ids = ids, .pos0 = seq.fed });
    seq.fed += ids.len;
    return true;
}

/// A stream's window in a shared pass: its rows, and where its rollback rows, hidden rows and scores go (0: none).
pub const Window = struct { seq: *Seq, ids: []const u32, keep: ?*const batch.Keep = null, streams: u64 = 0, logits: u64 = 0 };

/// Several streams' windows in one batched pass, each row's bits its lone pass's; `out` holds every row's scores.
pub fn windows(e: *Engine, comptime Tri: type, tri: Tri, wins: []const Window, out: u64) !void {
    return windowsReduce(e, Tri, tri, wins, out, 0);
}

pub fn windowsReduce(e: *Engine, comptime Tri: type, tri: Tri, wins: []const Window, out: u64, head_reduce: u8) !void {
    if (wins.len == 0) return error.UnexpectedTensor;
    var total: usize = 0;
    var cap: usize = 0;
    for (wins) |w| {
        if (w.ids.len == 0 or w.seq.fed + w.ids.len > w.seq.cap) return error.UnexpectedTensor;
        total += w.ids.len;
        cap = @max(cap, w.seq.cap);
    }
    if (total > e.chunk) return error.UnexpectedTensor;
    var lanes_buf: [32]batch.Lane = undefined;
    var ids_buf: [64]u32 = undefined;
    var untaught_buf: [64]bool = undefined;
    var scales_buf: [64]f32 = undefined;
    const lanes = if (wins.len <= lanes_buf.len) lanes_buf[0..wins.len] else try e.gpa.alloc(batch.Lane, wins.len);
    defer if (wins.len > lanes_buf.len) e.gpa.free(lanes);
    const ids = if (total <= ids_buf.len) ids_buf[0..total] else try e.gpa.alloc(u32, total);
    defer if (total > ids_buf.len) e.gpa.free(ids);
    // an untaught stream's rows read no pocket, as in a round
    const untaught = if (total <= untaught_buf.len) untaught_buf[0..total] else try e.gpa.alloc(bool, total);
    defer if (total > untaught_buf.len) e.gpa.free(untaught);
    const scales = if (total <= scales_buf.len) scales_buf[0..total] else try e.gpa.alloc(f32, total);
    defer if (total > scales_buf.len) e.gpa.free(scales);
    const s = try e.reserve(total);
    const scores = try e.reserveScores(cap, s.cap);
    var at: usize = 0;
    for (wins, lanes) |w, *l| {
        l.* = .{ .seq = w.seq.view(scores), .pos = w.seq.fed, .rows = w.ids.len, .keep = w.keep, .streams = w.streams, .logits = w.logits };
        @memcpy(ids[at..][0..w.ids.len], w.ids);
        @memset(untaught[at..][0..w.ids.len], w.seq.untaught);
        at += w.ids.len;
    }
    const reads = pocket.reads(untaught, scales);
    defer e.taught_rows = 0;
    if (reads == .some and e.pockets.mask() != 0) e.taught_rows = try e.pockets.rowScales(e.driver, e.stream, scales);
    e.syncSidecarAlpha();
    var p: batch.Pass(Tri) = .{
        .gpa = e.gpa,
        .io = e.io,
        .stream = e.stream.*,
        .tri = tri,
        .k = &e.batch_k,
        .s = s,
        .m = if (reads == .none) e.shipped() else e.model(),
        .seq = lanes[0].seq,
        .lanes = lanes,
        .hooks = .{ .logits = .all, .logits_out = out, .head_reduce = head_reduce },
    };
    const media = for (wins) |w| {
        if (w.seq.media != null) break true;
    } else false;
    if (window_graph.enabled() and p.m.pocket == null and !media and (e.collective == null or tpWindowGraphOn())) {
        // Staged, then the pass as a graph keyed by every lane's buffers (lockstep across TP ranks).
        const attn = @import("cuda_batch_lanes.zig").useAttn(&p, ids.len);
        const key = window_graph.SharedKey.initReduce(lanes, s, scores, @intFromPtr(p.m.layers.ptr), out, attn, head_reduce);
        try window_graph.stageWindow(&p, ids, 0);
        try e.graphs.shared.run(e.gpa, e.stream.*, key, window_graph.Chunk(batch.Pass(Tri)){ .p = &p, .ids = ids, .pos0 = 0 });
    } else try p.chunk(ids, 0, null);
    // each stream's last row in its host scores only when asked: the drafted windows' draws read `out` and complete()
    const host = @import("cuda_batch_state.zig").verifyHostLogits();
    if (host) try e.complete();
        const d = e.stream.d;
        const leader = e.collective == null or e.collective.?.rank == 0;
        at = 0;
        for (wins) |w| {
            at += w.ids.len;
            if (host and leader) try cuda.memory.download(d, out + (at - 1) * vocab * 2, std.mem.sliceAsBytes(w.seq.logits)[0 .. vocab * 2]);
            w.seq.fed += w.ids.len;
        }
}

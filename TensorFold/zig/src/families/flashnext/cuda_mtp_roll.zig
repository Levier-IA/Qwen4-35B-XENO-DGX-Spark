//! A partial keep: the kept rows replayed over the DeltaNet layers (as a graph), or moved on with pending rows.
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const loop = @import("cuda_loop.zig");
const parts = @import("cuda_batch_state.zig");
const prompt = @import("cuda_prompt.zig");
const gdn = @import("cuda_gdn.zig");
const Draft = @import("cuda_mtp_draft.zig").Draft;
const window_graph = @import("cuda_window_graph.zig");
const std = @import("std");

fn cint(v: usize) c_int {
    return @intCast(v);
}

/// fn_late_roll: each DeltaNet layer's conv window and the n-gram tail from their saved copies, `keep` rows on.
pub fn lateRoll(o: anytype, seq: *prompt.Seq, d: *Draft, keep: usize) !void {
    const lin = loop.linearSlots();
    var t: parts.RollJobs = .{};
    var n: usize = 0;
    var widest_cd: usize = wt.wide;
    const flush = struct {
        fn go(o_: anytype, t_: *parts.RollJobs, n_: *usize, widest_: *usize, keep_: usize) !void {
            if (n_.* == 0) return;
            t_.n = @intCast(n_.*);
            var a: cuda.Args = .{};
            a.add(t_.*);
            a.add(cint(keep_));
            try cuda.launch.launch(o_.e.batch_k.late_roll, .{ .grid = .{ .x = @intCast((widest_.* + 255) / 256), .y = @intCast(n_.*) }, .block = .{ .x = 256 } }, o_.e.stream.*, &a);
            n_.* = 0;
            widest_.* = wt.wide;
        }
    }.go;
    for (0..lin) |li| {
        const layer = loop.gdnPhysicalLayer(li);
        const lw = &o.e.layers[layer];
        const lk = d.keep.gdnAt(layer, li);
        const h = lw.heads;
        if (n == parts.roll_jobs_max) try flush(o, &t, &n, &widest_cd, keep);
        t.j[n] = .{ .win = seq.conv[li].ptr, .hist = lk.hist, .rows = lk.proj, .stride = @intCast(h.projWidth()), .taps = @intCast(gdn.taps - 1), .c = @intCast(h.convDim()) };
        widest_cd = @max(widest_cd, h.convDim());
        n += 1;
    }
    if (n == parts.roll_jobs_max) try flush(o, &t, &n, &widest_cd, keep);
    t.j[n] = .{ .win = seq.tail.ptr, .hist = d.saved.ptr + d.layout.tail_at, .rows = d.saved.ptr + d.layout.nrow_at, .stride = @intCast(wt.wide), .taps = @intCast(wt.ple_tail_n), .c = @intCast(wt.wide) };
    n += 1;
    try flush(o, &t, &n, &widest_cd, keep);
}

/// The kept rows replayed on the window's start state (device work alone: a graph holds it).
const Replay = struct {
    e: *prompt.Engine,
    st: cuda.Stream,
    s: *parts.Scratch,
    seq: *prompt.Seq,
    d: *Draft,
    keep: usize,

    pub fn run(r: @This()) !void {
        const k = &r.e.batch_k;
        const rs = r.s;
        try copyAsync(r.st, r.seq.tail.ptr, r.d.saved.ptr + r.d.layout.tail_at, wt.ple_tail_n * wt.wide * 2);
        try shift(k, r.st, r.seq.tail.ptr, r.d.saved.ptr + r.d.layout.nrow_at, wt.wide, r.keep, wt.ple_tail_n, wt.wide);
        const lin = loop.linearSlots();
        for (0..lin) |li| {
            const layer = loop.gdnPhysicalLayer(li);
            const lw = &r.e.layers[layer];
            // the sequence's state is still the window's start (the pass wrote its end state to the spare)
            const lk = r.d.keep.gdnAt(layer, li);
            const h = lw.heads;
            const g = try k.gdnSet(h);
            try copyAsync(r.st, r.seq.conv[li].ptr, lk.hist, r.d.layout.conv);
            var f: cuda.Args = .{};
            for ([_]u64{ lk.proj, r.seq.conv[li].ptr, lw.cw.ptr, lw.a_log.ptr, lw.dt.ptr, rs.gq, rs.gk, rs.gv, rs.ggb }) |v| f.add(v);
            try cuda.launch.launch(g.front, .{ .grid = .{ .x = @intCast(r.keep), .y = h.nk + h.nv }, .block = .{ .x = 256 } }, r.st, &f);
            var a: cuda.Args = .{};
            for ([_]u64{ rs.gq, rs.gk, rs.gv, rs.ggb, r.seq.state[li].ptr }) |v| a.add(v);
            a.add(cint(r.keep));
            a.add(rs.ys);
            const v_blocks: u32 = if (h.nv == 8) gdn.dv else gdn.dv / 16;
            const blk: u32 = if (h.nv == 8) 32 else 128;
            try cuda.launch.launch(g.chain, .{ .grid = .{ .x = h.nv, .y = v_blocks }, .block = .{ .x = blk } }, r.st, &a);
            try shift(k, r.st, r.seq.conv[li].ptr, lk.proj, h.projWidth(), r.keep, gdn.taps - 1, h.convDim());
        }
    }
};

/// The replay of `keep` kept rows; its ~146 launches as one graph on each rank, keyed by every buffer they touch.
pub fn replay(e: *prompt.Engine, s: *parts.Scratch, seq: *prompt.Seq, d: *Draft, keep: usize) !void {
    return graphed(e, s, seq, d, keep, Replay{ .e = e, .st = e.stream.*, .s = s, .seq = seq, .d = d, .keep = keep });
}

/// `r` (no collective runs in it) as the engine's rollback graph for these buffers and rows, or eagerly when off.
pub fn graphed(e: anytype, s: *const parts.Scratch, seq: anytype, d: anytype, keep: usize, r: anytype) !void {
    if (!window_graph.enabled()) return r.run();
    const key: window_graph.RollbackKey = .init(seq, d, keep, s);
    try e.graphs.rollback.run(e.gpa, e.stream.*, key, r);
}

fn copyAsync(stream: cuda.Stream, dst: u64, src: u64, n: usize) !void {
    if (n == 0) return;
    try stream.d.check(stream.d.api.cuMemcpyDtoDAsync_v2(dst, src, n, stream.handle), "cuMemcpyDtoDAsync");
}

fn shift(k: *const parts.Kernels, st: cuda.Stream, win: u64, rows_ptr: u64, stride: usize, n: usize, taps: usize, c: usize) !void {
    var a: cuda.Args = .{};
    a.add(win);
    a.add(rows_ptr);
    a.add(@as(c_longlong, @intCast(stride)));
    a.add(cint(n));
    a.add(cint(taps));
    a.add(cint(c));
    try cuda.launch.launch(k.shift, .{ .grid = .{ .x = @intCast((c + 255) / 256) }, .block = .{ .x = 256 } }, st, &a);
}

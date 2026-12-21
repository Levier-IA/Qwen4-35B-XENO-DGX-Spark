//! A shared pass's DeltaNet steps over its lanes in one launch each (fn_gdn_lanes_*; TF_FLASHNEXT_GDN_LANES=0: off).
const std = @import("std");
const cuda = @import("cuda");
const gdn = @import("cuda_gdn.zig");
const parts = @import("cuda_batch_state.zig");
const LayerKeep = parts.LayerKeep;
const Layer = @import("cuda_prompt_load.zig").Layer;

/// A shared pass's lanes for the one-launch DeltaNet steps (fn_lanes::Lane / Lanes in flashnext_batch.cu, by value).
pub const GdnLane = extern struct { proj: u64 = 0, conv: u64 = 0, state: u64 = 0, state_out: u64 = 0, log: u64 = 0, ctl: u64 = 0, keep_proj: u64 = 0, keep_hist: u64 = 0, row0: c_int = 0, rows: c_int = 0 };
pub const gdn_lanes_max = 16;
pub const GdnLanes = extern struct { l: [gdn_lanes_max]GdnLane = @splat(.{}), n: c_int = 0 };

comptime {
    std.debug.assert(@sizeOf(GdnLane) == 72 and @sizeOf(GdnLanes) == 1160);
}

fn cint(v: usize) c_int {
    return @intCast(v);
}

/// TF_FLASHNEXT_GDN_LANES=0: a shared pass's DeltaNet steps a lane at a time (default: one launch a step).
pub fn on() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_GDN_LANES", true) catch true;
}

/// A shared pass's DeltaNet steps, one launch each; works for full, half (TP2), and quarter (TP4) heads.
/// Returns `true` if handled; sets `deferred_shift.* = true` when conv shift is deferred into fused `fn_gdn_norm_lanes_shift_tab`.
pub fn once(self: anytype, lw: *const Layer, layer: usize, li: usize) !bool {
    var dummy: bool = false;
    return onceDeferShift(self, lw, layer, li, &dummy);
}

pub fn onceDeferShift(self: anytype, lw: *const Layer, layer: usize, li: usize, deferred_shift: *bool) !bool {
    deferred_shift.* = false;
    const h = lw.heads;
    if (!on() or self.lanes.len < 2 or self.lanes.len > gdn_lanes_max) return false;
    if (!h.eql(.full) and !h.eql(.half) and !h.eql(.quarter)) return false;
    const KT = switch (@typeInfo(@TypeOf(self.k))) {
        .pointer => |p| p.child,
        else => @TypeOf(self.k),
    };
    const ex: ?*const @import("cuda_batch_kernels.zig").GdnExtra = if (comptime @hasDecl(KT, "gdnExtra")) (try self.k.gdnExtra(h)) else null;
    const ex_keep = if (ex) |e| e.lanes_keep else self.k.lanes_keep;
    const ex_front = if (ex) |e| e.lanes_front else self.k.lanes_front;
    const ex_chain = if (ex) |e| e.lanes_chain else self.k.lanes_chain;
    const ex_shift = if (ex) |e| e.lanes_shift else self.k.lanes_shift;
    const pw = h.projWidth();
    const cd = h.convDim();
    const s = self.s;
    var t: GdnLanes = .{ .n = @intCast(self.lanes.len) };
    var row0: usize = 0;
    var widest: usize = 0;
    var keeps = false;
    for (self.lanes, t.l[0..self.lanes.len]) |l, *x| {
        if (l.rows >= 64) return false;
        const lk: LayerKeep = if (l.keep) |kp| kp.gdnAt(layer, li) else .{};
        const proj = s.proj + row0 * pw * 2;
        for ([_]u64{ proj, l.seq.conv[li].ptr, lk.proj, lk.hist }) |p| if (p % 16 != 0) return false;
        x.* = .{ .proj = proj, .conv = l.seq.conv[li].ptr, .state = l.seq.state[li].ptr, .state_out = lk.state_out, .log = lk.log, .ctl = lk.log_ctl, .keep_proj = lk.proj, .keep_hist = lk.hist, .row0 = @intCast(row0), .rows = @intCast(l.rows) };
        keeps = keeps or lk.proj != 0 or lk.hist != 0;
        widest = @max(widest, l.rows);
        row0 += l.rows;
    }
    const n: u32 = @intCast(self.lanes.len);
    const v_blocks: u32 = if (h.nv == 8) gdn.dv / 4 else gdn.dv / 16;
    const chain_blk: u32 = if (h.nv == 8) 64 else 128;
    const use_tab = (comptime @hasField(@TypeOf(self.*), "lanes_attn")) and self.lanes_attn and
        (comptime @hasField(@TypeOf(s.*), "gdn_lanes_tab")) and s.gdn_lanes_tab != 0 and
        ex != null and ex.?.lanes_keep_tab != null and ex.?.lanes_front_tab != null and
        ex.?.lanes_chain_tab != null and ex.?.lanes_shift_tab != null;
    const pdl = if (comptime @hasField(KT, "native_lane")) self.k.native_lane.pdl else false;
    if (use_tab) {
        const tp: u64 = s.gdn_lanes_tab + li * @sizeOf(GdnLanes);
        const widest_b: usize = @import("cuda_batch_lanes.zig").widestBucket(widest);
        // keep_proj/keep_hist are fused directly into lanes_front_tab (-30 launches/step + repairs gdn_proj->front PDL!).
        var f: cuda.Args = .{};
        f.add(lw.cw.ptr);
        f.add(lw.a_log.ptr);
        f.add(lw.dt.ptr);
        f.add(s.gq);
        f.add(s.gk);
        f.add(s.gv);
        f.add(s.ggb);
        f.add(cint(parts.late_rows));
        f.add(tp);
        try cuda.launch.launch(ex.?.lanes_front_tab.?, .{ .grid = .{ .x = @intCast(widest_b), .y = h.nk + h.nv, .z = n }, .block = .{ .x = 256 }, .pdl = pdl }, self.stream, &f);
        var c: cuda.Args = .{};
        c.add(s.gq);
        c.add(s.gk);
        c.add(s.gv);
        c.add(s.ggb);
        c.add(s.ys);
        c.add(cint(parts.late_rows));
        c.add(cint(parts.lateStoreFor(h)));
        c.add(tp);
        try cuda.launch.launch(ex.?.lanes_chain_tab.?, .{ .grid = .{ .x = h.nv, .y = v_blocks, .z = n }, .block = .{ .x = chain_blk }, .pdl = pdl }, self.stream, &c);
        if (ex.?.norm_lanes_shift_tab != null) {
            // Defer conv shift into fused fn_gdn_norm_lanes_shift_tab (-30 launches/step + repairs chain->norm->out_proj PDL!).
            deferred_shift.* = true;
            return true;
        }
        var w: cuda.Args = .{};
        w.add(tp);
        try cuda.launch.launch(ex.?.lanes_shift_tab.?, .{ .grid = .{ .x = @intCast((cd + 255) / 256), .y = n }, .block = .{ .x = 256 }, .pdl = pdl }, self.stream, &w);
        return true;
    }
    if (keeps) {
        const keep_vecs = (widest * pw + (gdn.taps - 1) * cd) / 8;
        const keep_ctas: u32 = @intCast(@max(@as(usize, 1), @min(@as(usize, 64), (keep_vecs + 255) / 256)));
        var a: cuda.Args = .{};
        a.add(t);
        try cuda.launch.launch(ex_keep, .{ .grid = .{ .x = keep_ctas, .y = n }, .block = .{ .x = 256 }, .pdl = pdl }, self.stream, &a);
    }
    var f: cuda.Args = .{};
    f.add(lw.cw.ptr);
    f.add(lw.a_log.ptr);
    f.add(lw.dt.ptr);
    f.add(s.gq);
    f.add(s.gk);
    f.add(s.gv);
    f.add(s.ggb);
    f.add(cint(parts.late_rows));
    f.add(t);
    try cuda.launch.launch(ex_front, .{ .grid = .{ .x = @intCast(widest), .y = h.nk + h.nv, .z = n }, .block = .{ .x = 256 }, .pdl = pdl }, self.stream, &f);
    var c: cuda.Args = .{};
    c.add(s.gq);
    c.add(s.gk);
    c.add(s.gv);
    c.add(s.ggb);
    c.add(s.ys);
    c.add(cint(parts.late_rows));
    c.add(cint(parts.lateStoreFor(h)));
    c.add(t);
    try cuda.launch.launch(ex_chain, .{ .grid = .{ .x = h.nv, .y = v_blocks, .z = n }, .block = .{ .x = chain_blk }, .pdl = pdl }, self.stream, &c);
    var w: cuda.Args = .{};
    w.add(t);
    try cuda.launch.launch(ex_shift, .{ .grid = .{ .x = @intCast((cd + 255) / 256), .y = n }, .block = .{ .x = 256 }, .pdl = pdl }, self.stream, &w);
    return true;
}

test {
    _ = @import("cuda_batch_gdn_lanes_test.zig");
}

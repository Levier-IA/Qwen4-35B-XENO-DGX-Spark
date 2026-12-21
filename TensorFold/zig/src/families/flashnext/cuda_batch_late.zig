//! Pending DeltaNet rows (TF_FLASHNEXT_KEEP_LATE): a window's rows into its stream's log, its chain after them.
const cuda = @import("cuda");
const gdn = @import("cuda_gdn.zig");
const parts = @import("cuda_batch_state.zig");
const Layer = @import("cuda_prompt_load.zig").Layer;

fn cint(v: usize) c_int {
    return @intCast(v);
}

/// fn_gdn_front_log: q as fn_gdn_front's, the rows' k, v and gates into `keep`'s log after its pending rows.
/// When `front_log_keep` is present, fuses keep.proj[0..cd] + keep.hist inline (saves 60 D2D copies/step & repairs PDL!).
pub fn frontKeep(k: anytype, stream: cuda.Stream, lw: *const Layer, proj: u64, conv: u64, rows: usize, gq: u64, keep: parts.LayerKeep) !bool {
    const h = lw.heads;
    const f_keep = if (comptime @hasDecl(@TypeOf(k.*), "gdnExtra")) (try k.gdnExtra(h)).front_log_keep else null;
    const f_fn = f_keep orelse return false;
    var f: cuda.Args = .{};
    f.add(proj);
    f.add(conv);
    f.add(lw.cw.ptr);
    f.add(lw.a_log.ptr);
    f.add(lw.dt.ptr);
    f.add(gq);
    f.add(keep.log);
    f.add(keep.log_ctl);
    f.add(cint(parts.late_rows));
    f.add(keep.proj);
    f.add(keep.hist);
    const pdl = if (comptime @hasField(@TypeOf(k.*), "native_lane")) k.native_lane.pdl else false;
    try cuda.launch.launch(f_fn, .{ .grid = .{ .x = @intCast(rows), .y = h.nk + h.nv }, .block = .{ .x = 256 }, .pdl = pdl }, stream, &f);
    return true;
}

pub fn front(k: anytype, stream: cuda.Stream, lw: *const Layer, proj: u64, conv: u64, rows: usize, gq: u64, keep: parts.LayerKeep) !void {
    const h = lw.heads;
    const f_fn = if (comptime @hasDecl(@TypeOf(k.*), "gdnExtra")) (try k.gdnExtra(h)).front_log else k.front_log;
    var f: cuda.Args = .{};
    f.add(proj);
    f.add(conv);
    f.add(lw.cw.ptr);
    f.add(lw.a_log.ptr);
    f.add(lw.dt.ptr);
    f.add(gq);
    f.add(keep.log);
    f.add(keep.log_ctl);
    f.add(cint(parts.late_rows));
    const pdl = if (comptime @hasField(@TypeOf(k.*), "native_lane")) k.native_lane.pdl else false;
    try cuda.launch.launch(f_fn, .{ .grid = .{ .x = @intCast(rows), .y = h.nk + h.nv }, .block = .{ .x = 256 }, .pdl = pdl }, stream, &f);
}

/// fn_gdn_rows_late: the pending rows on `state`, then the window's rows into ys, optional end state to keep.state_out.
pub fn chain(k: anytype, stream: cuda.Stream, h: @import("cuda_heads.zig").Heads, gq: u64, keep: parts.LayerKeep, state: u64, rows: usize, ys: u64) !void {
    if (keep.log == 0) return error.UnexpectedTensor;
    const c_fn = if (comptime @hasDecl(@TypeOf(k.*), "gdnExtra")) (try k.gdnExtra(h)).chain_late else k.chain_late;
    var a: cuda.Args = .{};
    a.add(gq);
    a.add(keep.log);
    a.add(keep.log_ctl);
    a.add(cint(parts.late_rows));
    a.add(cint(parts.lateStoreFor(h)));
    a.add(state);
    a.add(keep.state_out);
    a.add(cint(rows));
    a.add(ys);
    const v_blocks: u32 = if (h.nv == 8) gdn.dv else gdn.dv / 16;
    const blk: u32 = if (h.nv == 8) 32 else 128;
    const pdl = if (comptime @hasField(@TypeOf(k.*), "native_lane")) k.native_lane.pdl else false;
    try cuda.launch.launch(c_fn, .{ .grid = .{ .x = h.nv, .y = v_blocks }, .block = .{ .x = blk }, .pdl = pdl }, stream, &a);
}

//! The prompt GDN block's launches: fn_gdn_fused (front, chain, gated norm in one kernel a value head), the gated norm.
const std = @import("std");
const cuda = @import("cuda");
const gdn = @import("cuda_gdn.zig");
const Heads = @import("cuda_heads.zig").Heads;
const parts = @import("cuda_batch_state.zig");
const eps = @import("cuda_prompt_wt.zig").eps;

/// One kernel a value head for a lone stream's pass, unless TF_FLASHNEXT_GDN_FUSED=0 (three launches, the same bits).
pub fn on() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_GDN_FUSED", true) catch true;
}

/// fn_gdn_fused's inputs: projection rows, conv window and taps, gate parameters, the state and where it goes.
pub const In = struct { proj: u64, conv: u64, cw: u64, a_log: u64, dt: u64, state: u64, state_out: u64, norm: u64, heads: Heads, cuts: [2]Cut = .{ .{}, .{} } };

/// A prompt cache mark inside the pass: the state after `row` rows (1 .. rows) also into `state`; row 0: none.
pub const Cut = struct { row: u32 = 0, state: u64 = 0 };

/// fn_gdn_front, fn_gdn_chain_tpr and fn_gdn_norm over `rows` rows in one launch (their bits): out and xs.
pub fn launch(f: cuda.Function, stream: cuda.Stream, in: In, rows: usize, out: u64, xs: u64) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ in.proj, in.conv, in.cw, in.a_log, in.dt, in.state, in.state_out }) |v| a.add(v);
    a.add(@as(c_int, @intCast(rows)));
    a.add(in.norm);
    a.add(eps);
    for ([_]u64{ out, xs, 0 }) |v| a.add(v); // no fp32 readouts kept
    // the marks run with whole heads only: a rank's half set (fn_gdn_fused_h8) takes none
    std.debug.assert(in.heads.nv == gdn.nv or (in.cuts[0].row == 0 and in.cuts[1].row == 0));
    if (in.heads.nv == gdn.nv) for (in.cuts) |c| {
        a.add(@as(c_int, @intCast(c.row)));
        a.add(c.state);
    };
    try cuda.launch.launch(f, .{ .grid = .{ .x = in.heads.nv }, .block = .{ .x = parts.gdn_fused_threads }, .shared = parts.gdn_fused_smem }, stream, &a);
}

/// Chunked WY Tensor-Core GDN prefill (2 CTAs/head) writing BF16 ys_out; caller follows with `norm_bf16`.
pub fn launchWy(f: cuda.Function, stream: cuda.Stream, in: In, rows: usize, ys: u64) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ in.proj, in.conv, in.cw, in.a_log, in.dt, in.state, in.state_out }) |v| a.add(v);
    a.add(@as(c_int, @intCast(rows)));
    a.add(ys);
    try cuda.launch.launch(f, .{ .grid = .{ .x = in.heads.nv, .y = 2 }, .block = .{ .x = 256 }, .shared = parts.gdn_wy_smem }, stream, &a);
}

/// Chunked WY Tensor-Core GDN prefill + 2-CTA Cluster DSMEM fused gated RMSNorm (eliminates ys_out + norm_bf16).
pub fn launchWyNorm(f: cuda.Function, stream: cuda.Stream, in: In, rows: usize, out: u64) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ in.proj, in.conv, in.cw, in.a_log, in.dt, in.state, in.state_out }) |v| a.add(v);
    a.add(@as(c_int, @intCast(rows)));
    a.add(out);
    a.add(in.norm);
    a.add(eps);
    try cuda.launch.launch(f, .{
        .grid = .{ .x = in.heads.nv, .y = 2 },
        .block = .{ .x = 256 },
        .shared = parts.gdn_wy_smem,
        .cluster = .{ .x = 1, .y = 2, .z = 1 },
    }, stream, &a);
}

/// 3-Stage Parallel Chunked WY Tensor-Core GDN prefill + fused gated RMSNorm + direct FP8G kin() quant + conv shift.
pub fn launchWy3(prep_fn: cuda.Function, recur_fn: cuda.Function, recur_c2: ?cuda.Function, out_fn: cuda.Function, stream: cuda.Stream, in: In, rows: usize, ws: u64, out: u64, xs: u64, shift_conv: bool, pdl: bool, clusters: bool, out_q: u64, out_s: u64) !void {
    const chunks: u32 = @intCast((rows + 31) / 32);
    var a1: cuda.Args = .{};
    for ([_]u64{ in.proj, in.conv, in.cw, in.a_log, in.dt }) |v| a1.add(v);
    a1.add(@as(c_int, @intCast(rows)));
    a1.add(ws);
    try cuda.launch.launch(prep_fn, .{ .grid = .{ .x = chunks, .y = in.heads.nv }, .block = .{ .x = 256 }, .shared = parts.gdn_wy3_prep_smem, .pdl = pdl }, stream, &a1);

    var a2: cuda.Args = .{};
    a2.add(in.state);
    a2.add(in.state_out);
    a2.add(@as(c_int, @intCast(rows)));
    a2.add(ws);
    if (clusters and recur_c2 != null) {
        try cuda.launch.launch(recur_c2.?, .{
            .grid = .{ .x = in.heads.nv, .y = 16, .z = 2 },
            .block = .{ .x = 128 },
            .shared = 36864,
            .cluster = .{ .x = 1, .y = 1, .z = 2 },
            .pdl = pdl,
        }, stream, &a2);
    } else {
        try cuda.launch.launch(recur_fn, .{ .grid = .{ .x = in.heads.nv, .y = 16 }, .block = .{ .x = 128 }, .shared = parts.gdn_wy3_recur_smem, .pdl = pdl }, stream, &a2);
    }

    var a3: cuda.Args = .{};
    for ([_]u64{ ws, in.proj, in.norm }) |v| a3.add(v);
    a3.add(eps);
    a3.add(@as(c_int, @intCast(rows)));
    a3.add(out);
    a3.add(xs);
    a3.add(if (shift_conv) in.conv else @as(u64, 0));
    a3.add(out_q);
    a3.add(out_s);
    try cuda.launch.launch(out_fn, .{ .grid = .{ .x = chunks, .y = in.heads.nv }, .block = .{ .x = 256 }, .shared = parts.gdn_wy3_out_smem, .pdl = pdl }, stream, &a3);
}

/// fn_gdn_norm over `rows` readouts ys: the gated norm into out, its sums into xs.
pub fn norm(f: cuda.Function, stream: cuda.Stream, ys: u64, proj: u64, norm_w: u64, out: u64, xs: u64, rows: usize, heads: Heads, pdl: bool) !void {
    var b: cuda.Args = .{};
    for ([_]u64{ ys, proj, norm_w }) |v| b.add(v);
    b.add(eps);
    for ([_]u64{ out, xs }) |v| b.add(v);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = heads.nv }, .block = .{ .x = gdn.dv }, .pdl = pdl }, stream, &b);
}

/// Fused fn_gdn_norm + 3-tap conv shift (+ optional direct 1x64 kin() FP8G quant for fn_gdn_norm_bf16_shift!).
pub fn normShift(f: cuda.Function, stream: cuda.Stream, ys: u64, proj: u64, norm_w: u64, out: u64, xs: u64, conv: u64, rows: usize, heads: Heads, pdl: bool) !void {
    var b: cuda.Args = .{};
    for ([_]u64{ ys, proj, norm_w }) |v| b.add(v);
    b.add(eps);
    for ([_]u64{ out, xs, conv }) |v| b.add(v);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = heads.nv }, .block = .{ .x = gdn.dv }, .pdl = pdl }, stream, &b);
}

pub fn normBf16ShiftQ(f: cuda.Function, stream: cuda.Stream, ys: u64, proj: u64, norm_w: u64, out: u64, xs: u64, conv: u64, out_q: u64, out_s: u64, rows: usize, heads: Heads, pdl: bool) !void {
    var b: cuda.Args = .{};
    for ([_]u64{ ys, proj, norm_w }) |v| b.add(v);
    b.add(eps);
    for ([_]u64{ out, xs, conv, out_q, out_s }) |v| b.add(v);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = heads.nv }, .block = .{ .x = gdn.dv }, .pdl = pdl }, stream, &b);
}

/// Fused multi-lane fn_gdn_norm + fn_gdn_lanes_shift_tab (-30 launches/step on CONC_4/CONC_8 + unbroken PDL!).
pub fn normLanesShiftTab(f: cuda.Function, stream: cuda.Stream, ys: u64, proj: u64, norm_w: u64, out: u64, xs: u64, tp: u64, rows: usize, heads: Heads, pdl: bool) !void {
    var b: cuda.Args = .{};
    for ([_]u64{ ys, proj, norm_w }) |v| b.add(v);
    b.add(eps);
    for ([_]u64{ out, xs, tp }) |v| b.add(v);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = heads.nv }, .block = .{ .x = gdn.dv }, .pdl = pdl }, stream, &b);
}

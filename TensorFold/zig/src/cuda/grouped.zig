//! experts.route's plan on experts.cu's kernels: routed pairs grouped by expert into items, shared by MoE families.
const std = @import("std");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");

const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

pub const small = 1024; // pairs the one-block plan takes; wider plans rank in blocks of 1024 pairs
pub const max_experts = 1024; // experts.cu's EMAX: the plan counts each expert's pairs in a shared array that long

/// experts.max_items: an item per used expert plus one per `tile` pairs past its first.
pub fn maxItems(pairs: usize, experts: usize, tile: usize) usize {
    return @min(pairs, experts) + pairs / tile;
}

/// Scratch the plan writes: members, items (expert, first, count), counts, and the wide path's rank and hist.
pub const Plan = struct { members: u64, items: u64, counts: u64, rank: u64, hist: u64 };

/// experts.cu's plan instances (cuobjdump -symbols of the experts fatbin).
pub const symbols = struct {
    pub const plan = "_ZN10tf_experts11plan_kernelEPKiiiiPiS2_S2_";
    pub const plan_rows = "_ZN10tf_experts9plan_rowsEPKiiiiPiS2_S2_S1_i";
    pub const rank = "_ZN10tf_experts9plan_rankEPKiiiPiS2_";
    pub const rank_rows = "_ZN10tf_experts14plan_rank_rowsEPKiiiPiS2_S1_i";
    pub const offsets = "_ZN10tf_experts12plan_offsetsEiiiPiS0_S0_";
    pub const scatter = "_ZN10tf_experts12plan_scatterEPKiiiS1_S1_Pi";
    pub const scatter_rows = "_ZN10tf_experts17plan_scatter_rowsEPKiiiS1_S1_PiS1_i";
    pub const plan_ep = "fn_plan_kernel_ep";
    pub const plan_ep_clear = "fn_plan_kernel_ep_clear";
    pub const rank_ep = "fn_plan_rank_ep";
    pub const scatter_ep = "fn_plan_scatter_ep";
};

pub const Router = struct {
    plan_small: Function,
    plan_rows: Function,
    plan_rank: Function,
    plan_offsets: Function,
    plan_scatter: Function,
    plan_rank_rows: Function,
    plan_scatter_rows: Function,
    plan_ep: ?Function = null,
    plan_ep_clear: ?Function = null,
    rank_ep: ?Function = null,
    scatter_ep: ?Function = null,
    pdl: bool = false,

    /// The plan kernels from a loaded experts module (kernels.experts).
    pub fn resolve(mod: Module) !Router {
        return .{
            .plan_small = try mod.function(symbols.plan),
            .plan_rows = try mod.function(symbols.plan_rows),
            .plan_rank = try mod.function(symbols.rank),
            .plan_offsets = try mod.function(symbols.offsets),
            .plan_scatter = try mod.function(symbols.scatter),
            .plan_rank_rows = try mod.function(symbols.rank_rows),
            .plan_scatter_rows = try mod.function(symbols.scatter_rows),
            .plan_ep = mod.function(symbols.plan_ep) catch null,
            .plan_ep_clear = mod.function(symbols.plan_ep_clear) catch null,
            .rank_ep = mod.function(symbols.rank_ep) catch null,
            .scatter_ep = mod.function(symbols.scatter_ep) catch null,
        };
    }

    pub fn hasEp(r: Router) bool {
        return r.plan_ep != null and r.rank_ep != null and r.scatter_ep != null;
    }

    /// Small-batch EP plan fused with zeroing `clear_buf` (`clear_f32` floats, multiple of 4); returns true if fused.
    /// Cap inline 1-SM clear at 32768 floats (128 KiB, M<=16): above M=16, 1-SM clear stalls fp8_up's grid_wait across all 188 SMs,
    /// whereas cuMemsetD8Async clears 288-576 KiB across all 188 SMs in ~0.3 us.
    pub fn tryRouteEpClear(r: Router, s: Stream, picks: u64, pairs: usize, first: usize, count: usize, tile: usize, p: Plan, clear_buf: u64, clear_f32: usize) !bool {
        const f = r.plan_ep_clear orelse return false;
        if (pairs > small or (clear_f32 & 3) != 0 or clear_f32 > 32768) return false;
        var a: launch_.Args = .{};
        a.add(picks);
        for ([_]usize{ pairs, first, count, tile }) |v| a.add(@as(c_int, @intCast(v)));
        for ([_]u64{ p.members, p.items, p.counts, clear_buf }) |v| a.add(v);
        a.add(@as(c_int, @intCast(clear_f32 >> 2)));
        try goPdl(f, s, 1, 1024, &a, r.pdl);
        return true;
    }

    /// route with an inline expert offset `first` (subtracts `first` inside plan kernels, skipping fn_ep_picks).
    /// Always runs the EP PDL kernels even when `first == 0` so Rank 0 preserves the same PDL chain as Ranks 1..3.
    pub fn routeEp(r: Router, s: Stream, picks: u64, pairs: usize, first: usize, count: usize, tile: usize, p: Plan) !void {
        if (pairs <= small) {
            var a: launch_.Args = .{};
            a.add(picks);
            for ([_]usize{ pairs, first, count, tile }) |v| a.add(@as(c_int, @intCast(v)));
            for ([_]u64{ p.members, p.items, p.counts }) |v| a.add(v);
            return goPdl(r.plan_ep.?, s, 1, 1024, &a, r.pdl);
        }
        const nblk = (pairs + 1023) / 1024;
        var a: launch_.Args = .{};
        a.add(picks);
        for ([_]usize{ pairs, first, count }) |v| a.add(@as(c_int, @intCast(v)));
        a.add(p.rank);
        a.add(p.hist);
        try goPdl(r.rank_ep.?, s, nblk, 1024, &a, r.pdl);
        var b: launch_.Args = .{};
        for ([_]usize{ nblk, count, tile }) |v| b.add(@as(c_int, @intCast(v)));
        for ([_]u64{ p.hist, p.items, p.counts }) |v| b.add(v);
        try goPdl(r.plan_offsets, s, 1, 1024, &b, r.pdl);
        var c: launch_.Args = .{};
        c.add(picks);
        for ([_]usize{ pairs, first, count }) |v| c.add(@as(c_int, @intCast(v)));
        for ([_]u64{ p.rank, p.hist, p.members }) |v| c.add(v);
        try goPdl(r.scatter_ep.?, s, (pairs + 255) / 256, 256, &c, r.pdl);
    }

    fn goPdl(f: Function, s: Stream, grid: usize, block: u32, a: *launch_.Args, pdl: bool) !void {
        try launch_.launch(f, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = block }, .pdl = pdl }, s, a);
    }

    fn go(f: Function, s: Stream, grid: usize, block: u32, a: *launch_.Args) !void {
        try launch_.launch(f, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = block } }, s, a);
    }

    /// route over the first `rows.*` rows' pairs (`per` a row; `rows` a device int, 0: all), at any width.
    pub fn routeRows(r: Router, s: Stream, picks: u64, pairs: usize, count: usize, tile: usize, p: Plan, rows: u64, per: usize) !void {
        if (rows == 0) return r.route(s, picks, pairs, count, tile, p);
        if (pairs > small) return r.wide(s, picks, pairs, count, tile, p, .{ .rows = rows, .per = per });
        var a: launch_.Args = .{};
        a.add(picks);
        for ([_]usize{ pairs, count, tile }) |v| a.add(@as(c_int, @intCast(v)));
        for ([_]u64{ p.members, p.items, p.counts, rows }) |v| a.add(v);
        a.add(@as(c_int, @intCast(per)));
        return go(r.plan_rows, s, 1, 1024, &a);
    }

    /// experts.route: `pairs` int32 expert ids at `picks` grouped into items of at most `tile` pairs (16 decode).
    pub fn route(r: Router, s: Stream, picks: u64, pairs: usize, count: usize, tile: usize, p: Plan) !void {
        if (pairs > small) return r.wide(s, picks, pairs, count, tile, p, null);
        var a: launch_.Args = .{};
        a.add(picks);
        for ([_]usize{ pairs, count, tile }) |v| a.add(@as(c_int, @intCast(v)));
        for ([_]u64{ p.members, p.items, p.counts }) |v| a.add(v);
        return go(r.plan_small, s, 1, 1024, &a);
    }

    /// The plan ranked in blocks of 1024 pairs; `live` (a device row count and pairs a row) caps the pairs planned.
    fn wide(r: Router, s: Stream, picks: u64, pairs: usize, count: usize, tile: usize, p: Plan, live: ?struct { rows: u64, per: usize }) !void {
        const nblk = (pairs + 1023) / 1024;
        var a: launch_.Args = .{};
        a.add(picks);
        a.add(@as(c_int, @intCast(pairs)));
        a.add(@as(c_int, @intCast(count)));
        a.add(p.rank);
        a.add(p.hist);
        if (live) |l| {
            a.add(l.rows);
            a.add(@as(c_int, @intCast(l.per)));
        }
        try go(if (live != null) r.plan_rank_rows else r.plan_rank, s, nblk, 1024, &a);
        var b: launch_.Args = .{};
        for ([_]usize{ nblk, count, tile }) |v| b.add(@as(c_int, @intCast(v)));
        for ([_]u64{ p.hist, p.items, p.counts }) |v| b.add(v);
        try go(r.plan_offsets, s, 1, 1024, &b);
        var c: launch_.Args = .{};
        c.add(picks);
        c.add(@as(c_int, @intCast(pairs)));
        c.add(@as(c_int, @intCast(count)));
        for ([_]u64{ p.rank, p.hist, p.members }) |v| c.add(v);
        if (live) |l| {
            c.add(l.rows);
            c.add(@as(c_int, @intCast(l.per)));
        }
        try go(if (live != null) r.plan_scatter_rows else r.plan_scatter, s, (pairs + 255) / 256, 256, &c);
    }
};

test "plan capacity as experts.max_items" {
    try std.testing.expectEqual(@as(usize, 7), maxItems(7, 385, 16));
    try std.testing.expectEqual(@as(usize, 385 + 2100 / 64), maxItems(2100, 385, 64));
    try std.testing.expectEqual(@as(usize, 21 + 1), maxItems(21, 385, 16));
}

//! route_rows.cu for every CUDA family: router logits on mma tiles and softmax top-k rows, a row's bits its own.
const std = @import("std");
const kernels = @import("kernels.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");

const Driver = @import("driver.zig").Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

/// Logits a top-k row reads at most (the kernel's NT * MOST) and picks it keeps (its scratch).
pub const most_experts = 1024;
pub const most_picks = 128;

/// tf_route_logits' staged rows (16 inputs and 32 experts, padded by 8): two stages of 128, or three of 256.
pub const many_shared: u32 = 2 * 48 * (128 + 8) * 2;
pub const few_shared: u32 = 3 * 48 * (256 + 8) * 2;
/// tf_route_logits_wide's: 64 inputs and 64 experts, two stages of 64 (36.9 KiB -> 2 CTAs/SM, 0 spills).
pub const wide_shared: u32 = 2 * 128 * (64 + 8) * 2;
/// tf_route_logits_sk's: 16 inputs and 16 experts, two stages of 128 (s_part reuses smem_raw[0..]).
pub const sk_shared: u32 = 2 * 32 * (128 + 8) * 2;
/// tf_route_logits_sk64's: 64 inputs and 16 experts, two stages of 64 (23,040 B -> 4 CTAs/SM, s_part=4,096 B reuses smem_raw[0..]).
pub const sk64_shared: u32 = 2 * 80 * (64 + 8) * 2;

pub const RouteRows = struct {
    mod: Module,
    logits_fn: Function,
    few_fn: Function,
    wide_fn: Function,
    sk_fn: ?Function = null,
    sk64_fn: ?Function = null,
    topk_fn: Function,
    topk_256_fn: ?Function = null,
    topk_256_quant_clear_fn: ?Function = null,
    topk_plan_ep_clear_fn: ?Function = null,
    pdl: bool = false,
    clusters: bool = false,
    sms: usize = 0,

    pub fn load(d: *const Driver) !RouteRows {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.route_rows);
        errdefer mod.unload();
        var dev: @import("abi.zig").Device = 0;
        var sms: c_int = 0;
        if (d.api.cuCtxGetDevice(&dev) == 0) _ = d.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, dev);
        const cap = d.currentCapability() catch 0;
        const r: RouteRows = .{
            .mod = mod,
            .logits_fn = try mod.function("tf_route_logits"),
            .few_fn = try mod.function("tf_route_logits_few"),
            .wide_fn = try mod.function("tf_route_logits_wide"),
            .sk_fn = mod.function("tf_route_logits_sk") catch null,
            .sk64_fn = mod.function("tf_route_logits_sk64") catch null,
            .topk_fn = try mod.function("tf_route_topk"),
            .topk_256_fn = mod.function("tf_route_topk_256") catch null,
            .topk_256_quant_clear_fn = mod.function("tf_route_topk_256_quant_clear") catch null,
            .topk_plan_ep_clear_fn = mod.function("tf_route_topk_plan_ep_clear") catch null,
            .pdl = (cap / 10) >= 12,
            .clusters = cap >= 90,
            .sms = @intCast(@max(sms, 0)),
        };
        try r.few_fn.allowDynamicShared(few_shared);
        try r.wide_fn.allowDynamicShared(wide_shared);
        if (r.sk_fn) |f| try f.allowDynamicShared(sk_shared);
        if (r.sk64_fn) |f| try f.allowDynamicShared(sk64_shared);
        return r;
    }

    pub fn unload(g: *RouteRows) void {
        g.mod.unload();
    }

    /// out [rows, e] fp32 = x [rows, d] (bf16, x_ld apart) times w [e, d] bf16 transposed; d % 16 == 0, 16-byte rows.
    pub fn logits(g: *const RouteRows, s: Stream, x: u64, x_ld: usize, w: u64, out: u64, rows: usize, d: usize, e: usize) !void {
        if (d % 16 != 0 or x_ld % 8 != 0 or x % 16 != 0 or w % 16 != 0) return error.RowShape;
        if (rows == 0 or e == 0) return;
        var a: launch_.Args = .{};
        a.add(x);
        a.add(@as(i32, @intCast(x_ld)));
        a.add(w);
        a.add(out);
        for ([_]usize{ rows, d, e }) |v| a.add(@as(i32, @intCast(v)));
        // up to 16 rows, deeper staging (the same sums: the router rows' reads set the time)
        const few = rows <= 16;
        // wide_fn is BM=64, BN=64 (80 CTAs x 8 warps = 640 warps at rows=1024; 4x fewer SMEM W loads vs BM=16/BN=32).
        const wide_min: usize = if (g.sms >= 96) 512 else 64;
        const use_pdl = g.pdl and (rows < 64 or g.sms >= 96);
        // Cluster Split-K decode & mid-batch router:
        // - rows <= 16: sk_fn (BM=16, BN=16, SK=4/8 -> 68-136 CTAs, 1x W reads).
        // - rows = 17..256: sk64_fn (BM=64, BN=16, SK=2/4/8 -> 68-136 CTAs, 1x-4x W reads vs 9x-16x!).
        const sk64_max: usize = if (g.sms >= 96) 256 else 128;
        if (g.clusters and rows > 16 and rows <= sk64_max and g.sk64_fn != null) {
            const sk: usize = if (rows <= 64) (if (g.sms >= 96) 8 else 4) else if (rows <= 128) (if (g.sms >= 96) 4 else 2) else 2;
            if (d % (16 * sk) == 0) {
                a.add(@as(i32, @intCast(sk)));
                try launch_.launch(g.sk64_fn.?, .{
                    .grid = .{ .x = @intCast((rows + 63) / 64), .y = @intCast((e + 15) / 16), .z = @intCast(sk) },
                    .block = .{ .x = 64 },
                    .shared = sk64_shared,
                    .cluster = .{ .x = 1, .y = 1, .z = @intCast(sk) },
                    .pdl = use_pdl,
                }, s, &a);
                return;
            }
        }
        const sk_max: usize = if (g.sms >= 96) 96 else 16;
        if (g.clusters and rows <= sk_max and g.sk_fn != null) {
            const sk: usize = if (rows <= 16) (if (g.sms >= 96) 8 else 4) else if (rows <= 48) 4 else 2;
            if (d % (16 * sk) == 0) {
                a.add(@as(i32, @intCast(sk)));
                try launch_.launch(g.sk_fn.?, .{
                    .grid = .{ .x = @intCast((rows + 15) / 16), .y = @intCast((e + 15) / 16), .z = @intCast(sk) },
                    .block = .{ .x = 64 },
                    .shared = sk_shared,
                    .cluster = .{ .x = 1, .y = 1, .z = @intCast(sk) },
                    .pdl = use_pdl,
                }, s, &a);
                return;
            }
        }
        if (rows >= wide_min) {
            // 64 rows and 64 experts a block (2 CTAs/SM, 0 spills); x walks the expert blocks: a row tile's run together
            try launch_.launch(g.wide_fn, .{ .grid = .{ .x = @intCast((e + 63) / 64), .y = @intCast((rows + 63) / 64), .z = 1 }, .block = .{ .x = 256 }, .shared = wide_shared, .pdl = use_pdl }, s, &a);
            return;
        }
        try launch_.launch(if (few) g.few_fn else g.logits_fn, .{ .grid = .{ .x = @intCast((rows + 15) / 16), .y = @intCast((e + 31) / 32), .z = 1 }, .block = .{ .x = 128 }, .shared = if (few) few_shared else many_shared, .pdl = use_pdl }, s, &a);
    }

    /// Each row's top_k of its first `experts` logits into picks and weights [rows, slots]; `shared`: slot top_k too.
    pub fn topk(g: *const RouteRows, s: Stream, l: u64, ld: usize, experts: usize, top_k: usize, picks: u64, wts: u64, slots: usize, rows: usize, shared: bool) !void {
        const need = experts + @intFromBool(shared);
        if (experts > most_experts or top_k == 0 or top_k > most_picks or top_k > experts or slots < top_k + @intFromBool(shared) or ld < need) return error.RowShape;
        if (rows == 0) return;
        var a: launch_.Args = .{};
        a.add(l);
        for ([_]usize{ ld, experts, top_k }) |v| a.add(@as(i32, @intCast(v)));
        a.add(picks);
        a.add(wts);
        a.add(@as(i32, @intCast(slots)));
        a.add(@as(i32, @intFromBool(shared)));
        const use_256 = experts <= 256 and g.topk_256_fn != null;
        const fn_tk = if (use_256) g.topk_256_fn.? else g.topk_fn;
        try launch_.launch(fn_tk, .{ .grid = .{ .x = @intCast(rows), .y = 1, .z = 1 }, .block = .{ .x = if (use_256) 32 else 128 }, .pdl = g.pdl and (rows < 64 or g.sms >= 96) }, s, &a);
    }

    /// Multi-CTA fused pre-wait 1x128 input quant + parallel s.moe_f32 clear + exact topk_256 (M CTAs x 128t, PDL).
    pub fn tryTopkQuantClear(
        g: *const RouteRows,
        s: Stream,
        l: u64,
        ld: usize,
        experts: usize,
        top_k: usize,
        picks: u64,
        wts: u64,
        slots: usize,
        rows: usize,
        shared: bool,
        x_in: u64,
        xq_out: u64,
        xs_out: u64,
        k_dim: usize,
        clear_buf: u64,
    ) !bool {
        const f = g.topk_256_quant_clear_fn orelse return false;
        if (rows == 0 or experts > 256 or (k_dim & 127) != 0) return false;
        var a: launch_.Args = .{};
        a.add(l);
        for ([_]usize{ ld, experts, top_k }) |v| a.add(@as(i32, @intCast(v)));
        a.add(picks);
        a.add(wts);
        a.add(@as(i32, @intCast(slots)));
        a.add(@as(i32, @intFromBool(shared)));
        a.add(x_in);
        a.add(xq_out);
        a.add(xs_out);
        a.add(@as(i32, @intCast(k_dim)));
        a.add(clear_buf);
        try launch_.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = 1, .z = 1 }, .block = .{ .x = 128 }, .pdl = g.pdl }, s, &a);
        return true;
    }

    /// Fused top-k (experts<=256) + small EP plan (rows*slots<=1024, count<=256) + pre-wait quant + pre-wait clear_buf.
    pub fn tryTopkPlanEpClear(
        g: *const RouteRows,
        s: Stream,
        l: u64,
        ld: usize,
        experts: usize,
        top_k: usize,
        wts: u64,
        slots: usize,
        rows: usize,
        shared: bool,
        first: usize,
        count: usize,
        tile: usize,
        p: @import("grouped.zig").Plan,
        clear_buf: u64,
        clear_f32: usize,
        x_in: u64,
        xq_out: u64,
        xs_out: u64,
        k_dim: usize,
    ) !bool {
        const f = g.topk_plan_ep_clear_fn orelse return false;
        if (rows == 0 or experts > 256 or count > 256 or rows * slots > 1024 or (clear_f32 & 3) != 0 or clear_f32 > 98304) return false;
        if (x_in != 0 and (k_dim & 127) != 0) return false;
        var a: launch_.Args = .{};
        a.add(l);
        for ([_]usize{ ld, experts, top_k }) |v| a.add(@as(i32, @intCast(v)));
        a.add(wts);
        a.add(@as(i32, @intCast(slots)));
        a.add(@as(i32, @intFromBool(shared)));
        for ([_]usize{ rows, first, count, tile }) |v| a.add(@as(i32, @intCast(v)));
        for ([_]u64{ p.members, p.items, p.counts, clear_buf }) |v| a.add(v);
        a.add(@as(i32, @intCast(clear_f32 >> 2)));
        for ([_]u64{ x_in, xq_out, xs_out }) |v| a.add(v);
        a.add(@as(i32, @intCast(k_dim)));
        try launch_.launch(f, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = 1024 }, .pdl = g.pdl }, s, &a);
        return true;
    }
};

test "the top-k scratch holds a 512-expert router's ten picks" {
    try std.testing.expect(most_experts >= 513 and most_picks >= 11);
}

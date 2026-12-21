//! Shared verify reductions have one completion; row checks and draws retain stream order.
const std = @import("std");
const cuda = @import("cuda");
const mtp = @import("cuda_mtp.zig");
const draw = @import("cuda_mtp_draw.zig");
const vocab = @import("cuda_prompt_wt.zig").vocab;
const environment = @import("sys").environment;
const full = @import("core").proposal_rows.Scores{ .vocab = vocab, .logical = vocab, .stride = vocab };
pub const rows_max = mtp.round_rows;
pub const vals_at = rows_max * 16;
pub const cols_at = vals_at + rows_max * draw.topk_max * 2;
pub const bytes = cols_at + rows_max * draw.topk_max * 4;

pub fn setting(raw: ?[]const u8) !bool {
    return environment.value(bool, "TF_FLASHNEXT_BATCH_DRAWS", raw, true);
}
pub fn enabled() !bool {
    return environment.read(bool, "TF_FLASHNEXT_BATCH_DRAWS", true);
}

pub const Batch = struct {
    device: cuda.DeviceBuffer,
    scores: cuda.DeviceBuffer,
    host: []align(8) u8,
    on: bool,
    pinned: bool = false,
    driver: ?*cuda.Driver = null,
    pub fn init(a: std.mem.Allocator, driver: *cuda.Driver, on: bool, columns: usize) !Batch {
        var b = try cuda.DeviceBuffer.alloc(driver, bytes);
        errdefer b.free();
        var scores = try cuda.DeviceBuffer.alloc(driver, @import("cuda_draft_draw.zig").scoreBytes(columns));
        errdefer scores.free();
        var raw: ?*anyopaque = null;
        if (driver.api.cuMemHostAlloc(&raw, bytes, 0) == 0 and raw != null) {
            const p: [*]align(8) u8 = @ptrCast(@alignCast(raw.?));
            return .{ .scores = scores, .device = b, .host = p[0..bytes], .on = on, .pinned = true, .driver = driver };
        }
        return .{ .scores = scores, .device = b, .host = std.mem.sliceAsBytes(try a.alloc(u64, bytes / 8)), .on = on };
    }
    pub fn deinit(b: *Batch, a: std.mem.Allocator) void {
        b.scores.free();
        b.device.free();
        if (b.pinned) {
            if (b.driver) |d| _ = d.api.cuMemFreeHost(@ptrCast(b.host.ptr));
        } else {
            a.free(std.mem.bytesAsSlice(u64, b.host));
        }
    }
    pub fn best(b: Batch, row: usize) [4]f32 {
        return std.mem.bytesToValue([4]f32, b.host[row * 16 ..][0..16]);
    }
    pub fn vals(b: Batch, row: usize, k: usize) []const u16 {
        return @alignCast(std.mem.bytesAsSlice(u16, b.host[vals_at + row * k * 2 ..][0 .. k * 2]));
    }
    pub fn cols(b: Batch, row: usize, k: usize) []const i32 {
        return @alignCast(std.mem.bytesAsSlice(i32, b.host[cols_at + row * k * 4 ..][0 .. k * 4]));
    }
};

/// A different top_k falls back; a prefix of another K's column-ordered set would change the draw.
pub fn matching(sm: ?mtp.Sampling, masks: []const u32, k: usize) bool {
    return masks.len == 0 and (!mtp.isSampled(sm) or (draw.usable(sm.?) and sm.?.top_k == k));
}

pub fn drawsMany(h: *const mtp.Head, st: cuda.Stream, a: std.mem.Allocator, scores: u64, ds: []const *mtp.Draft, sms: []const ?mtp.Sampling, masks: []const []const u32, outs: []const []u32) !void {
    return drawsManyOpt(h, st, null, a, scores, ds, sms, masks, outs, false);
}

pub fn drawsManyReduced(h: *const mtp.Head, st: cuda.Stream, a: std.mem.Allocator, scores: u64, ds: []const *mtp.Draft, sms: []const ?mtp.Sampling, masks: []const []const u32, outs: []const []u32) !void {
    return drawsManyOpt(h, st, null, a, scores, ds, sms, masks, outs, true);
}

pub fn drawsManySync(h: *const mtp.Head, st: cuda.Stream, collective: ?*@import("cuda_collective.zig").Collective, a: std.mem.Allocator, scores: u64, ds: []const *mtp.Draft, sms: []const ?mtp.Sampling, masks: []const []const u32, outs: []const []u32, pre_reduced: bool) !void {
    return drawsManyOpt(h, st, collective, a, scores, ds, sms, masks, outs, pre_reduced);
}

fn drawsManyOpt(h: *const mtp.Head, st: cuda.Stream, collective: ?*@import("cuda_collective.zig").Collective, a: std.mem.Allocator, scores: u64, ds: []const *mtp.Draft, sms: []const ?mtp.Sampling, masks: []const []const u32, outs: []const []u32, pre_reduced: bool) !void {
    if (ds.len != sms.len or ds.len != masks.len or ds.len != outs.len) return error.ProposalScoreShape;
    const b = h.draw_batch;
    var rows: usize = 0;
    var k: usize = 0;
    var greedy = false;
    for (ds, sms, masks, outs) |d, sm, mask, out| {
        if (d.rows > mtp.max_rows or out.len < d.rows) return error.ProposalScoreShape;
        rows += d.rows;
        if (mask.len != 0) continue;
        if (!mtp.isSampled(sm)) greedy = true else if (k == 0 and draw.usable(sm.?)) k = sm.?.top_k;
    }
    if (rows > rows_max) return error.ProposalScoreShape;
    // a lone stream uses group path only when pre_reduced (sharded head local argmax/top-K on TP2/TP4)
    const group = (b.on and ds.len > 1) or pre_reduced;
    if (group and (greedy or k != 0)) {
        if (pre_reduced) {
            // Distributed sharded lm_head already reduced into `scores` (same offsets as `b.device`).
            if (b.pinned) {
                if (k == 0) {
                    try st.d.check(st.d.api.cuMemcpyDtoHAsync_v2(@ptrCast(b.host.ptr), scores, rows * 16, st.handle), "cuMemcpyDtoHAsync");
                } else {
                    try st.d.check(st.d.api.cuMemcpyDtoHAsync_v2(@ptrCast(b.host.ptr + vals_at), scores + vals_at, rows * k * 2, st.handle), "cuMemcpyDtoHAsync");
                    try st.d.check(st.d.api.cuMemcpyDtoHAsync_v2(@ptrCast(b.host.ptr + cols_at), scores + cols_at, rows * k * 4, st.handle), "cuMemcpyDtoHAsync");
                }
                if (collective) |c| try c.finish(st) else try st.synchronize();
            } else {
                if (collective) |c| try c.finish(st) else try st.synchronize();
                if (k == 0) {
                    try cuda.memory.download(st.d, scores, b.host[0 .. rows * 16]);
                } else {
                    try cuda.memory.download(st.d, scores + vals_at, b.host[vals_at .. vals_at + rows * k * 2]);
                    try cuda.memory.download(st.d, scores + cols_at, b.host[cols_at .. cols_at + rows * k * 4]);
                }
            }
        } else {
            if (greedy) try h.argmax(st, scores, vocab, vocab, rows, b.device.ptr);
            if (k != 0) try h.topk(st, scores, vocab, vocab, rows, k, b.device.ptr + vals_at, b.device.ptr + cols_at);
            if (b.pinned) {
                if (greedy) try st.d.check(st.d.api.cuMemcpyDtoHAsync_v2(@ptrCast(b.host.ptr), b.device.ptr, rows * 16, st.handle), "cuMemcpyDtoHAsync");
                if (k != 0) {
                    try st.d.check(st.d.api.cuMemcpyDtoHAsync_v2(@ptrCast(b.host.ptr + vals_at), b.device.ptr + vals_at, rows * k * 2, st.handle), "cuMemcpyDtoHAsync");
                    try st.d.check(st.d.api.cuMemcpyDtoHAsync_v2(@ptrCast(b.host.ptr + cols_at), b.device.ptr + cols_at, rows * k * 4, st.handle), "cuMemcpyDtoHAsync");
                }
                if (collective) |c| try c.finish(st) else try st.synchronize();
            } else {
                if (collective) |c| try c.finish(st) else try st.synchronize();
                const dl_bytes: usize = if (k == 0) rows * 16 else bytes;
                try cuda.memory.download(st.d, b.device.ptr, b.host[0..dl_bytes]);
            }
        }
    } else if (collective) |c| {
        try c.finish(st);
    }
    var row0: usize = 0;
    for (ds, sms, masks, outs) |d, sm, mask, out| {
        defer row0 += d.rows;
        if (!group or !matching(sm, mask, k)) {
            try draw.draws(h, st, a, d, sm, mask, out);
            continue;
        }
        var pending: [mtp.max_rows]u32 = undefined;
        if (mtp.isSampled(sm)) {
            for (pending[0..d.rows], 0..) |*tok, r| tok.* = draw.drawTopk(a, b.vals(row0 + r, k), b.cols(row0 + r, k), null, d.fed0 + 1 + r, sm.?) catch |err| {
                if (err == error.ProposalNonfinite) try draw.badCandidates(h, st, d, r);
                return err;
            };
        } else if (pre_reduced and k != 0) {
            // Mixed greedy + top-K sharded head_reduce: cols[0] is exact global argmax (with lowest-col tie-break & <0 NaN sentinel).
            for (pending[0..d.rows], 0..) |*tok, r| {
                const c0 = b.cols(row0 + r, k)[0];
                if (c0 < 0 or @as(usize, @intCast(c0)) >= vocab) return error.ProposalNonfinite;
                tok.* = @intCast(c0);
            }
        } else {
            for (0..d.rows) |r| _ = full.pickBest(b.best(row0 + r)) catch |err| {
                draw.badVerify(d, r, b.best(row0 + r), null, false);
                return err;
            };
            for (pending[0..d.rows], 0..) |*tok, r| tok.* = try full.pickBest(b.best(row0 + r));
        }
        @memcpy(out[0..d.rows], pending[0..d.rows]);
    }
}

test "Flash Next batch draws: the environment flag rejects bad values by name" {
    try std.testing.expect(try setting(null));
    try std.testing.expect(try setting("1"));
    try std.testing.expect(!try setting("0"));
    for ([_][]const u8{ "", "2", "true", "-1", " 1" }) |s| try std.testing.expectError(error.InvalidEnvironment, setting(s));
}

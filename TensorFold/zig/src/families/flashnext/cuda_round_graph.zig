//! A single bounded decode graph, recaptured when sequence owners, scratch or attention geometry change.
const std = @import("std");
const cuda = @import("cuda");

pub fn enabled() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_DECODE_GRAPH", true) catch true;
}

pub const Key = struct {
    count: usize,
    owners: [32]u64 = @splat(0),
    chunks: [32]u32 = @splat(0),
    score_tiles: [32]u32 = @splat(0),
    scratch: u64,
    scores: u64,
    output: u64,

    pub fn init(seqs: anytype, scratch: u64, scores: u64, output: u64) !Key {
        if (seqs.len == 0 or seqs.len > 32) return error.UnexpectedTensor;
        var key: Key = .{ .count = seqs.len, .scratch = scratch, .scores = scores, .output = output };
        const wg = @import("cuda_window_graph.zig");
        for (seqs, 0..) |q, i| {
            if (q.rank_id == 0) return error.UnsupportedRankOperation;
            key.owners[i] = q.rank_id;
            const end = q.fed + 1;
            const scored = end / 4 > 512;
            const qh: usize = if (@hasField(@TypeOf(q.*), "heads")) q.heads.q else 16;
            const ch: usize = if (seqs.len == 1)
                @import("cuda_glue.zig").decodeChunkSize(1, qh, scored)
            else if (qh <= 4)
                (if (seqs.len <= 8) @as(usize, 32) else if (seqs.len <= 32) 64 else if (seqs.len <= 128) 128 else 512)
            else if (qh <= 8)
                (if (seqs.len <= 3) @as(usize, 32) else if (seqs.len <= 64) 64 else 512)
            else
                512;
            const nblks = (end + 3) / 4;
            const d4 = scored and ((seqs.len == 1 and nblks <= 32768) or (seqs.len <= 8 and nblks <= 16384));
            const long_sel = scored and end / 4 > 8192;
            const span: usize = if (d4) 64 else 256;
            key.chunks[i] = @intCast(wg.bucketChunks((@min(end, 2051) + ch - 1) / ch, (2051 + ch - 1) / ch));
            const sel_t: u32 = if (long_sel) @intCast(wg.selectLongTiles(seqs.len, if (seqs.len == 1) end / 4 else nblks)) else 0;
            key.score_tiles[i] = if (scored) @as(u32, @intCast(wg.bucketScoreTiles((nblks + span - 1) / span))) | ((sel_t & 0xff) << 22) | (@as(u32, @intFromBool(d4)) << 31) | (@as(u32, @intFromBool(long_sel)) << 30) else 0;
        }
        return key;
    }
};

pub const Cache = struct {
    exec: ?cuda.graph.Exec = null,
    key: ?Key = null,

    pub fn clear(c: *Cache) void {
        if (c.exec) |*e| e.deinit();
        c.* = .{};
    }

    pub fn run(c: *Cache, key: Key, pass: anytype, ids: []const u32) !void {
        try @import("cuda_window_graph.zig").stageWindow(pass, ids, 0);
        if (c.key == null or !std.meta.eql(c.key.?, key)) {
            const same_count = c.key != null and c.key.?.count == key.count and c.exec != null;
            if (!same_count) c.clear();
            try cuda.graph.beginCapture(pass.stream, .thread_local);
            pass.chunk(ids, 0, null) catch |err| {
                if (cuda.graph.endCapture(pass.stream)) |g| {
                    var discarded = g;
                    discarded.deinit();
                } else |_| {}
                return err;
            };
            var graph = try cuda.graph.endCapture(pass.stream);
            defer graph.deinit();
            var updated = false;
            if (same_count) {
                if (c.exec.?.update(graph)) |res| {
                    if (res == .success) updated = true;
                } else |_| {}
            }
            if (!updated) {
                c.clear();
                c.exec = try graph.instantiate();
                errdefer c.clear();
                try c.exec.?.upload(pass.stream);
            }
            c.key = key;
        }
        try c.exec.?.launchOn(pass.stream);
    }
};

test "decode graph keys invalidate on owner order, attention seams and score tile seams" {
    const Seq = struct { rank_id: u64, fed: usize };
    var first: Seq = .{ .rank_id = 1, .fed = 10 };
    var second: Seq = .{ .rank_id = 2, .fed = 10 };
    const base = try Key.init(@as([]const *Seq, &.{ &first, &second }), 1, 2, 3);
    try std.testing.expect(!std.meta.eql(base, try Key.init(@as([]const *Seq, &.{ &second, &first }), 1, 2, 3)));
    first.fed = 511;
    const before = try Key.init(@as([]const *Seq, &.{&first}), 1, 2, 3);
    first.fed = 512;
    try std.testing.expect(!std.meta.eql(before, try Key.init(@as([]const *Seq, &.{&first}), 1, 2, 3)));
    first.fed = 2048;
    const dense = try Key.init(@as([]const *Seq, &.{&first}), 1, 2, 3);
    first.fed = 2051;
    try std.testing.expect(!std.meta.eql(dense, try Key.init(@as([]const *Seq, &.{&first}), 1, 2, 3)));
    first.fed = 4095;
    const score = try Key.init(@as([]const *Seq, &.{&first}), 1, 2, 3);
    first.fed = 4096;
    try std.testing.expect(!std.meta.eql(score, try Key.init(@as([]const *Seq, &.{&first}), 1, 2, 3)));
}

test {
    _ = @import("cuda_round_graph_test.zig");
}

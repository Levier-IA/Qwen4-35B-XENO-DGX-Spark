//! Drafted windows' passes (one GPU), the draft head's pieces and rollback replays (any rank) as CUDA graphs.
const std = @import("std");
const cuda = @import("cuda");
const parts = @import("cuda_batch_state.zig");
const wt = @import("cuda_prompt_wt.zig");

// A key holds every host value its kernels take; uploads stay outside the graph (stageWindow); caches clear on realloc.

/// Graphs a cache holds at most; past it the cache starts over (finished sequences' graphs stay until then).
const max_graphs = 256;

var gens = std.atomic.Value(u64).init(1);

/// A sequence's or a draft's own number for the keys: a freed one's graphs never match a new one at its addresses.
pub fn nextGen() u64 {
    return gens.fetchAdd(1, .monotonic);
}

/// On by default (the same kernels, launched from a graph); TF_FLASHNEXT_WINDOW_GRAPH=0: every pass eagerly.
pub fn enabled() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_WINDOW_GRAPH", true) catch true;
}

/// TF_FLASHNEXT_WINDOW_GRAPH_PARITY=1: retain both whole-accept state/spare pointer directions (default: enabled).
pub fn retainSettleGraphs() bool {
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_WINDOW_GRAPH_PARITY", true) catch true;
}

/// attnRows' host values for rows ending at `ends` in a `cap`-token cache: dense chunks, the score grid (0: none), long selector flag.
pub const Geometry = struct {
    chunks: u32,
    score_grid: u32,
    score_d4: bool = false,
    score_d16: bool = false,
    long_sel: bool = false,
    sel_tiles: u32 = 0,

    pub fn at(ends: usize, cap: usize) Geometry {
        return atRows(ends, cap, 512);
    }

    pub fn atRows(ends: usize, cap: usize, rows: usize) Geometry {
        return atRowsHeads(ends, cap, rows, 16, 32768);
    }

    pub fn atRowsHeads(ends: usize, cap: usize, rows: usize, q_heads: usize, d4_max_blocks: usize) Geometry {
        const ratio = wt.index_ratio;
        const nb = parts.scoreStride(cap);
        const scored = ends / ratio > wt.index_top;
        const ch = @import("cuda_glue.zig").decodeChunkSize(rows, q_heads, scored);
        const nblks = @min(nb, (ends + ratio - 1) / ratio);
        const d16 = scored and rows > 4 and nblks >= 4096;
        const d4 = scored and !d16 and rows <= 16 and nblks <= d4_max_blocks;
        const span: usize = if (d4 or d16) 64 else 256;
        const long_sel = scored and ends / ratio > 8192;
        return .{
            .chunks = @intCast(bucketChunks((@min(ends, wt.dense_keys) + ch - 1) / ch, cdiv(wt.dense_keys, ch))),
            .score_grid = if (scored) @intCast(bucketScoreTiles((nblks + span - 1) / span)) else 0,
            .score_d4 = d4,
            .score_d16 = d16,
            .long_sel = long_sel,
            .sel_tiles = if (long_sel) @intCast(selectLongTiles(rows, ends / ratio)) else 0,
        };
    }
};

/// A key's two hashes: `shape` decides which kernels launch (the graph's slot), `moving` holds every other host value.
const Hash = struct {
    shape: std.hash.Wyhash = .init(0),
    moving: std.hash.Wyhash = .init(0),

    fn fixed(h: *Hash, v: u64) void {
        h.shape.update(std.mem.asBytes(&v));
    }

    /// Values a held graph takes in place (buffers, lengths, the sequence's number); whether each is 0 stays a shape.
    fn values(h: *Hash, vs: []const u64) void {
        for (vs) |v| {
            h.moving.update(std.mem.asBytes(&v));
            h.fixed(@intFromBool(v != 0));
        }
    }

    /// The length's host values: the score grid on or off, d4/d16 mode, and >32K multi-CTA selector launch other kernels.
    fn geometry(h: *Hash, g: Geometry) void {
        h.fixed(@intFromBool(g.score_d4));
        h.fixed(@intFromBool(g.score_d16));
        h.fixed(@intFromBool(g.long_sel));
        h.values(&[_]u64{ g.chunks, g.score_grid, g.sel_tiles });
    }

    fn keep(h: *Hash, k: ?*const parts.Keep) void {
        const kept = k orelse return h.fixed(0);
        h.fixed(1);
        h.values(std.mem.bytesAsSlice(u64, std.mem.asBytes(kept)));
    }
};

/// Every buffer a pass takes from a sequence's tables (conv windows, states, caches, tail, page table) as one value.
pub fn pieces(seq: anytype) u64 {
    const S = switch (@typeInfo(@TypeOf(seq))) {
        .pointer => |p| p.child,
        else => @TypeOf(seq),
    };
    var d: Digest = .{};
    inline for (.{ "conv", "state", "kc", "vc", "ikc", "pooled" }) |f| {
        for (@field(seq, f)) |b| d.add(b.ptr);
    }
    const pg = if (@hasField(S, "pg")) seq.pg else seq.pg();
    for ([_]u64{ seq.tail.ptr, pg.pt, @bitCast(pg.ps), @as(u32, @bitCast(pg.ptok)) }) |v| d.add(v);
    return d.final();
}

/// Values hashed in blocks (one update a block, not one a value).
const Digest = struct {
    h: std.hash.Wyhash = .init(0),
    buf: [64]u64 = undefined,
    n: usize = 0,

    fn add(d: *Digest, v: u64) void {
        if (d.n == d.buf.len) {
            d.h.update(std.mem.sliceAsBytes(&d.buf));
            d.n = 0;
        }
        d.buf[d.n] = v;
        d.n += 1;
    }

    fn final(d: *Digest) u64 {
        d.h.update(std.mem.sliceAsBytes(d.buf[0..d.n]));
        return d.h.final();
    }
};

/// A verify window's pass (Engine.forward): its rows and `hooks`' outputs, then the sequence's buffers and length.
pub const Key = struct {
    rows: u32,
    shape: u64,
    moving: u64,

    pub fn init(seq: anytype, pos0: usize, rows: usize, s: *const parts.Scratch, scores: u64, model: u64, hooks: parts.Hooks) Key {
        const S = switch (@typeInfo(@TypeOf(seq))) {
            .pointer => |p| p.child,
            else => @TypeOf(seq),
        };
        const qh: usize = if (@hasField(S, "heads")) seq.heads.q else 16;
        var h: Hash = .{};
        h.geometry(.atRowsHeads(pos0 + rows, seq.cap, rows, qh, 32768));
        h.values(&[_]u64{ seq.gen, seq.cap, pieces(seq), s.h, s.cap, scores, model, hooks.logits_out, hooks.streams });
        if (retainSettleGraphs()) {
            var parity: u64 = 0;
            if (hooks.keep) |keep| if (seq.state.len != 0) {
                for (keep.layers) |layer| {
                    if (layer.state_out == 0) continue;
                    parity = @intFromBool(seq.state[0].ptr < layer.state_out);
                    break;
                }
            };
            h.fixed(parity); // a shape bucket: the full pointers still move in place below
        }
        h.keep(hooks.keep);
        if (hooks.tail) |tail| { // absent (the switch off): the key hashes as before
            h.fixed(1);
            const tv = tail.values();
            h.values(&tv);
        }
        return .{ .rows = @intCast(rows), .shape = h.shape.final(), .moving = h.moving.final() };
    }
};

/// One piece of the draft head's pass (forwardHead): its rows, whether it is the last and scores, then its buffers.
pub const HeadKey = struct {
    rows: u32,
    last: bool,
    scores: bool,
    shape: u64,
    moving: u64,

    pub fn init(d: anytype, rows: usize, last: bool, scores: bool, input: u64, s: *const parts.Scratch, score_rows: u64) HeadKey {
        var h: Hash = .{};
        h.fixed(@intFromBool(input == d.out.ptr));
        h.geometry(.atRowsHeads(d.len + rows, d.cap, rows, 16, 32768));
        h.values(&[_]u64{ d.gen, d.cap, d.kc.ptr, input, d.out.ptr, d.dlogits.ptr, s.h, s.cap, score_rows });
        return .{ .rows = @intCast(rows), .last = last, .scores = scores, .shape = h.shape.final(), .moving = h.moving.final() };
    }
};

fn cdiv(a: usize, b: usize) usize {
    return (a + b - 1) / b;
}

/// Power-of-2 chunk bucket (capped at max_c): fn_attn_chunks early-exits c * CH >= n, eliminating ~90% of short-ctx graph recaptures.
pub fn bucketChunks(c: usize, max_c: usize) usize {
    if (c <= 1) return c;
    const p2 = std.math.ceilPowerOfTwo(usize, c) catch max_c;
    return @min(p2, max_c);
}

/// Coarse score-tile bucket: fn_qsa_scores early-exits j * span >= complete, eliminating >93% of long-ctx graph recaptures.
pub fn bucketScoreTiles(t: usize) usize {
    if (t == 0) return 0;
    if (t <= 16) return std.math.ceilPowerOfTwo(usize, t) catch t;
    return std.mem.alignForward(usize, t, 16);
}

/// Multi-CTA trySelectLong tile count capped to avoid 10-20x histogram amplification at 52K-97K context.
pub fn selectLongTiles(rows: usize, max_complete: usize) usize {
    const base_tiles: usize = if (rows <= 2) 128 else if (rows <= 8) 64 else if (rows <= 32) 32 else if (rows <= 128) 16 else 8;
    return @min(base_tiles, @max(@as(usize, 1), bucketScoreTiles((max_complete + 1023) / 1024)));
}

/// Several streams' drafted windows in one pass (Engine.windows): each lane's rows and outputs, then its buffers.
pub const SharedKey = struct {
    lanes: u32,
    rows: u32,
    /// The round's attention in one launch (cuda_batch_lanes.useAttn), other kernels than the per-lane ones.
    attn: bool,
    head_reduce: u8 = 0,
    shape: u64,
    moving: u64,

    pub fn init(lanes: []const parts.Lane, s: *const parts.Scratch, scores: u64, model: u64, out: u64, attn: bool) SharedKey {
        return initReduce(lanes, s, scores, model, out, attn, 0);
    }

    pub fn initReduce(lanes: []const parts.Lane, s: *const parts.Scratch, scores: u64, model: u64, out: u64, attn: bool, head_reduce: u8) SharedKey {
        var h: Hash = .{};
        var rows: usize = 0;
        var all_no_logits = true;
        var max_rows: usize = 0;
        var max_blocks: usize = 0;
        var max_cap: usize = 0;
        var has_keeps = false;
        for (lanes) |l| {
            rows += l.rows;
            if (l.logits != 0) all_no_logits = false;
            max_rows = @max(max_rows, l.rows);
            max_cap = @max(max_cap, l.seq.cap);
            if (l.keep) |kp| {
                for (kp.layers) |lk| {
                    if (lk.proj != 0 or lk.hist != 0) {
                        has_keeps = true;
                        break;
                    }
                }
                if (!has_keeps) for (kp.extra_linear) |lk| {
                    if (lk.proj != 0 or lk.hist != 0) {
                        has_keeps = true;
                        break;
                    }
                };
            }
            const ends = l.pos + l.rows;
            if (ends / wt.index_ratio > wt.index_top) max_blocks = @max(max_blocks, @min(parts.scoreStride(l.seq.cap), cdiv(ends, wt.index_ratio)));
        }
        const gdn_lanes = @import("cuda_batch_gdn_lanes.zig");
        const device_lanes = attn and lanes.len >= 2 and lanes.len <= gdn_lanes.gdn_lanes_max and all_no_logits and max_rows < 64 and gdn_lanes.on() and !@import("cuda_batch_taps.zig").on();
        if (device_lanes) {
            const batch_lanes = @import("cuda_batch_lanes.zig");
            const widest_b = batch_lanes.widestBucket(max_rows);
            const has_sparse = max_blocks > 0;
            // Match qsaScoresLanes / trySelectLong / attnChunksLanesCh dispatch conditions globally (0 per-lane tuple dependence!).
            const d16_tiles = if (has_sparse) bucketScoreTiles(cdiv(max_blocks, 64)) else 0;
            const score_d16 = has_sparse and lanes.len <= 16 and widest_b > 4 and widest_b <= 16 and (max_blocks >= 4096 or lanes.len * d16_tiles >= 128);
            const score_d4 = has_sparse and !score_d16 and lanes.len <= 8 and widest_b <= 9 and max_blocks <= 16384;
            const long_sel = has_sparse and rows <= 256 and max_blocks > 8192;
            const span: usize = if (score_d4 or score_d16) 64 else 256;
            const score_tiles: usize = if (has_sparse) bucketScoreTiles(cdiv(max_blocks, span)) else 0;
            const nb: usize = if (has_sparse) parts.scoreStride(max_cap) else 0;
            // Hash bucketed fine (ch=32/64), mid (ch=128), and coarse (ch=512) chunk bounds into moving so recaptures drop >90%.
            var max_ch_32: usize = 0;
            var max_ch_64: usize = 0;
            var max_ch_128: usize = 0;
            var max_ch_512: usize = 0;
            for (lanes) |l| {
                const ends = l.pos + l.rows;
                const keys = @min(ends, wt.dense_keys);
                max_ch_32 = @max(max_ch_32, cdiv(keys, 32));
                max_ch_64 = @max(max_ch_64, cdiv(keys, 64));
                max_ch_128 = @max(max_ch_128, cdiv(keys, 128));
                max_ch_512 = @max(max_ch_512, cdiv(keys, 512));
            }
            const qh = lanes[0].seq.q_heads;
            const b_fine = if (qh <= 4)
                (if (rows <= 8) bucketChunks(max_ch_32, cdiv(wt.dense_keys, 32)) else if (rows <= 32) bucketChunks(max_ch_64, cdiv(wt.dense_keys, 64)) else 0)
            else if (qh <= 8)
                (if (rows <= 3) bucketChunks(max_ch_32, cdiv(wt.dense_keys, 32)) else if (rows <= 64) bucketChunks(max_ch_64, cdiv(wt.dense_keys, 64)) else 0)
            else
                0;
            const b_128 = if (qh <= 4 and rows > 32 and rows <= 128) bucketChunks(max_ch_128, cdiv(wt.dense_keys, 128)) else if (qh > 8 and has_sparse and rows <= 64) bucketChunks(max_ch_128, cdiv(wt.dense_keys, 128)) else 0;
            const b_512 = bucketChunks(max_ch_512, cdiv(wt.dense_keys, 512));
            h.fixed(0xD3F1_C301);
            h.fixed(widest_b);
            h.fixed(@intFromBool(has_keeps));
            h.fixed(@intFromBool(has_sparse));
            h.fixed(@intFromBool(score_d4));
            h.fixed(@intFromBool(score_d16));
            const sel_tiles: usize = if (long_sel) selectLongTiles(rows, max_blocks) else 0;
            h.fixed(@intFromBool(long_sel));
            h.values(&[_]u64{ score_tiles, sel_tiles, nb, b_fine, b_128, b_512, s.h, s.cap, scores, model, out });
            return .{ .lanes = @intCast(lanes.len), .rows = @intCast(rows), .attn = attn, .head_reduce = head_reduce, .shape = h.shape.final(), .moving = h.moving.final() };
        }
        rows = 0;
        for (lanes) |l| {
            h.fixed(l.rows);
            const g_rows: usize = if (attn) (if (lanes.len <= 8 and l.rows <= 9) 4 else 512) else l.rows;
            const d4_max: usize = if (attn) 16384 else 32768;
            h.geometry(.atRowsHeads(l.pos + l.rows, l.seq.cap, g_rows, l.seq.q_heads, d4_max));
            if (retainSettleGraphs() and lanes.len <= 2) {
                var parity: u64 = 0;
                if (l.keep) |keep| if (l.seq.state.len != 0) {
                    for (keep.layers) |layer| {
                        if (layer.state_out == 0) continue;
                        parity = @intFromBool(l.seq.state[0].ptr < layer.state_out);
                        break;
                    }
                };
                h.fixed(parity);
            }
            h.values(&[_]u64{ l.seq.gen, pieces(l.seq), l.seq.cap, l.streams, l.logits });
            h.keep(l.keep);
            rows += l.rows;
        }
        h.values(&[_]u64{ s.h, s.cap, scores, model, out });
        return .{ .lanes = @intCast(lanes.len), .rows = @intCast(rows), .attn = attn, .head_reduce = head_reduce, .shape = h.shape.final(), .moving = h.moving.final() };
    }
};

/// A group of streams' draft-head pieces in one pass (Ops.headGroup): each lane's rows, then its buffers.
pub const HeadManyKey = struct {
    lanes: u32,
    rows: u32,
    scores: bool,
    shape: u64,
    moving: u64,

    pub fn init(ds: anytype, nexts: anytype, inputs: []const u64, total: usize, scores: bool, s: *const parts.Scratch, score_rows: u64) HeadManyKey {
        return initCopy(ds, nexts, inputs, total, scores, true, s, score_rows);
    }

    pub fn initCopy(ds: anytype, nexts: anytype, inputs: []const u64, total: usize, scores: bool, copy_logits: bool, s: *const parts.Scratch, score_rows: u64) HeadManyKey {
        var h: Hash = .{};
        h.fixed(@intFromBool(copy_logits));
        for (ds, nexts, inputs) |d, nx, input| {
            h.fixed(nx.len);
            const g_rows: usize = if (ds.len == 1) nx.len else if (ds.len <= 8 and nx.len <= 9) 4 else 512;
            const d4_max: usize = if (ds.len == 1) 32768 else 16384;
            h.geometry(.atRowsHeads(d.len + nx.len, d.cap, g_rows, 16, d4_max));
            h.values(&[_]u64{ d.gen, d.kc.ptr, d.cap, input, d.out.ptr, d.dlogits.ptr });
        }
        h.values(&[_]u64{ s.h, s.cap, score_rows });
        return .{ .lanes = @intCast(ds.len), .rows = @intCast(total), .scores = scores, .shape = h.shape.final(), .moving = h.moving.final() };
    }
};

/// A partial keep's replay over the DeltaNet layers (Ops.rollback): rows kept, then every buffer it touches.
pub const RollbackKey = struct {
    keep: u32,
    shape: u64,
    moving: u64,

    pub fn init(seq: anytype, d: anytype, keep: usize, s: *const parts.Scratch) RollbackKey {
        var h: Hash = .{};
        h.values(&[_]u64{ seq.gen, d.gen, seq.tail.ptr, d.saved.ptr, s.h, s.cap });
        for (seq.conv) |b| h.values(&[_]u64{b.ptr});
        for (seq.state) |b| h.values(&[_]u64{b.ptr});
        h.keep(&d.keep);
        return .{ .keep = @intCast(keep), .shape = h.shape.final(), .moving = h.moving.final() };
    }
};

/// A key without what moves between runs of one held graph (`moving`): the graph's slot.
pub fn slotOf(key: anytype) @TypeOf(key) {
    var slot = key;
    slot.moving = 0;
    return slot;
}

pub fn Cache(comptime K: type) type {
    return struct {
        const Self = @This();
        /// A held graph and the whole key it was last recorded for; the map holds it under its slot (slotOf).
        const Held = struct { key: K, exec: cuda.graph.Exec };
        map: std.AutoHashMapUnmanaged(K, Held) = .empty,
        /// Slots run once eagerly and are captured the second time (a one-off pass would never pay its capture back).
        seen: std.AutoHashMapUnmanaged(K, void) = .empty,
        /// Every run, including eager warm-ups and disabled-graph fallbacks; updates and replays split graph launches.
        calls: u64 = 0,
        captures: u64 = 0,
        replays: u64 = 0,
        /// Held graphs re-recorded at a new length, for a new sequence or on other buffers and updated in place.
        updates: u64 = 0,
        /// A capture failed: every later pass runs eagerly (logged once).
        off: bool = false,

        pub fn clear(c: *Self, gpa: std.mem.Allocator) void {
            var it = c.map.valueIterator();
            while (it.next()) |h| h.exec.deinit();
            c.map.clearAndFree(gpa);
            c.seen.clearAndFree(gpa);
        }

        /// `pass.run()` (kernels only: its uploads already queued) as `key`'s graph, captured first when new.
        pub fn run(c: *Self, gpa: std.mem.Allocator, stream: cuda.Stream, key: K, pass: anytype) !void {
            c.calls += 1;
            if (c.off) return pass.run();
            const slot = slotOf(key);
            if (c.map.getPtr(slot)) |h| {
                if (std.meta.eql(h.key, key)) {
                    c.replays += 1;
                    return h.exec.launchOn(stream);
                }
                // the same pass at another length, sequence or lane: recorded again, the held graph updated in place
                refresh(stream, pass, &h.exec) catch |err| return c.fail(err, pass);
                h.key = key;
                c.updates += 1;
                return h.exec.launchOn(stream);
            }
            if (c.map.count() >= max_graphs) {
                c.clear(gpa);
            } else if (c.seen.count() >= 4 * max_graphs) {
                // Only prune one-off seen slots; never wipe hot captured graphs in c.map!
                c.seen.clearRetainingCapacity();
            }
            if (!c.seen.contains(slot)) {
                try c.seen.put(gpa, slot, {});
                return pass.run();
            }
            var exec = capture(stream, pass) catch |err| return c.fail(err, pass);
            errdefer exec.deinit();
            try c.map.put(gpa, slot, .{ .key = key, .exec = exec });
            c.captures += 1;
            if (c.captures % 64 == 1) std.log.info("{s} graphs: {d} calls, {d} captured, {d} updated, {d} replayed, {d} held", .{ @typeName(K), c.calls, c.captures, c.updates, c.replays, c.map.count() });
            try exec.launchOn(stream);
        }

        /// The stream is out of capture again: this pass eagerly, and the ones after it.
        fn fail(c: *Self, err: anyerror, pass: anytype) !void {
            std.log.warn("{s} graphs off: capture failed ({s}), eager from here", .{ @typeName(K), @errorName(err) });
            c.off = true;
            return pass.run();
        }
    };
}

/// The engine's graph caches, one per kind of pass.
pub const Graphs = struct {
    window: Cache(Key) = .{},
    head: Cache(HeadKey) = .{},
    rollback: Cache(RollbackKey) = .{},
    shared: Cache(SharedKey) = .{},
    head_many: Cache(HeadManyKey) = .{},

    pub fn clear(g: *Graphs, gpa: std.mem.Allocator) void {
        g.window.clear(gpa);
        g.head.clear(gpa);
        g.rollback.clear(gpa);
        g.shared.clear(gpa);
        g.head_many.clear(gpa);
    }
};

/// The pass's kernels recorded into a graph, nothing launched; the stream left uncaptured.
fn record(stream: cuda.Stream, pass: anytype) !cuda.graph.Graph {
    try cuda.graph.beginCapture(stream, .thread_local);
    pass.run() catch |err| {
        if (cuda.graph.endCapture(stream)) |g| {
            var discarded = g;
            discarded.deinit();
        } else |_| {}
        return err;
    };
    return cuda.graph.endCapture(stream);
}

/// The pass's kernels captured and instantiated (uploaded to the device), nothing launched.
fn capture(stream: cuda.Stream, pass: anytype) !cuda.graph.Exec {
    var graph = try record(stream, pass);
    defer graph.deinit();
    var exec = try graph.instantiate();
    errdefer exec.deinit();
    try exec.upload(stream);
    return exec;
}

/// `exec` with the pass's values recorded now; a pass of other launches (another topology) gets a new executable.
fn refresh(stream: cuda.Stream, pass: anytype, exec: *cuda.graph.Exec) !void {
    var graph = try record(stream, pass);
    defer graph.deinit();
    if (try exec.update(graph) == .success) return;
    var fresh = try graph.instantiate();
    errdefer fresh.deinit();
    try fresh.upload(stream);
    exec.deinit();
    exec.* = fresh;
}

/// A window's uploads ahead of its pass: ids and positions, then its n-gram rows gathered and queued behind one fence.
pub fn stageWindow(p: anytype, ids: []const u32, pos0: usize) !void {
    const s = p.s;
    const n = ids.len;
    if (n == 0 or n > s.cap) return error.UnexpectedTensor;
    try s.ready();
    p.pos0 = pos0;
    const was = p.prepared;
    p.prepared = true;
    defer p.prepared = was;
    try p.stage(ids);
    const emb = s.hostEmb(n);
    const need_xs = if (comptime @hasField(@TypeOf(p.m), "layers"))
        !(p.m.layers.len > wt.ple_layer and p.m.layers[wt.ple_layer].key.native != null and p.m.layers[wt.ple_layer].val.native != null)
    else
        true;
    const xs: []f32 = if (need_xs) s.hostXs(n) else &.{};
    var gather: parts.Gather = .{ .ngram = p.m.ngram, .history = p.seq.history[0..], .ids = ids, .emb = emb, .xs = xs, .io = p.io, .lanes = p.lanes };
    gather.main();
    if (gather.failed) |err| return err;
    try p.upload(s.ple_emb, std.mem.sliceAsBytes(emb));
    if (need_xs) try p.upload(s.ple_xs, std.mem.sliceAsBytes(xs));
    try s.uploaded();
    p.staged = true;
}

/// A pass over a window whose uploads stageWindow queued: Pass.chunk launches its kernels alone.
pub fn Chunk(comptime P: type) type {
    return struct {
        p: *P,
        ids: []const u32,
        pos0: usize,

        pub fn run(r: @This()) !void {
            const tail = r.p.hooks.tail;
            if (tail) |t| try t.first(r.p.stream);
            try r.p.chunk(r.ids, r.pos0, null);
            if (tail) |t| try t.last(r.p.stream, r.p.s.ple_nrow);
        }
    };
}

test {
    _ = @import("cuda_window_graph_test.zig");
}

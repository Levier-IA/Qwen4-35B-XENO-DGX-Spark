//! Leader-owned operations replayed on the other CUDA rank; sequence and cache identities survive map relocation.
const std = @import("std");
const cuda = @import("cuda");
const prompt = @import("cuda_prompt.zig");
const snaps = @import("cuda_snap.zig");
const wire = @import("cuda_rank_wire.zig");
const Collective = @import("cuda_collective.zig").Collective;
const wt = @import("cuda_prompt_wt.zig");
const mtp = @import("cuda_mtp.zig");
const verify_rows = @import("cuda_rank_verify.zig");

pub const Identity = extern struct {
    config: [32]u8,
    index: [32]u8,
    program: [32]u8,
    checkpoint: [32]u8,
    context: u64,
    chunk: u64,
    decode_graph: u64 = 0,
    mtp: u64 = 0,
    head_sharded: u64 = 0,
    image_tokens: u64 = 0,
    max_images: u64 = 0,
    dense_split: u64 = 0,
    world: u64 = 2,
    dense_fp8: u64 = 0,
    hc_fp8: u64 = 0,
    head_fp8: u64 = 0,
    kv8: u64 = 0,
};

fn fileHash(a: std.mem.Allocator, io: std.Io, path: []const u8) ![32]u8 {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 28));
    defer a.free(bytes);
    var out: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &out, .{});
    return out;
}

/// The checkpoint's bytes as all ranks see them: TENSORFOLD_CHECKPOINT_SHA256 when set, else the cached full digest.
pub fn identity(a: std.mem.Allocator, io: std.Io, dir: []const u8, context: usize, chunk: usize) !Identity {
    return identityWorld(a, io, dir, context, chunk, 2, false);
}

pub fn identityWorld(a: std.mem.Allocator, io: std.Io, dir: []const u8, context: usize, chunk: usize, world: usize, kv8: bool) !Identity {
    var checkpoint: [32]u8 = undefined;
    const env = @import("sys").environment;
    const digest = try env.path("TENSORFOLD_CHECKPOINT_SHA256", (env.Process{}).get("TENSORFOLD_CHECKPOINT_SHA256"));
    if (digest) |given| {
        if (given.len != 64) return error.NoCheckpointIdentity;
        _ = std.fmt.hexToBytes(&checkpoint, given) catch return error.NoCheckpointIdentity;
    } else checkpoint = try @import("core").checkpoint_identity.fullIdentity(a, io, dir);
    const config = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(config);
    const index = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
    defer a.free(index);
    const program = try std.process.executablePathAlloc(io, a);
    defer a.free(program);
    const dense_fp8 = env.read(bool, "TF_FLASHNEXT_DENSE_FP8", false) catch false;
    const hc_fp8 = env.read(bool, "TF_FLASHNEXT_HC_FP8", dense_fp8) catch dense_fp8;
    const head_fp8 = env.read(bool, "TF_FLASHNEXT_HEAD_FP8", false) catch false;
    return .{
        .config = try fileHash(a, io, config),
        .index = try fileHash(a, io, index),
        .program = try fileHash(a, io, program),
        .checkpoint = checkpoint,
        .context = context,
        .chunk = chunk,
        .decode_graph = @intFromBool(@import("cuda_round_graph.zig").enabled()),
        .head_sharded = @intFromBool(try @import("cuda_head.zig").enabled()),
        .dense_split = @intFromBool(try @import("cuda_dense_split.zig").appliesDir(a, io, dir, world)),
        .world = world,
        .dense_fp8 = @intFromBool(dense_fp8),
        .hc_fp8 = @intFromBool(hc_fp8),
        .head_fp8 = @intFromBool(head_fp8),
        .kv8 = @intFromBool(kv8),
    };
}

/// How long a rank waits for its peer: a minute with a given digest, 30 when the peer may be hashing every byte.
pub fn linkWait() u64 {
    const env = @import("sys").environment;
    return if ((env.path("TENSORFOLD_CHECKPOINT_SHA256", (env.Process{}).get("TENSORFOLD_CHECKPOINT_SHA256")) catch null) != null) 60_000 else 30 * 60_000;
}

pub const Session = struct {
    gpa: std.mem.Allocator,
    world: usize = 2,
    rank: usize,
    benchmark_group: ?[]const u8 = null,
    link: wire.Link,
    peers: wire.Group = .{},
    collective: Collective,
    engine: *prompt.Engine = undefined,
    kv: ?*@import("cuda_kv_lanes.zig").State = null,
    next: u64 = 1,
    next_object: u64 = 1,
    seqs: std.AutoHashMapUnmanaged(u64, *prompt.Seq) = .empty,
    saved: std.AutoHashMapUnmanaged(u64, *snaps.Snap) = .empty,
    windows: std.AutoHashMapUnmanaged(u64, mtp.Draft) = .empty,
    drafting: bool = false,
    stopped: bool = false,
    available: std.atomic.Value(bool) = .init(true),

    fn peerLinks(s: *const Session) []const wire.Link {
        return if (s.peers.count != 0) s.peers.slice() else (&s.link)[0..1];
    }

    pub fn init(a: std.mem.Allocator, io: std.Io, host: []const u8, port: u16, rank: usize, mine: Identity, wait_ms: u64) !*Session {
        return initWorld(a, io, host, port, 2, rank, mine, wait_ms);
    }

    /// `wait_ms` bounds the link and the hello: peers may still be reading every byte for their digest (`linkWait`).
    pub fn initWorld(a: std.mem.Allocator, io: std.Io, host: []const u8, port: u16, world: usize, rank: usize, mine: Identity, wait_ms: u64) !*Session {
        if ((world != 2 and world != 4) or rank >= world) return error.BadRank;
        const s = try a.create(Session);
        errdefer a.destroy(s);
        if (wait_ms > 60_000) std.log.info("flashnext: rank {d}/{d} waits up to {d} min for peer ranks and their checkpoint digest", .{ rank, world, wait_ms / 60_000 });
        const secret = @import("sys").rank_auth.Secret.fromEnv() catch |e| {
            std.log.err("flashnext: {s}", .{@import("sys").rank_auth.explain(e) orelse @errorName(e)});
            return error.RankSecret;
        };
        const group = try wire.Group.open(io, host, port, world, rank, wait_ms, &secret);
        errdefer group.closeAll();
        const until = wire.deadline(wait_ms);
        const hello: wire.Header = .{ .kind = .hello, .arg = rank, .bytes = @sizeOf(Identity) };
        if (rank == 0) {
            try group.sendHeaderAll(hello, until);
            try group.sendAll(std.mem.asBytes(&mine), until);
            for (group.slice(), 1..) |pl, peer_rank| {
                const h = try pl.receiveHeader(until);
                if (h.kind != .hello or h.sequence != 0 or h.arg != peer_rank or h.bytes != @sizeOf(Identity) or h.flags != 0 or h.object != 0) return error.RankIdentity;
                var peer: Identity = undefined;
                try pl.receive(std.mem.asBytes(&peer), until);
                if (!sameIdentity(mine, peer)) return error.RankIdentity;
            }
        } else {
            const pl = group.peers[0];
            const h = try pl.receiveHeader(until);
            if (h.kind != .hello or h.sequence != 0 or h.arg != 0 or h.bytes != @sizeOf(Identity) or h.flags != 0 or h.object != 0) return error.RankIdentity;
            var peer: Identity = undefined;
            try pl.receive(std.mem.asBytes(&peer), until);
            try pl.sendHeader(hello, until);
            try pl.send(std.mem.asBytes(&mine), until);
            if (!sameIdentity(mine, peer)) return error.RankIdentity;
        }
        s.* = .{
            .gpa = a,
            .world = world,
            .rank = rank,
            .link = group.peers[0],
            .peers = group,
            .collective = try Collective.initWorld(group, world, rank, 30_000),
            .drafting = mine.mtp == 1,
        };
        return s;
    }

    pub fn healthy(s: *const Session) bool {
        if (!s.available.load(.acquire)) return false;
        for (s.peerLinks()) |pl| pl.checkPeer() catch return false;
        return true;
    }

    pub fn poison(s: *Session) void {
        s.stopped = true;
        s.available.store(false, .release);
        s.collective.abort();
        for (s.peerLinks()) |pl| _ = std.c.shutdown(pl.fd, std.posix.SHUT.RDWR);
    }

    pub fn deinit(s: *Session) void {
        if (s.rank == 0 and !s.stopped) {
            const h = s.command(.{ .kind = .stop }, &.{}) catch null;
            if (h) |sent| s.ack(sent) catch s.poison();
        }
        var wi = s.windows.valueIterator();
        while (wi.next()) |d| d.deinit();
        s.windows.deinit(s.gpa);
        if (s.benchmark_group) |b| s.gpa.free(b);
        s.collective.deinit();
        var qi = s.seqs.valueIterator();
        while (qi.next()) |q| {
            q.*.deinit(s.gpa);
            s.gpa.destroy(q.*);
        }
        s.seqs.deinit(s.gpa);
        var si = s.saved.valueIterator();
        while (si.next()) |saved| snaps.drop(s.gpa, s.engine.stream.*, saved.*);
        s.saved.deinit(s.gpa);
        for (s.peerLinks()) |pl| pl.close();
        s.gpa.destroy(s);
    }

    /// Every rank's host budgets the same number of streams and cache bytes, using the least local room.
    pub fn room(s: *Session, local: u64) !u64 {
        const until = wire.deadline(600_000);
        errdefer s.poison();
        const mine: wire.Header = .{ .kind = .ready, .arg = local };
        if (s.world == 2) {
            const peer = if (s.rank == 0) peer: {
                try s.link.sendHeader(mine, until);
                break :peer try s.link.receiveHeader(until);
            } else peer: {
                const h = try s.link.receiveHeader(until);
                try s.link.sendHeader(mine, until);
                break :peer h;
            };
            if (peer.kind != .ready or peer.sequence != 0 or peer.object != 0 or peer.bytes != 0 or peer.flags != 0) return error.BadRankFrame;
            return @min(local, peer.arg);
        }
        if (s.rank == 0) {
            var best = local;
            for (s.peerLinks()) |pl| {
                const peer = try pl.receiveHeader(until);
                if (peer.kind != .ready or peer.sequence != 0 or peer.object != 0 or peer.bytes != 0 or peer.flags != 0) return error.BadRankFrame;
                best = @min(best, peer.arg);
            }
            const agreed: wire.Header = .{ .kind = .ready, .arg = best };
            for (s.peerLinks()) |pl| try pl.sendHeader(agreed, until);
            return best;
        } else {
            try s.link.sendHeader(mine, until);
            const agreed = try s.link.receiveHeader(until);
            if (agreed.kind != .ready or agreed.sequence != 0 or agreed.object != 0 or agreed.bytes != 0 or agreed.flags != 0) return error.BadRankFrame;
            return @min(local, agreed.arg);
        }
    }

    /// The first collective once the peer has loaded: the load-ready exchange bounds the wait; a closed link ends it.
    pub fn afterLoad(s: *Session, io: std.Io, ctx: *const cuda.Context, stream: cuda.Stream) !void {
        _ = try s.room(std.math.maxInt(u64));
        s.benchmark_group = try @import("core").benchmark_group.cuda(s.gpa, io, ctx, &s.collective, stream);
    }

    pub fn command(s: *Session, input: wire.Header, payload: []const u8) !wire.Header {
        if (s.rank != 0 or s.stopped or s.collective.failed) return error.RankDisconnected;
        if (payload.len > wire.max_payload or input.bytes != payload.len) return error.BadRankFrame;
        errdefer s.poison();
        var h = input;
        h.sequence = s.next;
        s.next = std.math.add(u64, s.next, 1) catch return error.BadRankFrame;
        const until = wire.deadline(30_000);
        const raw = try h.encode();
        if (payload.len == 0) {
            for (s.peerLinks()) |pl| try pl.send(&raw, until);
        } else if (payload.len <= 4056) {
            // Coalesce header + small payload into one send() syscall per follower.
            var frame: [4096]u8 = undefined;
            @memcpy(frame[0..40], &raw);
            @memcpy(frame[40..][0..payload.len], payload);
            for (s.peerLinks()) |pl| try pl.send(frame[0 .. 40 + payload.len], until);
        } else {
            for (s.peerLinks()) |pl| {
                try pl.send(&raw, until);
                try pl.send(payload, until);
            }
        }
        return h;
    }

    pub fn ack(s: *Session, sent: wire.Header) !void {
        errdefer s.poison();
        const until = wire.deadline(30_000);
        for (s.peerLinks()) |pl| {
            const h = try pl.receiveHeader(until);
            if (h.kind != .ack or h.sequence != sent.sequence or h.object != sent.object or h.bytes != 0 or h.arg != 0) return error.BadRankFrame;
            if (h.flags == 1) return error.OutOfDeviceMemory;
            if (h.flags != 0) return error.RemoteRank;
        }
    }

    pub fn create(s: *Session, cap: usize) !prompt.Seq {
        return s.createFrom(cap, .none);
    }

    pub fn createFrom(s: *Session, cap: usize, from: @import("cuda_kv_lanes.zig").From) !prompt.Seq {
        const pooled = from == .pool;
        var q = if (pooled) try (s.kv orelse return error.UnsupportedRankOperation).pool.?.open(cap) else try s.engine.newSeq(cap);
        errdefer {
            if (pooled) {
                _ = s.kv.?.close(.pool, &q);
            } else q.deinit(s.gpa);
        }
        const id = s.next_object;
        s.next_object = std.math.add(u64, id, 1) catch return error.BadRankFrame;
        const h = try s.command(.{ .kind = .create, .object = id, .arg = cap, .flags = @intFromBool(pooled) }, &.{});
        try s.ack(h);
        q.rank_id = id;
        return q;
    }

    fn releaseSeq(s: *Session, q: *prompt.Seq) void {
        if (s.kv) |kv| {
            if (kv.pool) |pool| {
                if (pool.close(q)) return;
            }
        }
        q.deinit(s.gpa);
    }

    pub fn drop(s: *Session, q: *prompt.Seq) void {
        s.engine.round_graph.clear();
        if (!s.stopped) {
            const h = s.command(.{ .kind = .drop_seq, .object = q.rank_id }, &.{}) catch {
                s.poison();
                s.releaseSeq(q);
                return;
            };
            s.ack(h) catch s.poison();
        }
        s.releaseSeq(q);
    }

    pub const setMedia = @import("cuda_rank_media.zig").send;

    pub fn forward(s: *Session, comptime Tri: type, tri: Tri, q: *prompt.Seq, ids: []const u32, hooks: prompt.batch.Hooks) !void {
        if (ids.len == 0 or ids.len > wire.max_payload / 4 or q.fed + ids.len > q.cap or hooks.keep != null or hooks.logits == .all) return error.UnsupportedRankOperation;
        try tokenIds(ids);
        const fwd_flags: u32 = @backingInt(hooks.logits) |
            (@as(u32, @intFromBool(hooks.prompt)) << 2) |
            (@as(u32, @intFromBool(hooks.streams != 0 or hooks.keep_tail)) << 3);
        const h = try s.command(.{ .kind = .forward, .object = q.rank_id, .bytes = @intCast(ids.len * 4), .flags = fwd_flags }, std.mem.sliceAsBytes(ids));
        errdefer s.poison();
        try s.engine.forward(Tri, tri, q, ids, hooks);
        try s.ack(h);
    }

    pub fn round(s: *Session, comptime Tri: type, tri: Tri, seqs: []const *prompt.Seq, ids: []const u32, out: u64) !void {
        if (seqs.len == 0 or seqs.len != ids.len or seqs.len > 32) return error.UnsupportedRankOperation;
        try tokenIds(ids);
        var raw: [32 * 12]u8 = undefined;
        for (seqs, ids, 0..) |q, token, i| {
            if (q.rank_id == 0 or q.fed >= q.cap) return error.UnexpectedTensor;
            for (seqs[0..i]) |prior| if (prior.rank_id == q.rank_id) return error.DuplicateRankSequence;
            std.mem.writeInt(u64, raw[i * 12 ..][0..8], q.rank_id, .little);
            std.mem.writeInt(u32, raw[i * 12 + 8 ..][0..4], token, .little);
        }
        const bytes = raw[0 .. seqs.len * 12];
        const h = try s.command(.{ .kind = .round, .bytes = @intCast(bytes.len) }, bytes);
        errdefer s.poison();
        try s.engine.round(Tri, tri, seqs, ids, out);
        try s.ack(h);
    }

    /// Both ranks keep their own recurrent window; only the leader consumes draft scores and hidden rows.
    pub fn verify(s: *Session, comptime Tri: type, tri: Tri, q: *prompt.Seq, d: *mtp.Draft, ids: []const u32) !void {
        if (!s.drafting or ids.len == 0 or ids.len > mtp.max_rows or q.fed + ids.len > q.cap) return error.UnsupportedRankOperation;
        try tokenIds(ids);
        const h = try s.command(.{ .kind = .verify, .object = q.rank_id, .bytes = @intCast(ids.len * 4) }, std.mem.sliceAsBytes(ids));
        errdefer s.poison();
        const ops: mtp.Ops(Tri) = .{ .e = s.engine, .tri = tri, .h = undefined };
        try ops.verify(q, d, ids);
        try s.ack(h);
    }

    pub const verifyMany = verify_rows.send;
    pub const verifyManyMode = verify_rows.sendMode;
    pub const verifyManyReduce = verify_rows.sendReduce;
    pub const verifyManyReduceBegin = verify_rows.sendReduceBegin;
    pub const verifyManyReduceFinish = verify_rows.sendReduceFinish;

    pub fn keep(s: *Session, comptime Tri: type, tri: Tri, q: *prompt.Seq, d: *mtp.Draft, count: usize) !void {
        if (!s.drafting or count == 0 or count > d.rows) return error.CannotRewind;
        const h = try s.command(.{ .kind = .keep, .object = q.rank_id, .arg = count }, &.{});
        errdefer s.poison();
        const ops: mtp.Ops(Tri) = .{ .e = s.engine, .tri = tri, .h = undefined };
        try ops.rollback(q, d, count);
        try s.ack(h);
    }

    /// Starts batch rollback on followers and runs Rank 0 rollback; returns the frame header to ack after local work.
    pub fn keepManyBegin(s: *Session, comptime Tri: type, tri: Tri, seqs: []const *prompt.Seq, ds: []const *mtp.Draft, counts: []const usize) !?wire.Header {
        if (!s.drafting or seqs.len == 0 or seqs.len != ds.len or seqs.len != counts.len or seqs.len > 32) return error.CannotRewind;
        var raw: [32 * 12]u8 = undefined;
        var active_n: usize = 0;
        var active_idx: [32]usize = undefined;
        for (seqs, ds, counts, 0..) |q, d, c, i| {
            if (c == 0 or c > d.rows) return error.CannotRewind;
            if (c == d.rows and !d.open) continue;
            // Whole-accept on logged no-store windows needs zero GPU work; followers settle automatically on next verify/save!
            if (c == d.rows and d.open_logged_nostore) {
                d.settle(q);
                continue;
            }
            if (q.rank_id == 0) return error.UnknownRankSequence;
            std.mem.writeInt(u64, raw[active_n * 12 ..][0..8], q.rank_id, .little);
            std.mem.writeInt(u32, raw[active_n * 12 + 8 ..][0..4], @intCast(c), .little);
            active_idx[active_n] = i;
            active_n += 1;
        }
        if (active_n == 0) return null;
        const bytes = raw[0 .. active_n * 12];
        const h = try s.command(.{ .kind = .keep_many, .arg = active_n, .bytes = @intCast(bytes.len) }, bytes);
        errdefer s.poison();
        const ops: mtp.Ops(Tri) = .{ .e = s.engine, .tri = tri, .h = undefined };
        for (active_idx[0..active_n]) |i| try ops.rollback(seqs[i], ds[i], counts[i]);
        return h;
    }

    pub fn keepManyFinish(s: *Session, h: wire.Header) !void {
        errdefer s.poison();
        try s.ack(h);
    }

    /// Batch rollback for up to 32 streams in a single control frame + ack (avoids L sequential TCP roundtrips).
    pub fn keepMany(s: *Session, comptime Tri: type, tri: Tri, seqs: []const *prompt.Seq, ds: []const *mtp.Draft, counts: []const usize) !void {
        if (try s.keepManyBegin(Tri, tri, seqs, ds, counts)) |h| try s.keepManyFinish(h);
    }

    fn window(s: *Session, q: *prompt.Seq) !*mtp.Draft {
        const item = try s.windows.getOrPut(s.gpa, q.rank_id);
        if (!item.found_existing) {
            errdefer _ = s.windows.remove(q.rank_id);
            item.value_ptr.* = try verify_rows.makeWindow(s, q);
        }
        return item.value_ptr;
    }

    /// The leader's copy, the head's rows in it with `d`; the peer has no head, and first flushes its pending rows.
    pub fn save(s: *Session, q: *prompt.Seq, d: ?*mtp.Draft) !*snaps.Snap {
        const kept = try snaps.save(s.gpa, s.engine.driver, s.engine.stream.*, q, d);
        errdefer snaps.drop(s.gpa, s.engine.stream.*, kept);
        kept.rank_id = s.next_object;
        s.next_object = std.math.add(u64, s.next_object, 1) catch return error.BadRankFrame;
        const h = try s.command(.{ .kind = .save, .object = q.rank_id, .arg = kept.rank_id }, &.{});
        try s.ack(h);
        return kept;
    }

    /// Refused before the peer moves when this state can't serve `q`; the peer's own window starts over with it.
    pub fn restore(s: *Session, q: *prompt.Seq, d: ?*mtp.Draft, kept: *const snaps.Snap) !void {
        if (kept.at > q.cap) return error.SequenceTooShort;
        if (d) |w| if (!kept.head or kept.at > w.cap) return error.NoHeadState;
        const h = try s.command(.{ .kind = .restore, .object = q.rank_id, .arg = kept.rank_id }, &.{});
        errdefer s.poison();
        try snaps.restore(s.engine.stream.*, q, d, kept);
        try s.ack(h);
    }

    pub fn dropSaved(s: *Session, kept: *snaps.Snap) void {
        if (!s.stopped) {
            const h = s.command(.{ .kind = .drop_snap, .object = kept.rank_id }, &.{}) catch {
                s.poison();
                snaps.drop(s.gpa, s.engine.stream.*, kept);
                return;
            };
            s.ack(h) catch s.poison();
        }
        snaps.drop(s.gpa, s.engine.stream.*, kept);
    }

    pub fn follow(s: *Session, comptime Tri: type, tri: Tri, logits: u64) !void {
        if (s.rank == 0 or s.rank >= s.world) return error.BadRank;
        errdefer s.poison();
        const payload = try s.gpa.alloc(u8, wire.max_payload);
        defer s.gpa.free(payload);
        while (true) {
            const h = try s.link.receiveHeader(null);
            if (h.sequence != s.next) return error.BadRankFrame;
            s.next = std.math.add(u64, s.next, 1) catch return error.BadRankFrame;
            try s.link.receive(payload[0..h.bytes], wire.deadline(30_000));
            const stop = s.apply(Tri, tri, logits, h, payload[0..h.bytes]) catch |err| {
                s.link.sendHeader(.{ .kind = .ack, .sequence = h.sequence, .object = h.object, .flags = 2 }, wire.deadline(30_000)) catch {};
                return err;
            };
            try s.link.sendHeader(.{ .kind = .ack, .sequence = h.sequence, .object = h.object }, wire.deadline(30_000));
            if (stop) {
                s.stopped = true;
                s.available.store(false, .release);
                return;
            }
        }
    }

    fn apply(s: *Session, comptime Tri: type, tri: Tri, logits: u64, h: wire.Header, payload: []const u8) !bool {
        try shape(h);
        switch (h.kind) {
            .create => {
                if (s.seqs.contains(h.object)) return error.BadRankFrame;
                const pooled = h.flags == 1;
                const q = try s.gpa.create(prompt.Seq);
                errdefer s.gpa.destroy(q);
                q.* = if (pooled) try (s.kv orelse return error.UnsupportedRankOperation).pool.?.open(@intCast(h.arg)) else try s.engine.newSeq(@intCast(h.arg));
                errdefer s.releaseSeq(q);
                q.rank_id = h.object;
                try s.seqs.put(s.gpa, h.object, q);
            },
            .media => {
                const q = s.seqs.get(h.object) orelse return error.UnknownRankSequence;
                try @import("cuda_rank_media.zig").receive(s, q, h, payload);
            },
            .forward => {
                const q = s.seqs.get(h.object) orelse return error.UnknownRankSequence;
                const ids = try s.gpa.alloc(u32, payload.len / 4);
                defer s.gpa.free(ids);
                for (ids, 0..) |*v, i| v.* = std.mem.readInt(u32, payload[i * 4 ..][0..4], .little);
                try tokenIds(ids);
                try s.engine.forward(Tri, tri, q, ids, .{
                    .logits = @fromBackingInt(@intCast(h.flags & 3)),
                    .prompt = (h.flags & 4) != 0,
                    .keep_tail = (h.flags & 8) != 0,
                });
            },
            .round => {
                var seqs: [32]*prompt.Seq = undefined;
                var ids: [32]u32 = undefined;
                const n = payload.len / 12;
                try roundPayload(payload);
                for (0..n) |i| {
                    seqs[i] = s.seqs.get(std.mem.readInt(u64, payload[i * 12 ..][0..8], .little)) orelse return error.UnknownRankSequence;
                    ids[i] = std.mem.readInt(u32, payload[i * 12 + 8 ..][0..4], .little);
                    if (seqs[i].fed >= seqs[i].cap) return error.UnexpectedTensor;
                }
                try s.engine.round(Tri, tri, seqs[0..n], ids[0..n], logits);
            },
            .verify => {
                if (!s.drafting) return error.UnsupportedRankOperation;
                const q = s.seqs.get(h.object) orelse return error.UnknownRankSequence;
                var ids: [mtp.max_rows]u32 = undefined;
                const n = payload.len / 4;
                for (ids[0..n], 0..) |*id, i| id.* = std.mem.readInt(u32, payload[i * 4 ..][0..4], .little);
                try tokenIds(ids[0..n]);
                const ops: mtp.Ops(Tri) = .{ .e = s.engine, .tri = tri, .h = undefined };
                try ops.verify(q, try s.window(q), ids[0..n]);
            },
            .verify_many => try verify_rows.receive(s, Tri, tri, h, payload, logits),
            .keep => {
                if (!s.drafting) return error.UnsupportedRankOperation;
                const q = s.seqs.get(h.object) orelse return error.UnknownRankSequence;
                const d = s.windows.getPtr(h.object) orelse return error.CannotRewind;
                const ops: mtp.Ops(Tri) = .{ .e = s.engine, .tri = tri, .h = undefined };
                try ops.rollback(q, d, @intCast(h.arg));
            },
            .keep_many => {
                if (!s.drafting) return error.UnsupportedRankOperation;
                const count: usize = @intCast(h.arg);
                const ops: mtp.Ops(Tri) = .{ .e = s.engine, .tri = tri, .h = undefined };
                for (0..count) |i| {
                    const id = std.mem.readInt(u64, payload[i * 12 ..][0..8], .little);
                    const kc = std.mem.readInt(u32, payload[i * 12 + 8 ..][0..4], .little);
                    const q = s.seqs.get(id) orelse return error.UnknownRankSequence;
                    const d = s.windows.getPtr(id) orelse return error.CannotRewind;
                    try ops.rollback(q, d, kc);
                }
            },
            .drop_seq => {
                s.engine.round_graph.clear();
                if (s.windows.fetchRemove(h.object)) |entry| {
                    var d = entry.value;
                    d.deinit();
                }
                const entry = s.seqs.fetchRemove(h.object) orelse return error.UnknownRankSequence;
                s.releaseSeq(entry.value);
                s.gpa.destroy(entry.value);
            },
            .save => {
                if (s.saved.contains(h.arg)) return error.BadRankFrame;
                const q = s.seqs.get(h.object) orelse return error.UnknownRankSequence;
                if (s.windows.getPtr(h.object)) |w| {
                    if (w.open and w.open_logged_nostore) w.settle(q);
                    const ops: mtp.Ops(Tri) = .{ .e = s.engine, .tri = tri, .h = undefined };
                    try ops.flushLate(q, w); // the state holds them as the leader's does
                }
                const kept = try snaps.save(s.gpa, s.engine.driver, s.engine.stream.*, q, null);
                errdefer snaps.drop(s.gpa, s.engine.stream.*, kept);
                try s.saved.put(s.gpa, h.arg, kept);
            },
            .restore => {
                const q = s.seqs.get(h.object) orelse return error.UnknownRankSequence;
                const kept = s.saved.get(h.arg) orelse return error.UnknownRankSnapshot;
                try snaps.restore(s.engine.stream.*, q, null, kept);
                if (s.windows.getPtr(h.object)) |w| w.reset(); // its pending rows were the old state's
            },
            .drop_snap => {
                const entry = s.saved.fetchRemove(h.object) orelse return error.UnknownRankSnapshot;
                snaps.drop(s.gpa, s.engine.stream.*, entry.value);
            },
            .stop => return true,
            else => return error.BadRankFrame,
        }
        return false;
    }
};

fn tokenIds(ids: []const u32) !void {
    for (ids) |id| if (id >= wt.vocab) return error.InvalidToken;
}

fn roundPayload(payload: []const u8) !void {
    if (payload.len == 0 or payload.len % 12 != 0 or payload.len / 12 > 32) return error.BadRankFrame;
    var seen: [32]u64 = undefined;
    for (0..payload.len / 12) |i| {
        const id = std.mem.readInt(u64, payload[i * 12 ..][0..8], .little);
        const token = std.mem.readInt(u32, payload[i * 12 + 8 ..][0..4], .little);
        if (id == 0) return error.BadRankFrame;
        for (seen[0..i]) |prior| if (prior == id) return error.DuplicateRankSequence;
        try tokenIds(&.{token});
        seen[i] = id;
    }
}

fn sameIdentity(a: Identity, b: Identity) bool {
    return std.mem.eql(u8, std.mem.asBytes(&a), std.mem.asBytes(&b));
}

/// Refuse malformed operations before looking up an owner or touching the GPU.
pub fn shape(h: wire.Header) !void {
    switch (h.kind) {
        .create => if (h.object == 0 or h.arg == 0 or h.arg > prompt.max_tokens or h.bytes != 0 or h.flags > 1) return error.BadRankFrame,
        .media => if (h.object == 0 or h.arg == 0 or h.arg > prompt.max_tokens or h.flags != 0 or h.bytes == 0 or h.bytes % 12 != 0 or h.bytes / 12 > 64) return error.BadRankFrame,
        .forward => if (h.object == 0 or h.arg != 0 or h.bytes == 0 or h.bytes % 4 != 0 or (h.flags & ~@as(u32, 0x0f)) != 0 or ((h.flags & 3) != @backingInt(prompt.batch.Logits.last) and (h.flags & 3) != @backingInt(prompt.batch.Logits.none))) return error.BadRankFrame,
        .verify => if (h.object == 0 or h.arg != 0 or h.flags != 0 or h.bytes == 0 or h.bytes % 4 != 0 or h.bytes / 4 > mtp.max_rows) return error.BadRankFrame,
        .keep => if (h.object == 0 or h.arg == 0 or h.arg > mtp.max_rows or h.bytes != 0 or h.flags != 0) return error.BadRankFrame,
        .keep_many => if (h.object != 0 or h.flags != 0 or h.arg == 0 or h.arg > 32 or h.bytes != 12 * h.arg) return error.BadRankFrame,
        .verify_many => if (h.object != 0 or h.flags > 65 or h.arg == 0 or h.arg > verify_rows.max_windows or h.bytes < 16 * h.arg or h.bytes > verify_rows.max_bytes) return error.BadRankFrame,
        .round => if (h.object != 0 or h.arg != 0 or h.flags != 0 or h.bytes == 0 or h.bytes % 12 != 0 or h.bytes / 12 > 32) return error.BadRankFrame,
        .save, .restore => if (h.object == 0 or h.arg == 0 or h.bytes != 0 or h.flags != 0) return error.BadRankFrame,
        .drop_seq, .drop_snap => if (h.object == 0 or h.arg != 0 or h.bytes != 0 or h.flags != 0) return error.BadRankFrame,
        .stop => if (h.object != 0 or h.arg != 0 or h.bytes != 0 or h.flags != 0) return error.BadRankFrame,
        else => return error.BadRankFrame,
    }
}

test "rank identity binds checkpoint, config, index, program and execution settings" {
    const base: Identity = .{ .config = @splat(1), .index = @splat(2), .program = @splat(3), .checkpoint = @splat(4), .context = 4096, .chunk = 64 };
    try std.testing.expect(sameIdentity(base, base));
    inline for (.{ "config", "index", "program", "checkpoint" }) |name| {
        var other = base;
        @field(other, name)[0] ^= 1;
        try std.testing.expect(!sameIdentity(base, other));
    }
    var other = base;
    other.context += 1;
    try std.testing.expect(!sameIdentity(base, other));
    other = base;
    other.chunk += 1;
    try std.testing.expect(!sameIdentity(base, other));
    other = base;
    other.decode_graph = 1;
    try std.testing.expect(!sameIdentity(base, other));
    other = base;
    other.mtp = 1;
    try std.testing.expect(!sameIdentity(base, other));
    other = base;
    other.head_sharded = 1;
    try std.testing.expect(!sameIdentity(base, other));
}

test "rank operations refuse invalid geometry and unsupported hooks before execution" {
    try shape(.{ .kind = .create, .object = 1, .arg = 4096 });
    try shape(.{ .kind = .forward, .object = 1, .bytes = 4 });
    try shape(.{ .kind = .round, .bytes = 24 });
    try shape(.{ .kind = .verify, .object = 1, .bytes = mtp.max_rows * 4 });
    try shape(.{ .kind = .keep, .object = 1, .arg = mtp.max_rows });
    try shape(.{ .kind = .verify_many, .arg = 2, .bytes = 32 });
    try shape(.{ .kind = .verify_many, .arg = verify_rows.max_windows, .bytes = verify_rows.max_bytes });
    for ([_]wire.Header{
        .{ .kind = .verify_many, .bytes = 16 },
        .{ .kind = .verify_many, .arg = verify_rows.max_windows + 1, .bytes = verify_rows.max_bytes },
        .{ .kind = .verify_many, .arg = 2, .bytes = 31 },
        .{ .kind = .verify_many, .arg = 1, .bytes = verify_rows.max_bytes + 4 },
        .{ .kind = .verify_many, .object = 1, .arg = 1, .bytes = 16 },
        .{ .kind = .verify_many, .arg = 1, .bytes = 16, .flags = 66 },
        .{ .kind = .verify, .object = 1, .bytes = (mtp.max_rows + 1) * 4 },
        .{ .kind = .verify, .object = 1, .bytes = 3 },
        .{ .kind = .verify, .bytes = 4 },
        .{ .kind = .verify, .object = 1, .bytes = 4, .flags = 1 },
        .{ .kind = .keep, .object = 1 },
        .{ .kind = .keep, .object = 1, .arg = mtp.max_rows + 1 },
        .{ .kind = .keep, .object = 1, .arg = 1, .bytes = 4 },
    }) |bad| try std.testing.expectError(error.BadRankFrame, shape(bad));
    for ([_]wire.Header{
        .{ .kind = .hello },                             .{ .kind = .create, .arg = 4096 },                          .{ .kind = .create, .object = 1, .arg = prompt.max_tokens + 1 },
        .{ .kind = .forward, .object = 1, .bytes = 3 },  .{ .kind = .forward, .object = 1, .bytes = 4, .flags = 1 }, .{ .kind = .round, .bytes = 33 * 12 },
        .{ .kind = .round, .bytes = 13 },                .{ .kind = .stop, .object = 1 },                            .{ .kind = .save, .object = 1 },
        .{ .kind = .drop_seq, .object = 1, .bytes = 4 },
    }) |h| try std.testing.expectError(error.BadRankFrame, shape(h));
}

test "round payload rejects duplicate owners and out-of-vocabulary tokens before GPU execution" {
    var bytes: [24]u8 = @splat(0);
    std.mem.writeInt(u64, bytes[0..8], 9, .little);
    std.mem.writeInt(u64, bytes[12..20], 10, .little);
    try roundPayload(&bytes);
    std.mem.writeInt(u64, bytes[12..20], 9, .little);
    try std.testing.expectError(error.DuplicateRankSequence, roundPayload(&bytes));
    std.mem.writeInt(u64, bytes[12..20], 10, .little);
    std.mem.writeInt(u32, bytes[20..24], wt.vocab, .little);
    try std.testing.expectError(error.InvalidToken, roundPayload(&bytes));
    try std.testing.expectError(error.InvalidToken, tokenIds(&.{ 0, wt.vocab }));
    try std.testing.expectError(error.BadRankFrame, roundPayload(bytes[0..13]));
}

test "tensor ranks agree on image admission limits" {
    const base: Identity = .{ .config = @splat(1), .index = @splat(2), .program = @splat(3), .checkpoint = @splat(4), .context = 4096, .chunk = 64 };
    inline for (.{ "image_tokens", "max_images" }) |name| {
        var changed = base;
        @field(changed, name) = 1;
        try std.testing.expect(!sameIdentity(base, changed));
    }
    try shape(.{ .kind = .media, .object = 1, .arg = 4096, .bytes = 12 });
    try std.testing.expectError(error.BadRankFrame, shape(.{ .kind = .media, .object = 1, .arg = 4096, .bytes = 65 * 12 }));
    _ = @import("cuda_rank_media.zig");
}

test "rank identity: the cached full digest by default, a given digest when set, and the wait each allows" {
    const t = std.testing;
    const env = @import("sys").env;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const header = "{\"w\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]}}";
    var shard: [8 + header.len + 4]u8 = undefined;
    std.mem.writeInt(u64, shard[0..8], header.len, .little);
    @memcpy(shard[8..][0..header.len], header);
    @memcpy(shard[8 + header.len ..], "abcd");
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = &shard });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"hidden_size\":8}" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"w\":\"model.safetensors\"}}" });
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    _ = env.unsetenv("TENSORFOLD_CHECKPOINT_SHA256");
    try t.expectEqual(@as(u64, 30 * 60_000), linkWait());
    const computed = try identity(t.allocator, t.io, dir, 4096, 64);
    try t.expectEqual(try @import("core").checkpoint_identity.fullIdentity(t.allocator, t.io, dir), computed.checkpoint);
    _ = env.setenv("TENSORFOLD_CHECKPOINT_SHA256", "abababababababababababababababababababababababababababababababab", 1);
    defer _ = env.unsetenv("TENSORFOLD_CHECKPOINT_SHA256");
    try t.expectEqual(@as(u64, 60_000), linkWait());
    try t.expectEqual(@as([32]u8, @splat(0xab)), (try identity(t.allocator, t.io, dir, 4096, 64)).checkpoint);
    _ = env.setenv("TENSORFOLD_CHECKPOINT_SHA256", "ab", 1);
    try t.expectError(error.NoCheckpointIdentity, identity(t.allocator, t.io, dir, 4096, 64));
}

test {
    if (@import("builtin").os.tag != .windows) _ = @import("cuda_rank_start_test.zig"); // over a Unix socket pair
}

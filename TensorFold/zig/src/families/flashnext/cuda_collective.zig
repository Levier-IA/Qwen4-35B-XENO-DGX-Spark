//! Multi-rank NCCL owner (TP2 / TP4). Nonblocking initialization and collectives observe control peers and a deadline.
const std = @import("std");
const cuda = @import("cuda");
const wire = @import("cuda_rank_wire.zig");
const nccl = cuda.nccl;

const Advanced = struct {
    ncclCommInitRankConfig: *const fn (*nccl.Comm, c_int, nccl.UniqueId, c_int, *nccl.Config) callconv(.c) nccl.Result,
    ncclCommAbort: *const fn (nccl.Comm) callconv(.c) nccl.Result,
    ncclCommGetAsyncError: *const fn (nccl.Comm, *nccl.Result) callconv(.c) nccl.Result,
    ncclReduceScatter: @FieldType(nccl.Api, "ncclAllReduce"),
};

const RegApi = struct {
    ncclCommRegister: ?*const fn (nccl.Comm, u64, usize, *?*anyopaque) callconv(.c) nccl.Result = null,
    ncclCommDeregister: ?*const fn (nccl.Comm, ?*anyopaque) callconv(.c) nccl.Result = null,
};

const IpcMemHandle = extern struct { reserved: [64]u8 = @splat(0) };

const IpcInfo = extern struct {
    dev: c_int = -1,
    ok: u32 = 0,
    handle: IpcMemHandle = .{},
};

const IpcApi = struct {
    cuDeviceCanAccessPeer: *const fn (*c_int, cuda.abi.Device, cuda.abi.Device) callconv(.c) cuda.abi.Result,
    cuIpcGetMemHandle: *const fn (*IpcMemHandle, cuda.abi.DevicePtr) callconv(.c) cuda.abi.Result,
    cuIpcOpenMemHandle: *const fn (*cuda.abi.DevicePtr, IpcMemHandle, c_uint) callconv(.c) cuda.abi.Result,
    cuIpcCloseMemHandle: *const fn (cuda.abi.DevicePtr) callconv(.c) cuda.abi.Result,
};

pub const IpcState = struct {
    pub const ctas: u32 = 16;
    pub const threads: u32 = 128;
    pub const max_elems: usize = 64 * 2048;
    pub const r0_rank_bytes: usize = max_elems * 2;
    pub const slot_bytes: usize = 4 * r0_rank_bytes;
    pub const flags_off: usize = 2 * slot_bytes;
    pub const hc_max_rows: usize = 128;
    pub const hc_off: usize = flags_off + 2 * ctas * 32 * 4;
    pub const hc_rank_bytes: usize = hc_max_rows * 2048 * 2;
    pub const hc_raw_slot_bytes: usize = 4 * hc_rank_bytes;
    pub const hc_red_bytes: usize = hc_rank_bytes;
    pub const hc_slot_bytes: usize = hc_raw_slot_bytes + hc_red_bytes;
    pub const hc_flags_off: usize = hc_off + 2 * hc_slot_bytes;
    pub const hc_flags2_off: usize = hc_flags_off + 2 * hc_max_rows * 32 * 4;
    pub const ts_ctas: u32 = 188;
    pub const ts_threads: u32 = 512;
    pub const ts_chunk_elems: usize = 4352 * 2048;
    pub const ts_cta_vecs: usize = 6016;
    pub const ts_raw_bytes: usize = @as(usize, ts_ctas) * ts_cta_vecs * 16;
    pub const ts_red_bytes: usize = ts_raw_bytes;
    pub const ts_slot_bytes: usize = ts_raw_bytes + ts_red_bytes;
    pub const ts_off: usize = hc_flags2_off + 2 * hc_max_rows * 32 * 4;
    pub const ts_flags1_off: usize = ts_off + 2 * ts_slot_bytes;
    pub const ts_flags2_off: usize = ts_flags1_off + 2 * ts_ctas * 32 * 4;
    pub const sh_max_u32: usize = 16384;
    pub const sh_max_rows: usize = 128;
    pub const sh_rank_bytes: usize = sh_max_u32 * 4;
    pub const sh_slot_bytes: usize = 4 * sh_rank_bytes;
    pub const sh_off: usize = ts_flags2_off + 2 * ts_ctas * 32 * 4;
    pub const sh_flags_off: usize = sh_off + 2 * sh_slot_bytes;
    pub const buf_bytes: usize = sh_flags_off + 2 * sh_max_rows * 32 * 4;
    pub const dev_seq_words: usize = 16 + 4 * hc_max_rows + ts_ctas + sh_max_rows;

    pub fn tsActiveCtas(count: usize) u32 {
        const nvec = count >> 3;
        return @intCast(@min(@as(usize, ts_ctas), @max(@as(usize, 1), (nvec + 1023) / 1024)));
    }

    d: *const cuda.Driver,
    api: IpcApi,
    peers: [4]u64 = @splat(0),
    dev_seq: u64 = 0,
    host_abort: ?*volatile u32 = null,
    host_abort_dev: u64 = 0,
    push: bool = true,
    pdl: bool = false,
    sms: u32 = 48,
    ar_bf16: cuda.Function,
    ar_f32_to_bf16: cuda.Function,
    ar_shared_to_bf16: cuda.Function,
    ar_hc_wbn_bf16: ?cuda.Function = null,
    ar_hc_wbn_f32: ?cuda.Function = null,
    ar_hc_wbn_shared: ?cuda.Function = null,
    ar_hc_wb_shared: ?cuda.Function = null,
    ar_hc_wb_f32: ?cuda.Function = null,
    ar2_bf16: ?cuda.Function = null,
    ar2_f32_to_bf16: ?cuda.Function = null,
    ar2_hc_wb_bf16: ?cuda.Function = null,
    ar2_hc_wb_f32: ?cuda.Function = null,
    gather_u32: ?cuda.Function = null,
    gather_bf16_r0: ?cuda.Function = null,
    shard_argmax_ipc: ?cuda.Function = null,
    shard_topk_ipc: ?cuda.Function = null,

    pub fn signalAbort(self: *IpcState) void {
        if (self.host_abort) |p| p.* = 1;
    }

    pub fn deinit(self: *IpcState, world: usize, rank: usize) void {
        self.signalAbort();
        for (0..world) |r| {
            if (self.peers[r] == 0) continue;
            if (r == rank) {
                _ = self.d.api.cuMemFree_v2(self.peers[r]);
            } else {
                _ = self.api.cuIpcCloseMemHandle(self.peers[r]);
            }
            self.peers[r] = 0;
        }
        if (self.dev_seq != 0) {
            _ = self.d.api.cuMemFree_v2(self.dev_seq);
            self.dev_seq = 0;
        }
        if (self.host_abort) |p| {
            _ = self.d.api.cuMemFreeHost(@ptrCast(@volatileCast(p)));
            self.host_abort = null;
            self.host_abort_dev = 0;
        }
    }
};

pub const Collective = struct {
    lib: nccl.Library,
    api: Advanced,
    reg_api: RegApi = .{},
    reg_handles: [8]?*anyopaque = @splat(null),
    reg_count: usize = 0,
    ipc: ?IpcState = null,
    comm: nccl.Comm = null,
    link: wire.Link,
    peers: wire.Group = .{},
    timeout_ms: u64,
    world: usize = 2,
    rank: usize = 0,
    failed: bool = false,
    used_nccl: bool = false,
    round_graph: ?*@import("cuda_round_graph.zig").Cache = null,

    /// Two-rank convenience wrapper around `initWorld`.
    pub fn init(link: wire.Link, rank: usize, timeout_ms: u64) !Collective {
        return initWorld(wire.Group.fromLink(link), 2, rank, timeout_ms);
    }

    /// `group` has completed the source/settings handshake; it stays owned by the caller.
    pub fn initWorld(group: wire.Group, world: usize, rank: usize, timeout_ms: u64) !Collective {
        if (world < 2 or world > wire.max_world or rank >= world or timeout_ms == 0 or group.count == 0) return error.BadRank;
        var c: Collective = .{
            .lib = try nccl.Library.open(),
            .api = undefined,
            .link = group.peers[0],
            .peers = group,
            .timeout_ms = timeout_ms,
            .world = world,
            .rank = rank,
        };
        errdefer c.lib.close();
        try c.lib.requireSupportedVersion();
        const info = @typeInfo(Advanced).@"struct";
        inline for (info.field_names, info.field_types) |name, T| @field(c.api, name) = c.lib.lib.lookup(T, name) orelse return error.MissingSymbol;
        c.reg_api.ncclCommRegister = c.lib.lib.lookup(*const fn (nccl.Comm, u64, usize, *?*anyopaque) callconv(.c) nccl.Result, "ncclCommRegister");
        c.reg_api.ncclCommDeregister = c.lib.lib.lookup(*const fn (nccl.Comm, ?*anyopaque) callconv(.c) nccl.Result, "ncclCommDeregister");
        var diag = cuda.p2p_report.begin(rank, world);
        defer diag.end();
        var id: nccl.UniqueId = undefined;
        const until = wire.deadline(timeout_ms);
        if (rank == 0) {
            try c.lib.check(c.lib.api.ncclGetUniqueId(&id), "ncclGetUniqueId");
            try group.sendAll(std.mem.asBytes(&id), until);
        } else try group.peers[0].receive(std.mem.asBytes(&id), until);
        var config: nccl.Config = .{};
        errdefer c.abort();
        try c.submitted(c.api.ncclCommInitRankConfig(&c.comm, @intCast(world), id, @intCast(rank), &config));
        try c.wait(null, until);
        cuda.p2p_report.afterInit(&diag, .{ .lib = &c.lib, .comm = c.comm }); // no driver here: no probe
        return c;
    }

    fn checkPeers(c: *const Collective) !void {
        if (c.peers.count != 0) try c.peers.checkPeers() else try c.link.checkPeer();
    }

    /// Best-effort NCCL 2.27+/2.30+ user-buffer registration for persistent collective scratch buffers.
    pub fn registerBuffer(c: *Collective, ptr: u64, bytes: usize) void {
        if (c.failed or c.comm == null or ptr == 0 or bytes == 0 or c.reg_count >= c.reg_handles.len) return;
        const reg_fn = c.reg_api.ncclCommRegister orelse return;
        var h: ?*anyopaque = null;
        if (reg_fn(c.comm, ptr, bytes, &h) == 0 and h != null) {
            c.reg_handles[c.reg_count] = h;
            c.reg_count += 1;
        }
    }

    pub fn deregisterBuffers(c: *Collective) void {
        if (c.comm) |comm| {
            if (c.reg_api.ncclCommDeregister) |dereg| {
                const n = if (c.reg_count <= c.reg_handles.len) c.reg_count else 0;
                for (c.reg_handles[0..n]) |h| {
                    if (h != null) _ = dereg(comm, h);
                }
            }
        }
        c.reg_handles = @splat(null);
        c.reg_count = 0;
    }

    /// Best-effort 2-rank / 4-rank CUDA IPC P2P one-shot BF16 AllReduce setup (auto-fallback to NCCL if unavailable).
    pub fn initIpc(c: *Collective, d: *cuda.Driver, mod: cuda.Module) void {
        if (c.failed or c.ipc != null or (c.world != 2 and c.world != 4) or c.peers.count == 0) return;
        const enabled = @import("sys").environment.read(bool, "TF_FLASHNEXT_IPC_AR", true) catch true;
        if (!enabled) return;

        var local_ok: bool = true;
        const ipc_api: ?IpcApi = blk: {
            const can_peer = d.lib.lookup(@FieldType(IpcApi, "cuDeviceCanAccessPeer"), "cuDeviceCanAccessPeer") orelse break :blk null;
            const get_h = d.lib.lookup(@FieldType(IpcApi, "cuIpcGetMemHandle"), "cuIpcGetMemHandle") orelse break :blk null;
            const open_h = d.lib.lookup(@FieldType(IpcApi, "cuIpcOpenMemHandle"), "cuIpcOpenMemHandle") orelse break :blk null;
            const close_h = d.lib.lookup(@FieldType(IpcApi, "cuIpcCloseMemHandle"), "cuIpcCloseMemHandle") orelse break :blk null;
            break :blk .{ .cuDeviceCanAccessPeer = can_peer, .cuIpcGetMemHandle = get_h, .cuIpcOpenMemHandle = open_h, .cuIpcCloseMemHandle = close_h };
        };
        if (ipc_api == null) local_ok = false;

        const fn_bf16 = mod.function("fn_ipc_ar_bf16") catch null;
        const fn_f32 = mod.function("fn_ipc_ar_f32_to_bf16") catch null;
        const fn_sh = mod.function("fn_ipc_ar_shared_to_bf16") catch null;
        const fn_hc_bf16 = mod.function("fn_ipc_ar_hc_wbn_bf16") catch null;
        const fn_hc_f32 = mod.function("fn_ipc_ar_hc_wbn_f32") catch null;
        const fn_hc_sh = mod.function("fn_ipc_ar_hc_wbn_shared") catch null;
        const fn_hc_wb_sh = mod.function("fn_ipc_ar_hc_wb_shared") catch null;
        const fn_hc_wb_f32 = mod.function("fn_ipc_ar_hc_wb_f32") catch null;
        const fn_ar2_bf16 = mod.function("fn_ipc_ar2_bf16") catch null;
        const fn_ar2_f32 = mod.function("fn_ipc_ar2_f32_to_bf16") catch null;
        const fn_ar2_hc_bf16 = mod.function("fn_ipc_ar2_hc_wb_bf16") catch null;
        const fn_ar2_hc_f32 = mod.function("fn_ipc_ar2_hc_wb_f32") catch null;
        const fn_gather_u32 = mod.function("fn_ipc_gather_u32") catch null;
        const fn_gather_bf16_r0 = mod.function("fn_ipc_gather_bf16_r0") catch null;
        const fn_shard_argmax_ipc = mod.function("fn_ipc_shard_argmax") catch null;
        const fn_shard_topk_ipc = mod.function("fn_ipc_shard_topk") catch null;
        if (fn_bf16 == null or fn_f32 == null or fn_sh == null) local_ok = false;

        var my_dev: cuda.abi.Device = -1;
        var my_buf: u64 = 0;
        var dev_seq: u64 = 0;
        var host_raw: ?*anyopaque = null;
        var host_dev: u64 = 0;
        var my_info: IpcInfo = .{};

        if (local_ok) {
            if (d.api.cuCtxGetDevice(&my_dev) != 0 or
                d.api.cuMemAlloc_v2(&my_buf, IpcState.buf_bytes) != 0 or
                d.api.cuMemsetD8_v2(my_buf, 0, IpcState.buf_bytes) != 0 or
                d.api.cuMemAlloc_v2(&dev_seq, IpcState.dev_seq_words * 4) != 0 or
                d.api.cuMemsetD8_v2(dev_seq, 0, IpcState.dev_seq_words * 4) != 0 or
                d.api.cuMemHostAlloc(&host_raw, 4, 3) != 0 or
                d.api.cuMemHostGetDevicePointer_v2(&host_dev, host_raw, 0) != 0 or
                ipc_api.?.cuIpcGetMemHandle(&my_info.handle, my_buf) != 0)
            {
                local_ok = false;
            } else {
                const hp: *volatile u32 = @ptrCast(@alignCast(host_raw.?));
                hp.* = 0;
                my_info.dev = my_dev;
                my_info.ok = 1;
            }
        }

        // Phase 1: Exchange IpcInfo across all ranks in lockstep.
        var all: [4]IpcInfo = @splat(.{});
        all[c.rank] = my_info;
        const until = wire.deadline(c.timeout_ms);
        const exchange_ok = blk: {
            if (c.rank == 0) {
                for (0..c.peers.count) |i| {
                    c.peers.peers[i].receive(std.mem.asBytes(&all[i + 1]), until) catch break :blk false;
                }
                c.peers.sendAll(std.mem.sliceAsBytes(all[0..c.world]), until) catch break :blk false;
            } else {
                c.peers.peers[0].send(std.mem.asBytes(&my_info), until) catch break :blk false;
                c.peers.peers[0].receive(std.mem.sliceAsBytes(all[0..c.world]), until) catch break :blk false;
            }
            break :blk true;
        };

        var peers: [4]u64 = @splat(0);
        peers[c.rank] = my_buf;
        if (!exchange_ok) local_ok = false;
        if (local_ok) {
            for (0..c.world) |r| {
                if (all[r].ok == 0) {
                    local_ok = false;
                    break;
                }
                if (r == c.rank) continue;
                if (all[r].dev == my_dev) {
                    local_ok = false;
                    break;
                }
                var can: c_int = 0;
                if (ipc_api.?.cuDeviceCanAccessPeer(&can, my_dev, all[r].dev) != 0 or can == 0) {
                    local_ok = false;
                    break;
                }
                var ptr: u64 = 0;
                if (ipc_api.?.cuIpcOpenMemHandle(&ptr, all[r].handle, 1) != 0 or ptr == 0) {
                    local_ok = false;
                    break;
                }
                peers[r] = ptr;
            }
        }

        // Phase 2: All-rank consensus vote (1 byte) so every rank either enables IPC or falls back to NCCL together.
        var vote: u8 = if (local_ok) 1 else 0;
        var agreed: u8 = 0;
        if (exchange_ok) {
            if (c.rank == 0) {
                agreed = vote;
                for (0..c.peers.count) |i| {
                    var pv: u8 = 0;
                    c.peers.peers[i].receive(std.mem.asBytes(&pv), until) catch {
                        agreed = 0;
                        break;
                    };
                    agreed &= pv;
                }
                c.peers.sendAll(std.mem.asBytes(&agreed), until) catch {
                    agreed = 0;
                };
            } else {
                c.peers.peers[0].send(std.mem.asBytes(&vote), until) catch {
                    agreed = 0;
                };
                c.peers.peers[0].receive(std.mem.asBytes(&agreed), until) catch {
                    agreed = 0;
                };
            }
        }

        if (agreed == 1) {
            const push = @import("sys").environment.read(bool, "TF_FLASHNEXT_IPC_PUSH", true) catch true;
            const cap_major = (d.currentCapability() catch 0) / 10;
            var sm_count: c_int = 48;
            _ = d.api.cuDeviceGetAttribute(&sm_count, .multiprocessor_count, my_dev);
            c.ipc = .{
                .d = d,
                .api = ipc_api.?,
                .peers = peers,
                .dev_seq = dev_seq,
                .host_abort = @ptrCast(@alignCast(host_raw.?)),
                .host_abort_dev = host_dev,
                .push = push,
                .pdl = cap_major >= 12,
                .sms = @intCast(@max(sm_count, 1)),
                .ar_bf16 = fn_bf16.?,
                .ar_f32_to_bf16 = fn_f32.?,
                .ar_shared_to_bf16 = fn_sh.?,
                .ar_hc_wbn_bf16 = fn_hc_bf16,
                .ar_hc_wbn_f32 = fn_hc_f32,
                .ar_hc_wbn_shared = fn_hc_sh,
                .ar_hc_wb_shared = fn_hc_wb_sh,
                .ar_hc_wb_f32 = fn_hc_wb_f32,
                .ar2_bf16 = fn_ar2_bf16,
                .ar2_f32_to_bf16 = fn_ar2_f32,
                .ar2_hc_wb_bf16 = fn_ar2_hc_bf16,
                .ar2_hc_wb_f32 = fn_ar2_hc_f32,
                .gather_u32 = fn_gather_u32,
                .gather_bf16_r0 = fn_gather_bf16_r0,
                .shard_argmax_ipc = fn_shard_argmax_ipc,
                .shard_topk_ipc = fn_shard_topk_ipc,
            };
            if (c.rank == 0) {
                std.log.info("flashnext: CUDA IPC P2P AllReduce enabled across {d} ranks (4-stream HC<=128 push={d} pdl={d}, 17MiB 188-CTA AR2+HC, rank0 gather+argmax+topk)", .{ c.world, @intFromBool(push), @intFromBool(cap_major >= 12) });
            }
            return;
        }

        // Clean up any partial allocations / opened handles and stay on NCCL.
        for (0..c.world) |r| {
            if (peers[r] == 0) continue;
            if (r == c.rank) {
                _ = d.api.cuMemFree_v2(peers[r]);
            } else if (ipc_api) |ia| {
                _ = ia.cuIpcCloseMemHandle(peers[r]);
            }
        }
        if (dev_seq != 0) _ = d.api.cuMemFree_v2(dev_seq);
        if (host_raw) |hr| _ = d.api.cuMemFreeHost(hr);
    }

    pub fn abort(c: *Collective) void {
        c.failed = true;
        if (c.ipc) |*ipc| ipc.signalAbort();
        c.deregisterBuffers();
        if (c.round_graph) |graph| {
            c.round_graph = null;
            graph.clear();
        }
        if (c.comm) |comm| {
            _ = c.api.ncclCommAbort(comm);
            c.comm = null;
        }
    }

    pub fn deinit(c: *Collective) void {
        // Abort is local and also releases an idle communicator if its peer exited first.
        c.abort();
        if (c.ipc) |*ipc| {
            ipc.deinit(c.world, c.rank);
            c.ipc = null;
        }
        c.lib.close();
    }

    fn submitted(c: *Collective, result: nccl.Result) !void {
        if (result == 0 or result == 7) return;
        return c.lib.check(result, "NCCL nonblocking operation");
    }

    /// Hot-path submit: zero syscalls when NCCL enqueues synchronously (result == 0); only waits on ncclInProgress (7).
    fn submitFast(c: *Collective, result: nccl.Result) !void {
        c.used_nccl = true;
        if (result == 0) return;
        if (result == 7) return c.wait(null, wire.deadline(c.timeout_ms));
        return c.lib.check(result, "NCCL nonblocking operation");
    }

    fn wait(c: *Collective, stream: ?cuda.Stream, until: u64) !void {
        errdefer c.abort();
        var spins: usize = 0;
        var warm: bool = true;
        const warm_until = wire.now() + 15_000_000; // 15 ms warm spin eliminates 50 us nanosleep wakeup jitter across decode/verify rounds
        const check_nccl = stream == null or c.used_nccl;
        while (true) {
            // Fast-path lock-free stream poll: avoids acquiring copy_source global mutex 100K times/round.
            if (stream) |s| {
                const qres = s.d.api.cuStreamQuery(s.handle);
                if (qres == 0) {
                    // Drain copy_source completion bookkeeping once on stream completion.
                    _ = try s.done();
                    if (check_nccl) {
                        var state: nccl.Result = 0;
                        try c.lib.check(c.api.ncclCommGetAsyncError(c.comm, &state), "ncclCommGetAsyncError");
                        if (state != 0 and state != 7) return c.lib.check(state, "NCCL asynchronous operation");
                        if (state == 0) return;
                    } else return;
                } else if (qres != 600) { // CUDA_ERROR_NOT_READY == 600
                    try s.d.check(qres, "cuStreamQuery");
                }
            }
            const full_check = (spins > 0) and ((spins & 16383) == 0);
            if (full_check or stream == null) {
                try c.checkPeers();
                const now = wire.now();
                if (now >= until) return error.RankTimeout;
                if (warm and now >= warm_until) warm = false;
                if (check_nccl) {
                    var state: nccl.Result = 0;
                    try c.lib.check(c.api.ncclCommGetAsyncError(c.comm, &state), "ncclCommGetAsyncError");
                    if (state != 0 and state != 7) return c.lib.check(state, "NCCL asynchronous operation");
                    if (state == 0 and stream == null) return;
                }
            }
            spins += 1;
            if (warm) {
                std.atomic.spinLoopHint();
            } else {
                wire.pause();
            }
        }
    }

    /// Wait at a host-visible boundary while retaining peer, asynchronous-error and timeout checks.
    pub fn finish(c: *Collective, stream: cuda.Stream) !void {
        if (c.failed or c.comm == null) return error.RankDisconnected;
        try c.wait(stream, wire.deadline(c.timeout_ms));
        c.used_nccl = false;
    }

    pub fn benchmarkShape(c: *Collective) !nccl.Shape {
        if (c.failed or c.comm == null) return error.RankDisconnected;
        const actual = try c.lib.shape(c.comm);
        if (actual.world != c.world) return error.BadRank;
        return actual;
    }

    pub fn benchmarkGather(c: *Collective, comptime T: type, d: *const cuda.Driver, stream: cuda.Stream, mine: T, out: []T) !void {
        const shape = try c.benchmarkShape();
        if (out.len != shape.world or mine.rank != shape.rank) return error.BadRank;
        const size = @sizeOf(T);
        var dev = try cuda.DeviceBuffer.alloc(d, size * out.len);
        defer dev.free();
        errdefer c.abort();
        try dev.uploadAsync(shape.rank * size, std.mem.asBytes(&mine), stream.handle);
        try c.checkPeers();
        try c.submitFast(c.lib.api.ncclAllGather(dev.ptr + shape.rank * size, dev.ptr, size, .u8, c.comm, stream.handle));
        try c.finish(stream);
        try dev.download(0, std.mem.sliceAsBytes(out));
    }

    /// BF16 rank blocks are concatenated without an arithmetic reduction (chunked Rank-0-only IPC PUSH, zero NCCL fallback!).
    pub fn gather(c: *Collective, stream: cuda.Stream, local: u64, out: u64, count: usize) !void {
        if (c.failed or c.comm == null) return error.RankDisconnected;
        if (count == 0) return;
        if (c.ipc) |ipc| if (ipc.push and (count & 7) == 0) {
            if (ipc.gather_bf16_r0) |gf| {
                var a: cuda.Args = .{};
                for (ipc.peers) |p| a.add(p);
                a.add(ipc.dev_seq);
                a.add(ipc.host_abort_dev);
                a.add(local);
                a.add(out);
                a.add(@as(c_int, @intCast(count)));
                a.add(@as(c_int, @intCast(c.world)));
                a.add(@as(c_int, @intCast(c.rank)));
                return cuda.launch.launch(gf, .{ .grid = .{ .x = IpcState.ctas, .y = 1, .z = 1 }, .block = .{ .x = IpcState.threads, .y = 1, .z = 1 }, .pdl = ipc.pdl }, stream, &a);
            }
        };
        return c.gatherType(stream, local, out, count, .bf16);
    }

    /// FP32 rank blocks are concatenated without rounding or reduction (uses IPC P2P for small head reductions).
    pub fn gatherF32(c: *Collective, stream: cuda.Stream, local: u64, out: u64, count: usize) !void {
        if (c.failed or c.comm == null) return error.RankDisconnected;
        if (count == 0) return;
        if (c.ipc) |ipc| if (ipc.gather_u32) |gf| if (count <= IpcState.sh_max_u32) {
            var a: cuda.Args = .{};
            for (ipc.peers) |p| a.add(p);
            a.add(ipc.dev_seq);
            a.add(ipc.host_abort_dev);
            a.add(local);
            a.add(out);
            a.add(@as(c_int, @intCast(count)));
            a.add(@as(c_int, @intCast(c.world)));
            a.add(@as(c_int, @intCast(c.rank)));
            a.add(@as(c_int, @intFromBool(ipc.push)));
            return cuda.launch.launch(gf, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, stream, &a);
        };
        return c.gatherType(stream, local, out, count, .f32);
    }

    fn gatherType(c: *Collective, stream: cuda.Stream, local: u64, out: u64, count: usize, dtype: nccl.DataType) !void {
        if (c.failed or c.comm == null) return error.RankDisconnected;
        if (count == 0) return;
        errdefer c.abort();
        try c.submitFast(c.lib.api.ncclAllGather(local, out, count, dtype, c.comm, stream.handle));
    }

    pub fn broadcast(c: *Collective, stream: cuda.Stream, values: u64, bytes: usize) !void {
        if (c.failed or c.comm == null) return error.RankDisconnected;
        errdefer c.abort();
        try c.submitFast(c.lib.api.ncclBroadcast(values, values, bytes, .u8, 0, c.comm, stream.handle));
    }

    /// FP32 sum is enqueued on the compute stream; later kernels on that stream observe its result.
    pub fn sum(c: *Collective, stream: cuda.Stream, values: u64, count: usize) !void {
        if (c.failed or c.comm == null) return error.RankDisconnected;
        if (count == 0) return;
        errdefer c.abort();
        try c.submitFast(c.lib.api.ncclAllReduce(values, values, count, .f32, .sum, c.comm, stream.handle));
    }

    /// Rank-0-only fused sharded lm_head argmax + PCIe PUSH gather + global merge (1 launch vs 3, 0 follower wait).
    pub fn tryShardArgmax(c: *Collective, stream: cuda.Stream, local_logits: u64, shard: usize, col_base: usize, out: u64, n: usize) !bool {
        if (c.failed or c.comm == null or n == 0 or n > IpcState.sh_max_rows) return false;
        const ipc = c.ipc orelse return false;
        if (!ipc.push) return false;
        const f = ipc.shard_argmax_ipc orelse return false;
        var a: cuda.Args = .{};
        for (ipc.peers) |p| a.add(p);
        a.add(ipc.dev_seq);
        a.add(ipc.host_abort_dev);
        a.add(local_logits);
        a.add(@as(c_int, @intCast(shard)));
        a.add(@as(c_int, @intCast(col_base)));
        a.add(out);
        a.add(@as(c_int, @intCast(c.world)));
        a.add(@as(c_int, @intCast(c.rank)));
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(n), .y = 1, .z = 1 }, .block = .{ .x = 1024, .y = 1, .z = 1 }, .pdl = ipc.pdl }, stream, &a);
        return true;
    }

    /// Rank-0-only 1-launch fused sharded lm_head top-K + PCIe PUSH gather + bitonic SMEM merge (75% less head PCIe, 0 follower wait).
    pub fn tryShardTopk(c: *Collective, stream: cuda.Stream, local_logits: u64, shard: usize, col_base: usize, k: usize, out_v: u64, out_c: u64, n: usize) !bool {
        if (c.failed or c.comm == null or n == 0 or n > IpcState.sh_max_rows or k == 0 or k > 64 or c.world * k > 256) return false;
        const ipc = c.ipc orelse return false;
        if (!ipc.push) return false;
        const f = ipc.shard_topk_ipc orelse return false;
        var a: cuda.Args = .{};
        for (ipc.peers) |p| a.add(p);
        a.add(ipc.dev_seq);
        a.add(ipc.host_abort_dev);
        a.add(local_logits);
        a.add(@as(c_int, @intCast(shard)));
        a.add(@as(c_int, @intCast(col_base)));
        a.add(@as(c_int, @intCast(k)));
        a.add(out_v);
        a.add(out_c);
        a.add(@as(c_int, @intCast(c.world)));
        a.add(@as(c_int, @intCast(c.rank)));
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(n), .y = 1, .z = 1 }, .block = .{ .x = 1024, .y = 1, .z = 1 }, .pdl = ipc.pdl }, stream, &a);
        return true;
    }

    /// Whether fused IPC P2P AllReduce + hc_writeback_norm<5,8,4> is available for `n` rows.
    /// Up to 128 rows on >=96-SM GPUs (512 CTAs <= 1,128 resident CTAs on 188 SMs), 64 on smaller GPUs.
    pub fn canFusedHc(c: *const Collective, n: usize) bool {
        if (c.failed or c.comm == null or n == 0) return false;
        const ipc = c.ipc orelse return false;
        const max_r: usize = if (ipc.sms >= 96) IpcState.hc_max_rows else 64;
        if (n > max_r) return false;
        return ipc.ar_hc_wbn_bf16 != null and ipc.ar_hc_wbn_f32 != null and ipc.ar_hc_wbn_shared != null;
    }

    /// Whether Layer 0 fused MoE IPC AR + hc_writeback (no norm/PSS) is available for `n` rows.
    pub fn canFusedHcWb(c: *const Collective, n: usize) bool {
        if (c.failed or c.comm == null or n == 0) return false;
        const ipc = c.ipc orelse return false;
        const max_r: usize = if (ipc.sms >= 96) IpcState.hc_max_rows else 64;
        if (n > max_r) return false;
        return ipc.ar_hc_wb_shared != null and ipc.ar_hc_wb_f32 != null;
    }

    /// Whether Prefill two-shot IPC AR + hc_writeback<5,8,4> fusion is available for `n` rows (>64).
    pub fn canAr2HcWb(c: *const Collective, n: usize) bool {
        if (c.failed or c.comm == null or n <= 64) return false;
        const ipc = c.ipc orelse return false;
        return ipc.ar2_hc_wb_bf16 != null and ipc.ar2_hc_wb_f32 != null;
    }

    /// 4-Stream Fused BF16 IPC P2P AllReduce + hc_writeback_norm<5,8,4> (grid=(n,4,1), block=256, PDL enabled).
    pub fn ipcArHcWbnBf16(c: *Collective, stream: cuda.Stream, h: u64, pss: u64, br: u64, inj: u64, scale: u64, norm: u64, eps: f32, n: usize) !void {
        const ipc = c.ipc orelse return error.TensorParallelUnavailable;
        var a: cuda.Args = .{};
        for (ipc.peers) |p| a.add(p);
        a.add(ipc.dev_seq);
        a.add(ipc.host_abort_dev);
        for ([_]u64{ h, h, pss, br, inj, scale, norm }) |v| a.add(v);
        a.add(eps);
        a.add(@as(c_int, @intCast(c.world)));
        a.add(@as(c_int, @intCast(c.rank)));
        a.add(@as(c_int, @intFromBool(ipc.push)));
        return cuda.launch.launch(ipc.ar_hc_wbn_bf16.?, .{ .grid = .{ .x = 4, .y = @intCast(n), .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 }, .pdl = ipc.pdl }, stream, &a);
    }

    /// 4-Stream Fused FP32->BF16 + IPC P2P AllReduce + hc_writeback_norm<5,8,4> (grid=(n,4,1), block=256, PDL enabled).
    pub fn ipcArHcWbnF32(c: *Collective, stream: cuda.Stream, h: u64, pss: u64, moe_f32: u64, inj: u64, scale: u64, norm: u64, eps: f32, n: usize) !void {
        const ipc = c.ipc orelse return error.TensorParallelUnavailable;
        var a: cuda.Args = .{};
        for (ipc.peers) |p| a.add(p);
        a.add(ipc.dev_seq);
        a.add(ipc.host_abort_dev);
        for ([_]u64{ h, h, pss, moe_f32, inj, scale, norm }) |v| a.add(v);
        a.add(eps);
        a.add(@as(c_int, @intCast(c.world)));
        a.add(@as(c_int, @intCast(c.rank)));
        a.add(@as(c_int, @intFromBool(ipc.push)));
        return cuda.launch.launch(ipc.ar_hc_wbn_f32.?, .{ .grid = .{ .x = 4, .y = @intCast(n), .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 }, .pdl = ipc.pdl }, stream, &a);
    }

    /// 4-Stream Fused (moe_f32 + shared_out * w)->BF16 + IPC P2P AllReduce + hc_writeback_norm<5,8,4> (grid=(n,4,1), block=256, PDL enabled).
    pub fn ipcArHcWbnShared(c: *Collective, stream: cuda.Stream, h: u64, pss: u64, moe_f32: u64, shared_out: u64, wts: u64, slots: usize, inj: u64, scale: u64, norm: u64, eps: f32, n: usize) !void {
        const ipc = c.ipc orelse return error.TensorParallelUnavailable;
        var a: cuda.Args = .{};
        for (ipc.peers) |p| a.add(p);
        a.add(ipc.dev_seq);
        a.add(ipc.host_abort_dev);
        for ([_]u64{ h, h, pss, moe_f32, shared_out, wts }) |v| a.add(v);
        a.add(@as(c_int, @intCast(slots)));
        for ([_]u64{ inj, scale, norm }) |v| a.add(v);
        a.add(eps);
        a.add(@as(c_int, @intCast(c.world)));
        a.add(@as(c_int, @intCast(c.rank)));
        a.add(@as(c_int, @intFromBool(ipc.push)));
        return cuda.launch.launch(ipc.ar_hc_wbn_shared.?, .{ .grid = .{ .x = 4, .y = @intCast(n), .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 }, .pdl = ipc.pdl }, stream, &a);
    }

    /// Layer 0 MoE: 4-Stream Fused (moe_f32 + shared_out * w)->BF16 + IPC P2P AllReduce + hc_writeback (no PSS/norm, PDL enabled).
    pub fn ipcArHcWbShared(c: *Collective, stream: cuda.Stream, h: u64, moe_f32: u64, shared_out: u64, wts: u64, slots: usize, inj: u64, n: usize) !void {
        const ipc = c.ipc orelse return error.TensorParallelUnavailable;
        var a: cuda.Args = .{};
        for (ipc.peers) |p| a.add(p);
        a.add(ipc.dev_seq);
        a.add(ipc.host_abort_dev);
        for ([_]u64{ h, h, moe_f32, shared_out, wts }) |v| a.add(v);
        a.add(@as(c_int, @intCast(slots)));
        a.add(inj);
        a.add(@as(c_int, @intCast(c.world)));
        a.add(@as(c_int, @intCast(c.rank)));
        a.add(@as(c_int, @intFromBool(ipc.push)));
        return cuda.launch.launch(ipc.ar_hc_wb_shared.?, .{ .grid = .{ .x = 4, .y = @intCast(n), .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 }, .pdl = ipc.pdl }, stream, &a);
    }

    /// Layer 0 MoE (non-split_shared): 4-Stream Fused FP32->BF16 + IPC P2P AR + hc_writeback (fixes L0 cross-region deadlock, PDL enabled).
    pub fn ipcArHcWbF32(c: *Collective, stream: cuda.Stream, h: u64, moe_f32: u64, inj: u64, n: usize) !void {
        const ipc = c.ipc orelse return error.TensorParallelUnavailable;
        var a: cuda.Args = .{};
        for (ipc.peers) |p| a.add(p);
        a.add(ipc.dev_seq);
        a.add(ipc.host_abort_dev);
        for ([_]u64{ h, h, moe_f32, inj }) |v| a.add(v);
        a.add(@as(c_int, @intCast(c.world)));
        a.add(@as(c_int, @intCast(c.rank)));
        a.add(@as(c_int, @intFromBool(ipc.push)));
        return cuda.launch.launch(ipc.ar_hc_wb_f32.?, .{ .grid = .{ .x = 4, .y = @intCast(n), .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 }, .pdl = ipc.pdl }, stream, &a);
    }

    /// Prefill Two-Shot BF16 IPC P2P AllReduce + fused hc_writeback<5,8,4> (zero s.branch write/read, dynamic CTAs up to 256).
    pub fn ipcAr2HcWbBf16(c: *Collective, stream: cuda.Stream, src: u64, h: u64, pss: u64, inj: u64, n: usize) !void {
        const ipc = c.ipc orelse return error.TensorParallelUnavailable;
        const count = n * 2048;
        var a: cuda.Args = .{};
        for (ipc.peers) |p| a.add(p);
        a.add(ipc.dev_seq);
        a.add(ipc.host_abort_dev);
        for ([_]u64{ src, h, h, pss, inj }) |v| a.add(v);
        a.add(@as(c_int, @intCast(count)));
        a.add(@as(c_int, @intCast(c.world)));
        a.add(@as(c_int, @intCast(c.rank)));
        a.add(@as(c_int, @intFromBool(ipc.push)));
        return cuda.launch.launch(ipc.ar2_hc_wb_bf16.?, .{ .grid = .{ .x = IpcState.tsActiveCtas(count), .y = 1, .z = 1 }, .block = .{ .x = IpcState.ts_threads, .y = 1, .z = 1 }, .pdl = ipc.pdl }, stream, &a);
    }

    /// Prefill Two-Shot FP32->BF16 IPC P2P AllReduce + fused hc_writeback<5,8,4> (zero s.branch write/read, dynamic CTAs up to 188, PDL enabled).
    pub fn ipcAr2HcWbF32(c: *Collective, stream: cuda.Stream, src_f32: u64, h: u64, pss: u64, inj: u64, n: usize) !void {
        return c.ipcAr2HcWbF32To(stream, src_f32, h, h, pss, inj, n);
    }

    pub fn ipcAr2HcWbF32To(c: *Collective, stream: cuda.Stream, src_f32: u64, h: u64, hout: u64, pss: u64, inj: u64, n: usize) !void {
        const ipc = c.ipc orelse return error.TensorParallelUnavailable;
        const count = n * 2048;
        var a: cuda.Args = .{};
        for (ipc.peers) |p| a.add(p);
        a.add(ipc.dev_seq);
        a.add(ipc.host_abort_dev);
        for ([_]u64{ src_f32, h, hout, pss, inj }) |v| a.add(v);
        a.add(@as(c_int, @intCast(count)));
        a.add(@as(c_int, @intCast(c.world)));
        a.add(@as(c_int, @intCast(c.rank)));
        a.add(@as(c_int, @intFromBool(ipc.push)));
        return cuda.launch.launch(ipc.ar2_hc_wb_f32.?, .{ .grid = .{ .x = IpcState.tsActiveCtas(count), .y = 1, .z = 1 }, .block = .{ .x = IpcState.ts_threads, .y = 1, .z = 1 }, .pdl = ipc.pdl }, stream, &a);
    }

    /// BF16 sum is enqueued on the compute stream: 1-shot IPC (<=64 rows), 2-shot IPC (>64 rows), else NCCL.
    pub fn sumBf16(c: *Collective, stream: cuda.Stream, values: u64, count: usize) !void {
        if (c.failed or c.comm == null) return error.RankDisconnected;
        if (count == 0) return;
        if (c.ipc) |ipc| if ((count & 7) == 0) {
            if (count <= IpcState.max_elems) {
                var a: cuda.Args = .{};
                for (ipc.peers) |p| a.add(p);
                a.add(ipc.dev_seq);
                a.add(ipc.host_abort_dev);
                a.add(values);
                a.add(values);
                a.add(@as(c_int, @intCast(count)));
                a.add(@as(c_int, @intCast(c.world)));
                a.add(@as(c_int, @intCast(c.rank)));
                a.add(@as(c_int, @intFromBool(ipc.push)));
                return cuda.launch.launch(ipc.ar_bf16, .{
                    .grid = .{ .x = IpcState.ctas, .y = 1, .z = 1 },
                    .block = .{ .x = IpcState.threads, .y = 1, .z = 1 },
                    .pdl = ipc.pdl,
                }, stream, &a);
            } else if (ipc.ar2_bf16) |ar2| {
                var a: cuda.Args = .{};
                for (ipc.peers) |p| a.add(p);
                a.add(ipc.dev_seq);
                a.add(ipc.host_abort_dev);
                a.add(values);
                a.add(values);
                a.add(@as(c_int, @intCast(count)));
                a.add(@as(c_int, @intCast(c.world)));
                a.add(@as(c_int, @intCast(c.rank)));
                a.add(@as(c_int, @intFromBool(ipc.push)));
                return cuda.launch.launch(ar2, .{
                    .grid = .{ .x = IpcState.tsActiveCtas(count), .y = 1, .z = 1 },
                    .block = .{ .x = IpcState.ts_threads, .y = 1, .z = 1 },
                    .pdl = ipc.pdl,
                }, stream, &a);
            }
        };
        errdefer c.abort();
        try c.submitFast(c.lib.api.ncclAllReduce(values, values, count, .bf16, .sum, c.comm, stream.handle));
    }

    /// Fused FP32->BF16 + AllReduce when IPC P2P is active (1-shot <=64 rows, 2-shot >64 rows); returns true if handled.
    pub fn trySumF32ToBf16(c: *Collective, stream: cuda.Stream, src_f32: u64, dst_bf16: u64, count: usize) !bool {
        if (c.failed or c.comm == null) return error.RankDisconnected;
        if (count == 0) return true;
        const ipc = c.ipc orelse return false;
        if ((count & 7) != 0) return false;
        var a: cuda.Args = .{};
        for (ipc.peers) |p| a.add(p);
        a.add(ipc.dev_seq);
        a.add(ipc.host_abort_dev);
        a.add(src_f32);
        a.add(dst_bf16);
        a.add(@as(c_int, @intCast(count)));
        a.add(@as(c_int, @intCast(c.world)));
        a.add(@as(c_int, @intCast(c.rank)));
        a.add(@as(c_int, @intFromBool(ipc.push)));
        if (count <= IpcState.max_elems) {
            try cuda.launch.launch(ipc.ar_f32_to_bf16, .{
                .grid = .{ .x = IpcState.ctas, .y = 1, .z = 1 },
                .block = .{ .x = IpcState.threads, .y = 1, .z = 1 },
                .pdl = ipc.pdl,
            }, stream, &a);
            return true;
        }
        if (ipc.ar2_f32_to_bf16) |ar2| {
            try cuda.launch.launch(ar2, .{
                .grid = .{ .x = IpcState.tsActiveCtas(count), .y = 1, .z = 1 },
                .block = .{ .x = IpcState.ts_threads, .y = 1, .z = 1 },
                .pdl = ipc.pdl,
            }, stream, &a);
            return true;
        }
        return false;
    }

    /// Fused (moe_f32 + shared_out * w)->BF16 + AllReduce when IPC P2P is active; returns true if handled.
    pub fn trySumSharedToBf16(c: *Collective, stream: cuda.Stream, moe_f32: u64, shared_out: u64, wts: u64, dst_bf16: u64, n: usize, dims: usize, slots: usize) !bool {
        if (c.failed or c.comm == null) return error.RankDisconnected;
        const count = n * dims;
        if (count == 0) return true;
        const ipc = c.ipc orelse return false;
        if (count > IpcState.max_elems or (dims & 7) != 0) return false;
        var a: cuda.Args = .{};
        for (ipc.peers) |p| a.add(p);
        a.add(ipc.dev_seq);
        a.add(ipc.host_abort_dev);
        a.add(moe_f32);
        a.add(shared_out);
        a.add(wts);
        a.add(dst_bf16);
        a.add(@as(c_int, @intCast(n)));
        a.add(@as(c_int, @intCast(dims)));
        a.add(@as(c_int, @intCast(slots)));
        a.add(@as(c_int, @intCast(c.world)));
        a.add(@as(c_int, @intCast(c.rank)));
        a.add(@as(c_int, @intFromBool(ipc.push)));
        try cuda.launch.launch(ipc.ar_shared_to_bf16, .{
            .grid = .{ .x = IpcState.ctas, .y = 1, .z = 1 },
            .block = .{ .x = IpcState.threads, .y = 1, .z = 1 },
            .pdl = ipc.pdl,
        }, stream, &a);
        return true;
    }

    /// sum's FP32 sum of block `rank` of `values` (blocks of `count`) alone, left in place there: a reduce-scatter.
    pub fn sumBlock(c: *Collective, stream: cuda.Stream, values: u64, count: usize) !void {
        if (c.failed or c.comm == null) return error.RankDisconnected;
        if (count == 0) return;
        errdefer c.abort();
        try c.submitFast(c.api.ncclReduceScatter(values, values + c.rank * count * 4, count, .f32, .sum, c.comm, stream.handle));
    }
};

//! A layer's fused BF16 routed experts (`experts.gate_up_proj`, `experts.down_proj`) as block-FP8 experts:
//! each 128x128 block's E4M3 codes at the scale that puts its largest weight on 448, for Fp8Experts (W8A16).
//! Quantizes and packs across `min(16, cpu_count)` threads into contiguous host buffers, uploading with
//! 1 bulk HtoD transfer for `up` and 1 for `down` per layer.
const std = @import("std");
const builtin = @import("builtin");
const core = @import("core");
const cuda = @import("cuda");
const experts = @import("cuda_modelopt_experts.zig");
const fp8 = @import("cuda_fp8_experts_load.zig");
const wt = @import("cuda_prompt_wt.zig");
const fx = cuda.experts.Fp8Experts;

const blk = fx.block;
const max_workers: usize = 16;

const LoadXntFn = *const fn (
    fd: c_int,
    payload_file_off: u64,
    payload_len: u64,
    offsets: [*]const u64,
    n_blocks: u64,
    is_gate_up: c_int,
    count: u64,
    dims: u64,
    width: u64,
    d_out_words: u64,
    d_out_scale: u64,
) callconv(.c) c_int;

const QuantPackBf16Fn = *const fn (
    h_bf16: *const anyopaque,
    is_gate_up: c_int,
    count: u64,
    dims: u64,
    width: u64,
    d_out_words: u64,
    d_out_scale: u64,
) callconv(.c) c_int;

const CleanupFn = *const fn () callconv(.c) void;

const XenoCudaLib = struct {
    lib: std.DynLib,
    load_xnt: LoadXntFn,
    quant_pack_bf16: QuantPackBf16Fn,
    cleanup: CleanupFn,

    fn tryOpen(path: []const u8) ?XenoCudaLib {
        var lib = std.DynLib.open(path) catch return null;
        const load_xnt = lib.lookup(LoadXntFn, "xeno_cuda_load_xnt_expert_tensor") orelse {
            lib.close();
            return null;
        };
        const quant_pack_bf16 = lib.lookup(QuantPackBf16Fn, "xeno_cuda_quant_pack_bf16_expert_tensor") orelse {
            lib.close();
            return null;
        };
        const cleanup = lib.lookup(CleanupFn, "xeno_cuda_loader_cleanup") orelse {
            lib.close();
            return null;
        };
        std.log.info("flashnext: loaded fused CUDA XNT1 expert loader from {s}", .{path});
        return .{
            .lib = lib,
            .load_xnt = load_xnt,
            .quant_pack_bf16 = quant_pack_bf16,
            .cleanup = cleanup,
        };
    }
};

var g_xeno_lock: std.atomic.Mutex = .unlocked;
var g_xeno_init: bool = false;
var g_xeno_lib: ?XenoCudaLib = null;

fn lockXeno() void {
    while (!g_xeno_lock.tryLock()) std.atomic.spinLoopHint();
}

fn getXenoCudaLib(a: std.mem.Allocator, io: std.Io) ?*const XenoCudaLib {
    if (comptime builtin.os.tag != .linux) return null;
    if (core.xeno_xnt.cpuOnlyEnabled()) return null;
    lockXeno();
    defer g_xeno_lock.unlock();
    if (!g_xeno_init) {
        g_xeno_init = true;
        if (comptime builtin.link_libc) {
            if (std.c.getenv("TENSORFOLD_XENO_CUDA_LIB")) |raw| {
                const env_path = std.mem.span(raw);
                if (env_path.len > 0) {
                    if (XenoCudaLib.tryOpen(env_path)) |dl| {
                        g_xeno_lib = dl;
                    }
                }
            }
        }
        if (g_xeno_lib == null) {
            if (std.process.executableDirPathAlloc(io, a)) |exe_dir| {
                defer a.free(exe_dir);
                if (std.fs.path.join(a, &.{ exe_dir, "..", "lib", "libxeno_xnt_cuda.so" })) |p| {
                    defer a.free(p);
                    if (XenoCudaLib.tryOpen(p)) |dl| {
                        g_xeno_lib = dl;
                    }
                } else |_| {}
            } else |_| {}
        }
        if (g_xeno_lib == null) {
            const fallbacks = [_][]const u8{
                "/opt/tensorfold/native/lib/libxeno_xnt_cuda.so",
                "libxeno_xnt_cuda.so",
            };
            for (fallbacks) |p| {
                if (XenoCudaLib.tryOpen(p)) |dl| {
                    g_xeno_lib = dl;
                    break;
                }
            }
        }
        if (g_xeno_lib == null) {
            std.log.info("flashnext: libxeno_xnt_cuda.so unavailable; using 16-thread CPU expert quantizer", .{});
        }
    }
    return if (g_xeno_lib) |*dl| dl else null;
}

/// Frees any temporary GPU/host staging buffers held by `libxeno_xnt_cuda.so` (0 B lingering VRAM).
pub fn cleanupGpuLoader() void {
    if (comptime builtin.os.tag != .linux) return;
    lockXeno();
    defer g_xeno_lock.unlock();
    if (g_xeno_lib) |*dl| {
        dl.cleanup();
    }
}

/// Whether `prefix`'s routed experts are the fused BF16 pair.
pub fn present(store: *const wt.Store, prefix: []const u8) bool {
    var buf: [512]u8 = undefined;
    return store.has(std.fmt.bufPrint(&buf, "{s}.experts.gate_up_proj", .{prefix}) catch return false);
}

inline fn promote(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// Reference E4M3 code nearest `a` (0 <= a <= 448), sign bit clear (kept for bit-identity unit test).
pub fn codeRef(a: f32) u8 {
    if (!(a > 0)) return 0;
    if (a >= 448) return 0x7e;
    const sub = a * 512; // the subnormals' step is 2^-9
    if (sub < 8) return @intFromFloat(@round(sub)); // 8 rounds onto the first normal code, 0x08
    const parts = std.math.frexp(a); // a = significand * 2^exponent, significand in [0.5, 1)
    var e: i32 = parts.exponent - 1;
    var m: i32 = @intFromFloat(@round((parts.significand * 2 - 1) * 8));
    if (m == 8) {
        m = 0;
        e += 1;
    }
    return @intCast(@min(((e + 7) << 3) | m, 0x7e));
}

/// Fast branchless IEEE-754 bit-manipulation E4M3 quantizer (bit-identical to `codeRef` for all finite BF16 inputs).
pub inline fn code(a: f32) u8 {
    if (!(a > 0)) return 0;
    const u: u32 = @bitCast(a);
    if (u >= 0x43E0_0000) return 0x7e; // a >= 448.0
    if (u >= 0x3C80_0000) {
        // Normal E4M3 range (a >= 2^-6): exponent bias shift + round-half-away-from-zero carry.
        return @intCast(@min((u -% 0x3C00_0000 +% 0x0008_0000) >> 20, 0x7e));
    }
    // Subnormal E4M3 range (0 < a < 2^-6, step 2^-9).
    return @intFromFloat(@round(a * 512.0));
}

/// `rows` x `cols` BF16 weights from `src` as E4M3 codes into `out`, each 128x128 block's scale into `scale`.
fn quantize(src: []const u8, rows: usize, cols: usize, out: []u8, scale: []f32) !void {
    const cb = cols / blk;
    for (0..rows / blk) |rb| for (0..cb) |kb| {
        var top_bits: u16 = 0;
        for (0..blk) |r| {
            const row_off = ((rb * blk + r) * cols + kb * blk) * 2;
            const row_src = src[row_off..][0 .. blk * 2];
            var c: usize = 0;
            var vmax: @Vector(8, u16) = @splat(0);
            const vmask: @Vector(8, u16) = @splat(0x7FFF);
            while (c < blk) : (c += 8) {
                const raw_arr: [8]u16 = @bitCast(row_src[c * 2 ..][0..16].*);
                const raw: @Vector(8, u16) = raw_arr;
                const mag = if (@import("builtin").cpu.arch.endian() == .little)
                    raw & vmask
                else
                    @byteSwap(raw) & vmask;
                vmax = @max(vmax, mag);
            }
            top_bits = @max(top_bits, @reduce(.Max, vmax));
        }
        if (top_bits >= 0x7F80) return error.UnsupportedQuantization;
        const top = promote(top_bits);
        const s: f32 = if (top > 0) top / 448.0 else 1.0;
        scale[rb * cb + kb] = s;
        for (0..blk) |r| {
            const base_i = (rb * blk + r) * cols + kb * blk;
            const row_src = src[2 * base_i ..][0 .. blk * 2];
            const row_out = out[base_i..][0..blk];
            for (0..blk) |c| {
                const bits = std.mem.readInt(u16, row_src[2 * c ..][0..2], .little);
                const sign: u8 = @intCast((bits >> 8) & 0x80);
                row_out[c] = code(promote(bits & 0x7FFF) / s) | sign;
            }
        }
    };
}

/// Lock-free equivalent of `fx.packGateUp` using worker-owned scratch buffers `g_buf` and `u_buf`.
fn packGateUpScratch(out: []u32, gate: []const u8, up: []const u8, g_buf: []u32, u_buf: []u32, n: usize, k: usize) void {
    const half = n * k / 4;
    std.debug.assert(out.len == 2 * half and g_buf.len == half and u_buf.len == half);
    fx.packOne(g_buf, gate, n, k);
    fx.packOne(u_buf, up, n, k);
    const unit = 32 * 2 * 4;
    for (0..half / unit) |b| {
        @memcpy(out[(2 * b) * unit ..][0..unit], g_buf[b * unit ..][0..unit]);
        @memcpy(out[(2 * b + 1) * unit ..][0..unit], u_buf[b * unit ..][0..unit]);
    }
}

const WorkerCtx = struct {
    gate_up_bytes: []const u8,
    down_bytes: []const u8,
    up_host: []u32,
    down_host: []u32,
    up_scale: []f32,
    down_scale: []f32,
    one: fp8.Shape,
    dims: usize,
    width: usize,
    count: usize,
    n_threads: usize,
    failed: std.atomic.Value(bool) = .init(false),
    err: ?anyerror = null,
    err_lock: std.atomic.Mutex = .unlocked,

    fn setErr(self: *WorkerCtx, e: anyerror) void {
        self.failed.store(true, .release);
        while (!self.err_lock.tryLock()) std.atomic.spinLoopHint();
        defer self.err_lock.unlock();
        if (self.err == null) self.err = e;
    }

    fn run(self: *WorkerCtx, tid: usize) void {
        const half = self.width * self.dims;
        const pack_half = self.width * self.dims / 4;
        const codes = std.heap.page_allocator.alloc(u8, 2 * half) catch |e| {
            self.setErr(e);
            return;
        };
        defer std.heap.page_allocator.free(codes);
        const g_buf = std.heap.page_allocator.alloc(u32, pack_half) catch |e| {
            self.setErr(e);
            return;
        };
        defer std.heap.page_allocator.free(g_buf);
        const u_buf = std.heap.page_allocator.alloc(u32, pack_half) catch |e| {
            self.setErr(e);
            return;
        };
        defer std.heap.page_allocator.free(u_buf);

        var i = tid;
        while (i < self.count) : (i += self.n_threads) {
            if (self.failed.load(.acquire)) return;
            const src_gu = self.gate_up_bytes[i * 4 * half ..][0 .. 4 * half];
            const us = self.up_scale[i * self.one.up_scale ..][0..self.one.up_scale];
            quantize(src_gu[0 .. 2 * half], self.width, self.dims, codes[0..half], us[0 .. self.one.up_scale / 2]) catch |e| {
                self.setErr(e);
                return;
            };
            quantize(src_gu[2 * half ..], self.width, self.dims, codes[half..], us[self.one.up_scale / 2 ..]) catch |e| {
                self.setErr(e);
                return;
            };
            packGateUpScratch(
                self.up_host[i * self.one.up ..][0..self.one.up],
                codes[0..half],
                codes[half..],
                g_buf,
                u_buf,
                self.width,
                self.dims,
            );
            quantize(
                self.down_bytes[i * 2 * half ..][0 .. 2 * half],
                self.dims,
                self.width,
                codes[0..half],
                self.down_scale[i * self.one.down_scale ..][0..self.one.down_scale],
            ) catch |e| {
                self.setErr(e);
                return;
            };
            fx.packOne(self.down_host[i * self.one.down ..][0..self.one.down], codes[0..half], self.dims, self.width);
        }
    }
};

/// The layer's `count` experts on one GPU, quantized in parallel with 1 bulk `up` + 1 bulk `down` upload per layer.
pub fn load(a: std.mem.Allocator, d: *const cuda.Driver, store: *wt.Store, prefix: []const u8, world: usize, dims: usize, width: usize, count: usize) !experts.Owned {
    if (world != 1) return error.UnevenExpertSplit;
    const one = try fp8.Shape.of(dims, width);
    const half = width * dims;
    var gu_name_buf: [512]u8 = undefined;
    var dn_name_buf: [512]u8 = undefined;
    // Hold both tensors across the load phase so a shard switch cannot evict `gate_up`.
    defer store.release();
    const gu_name = try std.fmt.bufPrint(&gu_name_buf, "{s}.experts.gate_up_proj", .{prefix});
    const gate_up = try store.hold(gu_name);
    if (!gate_up.is(.bf16, &.{ count, 2 * width, dims }) or gate_up.bytes.len != count * 2 * width * dims * 2) return error.UnexpectedTensor;
    const dn_name = try std.fmt.bufPrint(&dn_name_buf, "{s}.experts.down_proj", .{prefix});
    const down_t = try store.hold(dn_name);
    if (!down_t.is(.bf16, &.{ count, dims, width }) or down_t.bytes.len != count * half * 2) return error.UnexpectedTensor;

    const gu_xnt = store.heldXntExpert(gu_name);
    const dn_xnt = store.heldXntExpert(dn_name);

    // Fast path: fused Blackwell CUDA XNT1 decode + 128x128 E4M3 quantize + pack directly into device buffers.
    if (getXenoCudaLib(a, store.io)) |xlib| {
        if (dims % blk == 0 and width % blk == 0) {
            var up = try cuda.DeviceBuffer.alloc(d, count * one.up * 4);
            errdefer up.free();
            var down = try cuda.DeviceBuffer.alloc(d, count * one.down * 4);
            errdefer down.free();
            var us = try cuda.DeviceBuffer.alloc(d, count * one.up_scale * 4);
            errdefer us.free();
            var ds = try cuda.DeviceBuffer.alloc(d, count * one.down_scale * 4);
            errdefer ds.free();

            const gu_rc: c_int = if (gu_xnt) |xe| blk_rc: {
                if (xe.method == .bf16) {
                    break :blk_rc xlib.load_xnt(
                        @intCast(xe.xnt_file.handle),
                        xe.payload_file_off,
                        xe.payload_len,
                        xe.offsets.ptr,
                        @intCast(xe.offsets.len),
                        1,
                        @intCast(count),
                        @intCast(dims),
                        @intCast(width),
                        up.ptr,
                        us.ptr,
                    );
                }
                break :blk_rc xlib.quant_pack_bf16(gate_up.bytes.ptr, 1, @intCast(count), @intCast(dims), @intCast(width), up.ptr, us.ptr);
            } else xlib.quant_pack_bf16(gate_up.bytes.ptr, 1, @intCast(count), @intCast(dims), @intCast(width), up.ptr, us.ptr);

            if (gu_rc == 2) return error.UnsupportedQuantization;
            if (gu_rc == 0) {
                const dn_rc: c_int = if (dn_xnt) |xe| blk_rc: {
                    if (xe.method == .bf16) {
                        break :blk_rc xlib.load_xnt(
                            @intCast(xe.xnt_file.handle),
                            xe.payload_file_off,
                            xe.payload_len,
                            xe.offsets.ptr,
                            @intCast(xe.offsets.len),
                            0,
                            @intCast(count),
                            @intCast(dims),
                            @intCast(width),
                            down.ptr,
                            ds.ptr,
                        );
                    }
                    break :blk_rc xlib.quant_pack_bf16(down_t.bytes.ptr, 0, @intCast(count), @intCast(dims), @intCast(width), down.ptr, ds.ptr);
                } else xlib.quant_pack_bf16(down_t.bytes.ptr, 0, @intCast(count), @intCast(dims), @intCast(width), down.ptr, ds.ptr);

                if (dn_rc == 2) return error.UnsupportedQuantization;
                if (dn_rc == 0) {
                    return .{ .up = up, .down = down, .up_scale = us, .down_scale = ds, .width = width, .dims = dims, .count = count, .format = .fp8g };
                }
                std.log.warn("flashnext: libxeno_xnt_cuda down rc={d}, falling back to CPU", .{dn_rc});
            } else {
                std.log.warn("flashnext: libxeno_xnt_cuda gate_up rc={d}, falling back to CPU", .{gu_rc});
            }
            ds.free();
            us.free();
            down.free();
            up.free();
        }
    }

    // CPU fallback path: if experts were kept as sparse XNT1 holes, decode them into temporary host buffers first.
    var gu_tmp: ?[]u8 = null;
    defer if (gu_tmp) |b| a.free(b);
    var dn_tmp: ?[]u8 = null;
    defer if (dn_tmp) |b| a.free(b);
    const gu_bytes: []const u8 = if (gu_xnt) |xe| blk_gu: {
        const b = try a.alloc(u8, gate_up.bytes.len);
        gu_tmp = b;
        try core.xeno_xnt.decodeExpertToSlice(store.io, xe, b);
        break :blk_gu b;
    } else gate_up.bytes;
    const dn_bytes: []const u8 = if (dn_xnt) |xe| blk_dn: {
        const b = try a.alloc(u8, down_t.bytes.len);
        dn_tmp = b;
        try core.xeno_xnt.decodeExpertToSlice(store.io, xe, b);
        break :blk_dn b;
    } else down_t.bytes;

    const up_host = try a.alloc(u32, count * one.up);
    defer a.free(up_host);
    const down_host = try a.alloc(u32, count * one.down);
    defer a.free(down_host);
    const up_scale = try a.alloc(f32, count * one.up_scale);
    defer a.free(up_scale);
    const down_scale = try a.alloc(f32, count * one.down_scale);
    defer a.free(down_scale);

    const cpu_n = std.Thread.getCpuCount() catch 4;
    const n_threads = @max(1, @min(@min(max_workers, cpu_n), count));
    var ctx: WorkerCtx = .{
        .gate_up_bytes = gu_bytes,
        .down_bytes = dn_bytes,
        .up_host = up_host,
        .down_host = down_host,
        .up_scale = up_scale,
        .down_scale = down_scale,
        .one = one,
        .dims = dims,
        .width = width,
        .count = count,
        .n_threads = n_threads,
    };
    if (n_threads <= 1) {
        ctx.run(0);
    } else {
        var threads: [max_workers]std.Thread = undefined;
        var spawned: usize = 0;
        for (1..n_threads) |t| {
            threads[spawned] = std.Thread.spawn(.{}, WorkerCtx.run, .{ &ctx, t }) catch break;
            spawned += 1;
        }
        ctx.n_threads = spawned + 1;
        ctx.run(0);
        for (threads[0..spawned]) |th| th.join();
    }
    if (ctx.err) |e| return e;

    var up = try cuda.DeviceBuffer.alloc(d, count * one.up * 4);
    errdefer up.free();
    try up.upload(0, std.mem.sliceAsBytes(up_host));
    var down = try cuda.DeviceBuffer.alloc(d, count * one.down * 4);
    errdefer down.free();
    try down.upload(0, std.mem.sliceAsBytes(down_host));
    var us = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(up_scale));
    errdefer us.free();
    const ds = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(down_scale));
    return .{ .up = up, .down = down, .up_scale = us, .down_scale = ds, .width = width, .dims = dims, .count = count, .format = .fp8g };
}

test {
    _ = code;
    _ = codeRef;
}

test "every E4M3 code is its own nearest code, and a value between two codes takes the nearer" {
    const e4m3 = @import("core").quant.fp8.e4m3;
    for (0..0x7f) |b| try std.testing.expectEqual(@as(u8, @intCast(b)), code(@floatCast(e4m3(@intCast(b)))));
    for (0..0x7e) |b| {
        const lo: f32 = @floatCast(e4m3(@intCast(b)));
        const hi: f32 = @floatCast(e4m3(@intCast(b + 1)));
        try std.testing.expectEqual(@as(u8, @intCast(b)), code(lo + (hi - lo) * 0.25));
        try std.testing.expectEqual(@as(u8, @intCast(b + 1)), code(lo + (hi - lo) * 0.75));
    }
    try std.testing.expectEqual(@as(u8, 0x7e), code(1000));
}

test "fast branchless E4M3 code() is bit-identical to codeRef() over all finite u16 BF16 magnitudes" {
    for (0..0x7F80) |bits| {
        const a = promote(@intCast(bits));
        try std.testing.expectEqual(codeRef(a), code(a));
    }
    try std.testing.expectEqual(@as(u8, 0), code(0));
    try std.testing.expectEqual(@as(u8, 0), code(-1.0));
}

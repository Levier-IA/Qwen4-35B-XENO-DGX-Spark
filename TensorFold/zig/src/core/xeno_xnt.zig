//! XNT1 (.safetensors.xnt) container parser, XENO v7/v7e/v7e4 (modes 0/1/2/3) NEON decoder,
//! and sparse memfd builder for zero-disk TensorFold loading.
const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const st = @import("safetensors.zig");

pub const block_elems: usize = 16384;
pub const block_bytes: usize = block_elems * 2;
pub const v7e_nsym: usize = 16;
pub const v7e_tot: u32 = 4096;
pub const v7e_ns: usize = 4;
const rc_top: u32 = 1 << 24;
const rc_bot: u32 = 1 << 16;
const max_header_bytes: usize = st.max_header_bytes;
const max_decode_threads: usize = 16;

pub const Method = enum { bf16, raw };

/// Metadata for a single PLE tensor backed by an `.xnt` file for lazy per-block `pread`.
pub const XntPle = struct {
    name: []const u8,
    xnt_file: Io.File,
    payload_file_off: u64,
    payload_len: u64,
    n_elems: u64,
    offsets: []const u64,
};

/// Metadata for a single routed expert tensor backed by an `.xnt` file for direct GPU decode+quant+pack.
pub const XntExpert = struct {
    name: []const u8,
    method: Method,
    xnt_file: Io.File,
    payload_file_off: u64,
    payload_len: u64,
    n_elems: u64,
    offsets: []const u64,
};

/// State attached to a `safetensors.File` when opened from a `.safetensors.xnt` container.
pub const State = struct {
    xnt_file: Io.File,
    mem_ptr: [*]align(std.heap.page_size_min) u8,
    mem_len: usize,
    ple_entries: []XntPle,
    expert_entries: []XntExpert,

    pub fn findPle(self: *const State, name: []const u8) ?XntPle {
        for (self.ple_entries) |e| {
            if (std.mem.eql(u8, e.name, name)) return e;
        }
        return null;
    }

    pub fn findExpert(self: *const State, name: []const u8) ?XntExpert {
        for (self.expert_entries) |e| {
            if (std.mem.eql(u8, e.name, name)) return e;
        }
        return null;
    }

    pub fn close(self: *State, io: Io) void {
        if (self.mem_len != 0) {
            _ = std.os.linux.munmap(self.mem_ptr, self.mem_len);
            self.mem_len = 0;
        }
        self.xnt_file.close(io);
    }
};

pub fn isPleTensor(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ".ple_embedding.ngram_embedding.") != null;
}

pub fn isExpertTensor(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".mlp.experts.gate_up_proj") or
        std.mem.endsWith(u8, name, ".mlp.experts.down_proj");
}

pub fn cpuOnlyEnabled() bool {
    if (comptime builtin.os.tag != .linux or !builtin.link_libc) return true;
    const raw = std.c.getenv("TENSORFOLD_XNT_CPU_ONLY") orelse return false;
    const val = std.mem.span(raw);
    return std.mem.eql(u8, val, "1") or
        std.ascii.eqlIgnoreCase(val, "true") or
        std.ascii.eqlIgnoreCase(val, "yes");
}

const XntTensorSpan = extern struct {
    payload_file_off: u64,
    payload_len: u64,
    offsets: [*]const u64,
    n_blocks: u64,
    n_elems: u64,
    h_out_bf16: [*]u16,
};

const DecodeBatchToHostFn = *const fn (
    fd: c_int,
    tensors: [*]const XntTensorSpan,
    n_tensors: u64,
) callconv(.c) c_int;

var g_dec_lock: std.atomic.Mutex = .unlocked;
var g_dec_init: bool = false;
var g_dec_fn: ?DecodeBatchToHostFn = null;
var g_dec_lib: ?std.DynLib = null;

fn tryOpenDecLib(path: []const u8) ?DecodeBatchToHostFn {
    var lib = std.DynLib.open(path) catch return null;
    const f = lib.lookup(DecodeBatchToHostFn, "xeno_cuda_decode_xnt_tensors_to_host") orelse {
        lib.close();
        return null;
    };
    g_dec_lib = lib;
    return f;
}

fn getGpuBatchDecodeFn(a: std.mem.Allocator, io: Io) ?DecodeBatchToHostFn {
    if (comptime builtin.os.tag != .linux or !builtin.link_libc) return null;
    if (cpuOnlyEnabled()) return null;
    while (!g_dec_lock.tryLock()) std.atomic.spinLoopHint();
    defer g_dec_lock.unlock();
    if (!g_dec_init) {
        g_dec_init = true;
        if (std.c.getenv("TENSORFOLD_XENO_CUDA_LIB")) |raw| {
            const env_path = std.mem.span(raw);
            if (env_path.len > 0) g_dec_fn = tryOpenDecLib(env_path);
        }
        if (g_dec_fn == null) {
            if (std.process.executableDirPathAlloc(io, a)) |exe_dir| {
                defer a.free(exe_dir);
                if (std.fs.path.join(a, &.{ exe_dir, "..", "lib", "libxeno_xnt_cuda.so" })) |p| {
                    defer a.free(p);
                    g_dec_fn = tryOpenDecLib(p);
                } else |_| {}
            } else |_| {}
        }
        if (g_dec_fn == null) {
            const fallbacks = [_][]const u8{
                "/opt/tensorfold/native/lib/libxeno_xnt_cuda.so",
                "libxeno_xnt_cuda.so",
            };
            for (fallbacks) |p| {
                if (tryOpenDecLib(p)) |f| {
                    g_dec_fn = f;
                    break;
                }
            }
        }
    }
    return g_dec_fn;
}

/// Decodes a sparse `XntExpert` tensor on CPU (16-thread fallback when `libxeno_xnt_cuda.so` is unavailable).
pub fn decodeExpertToSlice(io: Io, xe: XntExpert, dst_bytes: []u8) !void {
    if (xe.method == .raw) {
        if (try xe.xnt_file.readPositionalAll(io, dst_bytes, xe.payload_file_off) != dst_bytes.len) return error.BadSafetensors;
        return;
    }
    const cpu_n = std.Thread.getCpuCount() catch 4;
    const n_threads = @max(1, @min(max_decode_threads, cpu_n));
    const use_threads = if (xe.offsets.len < 64) 1 else @min(n_threads, (xe.offsets.len + 63) / 64);
    var ctx: DecodeCtx = .{
        .io = io,
        .xnt_file = xe.xnt_file,
        .payload_file_off = xe.payload_file_off,
        .payload_len = xe.payload_len,
        .n_elems = xe.n_elems,
        .offsets = xe.offsets,
        .dst_bytes = dst_bytes,
    };
    if (use_threads <= 1) {
        ctx.worker();
    } else {
        var threads: [max_decode_threads]std.Thread = undefined;
        var spawned: usize = 0;
        for (1..use_threads) |_| {
            threads[spawned] = std.Thread.spawn(.{}, DecodeCtx.worker, .{&ctx}) catch break;
            spawned += 1;
        }
        ctx.worker();
        for (threads[0..spawned]) |th| th.join();
    }
    if (ctx.err) |err| return err;
}

pub fn xntPathAlloc(gpa: std.mem.Allocator, path: []const u8) ![]u8 {
    return std.fmt.allocPrint(gpa, "{s}.xnt", .{path});
}

pub fn parseDType(text: []const u8) ?st.DType {
    const names = .{
        .{ "bfloat16", .bf16 },      .{ "BF16", .bf16 },
        .{ "float32", .f32 },        .{ "F32", .f32 },
        .{ "float16", .f16 },        .{ "F16", .f16 },
        .{ "float64", .f64 },        .{ "F64", .f64 },
        .{ "int64", .i64 },          .{ "I64", .i64 },
        .{ "int32", .i32 },          .{ "I32", .i32 },
        .{ "int16", .i16 },          .{ "I16", .i16 },
        .{ "int8", .i8 },            .{ "I8", .i8 },
        .{ "uint64", .u64 },         .{ "U64", .u64 },
        .{ "uint32", .u32 },         .{ "U32", .u32 },
        .{ "uint16", .u16 },         .{ "U16", .u16 },
        .{ "uint8", .u8 },           .{ "U8", .u8 },
        .{ "bool", .bool },          .{ "BOOL", .bool },
        .{ "float8_e4m3fn", .f8_e4m3 }, .{ "F8_E4M3", .f8_e4m3 },
        .{ "float8_e5m2", .f8_e5m2 },   .{ "F8_E5M2", .f8_e5m2 },
        .{ "float8_e8m0", .f8_e8m0 },   .{ "F8_E8M0", .f8_e8m0 },
    };
    inline for (names) |n| if (std.mem.eql(u8, text, n[0])) return n[1];
    return null;
}

pub fn dtypeName(dt: st.DType) []const u8 {
    return switch (dt) {
        .bool => "BOOL",
        .u8 => "U8",
        .i8 => "I8",
        .u16 => "U16",
        .i16 => "I16",
        .f16 => "F16",
        .bf16 => "BF16",
        .u32 => "U32",
        .i32 => "I32",
        .f32 => "F32",
        .u64 => "U64",
        .i64 => "I64",
        .f64 => "F64",
        .f8_e4m3 => "F8_E4M3",
        .f8_e5m2 => "F8_E5M2",
        .f8_e8m0 => "F8_E8M0",
    };
}

const RangeDec = struct {
    low: u32 = 0,
    range: u32 = 0xFFFF_FFFF,
    code: u32 = 0,
    buf: []const u8,
    pos: usize = 0,

    inline fn init(in: []const u8) RangeDec {
        var rc: RangeDec = .{ .buf = in };
        inline for (0..4) |_| {
            const b: u32 = if (rc.pos < rc.buf.len) blk: {
                const v = rc.buf[rc.pos];
                rc.pos += 1;
                break :blk v;
            } else 0;
            rc.code = (rc.code << 8) | b;
        }
        return rc;
    }

    inline fn freq4096(rc: *RangeDec) u32 {
        rc.range >>= 12;
        if (rc.range == 0) return v7e_tot - 1;
        return (rc.code -% rc.low) / rc.range;
    }

    inline fn upd(rc: *RangeDec, cum: u32, freq: u32) void {
        rc.low +%= cum *% rc.range;
        rc.range *%= freq;
        while (((rc.low ^ (rc.low +% rc.range)) < rc_top) or
            (rc.range < rc_bot))
        {
            if ((rc.low ^ (rc.low +% rc.range)) >= rc_top) {
                rc.range = (0 -% rc.low) & (rc_bot - 1);
            }
            const b: u32 = if (rc.pos < rc.buf.len) blk: {
                const v = rc.buf[rc.pos];
                rc.pos += 1;
                break :blk v;
            } else 0;
            rc.code = (rc.code << 8) | b;
            rc.range <<= 8;
            rc.low <<= 8;
        }
    }
};

/// Zero-copy pointer unpacker matching `xeno_v7_dec_ptrs` in `xeno_cross_opt.h`.
pub inline fn decPtrs(lut16: *const [16]u8, nib: *const [block_elems / 2]u8, sm: *const [block_elems]u8, wo: *[block_elems]u16) void {
    if (comptime builtin.cpu.arch == .aarch64) {
        const v_lut: @Vector(16, u8) = lut16.*;
        const v_0f: @Vector(16, u8) = @splat(0x0F);
        const v_80: @Vector(8, u16) = @splat(0x0080);
        const v_7f: @Vector(8, u16) = @splat(0x007F);
        const v_s8: @Vector(8, u4) = @splat(8);
        const v_s7: @Vector(8, u4) = @splat(7);
        var i: usize = 0;
        while (i < block_elems) : (i += 32) {
            const nb: @Vector(16, u8) = nib[i / 2 ..][0..16].*;
            const lo_idx: @Vector(16, u8) = nb & v_0f;
            const hi_idx: @Vector(16, u8) = nb >> @as(@Vector(16, u3), @splat(4));
            const e_lo = asm ("tbl %[out].16b, { %[lut].16b }, %[idx].16b"
                : [out] "=w" (-> @Vector(16, u8)),
                : [lut] "w" (v_lut),
                  [idx] "w" (lo_idx),
            );
            const e_hi = asm ("tbl %[out].16b, { %[lut].16b }, %[idx].16b"
                : [out] "=w" (-> @Vector(16, u8)),
                : [lut] "w" (v_lut),
                  [idx] "w" (hi_idx),
            );
            const s_lo: @Vector(16, u8) = sm[i..][0..16].*;
            const s_hi: @Vector(16, u8) = sm[i + 16 ..][0..16].*;
            const e_lo_arr: [16]u8 = e_lo;
            const e_hi_arr: [16]u8 = e_hi;
            const s_lo_arr: [16]u8 = s_lo;
            const s_hi_arr: [16]u8 = s_hi;
            inline for (.{
                .{ e_lo_arr[0..8], s_lo_arr[0..8], 0 },
                .{ e_lo_arr[8..16], s_lo_arr[8..16], 8 },
                .{ e_hi_arr[0..8], s_hi_arr[0..8], 16 },
                .{ e_hi_arr[8..16], s_hi_arr[8..16], 24 },
            }) |chunk| {
                const ev: @Vector(8, u16) = @as(@Vector(8, u8), chunk[0].*);
                const sv: @Vector(8, u16) = @as(@Vector(8, u8), chunk[1].*);
                const outv: @Vector(8, u16) = ((sv & v_80) << v_s8) | (ev << v_s7) | (sv & v_7f);
                wo[i + chunk[2] ..][0..8].* = outv;
            }
        }
    } else {
        var i: usize = 0;
        while (i < block_elems) : (i += 32) {
            for (0..16) |p| {
                const nb = nib[i / 2 + p];
                const s0: u16 = sm[i + p];
                const s1: u16 = sm[i + 16 + p];
                const e0: u16 = lut16[nb & 15];
                const e1: u16 = lut16[nb >> 4];
                wo[i + p] = ((s0 & 0x80) << 8) | (e0 << 7) | (s0 & 0x7F);
                wo[i + 16 + p] = ((s1 & 0x80) << 8) | (e1 << 7) | (s1 & 0x7F);
            }
        }
    }
}

fn applyExceptions(ex_bytes: []const u8, n_exc: usize, sm: *const [block_elems]u8, wo: *[block_elems]u16) !void {
    if (ex_bytes.len < n_exc * 3) return error.BadXenoBlock;
    for (0..n_exc) |k| {
        const id = std.mem.readInt(u16, ex_bytes[k * 3 ..][0..2], .little);
        if (id >= block_elems) return error.BadXenoBlock;
        const exp_val: u16 = ex_bytes[k * 3 + 2];
        const s: u16 = sm[id];
        wo[id] = ((s & 0x80) << 8) | (exp_val << 7) | (s & 0x7F);
    }
}

fn buildSymTable(freqs: *const [16]u16, cum: *[17]u32, sym: *[v7e_tot]u8) !void {
    cum[0] = 0;
    for (0..16) |s| {
        cum[s + 1] = cum[s] + freqs[s];
    }
    if (cum[16] != v7e_tot) return error.BadXenoBlock;
    for (0..16) |s| {
        if (freqs[s] != 0) @memset(sym[cum[s]..cum[s + 1]], @intCast(s));
    }
}

/// Decodes one XENO v7/v7e/v7e4 block (modes 0, 1, 2, 3) into `wo`. Zero heap allocations.
pub fn decodeBlock(in: []const u8, wo: *[block_elems]u16) !void {
    if (in.len < 8) return error.BadXenoBlock;
    const mode = in[0];
    const total = std.mem.readInt(u32, in[4..8], .little);
    if (total < 8 or total > in.len) return error.BadXenoBlock;
    const p = in[8..total];

    switch (mode) {
        0 => {
            // XenoV7Hdr: lut16[16], n_exc u32, exc_off u32, total_bytes u32 = 28 bytes
            if (p.len < 28 + block_elems / 2 + block_elems) return error.BadXenoBlock;
            const lut16 = p[0..16];
            const n_exc = std.mem.readInt(u32, p[16..20], .little);
            const exc_off = std.mem.readInt(u32, p[20..24], .little);
            const nib = p[28..][0 .. block_elems / 2];
            const sm = p[28 + block_elems / 2 ..][0..block_elems];
            decPtrs(lut16, nib, sm, wo);
            if (n_exc > 0) {
                if (exc_off > p.len) return error.BadXenoBlock;
                try applyExceptions(p[exc_off..], n_exc, sm, wo);
            }
        },
        1 => {
            // XenoV7EHdr: lut16[16], n_exc u16, n u16, freqs[16] u16, rc_bytes u32, exc_off u32 = 60 bytes
            if (p.len < 60) return error.BadXenoBlock;
            const lut16 = p[0..16];
            const n_exc = std.mem.readInt(u16, p[16..18], .little);
            var freqs: [16]u16 = undefined;
            for (0..16) |s| freqs[s] = std.mem.readInt(u16, p[20 + s * 2 ..][0..2], .little);
            const rc_bytes = std.mem.readInt(u32, p[52..56], .little);
            const exc_off = std.mem.readInt(u32, p[56..60], .little);
            if (60 + @as(usize, rc_bytes) + block_elems > p.len) return error.BadXenoBlock;
            var cum: [17]u32 = undefined;
            var sym: [v7e_tot]u8 = undefined;
            try buildSymTable(&freqs, &cum, &sym);
            var rc = RangeDec.init(p[60..][0..rc_bytes]);
            var nib: [block_elems / 2]u8 = undefined;
            var i: usize = 0;
            while (i < block_elems) : (i += 2) {
                const v0 = rc.freq4096();
                const s0 = sym[@min(v0, v7e_tot - 1)];
                rc.upd(cum[s0], freqs[s0]);
                const v1 = rc.freq4096();
                const s1 = sym[@min(v1, v7e_tot - 1)];
                rc.upd(cum[s1], freqs[s1]);
                nib[i / 2] = s0 | (s1 << 4);
            }
            const sm = p[60 + rc_bytes ..][0..block_elems];
            decPtrs(lut16, &nib, sm, wo);
            if (n_exc > 0) {
                if (exc_off > p.len) return error.BadXenoBlock;
                try applyExceptions(p[exc_off..], n_exc, sm, wo);
            }
        },
        2 => {
            if (p.len < block_bytes) return error.BadXenoBlock;
            @memcpy(std.mem.sliceAsBytes(wo), p[0..block_bytes]);
        },
        3 => {
            // XenoV7E4Hdr: lut16[16], n_exc u16, n u16, freqs[16] u16, rc_bytes[4] u32, exc_off u32 = 72 bytes
            if (p.len < 72) return error.BadXenoBlock;
            const lut16 = p[0..16];
            const n_exc = std.mem.readInt(u16, p[16..18], .little);
            var freqs: [16]u16 = undefined;
            for (0..16) |s| freqs[s] = std.mem.readInt(u16, p[20 + s * 2 ..][0..2], .little);
            var rc_len: [v7e_ns]usize = undefined;
            var rc_sum: usize = 0;
            for (0..v7e_ns) |k| {
                rc_len[k] = std.mem.readInt(u32, p[52 + k * 4 ..][0..4], .little);
                rc_sum = std.math.add(usize, rc_sum, rc_len[k]) catch return error.BadXenoBlock;
            }
            const exc_off = std.mem.readInt(u32, p[68..72], .little);
            if (72 + rc_sum + block_elems > p.len) return error.BadXenoBlock;
            var cum: [17]u32 = undefined;
            var sym: [v7e_tot]u8 = undefined;
            try buildSymTable(&freqs, &cum, &sym);
            var pos: usize = 72;
            var r0 = RangeDec.init(p[pos..][0..rc_len[0]]);
            pos += rc_len[0];
            var r1 = RangeDec.init(p[pos..][0..rc_len[1]]);
            pos += rc_len[1];
            var r2 = RangeDec.init(p[pos..][0..rc_len[2]]);
            pos += rc_len[2];
            var r3 = RangeDec.init(p[pos..][0..rc_len[3]]);
            pos += rc_len[3];
            var nib: [block_elems / 2]u8 = undefined;
            for (0..block_elems / 4) |i| {
                const v0 = r0.freq4096();
                const v1 = r1.freq4096();
                const v2 = r2.freq4096();
                const v3 = r3.freq4096();
                const s0 = sym[@min(v0, v7e_tot - 1)];
                const s1 = sym[@min(v1, v7e_tot - 1)];
                const s2 = sym[@min(v2, v7e_tot - 1)];
                const s3 = sym[@min(v3, v7e_tot - 1)];
                r0.upd(cum[s0], freqs[s0]);
                r1.upd(cum[s1], freqs[s1]);
                r2.upd(cum[s2], freqs[s2]);
                r3.upd(cum[s3], freqs[s3]);
                nib[2 * i] = s0 | (s1 << 4);
                nib[2 * i + 1] = s2 | (s3 << 4);
            }
            const sm = p[pos..][0..block_elems];
            decPtrs(lut16, &nib, sm, wo);
            if (n_exc > 0) {
                if (exc_off > p.len) return error.BadXenoBlock;
                try applyExceptions(p[exc_off..], n_exc, sm, wo);
            }
        },
        else => return error.BadXenoBlock,
    }
}

const ParsedEntry = struct {
    name: []const u8,
    dtype: st.DType,
    rank: u8,
    shape: [st.max_rank]usize,
    raw_len: usize,
    method: Method,
    n_elems: u64,
    file_off: u64,
    payload_len: u64,
    stored_len: u64,
    off_len: u64,
    v_begin: usize,
    v_end: usize,
};

fn jsonU64(v: ?std.json.Value) !u64 {
    const x = v orelse return error.BadSafetensors;
    return switch (x) {
        .integer => |i| if (i >= 0) @intCast(i) else error.BadSafetensors,
        .number_string => |s| std.fmt.parseInt(u64, s, 10) catch error.BadSafetensors,
        else => error.BadSafetensors,
    };
}

fn jsonStr(v: ?std.json.Value) ![]const u8 {
    const x = v orelse return error.BadSafetensors;
    return if (x == .string) x.string else error.BadSafetensors;
}

const ParsedContainer = struct {
    entries: []ParsedEntry,
    virtual_data_len: usize,
    synth_header: []u8,
    file_size: u64,
};

fn parseContainer(arena: std.mem.Allocator, io: Io, file: Io.File, prefixes: []const []const u8) !ParsedContainer {
    const file_size = try file.length(io);
    if (file_size < 8) return error.BadSafetensors;
    var magic_hdr: [8]u8 = undefined;
    if (try file.readPositionalAll(io, &magic_hdr, 0) != 8) return error.BadSafetensors;
    if (!std.mem.eql(u8, magic_hdr[0..4], "XNT1")) return error.BadSafetensors;
    const hlen = std.mem.readInt(u32, magic_hdr[4..8], .little);
    if (hlen > max_header_bytes or @as(u64, hlen) > file_size - 8) return error.BadSafetensors;
    const body_off: u64 = 8 + @as(u64, hlen);
    const json_bytes = try arena.alloc(u8, hlen);
    if (try file.readPositionalAll(io, json_bytes, 8) != hlen) return error.BadSafetensors;
    const root = try std.json.parseFromSliceLeaky(std.json.Value, arena, json_bytes, .{});
    if (root != .object) return error.BadSafetensors;
    const arr_val = root.object.get("entries") orelse return error.BadSafetensors;
    if (arr_val != .array) return error.BadSafetensors;

    var list: std.ArrayList(ParsedEntry) = .empty;
    var cursor: usize = 0;

    var synth: Io.Writer.Allocating = .init(arena);
    try synth.writer.writeByte('{');
    var first = true;

    for (arr_val.array.items) |item| {
        if (item != .object) return error.BadSafetensors;
        const o = item.object;
        const name = try jsonStr(o.get("name"));
        const dt = parseDType(try jsonStr(o.get("dtype"))) orelse return error.UnsupportedDType;
        const shape_val = o.get("shape") orelse return error.BadSafetensors;
        if (shape_val != .array or shape_val.array.items.len > st.max_rank) return error.BadSafetensors;
        var shape: [st.max_rank]usize = @splat(1);
        var numel: usize = 1;
        for (shape_val.array.items, 0..) |dv, idx| {
            const d = std.math.cast(usize, try jsonU64(dv)) orelse return error.BadSafetensors;
            shape[idx] = d;
            numel = std.math.mul(usize, numel, d) catch return error.BadSafetensors;
        }
        const raw_len = std.math.mul(usize, numel, dt.size()) catch return error.BadSafetensors;
        const method_str = try jsonStr(o.get("method"));
        const method: Method = if (std.mem.eql(u8, method_str, "bf16"))
            .bf16
        else if (std.mem.eql(u8, method_str, "raw"))
            .raw
        else
            return error.BadSafetensors;
        const offset = try jsonU64(o.get("offset"));
        const stored_len = try jsonU64(o.get("stored_len"));
        const file_off = std.math.add(u64, body_off, offset) catch return error.BadSafetensors;
        if ((std.math.add(u64, file_off, stored_len) catch return error.BadSafetensors) > file_size) return error.BadSafetensors;

        var payload_len: u64 = stored_len;
        var off_len: u64 = 0;
        var n_elems: u64 = numel;
        if (method == .bf16) {
            payload_len = try jsonU64(o.get("payload_len"));
            n_elems = try jsonU64(o.get("n"));
            if (raw_len != (std.math.mul(u64, n_elems, 2) catch return error.BadSafetensors)) return error.BadSafetensors;
            const nblk = (n_elems + block_elems - 1) / block_elems;
            off_len = nblk * 8;
            if (stored_len < payload_len or stored_len - payload_len != off_len) return error.BadSafetensors;
        } else {
            if (stored_len != raw_len) return error.BadSafetensors;
        }

        // Deterministic 64-byte-aligned virtual layout across all entries.
        cursor = std.mem.alignForward(usize, cursor, 64);
        const v_begin = cursor;
        const v_end = std.math.add(usize, v_begin, raw_len) catch return error.BadSafetensors;
        cursor = v_end;

        if (!first) try synth.writer.writeByte(',');
        first = false;
        try synth.writer.print("\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ name, dtypeName(dt) });
        for (shape_val.array.items, 0..) |_, idx| {
            if (idx != 0) try synth.writer.writeByte(',');
            try synth.writer.print("{d}", .{shape[idx]});
        }
        try synth.writer.print("],\"data_offsets\":[{d},{d}]}}", .{ v_begin, v_end });

        if (prefixes.len > 0) {
            var matched = false;
            for (prefixes) |pf| {
                if (std.mem.startsWith(u8, name, pf)) {
                    matched = true;
                    break;
                }
            }
            if (!matched) continue;
        }
        try list.append(arena, .{
            .name = name,
            .dtype = dt,
            .rank = @intCast(shape_val.array.items.len),
            .shape = shape,
            .raw_len = raw_len,
            .method = method,
            .n_elems = n_elems,
            .file_off = file_off,
            .payload_len = payload_len,
            .stored_len = stored_len,
            .off_len = off_len,
            .v_begin = v_begin,
            .v_end = v_end,
        });
    }
    try synth.writer.writeByte('}');
    return .{
        .entries = try list.toOwnedSlice(arena),
        .virtual_data_len = cursor,
        .synth_header = synth.written(),
        .file_size = file_size,
    };
}

/// Fast header-only read of an `.xnt` file: zero decompression, returns deterministic 64-byte-aligned `Entry` ranges.
pub fn readMetadata(gpa: std.mem.Allocator, io: Io, xnt_path: []const u8) !st.Metadata {
    const file = try Io.Dir.cwd().openFile(io, xnt_path, .{});
    defer file.close(io);
    var arena: std.heap.ArenaAllocator = .init(gpa);
    errdefer arena.deinit();
    const pc = try parseContainer(arena.allocator(), io, file, &.{});
    var names: st.Header = .empty;
    for (pc.entries) |e| {
        try names.put(arena.allocator(), e.name, .{
            .dtype = e.dtype,
            .rank = e.rank,
            .shape = e.shape,
            .begin = e.v_begin,
            .end = e.v_end,
        });
    }
    const data_off = 8 + pc.synth_header.len;
    return .{
        .names = names,
        .data = data_off,
        .file_size = data_off + pc.virtual_data_len,
        .arena = arena,
    };
}

const DecodeCtx = struct {
    io: Io,
    xnt_file: Io.File,
    payload_file_off: u64,
    payload_len: u64,
    n_elems: u64,
    offsets: []const u64,
    dst_bytes: []u8,
    next_chunk: std.atomic.Value(usize) = .init(0),
    failed: std.atomic.Value(bool) = .init(false),
    err: ?anyerror = null,
    err_lock: std.atomic.Mutex = .unlocked,

    fn setErr(self: *DecodeCtx, e: anyerror) void {
        self.failed.store(true, .release);
        while (!self.err_lock.tryLock()) std.atomic.spinLoopHint();
        defer self.err_lock.unlock();
        if (self.err == null) self.err = e;
    }

    fn worker(self: *DecodeCtx) void {
        const nblk = self.offsets.len;
        const chunk_blk: usize = 64;
        const total_chunks = (nblk + chunk_blk - 1) / chunk_blk;
        var tmp_wo: [block_elems]u16 = undefined;
        var buf = std.heap.page_allocator.alloc(u8, 64 * 1024) catch |e| {
            self.setErr(e);
            return;
        };
        defer std.heap.page_allocator.free(buf);

        while (true) {
            if (self.failed.load(.acquire)) return;
            const c = self.next_chunk.fetchAdd(1, .monotonic);
            if (c >= total_chunks) return;
            const b0 = c * chunk_blk;
            const b1 = @min(nblk, b0 + chunk_blk);
            const rel_lo = self.offsets[b0];
            const rel_hi = if (b1 < nblk) self.offsets[b1] else self.payload_len;
            if (rel_hi < rel_lo or rel_hi > self.payload_len) {
                self.setErr(error.BadXenoBlock);
                return;
            }
            const span: usize = @intCast(rel_hi - rel_lo);
            if (span > buf.len) {
                std.heap.page_allocator.free(buf);
                buf = std.heap.page_allocator.alloc(u8, span) catch |e| {
                    self.setErr(e);
                    return;
                };
            }
            const nread = self.xnt_file.readPositionalAll(self.io, buf[0..span], self.payload_file_off + rel_lo) catch |e| {
                self.setErr(e);
                return;
            };
            if (nread != span) {
                self.setErr(error.BadXenoBlock);
                return;
            }
            for (b0..b1) |b| {
                const blo: usize = @intCast(self.offsets[b] - rel_lo);
                const bhi: usize = @intCast((if (b + 1 < nblk) self.offsets[b + 1] else self.payload_len) - rel_lo);
                if (bhi < blo or bhi > span) {
                    self.setErr(error.BadXenoBlock);
                    return;
                }
                decodeBlock(buf[blo..bhi], &tmp_wo) catch |e| {
                    self.setErr(e);
                    return;
                };
                const elem_off = b * block_elems;
                const copy_elems: usize = @intCast(@min(@as(u64, block_elems), self.n_elems - elem_off));
                const dst = self.dst_bytes[elem_off * 2 ..][0 .. copy_elems * 2];
                @memcpy(dst, std.mem.sliceAsBytes(tmp_wo[0..copy_elems]));
            }
        }
    }
};

fn readOffsets(arena: std.mem.Allocator, io: Io, file: Io.File, file_off: u64, off_len: u64) ![]u64 {
    const nblk: usize = @intCast(off_len / 8);
    const out = try arena.alloc(u64, nblk);
    const raw = std.mem.sliceAsBytes(out);
    if (try file.readPositionalAll(io, raw, file_off) != raw.len) return error.BadSafetensors;
    if (comptime builtin.cpu.arch.endian() != .little) {
        for (out) |*v| v.* = std.mem.littleToNative(u64, v.*);
    }
    return out;
}

fn linuxMemfdCreate() !std.posix.fd_t {
    const linux = std.os.linux;
    const rc = linux.memfd_create("tensorfold-xnt", linux.MFD.CLOEXEC);
    switch (linux.errno(rc)) {
        .SUCCESS => return @intCast(rc),
        else => return error.MemfdFailed,
    }
}

fn linuxFtruncate(fd: std.posix.fd_t, len: u64) !void {
    const linux = std.os.linux;
    const rc = linux.ftruncate(fd, @intCast(len));
    switch (linux.errno(rc)) {
        .SUCCESS => return,
        else => return error.MemfdFailed,
    }
}

fn linuxMmapShared(fd: std.posix.fd_t, len: usize) ![*]align(std.heap.page_size_min) u8 {
    const linux = std.os.linux;
    const rc = linux.mmap(null, len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .SHARED }, fd, 0);
    switch (linux.errno(rc)) {
        .SUCCESS => return @ptrFromInt(rc),
        else => return error.MemfdFailed,
    }
}

/// Opens an `.xnt` container as a sparse `memfd`-backed `safetensors.File`:
/// - Non-PLE matching tensors are decoded in parallel directly into the `memfd`.
/// - PLE `ngram_embedding` tensors stay untouched sparse holes (0 B physical RAM) with only `offsets[]` kept.
pub fn openFile(gpa: std.mem.Allocator, io: Io, virtual_path: []const u8, xnt_path: []const u8, prefixes: []const []const u8) !st.File {
    if (comptime builtin.os.tag != .linux) return error.UnsupportedPlatform;
    var xnt_file = try Io.Dir.cwd().openFile(io, xnt_path, .{});
    errdefer xnt_file.close(io);

    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const aa = arena.allocator();

    const pc = try parseContainer(aa, io, xnt_file, prefixes);
    const data_off = 8 + pc.synth_header.len;
    const total_len = std.math.add(usize, data_off, pc.virtual_data_len) catch return error.BadSafetensors;

    const mfd = try linuxMemfdCreate();
    errdefer _ = std.os.linux.close(mfd);
    try linuxFtruncate(mfd, total_len);
    const mem_ptr = try linuxMmapShared(mfd, total_len);
    errdefer _ = std.os.linux.munmap(mem_ptr, total_len);

    // Write synthesized safetensors header at offset 0.
    std.mem.writeInt(u64, mem_ptr[0..8], pc.synth_header.len, .little);
    @memcpy(mem_ptr[8..data_off], pc.synth_header);

    const cpu_n = std.Thread.getCpuCount() catch 4;
    const n_threads = @max(1, @min(max_decode_threads, cpu_n));

    var names: st.Header = .empty;
    var ple_list: std.ArrayList(XntPle) = .empty;
    var expert_list: std.ArrayList(XntExpert) = .empty;
    const defer_experts = !cpuOnlyEnabled();

    const PendingBf16 = struct {
        entry: ParsedEntry,
        offsets: []u64,
        dst: []u8,
    };
    var pending_bf16: std.ArrayList(PendingBf16) = .empty;
    var pending_blocks: u64 = 0;

    for (pc.entries) |e| {
        try names.put(aa, e.name, .{
            .dtype = e.dtype,
            .rank = e.rank,
            .shape = e.shape,
            .begin = e.v_begin,
            .end = e.v_end,
        });
        if (isPleTensor(e.name)) {
            if (e.method == .bf16) {
                const offsets = try readOffsets(aa, io, xnt_file, e.file_off + e.payload_len, e.off_len);
                try ple_list.append(aa, .{
                    .name = e.name,
                    .xnt_file = xnt_file,
                    .payload_file_off = e.file_off,
                    .payload_len = e.payload_len,
                    .n_elems = e.n_elems,
                    .offsets = offsets,
                });
            }
            // Leave sparse hole untouched (0 B physical RAM)!
            continue;
        }
        if (defer_experts and isExpertTensor(e.name) and e.dtype == .bf16) {
            const offsets = if (e.method == .bf16)
                try readOffsets(aa, io, xnt_file, e.file_off + e.payload_len, e.off_len)
            else
                &.{};
            try expert_list.append(aa, .{
                .name = e.name,
                .method = e.method,
                .xnt_file = xnt_file,
                .payload_file_off = e.file_off,
                .payload_len = e.payload_len,
                .n_elems = e.n_elems,
                .offsets = offsets,
            });
            // Leave routed expert tensor as an untouched 0 B sparse hole in the memfd!
            // `cuda_bf16_experts_load.zig` decodes+quantizes+packs directly on GPU via libxeno_xnt_cuda.so.
            continue;
        }
        if (e.raw_len == 0) continue;
        const dst = mem_ptr[data_off + e.v_begin .. data_off + e.v_end];
        switch (e.method) {
            .raw => {
                if (try xnt_file.readPositionalAll(io, dst, e.file_off) != e.raw_len) return error.BadSafetensors;
            },
            .bf16 => {
                const offsets = try readOffsets(aa, io, xnt_file, e.file_off + e.payload_len, e.off_len);
                try pending_bf16.append(aa, .{
                    .entry = e,
                    .offsets = offsets,
                    .dst = dst,
                });
                pending_blocks += offsets.len;
            },
        }
    }

    if (pending_bf16.items.len > 0) {
        var gpu_done = false;
        if (pending_blocks >= 64) {
            if (getGpuBatchDecodeFn(gpa, io)) |dec_fn| {
                const spans = try gpa.alloc(XntTensorSpan, pending_bf16.items.len);
                defer gpa.free(spans);
                for (pending_bf16.items, 0..) |pb, i| {
                    spans[i] = .{
                        .payload_file_off = pb.entry.file_off,
                        .payload_len = pb.entry.payload_len,
                        .offsets = pb.offsets.ptr,
                        .n_blocks = @intCast(pb.offsets.len),
                        .n_elems = pb.entry.n_elems,
                        .h_out_bf16 = @ptrCast(@alignCast(pb.dst.ptr)),
                    };
                }
                if (dec_fn(@intCast(xnt_file.handle), spans.ptr, @intCast(spans.len)) == 0) {
                    gpu_done = true;
                }
            }
        }
        if (!gpu_done) {
            for (pending_bf16.items) |pb| {
                const use_threads = if (pb.offsets.len < 64) 1 else @min(n_threads, (pb.offsets.len + 63) / 64);
                var ctx: DecodeCtx = .{
                    .io = io,
                    .xnt_file = xnt_file,
                    .payload_file_off = pb.entry.file_off,
                    .payload_len = pb.entry.payload_len,
                    .n_elems = pb.entry.n_elems,
                    .offsets = pb.offsets,
                    .dst_bytes = pb.dst,
                };
                if (use_threads <= 1) {
                    ctx.worker();
                } else {
                    var threads: [max_decode_threads]std.Thread = undefined;
                    var spawned: usize = 0;
                    for (1..use_threads) |_| {
                        threads[spawned] = std.Thread.spawn(.{}, DecodeCtx.worker, .{&ctx}) catch break;
                        spawned += 1;
                    }
                    ctx.worker();
                    for (threads[0..spawned]) |th| th.join();
                }
                if (ctx.err) |err| return err;
            }
        }
        for (pending_bf16.items) |pb| aa.free(pb.offsets);
        pending_bf16.deinit(aa);
    }

    const state = try aa.create(State);
    state.* = .{
        .xnt_file = xnt_file,
        .mem_ptr = mem_ptr,
        .mem_len = total_len,
        .ple_entries = try ple_list.toOwnedSlice(aa),
        .expert_entries = try expert_list.toOwnedSlice(aa),
    };
    const own = try aa.dupeSentinel(u8, virtual_path, 0);
    return .{
        .path = own,
        .file = .{ .handle = mfd, .flags = .{ .nonblocking = false } },
        .map = .{
            .file = .{ .handle = mfd, .flags = .{ .nonblocking = false } },
            .offset = 0,
            .memory = mem_ptr[0..total_len],
            .section = null,
        },
        .data = data_off,
        .names = names,
        .arena = arena,
        .xnt = state,
    };
}

test "decodeBlock round-trips raw mode 2 and rejects truncated headers" {
    var raw: [8 + block_bytes]u8 = undefined;
    raw[0] = 2;
    raw[1] = 0;
    raw[2] = 0;
    raw[3] = 0;
    std.mem.writeInt(u32, raw[4..8], @intCast(raw.len), .little);
    for (0..block_elems) |i| {
        std.mem.writeInt(u16, raw[8 + i * 2 ..][0..2], @truncate(i *% 37 +% 0x3C00), .little);
    }
    var out: [block_elems]u16 = undefined;
    try decodeBlock(&raw, &out);
    for (0..block_elems) |i| {
        try std.testing.expectEqual(@as(u16, @truncate(i *% 37 +% 0x3C00)), out[i]);
    }
    try std.testing.expectError(error.BadXenoBlock, decodeBlock(raw[0..7], &out));
    try std.testing.expectError(error.BadXenoBlock, decodeBlock(raw[0..100], &out));
}

test "XNT1 parseDType maps HF and safetensors names" {
    try std.testing.expectEqual(@as(?st.DType, .bf16), parseDType("bfloat16"));
    try std.testing.expectEqual(@as(?st.DType, .bf16), parseDType("BF16"));
    try std.testing.expectEqual(@as(?st.DType, .f32), parseDType("float32"));
    try std.testing.expectEqual(@as(?st.DType, .f16), parseDType("float16"));
    try std.testing.expectEqual(@as(?st.DType, .i64), parseDType("int64"));
    try std.testing.expectEqual(@as(?st.DType, .i32), parseDType("int32"));
    try std.testing.expectEqual(@as(?st.DType, .u8), parseDType("uint8"));
    try std.testing.expectEqual(@as(?st.DType, .bool), parseDType("bool"));
    try std.testing.expectEqual(@as(?st.DType, null), parseDType("bogus"));
}

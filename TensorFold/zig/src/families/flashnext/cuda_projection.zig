//! Owned affine or native lane projections; packed device views borrow these exact buffers.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");

pub const Projection = struct {
    w: cuda.DeviceBuffer,
    s: cuda.DeviceBuffer,
    b: cuda.DeviceBuffer,
    n: usize,
    k: usize,
    native: ?cuda.qmmf.Weight = null,

    pub fn free(self: *Projection) void {
        self.w.free();
        self.s.free();
        self.b.free();
    }

    pub fn empty(d: *const cuda.Driver) Projection {
        const z: cuda.DeviceBuffer = .{ .d = d, .ptr = 0, .len = 0 };
        return .{ .w = z, .s = z, .b = z, .n = 0, .k = 0 };
    }
};

/// Repack the checkpoint's BF16 bits without rounding or widening the resident weight.
pub fn dense(gpa: std.mem.Allocator, driver: *const cuda.Driver, t: core.safetensors.Tensor) !Projection {
    if (t.rank != 2 or t.dtype != .bf16 or t.dim(0) == 0 or t.dim(1) == 0 or t.dim(1) % 64 != 0)
        return error.UnexpectedTensor;
    const n = t.dim(0);
    const k = t.dim(1);
    const count = try std.math.mul(usize, n, k);
    if (t.bytes.len != try std.math.mul(usize, count, 2)) return error.UnexpectedTensor;
    const input = try gpa.alloc(u16, count);
    defer gpa.free(input);
    for (input, 0..) |*v, i| v.* = std.mem.readInt(u16, t.bytes[i * 2 ..][0..2], .little);
    const tiled = try gpa.alloc(u16, cuda.nvfp4.padded(n) * k);
    defer gpa.free(tiled);
    cuda.qmmf.packBf16(tiled, input, n, k);
    var p = Projection.empty(driver);
    p.w = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(tiled));
    p.n = n;
    p.k = k;
    p.native = cuda.modelopt.bf16Weight(p.w.ptr, n, k);
    return p;
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn f32ToE4M3(val: f32) u8 {
    const bits: u32 = @bitCast(val);
    const sign: u8 = @intCast((bits >> 24) & 0x80);
    const abs_val = @abs(val);
    if (abs_val >= 448.0) return sign | 0x7E;
    if (abs_val < 0.0009765625) return sign;
    if (abs_val < 0.015625) {
        const m: u32 = @intFromFloat(@round(abs_val * 512.0));
        return sign | @as(u8, @intCast(@min(m, 8)));
    }
    const abits = bits & 0x7FFFFFFF;
    const exp_f32: i32 = @as(i32, @intCast(abits >> 23)) - 127;
    const mant = abits & 0x7FFFFF;
    const lsb = (mant >> 20) & 1;
    const round_inc: u32 = if ((mant & 0xFFFFF) > 0x80000 or ((mant & 0xFFFFF) == 0x80000 and lsb == 1)) 1 else 0;
    const rounded = ((@as(u32, @intCast(exp_f32 + 7)) << 3) | (mant >> 20)) + round_inc;
    return sign | @as(u8, @intCast(@min(rounded, 0x7E)));
}

/// Quantize a BF16 [n, k] projection at load time to per-64-element E4M3 (FP8G) with FP32 scales.
pub fn denseFp8g(gpa: std.mem.Allocator, driver: *const cuda.Driver, t: core.safetensors.Tensor) !Projection {
    if (t.rank != 2 or t.dtype != .bf16 or t.dim(0) == 0 or t.dim(1) == 0 or t.dim(1) % 64 != 0)
        return error.UnexpectedTensor;
    const n = t.dim(0);
    const k = t.dim(1);
    const count = try std.math.mul(usize, n, k);
    if (t.bytes.len != try std.math.mul(usize, count, 2)) return error.UnexpectedTensor;
    const npad = cuda.fp8.padded(n);
    const kg = k / 64;
    const raw_codes = try gpa.alloc(u8, count);
    defer gpa.free(raw_codes);
    const scales = try gpa.alloc(f32, npad * kg);
    defer gpa.free(scales);
    @memset(scales, 1.0);
    for (0..n) |r| {
        const tile = r / 64;
        const c = r % 64;
        for (0..kg) |g| {
            const base = r * k + g * 64;
            var amax: f32 = 0.0;
            var vals: [64]f32 = undefined;
            for (0..64) |i| {
                const v = bf16ToF32(std.mem.readInt(u16, t.bytes[(base + i) * 2 ..][0..2], .little));
                vals[i] = v;
                const av = @abs(v);
                if (av > amax) amax = av;
            }
            const sc: f32 = if (amax > 0.0) amax / 448.0 else 1.0;
            const inv: f32 = if (amax > 0.0) 448.0 / amax else 0.0;
            scales[(tile * kg + g) * 64 + c] = sc;
            for (0..64) |i| raw_codes[base + i] = f32ToE4M3(vals[i] * inv);
        }
    }
    const codes = try gpa.alloc(u8, npad * k);
    defer gpa.free(codes);
    cuda.fp8.packCodes(codes, raw_codes, n, k);
    var p = Projection.empty(driver);
    p.w = try cuda.DeviceBuffer.fromHost(driver, codes);
    errdefer p.w.free();
    p.s = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(scales));
    p.n = n;
    p.k = k;
    p.native = cuda.fp8.weight(p.w.ptr, p.s.ptr, n, k);
    return p;
}

/// E4M3 codes and UE8M0 group-32 scales are permuted only; calibration metadata is not applied as another scale.
pub fn mxfp8(gpa: std.mem.Allocator, driver: *const cuda.Driver, w: core.safetensors.Tensor, s: core.safetensors.Tensor) !Projection {
    if (w.rank != 2 or w.dtype != .f8_e4m3 or w.dim(0) == 0 or w.dim(1) == 0 or w.dim(1) % 64 != 0)
        return error.UnexpectedTensor;
    const n = w.dim(0);
    const k = w.dim(1);
    const count = try std.math.mul(usize, n, k);
    if (w.bytes.len != count or !s.is(.u8, &.{ n, k / 32 }) or s.bytes.len != count / 32)
        return error.UnexpectedTensor;
    const codes = try gpa.alloc(u8, cuda.mxfp8.padded(n) * k);
    defer gpa.free(codes);
    const scales = try gpa.alloc(u8, codes.len / 32);
    defer gpa.free(scales);
    cuda.mxfp8.packCodes(codes, w.bytes, n, k);
    cuda.mxfp8.packScales(scales, s.bytes, n, k);
    var p = Projection.empty(driver);
    p.w = try cuda.DeviceBuffer.fromHost(driver, codes);
    errdefer p.w.free();
    p.s = try cuda.DeviceBuffer.fromHost(driver, scales);
    p.n = n;
    p.k = k;
    p.native = cuda.mxfp8.weight(p.w.ptr, p.s.ptr, n, k);
    return p;
}

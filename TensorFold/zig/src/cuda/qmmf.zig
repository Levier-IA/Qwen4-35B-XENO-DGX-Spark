//! The lane matmul (qmmf.cu) for FP4, FP8, MXFP8, FP8G and BF16 weights, with its kernel, tile and slices.
const std = @import("std");
const driver = @import("driver.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");
const abi = @import("abi.zig");
const memory = @import("memory.zig");
const Driver = driver.Driver;
const DeviceBuffer = memory.DeviceBuffer;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

pub const group = 64; // inputs a kernel stage reads
pub const fused_rows = 256; // rows from which a projection's K slices meet in one block (linear.py FUSED_ROWS)
const bn = 64;
const threads = 128; // WM 1 x WN 4 warps

/// The packed formats (qmmf.cu Mode): FP4 with e4m3 scales a 16, e4m3 with one scale or fp32 a 64, and bf16.
pub const Mode = enum(u3) { fp4 = 0, fp8 = 1, mxfp8 = 2, fp8g = 3, bf16 = 4 };

const modes = [_]Mode{ .fp4, .fp8, .mxfp8, .fp8g, .bf16 };

fn modeIndex(mode: Mode) usize {
    return std.mem.indexOfScalar(Mode, &modes, mode).?;
}

/// The dynamic shared bytes of a BM-row tile (qmmf.cu Tile<MODE, BM, 64, 1, 4, 4>::SMEM).
pub fn sharedBytes(mode: Mode, bm: u32) u32 {
    const w: u32 = switch (mode) {
        .fp4 => bn * group / 2,
        .fp8, .mxfp8, .fp8g => bn * group,
        .bf16 => bn * group * 2,
    };
    const s: u32 = if (mode == .fp4 or mode == .fp8g) bn * 4 else if (mode == .mxfp8) bn * 2 else 0;
    const stage = (bm * group * 2 + w + s + 127) / 128 * 128;
    const partials = (bm / 16) * 2 * 4 * threads * 4;
    return @max(4 * stage, partials);
}

/// K slices for an (n, k) weight, from the shape alone so a row's bits never depend on the row count (qmm.split_k).
pub fn splitK(n: usize, k: usize) u32 {
    const tiles = (n + bn - 1) / bn;
    const groups = k / group;
    var sk: usize = 1;
    while (sk < 8 and tiles * sk < 192 and groups % (sk * 2) == 0 and groups / (sk * 2) >= 8) sk *= 2;
    return @intCast(sk);
}

/// The row tile: 16 or 32 rows, else 64-row tiles side by side (qmm.bucket).
pub fn bucket(m: usize) u32 {
    return if (m <= 16) 16 else if (m <= 32) 32 else 64;
}

/// A packed projection on the device: codes or words, scale tiles, the tensor scale, its shape, its input scale (act).
pub const Weight = struct { mode: Mode, codes: u64, scales: u64, scale: f32 = 1.0, n: u32, k: u32, npad: u32, act: f32 = 0, sk: u32 = 0 };

pub const Many = @import("qmmf_many.zig").Many;
/// Whether matmulMany takes `parts` in one grouped launch rather than one matmulOut each.
pub const manyEligible = @import("qmmf_many.zig").eligible;
/// `w` with its K slices pinned to `sk`: 1, 2, 4 or 8, dividing its groups and leaving at least 8 a slice.
pub fn pinned(w: Weight, sk: u32) error{BadSplit}!Weight {
    const groups = w.k / group;
    if (sk == 0 or sk > 8 or sk & (sk - 1) != 0 or groups % sk != 0 or (sk != 1 and groups / sk < 8)) return error.BadSplit;
    var out = w;
    out.sk = sk;
    return out;
}

/// The base tile and slice meeting from shapes alone; Lane may enlarge a BF16 prompt tile on sm_12x.
pub const Plan = struct { bm: u32, sk: u32, fused: bool, cluster: bool, reduce: bool };

pub fn plan(m: usize, n: usize, k: usize, clusters: bool) Plan {
    return planSlices(m, splitK(n, k), clusters);
}

/// A packed weight's K slices: its pinned ones if any, else its shape's. Every kernel that slices `w` takes these.
pub fn slices(w: Weight) u32 {
    return if (w.sk != 0) w.sk else splitK(w.n, w.k);
}

/// plan() for a packed weight, on slices(w).
pub fn planFor(m: usize, w: Weight, clusters: bool) Plan {
    return planSlices(m, slices(w), clusters);
}

fn planSlices(m: usize, sk: u32, clusters: bool) Plan {
    const fused = sk > 1 and m >= fused_rows;
    const cluster = !fused and sk > 1 and sk <= 8 and clusters;
    return .{ .bm = if (fused) 64 else bucket(m), .sk = sk, .fused = fused, .cluster = cluster, .reduce = !fused and sk > 1 and !cluster };
}

/// qmmf.cu's instance names, per mode: row tiles 16, 32, 64 (each plain, then with a cluster), then the fused kernel.
fn symbol(
    comptime mode: Mode,
    comptime bm: u32,
    comptime cluster: bool,
    comptime fused: bool,
    comptime wide: bool,
) [:0]const u8 {
    const name = "_ZN7tf_qmmf11qmmf_kernelILi{d}ELi{d}ELi64ELi1ELi4ELi4ELb{d}ELb{d}ELb{d}" ++
        "EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii";
    const flags = .{ @intFromBool(wide), @intFromBool(cluster), @intFromBool(fused) };
    return std.fmt.comptimePrint(name, .{ @backingInt(mode), bm, flags[0], flags[1], flags[2] });
}

/// The 16-row tile at 32 columns a block (MXFP8 and BF16): plain, then with a cluster.
pub fn halfSymbol(comptime mode: Mode, comptime cluster: bool, comptime wide: bool) [:0]const u8 {
    const name = "_ZN7tf_qmmf11qmmf_kernelILi{d}ELi16ELi32ELi1ELi4ELi4ELb{d}ELb{d}ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii";
    return std.fmt.comptimePrint(name, .{ @backingInt(mode), @intFromBool(wide), @intFromBool(cluster) });
}

/// The 32-row tile at 32 columns a block (BF16 and FP8G, for high-SM M=17..32 decode/verify): plain, then cluster.
pub fn half32Symbol(comptime mode: Mode, comptime cluster: bool, comptime wide: bool) [:0]const u8 {
    const name = "_ZN7tf_qmmf11qmmf_kernelILi{d}ELi32ELi32ELi1ELi4ELi4ELb{d}ELb{d}ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii";
    return std.fmt.comptimePrint(name, .{ @backingInt(mode), @intFromBool(wide), @intFromBool(cluster) });
}

/// Dynamic shared bytes of the half tile: a stage holds half the weights (and scales) of the 64-column tile's.
pub fn halfShared(mode: Mode) u32 {
    const w: u32 = if (mode == .bf16) 32 * group * 2 else if (mode == .fp4) 32 * group / 2 else 32 * group;
    const s: u32 = if (mode == .mxfp8) 32 * 2 else if (mode == .fp4 or mode == .fp8g) 32 * 4 else 0;
    const stage = (16 * group * 2 + w + s + 127) / 128 * 128;
    const partials = 1 * 1 * 4 * threads * 4;
    return @max(4 * stage, partials);
}

pub fn quarterSharedBmS(mode: Mode, bm: u32, stages: u32, wm: u32) u32 {
    const w: u32 = if (mode == .bf16) 16 * group * 2 else 16 * group;
    const s: u32 = if (mode == .fp8g) 16 * 4 else 0;
    const stage = (bm * group * 2 + w + s + 127) / 128 * 128;
    const th: u32 = wm * 64;
    const mt: u32 = bm / (wm * 16);
    const partials = mt * 1 * 4 * th * 4;
    return @max(stages * stage, partials);
}

pub fn quarterSharedBm(mode: Mode, bm: u32) u32 {
    return quarterSharedBmS(mode, bm, 4, bm / 16);
}

pub fn quarterShared(mode: Mode) u32 {
    return quarterSharedBm(mode, 16);
}

pub fn halfSharedBm(mode: Mode, bm: u32, stages: u32) u32 {
    const w: u32 = if (mode == .bf16) 32 * group * 2 else 32 * group;
    const s: u32 = if (mode == .fp8g) 32 * 4 else 0;
    const stage = (bm * group * 2 + w + s + 127) / 128 * 128;
    const mt: u32 = bm / 32;
    const partials = mt * 1 * 4 * 256 * 4;
    return @max(stages * stage, partials);
}

pub fn halfShared64(mode: Mode, stages: u32) u32 {
    return halfSharedBm(mode, 64, stages);
}

pub fn halfShared32(mode: Mode) u32 {
    const w: u32 = if (mode == .bf16) 32 * group * 2 else if (mode == .fp4) 32 * group / 2 else 32 * group;
    const s: u32 = if (mode == .mxfp8) 32 * 2 else if (mode == .fp4 or mode == .fp8g) 32 * 4 else 0;
    const stage = (32 * group * 2 + w + s + 127) / 128 * 128;
    const partials = 2 * 1 * 4 * threads * 4;
    return @max(4 * stage, partials);
}

/// MXFP8/BF16 decode calls take half tiles below this many 64-column blocks (TF_QMMF_HALF_BELOW; 0 never): same sums.
pub const half_below_default: usize = 96;

fn halfBelow() !usize {
    return @import("sys").environment.read(usize, "TF_QMMF_HALF_BELOW", half_below_default);
}

pub fn halfModeIndex(mode: Mode) ?usize {
    return switch (mode) {
        .mxfp8 => 0,
        .bf16 => 1,
        else => null,
    };
}

pub fn fuseModeIndex(mode: Mode) ?usize {
    return switch (mode) {
        .mxfp8 => 0,
        .bf16 => 1,
        .fp8g => 2,
        else => null,
    };
}

pub const reduce_symbols = [2][:0]const u8{
    "_ZN7tf_qmmf13reduce_kernelILb0EEEvPKfPvxif",
    "_ZN7tf_qmmf13reduce_kernelILb1EEEvPKfPvxif",
};
const row_tiles = [_]u32{ 16, 32, 64 };

/// What a call writes: bf16 rows, or the fp32 sums unrounded (a tensor-parallel rank's partial rows).
pub const Out = enum { bf16, f32 };

fn loadTiles(mod: Module, comptime mode: Mode, comptime wide: bool) ![7]Function {
    var set: [7]Function = undefined;
    inline for (row_tiles, 0..) |bm, ti| inline for (.{ false, true }, 0..) |cl, ci| {
        const f = try mod.function(symbol(mode, bm, cl, false, wide));
        try f.allowDynamicShared(sharedBytes(mode, bm));
        set[ti * 2 + ci] = f;
    };
    set[6] = try mod.function(symbol(mode, 64, false, true, wide));
    try set[6].allowDynamicShared(sharedBytes(mode, 64));
    return set;
}

/// BF16 prompt tile: 128x128, eight warps, three 32 KiB stages and one barrier per stage.
pub const prompt_shared: u32 = 3 * (128 + 128) * group * 2 + 128;
pub const prompt_rows: usize = 512;
pub const prompt_k32_shared: u32 = 3 * (128 + 128) * 32 * 2;
pub const prompt_fp8g_shared: u32 = 50688;
pub const prompt_fp8g_q32_shared: u32 = 19584;
pub const prompt_fp8g_q32x128_shared: u32 = 32640;
pub const prompt_fp8g_q_shared: u32 = 39168;
pub const prompt_fp8g_q96x64_shared: u32 = 32640;
pub const prompt_fp8g_q128_shared: u32 = 69632;
pub const prompt_fp8g_rows: usize = 128;
pub const mid_fp8g_rows: usize = 24;
pub const fp8_q_cap: usize = 64 * 1024 * 1024; // covers up to M=6144, K=8192 or M=12288, K=4096 (codes + scales)

pub fn promptK32Symbol(comptime out: Out) [:0]const u8 {
    return std.fmt.comptimePrint("_ZN7tf_qmmf22qmmf_prompt_k32_kernelILb{d}EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .{@intFromBool(out == .f32)});
}

/// The prompt tile's blocks: its K slices meet inside a block, so one block per 128 x 128 output tile.
pub fn promptBlocks(m: usize, n: usize) usize {
    return (m + 127) / 128 * ((n + 127) / 128);
}

pub fn promptSymbol(comptime out: Out, comptime fused: bool) [:0]const u8 {
    return std.fmt.comptimePrint("_ZN7tf_qmmf11qmmf_kernelILi4ELi128ELi128ELi2ELi4ELi3ELb{d}ELb0ELb{d}EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .{ @intFromBool(out == .f32), @intFromBool(fused) });
}

/// Only large BF16 grids use the prompt tile; the packed allocation contains complete 128-column tiles.
pub fn promptEligible(m: usize, w: Weight) bool {
    return m >= prompt_rows and w.mode == .bf16 and w.n >= 128 and
        (w.k >= 512 or (w.n == 10240 and w.k == 320) or (w.n == 8192 and w.k == 256)) and w.npad % 128 == 0;
}

pub const Lane = struct {
    mod: Module,
    fns: [modes.len][7]Function, // per mode: lane16, lane16c, lane32, lane32c, lane64, lane64c, fused
    f32_fns: [modes.len][7]Function,
    reduce: [2]Function, // by Out
    half: [2][2][2]Function, // by halfModeIndex, Out, then plain / cluster
    half_n: ?@import("qmmf_half.zig").Set = null, // TF_QMMF_HALF_BN: FP4, FP8 and FP8G half tiles too
    half32: [2][2][2]?Function = @splat(@splat(@splat(null))), // [bf16, fp8g][Out][cluster]: BM=32 BN=32 for high-SM M=17..32
    half64_c: [2][2]?Function = @splat(@splat(null)), // [bf16, fp8g][Out]: BM=64 BN=32 STAGES=3 cluster for high-SM M=33..64 (1x W!)
    half96_c: [2][2]?Function = @splat(@splat(null)), // [bf16, fp8g][Out]: BM=96 BN=32 STAGES=3 cluster for high-SM M=65..96 (1x W!)
    half96_s2_c: [2]?Function = @splat(null), // [Out]: FP8G BM=96 BN=32 STAGES=2 (28.9 KiB -> 3 CTAs/SM = 564 CTAs, kills 388/400 Wave-2 spill!)
    half_below: usize = half_below_default,
    shared_down: [4]Function = undefined,
    shared_down_fp8g: [4]Function = undefined,
    hc_act: [2][5]?Function = @splat(@splat(null)), // [bf16, fp8g][16h, 16, 32h, 32, 64]
    hc_act_q: [2][4]?Function = @splat(@splat(null)), // [bf16, fp8g][16q, 32q, 64q, 96q] BN=16, WN=2: 136 CTAs, 1x W on TP4 M=1..96!
    hc_act_64h: [2]?Function = @splat(null), // [bf16, fp8g] BM=64, BN=32, WM=2, WN=4: 144 CTAs, 2x W on TP4 M=65..128!
    swiglu: [2][3]?Function = @splat(@splat(null)), // [bf16, fp8g][16, 32, 64]
    /// Output columns from which this lane fuses a split-K cluster call; 0 keeps its original schedule.
    fuse_split_n: usize = 0,
    fuse_s: [3][2][2]Function = undefined, // by fuseModeIndex, Out, row tile 16 then 32: the fused form at decode rows
    fuse_s_half_fp8g: [2]Function = undefined, // Out: FP8G BM=16 BN=32 FUSE=true (64 blocks for N=2048 on 48 SMs)
    many: [6]Function = undefined,
    prompt: ?[2][2]Function = null, // Out, then plain / fused; loadPrompt() fills it on sm_12x
    prompt_k32: ?[2]Function = null, // Out; unsplit BF16 prompt calls, loadPrompt() fills it on sm_12x
    prompt_fp8g: ?[2]Function = null, // Out; W8A8 FP8G 64x128 prompt calls, loadPrompt() fills it on sm_12x
    prompt_fp8g_q32: ?[2]Function = null, // Out; pre-quantized W8A8 FP8G 32x64 mid-M / narrow-N/K calls (4 blks/SM)
    prompt_fp8g_q32_swiglu: ?Function = null, // pre-quantized W8A8 FP8G 32x64 fused interleaved SwiGLU
    prompt_fp8g_q32x128_swiglu_q: ?Function = null, // producer-packed 1x64 kin() E4M3 32x128 SwiGLU (272 CTAs = 100% TP4 SMs!)
    prompt_fp8g_q_swiglu: ?Function = null, // pre-quantized W8A8 FP8G 64x128 fused interleaved SwiGLU
    prompt_fp8g_q_swiglu_q: ?Function = null, // producer-packed 1x64 kin() E4M3 64x128 SwiGLU
    prompt_fp8g_q128_swiglu: ?Function = null, // pre-quantized W8A8 FP8G 128x128 fused interleaved SwiGLU (4x less weight BW)
    prompt_fp8g_q: ?[2]Function = null, // Out; pre-quantized W8A8 FP8G 64x128 prompt calls
    prompt_fp8g_q96x64: ?[2]Function = null, // Out; pre-quantized W8A8 FP8G 96x64 (CONC_8 lm_head 86% wave fill!)
    prompt_fp8g_q128: ?[2]Function = null, // Out; pre-quantized W8A8 FP8G 128x128 prompt calls (512t, 4-stage, full hoist)
    prompt_fp8g_q32_f32_w: ?Function = null, // row-weighted F32 shared_down epilogue (q32)
    prompt_fp8g_q_f32_w: ?Function = null, // row-weighted F32 shared_down epilogue (q64)
    prompt_fp8g_q128_f32_w: ?Function = null, // row-weighted F32 shared_down epilogue (q128)
    fp8g_64_s3_c: [2]?Function = .{ null, null }, // 3-stage 37.6 KiB FP8G 64x64 cluster (2 CTAs/SM -> kills M=33..64 tail cliff!)
    bf16_64_s3_c: [2]?Function = .{ null, null }, // 3-stage 49.2 KiB BF16 64x64 cluster (2 CTAs/SM -> kills M=33..64 BF16 tail cliff!)
    quant_fp8g: ?Function = null, // BF16 [M, K] -> E4M3 [M, K] + FP32 [K/64, M]
    quant_fp8g_dual: ?Function = null, // Dual 1x64 kin() + 1x128 raw E4M3 in 1 read pass over s.mixed!
    fp8_q: ?DeviceBuffer = null, // scratch for pre-quantized prompt activations
    prompt_sms: usize = 0, // the device's SMs: the tile runs when its blocks fill more than half of them
    clusters: bool, // sm_90 on: slices meet in a cluster's shared memory
    pdl: bool = false, // decode launches dependent (qmmf_kernel waits after its weight loads); weights fixed after load

    pub fn load(d: *const Driver, capability_major: u32) !Lane {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.qmmf);
        errdefer mod.unload();
        var l: Lane = .{
            .mod = mod,
            .fns = undefined,
            .f32_fns = undefined,
            .reduce = undefined,
            .half = undefined,
            .clusters = capability_major >= 9,
        };
        inline for (modes, 0..) |mode, mi| {
            l.fns[mi] = try loadTiles(mod, mode, false);
            l.f32_fns[mi] = try loadTiles(mod, mode, true);
        }
        for (&l.reduce, reduce_symbols) |*f, name| f.* = try mod.function(name);
        inline for (.{ Mode.mxfp8, Mode.bf16 }, 0..) |mode, mi| inline for (.{ false, true }, 0..) |wide, oi| inline for (.{ false, true }, 0..) |cl, ci| {
            const f = try mod.function(halfSymbol(mode, cl, wide));
            try f.allowDynamicShared(halfShared(mode));
            l.half[mi][oi][ci] = f;
        };
        for (@import("qmmf_shared.zig").symbols, &l.shared_down) |name, *f| {
            f.* = try mod.function(name);
            try f.allowDynamicShared(sharedBytes(.bf16, 64));
        }
        for (@import("qmmf_shared.zig").fp8g_symbols, &l.shared_down_fp8g) |name, *f| {
            f.* = try mod.function(name);
            try f.allowDynamicShared(sharedBytes(.fp8g, 64));
        }
        inline for (.{ Mode.bf16, Mode.fp8g }, 0..) |mode, mi| inline for (.{ false, true }, 0..) |wide, oi| inline for (.{ false, true }, 0..) |cl, ci| {
            if (mod.function(half32Symbol(mode, cl, wide))) |f| {
                try f.allowDynamicShared(halfShared32(mode));
                l.half32[mi][oi][ci] = f;
            } else |_| {}
        };
        const half64_c_syms = [2][2][:0]const u8{
            .{ "tf_qmmf_bf16_64x32_bf16_c", "tf_qmmf_bf16_64x32_f32_c" },
            .{ "tf_qmmf_fp8g_64x32_bf16_c", "tf_qmmf_fp8g_64x32_f32_c" },
        };
        inline for ([_]Mode{ .bf16, .fp8g }, 0..) |mode, mi| inline for (0..2) |oi| {
            if (mod.function(half64_c_syms[mi][oi])) |f| {
                try f.allowDynamicShared(halfShared64(mode, 3));
                l.half64_c[mi][oi] = f;
            } else |_| {}
        };
        const half96_c_syms = [2][2][:0]const u8{
            .{ "tf_qmmf_bf16_96x32_bf16_c", "tf_qmmf_bf16_96x32_f32_c" },
            .{ "tf_qmmf_fp8g_96x32_bf16_c", "tf_qmmf_fp8g_96x32_f32_c" },
        };
        inline for ([_]Mode{ .bf16, .fp8g }, 0..) |mode, mi| inline for (0..2) |oi| {
            if (mod.function(half96_c_syms[mi][oi])) |f| {
                try f.allowDynamicShared(halfSharedBm(mode, 96, 3));
                l.half96_c[mi][oi] = f;
            } else |_| {}
        };
        const half96_s2_c_syms = [2][:0]const u8{ "tf_qmmf_fp8g_96x32_s2_bf16_c", "tf_qmmf_fp8g_96x32_s2_f32_c" };
        inline for (0..2) |oi| {
            if (mod.function(half96_s2_c_syms[oi])) |f| {
                try f.allowDynamicShared(halfSharedBm(.fp8g, 96, 2));
                l.half96_s2_c[oi] = f;
            } else |_| {}
        }
        const hc_act_q_syms = [2][4][:0]const u8{
            .{ "tf_qmmf_hc_act_bf16_16q", "tf_qmmf_hc_act_bf16_32q", "tf_qmmf_hc_act_bf16_64q", "tf_qmmf_hc_act_bf16_96q" },
            .{ "tf_qmmf_hc_act_fp8g_16q", "tf_qmmf_hc_act_fp8g_32q", "tf_qmmf_hc_act_fp8g_64q", "tf_qmmf_hc_act_fp8g_96q" },
        };
        const hc_act_q_bms = [4]u32{ 16, 32, 64, 96 };
        const hc_act_q_stages = [4]u32{ 4, 4, 4, 3 };
        const hc_act_q_wms = [4]u32{ 1, 2, 4, 3 };
        inline for ([_]Mode{ .bf16, .fp8g }, 0..) |mode, mi| {
            inline for (0..4) |qi| {
                if (mod.function(hc_act_q_syms[mi][qi])) |f| {
                    try f.allowDynamicShared(quarterSharedBmS(mode, hc_act_q_bms[qi], hc_act_q_stages[qi], hc_act_q_wms[qi]));
                    l.hc_act_q[mi][qi] = f;
                } else |_| {}
            }
        }
        const hc_act_64h_syms = [2][:0]const u8{ "tf_qmmf_hc_act_bf16_64h", "tf_qmmf_hc_act_fp8g_64h" };
        inline for ([_]Mode{ .bf16, .fp8g }, 0..) |mode, mi| {
            if (mod.function(hc_act_64h_syms[mi])) |f| {
                try f.allowDynamicShared(halfShared64(mode, 4));
                l.hc_act_64h[mi] = f;
            } else |_| {}
        }
        const hc_act_syms = [2][5][:0]const u8{
            .{ "tf_qmmf_hc_act_bf16_16h", "tf_qmmf_hc_act_bf16_16", "tf_qmmf_hc_act_bf16_32h", "tf_qmmf_hc_act_bf16_32", "tf_qmmf_hc_act_bf16_64" },
            .{ "tf_qmmf_hc_act_fp8g_16h", "tf_qmmf_hc_act_fp8g_16", "tf_qmmf_hc_act_fp8g_32h", "tf_qmmf_hc_act_fp8g_32", "tf_qmmf_hc_act_fp8g_64" },
        };
        inline for (.{ Mode.bf16, Mode.fp8g }, 0..) |mode, mi| {
            inline for (.{ halfShared(mode), sharedBytes(mode, 16), halfShared32(mode), sharedBytes(mode, 32), sharedBytes(mode, 64) }, 0..) |sm, si| {
                if (mod.function(hc_act_syms[mi][si])) |f| {
                    try f.allowDynamicShared(sm);
                    l.hc_act[mi][si] = f;
                } else |_| {}
            }
        }
        const swiglu_syms = [2][3][:0]const u8{
            .{ "tf_qmmf_swiglu_bf16_16", "tf_qmmf_swiglu_bf16_32", "tf_qmmf_swiglu_bf16_64" },
            .{ "tf_qmmf_swiglu_fp8g_16", "tf_qmmf_swiglu_fp8g_32", "tf_qmmf_swiglu_fp8g_64" },
        };
        inline for (.{ Mode.bf16, Mode.fp8g }, 0..) |mode, mi| {
            inline for (.{ sharedBytes(mode, 16), sharedBytes(mode, 32), sharedBytes(mode, 64) }, 0..) |sm, si| {
                if (mod.function(swiglu_syms[mi][si])) |f| {
                    try f.allowDynamicShared(sm);
                    l.swiglu[mi][si] = f;
                } else |_| {}
            }
        }
        inline for (.{ Mode.mxfp8, Mode.bf16, Mode.fp8g }, 0..) |mode, mi| inline for (.{ false, true }, 0..) |wide, oi| inline for (.{ 16, 32 }, 0..) |bm, bi| {
            const f = try mod.function(symbol(mode, bm, false, true, wide));
            try f.allowDynamicShared(sharedBytes(mode, bm));
            l.fuse_s[mi][oi][bi] = f;
        };
        inline for (.{ false, true }, 0..) |wide, oi| {
            const name = std.fmt.comptimePrint("_ZN7tf_qmmf11qmmf_kernelILi3ELi16ELi32ELi1ELi4ELi4ELb{d}ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .{@intFromBool(wide)});
            const f = try mod.function(name);
            try f.allowDynamicShared(halfShared(.fp8g));
            l.fuse_s_half_fp8g[oi] = f;
        }
        inline for (@import("qmmf_many.zig").symbols, 0..) |name, i| {
            l.many[i] = try mod.function(name);
            try l.many[i].allowDynamicShared(sharedBytes(.fp4, row_tiles[i / 2]));
        }
        l.half_below = try halfBelow();
        try @import("qmmf_half.zig").apply(&l, d);
        return l;
    }

    /// The BF16 prompt tile on the current device if it is sm_12x; only families that timed their shapes call this.
    pub fn loadPrompt(l: *Lane, d: *const Driver) !void {
        if ((try d.currentCapability()) / 10 != 12) return;
        var prompt: [2][2]Function = undefined;
        inline for (.{ Out.bf16, Out.f32 }, 0..) |out, oi| inline for (.{ false, true }, 0..) |fused, fi| {
            const f = try l.mod.function(promptSymbol(out, fused));
            try f.allowDynamicShared(prompt_shared);
            prompt[oi][fi] = f;
        };
        var k32: [2]Function = undefined;
        inline for (.{ Out.bf16, Out.f32 }, 0..) |out, oi| {
            const f = try l.mod.function(promptK32Symbol(out));
            try f.allowDynamicShared(prompt_k32_shared);
            k32[oi] = f;
        }
        var fp8g_p: [2]Function = undefined;
        inline for (.{ "tf_qmmf_prompt_fp8g_bf16", "tf_qmmf_prompt_fp8g_f32" }, 0..) |name, oi| {
            const f = try l.mod.function(name);
            try f.allowDynamicShared(prompt_fp8g_shared);
            fp8g_p[oi] = f;
        }
        var fp8g_q32: [2]Function = undefined;
        inline for (.{ "tf_qmmf_prompt_fp8g_q32_bf16", "tf_qmmf_prompt_fp8g_q32_f32" }, 0..) |name, oi| {
            const f = try l.mod.function(name);
            try f.allowDynamicShared(prompt_fp8g_q32_shared);
            fp8g_q32[oi] = f;
        }
        var fp8g_q: [2]Function = undefined;
        inline for (.{ "tf_qmmf_prompt_fp8g_q_bf16", "tf_qmmf_prompt_fp8g_q_f32" }, 0..) |name, oi| {
            const f = try l.mod.function(name);
            try f.allowDynamicShared(prompt_fp8g_q_shared);
            fp8g_q[oi] = f;
        }
        var fp8g_q128: [2]Function = undefined;
        inline for (.{ "tf_qmmf_prompt_fp8g_q128_bf16", "tf_qmmf_prompt_fp8g_q128_f32" }, 0..) |name, oi| {
            const f = try l.mod.function(name);
            try f.allowDynamicShared(prompt_fp8g_q128_shared);
            fp8g_q128[oi] = f;
        }
        if (l.mod.function("tf_qmmf_prompt_fp8g_q96x64_bf16")) |f0| {
            if (l.mod.function("tf_qmmf_prompt_fp8g_q96x64_f32")) |f1| {
                try f0.allowDynamicShared(prompt_fp8g_q96x64_shared);
                try f1.allowDynamicShared(prompt_fp8g_q96x64_shared);
                l.prompt_fp8g_q96x64 = .{ f0, f1 };
            } else |_| {}
        } else |_| {}
        const quant_f = try l.mod.function("tf_qmmf_quant_fp8g");
        const fp8_buf = try DeviceBuffer.alloc(d, fp8_q_cap);
        var dev: abi.Device = 0;
        try d.check(d.api.cuCtxGetDevice(&dev), "cuCtxGetDevice");
        var sms: c_int = 0;
        try d.check(d.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, dev), "cuDeviceGetAttribute");
        if (l.mod.function("tf_qmmf_prompt_fp8g_q32_swiglu")) |f| {
            try f.allowDynamicShared(prompt_fp8g_q32_shared);
            l.prompt_fp8g_q32_swiglu = f;
        } else |_| {}
        if (l.mod.function("tf_qmmf_prompt_fp8g_q32x128_swiglu_q")) |f| {
            try f.allowDynamicShared(prompt_fp8g_q32x128_shared);
            l.prompt_fp8g_q32x128_swiglu_q = f;
        } else |_| {}
        if (l.mod.function("tf_qmmf_prompt_fp8g_q_swiglu")) |f| {
            try f.allowDynamicShared(prompt_fp8g_q_shared);
            l.prompt_fp8g_q_swiglu = f;
        } else |_| {}
        if (l.mod.function("tf_qmmf_prompt_fp8g_q_swiglu_q")) |f| {
            try f.allowDynamicShared(prompt_fp8g_q_shared);
            l.prompt_fp8g_q_swiglu_q = f;
        } else |_| {}
        l.quant_fp8g_dual = l.mod.function("tf_qmmf_quant_fp8g_dual") catch null;
        if (l.mod.function("tf_qmmf_prompt_fp8g_q128_swiglu")) |f| {
            try f.allowDynamicShared(prompt_fp8g_q128_shared);
            l.prompt_fp8g_q128_swiglu = f;
        } else |_| {}
        if (l.mod.function("tf_qmmf_prompt_fp8g_q32_f32_w")) |f| {
            try f.allowDynamicShared(prompt_fp8g_q32_shared);
            l.prompt_fp8g_q32_f32_w = f;
        } else |_| {}
        if (l.mod.function("tf_qmmf_prompt_fp8g_q_f32_w")) |f| {
            try f.allowDynamicShared(prompt_fp8g_q_shared);
            l.prompt_fp8g_q_f32_w = f;
        } else |_| {}
        if (l.mod.function("tf_qmmf_prompt_fp8g_q128_f32_w")) |f| {
            try f.allowDynamicShared(prompt_fp8g_q128_shared);
            l.prompt_fp8g_q128_f32_w = f;
        } else |_| {}
        inline for (.{ "tf_qmmf_fp8g_64_s3_bf16_c", "tf_qmmf_fp8g_64_s3_f32_c" }, 0..) |name, oi| {
            if (l.mod.function(name)) |f| {
                try f.allowDynamicShared(37632);
                l.fp8g_64_s3_c[oi] = f;
            } else |_| {}
        }
        inline for (.{ "tf_qmmf_bf16_64_s3_bf16_c", "tf_qmmf_bf16_64_s3_f32_c" }, 0..) |name, oi| {
            if (l.mod.function(name)) |f| {
                try f.allowDynamicShared(49152);
                l.bf16_64_s3_c[oi] = f;
            } else |_| {}
        }
        l.prompt = prompt;
        l.prompt_k32 = k32;
        l.prompt_fp8g = fp8g_p;
        l.prompt_fp8g_q32 = fp8g_q32;
        l.prompt_fp8g_q = fp8g_q;
        l.prompt_fp8g_q128 = fp8g_q128;
        l.quant_fp8g = quant_f;
        l.fp8_q = fp8_buf;
        l.prompt_sms = @intCast(@max(sms, 1));
    }

    pub fn unload(l: *Lane) void {
        if (l.fp8_q) |*b| b.free();
        l.fp8_q = null;
        l.mod.unload();
    }

    /// Slice partials a call needs (fp32 [sk][m][n]) when it reduces them, else 0.
    pub fn partBytes(l: Lane, m: usize, w: Weight) usize {
        const p = planFor(m, w, l.clusters);
        return @import("qmmf_part_bytes.zig").required(m, w.n, p.sk, p.reduce);
    }

    /// y [m, n] bf16 = x [m, k] bf16 (rows `ldx` apart) times the weight, fp32 sums; `part` holds partBytes.
    pub fn matmul(l: Lane, s: Stream, x: u64, ldx: usize, m: usize, w: Weight, y: u64, part: u64) !void {
        return l.matmulOut(s, x, ldx, m, w, y, .bf16, part);
    }

    /// Preserve FP32 outputs for a later residual or tensor-rank sum.
    pub fn matmulF32(l: Lane, s: Stream, x: u64, ldx: usize, m: usize, w: Weight, y: u64, part: u64) !void {
        return l.matmulOut(s, x, ldx, m, w, y, .f32, part);
    }

    pub const matmulMany = @import("qmmf_many.zig").matmulMany;
    pub const matmulF32Strided = @import("qmmf_shared.zig").matmulF32Strided;

    /// The actual prompt selection: loaded tiles, the pinned slice plan, and blocks over half the SMs.
    pub fn usesPrompt(l: Lane, m: usize, w: Weight) bool {
        const p = planFor(m, w, l.clusters);
        return promptEligible(m, w) and !p.cluster and !p.reduce and l.prompt != null and
            2 * promptBlocks(m, w.n) > l.prompt_sms;
    }

    /// High-SM GPUs (>= 96 SMs, e.g. 188-SM RTX PRO 6000) relax unpinned K-slice floor 8 -> 4 groups/slice
    /// so TP4 gdn_out/attn_o (N=2048, K=1024 -> 16 groups) use sk=4 (256/128 CTAs) instead of sk=2 (128/64 CTAs).
    fn lanePlan(l: Lane, m: usize, w: Weight) Plan {
        if (w.sk != 0 or l.prompt == null or l.prompt_sms < 96) return planFor(m, w, l.clusters);
        const tiles = (@as(usize, w.n) + bn - 1) / bn;
        const groups = @as(usize, w.k) / group;
        var sk: usize = 1;
        while (sk < 8 and tiles * sk < 192 and groups % (sk * 2) == 0 and groups / (sk * 2) >= 4) sk *= 2;
        return planSlices(m, @intCast(sk), l.clusters);
    }

    pub fn usesPromptFp8g(l: Lane, m: usize, w: Weight) bool {
        if (l.prompt == null or l.prompt_fp8g == null) return false;
        const blocks = ((m + 63) / 64) * ((w.n + 127) / 128);
        const sat = if (l.prompt_sms >= 96) (4 * blocks >= 3 * l.prompt_sms) else (2 * blocks >= l.prompt_sms);
        return m >= prompt_fp8g_rows and w.mode == .fp8g and w.n >= 128 and w.k >= 512 and w.npad % 128 == 0 and sat;
    }

    /// Narrow-N / short-K prefill shapes (M>=128: hc_up, hc_down, TP4 shared/gdn_out), plus mid-M (24..127)
    /// on high-SM discrete GPUs (prompt_sms >= 96, e.g. RTX PRO 6000 / B200) where W8A8 beats W8A16.
    /// Guard against: (1) short-K (K<512, e.g. hc_up K=256) at M<128 where BM=32 double-reads weights + adds quant_fp8g + loses PDL,
    /// and (2) CTA starvation at any M for narrow-N shapes with sk>1 (e.g. TP4 shared gate/up at M=128..512, gdn_proj at M=33..63).
    pub fn usesMidFp8g(l: Lane, m: usize, w: Weight) bool {
        if (l.prompt == null or l.prompt_fp8g_q32 == null) return false;
        // On high-SM GPUs (TP4 sm_120, sms>=96), unlock W8A8 QMMA at M>=17 for sk==1 wide projections (lm_head: w.sk==0 -> slices(w)==1).
        // On low-SM LPDDR5X GPUs (GB10, sms<96), unlock W8A8 QMMA (q64/q128) for lm_head (N>=65536, sk==1) at M>=33:
        // at CONC_8 (M=72), q128 traverses 508 MB lm_head once vs 2x on W8A16 64x64 (+5-8 agg tok/s).
        const is_sk1 = slices(w) == 1;
        const min_m: usize = if (l.prompt_sms >= 96)
            (if (is_sk1 and w.n >= 4096) @as(usize, 17) else mid_fp8g_rows)
        else if (is_sk1 and w.n >= 65536)
            @as(usize, 33)
        else
            prompt_fp8g_rows;
        if (m < min_m or w.mode != .fp8g or w.n < 64 or w.k < 128 or w.npad % 64 != 0) return false;
        if (m < prompt_fp8g_rows and w.k < 512) return false;
        const p = l.lanePlan(m, w);
        const q32_blocks = ((m + 31) / 32) * ((w.n + 63) / 64);
        // When p.fused is true (m >= 256), W8A16 fallback runs grid.z=1 at BM=64 (half the CTAs of q32!), so always take W8A8 q32.
        if (p.sk > 1 and !p.fused and q32_blocks * 4 < l.prompt_sms * 3) return false;
        // Avoid 3x weight traversal on TP4 M=65..96 (e.g. gdn_proj/attn_proj at CONC_8 M=72) where q32 uses 3 row tiles
        // while 64x64_s3_c uses 2 row tiles (392 CTAs, saves 255 MB FP8G/step across 40 layers).
        if (m > 64 and m <= 96 and p.sk > 1 and !p.fused and ((m + 63) / 64) * ((w.n + 127) / 128) < l.prompt_sms) return false;
        return true;
    }

    /// Fused hc_down + fn_hc_reduce_act (S=4, LOW=256, XS=0) for cluster split-K decode (BF16 / FP8G); returns true if fused.
    pub fn tryMatmulHcAct(l: Lane, s: Stream, x: u64, ldx: usize, m: usize, w: Weight, act_out: u64, inj_out: u64, has_inj: bool) !bool {
        if (m == 0 or m >= fused_rows or !l.clusters or w.n > 260) return false;
        const mi: usize = switch (w.mode) {
            .bf16 => 0,
            .fp8g => 1,
            else => return false,
        };
        const p = l.lanePlan(m, w);
        if (!p.cluster or p.fused or p.reduce) return false;
        if (l.usesPromptFp8g(m, w) or l.usesMidFp8g(m, w)) return false;
        var bm: usize = p.bm;
        var rows_t = (m + bm - 1) / bm;
        var half16 = bm == 16 and rows_t * ((w.n + bn - 1) / bn) * p.sk < l.half_below;
        var half32 = bm == 32 and l.prompt != null and l.prompt_sms >= 96 and l.hc_act[mi][2] != null and rows_t * ((w.n + bn - 1) / bn) * p.sk < l.half_below;
        // High-SM GPUs (TP4 sm_120): use single-pass BN=16/WN=2 quarter tiles across M=1..96 (136 CTAs, 1x weight traversal -> -170 MB FP8G/step!),
        // and BM=64/BN=32 64h across M=97..255 (288 CTAs, kills 28-SM tail!).
        const q_sat_ok = l.prompt != null and l.prompt_sms >= 96 and ((w.n + 15) / 16) * p.sk <= l.prompt_sms;
        var use_q: ?usize = null; // 0=16q, 1=32q, 2=64q, 3=96q
        var use_64h = false;
        if (q_sat_ok) {
            if (m <= 16 and l.hc_act_q[mi][0] != null) {
                use_q = 0;
                bm = 16;
                rows_t = 1;
            } else if (m <= 32 and l.hc_act_q[mi][1] != null) {
                use_q = 1;
                bm = 32;
                rows_t = 1;
            } else if (m <= 64 and l.hc_act_q[mi][2] != null) {
                use_q = 2;
                bm = 64;
                rows_t = 1;
            } else if (m <= 96 and l.hc_act_q[mi][3] != null) {
                use_q = 3;
                bm = 96;
                rows_t = 1;
            } else if (m > 64 and l.hc_act_64h[mi] != null) {
                use_64h = true;
                bm = 64;
                rows_t = (m + 63) / 64;
            }
        }
        if (use_q == null and !use_64h) {
            // Fallback promotions when q/64h kernels unavailable
            if (bm == 32 and m > 16 and m <= 32 and l.prompt != null and l.prompt_sms >= 96 and l.hc_act[mi][0] != null) {
                bm = 16;
                rows_t = (m + 15) / 16;
                half16 = true;
                half32 = false;
            }
            if (!half16 and !half32 and bm == 64 and m <= 128 and l.prompt != null and l.prompt_sms >= 96 and l.hc_act[mi][2] != null) {
                const rows_32 = (m + 31) / 32;
                if (rows_32 * ((w.n + bn - 1) / bn) * p.sk < l.half_below) {
                    bm = 32;
                    rows_t = rows_32;
                    half32 = true;
                }
            }
        } else {
            half16 = false;
            half32 = false;
        }
        const half = use_q == null and (use_64h or half16 or half32);
        const si: usize = if (half16) 0 else if (bm == 16) 1 else if (half32) 2 else if (bm == 32) 3 else 4;
        const f = if (use_q) |qi| l.hc_act_q[mi][qi].? else if (use_64h) l.hc_act_64h[mi].? else (l.hc_act[mi][si] orelse return false);
        const cols: usize = if (use_q != null) 16 else if (half) 32 else bn;
        const blk_t: u32 = if (use_q) |qi| ([4]u32{ 64, 128, 256, 192 })[qi] else if (use_64h) 256 else threads;
        const smem_bytes: u32 = if (use_q) |qi| quarterSharedBmS(w.mode, @intCast(bm), if (qi == 3) 3 else 4, ([4]u32{ 1, 2, 4, 3 })[qi]) else if (use_64h) halfShared64(w.mode, 4) else if (half16) halfShared(w.mode) else if (half32) halfShared32(w.mode) else sharedBytes(w.mode, p.bm);
        const band = @max(1, @min(rows_t, (12 << 20) / (bm * w.k * 2)));
        var args: launch_.Args = .{};
        args.add(x);
        args.add(w.codes);
        args.add(w.scales);
        args.add(w.scale);
        args.add(act_out);
        args.add(inj_out);
        args.add(@as(i32, @intFromBool(has_inj)));
        args.add(@as(i32, @intCast(m)));
        args.add(@as(i32, @intCast(w.n)));
        args.add(@as(i32, @intCast(w.k)));
        args.add(@as(i32, @intCast(p.sk)));
        args.add(@as(i32, @intCast(w.npad)));
        args.add(@as(i32, @intCast(if (m == 1) w.k else ldx)));
        args.add(@as(i32, @intCast(band)));
        try launch_.launch(f, .{
            .grid = .{ .x = @intCast(rows_t * ((w.n + cols - 1) / cols)), .y = 1, .z = p.sk },
            .block = .{ .x = blk_t, .y = 1, .z = 1 },
            .shared = smem_bytes,
            .cluster = .{ .x = 1, .y = 1, .z = p.sk },
            .pdl = l.pdl,
        }, s, &args);
        return true;
    }

    /// Fused interleaved shared_gate + shared_up + SwiGLU (j=0 gate, j=1 up, BN=64):
    /// - m < 128: cluster split-K W8A16/BF16 (`tf_qmmf_swiglu_*`)
    /// - m >= 128 & FP8G: pre-quantized W8A8 `tf_qmmf_prompt_fp8g_q32_swiglu` (fixes TP4 shared prefill cliff, -80 launches/chunk).
    pub fn tryMatmulSwiGLU(l: Lane, s: Stream, x: u64, ldx: usize, m: usize, w_gu: Weight, act_out: u64) !bool {
        if (m == 0 or (w_gu.n & 15) != 0) return false;
        if (m >= prompt_fp8g_rows) {
            if (l.prompt == null or w_gu.mode != .fp8g or w_gu.n < 64 or w_gu.k < 128 or w_gu.npad % 64 != 0) return false;
            const qf = l.quant_fp8g orelse return false;
            const buf = l.fp8_q orelse return false;
            const xq_bytes = (m * w_gu.k + 255) / 256 * 256;
            const xs_bytes = (w_gu.k / group) * m * 4;
            if (xq_bytes + xs_bytes > buf.len) return false;
            const n_tiles_128 = (w_gu.n + 127) / 128;
            const rows_128 = (m + 127) / 128;
            const rows_64 = (m + 63) / 64;
            const use_128 = w_gu.n >= 128 and w_gu.npad % 128 == 0 and l.prompt_fp8g_q128_swiglu != null and m >= 512 and rows_128 * n_tiles_128 >= l.prompt_sms;
            const q_sat = if (l.prompt_sms >= 96) (10 * rows_64 * n_tiles_128 >= 7 * l.prompt_sms) else (2 * rows_64 * n_tiles_128 >= l.prompt_sms);
            const use_64 = !use_128 and w_gu.n >= 128 and w_gu.npad % 128 == 0 and l.prompt_fp8g_q_swiglu != null and q_sat;
            const sf = if (use_128) l.prompt_fp8g_q128_swiglu.? else if (use_64) l.prompt_fp8g_q_swiglu.? else (l.prompt_fp8g_q32_swiglu orelse return false);
            const xq = buf.ptr;
            const xs = buf.ptr + xq_bytes;
            const use_q_pdl = l.pdl and (m < 128 or l.prompt_sms >= 96);
            var qargs: launch_.Args = .{};
            qargs.add(x);
            qargs.add(xq);
            qargs.add(xs);
            qargs.add(@as(i32, @intCast(m)));
            qargs.add(@as(i32, @intCast(w_gu.k)));
            qargs.add(@as(i32, @intCast(if (m == 1) w_gu.k else ldx)));
            try launch_.launch(qf, .{
                .grid = .{ .x = @intCast((m + 31) / 32), .y = @intCast(w_gu.k / group), .z = 1 },
                .block = .{ .x = 256, .y = 1, .z = 1 },
                .pdl = use_q_pdl,
            }, s, &qargs);
            const q_bm: usize = if (use_128) 128 else if (use_64) 64 else 32;
            const q_bn: usize = if (use_128 or use_64) 128 else 64;
            const rows_t = (m + q_bm - 1) / q_bm;
            const n_tiles = (w_gu.n + q_bn - 1) / q_bn;
            const band = @max(1, @min(rows_t, (12 << 20) / (q_bm * w_gu.k)));
            var pargs: launch_.Args = .{};
            pargs.add(xq);
            pargs.add(xs);
            pargs.add(w_gu.codes);
            pargs.add(w_gu.scales);
            pargs.add(w_gu.scale);
            pargs.add(act_out);
            pargs.add(@as(i32, @intCast(m)));
            pargs.add(@as(i32, @intCast(w_gu.n)));
            pargs.add(@as(i32, @intCast(w_gu.k)));
            pargs.add(@as(i32, @intCast(band)));
            try launch_.launch(sf, .{
                .grid = .{ .x = @intCast(rows_t * n_tiles), .y = 1, .z = 1 },
                .block = .{ .x = if (use_128) 512 else if (use_64) 256 else 128, .y = 1, .z = 1 },
                .shared = if (use_128) prompt_fp8g_q128_shared else if (use_64) prompt_fp8g_q_shared else prompt_fp8g_q32_shared,
                .pdl = use_q_pdl,
            }, s, &pargs);
            return true;
        }
        if (!l.clusters) return false;
        const mi: usize = switch (w_gu.mode) {
            .bf16 => 0,
            .fp8g => 1,
            else => return false,
        };
        const p = l.lanePlan(m, w_gu);
        if (!p.cluster or p.fused or p.reduce) return false;
        const bm: usize = p.bm;
        const si: usize = if (bm == 16) 0 else if (bm == 32) 1 else 2;
        const f = l.swiglu[mi][si] orelse return false;
        const rows_t = (m + bm - 1) / bm;
        const band = @max(1, @min(rows_t, (12 << 20) / (bm * w_gu.k * 2)));
        var args: launch_.Args = .{};
        args.add(x);
        args.add(w_gu.codes);
        args.add(w_gu.scales);
        args.add(w_gu.scale);
        args.add(act_out);
        args.add(@as(i32, @intCast(m)));
        args.add(@as(i32, @intCast(w_gu.n)));
        args.add(@as(i32, @intCast(w_gu.k)));
        args.add(@as(i32, @intCast(p.sk)));
        args.add(@as(i32, @intCast(w_gu.npad)));
        args.add(@as(i32, @intCast(if (m == 1) w_gu.k else ldx)));
        args.add(@as(i32, @intCast(band)));
        try launch_.launch(f, .{
            .grid = .{ .x = @intCast(rows_t * ((w_gu.n + bn - 1) / bn)), .y = 1, .z = p.sk },
            .block = .{ .x = threads, .y = 1, .z = 1 },
            .shared = sharedBytes(w_gu.mode, p.bm),
            .cluster = .{ .x = 1, .y = 1, .z = p.sk },
            .pdl = l.pdl,
        }, s, &args);
        return true;
    }

    /// matmul() writing y as `out` says: bf16, or fp32.
    pub fn matmulOut(l: Lane, s: Stream, x: u64, ldx: usize, m: usize, w: Weight, y: u64, out: Out, part: u64) !void {
        return l.matmulOutOpt(s, x, ldx, m, w, y, out, part, false);
    }

    /// Same as matmulOut, but when `reuse_fp8_quant` is true and FP8G prompt pre-quantized path runs, skips re-quantizing `x`.
    pub fn matmulOutReuse(l: Lane, s: Stream, x: u64, ldx: usize, m: usize, w: Weight, y: u64, out: Out, part: u64) !void {
        return l.matmulOutOpt(s, x, ldx, m, w, y, out, part, true);
    }

    /// Dual 1-pass pre-quantization of BF16 x [m, k]: writes 1x64 kin() into l.fp8_q AND 1x128 raw into (xq128, xs128).
    pub fn tryQuantFp8gDual(l: Lane, s: Stream, x: u64, ldx: usize, m: usize, k: usize, xq128: u64, xs128: u64) !bool {
        if (m == 0 or (k & 127) != 0) return false;
        const qf = l.quant_fp8g_dual orelse return false;
        const buf = l.fp8_q orelse return false;
        const xq_bytes = (m * k + 255) / 256 * 256;
        const xs_bytes = (k / group) * m * 4;
        if (xq_bytes + xs_bytes > buf.len) return false;
        const use_q_pdl = l.pdl and (m < 128 or l.prompt_sms >= 96);
        var a: launch_.Args = .{};
        a.add(x);
        a.add(buf.ptr);
        a.add(buf.ptr + xq_bytes);
        a.add(xq128);
        a.add(xs128);
        a.add(@as(i32, @intCast(m)));
        a.add(@as(i32, @intCast(k)));
        a.add(@as(i32, @intCast(if (m == 1) k else ldx)));
        try launch_.launch(qf, .{
            .grid = .{ .x = @intCast((m + 15) / 16), .y = @intCast(k / 128), .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
            .pdl = use_q_pdl,
        }, s, &a);
        return true;
    }

    /// Producer-packed E4M3 SwiGLU reading pre-quantized l.fp8_q (or quantizing x if !reuse_quant): writes kin() E4M3 out_q + out_s!
    pub fn tryMatmulSwiGLUQuant(l: Lane, s: Stream, x: u64, ldx: usize, m: usize, w_gu: Weight, out_q: u64, out_s: u64, reuse_quant: bool) !bool {
        if (m < prompt_fp8g_rows or l.prompt == null or w_gu.mode != .fp8g or w_gu.n < 128 or (w_gu.n & 127) != 0 or w_gu.k < 128 or w_gu.npad % 128 != 0) return false;
        const buf = l.fp8_q orelse return false;
        const xq_bytes = (m * w_gu.k + 255) / 256 * 256;
        const xs_bytes = (w_gu.k / group) * m * 4;
        if (xq_bytes + xs_bytes > buf.len) return false;
        const n_tiles = w_gu.n / 128;
        const rows_64 = (m + 63) / 64;
        // On TP4 (shared_gu N=256 -> n_tiles=2): rows_64*2=136 < 188 SMs, so use 32x128 (272 CTAs = 100% of 188 SMs!).
        // On GB10 (shared_gu N=1024 -> n_tiles=8): rows_64*8=544 >= 48 SMs, so 64x128 halves weight reads & saturates 48 SMs!
        const use_64 = l.prompt_fp8g_q_swiglu_q != null and rows_64 * n_tiles >= l.prompt_sms;
        const sf = if (use_64) l.prompt_fp8g_q_swiglu_q.? else (l.prompt_fp8g_q32x128_swiglu_q orelse return false);
        const xq = buf.ptr;
        const xs = buf.ptr + xq_bytes;
        const use_q_pdl = l.pdl and (m < 128 or l.prompt_sms >= 96);
        if (!reuse_quant) {
            const qf = l.quant_fp8g orelse return false;
            var qargs: launch_.Args = .{};
            qargs.add(x);
            qargs.add(xq);
            qargs.add(xs);
            qargs.add(@as(i32, @intCast(m)));
            qargs.add(@as(i32, @intCast(w_gu.k)));
            qargs.add(@as(i32, @intCast(if (m == 1) w_gu.k else ldx)));
            try launch_.launch(qf, .{
                .grid = .{ .x = @intCast((m + 31) / 32), .y = @intCast(w_gu.k / group), .z = 1 },
                .block = .{ .x = 256, .y = 1, .z = 1 },
                .pdl = use_q_pdl,
            }, s, &qargs);
        }
        const q_bm: usize = if (use_64) 64 else 32;
        const rows_t = (m + q_bm - 1) / q_bm;
        const band = @max(1, @min(rows_t, (12 << 20) / (q_bm * w_gu.k)));
        var pargs: launch_.Args = .{};
        pargs.add(xq);
        pargs.add(xs);
        pargs.add(w_gu.codes);
        pargs.add(w_gu.scales);
        pargs.add(w_gu.scale);
        pargs.add(out_q);
        pargs.add(out_s);
        pargs.add(@as(i32, @intCast(m)));
        pargs.add(@as(i32, @intCast(w_gu.n)));
        pargs.add(@as(i32, @intCast(w_gu.k)));
        pargs.add(@as(i32, @intCast(band)));
        try launch_.launch(sf, .{
            .grid = .{ .x = @intCast(rows_t * n_tiles), .y = 1, .z = 1 },
            .block = .{ .x = if (use_64) 256 else 128, .y = 1, .z = 1 },
            .shared = if (use_64) prompt_fp8g_q_shared else prompt_fp8g_q32x128_shared,
            .pdl = use_q_pdl,
        }, s, &pargs);
        return true;
    }

    /// Fused prefill FP8G W8A8 F32 matmul * wts[r * slots + (slots - 1)] -> y (eliminates 40 sharedWeightedInit + 2.85 GB/chunk!).
    pub fn tryMatmulF32Weighted(l: Lane, s: Stream, x: u64, ldx: usize, m: usize, w: Weight, y: u64, wts: u64, slots: usize) !bool {
        return l.tryMatmulF32WeightedOpt(s, x, ldx, 0, 0, m, w, y, wts, slots);
    }

    /// Same as tryMatmulF32Weighted, reading pre-quantized kin() E4M3 (xq, xs) directly (skips tf_qmmf_quant_fp8g!).
    pub fn tryMatmulF32WeightedFromQ(l: Lane, s: Stream, xq: u64, xs: u64, m: usize, w: Weight, y: u64, wts: u64, slots: usize) !bool {
        return l.tryMatmulF32WeightedOpt(s, 0, 0, xq, xs, m, w, y, wts, slots);
    }

    fn tryMatmulF32WeightedOpt(l: Lane, s: Stream, x: u64, ldx: usize, pre_xq: u64, pre_xs: u64, m: usize, w: Weight, y: u64, wts: u64, slots: usize) !bool {
        const prompt_fp8g = l.usesPromptFp8g(m, w);
        const mid_fp8g = !prompt_fp8g and l.usesMidFp8g(m, w);
        if (!prompt_fp8g and !mid_fp8g) return false;
        const n_tiles_128 = (w.n + 127) / 128;
        const rows_128 = (m + 127) / 128;
        const rows_64 = (m + 63) / 64;
        const use_128 = l.prompt_fp8g_q128_f32_w != null and m >= 512 and w.n >= 128 and w.npad % 128 == 0 and rows_128 * n_tiles_128 >= l.prompt_sms;
        const use_64 = !use_128 and l.prompt_fp8g_q_f32_w != null and w.n >= 128 and w.npad % 128 == 0 and (prompt_fp8g or (m > 32 and rows_64 * n_tiles_128 >= l.prompt_sms));
        const pf: Function = if (use_128) l.prompt_fp8g_q128_f32_w.? else if (use_64) l.prompt_fp8g_q_f32_w.? else (l.prompt_fp8g_q32_f32_w orelse return false);
        const use_32 = !use_128 and !use_64;
        const use_q_pdl = l.pdl and (m < 128 or l.prompt_sms >= 96);
        var xq = pre_xq;
        var xs = pre_xs;
        if (xq == 0) {
            const qf = l.quant_fp8g orelse return false;
            const buf = l.fp8_q orelse return false;
            const xq_bytes = (m * w.k + 255) / 256 * 256;
            const xs_bytes = (w.k / group) * m * 4;
            if (xq_bytes + xs_bytes > buf.len) return false;
            xq = buf.ptr;
            xs = buf.ptr + xq_bytes;
            var qargs: launch_.Args = .{};
            qargs.add(x);
            qargs.add(xq);
            qargs.add(xs);
            qargs.add(@as(i32, @intCast(m)));
            qargs.add(@as(i32, @intCast(w.k)));
            qargs.add(@as(i32, @intCast(if (m == 1) w.k else ldx)));
            try launch_.launch(qf, .{
                .grid = .{ .x = @intCast((m + 31) / 32), .y = @intCast(w.k / group), .z = 1 },
                .block = .{ .x = 256, .y = 1, .z = 1 },
                .pdl = use_q_pdl,
            }, s, &qargs);
        }
        const q_bm: usize = if (use_32) 32 else if (use_128) 128 else 64;
        const q_bn: usize = if (use_32) 64 else 128;
        const rows_t = (m + q_bm - 1) / q_bm;
        const n_tiles = (w.n + q_bn - 1) / q_bn;
        const band = @max(1, @min(rows_t, (12 << 20) / (q_bm * w.k)));
        var pargs: launch_.Args = .{};
        pargs.add(xq);
        pargs.add(xs);
        pargs.add(w.codes);
        pargs.add(w.scales);
        pargs.add(w.scale);
        pargs.add(y);
        pargs.add(@as(i32, @intCast(m)));
        pargs.add(@as(i32, @intCast(w.n)));
        pargs.add(@as(i32, @intCast(w.k)));
        pargs.add(@as(i32, @intCast(band)));
        pargs.add(wts);
        pargs.add(@as(i32, @intCast(slots)));
        try launch_.launch(pf, .{
            .grid = .{ .x = @intCast(rows_t * n_tiles), .y = 1, .z = 1 },
            .block = .{ .x = if (use_32) 128 else if (use_128) 512 else 256, .y = 1, .z = 1 },
            .shared = if (use_32) prompt_fp8g_q32_shared else if (use_128) prompt_fp8g_q128_shared else prompt_fp8g_q_shared,
            .pdl = use_q_pdl,
        }, s, &pargs);
        return true;
    }

    fn matmulOutOpt(l: Lane, s: Stream, x: u64, ldx: usize, m: usize, w: Weight, y: u64, out: Out, part: u64, reuse_quant: bool) !void {
        const p = l.lanePlan(m, w);
        const prompt_fp8g = l.usesPromptFp8g(m, w);
        const mid_fp8g = !prompt_fp8g and l.usesMidFp8g(m, w);
        if (prompt_fp8g or mid_fp8g) {
            if (l.quant_fp8g) |qf| if (l.fp8_q) |buf| {
                const xq_bytes = (m * w.k + 255) / 256 * 256;
                const xs_bytes = (w.k / group) * m * 4;
                const have_fn = if (prompt_fp8g) l.prompt_fp8g_q != null else l.prompt_fp8g_q32 != null;
                if (have_fn and xq_bytes + xs_bytes <= buf.len) {
                    const xq = buf.ptr;
                    const xs = buf.ptr + xq_bytes;
                    const use_q_pdl = l.pdl and (m < 128 or l.prompt_sms >= 96);
                    if (!reuse_quant) {
                        var qargs: launch_.Args = .{};
                        qargs.add(x);
                        qargs.add(xq);
                        qargs.add(xs);
                        qargs.add(@as(i32, @intCast(m)));
                        qargs.add(@as(i32, @intCast(w.k)));
                        qargs.add(@as(i32, @intCast(if (m == 1) w.k else ldx)));
                        try launch_.launch(qf, .{
                            .grid = .{ .x = @intCast((m + 31) / 32), .y = @intCast(w.k / group), .z = 1 },
                            .block = .{ .x = 256, .y = 1, .z = 1 },
                            .pdl = use_q_pdl,
                        }, s, &qargs);
                    }
                    const n_tiles_128 = (w.n + 127) / 128;
                    const rows_128 = (m + 127) / 128;
                    const rows_64 = (m + 63) / 64;
                    const use_96x64 = l.prompt_fp8g_q96x64 != null and m >= 65 and m <= 96 and w.n >= 32768 and w.npad % 64 == 0;
                    const use_128 = !use_96x64 and l.prompt_fp8g_q128 != null and (m >= 512 or (m >= 65 and w.n >= 32768)) and w.n >= 128 and w.npad % 128 == 0 and rows_128 * n_tiles_128 >= l.prompt_sms;
                    // For wide N (e.g. HEAD_FP8=1 sharded lm_head) at M=33..64, BM=64/BN=128 already saturates SMs and halves weight reads vs q32.
                    const mid_use_64 = mid_fp8g and !use_96x64 and !use_128 and m > 32 and l.prompt_fp8g_q != null and w.n >= 128 and w.npad % 128 == 0 and rows_64 * n_tiles_128 >= l.prompt_sms;
                    const use_32 = mid_fp8g and !use_96x64 and !use_128 and !mid_use_64;
                    const q_bm: usize = if (use_96x64) 96 else if (use_32) 32 else if (use_128) 128 else 64;
                    const q_bn: usize = if (use_96x64 or use_32) 64 else 128;
                    const rows_t = (m + q_bm - 1) / q_bm;
                    const n_tiles = (w.n + q_bn - 1) / q_bn;
                    const band = @max(1, @min(rows_t, (12 << 20) / (q_bm * w.k)));
                    var pargs: launch_.Args = .{};
                    pargs.add(xq);
                    pargs.add(xs);
                    pargs.add(w.codes);
                    pargs.add(w.scales);
                    pargs.add(w.scale);
                    pargs.add(y);
                    pargs.add(@as(i32, @intCast(m)));
                    pargs.add(@as(i32, @intCast(w.n)));
                    pargs.add(@as(i32, @intCast(w.k)));
                    pargs.add(@as(i32, @intCast(band)));
                    const pf = if (use_96x64) l.prompt_fp8g_q96x64.?[@backingInt(out)] else if (use_32) l.prompt_fp8g_q32.?[@backingInt(out)] else if (use_128) l.prompt_fp8g_q128.?[@backingInt(out)] else l.prompt_fp8g_q.?[@backingInt(out)];
                    try launch_.launch(pf, .{
                        .grid = .{ .x = @intCast(rows_t * n_tiles), .y = 1, .z = 1 },
                        .block = .{ .x = if (use_96x64) 192 else if (use_32) 128 else if (use_128) 512 else 256, .y = 1, .z = 1 },
                        .shared = if (use_96x64) prompt_fp8g_q96x64_shared else if (use_32) prompt_fp8g_q32_shared else if (use_128) prompt_fp8g_q128_shared else prompt_fp8g_q_shared,
                        .pdl = use_q_pdl,
                    }, s, &pargs);
                    return;
                }
            };
        }
        const reduce = p.reduce and !prompt_fp8g;
        if (reduce and part == 0) return error.MissingLanePart;
        const set = (if (out == .f32) l.f32_fns else l.fns)[modeIndex(w.mode)];
        const ti: usize = if (p.bm == 16) 0 else if (p.bm == 32) 1 else 2;
        const prompt = l.usesPrompt(m, w) or prompt_fp8g;
        const k32 = !prompt_fp8g and prompt and p.sk == 1 and l.prompt_k32 != null;
        var bm: usize = if (prompt_fp8g) 64 else if (prompt) 128 else p.bm;
        var rows_t = (m + bm - 1) / bm;
        const hm = halfModeIndex(w.mode);
        const fm = fuseModeIndex(w.mode);
        // fuse_split_n: a cluster call this wide on the fused form (row tile 64: the fused instance), one block a tile.
        // On high-SM GPUs (prompt_sms > 64, e.g. 188-SM RTX PRO 6000), only fuse split-K when N*M tiles already fill the SMs.
        const n_tiles_64 = (w.n + bn - 1) / bn;
        const fs_sms_ok = l.prompt == null or l.prompt_sms == 0 or l.prompt_sms <= 64 or rows_t * n_tiles_64 >= l.prompt_sms;
        const fs = !prompt_fp8g and l.fuse_split_n != 0 and p.cluster and w.n >= l.fuse_split_n and fm != null and fs_sms_ok;
        const fs_half = fs and w.mode == .fp8g and p.bm == 16 and rows_t * n_tiles_64 < l.half_below;
        const hn = if (l.half_n != null) @import("qmmf_half.zig").index(w.mode) else null;
        const half = !prompt and (hm != null or hn != null) and p.bm == 16 and !p.fused and !fs and rows_t * ((w.n + bn - 1) / bn) * p.sk < l.half_below;
        const h32_idx: ?usize = switch (w.mode) {
            .bf16 => 0,
            .fp8g => 1,
            else => null,
        };
        // On high-SM GPUs (sm_120 TP4):
        // - M=65..96 (CONC_8 M=72): single-weight-pass 96x32c (192-256 CTAs, 1x W vs 2x W -> ~500 MB/step saved!).
        // - M=33..64 underfilled BM=64 cluster GEMMs (out_proj/o_proj: N=2048, sk=4): single-weight-pass 64x32c (256 CTAs, 1x W!).
        const half96_ctas = ((w.n + 31) / 32) * p.sk;
        const half96_s2 = !prompt and !p.fused and !fs and p.cluster and p.bm == 64 and m > 64 and m <= 96 and l.prompt != null and l.prompt_sms >= 96 and w.mode == .fp8g and half96_ctas > l.prompt_sms * 2 and l.half96_s2_c[@backingInt(out)] != null;
        const half96_fn: ?Function = if (half96_s2)
            l.half96_s2_c[@backingInt(out)]
        else if (!prompt and !p.fused and !fs and p.cluster and p.bm == 64 and m > 64 and m <= 96 and l.prompt != null and l.prompt_sms >= 96 and h32_idx != null and half96_ctas >= l.prompt_sms)
            l.half96_c[h32_idx.?][@backingInt(out)]
        else
            null;
        const half96 = half96_fn != null;
        if (half96) {
            bm = 96;
            rows_t = 1;
        }
        const half64_fn: ?Function = if (!prompt and !p.fused and !fs and !half96 and p.cluster and p.bm == 64 and m <= 64 and l.prompt != null and l.prompt_sms >= 96 and h32_idx != null and n_tiles_64 * p.sk < l.half_below and ((w.n + 31) / 32) * p.sk >= l.prompt_sms)
            l.half64_c[h32_idx.?][@backingInt(out)]
        else
            null;
        const half64 = half64_fn != null;
        const h32_rows = (m + 31) / 32;
        const h32_bm_ok = p.bm == 32 or (p.bm == 64 and m <= 64);
        const half32_fn: ?Function = if (!prompt and !p.fused and !fs and !half96 and !half64 and h32_bm_ok and l.prompt != null and l.prompt_sms >= 96 and h32_idx != null and h32_rows * n_tiles_64 * p.sk < l.half_below)
            l.half32[h32_idx.?][@backingInt(out)][@intFromBool(p.cluster)]
        else
            null;
        const half32 = half32_fn != null;
        if (half32 and bm == 64) {
            bm = 32;
            rows_t = h32_rows;
        }
        // 3-stage 37.6/49.2 KiB FP8G & BF16 64x64 cluster kernels (2 CTAs/SM on sm_120 -> kills M=33..64 1-CTA/SM 95%-idle tail cliff!).
        const use_fp8g_s3 = !prompt and !fs and !half and !half96 and !half64 and !half32 and !p.fused and p.cluster and w.mode == .fp8g and bm == 64 and l.fp8g_64_s3_c[@backingInt(out)] != null;
        const use_bf16_s3 = !prompt and !fs and !half and !half96 and !half64 and !half32 and !p.fused and p.cluster and w.mode == .bf16 and bm == 64 and l.bf16_64_s3_c[@backingInt(out)] != null;
        const f = if (prompt_fp8g) l.prompt_fp8g.?[@backingInt(out)] else if (k32) l.prompt_k32.?[@backingInt(out)] else if (prompt) l.prompt.?[@backingInt(out)][@intFromBool(p.fused)] else if (fs_half) l.fuse_s_half_fp8g[@backingInt(out)] else if (half) (if (hm) |i| l.half[i] else l.half_n.?[hn.?])[@backingInt(out)][@intFromBool(p.cluster)] else if (half96) half96_fn.? else if (half64) half64_fn.? else if (half32) half32_fn.? else if (fs) (if (p.bm == 64) set[6] else l.fuse_s[fm.?][@backingInt(out)][@intFromBool(p.bm == 32)]) else if (p.fused) set[6] else if (use_fp8g_s3) l.fp8g_64_s3_c[@backingInt(out)].? else if (use_bf16_s3) l.bf16_64_s3_c[@backingInt(out)].? else set[ti * 2 + @intFromBool(p.cluster)];
        const cols: usize = if (prompt) 128 else if (half or half96 or half64 or half32 or fs_half) 32 else bn;
        const band = @max(1, @min(rows_t, (12 << 20) / (bm * w.k * 2)));
        var args: launch_.Args = .{};
        args.add(x);
        args.add(w.codes);
        args.add(w.scales);
        args.add(w.scale);
        args.add(y);
        args.add(if (reduce) part else @as(u64, 0));
        args.add(@as(i32, @intCast(m)));
        args.add(@as(i32, @intCast(w.n)));
        args.add(@as(i32, @intCast(w.k)));
        args.add(@as(i32, @intCast(p.sk)));
        args.add(@as(i32, @intCast(w.npad)));
        args.add(@as(i32, @intCast(if (m == 1) w.k else ldx)));
        args.add(@as(i32, @intCast(band)));
        try launch_.launch(f, .{
            .grid = .{ .x = @intCast(rows_t * ((w.n + cols - 1) / cols)), .y = 1, .z = if (p.fused or fs or prompt_fp8g) 1 else p.sk },
            .block = .{ .x = if (prompt or half96 or half64) 256 else threads, .y = 1, .z = 1 },
            .shared = if (prompt_fp8g) prompt_fp8g_shared else if (k32) prompt_k32_shared else if (prompt) prompt_shared else if (half or fs_half) halfShared(w.mode) else if (half96) halfSharedBm(w.mode, 96, if (half96_s2) 2 else 3) else if (half64) halfShared64(w.mode, 3) else if (half32) halfShared32(w.mode) else if (use_fp8g_s3) 37632 else if (use_bf16_s3) 49152 else sharedBytes(w.mode, p.bm),
            .cluster = if (p.cluster and !fs and !prompt_fp8g) .{ .x = 1, .y = 1, .z = p.sk } else null,
            .pdl = l.pdl and !prompt, // the prompt entries do not wait
        }, s, &args);
        if (reduce) {
            const total: usize = m * w.n;
            var r: launch_.Args = .{};
            r.add(part);
            r.add(y);
            r.add(@as(i64, @intCast(total)));
            r.add(@as(i32, @intCast(p.sk)));
            r.add(w.scale);
            try launch_.launch(l.reduce[@backingInt(out)], .{
                .grid = .{ .x = @intCast((total + 255) / 256), .y = 1, .z = 1 },
                .block = .{ .x = 256, .y = 1, .z = 1 },
                .pdl = l.pdl,
            }, s, &r);
        }
    }
};

/// bf16 [n, k] in the BF16 mode's order [npad/64][k/64][8][4][32][4]: n8 tile, k16 step, lane, b0 then b1 halves.
pub fn packBf16(out: []u16, w: []const u16, n: usize, k: usize) void {
    const npad = (n + 127) / 128 * 128;
    std.debug.assert(out.len == npad * k and w.len == n * k and k % group == 0);
    for (out, 0..) |*o, i| {
        const e = i % 4;
        const lane = (i / 4) % 32;
        const kt = (i / 128) % 4;
        const jj = (i / 512) % 8;
        const tg = i / 4096;
        const row = (tg / (k / group)) * 64 + jj * 8 + lane / 4;
        const col = (tg % (k / group)) * group + kt * 16 + 2 * (lane % 4) + (e & 1) + 8 * (e >> 1);
        o.* = if (row < n) w[row * k + col] else 0;
    }
}

test "bf16 packing puts each lane's b0 and b1 pairs where the m16n8k16 B fragment reads them" {
    const gpa = std.testing.allocator;
    const n = 70;
    const k = 128;
    const w = try gpa.alloc(u16, n * k);
    defer gpa.free(w);
    for (w, 0..) |*x, i| x.* = @truncate(i * 7 + 3);
    const out = try gpa.alloc(u16, 128 * k);
    defer gpa.free(out);
    packBf16(out, w, n, k);
    // tile 0, group 1, n8 tile 5, k16 step 2, lane 13: row 40 + 3 = 43, k0 = 64 + 32 + 2 * 1 = 98
    const at = (((1 * 8 + 5) * 4 + 2) * 32 + 13) * 4;
    try std.testing.expectEqualSlices(u16, &.{ w[43 * k + 98], w[43 * k + 99], w[43 * k + 106], w[43 * k + 107] }, out[at..][0..4]);
    try std.testing.expectEqual(w[63 * k + 6], out[(((0 * 8 + 7) * 4 + 0) * 32 + 31) * 4]); // row 56 + 7 = 63
    try std.testing.expectEqual(@as(u16, 0), out[(((2 * 8 + 1) * 4 + 0) * 32 + 31) * 4]); // row 64 + 8 + 7: padding
}

test "tile shared bytes, slices and row tiles as the Python host picks them" {
    try std.testing.expectEqual(@as(u32, 25600), sharedBytes(.fp8g, 16));
    try std.testing.expectEqual(@as(u32, 33792), sharedBytes(.fp8g, 32));
    try std.testing.expectEqual(@as(u32, 50176), sharedBytes(.fp8g, 64));
    try std.testing.expectEqual(@as(u32, 25088), sharedBytes(.mxfp8, 16));
    try std.testing.expectEqual(@as(u32, 33280), sharedBytes(.mxfp8, 32));
    try std.testing.expectEqual(@as(u32, 49664), sharedBytes(.mxfp8, 64));
    try std.testing.expectEqual(@as(u32, 17408), sharedBytes(.fp4, 16));
    try std.testing.expectEqual(@as(u32, 25600), sharedBytes(.fp4, 32));
    try std.testing.expectEqual(@as(u32, 41984), sharedBytes(.fp4, 64));
    try std.testing.expectEqual(@as(u32, 24576), sharedBytes(.fp8, 16)); // no scale tile: 4 x (2048 + 4096)
    try std.testing.expectEqual(@as(u32, 40960), sharedBytes(.bf16, 16)); // 4 x (2048 + 8192)
    try std.testing.expectEqual(@as(u32, 65536), sharedBytes(.bf16, 64));
    try std.testing.expectEqual(@as(u32, 2), splitK(7168, 2560)); // values from qmm.split_k itself
    try std.testing.expectEqual(@as(u32, 8), splitK(2560, 6144));
    try std.testing.expectEqual(@as(u32, 4), splitK(512, 2560));
    try std.testing.expectEqual(@as(u32, 1), splitK(2560, 512));
    try std.testing.expectEqual(@as(u32, 1), splitK(32768, 2560));
    try std.testing.expectEqual(@as(u32, 16), bucket(1));
    try std.testing.expectEqual(@as(u32, 32), bucket(17));
    try std.testing.expectEqual(@as(u32, 64), bucket(300));
    const p = plan(300, 2560, 6144, true);
    try std.testing.expect(p.fused and p.bm == 64 and !p.cluster and !p.reduce);
    const q = plan(3, 2560, 6144, true);
    try std.testing.expect(!q.fused and q.cluster and q.bm == 16 and q.sk == 8);
    const r = plan(3, 2560, 6144, false);
    try std.testing.expect(r.reduce and !r.cluster);
}

test "instance names are qmmf.cu's" {
    try std.testing.expectEqualStrings("_ZN7tf_qmmf11qmmf_kernelILi4ELi64ELi64ELi1ELi4ELi4ELb1ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", symbol(.bf16, 64, false, true, true));
    try std.testing.expectEqualStrings("_ZN7tf_qmmf11qmmf_kernelILi2ELi16ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", symbol(.mxfp8, 16, true, false, false));
    try std.testing.expectEqualStrings("_ZN7tf_qmmf11qmmf_kernelILi3ELi16ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", symbol(.fp8g, 16, true, false, false));
    try std.testing.expectEqualStrings("_ZN7tf_qmmf11qmmf_kernelILi0ELi64ELi64ELi1ELi4ELi4ELb0ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", symbol(.fp4, 64, false, true, false));
    try std.testing.expectEqualStrings("_ZN7tf_qmmf11qmmf_kernelILi0ELi32ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", symbol(.fp4, 32, true, false, true));
}

test "large BF16 tiles preserve pinned slices and leave decode and other formats unchanged" {
    const w = try pinned(Weight{ .mode = .bf16, .codes = 0, .scales = 0, .n = 8240, .k = 2560, .npad = 8320 }, 1);
    for ([_]usize{ 1, 16, 64, 65, 511, 512, 1536, 4218 }) |m| {
        try std.testing.expectEqual(m >= prompt_rows, promptEligible(m, w));
        try std.testing.expectEqual(@as(u32, 1), planFor(m, w, true).sk);
    }
    var other = w;
    other.mode = .fp8;
    try std.testing.expect(!promptEligible(4218, other));
    try std.testing.expectEqual(@as(u32, 98432), prompt_shared);
    const hc_up: Weight = .{ .mode = .bf16, .codes = 0, .scales = 0, .n = 10240, .k = 320, .npad = 10240 };
    try std.testing.expect(promptEligible(512, hc_up));
    try std.testing.expect(!promptEligible(511, hc_up));
    var narrow_up = hc_up;
    narrow_up.n = 5120;
    narrow_up.npad = 5120;
    try std.testing.expect(!promptEligible(512, narrow_up));
    const out = try pinned(Weight{ .mode = .bf16, .codes = 0, .scales = 0, .n = 2560, .k = 3072, .npad = 2560 }, 4);
    const p = planFor(4218, out, true);
    try std.testing.expect(promptEligible(4218, out) and p.fused and p.sk == 4 and !p.reduce and !p.cluster);
}

test "the prompt tile runs only where its blocks fill more than half the SMs" {
    const f: Function = .{ .d = undefined, .handle = @ptrFromInt(1) };
    var lane: Lane = .{ .mod = undefined, .fns = undefined, .f32_fns = undefined, .reduce = undefined, .half = undefined, .prompt = @splat(@splat(f)), .prompt_sms = 48, .clusters = false };
    const hc_down = try pinned(Weight{ .mode = .bf16, .codes = 0, .scales = 0, .n = 324, .k = 10240, .npad = 384 }, 8);
    const gate_up = try pinned(Weight{ .mode = .bf16, .codes = 0, .scales = 0, .n = 640, .k = 2560, .npad = 640 }, 4);
    const gdn = try pinned(Weight{ .mode = .bf16, .codes = 0, .scales = 0, .n = 16480, .k = 2560, .npad = 16512 }, 1);
    // a GB10's 48 SMs: HC down's 3 columns of blocks from 1,025 rows, shared gate/up's 5 from 513, wide ones from 512
    for ([_]struct { w: Weight, m: usize, want: bool }{
        .{ .w = hc_down, .m = 1024, .want = false }, .{ .w = hc_down, .m = 1025, .want = true },
        .{ .w = gate_up, .m = 512, .want = false },  .{ .w = gate_up, .m = 513, .want = true },
        .{ .w = gdn, .m = 512, .want = true },
    }) |c| try std.testing.expectEqual(c.want, lane.usesPrompt(c.m, c.w));
    lane.prompt_sms = 0; // a mocked lane without a device: no floor
    try std.testing.expect(lane.usesPrompt(512, hc_down));
}

test "prompt dispatch changes CTA geometry and output instance without changing slices" {
    const Trace = struct {
        var calls: usize = 0;
        var grid: u32 = 0;
        var block: u32 = 0;
        var shared: u32 = 0;
        var id: usize = 0;
        var sk: i32 = 0;
        fn run(f: abi.Function, gx: c_uint, _: c_uint, gz: c_uint, bx: c_uint, _: c_uint, _: c_uint, sm: c_uint, _: abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            calls += 1;
            grid = gx;
            block = bx;
            shared = sm;
            id = @intFromPtr(f);
            sk = @as(*const i32, @ptrCast(@alignCast(args.?[9].?))).*;
            return if (gz == 1) abi.success else 1;
        }
    };
    var d: Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuLaunchKernel = Trace.run;
    const base: Function = .{ .d = &d, .handle = @ptrFromInt(10) };
    const fast: Function = .{ .d = &d, .handle = @ptrFromInt(20) };
    const fused: Function = .{ .d = &d, .handle = @ptrFromInt(21) };
    const wide: Function = .{ .d = &d, .handle = @ptrFromInt(23) };
    const k32: Function = .{ .d = &d, .handle = @ptrFromInt(30) };
    const k32_wide: Function = .{ .d = &d, .handle = @ptrFromInt(31) };
    var lane: Lane = .{
        .mod = undefined,
        .fns = @splat(@splat(base)),
        .f32_fns = @splat(@splat(base)),
        .reduce = @splat(base),
        .half = @splat(@splat(@splat(base))),
        .half_below = 0,
        .prompt = .{ .{ fast, fused }, .{ fast, wide } },
        .prompt_k32 = .{ k32, k32_wide },
        .clusters = false,
    };
    const s: Stream = .{ .d = &d, .handle = null };
    var w = try pinned(Weight{ .mode = .bf16, .codes = 0, .scales = 0, .n = 8240, .k = 2560, .npad = 8320 }, 1);
    for ([_]usize{ 1, 65, 511, 512, 4218 }) |m| {
        Trace.calls = 0;
        try lane.matmul(s, 0, w.k, m, w, 0, 0);
        const fast_path = m >= prompt_rows;
        const bm: usize = if (fast_path) 128 else bucket(m);
        const cols: usize = if (fast_path) 128 else 64;
        try std.testing.expectEqual(@as(usize, 1), Trace.calls);
        try std.testing.expectEqual(@as(usize, if (fast_path) 30 else 10), Trace.id);
        try std.testing.expectEqual(@as(u32, if (fast_path) 256 else 128), Trace.block);
        try std.testing.expectEqual(if (fast_path) prompt_k32_shared else sharedBytes(.bf16, @intCast(bm)), Trace.shared);
        try std.testing.expectEqual((m + bm - 1) / bm * ((w.n + cols - 1) / cols), Trace.grid);
        try std.testing.expectEqual(@as(i32, 1), Trace.sk);
    }
    w = try pinned(Weight{ .mode = .bf16, .codes = 0, .scales = 0, .n = 2560, .k = 3072, .npad = 2560 }, 4);
    try lane.matmulF32(s, 0, w.k, 4218, w, 0, 0);
    try std.testing.expectEqual(@as(usize, 23), Trace.id);
    try std.testing.expectEqual(@as(i32, 4), Trace.sk);
    try std.testing.expectEqual(prompt_shared, Trace.shared);
    for ([_]u32{ 2, 4, 8 }) |sk| {
        w = try pinned(Weight{ .mode = .bf16, .codes = 0, .scales = 0, .n = 2560, .k = 6144, .npad = 2560 }, sk);
        for ([_]bool{ false, true }) |clusters| for ([_]Out{ .bf16, .f32 }) |out| for ([_]usize{ 512, 1536, 4218 }) |m| {
            lane.clusters = clusters;
            Trace.calls = 0;
            try lane.matmulOut(s, 0, w.k, m, w, 0, out, 0);
            try std.testing.expectEqual(@as(usize, 1), Trace.calls);
            try std.testing.expectEqual(@as(usize, if (out == .f32) 23 else 21), Trace.id);
            try std.testing.expectEqual(prompt_shared, Trace.shared);
            try std.testing.expectEqual((m + 127) / 128 * 20, Trace.grid);
            try std.testing.expectEqual(@as(i32, @intCast(sk)), Trace.sk);
        };
    }
    w = try pinned(w, 1);
    try lane.matmulF32(s, 0, w.k, 4218, w, 0, 0);
    try std.testing.expectEqual(@as(usize, 31), Trace.id);
    try std.testing.expectEqual(prompt_k32_shared, Trace.shared);
    lane.prompt_k32 = null;
    try lane.matmulF32(s, 0, w.k, 4218, w, 0, 0);
    try std.testing.expectEqual(@as(usize, 20), Trace.id);
    try std.testing.expectEqual(prompt_shared, Trace.shared);
    w = try pinned(w, 4);
    lane.prompt = null;
    try lane.matmulF32(s, 0, w.k, 4218, w, 0, 0);
    try std.testing.expectEqual(@as(usize, 10), Trace.id);
    try std.testing.expectEqual(@as(i32, 4), Trace.sk);
}

test "a dependent lane launches its decode tile and reduce dependent, its prompt tile plain" {
    const Seen = struct {
        var plain: usize = 0;
        var dependent: usize = 0;
        fn run(_: abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            plain += 1;
            return abi.success;
        }
        fn ex(c: *const abi.LaunchConfig, _: abi.Function, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            if (c.attrs) |attrs| for (attrs[0..c.num_attrs]) |at| if (at.id == .programmatic_stream_serialization and at.value.int == 1) {
                dependent += 1;
                return abi.success;
            };
            plain += 1;
            return abi.success;
        }
    };
    var d: Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuLaunchKernel = Seen.run;
    d.api.cuLaunchKernelEx = Seen.ex;
    const f: Function = .{ .d = &d, .handle = @ptrFromInt(10) };
    var lane: Lane = .{ .mod = undefined, .fns = @splat(@splat(f)), .f32_fns = @splat(@splat(f)), .reduce = @splat(f), .half = @splat(@splat(@splat(f))), .half_below = 0, .prompt = .{ .{ f, f }, .{ f, f } }, .prompt_k32 = .{ f, f }, .clusters = false, .pdl = true };
    const s: Stream = .{ .d = &d, .handle = null };
    const w = try pinned(Weight{ .mode = .bf16, .codes = 0, .scales = 0, .n = 2560, .k = 6144, .npad = 2560 }, 4);
    try lane.matmulOut(s, 0, w.k, 1, w, 0, .bf16, 0x1000); // a decode row: the 16-row tile's 4 slices, then their reduce
    try std.testing.expectEqual(@as(usize, 2), Seen.dependent);
    try std.testing.expectEqual(@as(usize, 0), Seen.plain);
    try lane.matmulOut(s, 0, w.k, 4218, w, 0, .bf16, 0x1000); // the prompt tile does not wait: plain
    try std.testing.expectEqual(@as(usize, 2), Seen.dependent);
    try std.testing.expectEqual(@as(usize, 1), Seen.plain);
    lane.pdl = false;
    try lane.matmulOut(s, 0, w.k, 1, w, 0, .bf16, 0x1000);
    try std.testing.expectEqual(@as(usize, 2), Seen.dependent);
    try std.testing.expectEqual(@as(usize, 3), Seen.plain);
}

test "a cut weight pinned to the whole weight's K slices plans as the whole one at every row count" {
    const whole: Weight = .{ .mode = .bf16, .codes = 0, .scales = 0, .n = 16480, .k = 2560, .npad = 16512 };
    var cut = whole;
    cut.n = 8240;
    cut.npad = 8320;
    try std.testing.expectEqual(@as(u32, 1), splitK(whole.n, whole.k));
    try std.testing.expectEqual(@as(u32, 2), splitK(cut.n, cut.k)); // unpinned, the half would sum two slices
    const kept = try pinned(cut, splitK(whole.n, whole.k));
    for ([_]usize{ 1, 16, 64, 1536 }) |m| for ([_]bool{ false, true }) |cl| {
        try std.testing.expectEqual(plan(m, whole.n, whole.k, cl), planFor(m, kept, cl));
        try std.testing.expectEqual(plan(m, cut.n, cut.k, cl), planFor(m, cut, cl));
    };
    try std.testing.expect(planFor(1536, cut, false).sk != planFor(1536, kept, false).sk);
    try std.testing.expectEqual(splitK(whole.n, whole.k), slices(kept)); // what the BF16 prompt tile folds, too
    try std.testing.expectEqual(splitK(cut.n, cut.k), slices(cut));
    try std.testing.expectEqual(@as(u32, 4), (try pinned(cut, 4)).sk); // 40 groups: 10 a slice
    for ([_]u32{ 0, 3, 8, 16 }) |bad| try std.testing.expectError(error.BadSplit, pinned(cut, bad)); // 8: 5 a slice
}
test {
    _ = @import("qmmf_many.zig");
}

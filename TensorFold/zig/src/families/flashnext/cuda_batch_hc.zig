//! A layer's writeback with its read-out's normalize in one launch, and the native read-out (TF_FLASHNEXT_HC_FUSE).
const std = @import("std");
const wt = @import("cuda_prompt_wt.zig");
const parts = @import("cuda_batch_state.zig");
const tiles = @import("cuda_tiles.zig");

const dims = wt.dims;
const streams = wt.streams;
const wide = wt.wide;
const low = wt.low;
const eps = wt.eps;
const pss_n = (dims / 256) * streams;

/// On by default (the same bits either way); TF_FLASHNEXT_HC_FUSE=0: the writeback and the normalize as two launches.
pub fn on() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_HC_FUSE", true) catch true;
}

/// Whether hc_w's read-out can fuse with a BF16/F32/MODE0 writeback (independent of `pass.pending`).
pub fn fusesTarget(pass: anytype, hc_w: wt.HcW, n: usize, keep: parts.HcKeep) bool {
    if (comptime !@hasField(@TypeOf(pass.*), "tri")) return false;
    return n >= 1 and hc_w.down.native != null and std.meta.eql(keep, parts.HcKeep{}) and dims == 2048 and
        streams == 4 and pass.tri.writebackOwned() and pass.k.forms.hc_fuse and !promptFused(pass, hc_w, n);
}

/// Whether hc_w's read-out takes its normed rows from the writeback: native, nothing kept, unfused.
/// For n < 64, MODE 2 (9x FP32 slots = 72 KiB/row) keeps 8-CTA wb_moe + normalize_cols for LPDDR5X latency hiding on CONC_4/CONC_8; n >= 64 uses warp-vectorized wbn_moe.
pub fn fuses(pass: anytype, hc_w: wt.HcW, n: usize, keep: parts.HcKeep) bool {
    if (comptime !@hasField(@TypeOf(pass.*), "pending_bf16")) return false;
    const low_sms = if (comptime @hasField(@TypeOf(pass.k.*), "native_lane"))
        pass.k.native_lane.prompt_sms < 96
    else
        true;
    const mode2_small = low_sms and n < 64 and pass.pending != null and !pass.pending_bf16 and !pass.pending_f32;
    return !mode2_small and fusesTarget(pass, hc_w, n, keep);
}

/// Whether a prompt pass's rows take tiles.readoutFused: the setting, tiles.fused_rows or more, its BF16 shapes.
/// On high-SM GPUs (TP4 sm_120, >=96 SMs), keep M=128..255 on cluster split-K hc_act_64h (144-288 CTAs) instead of starving at 8-16 CTAs.
pub fn promptFused(pass: anytype, hc_w: wt.HcW, n: usize) bool {
    const min_rows: usize = if (comptime @hasField(@TypeOf(pass.k.*), "native_lane"))
        (if (pass.k.native_lane.prompt_sms >= 96) 256 else tiles.fused_rows)
    else
        tiles.fused_rows;
    return pass.k.forms.readout_fused and pass.hooks.prompt and n >= min_rows and tiles.nativeFused(hc_w);
}

/// The pass's pending writeback with hc_w's normalize in the same launch: the normed rows readoutNative reads.
pub fn writebackNorm(pass: anytype, hc_w: wt.HcW, r0: usize, n: usize) !void {
    const s = pass.s;
    const dummy = s.dummy;
    const h = s.h + r0 * wide * 2;
    const pss = s.pss + r0 * pss_n * 4;
    const inj = s.inj + r0 * streams * 2;
    const norm = s.norm + r0 * wide * 2;
    const rs = pass.rows * dims;
    const scale = hc_w.scale.ptr;
    if (pass.pending == null) return pass.tri.hcWritebackNorm(h, h, pss, dummy, dummy, dummy, dummy, scale, norm, eps, rs, n, dims, streams, 0, 1, 1, 1);
    pass.pending = null;
    if (comptime @hasField(@TypeOf(pass.*), "pending_ipc_moe")) {
        if (pass.pending_ipc_moe != 0 and r0 == 0) {
            const mode = pass.pending_ipc_moe;
            pass.pending_ipc_moe = 0;
            pass.pending_bf16 = false;
            const c = pass.m.collective orelse return error.TensorParallelUnavailable;
            if (mode == 2) return c.ipcArHcWbnShared(pass.stream, h, 0, s.moe_f32, s.shared_out, s.wts, s.slots, inj, scale, norm, eps, n);
            return c.ipcArHcWbnF32(pass.stream, h, 0, s.moe_f32, inj, scale, norm, eps, n);
        }
    }
    if (pass.pending_bf16) {
        pass.pending_bf16 = false;
        return pass.tri.hcWritebackNorm(h, h, pss, s.branch + r0 * dims * 2, inj, dummy, dummy, scale, norm, eps, rs, n, dims, streams, 5, 1, 1, 1);
    }
    if (pass.pending_f32) {
        pass.pending_f32 = false;
        return pass.tri.hcWritebackNorm(h, h, pss, s.moe_f32 + r0 * dims * 4, inj, dummy, dummy, scale, norm, eps, rs, n, dims, streams, 4, 1, 1, 1);
    }
    const y = s.y + r0 * s.slots * dims * 4;
    const wts = s.wts + r0 * s.slots * 4;
    try pass.tri.hcWritebackNorm(h, h, pss, dummy, inj, y, wts, scale, norm, eps, rs, n, dims, streams, 2, s.slots - 1, s.slots, 1);
}

/// A native read-out over rows [r0, r0 + n) whose normed rows are in: fused down+act, fused up+mix (2 launches vs 4).
pub fn readoutNative(pass: anytype, hc_w: wt.HcW, r0: usize, n: usize) !void {
    const s = pass.s;
    const inj = s.inj + r0 * streams * 2;
    const norm = s.norm + r0 * wide * 2;
    const act = s.act + r0 * low * 2;
    const down = hc_w.down.native orelse return error.UnexpectedTensor;
    const up = hc_w.up.native orelse return error.UnexpectedTensor;
    const inj_ptr = if (hc_w.has_inj == 1) inj else act;
    const fused_down = if (hc_w.n_down == down.n and down.k == wide and low == 256 and streams == 4)
        try pass.k.native_lane.tryMatmulHcAct(pass.stream, norm, wide, n, down, act, inj_ptr, hc_w.has_inj == 1)
    else
        false;
    if (!fused_down) {
        if (n * hc_w.n_down * 4 > s.hc_part_bytes) return error.UnexpectedTensor; // one slice within hc_part (hcPartRows)
        try pass.k.nativeMatmul(pass.stream, norm, wide, n, down, s.hc_part, s.native_part, .f32);
        // up is native, so xs_act is never read; skip XS barrier+writes in fn_hc_reduce_act.
        try pass.tri.hcReduceAct(s.hc_part, act, 0, inj_ptr, 1, n, streams, low, hc_w.n_down, hc_w.has_inj);
    }
    // When has_inj==1 (attn_hc / mlp_hc) and projections are native, or has_inj==0 (mixer) and head is native, xsm is never read.
    const skip_xsm = (hc_w.has_inj == 1 and pass.m.layers.len > 0 and pass.m.layers[0].proj.native != null) or
        (hc_w.has_inj == 0 and pass.m.head.native != null);
    const upmix_max: usize = if (comptime @hasField(@TypeOf(pass.k.*), "native_lane"))
        (if (pass.k.native_lane.prompt_sms >= 96) 256 else 128)
    else
        128;
    if (skip_xsm and n < upmix_max and up.scale == 1.0 and up.k == low and low == 256 and up.n == wide and dims == 2048 and streams == 4) {
        const use_96 = up.mode == .fp8g and n > 64 and n <= 96 and pass.k.tiles.hcn_upmix_dtile == 8;
        const bm_idx: usize = if (n <= 16) 0 else if (n <= 32) 1 else if (use_96) 3 else 2;
        const bm: usize = ([4]usize{ 16, 32, 64, 96 })[bm_idx];
        const up_fn = switch (up.mode) {
            .bf16 => pass.k.tiles.hcn_upmix_norm_bf16[bm_idx],
            .fp8g => pass.k.tiles.hcn_upmix_norm_fp8g[bm_idx],
            else => null,
        };
        if (up_fn) |uf| {
            const cuda = @import("cuda");
            var a: cuda.Args = .{};
            a.add(act);
            a.add(up.codes);
            if (up.mode == .fp8g) a.add(up.scales);
            a.add(norm);
            a.add(s.mixed + r0 * dims * 2);
            a.add(@as(c_int, @intCast(n)));
            a.add(@as(c_int, @intCast(dims)));
            const dtile = pass.k.tiles.hcn_upmix_dtile;
            const grid_x: u32 = @intCast(((n + bm - 1) / bm) * (dims / dtile));
            return cuda.launch.launch(uf, .{
                .grid = .{ .x = grid_x, .y = 1, .z = 1 },
                .block = .{ .x = 128, .y = 1, .z = 1 },
                .pdl = pass.k.native_lane.pdl,
            }, pass.stream, &a);
        }
    }
    try pass.k.nativeMatmul(pass.stream, act, low, n, up, s.hc_up, s.native_part, .bf16);
    try pass.tri.hcDenseMix(s.hc_up, norm, s.mixed + r0 * dims * 2, if (skip_xsm) 0 else s.xsm + r0 * (dims / 32) * 4, n, dims, streams);
}

test "fused read-out: on takes the tiles from 768 rows and 0 keeps the five launches" {
    const cuda = @import("cuda");
    const zero: cuda.DeviceBuffer = .{ .d = undefined, .ptr = 0, .len = 0 };
    const hc_w: wt.HcW = .{
        .scale = zero,
        .down = .{ .w = zero, .s = zero, .b = zero, .n = low, .k = wide, .native = cuda.modelopt.bf16Weight(0, low, wide) },
        .up = .{ .w = zero, .s = zero, .b = zero, .n = wide, .k = low, .native = cuda.modelopt.bf16Weight(0, wide, low) },
        .n_down = low,
        .has_inj = 0,
    };
    const Pass = struct {
        k: struct { forms: struct { readout_fused: bool } },
        hooks: struct { prompt: bool },
    };
    const enabled = Pass{ .k = .{ .forms = .{ .readout_fused = true } }, .hooks = .{ .prompt = true } };
    const disabled = Pass{ .k = .{ .forms = .{ .readout_fused = false } }, .hooks = .{ .prompt = true } };
    const decode = Pass{ .k = .{ .forms = .{ .readout_fused = true } }, .hooks = .{ .prompt = false } };
    try std.testing.expect(promptFused(enabled, hc_w, tiles.fused_rows));
    try std.testing.expect(promptFused(enabled, hc_w, 3072));
    try std.testing.expect(!promptFused(disabled, hc_w, 3072));
    try std.testing.expect(!promptFused(enabled, hc_w, tiles.fused_rows - 1));
    try std.testing.expect(!promptFused(decode, hc_w, 3072));
}

//! The batched pass: a chunk of rows through each layer at once, each row's bits those of a one-row pass.

const std = @import("std");
const cuda = @import("cuda");
const gdn = @import("cuda_gdn.zig");
const gdn_fused = @import("cuda_gdn_fused.zig");
const marks = @import("cuda_batch_marks.zig");
const wt = @import("cuda_prompt_wt.zig");
const load = @import("cuda_prompt_load.zig");
const parts = @import("cuda_batch_state.zig");
const late = @import("cuda_batch_late.zig");
const hc = @import("cuda_batch_hc.zig");
const gdn_lanes = @import("cuda_batch_gdn_lanes.zig");
const batch_lanes = @import("cuda_batch_lanes.zig");
const tiles = @import("cuda_tiles.zig");
const tk = @import("cuda_tile_kernels.zig");
const moe_native = @import("cuda_moe_native.zig");
const zs = @import("cuda_zero_slice.zig");
const ops = @import("cuda_batch_ops.zig");
const split_lane = @import("cuda_split_lane.zig");
const loop = @import("cuda_loop.zig");

const layers_n = wt.layers_n;
const linear_n = wt.linear_n;
const dims = wt.dims;
const streams = wt.streams;
const wide = wt.wide;
const low = wt.low;
const eps = wt.eps;
const vocab = wt.vocab;
const experts_n = wt.experts_n;
const moe_w = wt.moe_w;
const tile = wt.tile;
const head_dim = wt.head_dim;
const index_heads = wt.index_heads;
const index_dim = wt.index_dim;
const half = wt.half;
const proj_n = wt.proj_n;
const nch = wt.nch;
const ple_layer = wt.ple_layer;
const ple_tail_n = wt.ple_tail_n;
const hc_sk = wt.hc_sk;
const out_sk = wt.out_sk;
const Q4 = wt.Q4;
const HcW = wt.HcW;
const Layer = load.Layer;
const Heads = @import("cuda_heads.zig").Heads;

/// Normed-stream partial sums a row: D / 256 blocks of each stream.
pub const pss_n = (dims / 256) * streams;
/// Attention rows a _chunks launch takes (its scratch: rows x nch x heads x dim fp32).
pub const att_rows = parts.att_rows;
/// Rows a pass holds at most unless asked for more.
pub const default_chunk = parts.default_chunk;
pub const max_chunk = parts.max_chunk;
const ratio = wt.index_ratio;
const top = wt.index_top;
const idw = wt.index_idw;
const cubin_qmm: [:0]const u8 = "_ZN6tf_qmm10qmm_kernelILi32ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKfPKjS3_S3_PvPfiiiiiii";
/// Pairs an expert item takes: the core rows kernel's tile.
const rows_tile: usize = cuda.experts.RowsExperts.tile;
const plan_small: usize = cuda.grouped.small;

pub fn cint(v: usize) c_int {
    return @intCast(v);
}

fn cdiv(a: usize, b: usize) usize {
    return (a + b - 1) / b;
}
pub const Logits = parts.Logits;
pub const HcKeep = parts.HcKeep;
pub const LayerKeep = parts.LayerKeep;
pub const Keep = parts.Keep;
pub const Span = parts.Span;
pub const MoeAdd = parts.MoeAdd;
pub const pocket_stride = parts.pocket_stride;
pub const Hooks = parts.Hooks;
pub const Mark = parts.Mark;
pub const max_marks = parts.max_marks;
pub const late_rows = parts.late_rows;
pub const late_store = parts.late_store;
pub const lateStoreFor = parts.lateStoreFor;
pub const late_row_bytes = parts.late_row_bytes;
pub const Kernels = parts.Kernels;
const Gdn = @import("cuda_batch_kernels.zig").Gdn;
pub const Scratch = parts.Scratch;
pub const SeqState = parts.SeqState;
pub const scoreStride = parts.scoreStride;
pub const scoreBytes = parts.scoreBytes;
pub const Lane = parts.Lane;
pub const Model = parts.Model;
const Gather = parts.Gather;

pub fn Pass(comptime Tri: type) type {
    return struct {
        const Self = @This();

        gpa: std.mem.Allocator,
        io: std.Io,
        stream: cuda.Stream,
        tri: Tri,
        k: *const Kernels,
        s: *Scratch,
        m: Model,
        seq: SeqState,
        hooks: Hooks,
        /// A decode round: row r is lanes[r]'s token at its own position and state; empty, the rows continue `seq`.
        lanes: []const Lane = &.{},
        rows: usize = 0,
        pos0: usize = 0,
        /// The MoE write-back the next layer (or the head) applies first, and the layer it came from.
        pending: ?usize = null,
        /// Physical decoder layer index currently running in runLayer (used by sidecar hooks).
        current_layer: usize = 0,
        /// K slices the last out projection wrote to part (1 when the prompt tile folded them).
        out_slices: usize = out_sk,
        prepared: bool = false,
        /// The pending write-back's branch sits in fp32 in moe_f32 (something added to it, or it is kept).
        pending_f32: bool = false,
        /// The pending write-back's branch sits in bf16 in s.branch (direct from TP BF16 AllReduce, MODE 5).
        pending_bf16: bool = false,
        /// Pending MoE IPC AllReduce deferred to fuse into the next layer's hc_writeback[_norm] (0=none, 1=f32, 2=shared, 3=ar2_f32).
        pending_ipc_moe: u8 = 0,
        /// Allow moe_native to defer its IPC AllReduce into the next hc_writeback[_norm].
        defer_moe_ipc: bool = false,
        /// Allow moe_native to defer its prefill two-shot IPC AR into the next hc_writeback<5,8,4>.
        defer_moe_ar2: bool = false,
        /// This layer's out_proj/o_proj left its BF16 AllReduced branch in s.branch (MODE 5 writeback, 0 bf16ToF32).
        out_bf16: bool = false,
        /// Allow split_lane.out to defer its IPC AllReduce into this layer's mlp_hc writeback_norm.
        defer_out_ipc: bool = false,
        /// Allow split_lane.out to defer its prefill two-shot IPC AR into this layer's mlp_hc writeback<5,8,4>.
        defer_out_ar2: bool = false,
        /// split_lane.out deferred its BF16 IPC AllReduce into s.branch for fused mlp_hc writeback_norm.
        out_ipc_bf16: bool = false,
        /// split_lane.out deferred its prefill BF16 two-shot IPC AR into s.branch for fused mlp_hc writeback<5,8,4>.
        out_ipc_ar2_bf16: bool = false,
        /// This layer's out projection leaves part's other slices alone; its writeback adds the zero slice once.
        zero_slices: bool = false,
        /// stageWindow queued the pass's uploads (ids, positions, n-gram rows): it launches kernels alone (graphs).
        staged: bool = false,
        /// This round's lanes take their attention in one launch a kernel (batch_lanes, TF_FLASHNEXT_ATTN_LANES).
        lanes_attn: bool = false,

        // ---- launches ----------------------------------------------------------------------------------------

        /// qmm.cu's arithmetic over m rows into out (bf16) or part (fp32 K slices); returns the slices (1 when folded).
        pub fn lane(self: *Self, x: u64, xs: u64, w: Q4, out: u64, part: u64, m: usize, sk: usize) !usize {
            if (try zs.lane(self.k, self.stream, self.s, self.zero_slices, x, w, part, m, sk)) |one| return one;
            return tiles.matmul(self.k, self.stream, x, xs, w, out, part, self.s.native_part, m, sk);
        }
        pub fn sumSlices(self: *Self, part: u64, out: u64, bf16: bool, n: usize, sk: usize) !void {
            return ops.sumSlices(self.k, self.stream, part, out, bf16, n, sk);
        }
        pub fn shiftWindow(self: *Self, win: u64, rows_ptr: u64, stride: usize, n: usize, taps: usize, c: usize) !void {
            return ops.shiftWindow(self.k, self.stream, win, rows_ptr, stride, n, taps, c);
        }
        /// rows x width 16-bit columns from src (src_pitch values a row) to dst (dst_pitch); dst 0: none.
        pub fn copyCols(self: *Self, src: u64, src_pitch: usize, dst: u64, dst_pitch: usize, width: usize, rows: usize) !void {
            return ops.copyCols(self.k, self.stream, src, src_pitch, dst, dst_pitch, width, rows);
        }
        /// The adds to layer `l`'s MoE output: a training pass's, else the model's pockets; null: none there.
        pub fn addAt(self: *const Self, l: usize) ?MoeAdd {
            const m = self.hooks.moe_add orelse self.m.pocket orelse return null;
            return if (m.at(l)) m else null;
        }

        pub fn copy(self: *Self, dst: u64, src: u64, n: usize) !void {
            if (dst == 0 or n == 0) return;
            const d = self.stream.d;
            try d.check(d.api.cuMemcpyDtoDAsync_v2(dst, src, n, self.stream.handle), "cuMemcpyDtoDAsync");
        }

        /// A queued copy from pinned host bytes (the scratch's staging), which must stay unchanged until it lands.
        pub fn upload(self: *Self, dst: u64, bytes: []const u8) !void {
            try self.s.upload(dst, bytes);
        }

        // ---- the blocks ----------------------------------------------------------------------------------------

        /// The pending MoE output (or none: mode 0, the streams' sums alone) written back into rows [r0, r0 + n).
        pub fn writeback(self: *Self, r0: usize, n: usize) !void {
            return self.writebackTo(r0, n, 0);
        }

        /// writeback with optional distinct output buffer `hout_opt` (0: in-place into s.h) to skip 71 MiB Layer-39 D2D copies.
        pub fn writebackTo(self: *Self, r0: usize, n: usize, hout_opt: u64) !void {
            const s = self.s;
            const dummy = s.dummy;
            const h = s.h + r0 * wide * 2;
            const hout = if (hout_opt != 0) hout_opt else h;
            const pss = s.pss + r0 * pss_n * 4;
            const inj = s.inj + r0 * streams * 2;
            const rs = self.rows * dims;
            if (self.pending == null) {
                try self.tri.hcWriteback(h, hout, pss, dummy, "*bf16", dummy, dummy, "*bf16", dummy, "*bf16", rs, n, dims, streams, 0, 1, 1, 1);
                return;
            }
            self.pending = null;
            if (self.pending_ipc_moe != 0) {
                const mode = self.pending_ipc_moe;
                self.pending_ipc_moe = 0;
                self.pending_bf16 = false;
                const c = self.m.collective orelse return error.TensorParallelUnavailable;
                if (mode == 3 and r0 == 0 and n == self.rows and c.canAr2HcWb(n)) {
                    try c.ipcAr2HcWbF32To(self.stream, s.moe_f32, h, hout, pss, inj, n);
                    return;
                }
                if (r0 == 0 and n == self.rows and hout == h and c.canFusedHcWb(n)) {
                    if (mode == 2) {
                        try c.ipcArHcWbShared(self.stream, h, s.moe_f32, s.shared_out, s.wts, s.slots, inj, n);
                    } else {
                        try c.ipcArHcWbF32(self.stream, h, s.moe_f32, inj, n);
                    }
                    return;
                }
                if (mode == 2) {
                    if (!try c.trySumSharedToBf16(self.stream, s.moe_f32, s.shared_out, s.wts, s.branch, self.rows, dims, s.slots)) {
                        try self.k.fp8.sharedWeightedAddToBf16(self.stream, s.moe_f32, s.shared_out, s.wts, s.branch, self.rows, dims, s.slots);
                        try c.sumBf16(self.stream, s.branch, self.rows * dims);
                    }
                } else {
                    if (!try c.trySumF32ToBf16(self.stream, s.moe_f32, s.branch, self.rows * dims)) {
                        try ops.f32ToBf16(self.k, self.stream, s.moe_f32, s.branch, self.rows * dims);
                        try c.sumBf16(self.stream, s.branch, self.rows * dims);
                    }
                }
                try self.tri.hcWriteback(h, hout, pss, s.branch + r0 * dims * 2, "*bf16", inj, dummy, "*bf16", dummy, "*bf16", rs, n, dims, streams, 5, 1, 1, 1);
                return;
            }
            if (self.pending_bf16) {
                self.pending_bf16 = false;
                try self.tri.hcWriteback(h, hout, pss, s.branch + r0 * dims * 2, "*bf16", inj, dummy, "*bf16", dummy, "*bf16", rs, n, dims, streams, 5, 1, 1, 1);
                return;
            }
            if (self.pending_f32) {
                // the fp32 branch rounded once, as MODE 2 rounds its sum (a slice of one)
                self.pending_f32 = false;
                try self.tri.hcWriteback(h, hout, pss, s.moe_f32 + r0 * dims * 4, "*fp32", inj, dummy, "*bf16", dummy, "*bf16", rs, n, dims, streams, 4, 1, 1, 1);
                return;
            }
            const y = s.y + r0 * s.slots * dims * 4;
            const wts = s.wts + r0 * s.slots * 4;
            try self.tri.hcWriteback(h, hout, pss, dummy, "*bf16", inj, y, "*fp32", wts, "*fp32", rs, n, dims, streams, 2, s.slots - 1, s.slots, 1);
        }

        /// A read-out over rows [r0, r0 + n) of the streams: mixed and its group sums, and the inject gates.
        pub fn readout(self: *Self, hc_w: HcW, r0: usize, n: usize) !void {
            return self.readoutKeep(hc_w, r0, n, .{});
        }

        /// readout, keeping what its backward reads (rows r0 = 0 on): the streams, normed rows, v, up rows, gates.
        pub fn readoutKeep(self: *Self, hc_w: HcW, r0: usize, n: usize, keep: HcKeep) !void {
            const s = self.s;
            const h = s.h + r0 * wide * 2;
            const pss = s.pss + r0 * pss_n * 4;
            const inj = s.inj + r0 * streams * 2;
            const norm = s.norm + r0 * wide * 2;
            const act = s.act + r0 * low * 2;
            const xs_act = s.xs_act + r0 * (low / 32) * 4;
            if (hc_w.down.native != null) {
                if (std.meta.eql(keep, HcKeep{}) and hc.promptFused(self, hc_w, n)) return tiles.readoutFused(self.tri, self.k, self.stream, self.s, hc_w, r0, n);
                try self.tri.hcNormalize(h, pss, hc_w.scale.ptr, norm, eps, n, dims, streams);
                return hc.readoutNative(self, hc_w, r0, n);
            }
            if (n >= self.k.forms.readout_rows and self.tri.readoutTilesOwned() and std.meta.eql(keep, HcKeep{})) return tiles.readout(self.tri, self.k, self.stream, self.s, hc_w, r0, n);
            try self.copy(keep.h, h, n * wide * 2);
            if (hc_sk * n * hc_w.n_down * 4 > s.hc_part_bytes) return error.UnexpectedTensor;
            try self.tri.hcDown(h, pss, hc_w.scale.ptr, norm, hc_w.down.w.ptr, hc_w.down.s.ptr, hc_w.down.b.ptr, s.dn, s.hc_part, eps, n, hc_w.n_down, wide, dims, dims / 256, streams, hc_sk);
            if (keep.v != 0) try self.sumSlices(s.hc_part, keep.v, false, n * hc_w.n_down, hc_sk);
            const inj_ptr = if (hc_w.has_inj == 1) inj else act;
            try self.tri.hcReduceAct(s.hc_part, act, xs_act, inj_ptr, hc_sk, n, streams, low, hc_w.n_down, hc_w.has_inj);
            const mixed = s.mixed + r0 * dims * 2;
            const xsm = s.xsm + r0 * (dims / 32) * 4;
            if (keep.up != 0) {
                try self.tri.hcUpmixUp(act, xs_act, hc_w.up.w.ptr, hc_w.up.s.ptr, hc_w.up.b.ptr, norm, mixed, xsm, keep.up, n, wide, low, dims, streams);
            } else try self.tri.hcUpmix(act, xs_act, hc_w.up.w.ptr, hc_w.up.s.ptr, hc_w.up.b.ptr, norm, mixed, xsm, n, wide, low, dims, streams);
            try self.copy(keep.normed, norm, n * wide * 2);
            if (hc_w.has_inj == 1) try self.copy(keep.inject, inj, n * streams * 2);
        }

        pub fn pleBlock(self: *Self, lw: *const Layer, ids: []const u32) !void {
            const s = self.s;
            const n = self.rows;
            // the rows' n-gram embeddings (host gathers from the mapped table) are already uploaded by `stage`
            _ = ids;
            _ = try self.lane(s.ple_emb, s.ple_xs, lw.key, s.ple_keys, s.dummy, n, 1);
            if (lw.val.native) |vw| {
                // Native FP8/NVFP4 lane writes BF16 directly into s.ple_vals (reuse W8A8 fp8_q when key just quantized s.ple_emb).
                const reuse = if (lw.key.native) |kw|
                    kw.mode == .fp8g and vw.mode == .fp8g and
                        (self.k.native_lane.usesPromptFp8g(n, kw) or self.k.native_lane.usesMidFp8g(n, kw))
                else
                    false;
                if (reuse) {
                    try self.k.nativeMatmulReuse(self.stream, s.ple_emb, dims, n, vw, s.ple_vals, s.native_part, .bf16);
                } else {
                    _ = try self.lane(s.ple_emb, s.ple_xs, lw.val, s.ple_vals, s.dummy, n, 1);
                }
            } else {
                const vsk = try self.lane(s.ple_emb, s.ple_xs, lw.val, s.dummy, s.ple_part, n, 4);
                try self.sumSlices(s.ple_part, s.ple_vals, true, n * dims, vsk);
            }
            try self.tri.pleGate(s.ple_keys, s.ple_vals, s.h, lw.nk.ptr, lw.nq.ptr, s.ple_gated, s.ple_pss, eps, n, dims, streams);
            if (self.lanes.len == 0) {
                try self.tri.pleConv(s.ple_gated, s.ple_pss, lw.nc.ptr, self.seq.tail.ptr, lw.ple_cw.ptr, s.h, s.h, s.ple_nrow, eps, n, dims, streams, 4, 3);
                try marks.tails(self);
                try self.shiftWindow(self.seq.tail.ptr, s.ple_nrow, wide, n, ple_tail_n, wide);
                return;
            }
            // shared rounds: single device-table pleConv + pleShift when lanes_attn is active (decouples SharedKey from l.rows!).
            if (self.lanes_attn) {
                if (self.k.ple_conv_lanes) |f_conv| if (self.k.ple_shift_lanes) |f_shift| {
                    const extra = s.lanes_tab + parts.lanes_extra_off;
                    const li = s.lanes_tab + parts.lanes_ints_off;
                    var a1: cuda.Args = .{};
                    for ([_]u64{ s.ple_gated, s.ple_pss, lw.nc.ptr, extra, li, lw.ple_cw.ptr, s.h, s.h, s.ple_nrow }) |v| a1.add(v);
                    a1.add(eps);
                    for ([_]c_int{ cint(dims), cint(streams), 4, 3 }) |v| a1.add(v);
                    try cuda.launch.launch(f_conv, .{ .grid = .{ .x = @intCast(n), .y = @intCast(cdiv(wide, 512)) }, .block = .{ .x = 512 } }, self.stream, &a1);
                    var a2: cuda.Args = .{};
                    for ([_]u64{ extra, li, s.ple_nrow }) |v| a2.add(v);
                    a2.add(cint(ple_tail_n));
                    a2.add(cint(wide));
                    try cuda.launch.launch(f_shift, .{ .grid = .{ .x = @intCast(cdiv(wide, 256)), .y = @intCast(self.lanes.len) }, .block = .{ .x = 256 } }, self.stream, &a2);
                    return;
                };
            }
            var row0: usize = 0;
            for (self.lanes) |l| {
                const g = row0 * wide * 2;
                try self.tri.pleConv(s.ple_gated + g, s.ple_pss + row0 * streams * 4, lw.nc.ptr, l.seq.tail.ptr, lw.ple_cw.ptr, s.h + g, s.h + g, s.ple_nrow + g, eps, l.rows, dims, streams, 4, 3);
                try self.shiftWindow(l.seq.tail.ptr, s.ple_nrow + g, wide, l.rows, ple_tail_n, wide);
                row0 += l.rows;
            }
        }

        pub fn gdnBlock(self: *Self, lw: *const Layer, layer: usize, li: usize, keep: LayerKeep) !void {
            const s = self.s;
            const n = self.rows;
            const h = lw.heads;
            const g = try self.k.gdnSet(h); // before any launch: the full kernels, or the _h8 twins for a rank's half
            const pw = h.projWidth();
            const cd = h.convDim();
            _ = try self.lane(s.mixed, s.xsm, lw.proj, s.proj, s.dummy, n, 1);
            const fused = self.lanes.len == 0 and (n >= 64 or marks.inPass(self)) and self.k.forms.gdn_fused;
            const cuts = try marks.cuts(self, li, fused);
            if (fused and keep.log != 0) return error.UnexpectedTensor;
            const use_wy = fused and n >= 64 and cuts[0].row == 0 and cuts[1].row == 0;
            const wy3_need = ((n + 31) / 32) * h.nv * parts.gdn_wy3_slot_bytes;
            const wy3_ok = (h.nv <= 16 and n >= 64) or (self.k.sms >= 96 and n >= 256);
            const use_wy3 = fused and cuts[0].row == 0 and cuts[1].row == 0 and wy3_ok and wy3_need <= s.cap * s.slots * dims * 4;
            const use_wy_norm = false; // 2-CTA cluster DSMEM regressed GB10 prefill vs 64-reg fn_gdn_wy + fn_gdn_norm_bf16
            // Fuse keep.proj[0..cd] + keep.hist into fn_gdn_front_log_keep on CONC_1 MTP (-60 D2D copies/step + repairs gdn_proj->front PDL!).
            const fuse_front_keep = self.lanes.len == 0 and !fused and keep.log != 0 and
                (comptime @hasDecl(@TypeOf(self.k.*), "gdnExtra")) and ((try self.k.gdnExtra(h)).front_log_keep != null);
            if (self.lanes.len == 0 and !fuse_front_keep) {
                try self.copy(keep.proj, s.proj, n * pw * 2);
                try self.copy(keep.hist, self.seq.conv[li].ptr, (gdn.taps - 1) * cd * 2);
            }
            const single_lane_norm_shift = self.lanes.len <= 1 and !fused and !use_wy and !use_wy3 and
                (comptime @hasDecl(@TypeOf(self.k.*), "gdnExtra")) and
                ((try self.k.gdnExtra(h)).norm_shift != null);
            var lanes_deferred_shift = false;
            // Check if out_proj takes pre-quantized W8A8 fp8_q -> fuse 1x64 kin() quant into wy3::out_norm / norm_bf16_shift (-30 launches & -503 MB..2.01 GB/chunk!).
            var out_q_ptr: u64 = 0;
            var out_s_ptr: u64 = 0;
            var out_reuse_q = false;
            const has_attn_sidecar = if (self.m.sidecar) |sc| sc.hasAttnOut(layer) else false;
            if (!has_attn_sidecar) {
                if (lw.out.native) |nw| {
                    const nl = self.k.native_lane;
                    if (nw.mode == .fp8g and (lw.dense_cut != null or self.zero_slices) and (nl.usesPromptFp8g(n, nw) or nl.usesMidFp8g(n, nw))) {
                        if (nl.fp8_q) |buf| {
                            const xq_b = (n * nw.k + 255) / 256 * 256;
                            const xs_b = (nw.k / cuda.qmmf.group) * n * 4;
                            if (xq_b + xs_b <= buf.len) {
                                out_q_ptr = buf.ptr;
                                out_s_ptr = buf.ptr + xq_b;
                            }
                        }
                    }
                }
            }
            if (use_wy3) {
                const st = self.seq.state[li].ptr;
                const in: gdn_fused.In = .{ .proj = s.proj, .conv = self.seq.conv[li].ptr, .cw = lw.cw.ptr, .a_log = lw.a_log.ptr, .dt = lw.dt.ptr, .state = st, .state_out = if (keep.state_out != 0) keep.state_out else st, .norm = lw.norm.ptr, .heads = h, .cuts = cuts };
                const xs_ptr: u64 = if (lw.out.native != null) 0 else s.gxs;
                const bf16_out: u64 = if (out_q_ptr != 0) 0 else s.gout;
                try gdn_fused.launchWy3(g.wy3_prep, g.wy3_recur, g.wy3_recur_c2, g.wy3_out, self.stream, in, n, s.y, bf16_out, xs_ptr, true, self.k.native_lane.pdl and self.k.sms >= 96, self.k.native_lane.clusters, out_q_ptr, out_s_ptr);
                out_reuse_q = out_q_ptr != 0;
            } else if (use_wy_norm) {
                const st = self.seq.state[li].ptr;
                const in: gdn_fused.In = .{ .proj = s.proj, .conv = self.seq.conv[li].ptr, .cw = lw.cw.ptr, .a_log = lw.a_log.ptr, .dt = lw.dt.ptr, .state = st, .state_out = if (keep.state_out != 0) keep.state_out else st, .norm = lw.norm.ptr, .heads = h, .cuts = cuts };
                try gdn_fused.launchWyNorm(g.wy_norm, self.stream, in, n, s.gout);
            } else if (use_wy) {
                const st = self.seq.state[li].ptr;
                const in: gdn_fused.In = .{ .proj = s.proj, .conv = self.seq.conv[li].ptr, .cw = lw.cw.ptr, .a_log = lw.a_log.ptr, .dt = lw.dt.ptr, .state = st, .state_out = if (keep.state_out != 0) keep.state_out else st, .norm = lw.norm.ptr, .heads = h, .cuts = cuts };
                try gdn_fused.launchWy(g.wy, self.stream, in, n, s.ys);
            } else if (fused) {
                // the three in one kernel a value head: the same per-row op sequences, no fp32 rows through memory
                const st = self.seq.state[li].ptr;
                const in: gdn_fused.In = .{ .proj = s.proj, .conv = self.seq.conv[li].ptr, .cw = lw.cw.ptr, .a_log = lw.a_log.ptr, .dt = lw.dt.ptr, .state = st, .state_out = if (keep.state_out != 0) keep.state_out else st, .norm = lw.norm.ptr, .heads = h, .cuts = cuts };
                try gdn_fused.launch(g.fused, self.stream, in, n, s.gout, s.gxs);
            } else if (self.lanes.len == 0 and keep.log != 0) {
                // pending rows (supported on TP1, TP2, TP4 via per-head _h8/_h4 kernels): the window goes into the log after them
                if (!fuse_front_keep or !try late.frontKeep(self.k, self.stream, lw, s.proj, self.seq.conv[li].ptr, n, s.gq, keep)) {
                    try late.front(self.k, self.stream, lw, s.proj, self.seq.conv[li].ptr, n, s.gq, keep);
                }
                try late.chain(self.k, self.stream, h, s.gq, keep, self.seq.state[li].ptr, n, s.ys);
            } else if (self.lanes.len == 0) {
                try self.gdnFront(g, lw, s.proj, self.seq.conv[li].ptr, n, s.gq, s.gk, s.gv, s.ggb);
                try self.gdnChain(g, h, s.gq, s.gk, s.gv, s.ggb, self.seq.state[li].ptr, keep.state_out, n, s.ys);
            } else if (!try gdn_lanes.onceDeferShift(self, lw, layer, li, &lanes_deferred_shift)) {
                // shared rounds: each lane's rows kept, fronted and chained on its own conv window and state
                var row0: usize = 0;
                for (self.lanes) |l| {
                    const lk: LayerKeep = if (l.keep) |kp| kp.gdnAt(layer, li) else .{};
                    const proj = s.proj + row0 * pw * 2;
                    const qk = row0 * h.nk * gdn.dk * 4;
                    const v = row0 * h.valueDim() * 4;
                    const gb = row0 * h.nv * 2 * 4;
                    if (lk.log != 0 and try late.frontKeep(self.k, self.stream, lw, proj, l.seq.conv[li].ptr, l.rows, s.gq + qk, lk)) {
                        try late.chain(self.k, self.stream, h, s.gq + qk, lk, l.seq.state[li].ptr, l.rows, s.ys + v);
                    } else {
                        try self.copy(lk.proj, proj, l.rows * pw * 2);
                        try self.copy(lk.hist, l.seq.conv[li].ptr, (gdn.taps - 1) * cd * 2);
                        if (lk.log != 0) {
                            try late.front(self.k, self.stream, lw, proj, l.seq.conv[li].ptr, l.rows, s.gq + qk, lk);
                            try late.chain(self.k, self.stream, h, s.gq + qk, lk, l.seq.state[li].ptr, l.rows, s.ys + v);
                        } else {
                            try self.gdnFront(g, lw, proj, l.seq.conv[li].ptr, l.rows, s.gq + qk, s.gk + qk, s.gv + v, s.ggb + gb);
                            try self.gdnChain(g, h, s.gq + qk, s.gk + qk, s.gv + v, s.ggb + gb, l.seq.state[li].ptr, lk.state_out, l.rows, s.ys + v);
                        }
                    }
                    // When lanes.len == 1 and norm_shift is available, defer conv shift into fused norm_shift below (-30 launches + PDL!).
                    if (!(self.lanes.len == 1 and single_lane_norm_shift)) {
                        try self.shiftWindow(l.seq.conv[li].ptr, proj, pw, l.rows, gdn.taps - 1, cd);
                    }
                    row0 += l.rows;
                }
            }
            var shifted_in_norm = false;
            if (!fused or (use_wy and !use_wy3 and !use_wy_norm)) {
                const xs_ptr: u64 = if (lw.out.native != null) 0 else s.gxs;
                const norm_pdl = self.k.native_lane.pdl and (!use_wy or self.k.sms >= 96);
                if (lanes_deferred_shift) {
                    const tp: u64 = s.gdn_lanes_tab + li * @sizeOf(gdn_lanes.GdnLanes);
                    const f_nls = (try self.k.gdnExtra(h)).norm_lanes_shift_tab.?;
                    try gdn_fused.normLanesShiftTab(f_nls, self.stream, s.ys, s.proj, lw.norm.ptr, s.gout, xs_ptr, tp, n, h, norm_pdl);
                    shifted_in_norm = true;
                } else if (use_wy and !use_wy3 and !use_wy_norm and g.norm_bf16_shift != null) {
                    const bf16_out: u64 = if (out_q_ptr != 0) 0 else s.gout;
                    try gdn_fused.normBf16ShiftQ(g.norm_bf16_shift.?, self.stream, s.ys, s.proj, lw.norm.ptr, bf16_out, xs_ptr, self.seq.conv[li].ptr, out_q_ptr, out_s_ptr, n, h, norm_pdl);
                    out_reuse_q = out_q_ptr != 0;
                    shifted_in_norm = true;
                } else if (single_lane_norm_shift) {
                    const ex_ns = (try self.k.gdnExtra(h)).norm_shift;
                    if (ex_ns) |fns| {
                        const conv_ptr = if (self.lanes.len == 1) self.lanes[0].seq.conv[li].ptr else self.seq.conv[li].ptr;
                        try gdn_fused.normShift(fns, self.stream, s.ys, s.proj, lw.norm.ptr, s.gout, xs_ptr, conv_ptr, n, h, norm_pdl);
                        shifted_in_norm = true;
                    }
                }
                if (!shifted_in_norm) {
                    try gdn_fused.norm(if (use_wy) g.norm_bf16 else g.norm, self.stream, s.ys, s.proj, lw.norm.ptr, s.gout, xs_ptr, n, h, norm_pdl);
                }
            }
            if (self.lanes.len == 0 and !use_wy3 and !shifted_in_norm) try self.shiftWindow(self.seq.conv[li].ptr, s.proj, pw, n, gdn.taps - 1, cd);
            self.out_slices = try split_lane.outReuse(self, s.gout, s.gxs, lw, out_reuse_q);
        }

        /// fn_gdn_front over `rows` projection rows after the conv window `conv`.
        fn gdnFront(self: *Self, g: *const Gdn, lw: *const Layer, proj: u64, conv: u64, rows: usize, gq: u64, gk: u64, gv: u64, ggb: u64) !void {
            var f: cuda.Args = .{};
            f.add(proj);
            f.add(conv);
            f.add(lw.cw.ptr);
            f.add(lw.a_log.ptr);
            f.add(lw.dt.ptr);
            f.add(gq);
            f.add(gk);
            f.add(gv);
            f.add(ggb);
            try cuda.launch.launch(g.front, .{ .grid = .{ .x = @intCast(rows), .y = lw.heads.nk + lw.heads.nv }, .block = .{ .x = 256 }, .pdl = self.k.native_lane.pdl }, self.stream, &f);
        }

        /// fn_gdn_rows over `rows` rows from `state`, in place or (state_out) to fn_gdn_rows_to's; readouts into ys.
        fn gdnChain(self: *Self, g: *const Gdn, h: Heads, gq: u64, gk: u64, gv: u64, ggb: u64, state: u64, state_out: u64, rows: usize, ys: u64) !void {
            var a: cuda.Args = .{};
            a.add(gq);
            a.add(gk);
            a.add(gv);
            a.add(ggb);
            a.add(state);
            const form = gdn.chainForm(rows, state_out, self.k.forms.gdn_chain_tpr);
            if (form == .chain_tpr) {
                // two threads a state row (fn_gdn_chain_tpr), fn_gdn_rows' bits; in place without a rollback copy
                a.add(if (state_out != 0) state_out else state);
                a.add(cint(rows));
                a.add(ys);
                return cuda.launch.launch(g.chain_tpr, .{ .grid = .{ .x = h.nv }, .block = .{ .x = 256 }, .shared = parts.chain_tpr_smem }, self.stream, &a);
            }
            if (state_out != 0) a.add(state_out);
            a.add(cint(rows));
            a.add(ys);
            const v_blocks: u32 = if (h.nv == 8) gdn.dv else gdn.dv / 16;
            const blk: u32 = if (h.nv == 8) 32 else 128;
            try cuda.launch.launch(if (form == .chain_to) g.chain_to else g.chain, .{ .grid = .{ .x = h.nv, .y = v_blocks }, .block = .{ .x = blk }, .pdl = self.k.native_lane.pdl }, self.stream, &a);
        }

        pub fn attnBlock(self: *Self, lw: *const Layer, ai: usize) !void {
            return self.attnBlockKeep(lw, ai, .{});
        }

        /// Projection, rope and only the KV/indexer cache writes for a prompt whose proposal outputs are unread.
        pub fn attnBlockCache(self: *Self, lw: *const Layer, ai: usize) !void {
            return @import("cuda_batch_cache.zig").block(self, lw, ai);
        }

        /// attnBlock, keeping its q|gate, k and v projections and o_proj's input.
        pub fn attnBlockKeep(self: *Self, lw: *const Layer, ai: usize, keep: LayerKeep) !void {
            const s = self.s;
            const n = self.rows;
            const pa = s.proj;
            const h = lw.heads;
            const pn = h.projN();
            _ = try self.lane(s.mixed, s.xsm, lw.proj, pa, s.dummy, n, 1);
            const qw2 = h.q * 2 * head_dim;
            const kw = h.kv * head_dim;
            try self.copyCols(pa, pn, keep.pq, qw2, qw2, n);
            try self.copyCols(pa + qw2 * 2, pn, keep.pk, kw, kw, n);
            try self.copyCols(pa + (qw2 + kw) * 2, pn, keep.pv, kw, kw, n);
            const gated = if (keep.gated != 0) keep.gated else s.gated;
            const gate_xs: u64 = if (lw.out.native != null and (comptime @hasDecl(@TypeOf(self.tri), "gateOwned")) and self.tri.gateOwned()) 0 else s.gxs_attn;
            var gate_done = false;
            var attn_reuse_q = false;
            if (self.lanes_attn) {
                try batch_lanes.attn(self, lw, ai, pa, gated, gate_xs);
                gate_done = true;
            } else if (self.lanes.len > 0) {
                // shared rounds: each lane's rope, cache writes, selection and attention on its own stream's caches
                const own_seq = self.seq;
                const own_pos0 = self.pos0;
                defer {
                    self.seq = own_seq;
                    self.pos0 = own_pos0;
                }
                if (self.lanes.len == 1) {
                    // Single-lane verify (e.g. TP4 CONC_1 single_reduced or single-lane Engine.round): fuse merge + attnGate (-10 launches + -10 s.ao roundtrips!).
                    const l = self.lanes[0];
                    self.seq = l.seq;
                    self.pos0 = l.pos;
                    gate_done = try self.attnRowsGate(lw, ai, pa, l.rows, .{ .pos = s.pos, .q = s.q, .iq = s.iq, .ao = s.ao }, gated, gate_xs, 0, 0);
                } else {
                    var row0: usize = 0;
                    for (self.lanes, 0..) |l, i| {
                        self.seq = l.seq;
                        self.pos0 = l.pos;
                        try self.attnRows(lw, ai, pa + row0 * pn * 2, l.rows, .{ .pos = s.pos + i * 16, .q = s.q + row0 * h.q * head_dim * 2, .iq = s.iq + row0 * index_heads * index_dim * 2, .ao = s.ao + row0 * h.q * head_dim * 2 });
                        row0 += l.rows;
                    }
                }
            } else {
                var out_q_ptr: u64 = 0;
                var out_s_ptr: u64 = 0;
                const has_attn_sidecar = if (self.m.sidecar) |sc| sc.hasAttnOut(self.current_layer) else false;
                if (!has_attn_sidecar and keep.gated == 0 and gate_xs == 0) {
                    if (lw.out.native) |nw| {
                        const nl = self.k.native_lane;
                        if (nw.mode == .fp8g and (lw.dense_cut != null or self.zero_slices) and (nl.usesPromptFp8g(n, nw) or nl.usesMidFp8g(n, nw))) {
                            if (nl.fp8_q) |buf| {
                                const xq_b = (n * nw.k + 255) / 256 * 256;
                                const xs_b = (nw.k / cuda.qmmf.group) * n * 4;
                                if (xq_b + xs_b <= buf.len) {
                                    out_q_ptr = buf.ptr;
                                    out_s_ptr = buf.ptr + xq_b;
                                }
                            }
                        }
                    }
                }
                gate_done = try self.attnRowsGate(lw, ai, pa, n, .{ .pos = s.pos, .q = s.q, .iq = s.iq, .ao = s.ao }, gated, gate_xs, out_q_ptr, out_s_ptr);
                attn_reuse_q = gate_done and out_q_ptr != 0 and n > att_rows and self.tri.fusedAttentionOwned() and (comptime @hasDecl(@TypeOf(self.tri), "fusedGateQOwned")) and self.tri.fusedGateQOwned();
            }
            if (!gate_done) try self.tri.attnGate(s.ao, pa, gated, gate_xs, n, pn, h.q, head_dim);
            self.out_slices = try split_lane.outReuse(self, gated, s.gxs_attn, lw, attn_reuse_q);
        }

        /// Where attnRows reads its rows' positions (16 bytes apart) and writes queries, indexer queries and outputs.
        pub const RowsAt = @import("cuda_batch_cache.zig").RowsAt;

        /// `n` rows of rope, KV/indexer cache writes and pooling, without proposal scores or attention outputs.
        pub fn attnRowsCache(self: *Self, lw: *const Layer, ai: usize, pa: u64, n: usize, at: RowsAt) !void {
            return @import("cuda_batch_cache.zig").rows(self, lw, ai, pa, n, at);
        }
        /// `n` rows of attention and all of its proposal outputs; the default full path.
        pub fn attnRows(self: *Self, lw: *const Layer, ai: usize, pa: u64, n: usize, at: RowsAt) !void {
            _ = try self.attnRowsGate(lw, ai, pa, n, at, 0, 0, 0, 0);
        }
        /// `n` rows of attention, optionally fusing merge + attn_gate (+ direct 1x64 kin() FP8G quant into gate_q/gate_s).
        fn attnRowsGate(self: *Self, lw: *const Layer, ai: usize, pa: u64, n: usize, at: RowsAt, gate_out: u64, gate_xs: u64, gate_q: u64, gate_s: u64) !bool {
            try self.attnRowsCache(lw, ai, pa, n, at);
            const s = self.s;
            const h = lw.heads;
            const qr = h.q * head_dim * 2; // a row's queries, and its attention output
            const kc = self.seq.kc[ai].ptr;
            const vc = self.seq.vc[ai].ptr;
            const pooled = self.seq.pooled[ai].ptr;
            const pg = self.seq.pg;
            const nb = scoreStride(self.seq.cap);
            // prompt rows: selections for up to fused_rows rows, then one fused launch (chunks merged in the program)
            const fused = n > att_rows and self.tri.fusedAttentionOwned();
            const fuse_prefill_gate_q = fused and gate_q != 0 and gate_s != 0 and gate_xs == 0 and (comptime @hasDecl(@TypeOf(self.tri), "fusedGateQOwned")) and self.tri.fusedGateQOwned();
            const fuse_prefill_gate = fused and gate_out != 0 and gate_xs == 0 and (comptime @hasDecl(@TypeOf(self.tri), "fusedGateOwned")) and self.tri.fusedGateOwned();
            const fuse_gate = !fused and gate_out != 0 and (comptime @hasDecl(@TypeOf(self.tri), "mergeGateOwned")) and self.tri.mergeGateOwned();
            const group: usize = if (fused) (if (self.k.sms >= 96) parts.qidsRows(s.cap) else @min(parts.qidsRows(s.cap), 1024)) else att_rows;
            var g0: usize = 0;
            while (g0 < n) {
                // When fused dense rows remain (pos + rows <= 2051), launch all dense rows in one full wave (no 1024-row split).
                const dense_end: usize = if (fused and self.pos0 + g0 < top * ratio + ratio)
                    @min(n, (top * ratio + ratio - 1) - self.pos0)
                else
                    g0;
                const all_dense = fused and dense_end > g0 and (self.pos0 + dense_end) / ratio <= top;
                const gm: usize = if (all_dense) (dense_end - g0) else @min(group, n - g0);
                defer g0 += gm;
                if (!all_dense) {
                    var r0 = g0;
                    while (r0 < g0 + gm) : (r0 += att_rows) {
                        const m = @min(att_rows, g0 + gm - r0);
                        const ends = self.pos0 + r0 + m;
                        if (ends > self.seq.cap) return error.UnexpectedTensor;
                        const pos = at.pos + (r0 / att_rows) * 16;
                        const iq = at.iq + r0 * index_heads * index_dim * 2;
                        const sel = r0 - g0; // this block's rows in the selection buffers
                        // rows past `top` complete blocks score and select theirs; dense short context skips both launches.
                        const sparse_split = ends / ratio > top;
                        if (sparse_split) {
                            try self.tri.qsaScores(iq, pooled, pos, self.seq.scores, nb, m, @min(nb, cdiv(ends, ratio)), pg);
                            const y_bytes = (s.cap * s.slots + s.slots) * dims * 4;
                            if (!try self.k.trySelectLong(self.stream, self.seq.scores, pos, false, s.qids + sel * idw * 4, s.qnk + sel * 4, s.qspr + sel * 4, nb, idw, top, ratio, m, ends / ratio, s.y, y_bytes)) {
                                var a: cuda.Args = .{};
                                a.add(self.seq.scores);
                                a.add(pos);
                                a.add(s.qids + sel * idw * 4);
                                a.add(s.qnk + sel * 4);
                                a.add(s.qspr + sel * 4);
                                a.add(cint(nb));
                                a.add(cint(idw));
                                a.add(cint(top));
                                a.add(cint(ratio));
                                try cuda.launch.launch(self.k.select, .{ .grid = .{ .x = @intCast(m) }, .block = .{ .x = 1024 } }, self.stream, &a);
                            }
                        } else if (fused) {
                            var a: cuda.Args = .{};
                            a.add(self.seq.scores);
                            a.add(pos);
                            a.add(s.qids + sel * idw * 4);
                            a.add(s.qnk + sel * 4);
                            a.add(s.qspr + sel * 4);
                            a.add(cint(nb));
                            a.add(cint(idw));
                            a.add(cint(top));
                            a.add(cint(ratio));
                            try cuda.launch.launch(self.k.select, .{ .grid = .{ .x = @intCast(m) }, .block = .{ .x = 1024 } }, self.stream, &a);
                        }
                        if (!fused) {
                            const ch = @import("cuda_glue.zig").decodeChunkSize(m, h.q, sparse_split);
                            const wg = @import("cuda_window_graph.zig");
                            const chunks = wg.bucketChunks(cdiv(@min(ends, wt.dense_keys), ch), cdiv(wt.dense_keys, ch));
                            if (fuse_gate) {
                                try self.tri.attnChunksCh(at.q + r0 * qr, kc, vc, pos, s.po, s.pm, s.pl, s.qids, s.qnk, s.qspr, m, h, ch, chunks, sparse_split, pg);
                                const xs_r0 = if (gate_xs != 0) gate_xs + r0 * (h.q * head_dim / 32) * 4 else 0;
                                try self.tri.attnMergeGateCh(s.po, s.pm, s.pl, pos, pa + r0 * h.projN() * 2, gate_out + r0 * qr, xs_r0, s.qnk, s.qspr, m, h, ch, sparse_split);
                            } else if (ch != 512 and comptime @hasDecl(@TypeOf(self.tri), "attnChunksCh")) {
                                try self.tri.attnChunksCh(at.q + r0 * qr, kc, vc, pos, s.po, s.pm, s.pl, s.qids, s.qnk, s.qspr, m, h, ch, chunks, sparse_split, pg);
                                try self.tri.attnMergeCh(s.po, s.pm, s.pl, pos, at.ao + r0 * qr, s.qnk, s.qspr, m, h, ch, sparse_split);
                            } else {
                                try self.tri.attnChunks(at.q + r0 * qr, kc, vc, pos, s.po, s.pm, s.pl, s.qids, s.qnk, s.qspr, m, h, chunks, sparse_split, pg);
                                try self.tri.attnMerge(s.po, s.pm, s.pl, pos, at.ao + r0 * qr, s.qnk, s.qspr, m, h, sparse_split);
                            }
                        }
                    }
                } else if (self.pos0 + g0 + gm > self.seq.cap) return error.UnexpectedTensor;
                if (fused) {
                    if (fuse_prefill_gate_q) {
                        try self.tri.attnFusedGateQ(at.q + g0 * qr, kc, vc, at.pos + (g0 / att_rows) * 16, pa + g0 * h.projN() * 2, gate_q + g0 * (h.q * head_dim), gate_s, n, g0, if (all_dense) 0 else s.qids, s.qnk, s.qspr, gm, h, pg);
                    } else if (fuse_prefill_gate) {
                        try self.tri.attnFusedGate(at.q + g0 * qr, kc, vc, at.pos + (g0 / att_rows) * 16, pa + g0 * h.projN() * 2, gate_out + g0 * qr, if (all_dense) 0 else s.qids, s.qnk, s.qspr, gm, h, pg);
                    } else {
                        try self.tri.attnFused(at.q + g0 * qr, kc, vc, at.pos + (g0 / att_rows) * 16, at.ao + g0 * qr, if (all_dense) 0 else s.qids, s.qnk, s.qspr, gm, h, pg);
                    }
                }
            }
            return fuse_gate or fuse_prefill_gate or fuse_prefill_gate_q;
        }

        /// Router, each row's ten experts and the shared one, the grouped expert launches: y [rows, 11, dims] fp32.
        pub fn moeBlock(self: *Self, lw: *const Layer) !void {
            return self.moeBlockKeep(lw, .{});
        }

        /// moeBlock, keeping its input, experts and weights.
        pub fn moeBlockKeep(self: *Self, lw: *const Layer, keep: LayerKeep) !void {
            const s = self.s;
            const n = self.rows;
            const pairs = n * s.slots;
            try self.copy(keep.moe_x, s.mixed, n * dims * 2);
            const plan: cuda.grouped.Plan = .{ .members = s.members, .items = s.items, .counts = s.counts, .rank = s.rank, .hist = s.hist };
            if (lw.native_experts) |*native| {
                if (moe_native.canPrefillSideRoute(self, native, n, keep.moe_ids, keep.moe_wts) and (native.world == 1 or self.k.router.hasEp())) {
                    if (self.tri.own) |glue| {
                        const sx = self.s.side.?;
                        const owned = &native.experts;
                        const ptile: usize = self.k.fp8.promptTileFor(n);
                        const use_ep_fused = self.k.router.hasEp();
                        try sx.fork.record(self.stream);
                        try sx.stream.wait(sx.fork);
                        try glue.routerMany(sx.stream, s.mixed, lw.router.ptr, s.router_l, dims, n);
                        try glue.topkMany(sx.stream, s.router_l, s.picks, s.wts, n, s.slots);
                        if (use_ep_fused) try self.k.router.routeEp(sx.stream, s.picks, pairs, owned.first, owned.count, ptile, plan) else try self.k.router.route(sx.stream, s.picks, pairs, owned.count, ptile, plan);
                        try sx.join.record(sx.stream);
                        return moe_native.runWithSideOpt(self, native, n, pairs, plan, false, true);
                    }
                }
            }
            const side_forked = if (lw.native_experts) |*native| try moe_native.earlySideFork(self, native, n) else false;
            try self.tri.routerMany(s.mixed, lw.router.ptr, s.router_l, dims, n);
            if (lw.native_experts) |*native| {
                if (moe_native.canFusedTopkPlan(self, native, n, pairs, keep.moe_ids, keep.moe_wts)) {
                    return moe_native.runWithFusedTopk(self, native, n, pairs, plan, side_forked);
                }
                if (moe_native.canFusedTopkQuantClear(self, native, n, keep.moe_ids, keep.moe_wts)) {
                    return moe_native.runWithTopkQuantClear(self, native, n, pairs, plan, side_forked);
                }
            }
            try self.tri.topkMany(s.router_l, s.picks, s.wts, n, s.slots);
            try self.copy(keep.moe_ids, s.picks, pairs * 4);
            try self.copy(keep.moe_wts, s.wts, pairs * 4);
            const e = experts_n + 1;
            if (lw.native_experts) |*native| return moe_native.runWithSide(self, native, n, pairs, plan, side_forked);
            if (n >= 64) {
                // prompt rows on 64-pair factored tiles, expert_rows' bits
                try self.k.router.route(self.stream, s.picks, pairs, e, tk.fexp_tile, plan);
                const items64 = cdiv(pairs, tk.fexp_tile) + e;
                try tiles.experts(self.stream, self.k.tiles.fexp_up, 2, s.mixed, dims, s.slots, lw.experts_up.ptr, dims / 32, moe_w / 32, plan, s.moe_act, moe_w, items64);
                try tiles.experts(self.stream, self.k.tiles.fexp_down, 4, s.moe_act, moe_w, 0, lw.experts_down.ptr, moe_w / 32, dims / 32, plan, s.y, dims, items64);
                return;
            }
            try self.k.router.route(self.stream, s.picks, pairs, e, rows_tile, plan);
            const items = cdiv(pairs, rows_tile) + e;
            try self.k.moe.run(self.stream, true, s.mixed, dims, s.slots, lw.experts_up.ptr, dims / 32, moe_w / 32, plan, s.moe_act, moe_w, items);
            try self.k.moe.run(self.stream, false, s.moe_act, moe_w, 0, lw.experts_down.ptr, moe_w / 32, dims / 32, plan, s.y, dims, items);
        }

        // ---- the pass ------------------------------------------------------------------------------------------

        /// Token ids and positions onto the device from the scratch's pinned copies, which stay put until they land.
        pub fn stage(self: *Self, ids: []const u32) !void {
            const s = self.s;
            const n = ids.len;
            if (!self.prepared) try s.ready();
            const id32 = s.hostIds(n);
            for (id32, ids) |*o, v| o.* = @intCast(v);
            try self.upload(s.ids, std.mem.sliceAsBytes(id32));
            const blocks = if (self.lanes.len > 0) self.lanes.len else cdiv(n, att_rows);
            // one int a block (a round: a row), 16 bytes apart: _chunks and _merge take POS0 16-byte aligned
            const pos = s.hostPos(blocks * 4);
            @memset(pos, 0);
            for (0..blocks) |b| pos[4 * b] = @intCast(if (self.lanes.len > 0) self.lanes[b].pos else self.pos0 + b * att_rows);
            try self.upload(s.pos, std.mem.sliceAsBytes(pos));
            self.lanes_attn = batch_lanes.useAttn(self, n);
            if (self.lanes_attn) try batch_lanes.stageAttn(self);
            if (!self.prepared) try s.uploaded();
        }

        /// One chunk of rows at positions pos0.. through every layer and the head.
        pub fn chunk(self: *Self, ids: []const u32, pos0: usize, logits_host: ?[]u8) !void {
            const s = self.s;
            const n = ids.len;
            const t0 = std.Io.Clock.awake.now(self.io).toNanoseconds();
            defer if (Kernels.profile()) {
                self.complete() catch {};
                std.debug.print("batch: {d} rows at {d} in {d:.1} ms\n", .{ n, pos0, @as(f64, @floatFromInt(std.Io.Clock.awake.now(self.io).toNanoseconds() - t0)) / 1e6 });
            };
            if (n == 0 or n > s.cap) return error.UnexpectedTensor;
            if (self.lanes.len > 0) {
                // shared rounds read every row's scores; a lane keeps its own rollback and hidden rows, nothing else
                if (self.hooks.logits != .all or self.hooks.keep != null or self.hooks.streams != 0 or self.hooks.moe_add != null) return error.UnexpectedTensor;
                try batch_lanes.checkLanes(self.lanes, n);
            } else if (pos0 + n > self.seq.cap) return error.UnexpectedTensor;
            self.rows = n;
            self.pos0 = pos0;
            self.pending = null;
            self.pending_f32 = false;
            self.pending_bf16 = false;
            self.out_bf16 = false;
            // the gather writes the scratch's pinned rows, so the last pass's uploads must have read them first
            if (!self.prepared and !self.staged) try s.ready();
            const emb = s.hostEmb(n);
            const need_xs = !(self.m.layers.len > ple_layer and self.m.layers[ple_layer].key.native != null and self.m.layers[ple_layer].val.native != null);
            const xs: []f32 = if (need_xs) s.hostXs(n) else &.{};
            var gather: Gather = .{ .ngram = self.m.ngram, .history = self.seq.history[0..], .ids = ids, .emb = emb, .xs = xs, .io = self.io, .lanes = self.lanes };
            var thread: ?std.Thread = if (self.prepared or self.staged) null else try std.Thread.spawn(.{}, Gather.main, .{&gather});
            defer if (thread) |th| th.join();
            if (!self.staged) try self.stage(ids);
            if (self.m.table_dense) {
                try self.tri.embedDense(s.ids, self.m.table_w, s.h, dims, streams, n);
            } else {
                try self.tri.embed(s.ids, self.m.table_w, self.m.table_s, self.m.table_b, s.h, dims, streams, n);
            }
            try @import("cuda_media.zig").inject(self.seq.media, self.lanes, self.stream, s.h, self.pos0, n);
            if (self.m.loop) |lp| {
                const lk_k = &(self.k.loop orelse return error.MissingLoopKernels);
                // 1. Prelude L0..core_start-1 (includes L1 PLE)
                for (0..loop.core_start) |layer| {
                    if (layer == ple_layer) {
                        if (thread) |th| th.join();
                        thread = null;
                        if (gather.failed) |err| return err;
                        if (Kernels.profile()) std.debug.print("batch: {d} rows' n-gram rows gathered on the host in {d:.1} ms\n", .{ n, @as(f64, @floatFromInt(gather.ns)) / 1e6 });
                        if (!self.staged) {
                            try self.upload(s.ple_emb, std.mem.sliceAsBytes(emb));
                            if (need_xs) try self.upload(s.ple_xs, std.mem.sliceAsBytes(xs));
                            if (!self.prepared) try s.uploaded();
                        }
                        if (self.pending != null) try self.writeback(0, n);
                        try self.pleBlock(&self.m.layers[layer], ids);
                    }
                    _ = try self.runLayer(&self.m.layers[layer], layer, 0, false);
                }
                if (self.pending != null) try self.writeback(0, n);
                try self.copy(s.loop_anchor, s.h, n * wide * 2);

                // 2. Core pass 0: L12..27
                for (loop.core_start..loop.core_end) |layer| {
                    _ = try self.runLayer(&self.m.layers[layer], layer, 0, false);
                }
                if (self.pending != null) try self.writeback(0, n);
                try self.copy(s.loop_prev, s.h, n * wide * 2);
                if (lp.cd_omega != 0.0 and lp.cd_ref_first) try self.copy(s.loop_ref, s.h, n * wide * 2);

                // 3. Extra recurrent passes p = 1..T-1
                for (1..lp.num_passes) |p| {
                    if (lp.cd_omega != 0.0 and !lp.cd_ref_first) try self.copy(s.loop_ref, s.loop_prev, n * wide * 2);
                    try lp.runEntry(lk_k, self.stream, s.loop_cat, s.loop_z, s.loop_rms, s.loop_anchor, s.loop_prev, s.h, p, n);
                    for (loop.core_start..loop.core_end) |layer| {
                        if (loop.mixerSlot(layer)) |mi| {
                            if (self.pending != null) try self.writeback(0, n);
                            try lp.runMixer(lk_k, self.stream, s.loop_cat, s.loop_z, s.loop_rms, s.h, s.loop_prev, p, mi, n);
                        }
                        _ = try self.runLayer(&self.m.layers[layer], layer, p, false);
                    }
                    if (self.pending != null) try self.writeback(0, n);
                    if (p + 1 < lp.num_passes) try self.copy(s.loop_prev, s.h, n * wide * 2);
                }

                // 4. Optional LoopCD-Hidden before Coda
                if (lp.cd_omega != 0.0) {
                    try lp.runCdHidden(lk_k, self.stream, s.h, s.loop_ref, n);
                }

                // 5. Coda L28..39
                for (loop.core_end..self.m.layers.len) |layer| {
                    const will_break = layer + 1 == self.m.layers.len and self.unreadTail();
                    if (try self.runLayer(&self.m.layers[layer], layer, 0, will_break)) break;
                }
            } else {
                for (self.m.layers, 0..) |*lw, layer| {
                    if (layer == ple_layer) {
                        if (thread) |th| th.join();
                        thread = null;
                        if (gather.failed) |err| return err;
                        if (Kernels.profile()) std.debug.print("batch: {d} rows' n-gram rows gathered on the host in {d:.1} ms\n", .{ n, @as(f64, @floatFromInt(gather.ns)) / 1e6 });
                        if (!self.staged) {
                            try self.upload(s.ple_emb, std.mem.sliceAsBytes(emb));
                            if (need_xs) try self.upload(s.ple_xs, std.mem.sliceAsBytes(xs));
                            if (!self.prepared) try s.uploaded();
                        }
                        if (self.pending != null) try self.writeback(0, n);
                        try self.pleBlock(lw, ids);
                    }
                    const will_break = layer + 1 == self.m.layers.len and self.unreadTail();
                    if (try self.runLayer(lw, layer, 0, will_break)) break;
                }
            }
            try self.head(logits_host);
        }

        /// Executes one decoder layer (`lw` at physical `layer`) on recurrent pass `pass_idx`. Returns true if tail broke early.
        fn runLayer(self: *Self, lw: *const Layer, layer: usize, pass_idx: usize, will_break: bool) !bool {
            self.current_layer = layer;
            const s = self.s;
            const n = self.rows;
            const keep: LayerKeep = if (self.hooks.keep) |kp| (if (lw.linear) kp.gdnAt(layer, loop.gdnSlot(pass_idx, layer)) else kp.layers[layer]) else .{};
            if (hc.fuses(self, lw.attn_hc, n, keep.attn_hc)) {
                try hc.writebackNorm(self, lw.attn_hc, 0, n);
                try hc.readoutNative(self, lw.attn_hc, 0, n);
            } else {
                try self.writeback(0, n);
                try self.readoutKeep(lw.attn_hc, 0, n, keep.attn_hc);
            }
            try @import("cuda_batch_taps.zig").capture(self, layer, n);
            self.out_bf16 = false;
            self.out_ipc_bf16 = false;
            self.out_ipc_ar2_bf16 = false;
            const mlp_fuses = hc.fusesTarget(self, lw.mlp_hc, n, keep.mlp_hc);
            self.defer_out_ipc = keep.mix_branch == 0 and !will_break and mlp_fuses;
            self.defer_out_ar2 = keep.mix_branch == 0 and !will_break and !mlp_fuses and dims == 2048 and streams == 4;
            self.zero_slices = zs.usable(self.s.part_zero, keep.mix_branch, self.m.collective != null, lw.out.native != null);
            if (lw.linear) {
                try self.gdnBlock(lw, layer, loop.gdnSlot(pass_idx, layer), keep);
            } else if (will_break and !self.lanes_attn and self.lanes.len == 0 and keep.mix_branch == 0 and keep.pq == 0 and keep.pk == 0 and keep.pv == 0 and keep.gated == 0) {
                try self.attnBlockCache(lw, loop.attnSlot(pass_idx, layer));
            } else {
                try self.attnBlockKeep(lw, loop.attnSlot(pass_idx, layer), keep);
            }
            self.defer_out_ipc = false;
            self.defer_out_ar2 = false;
            const out_bf16 = self.out_bf16;
            const out_ipc_bf16 = self.out_ipc_bf16;
            const out_ipc_ar2_bf16 = self.out_ipc_ar2_bf16;
            self.out_bf16 = false;
            self.out_ipc_bf16 = false;
            self.out_ipc_ar2_bf16 = false;
            if (keep.mix_branch != 0) {
                if (out_bf16) try self.copy(keep.mix_branch, s.branch, n * dims * 2) else try self.sumSlices(s.part, keep.mix_branch, true, n * dims, self.out_slices);
            }
            const sl = zs.slices(self.zero_slices, s.cap, n, self.out_slices);
            self.zero_slices = false;
            if (will_break) return true; // head(.none) reads none of these rows
            if (mlp_fuses) {
                if (out_ipc_bf16) {
                    const c = self.m.collective orelse return error.TensorParallelUnavailable;
                    try c.ipcArHcWbnBf16(self.stream, s.h, 0, s.branch, s.inj, lw.mlp_hc.scale.ptr, s.norm, eps, n);
                } else if (out_bf16) {
                    try self.tri.hcWritebackNorm(s.h, s.h, s.pss, s.branch, s.inj, s.dummy, s.dummy, lw.mlp_hc.scale.ptr, s.norm, eps, sl.stride, n, dims, streams, 5, 1, 1, 1);
                } else {
                    try self.tri.hcWritebackNorm(s.h, s.h, s.pss, s.part, s.inj, s.dummy, s.dummy, lw.mlp_hc.scale.ptr, s.norm, eps, sl.stride, n, dims, streams, 4, 1, 1, sl.count);
                }
                try hc.readoutNative(self, lw.mlp_hc, 0, n);
            } else {
                if (out_ipc_ar2_bf16) {
                    const c = self.m.collective orelse return error.TensorParallelUnavailable;
                    try c.ipcAr2HcWbBf16(self.stream, s.branch, s.h, s.pss, s.inj, n);
                } else if (out_bf16) {
                    try self.tri.hcWriteback(s.h, s.h, s.pss, s.branch, "*bf16", s.inj, s.dummy, "*bf16", s.dummy, "*bf16", sl.stride, n, dims, streams, 5, 1, 1, 1);
                } else {
                    try self.tri.hcWriteback(s.h, s.h, s.pss, s.part, "*fp32", s.inj, s.dummy, "*bf16", s.dummy, "*bf16", sl.stride, n, dims, streams, 4, 1, 1, sl.count);
                }
                try self.readoutKeep(lw.mlp_hc, 0, n, keep.mlp_hc);
            }
            const next_is_layer = layer + 1 < self.m.layers.len and layer + 1 != wt.ple_layer and (self.m.loop == null or (layer + 1 != loop.core_start and layer + 1 != loop.core_end and (pass_idx == 0 or loop.mixerSlot(layer + 1) == null)));
            const next_is_ple = layer + 1 == wt.ple_layer;
            const next_keep: HcKeep = if (self.hooks.keep) |kp| (if (next_is_layer) (if (self.m.layers[layer + 1].linear) kp.gdnAt(layer + 1, loop.gdnSlot(pass_idx, layer + 1)).attn_hc else kp.layers[layer + 1].attn_hc) else kp.mixer) else .{};
            const next_fuses = if (next_is_layer)
                hc.fusesTarget(self, self.m.layers[layer + 1].attn_hc, n, next_keep)
            else
                (layer + 1 == self.m.layers.len and self.hooks.logits == .all and hc.fusesTarget(self, self.m.mixer, n, next_keep));
            self.defer_moe_ipc = keep.moe_branch == 0 and self.addAt(layer) == null and
                ((next_fuses and (if (self.m.collective) |c| c.canFusedHc(n) else false)) or
                    (next_is_ple and dims == 2048 and streams == 4 and (if (self.m.collective) |c| c.canFusedHcWb(n) else false)));
            // All ranks agree on Region-2 FUSE_HC_WB alignment at Layer 39 (keep_tail mirrors leader hooks.streams != 0).
            const next_wb_all = layer + 1 < self.m.layers.len or
                ((self.hooks.streams != 0 or self.hooks.keep_tail) and self.hooks.logits != .all and std.meta.eql(next_keep, HcKeep{}));
            self.defer_moe_ar2 = keep.moe_branch == 0 and self.addAt(layer) == null and !next_fuses and next_wb_all and
                dims == 2048 and streams == 4 and (if (self.m.collective) |c| c.canAr2HcWb(n) else false);
            try self.moeBlockKeep(lw, keep);
            self.defer_moe_ipc = false;
            self.defer_moe_ar2 = false;
            try self.moeAdds(layer, keep);
            self.pending = layer;
            return false;
        }

        /// A non-final prompt chunk that nothing taps: its last layer's MLP stream and experts go unread (all TP ranks agree).
        fn unreadTail(self: *const Self) bool {
            const h = self.hooks;
            return h.logits == .none and h.streams == 0 and h.keep == null and h.moe_add == null and !h.keep_tail;
        }

        pub fn complete(self: *Self) !void {
            if (self.m.collective) |c| return c.finish(self.stream);
            try self.stream.synchronize();
        }

        /// Column tiles keep their own reduction order; each gathered row restores global vocabulary order.
        pub fn projectHead(self: *Self, out: u64, n: usize) !void {
            return @import("cuda_batch_head.zig").projectHead(self, out, n);
        }

        /// After a layer's experts, when something adds to or keeps its output: the slots' fp32 sum, adds, kept branch.
        pub fn moeAdds(self: *Self, layer: usize, keep: LayerKeep) !void {
            return @import("cuda_batch_moe.zig").moeAdds(self, layer, keep);
        }

        pub fn head(self: *Self, logits_host: ?[]u8) !void {
            return @import("cuda_batch_head.zig").head(self, logits_host);
        }
    };
}

test {
    _ = @import("cuda_paging_batch_test.zig");
}

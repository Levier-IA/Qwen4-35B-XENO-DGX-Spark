//! The shared batched head and last-row write-back, split without changing launch arguments.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const batch = @import("cuda_batch.zig");
const HcKeep = batch.HcKeep;
const dims = wt.dims;
const wide = wt.wide;
const streams = wt.streams;
const vocab = wt.vocab;
const pss_n = batch.pss_n;
pub fn head(self: anytype, logits_host: ?[]u8) !void {
    const s = self.s;
    const n = self.rows;
    const mixer_keep: HcKeep = if (self.hooks.keep) |kp| kp.mixer else .{};
    switch (self.hooks.logits) {
        .none => {
            if (self.hooks.streams == 0 and mixer_keep.h == 0) {
                if (self.pending_ipc_moe == 3) try self.writebackTo(0, n, 0);
                return;
            }
            if (self.hooks.streams != 0 and mixer_keep.h == 0) {
                try self.writebackTo(0, n, self.hooks.streams);
                return;
            }
            try self.writeback(0, n);
            try self.copy(self.hooks.streams, s.h, n * wide * 2);
            if (mixer_keep.h != 0) try self.readoutKeep(self.m.mixer, 0, n, mixer_keep);
            return;
        },
        .all => {
            const hc = @import("cuda_batch_hc.zig");
            const fused_head = hc.fuses(self, self.m.mixer, n, mixer_keep);
            if (fused_head) {
                try hc.writebackNorm(self, self.m.mixer, 0, n);
                try hc.readoutNative(self, self.m.mixer, 0, n);
            } else {
                try self.writeback(0, n);
                try self.readoutKeep(self.m.mixer, 0, n, mixer_keep);
            }
            // Scatter s.h streams AFTER readoutNative so final-mixer PDL (writebackNorm -> readoutNative) stays unbroken!
            try self.copy(self.hooks.streams, s.h, n * wide * 2);
            if (self.lanes.len > 0) {
                var any_streams = false;
                for (self.lanes) |l| {
                    if (l.streams != 0) {
                        any_streams = true;
                        break;
                    }
                }
                if (any_streams) {
                    if (self.lanes_attn and self.k.scatter_lane_streams != null) {
                        const parts = @import("cuda_batch_state.zig");
                        var sa: cuda.Args = .{};
                        sa.add(s.h);
                        sa.add(s.lanes_tab + parts.lanes_extra_off);
                        sa.add(s.lanes_tab + parts.lanes_ints_off);
                        sa.add(@as(c_int, @intCast(wide)));
                        try cuda.launch.launch(self.k.scatter_lane_streams.?, .{ .grid = .{ .x = @intCast(n) }, .block = .{ .x = 256 } }, self.stream, &sa);
                    } else {
                        var row0: usize = 0;
                        for (self.lanes) |l| {
                            try self.copy(l.streams, s.h + row0 * wide * 2, l.rows * wide * 2);
                            row0 += l.rows;
                        }
                    }
                }
            }
            const out = if (self.hooks.logits_out != 0) self.hooks.logits_out else return error.UnexpectedTensor;
            try self.projectHead(out, n);
            var row0: usize = 0;
            for (self.lanes) |l| {
                if (l.logits != 0) try self.copy(l.logits, out + row0 * vocab * 2, l.rows * vocab * 2);
                row0 += l.rows;
            }
            if (logits_host) |lh| {
                try self.complete();
                if (self.m.collective == null or self.m.collective.?.rank == 0) {
                    const d = self.stream.d;
                    try cuda.memory.download(d, out + (n - 1) * vocab * 2, std.mem.sliceAsBytes(lh)[0 .. vocab * 2]);
                }
            }
        },
        .last => {
            // the last row's streams, sums, gates and MoE slots moved to row 0, which keeps 16-byte alignment
            const r = n - 1;
            const did_wb_all = self.hooks.streams != 0 or self.pending_ipc_moe == 3;
            if (did_wb_all) {
                // Write directly into hooks.streams (or s.h on followers with Layer-39 fused AR2), skipping 71 MiB D2D + 35.6 MB s.branch!
                const hout = if (self.hooks.streams != 0) self.hooks.streams else s.h;
                try self.writebackTo(0, n, hout);
                if (self.hooks.streams != 0 or r > 0) {
                    try self.copy(s.h, hout + r * wide * 2, wide * 2);
                }
                if (r > 0) {
                    try self.copy(s.pss, s.pss + r * pss_n * 4, pss_n * 4);
                }
            } else if (r > 0) {
                try self.copy(s.h, s.h + r * wide * 2, wide * 2);
                if (self.pending != null) {
                    try self.copy(s.inj, s.inj + r * streams * 2, streams * 2);
                    if (self.pending_f32) {
                        try self.copy(s.moe_f32, s.moe_f32 + r * dims * 4, dims * 4);
                    } else if (self.pending_bf16) {
                        try self.copy(s.branch, s.branch + r * dims * 2, dims * 2);
                    } else {
                        try self.copy(s.y, s.y + r * s.slots * dims * 4, s.slots * dims * 4);
                        try self.copy(s.wts, s.wts + r * s.slots * 4, s.slots * 4);
                    }
                }
            }
            if (!did_wb_all) try self.writeback(0, 1);
            try self.readout(self.m.mixer, 0, 1);
            try self.projectHead(s.logits, 1);
            if (logits_host) |lh| {
                try self.complete();
                if (self.m.collective == null or self.m.collective.?.rank == 0) {
                    const d = self.stream.d;
                    try cuda.memory.download(d, s.logits, std.mem.sliceAsBytes(lh)[0 .. vocab * 2]);
                }
            }
        },
    }
}

/// Column tiles keep their own reduction order; one batched gather + unpack restores global vocabulary order for TP2/TP4.
pub fn projectHead(self: anytype, out: u64, n: usize) !void {
    const s = self.s;
    if (self.m.head.n == vocab) {
        _ = try self.lane(s.mixed, s.xsm, self.m.head, out, s.dummy, n, 1);
        return;
    }
    const c = self.m.collective orelse return error.TensorParallelUnavailable;
    const shard = self.m.head.n;
    if (shard == 0 or vocab % shard != 0) return error.UnexpectedTensor;
    const world = vocab / shard;
    if ((world != 2 and world != 4) or n > s.cap or n > s.head_rows) return error.UnexpectedTensor;
    _ = try self.lane(s.mixed, s.xsm, self.m.head, s.head_local, s.dummy, n, 1);
    const hr = self.hooks.head_reduce;
    const draw_batch = @import("cuda_draw_batch.zig");
    if (hr == 1 and n <= draw_batch.rows_max) {
        // Rank-0-only fused shard argmax + PUSH gather + global merge (1 launch vs 3, 75% less head PCIe, 0 follower wait).
        const col_base: usize = c.rank * shard;
        if (try c.tryShardArgmax(self.stream, s.head_local, shard, col_base, out, n)) return;
        // Fallback (PULL / NCCL): 3-kernel AllGather argmax.
        var a1: cuda.Args = .{};
        a1.add(s.head_local);
        a1.add(@as(c_int, @intCast(shard)));
        a1.add(@as(c_int, @intCast(col_base)));
        a1.add(s.y);
        try cuda.launch.launch(self.k.shard_argmax, .{ .grid = .{ .x = @intCast(n) }, .block = .{ .x = 1024 } }, self.stream, &a1);
        const gathered = s.y + 4096;
        try c.gatherF32(self.stream, s.y, gathered, n * 4);
        var a2: cuda.Args = .{};
        a2.add(gathered);
        a2.add(@as(c_int, @intCast(world)));
        a2.add(@as(c_int, @intCast(n)));
        a2.add(out);
        try cuda.launch.launch(self.k.merge_shard_best, .{ .grid = .{ .x = @intCast(n) }, .block = .{ .x = 32 } }, self.stream, &a2);
        return;
    }
    if (hr >= 2 and hr <= 65 and n <= draw_batch.rows_max) {
        // Rank-0-only 1-launch fused shard top-K + PUSH gather + bitonic SMEM merge (75% less head PCIe, 0 follower wait).
        const k: usize = hr - 1;
        const col_base: usize = c.rank * shard;
        if (try c.tryShardTopk(self.stream, s.head_local, shard, col_base, k, out + draw_batch.vals_at, out + draw_batch.cols_at, n)) return;
        // Fallback (PULL / NCCL): 3-kernel AllGather top-K.
        var a1: cuda.Args = .{};
        a1.add(s.head_local);
        a1.add(@as(c_int, @intCast(shard)));
        a1.add(@as(c_int, @intCast(col_base)));
        a1.add(@as(c_int, @intCast(k)));
        a1.add(s.y);
        try cuda.launch.launch(self.k.shard_topk_pack, .{ .grid = .{ .x = @intCast(n) }, .block = .{ .x = 1024 } }, self.stream, &a1);
        const gathered = s.y + 65536;
        try c.gatherF32(self.stream, s.y, gathered, n * k * 2);
        var a2: cuda.Args = .{};
        a2.add(gathered);
        a2.add(@as(c_int, @intCast(world)));
        a2.add(@as(c_int, @intCast(n)));
        a2.add(@as(c_int, @intCast(k)));
        a2.add(out + draw_batch.vals_at);
        a2.add(out + draw_batch.cols_at);
        try cuda.launch.launch(self.k.merge_shard_topk, .{ .grid = .{ .x = @intCast(n) }, .block = .{ .x = 256 } }, self.stream, &a2);
        return;
    }
    if (n == 1) {
        try c.gather(self.stream, s.head_local, out, shard);
        return;
    }
    const y_bytes = (s.cap * s.slots + s.slots) * dims * 4;
    if (n * vocab * 2 <= y_bytes) {
        try c.gather(self.stream, s.head_local, s.y, n * shard);
        try @import("cuda_batch_ops.zig").unpackHeadGather(self.k, self.stream, s.y, out, world, n, shard);
        return;
    }
    for (0..n) |r| try c.gather(self.stream, s.head_local + r * shard * 2, out + r * vocab * 2, shard);
}

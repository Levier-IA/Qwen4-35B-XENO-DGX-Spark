//! The MoE pass's native experts: NVFP4 or block-FP8 pairs (whole experts a rank at --tp), shared on rank 0, rank sum.
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const mixed = @import("cuda_mixed_experts.zig");
const nvfp4_tile = @import("cuda_nvfp4_tile.zig");
const zs = @import("cuda_zero_slice.zig");
const shared = @import("cuda_batch_side.zig");
const exchange = @import("cuda_moe_exchange.zig");
const Kernels = @import("cuda_batch_kernels.zig").Kernels;

const dims = wt.dims;
const experts_n = wt.experts_n;

/// Early TP2/TP4 decode side-stream fork: start shared expert on `s.side.stream` BEFORE router+topk
/// so shared_gu_swiglu + shared_down overlap routerMany + topkMany + ep_plan + routed MoE across all 40 layers.
/// (On world==1 GB10 24 MiB L2, 3 MiB shared_w=512 running concurrently with routerMany thrashes L2 -> keep post-router fork.)
pub fn earlySideFork(self: anytype, native: *const mixed.Owned, n: usize) !bool {
    if (native.tfq5 != null or native.tfq3 != null) return false;
    if (native.experts.format != .fp8g or native.world == 1) return false;
    const prompt = n >= 256 or self.hooks.prompt;
    if (prompt) return false;
    const has_shared = native.split_shared or native.rank == 0;
    if (!has_shared) return false;
    const sx = self.s.side orelse return false;
    try sx.fork.record(self.stream);
    try sx.stream.wait(sx.fork);
    try @import("cuda_shared_split.zig").runOutOn(self, sx.stream, native, n);
    try sx.join.record(sx.stream);
    return true;
}

/// Whether prefill MoE can overlap routerMany + topkMany + routeEp on s.side.stream behind shared_gu_swiglu + quantK128.
pub fn canPrefillSideRoute(self: anytype, native: *const mixed.Owned, n: usize, keep_ids: u64, keep_wts: u64) bool {
    if (native.tfq5 != null or native.tfq3 != null or native.experts.format != .fp8g) return false;
    if (keep_ids != 0 or keep_wts != 0 or self.s.side == null) return false;
    return if (native.world != 1) (n >= 256 or self.hooks.prompt) else (nvfp4_tile.size(self.k, n) != 16);
}

/// Whether decode MoE can fuse topk + small EP plan (+ optional clear_buf) in 1 launch (eliminates 40 launches/step!).
/// Cap at M<=16 on low-SM GPUs (GB10) and M<=32 on high-SM GPUs (TP4) so all warps run in 1 single pass without 1-SM concentration.
pub fn canFusedTopkPlan(self: anytype, native: *const mixed.Owned, n: usize, pairs: usize, keep_ids: u64, keep_wts: u64) bool {
    if (native.tfq5 != null or native.tfq3 != null or native.experts.format != .fp8g) return false;
    const max_n: usize = if (self.k.fp8.sms >= 96) 48 else 16;
    if (keep_ids != 0 or keep_wts != 0 or n == 0 or n > max_n or pairs > 1024 or native.experts.count > 256) return false;
    const is_prompt = if (native.world != 1) (n >= 256 or self.hooks.prompt) else (nvfp4_tile.size(self.k, n) != 16);
    if (is_prompt) return false;
    if (native.world != 1 and (native.split_shared or native.rank == 0) and self.s.side == null) return false;
    const glue = self.tri.own orelse return false;
    return glue.route.topk_plan_ep_clear_fn != null;
}

pub fn runWithFusedTopk(self: anytype, native: *const mixed.Owned, n: usize, pairs: usize, plan: cuda.grouped.Plan, side_forked: bool) !void {
    return runWithSideOptEx(self, native, n, pairs, plan, side_forked, false, true, false);
}

/// Whether decode MoE (M > canFusedTopkPlan) can fuse pre-wait 1x128 quant + parallel s.moe_f32 clear + topk_256 (0 memsets, 0 broken PDL!).
/// Gated on sms >= 96 (188-SM GDDR7 TP4): on 48-SM LPDDR5X GB10, M<=16 wins (+5.5% PROSE) via canFusedTopkPlan + <=128r up_w1_qq,
/// whereas M=36..72 (CONC_4/8) is LPDDR5X BW-bound so skipping s.hc_up quant keeps CONC_4/8 at peak throughput.
pub fn canFusedTopkQuantClear(self: anytype, native: *const mixed.Owned, n: usize, keep_ids: u64, keep_wts: u64) bool {
    if (native.tfq5 != null or native.tfq3 != null or native.experts.format != .fp8g) return false;
    if (self.k.fp8.sms < 96) return false;
    if (keep_ids != 0 or keep_wts != 0 or n == 0 or (dims & 127) != 0 or experts_n > 256) return false;
    const is_prompt = if (native.world != 1) (n >= 256 or self.hooks.prompt) else (nvfp4_tile.size(self.k, n) != 16);
    if (is_prompt or !self.k.fp8.hasDecodeQQ()) return false;
    if (native.world != 1 and (native.split_shared or native.rank == 0) and self.s.side == null) return false;
    const glue = self.tri.own orelse return false;
    return glue.route.topk_256_quant_clear_fn != null;
}

pub fn runWithTopkQuantClear(self: anytype, native: *const mixed.Owned, n: usize, pairs: usize, plan: cuda.grouped.Plan, side_forked: bool) !void {
    return runWithSideOptEx(self, native, n, pairs, plan, side_forked, false, false, true);
}

/// moeBlockKeep's native layer: each routed pair's fp32 row into y [pairs, dims], the shared slot's on rank 0.
pub fn run(self: anytype, native: *const mixed.Owned, n: usize, pairs: usize, plan: cuda.grouped.Plan) !void {
    return runWithSide(self, native, n, pairs, plan, false);
}

pub fn runWithSide(self: anytype, native: *const mixed.Owned, n: usize, pairs: usize, plan: cuda.grouped.Plan, side_forked: bool) !void {
    return runWithSideOpt(self, native, n, pairs, plan, side_forked, false);
}

pub fn runWithSideOpt(self: anytype, native: *const mixed.Owned, n: usize, pairs: usize, plan: cuda.grouped.Plan, side_forked: bool, routed_on_side: bool) !void {
    return runWithSideOptEx(self, native, n, pairs, plan, side_forked, routed_on_side, false, false);
}

fn runWithSideOptEx(self: anytype, native: *const mixed.Owned, n: usize, pairs: usize, plan: cuda.grouped.Plan, side_forked: bool, routed_on_side: bool, fused_topk: bool, fused_topk_qc: bool) !void {
    const s = self.s;
    if (native.tfq5) |*tl| {
        const tk = if (self.k.tfq5) |*t| t else return error.UnsupportedQuantization;
        const owned = &native.experts;
        const picks = if (native.world == 1) s.picks else try ownPicks(self, s.picks, s.picks_ep, pairs, owned.first, owned.count);
        const y_bytes = exchange.clearedRows(native.world, n) * s.slots * dims * 4;
        if (zs.clearsY(native.world, native.rank)) try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(s.y, 0, y_bytes, self.stream.handle), "cuMemsetD8Async");
        const side = try shared.fork(self, native, n);
        const sl: u32 = @intCast(s.slots);
        try tk.moe(self.stream, tl.layer, s.mixed, dims, picks, sl, s.y, sl, n, sl - 1, 0.0, .swiglu_plain, false, true);
        if (side != null) try shared.join(self, side, native, n) else try @import("cuda_shared_split.zig").run(self, native, n);
        if (native.world != 1) {
            const collective = self.m.collective orelse return error.TensorParallelUnavailable;
            if (exchange.rowSplit(native.world, n)) return exchange.run(self, collective, n);
            try collective.sum(self.stream, s.y, pairs * dims);
        }
        return;
    }
    if (native.tfq3) |*tl| {
        const tk = if (self.k.tfq3) |*t| t else return error.UnsupportedQuantization;
        const owned = &native.experts;
        const picks = if (native.world == 1) s.picks else try ownPicks(self, s.picks, s.picks_ep, pairs, owned.first, owned.count);
        const y_bytes = exchange.clearedRows(native.world, n) * s.slots * dims * 4;
        if (zs.clearsY(native.world, native.rank)) try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(s.y, 0, y_bytes, self.stream.handle), "cuMemsetD8Async");
        const side = try shared.fork(self, native, n);
        const sl: u32 = @intCast(s.slots);
        try tk.moe(self.stream, tl.layer, s.mixed, dims, picks, sl, s.y, sl, n, sl - 1, 0.0, 1, true);
        if (side != null) try shared.join(self, side, native, n) else try @import("cuda_shared_split.zig").run(self, native, n);
        if (native.world != 1) {
            const collective = self.m.collective orelse return error.TensorParallelUnavailable;
            if (exchange.rowSplit(native.world, n)) return exchange.run(self, collective, n);
            try collective.sum(self.stream, s.y, pairs * dims);
        }
        return;
    }
    const owned = &native.experts;
    // Pass only owned.count to the router: experts.cu drops any pick >= E (the shared slot and unowned TP experts),
    // avoiding 69% dead skip items and cnt[count] atomic contention on TP4.
    const e = owned.count;
    const skip: i32 = @intCast(owned.count);
    const use_ep_fused = native.world != 1 and self.k.router.hasEp();
    const picks = if (native.world == 1 or use_ep_fused) s.picks else try ownPicks(self, s.picks, s.picks_ep, pairs, owned.first, owned.count);
    // .fp8g uses direct weighted s.moe_f32 accumulation on prompt (n>=64) and TP2/TP4 decode (feeds fused IPC AR),
    // while keeping TP1 (GB10) decode on zero-atomic s.y + shared.fork (avoids LPDDR5X L2 atomicAdd contention + memsets).
    const fp8_direct = owned.format == .fp8g and (native.world != 1 or nvfp4_tile.size(self.k, n) != 16);
    const side = if (fp8_direct) null else if (side_forked) self.s.side else try shared.fork(self, native, n);
    if (!fp8_direct and zs.clearsY(native.world, native.rank)) {
        const y_bytes = exchange.clearedRows(native.world, n) * s.slots * dims * 4;
        try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(s.y, 0, y_bytes, self.stream.handle), "cuMemsetD8Async");
    }
    switch (owned.format) {
        .nvfp4 => {
            const pt = nvfp4_tile.size(self.k, n);
            if (use_ep_fused) try self.k.router.routeEp(self.stream, picks, pairs, owned.first, e, pt, plan) else try self.k.router.route(self.stream, picks, pairs, e, pt, plan);
            const items = cuda.grouped.maxItems(pairs, e, pt);
            try nvfp4_tile.run(self.k, pt, self.stream, .up, .{ .x = s.mixed, .stride = dims, .slots = s.slots }, owned.view(), plan, s.moe_act, items, skip);
            try nvfp4_tile.run(self.k, pt, self.stream, .down_f32, .{ .x = s.moe_act, .stride = owned.width }, owned.view(), plan, s.y, items, skip);
        },
        .fp8g => {
            // On TP2/TP4 EP64/EP128, n<256 has <8 tokens/expert (M=65..72 CONC_8 has ~2.2 tok/expert -> 75% idle warps in tile=64 prompt_up_q!):
            // keep n<256 on tile=16 decode + earlySideFork + fused IPC AR!
            const prompt = if (native.world != 1) (n >= 256 or self.hooks.prompt) else (nvfp4_tile.size(self.k, n) != 16);
            const layer = owned.view();
            const ops = @import("cuda_batch_ops.zig");
            const shared_split = @import("cuda_shared_split.zig");
            if (prompt) {
                const tile: usize = self.k.fp8.promptTileFor(n);
                const items = cuda.grouped.maxItems(pairs, e, tile);
                const up_xq_bytes = (n * layer.dims + 255) / 256 * 256;
                if (routed_on_side) {
                    // routerMany + topkMany + routeEp are running on s.side.stream; overlap dual quant + producer-packed shared_gu_swiglu_q on self.stream!
                    const do_shared = native.split_shared or native.rank == 0;
                    const did_dual = do_shared and try self.k.native_lane.tryQuantFp8gDual(self.stream, s.mixed, layer.dims, n, layer.dims, s.y, s.y + up_xq_bytes);
                    var shared_from_q = false;
                    if (do_shared) {
                        shared_from_q = try shared_split.runGu(self, native, n, did_dual);
                    }
                    if (!did_dual) {
                        try self.k.fp8.quantK128(self.stream, s.mixed, layer.dims, s.y, s.y + up_xq_bytes, n, layer.dims);
                    }
                    if (self.s.side) |sx| try self.stream.wait(sx.join);
                    if (do_shared) {
                        try shared_split.runDownWeighted(self, native, n, shared_from_q);
                    } else {
                        try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(s.moe_f32, 0, n * dims * 4, self.stream.handle), "cuMemsetD8Async");
                    }
                } else {
                    // Overlap routeEp/route (3 kernels incl. 1-CTA plan_offsets) on s.side.stream behind dual quant + shared_split!
                    if (self.s.side) |sx| {
                        try sx.fork.record(self.stream);
                        try sx.stream.wait(sx.fork);
                        if (use_ep_fused) try self.k.router.routeEp(sx.stream, picks, pairs, owned.first, e, tile, plan) else try self.k.router.route(sx.stream, picks, pairs, e, tile, plan);
                        try sx.join.record(sx.stream);
                    }
                    const do_shared = native.split_shared or native.rank == 0;
                    const did_dual = do_shared and try self.k.native_lane.tryQuantFp8gDual(self.stream, s.mixed, layer.dims, n, layer.dims, s.y, s.y + up_xq_bytes);
                    if (do_shared) {
                        try shared_split.runOutWeighted(self, native, n, did_dual);
                    } else {
                        try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(s.moe_f32, 0, n * dims * 4, self.stream.handle), "cuMemsetD8Async");
                    }
                    if (self.s.side == null) {
                        if (use_ep_fused) try self.k.router.routeEp(self.stream, picks, pairs, owned.first, e, tile, plan) else try self.k.router.route(self.stream, picks, pairs, e, tile, plan);
                    }
                    if (!did_dual) {
                        try self.k.fp8.quantK128(self.stream, s.mixed, layer.dims, s.y, s.y + up_xq_bytes, n, layer.dims);
                    }
                    if (self.s.side) |sx| try self.stream.wait(sx.join);
                }
                const dn_xq_bytes = (pairs * layer.width + 255) / 256 * 256;
                if (tile == 192) {
                    try self.k.fp8.runPromptUpQ192(self.stream, s.y, s.y + up_xq_bytes, layer.dims, s.slots, layer, plan, s.moe_act, s.moe_act + dn_xq_bytes, items, skip);
                    try self.k.fp8.runPromptDownWeightedQ192(self.stream, s.moe_act, s.moe_act + dn_xq_bytes, layer.width, s.slots, layer, plan, s.wts, s.moe_f32, items, skip);
                } else if (tile == 128) {
                    try self.k.fp8.runPromptUpQ128(self.stream, s.y, s.y + up_xq_bytes, layer.dims, s.slots, layer, plan, s.moe_act, s.moe_act + dn_xq_bytes, items, skip);
                    try self.k.fp8.runPromptDownWeightedQ128(self.stream, s.moe_act, s.moe_act + dn_xq_bytes, layer.width, s.slots, layer, plan, s.wts, s.moe_f32, items, skip);
                } else {
                    try self.k.fp8.runPromptUpQ(self.stream, s.y, s.y + up_xq_bytes, layer.dims, s.slots, layer, plan, s.moe_act, s.moe_act + dn_xq_bytes, items, skip);
                    try self.k.fp8.runPromptDownWeightedQ(self.stream, s.moe_act, s.moe_act + dn_xq_bytes, layer.width, s.slots, layer, plan, s.wts, s.moe_f32, items, skip);
                }
                if (native.world != 1) {
                    const collective = self.m.collective orelse return error.TensorParallelUnavailable;
                    if (comptime @hasField(@TypeOf(self.*), "defer_moe_ar2")) {
                        if (self.defer_moe_ar2 and collective.canAr2HcWb(n)) {
                            self.pending_ipc_moe = 3;
                            self.pending_bf16 = true;
                            return;
                        }
                    }
                    if (!try collective.trySumF32ToBf16(self.stream, s.moe_f32, s.branch, n * dims)) {
                        try ops.f32ToBf16(self.k, self.stream, s.moe_f32, s.branch, n * dims);
                        try collective.sumBf16(self.stream, s.branch, n * dims);
                    }
                    self.pending_bf16 = true;
                    return;
                }
                self.pending_f32 = true;
                return;
            }
            if (native.world == 1) {
                const tile: usize = 16;
                const up_xq = s.hc_up;
                const up_xs = s.hc_up + ((n * layer.dims + 255) / 256) * 256;
                const use_qq = self.k.fp8.hasDecodeQQ() and (fused_topk or fused_topk_qc) and (layer.dims & 127) == 0;
                if (fused_topk) {
                    const glue = self.tri.own.?;
                    _ = try glue.route.tryTopkPlanEpClear(self.stream, s.router_l, experts_n + 1, experts_n, s.slots - 1, s.wts, s.slots, n, true, 0, e, tile, plan, 0, 0, if (use_qq) s.mixed else 0, up_xq, up_xs, layer.dims);
                } else if (fused_topk_qc) {
                    const glue = self.tri.own.?;
                    _ = try glue.route.tryTopkQuantClear(self.stream, s.router_l, experts_n + 1, experts_n, s.slots - 1, picks, s.wts, s.slots, n, true, s.mixed, up_xq, up_xs, layer.dims, 0);
                    if (self.k.router.hasEp()) try self.k.router.routeEp(self.stream, picks, pairs, 0, e, tile, plan) else try self.k.router.route(self.stream, picks, pairs, e, tile, plan);
                } else {
                    // Use PDL-enabled routeEp(first=0) when available so topkMany -> plan -> fp8_up preserves PDL across all 40 layers!
                    if (self.k.router.hasEp()) try self.k.router.routeEp(self.stream, picks, pairs, 0, e, tile, plan) else try self.k.router.route(self.stream, picks, pairs, e, tile, plan);
                }
                const items = cuda.grouped.maxItems(pairs, e, tile);
                if (use_qq) {
                    const xs_off = (pairs * layer.width + 255) / 256 * 256;
                    try self.k.fp8.runDecodeUpQQ(self.stream, up_xq, up_xs, layer.dims, s.slots, layer, plan, s.moe_act, s.moe_act + xs_off, items, skip);
                    try self.k.fp8.runDecodeDownF32Q(self.stream, s.moe_act, s.moe_act + xs_off, layer.width, layer, plan, s.y, items, skip);
                } else if (self.k.fp8.hasDecodeQ()) {
                    const xs_off = (pairs * layer.width + 255) / 256 * 256;
                    try self.k.fp8.runDecodeUpQ(self.stream, .{ .x = s.mixed, .stride = layer.dims, .slots = s.slots }, layer, plan, s.moe_act, s.moe_act + xs_off, items, skip);
                    try self.k.fp8.runDecodeDownF32Q(self.stream, s.moe_act, s.moe_act + xs_off, layer.width, layer, plan, s.y, items, skip);
                } else {
                    try self.k.fp8.run(self.stream, .up, .{ .x = s.mixed, .stride = layer.dims, .slots = s.slots }, layer, plan, false, s.moe_act, items, skip);
                    try self.k.fp8.run(self.stream, .down_f32, .{ .x = s.moe_act, .stride = layer.width }, layer, plan, false, s.y, items, skip);
                }
                if (side != null) try shared.join(self, side, native, n) else try @import("cuda_shared_split.zig").run(self, native, n);
                return;
            }
            // TP2/TP4 Decode (!prompt): direct weighted accumulation into s.moe_f32 + side-stream shared expert -> fused IPC AR!
            const has_shared = native.split_shared or native.rank == 0;
            const side_tp = if (has_shared and !self.hooks.prompt) self.s.side else null;
            var need_clear = false;
            if (side_tp) |sx| {
                if (!side_forked) {
                    try sx.fork.record(self.stream);
                    try sx.stream.wait(sx.fork);
                    try shared_split.runOutOn(self, sx.stream, native, n);
                    try sx.join.record(sx.stream);
                }
                need_clear = true;
            } else if (has_shared) {
                try shared_split.runOut(self, native, n);
                try self.k.fp8.sharedWeightedInit(self.stream, s.shared_out, s.wts, s.moe_f32, n, dims, s.slots);
            } else {
                need_clear = true;
            }
            const tile: usize = 16;
            const up_xq = s.hc_up;
            const up_xs = s.hc_up + ((n * layer.dims + 255) / 256) * 256;
            const use_qq = self.k.fp8.hasDecodeQQ() and (fused_topk or fused_topk_qc) and (layer.dims & 127) == 0;
            if (fused_topk) {
                const glue = self.tri.own.?;
                const inline_clear = need_clear and n * dims <= 98304;
                if (need_clear and !inline_clear) {
                    try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(s.moe_f32, 0, n * dims * 4, self.stream.handle), "cuMemsetD8Async");
                }
                _ = try glue.route.tryTopkPlanEpClear(self.stream, s.router_l, experts_n + 1, experts_n, s.slots - 1, s.wts, s.slots, n, true, owned.first, e, tile, plan, if (inline_clear) s.moe_f32 else 0, if (inline_clear) n * dims else 0, if (use_qq) s.mixed else 0, up_xq, up_xs, layer.dims);
            } else if (fused_topk_qc) {
                const glue = self.tri.own.?;
                _ = try glue.route.tryTopkQuantClear(self.stream, s.router_l, experts_n + 1, experts_n, s.slots - 1, picks, s.wts, s.slots, n, true, s.mixed, up_xq, up_xs, layer.dims, if (need_clear) s.moe_f32 else 0);
                if (use_ep_fused) try self.k.router.routeEp(self.stream, picks, pairs, owned.first, e, tile, plan) else try self.k.router.route(self.stream, picks, pairs, e, tile, plan);
            } else {
                const cleared_in_plan = need_clear and use_ep_fused and
                    try self.k.router.tryRouteEpClear(self.stream, picks, pairs, owned.first, e, tile, plan, s.moe_f32, n * dims);
                if (!cleared_in_plan) {
                    if (need_clear) try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(s.moe_f32, 0, n * dims * 4, self.stream.handle), "cuMemsetD8Async");
                    if (use_ep_fused) try self.k.router.routeEp(self.stream, picks, pairs, owned.first, e, tile, plan) else try self.k.router.route(self.stream, picks, pairs, e, tile, plan);
                }
            }
            const items = cuda.grouped.maxItems(pairs, e, tile);
            if (use_qq) {
                const xs_off = (pairs * layer.width + 255) / 256 * 256;
                try self.k.fp8.runDecodeUpQQ(self.stream, up_xq, up_xs, layer.dims, s.slots, layer, plan, s.moe_act, s.moe_act + xs_off, items, skip);
                try self.k.fp8.runDecodeDownWeightedQ(self.stream, s.moe_act, s.moe_act + xs_off, layer.width, s.slots, layer, plan, s.wts, s.moe_f32, items, skip);
            } else if (self.k.fp8.hasDecodeQ()) {
                const xs_off = (pairs * layer.width + 255) / 256 * 256;
                try self.k.fp8.runDecodeUpQ(self.stream, .{ .x = s.mixed, .stride = layer.dims, .slots = s.slots }, layer, plan, s.moe_act, s.moe_act + xs_off, items, skip);
                try self.k.fp8.runDecodeDownWeightedQ(self.stream, s.moe_act, s.moe_act + xs_off, layer.width, s.slots, layer, plan, s.wts, s.moe_f32, items, skip);
            } else {
                try self.k.fp8.run(self.stream, .up, .{ .x = s.mixed, .stride = layer.dims, .slots = s.slots }, layer, plan, false, s.moe_act, items, skip);
                try self.k.fp8.runDownWeighted(self.stream, s.moe_act, layer.width, s.slots, layer, plan, s.wts, s.moe_f32, items, skip);
            }
            if (native.world != 1) {
                const collective = self.m.collective orelse return error.TensorParallelUnavailable;
                if (side_tp) |sx| {
                    try self.stream.wait(sx.join);
                    if (comptime @hasField(@TypeOf(self.*), "defer_moe_ipc")) {
                        if (self.defer_moe_ipc) {
                            self.pending_ipc_moe = 2;
                            self.pending_bf16 = true;
                            return;
                        }
                    }
                    if (!try collective.trySumSharedToBf16(self.stream, s.moe_f32, s.shared_out, s.wts, s.branch, n, dims, s.slots)) {
                        try self.k.fp8.sharedWeightedAddToBf16(self.stream, s.moe_f32, s.shared_out, s.wts, s.branch, n, dims, s.slots);
                        try collective.sumBf16(self.stream, s.branch, n * dims);
                    }
                } else {
                    if (comptime @hasField(@TypeOf(self.*), "defer_moe_ipc")) {
                        if (self.defer_moe_ipc) {
                            self.pending_ipc_moe = 1;
                            self.pending_bf16 = true;
                            return;
                        }
                    }
                    if (!try collective.trySumF32ToBf16(self.stream, s.moe_f32, s.branch, n * dims)) {
                        try ops.f32ToBf16(self.k, self.stream, s.moe_f32, s.branch, n * dims);
                        try collective.sumBf16(self.stream, s.branch, n * dims);
                    }
                }
                self.pending_bf16 = true;
                return;
            }
            if (side_tp) |sx| {
                try self.stream.wait(sx.join);
                try self.k.fp8.sharedWeightedAddF32(self.stream, s.moe_f32, s.shared_out, s.wts, n, dims, s.slots);
            }
            self.pending_f32 = true;
            return;
        },
        else => return error.UnsupportedQuantization,
    }
    if (side != null) try shared.join(self, side, native, n) else try @import("cuda_shared_split.zig").run(self, native, n);
    if (native.world != 1) {
        const collective = self.m.collective orelse return error.TensorParallelUnavailable;
        if (exchange.rowSplit(native.world, n)) return exchange.run(self, collective, n);
        try collective.sum(self.stream, s.y, pairs * dims);
    }
}

/// `picks` as this rank's expert ids into `out`: its own experts from 0, every other id (and the shared slot) `count`.
fn ownPicks(self: anytype, picks: u64, out: u64, pairs: usize, first: usize, count: usize) !u64 {
    var a: cuda.Args = .{};
    a.add(picks);
    a.add(out);
    for ([_]usize{ pairs, first, count }) |v| a.add(@as(i32, @intCast(v)));
    try cuda.launch.launch(self.k.ep_picks, .{ .grid = .{ .x = @intCast((pairs + 255) / 256) }, .block = .{ .x = 256 } }, self.stream, &a);
    return out;
}

/// Block-FP8 pairs (W8A16) at NVFP4's decode/prompt tile: `act` bf16, `out` fp32; the shared slot is skipped.
pub fn fp8(k: *const Kernels, stream: cuda.Stream, picks: u64, x: u64, layer: cuda.experts.Layer, plan: cuda.grouped.Plan, pairs: usize, n: usize, out: u64, act: u64, slot_n: usize) !void {
    if (layer.format != .fp8g) return error.UnsupportedQuantization;
    const e = experts_n;
    const prompt = nvfp4_tile.size(k, n) != 16;
    const tile: usize = if (prompt) cuda.experts.promptTile(.fp8g) else 16;
    try k.router.route(stream, picks, pairs, e, tile, plan);
    const items = cuda.grouped.maxItems(pairs, e, tile);
    try k.fp8.run(stream, .up, .{ .x = x, .stride = layer.dims, .slots = slot_n }, layer, plan, prompt, act, items, experts_n);
    try k.fp8.run(stream, .down_f32, .{ .x = act, .stride = layer.width }, layer, plan, prompt, out, items, experts_n);
}

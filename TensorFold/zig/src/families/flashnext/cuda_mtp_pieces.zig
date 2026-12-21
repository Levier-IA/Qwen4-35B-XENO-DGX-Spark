//! The draft head's passes as kernels alone (their ids staged first), so a graph can hold them on any rank.
const std = @import("std");
const wt = @import("cuda_prompt_wt.zig");
const mtp = @import("cuda_mtp.zig");
const window_graph = @import("cuda_window_graph.zig");

const dims = wt.dims;
const streams = wt.streams;
const wide = wt.wide;
const eps = wt.eps;
const fc_sk = mtp.fc_sk;
const pss_n = mtp.pss_n;

/// One piece of forwardHead: the head's layer over `m` rows from `input` (main-model streams), scored when `score`.
pub fn Piece(comptime O: type, comptime P: type) type {
    return struct {
        o: O,
        p: *P,
        d: *mtp.Draft,
        input: u64,
        m: usize,
        last: bool,
        score: bool,
        /// A prompt piece keeps only its KV/indexer caches; its proposal outputs are never read.
        kv_only: bool = false,

        pub fn run(r: @This()) !void {
            const pp = r.p;
            const ps = pp.s;
            const ee = r.o.e;
            const t = r.o.tri;
            const hh = r.o.h;
            const m = r.m;
            pp.pending = null;
            // the embedding branch: the token's row (stream 0 of the four copies), normed, fc_embedding
            if (ee.table.dense) {
                try t.embedDense(ps.ids, ee.table.w.ptr, ps.ple_keys, dims, streams, m);
            } else {
                try t.embed(ps.ids, ee.table.w.ptr, ee.table.s.ptr, ee.table.b.ptr, ps.ple_keys, dims, streams, m);
            }
            try @import("cuda_media.zig").injectNext(r.d.media, ee.stream.*, ps.ple_keys, r.d.len, m);
            try t.rmsnorm(ps.ple_keys, hh.norm_e.ptr, ps.mixed, ps.xsm, eps, wide, m, dims, dims);
            if (hh.fc_e.native != null) {
                _ = try pp.lane(ps.mixed, ps.xsm, hh.fc_e, ps.branch, ps.dummy, m, 1);
            } else {
                const esk = try pp.lane(ps.mixed, ps.xsm, hh.fc_e, ps.dummy, ps.part, m, fc_sk);
                try pp.sumSlices(ps.part, ps.branch, true, m * dims, esk);
            }
            // the hidden branch: the four streams normed as one row, fc_hidden on each stream
            try t.rmsnorm(r.input, hh.norm_h.ptr, ps.norm, ps.gq, eps, wide, m, wide, wide);
            if (hh.fc_h.native != null) {
                _ = try pp.lane(ps.norm, ps.gq, hh.fc_h, ps.ple_gated, ps.dummy, streams * m, 1);
            } else {
                const hsk = try pp.lane(ps.norm, ps.gq, hh.fc_h, ps.dummy, ps.part, streams * m, fc_sk);
                try pp.sumSlices(ps.part, ps.ple_gated, true, streams * m * dims, hsk);
            }
            try t.addStreams(ps.branch, ps.ple_gated, ps.h, m, dims, streams);
            // the layer: attention over the head's own cache, its experts
            const hc = @import("cuda_batch_hc.zig");
            if ((comptime @hasField(@TypeOf(pp.*), "tri")) and hc.fuses(pp, hh.layer.attn_hc, m, .{})) {
                try hc.writebackNorm(pp, hh.layer.attn_hc, 0, m);
                try hc.readoutNative(pp, hh.layer.attn_hc, 0, m);
            } else {
                try pp.writeback(0, m);
                try pp.readout(hh.layer.attn_hc, 0, m);
            }
            if (r.kv_only) {
                try pp.attnBlockCache(&hh.layer, 0);
                return;
            }
            const zs = @import("cuda_zero_slice.zig");
            const use_zs = if (comptime @hasField(@TypeOf(pp.*), "zero_slices")) blk: {
                pp.zero_slices = zs.usable(ps.part_zero, 0, false, hh.layer.out.native != null);
                break :blk pp.zero_slices;
            } else false;
            try pp.attnBlock(&hh.layer, 0);
            const sl_cap = if (comptime @hasField(@TypeOf(ps.*), "cap")) ps.cap else m;
            const sl = zs.slices(use_zs, sl_cap, m, pp.out_slices);
            if (comptime @hasField(@TypeOf(pp.*), "zero_slices")) pp.zero_slices = false;
            if ((comptime @hasField(@TypeOf(pp.*), "tri")) and r.last and m == 1 and hc.fusesTarget(pp, hh.layer.mlp_hc, 1, .{})) {
                try t.hcWritebackNorm(ps.h, ps.h, ps.pss, ps.part, ps.inj, ps.dummy, ps.dummy, hh.layer.mlp_hc.scale.ptr, ps.norm, eps, sl.stride, 1, dims, streams, 4, 1, 1, sl.count);
                try hc.readoutNative(pp, hh.layer.mlp_hc, 0, 1);
            } else {
                try t.hcWriteback(ps.h, ps.h, ps.pss, ps.part, "*fp32", ps.inj, ps.dummy, "*bf16", ps.dummy, "*bf16", sl.stride, m, dims, streams, 4, 1, 1, sl.count);
                // the cache is written; only the call's last row reaches d.out, so the experts run on it alone
                if (!r.last) return;
                if (m > 1) {
                    try pp.copy(ps.h, ps.h + (m - 1) * wide * 2, wide * 2);
                    try pp.copy(ps.pss, ps.pss + (m - 1) * pss_n * 4, pss_n * 4);
                    pp.rows = 1;
                }
                try pp.readout(hh.layer.mlp_hc, 0, 1);
            }
            try pp.moeBlock(&hh.layer);
            pp.pending = 0;
            if ((comptime @hasField(@TypeOf(pp.*), "tri")) and r.score and hc.fuses(pp, hh.mixer, 1, .{})) {
                try hc.writebackNorm(pp, hh.mixer, 0, 1);
                try hc.readoutNative(pp, hh.mixer, 0, 1);
                // Keep writebackNorm -> readoutNative adjacent to preserve PDL; copy d.out after readoutNative!
                try pp.copy(r.d.out.ptr, ps.h, wide * 2);
                try hh.project(pp, ps.mixed, ps.xsm, r.d.dlogits.ptr, 1);
            } else {
                try pp.writeback(0, 1);
                try pp.copy(r.d.out.ptr, ps.h, wide * 2);
                if (!r.score) return;
                // the last row's streams and sums are at row 0, where the captured kernels' pointers stay aligned
                try pp.readout(hh.mixer, 0, 1);
                try hh.project(pp, ps.mixed, ps.xsm, r.d.dlogits.ptr, 1);
            }
        }
    };
}

/// A piece as its graph, keyed by what its kernels read (eagerly with media); the head's layer runs no collective.
pub fn runPiece(one: anytype, score_rows: u64) !void {
    const e = one.o.e;
    const d = one.d;
    const s = one.p.s;
    if (one.kv_only or !window_graph.enabled() or d.media != null) return one.run();
    const key: window_graph.HeadKey = .init(d, one.m, one.last, one.score, one.input, s, score_rows);
    try e.graphs.head.run(e.gpa, e.stream.*, key, one);
}

/// A group of lanes' rows in one head pass (headGroup), `total` rows staged: each lane's last row its own.
pub fn Group(comptime O: type, comptime P: type, comptime G: type) type {
    return struct {
        o: O,
        p: *P,
        group: G,
        total: usize,
        copy_logits: bool = true,

        pub fn run(r: @This()) !void {
            const pp = r.p;
            const ps = pp.s;
            const ee = r.o.e;
            const t = r.o.tri;
            const hh = r.o.h;
            const tot = r.total;
            pp.pending = null;
            if (ee.table.dense) {
                try t.embedDense(ps.ids, ee.table.w.ptr, ps.ple_keys, dims, streams, tot);
            } else {
                try t.embed(ps.ids, ee.table.w.ptr, ee.table.s.ptr, ee.table.b.ptr, ps.ple_keys, dims, streams, tot);
            }
            try t.rmsnorm(ps.ple_keys, hh.norm_e.ptr, ps.mixed, ps.xsm, eps, wide, tot, dims, dims);
            if (hh.fc_e.native != null) {
                _ = try pp.lane(ps.mixed, ps.xsm, hh.fc_e, ps.branch, ps.dummy, tot, 1);
            } else {
                const esk = try pp.lane(ps.mixed, ps.xsm, hh.fc_e, ps.dummy, ps.part, tot, fc_sk);
                try pp.sumSlices(ps.part, ps.branch, true, tot * dims, esk);
            }
            // each lane's rows of main-model streams, side by side (the head reads them as one block of rows)
            var row0: usize = 0;
            for (r.group.rows, r.group.nexts) |rw, nx| {
                try pp.copy(ps.ple_nrow + row0 * wide * 2, rw, nx.len * wide * 2);
                row0 += nx.len;
            }
            try t.rmsnorm(ps.ple_nrow, hh.norm_h.ptr, ps.norm, ps.gq, eps, wide, tot, wide, wide);
            if (hh.fc_h.native != null) {
                _ = try pp.lane(ps.norm, ps.gq, hh.fc_h, ps.ple_gated, ps.dummy, streams * tot, 1);
            } else {
                const hsk = try pp.lane(ps.norm, ps.gq, hh.fc_h, ps.dummy, ps.part, streams * tot, fc_sk);
                try pp.sumSlices(ps.part, ps.ple_gated, true, streams * tot * dims, hsk);
            }
            try t.addStreams(ps.branch, ps.ple_gated, ps.h, tot, dims, streams);
            const hc = @import("cuda_batch_hc.zig");
            if (hc.fuses(pp, hh.layer.attn_hc, tot, .{})) {
                try hc.writebackNorm(pp, hh.layer.attn_hc, 0, tot);
                try hc.readoutNative(pp, hh.layer.attn_hc, 0, tot);
            } else {
                try pp.writeback(0, tot);
                try pp.readout(hh.layer.attn_hc, 0, tot);
            }
            const zs = @import("cuda_zero_slice.zig");
            pp.zero_slices = zs.usable(ps.part_zero, 0, false, hh.layer.out.native != null);
            try pp.attnBlock(&hh.layer, 0);
            const sl = zs.slices(pp.zero_slices, ps.cap, tot, pp.out_slices);
            pp.zero_slices = false;
            // Only each lane's last row reaches d.out and the draft head: compact before mlp_hc + moeBlock (row i <= last).
            const lanes_n = r.group.ds.len;
            if (tot == lanes_n and hc.fusesTarget(pp, hh.layer.mlp_hc, lanes_n, .{})) {
                try t.hcWritebackNorm(ps.h, ps.h, ps.pss, ps.part, ps.inj, ps.dummy, ps.dummy, hh.layer.mlp_hc.scale.ptr, ps.norm, eps, sl.stride, lanes_n, dims, streams, 4, 1, 1, sl.count);
                try hc.readoutNative(pp, hh.layer.mlp_hc, 0, lanes_n);
            } else {
                try t.hcWriteback(ps.h, ps.h, ps.pss, ps.part, "*fp32", ps.inj, ps.dummy, "*bf16", ps.dummy, "*bf16", sl.stride, tot, dims, streams, 4, 1, 1, sl.count);
                if (tot > lanes_n) {
                    row0 = 0;
                    for (r.group.nexts, 0..) |nx, i| {
                        const last = row0 + nx.len - 1;
                        if (last != i) {
                            try pp.copy(ps.h + i * wide * 2, ps.h + last * wide * 2, wide * 2);
                            try pp.copy(ps.pss + i * pss_n * 4, ps.pss + last * pss_n * 4, pss_n * 4);
                        }
                        row0 += nx.len;
                    }
                    pp.rows = lanes_n;
                }
                try pp.readout(hh.layer.mlp_hc, 0, lanes_n);
            }
            try pp.moeBlock(&hh.layer);
            pp.pending = 0;
            if (r.group.scores and hc.fuses(pp, hh.mixer, lanes_n, .{})) {
                try hc.writebackNorm(pp, hh.mixer, 0, lanes_n);
                try hc.readoutNative(pp, hh.mixer, 0, lanes_n);
                for (r.group.ds, 0..) |d, i| try pp.copy(d.out.ptr, ps.h + i * wide * 2, wide * 2);
            } else {
                try pp.writeback(0, lanes_n);
                for (r.group.ds, 0..) |d, i| try pp.copy(d.out.ptr, ps.h + i * wide * 2, wide * 2);
                if (!r.group.scores) return;
                try pp.readout(hh.mixer, 0, lanes_n);
            }
            const n_ids = hh.ids.len;
            _ = try pp.lane(ps.mixed, ps.xsm, hh.draft, ps.head_local, ps.dummy, lanes_n, 1);
            if (r.copy_logits) {
                for (r.group.ds, 0..) |d, i| try pp.copy(d.dlogits.ptr, ps.head_local + i * n_ids * 2, n_ids * 2);
            }
        }
    };
}

/// A group as its graph, keyed by each lane's draft buffers, rows and geometry, then the scratch.
pub fn runGroup(run: anytype, score_rows: u64) !void {
    const e = run.o.e;
    const s = run.p.s;
    if (!window_graph.enabled()) return run.run();
    // Heterogeneous absorb Step 0 (ds.len>=4, total>ds.len) has O(8^L) variable accept-length tuples; run eagerly so hot Step 1..7 graphs stay warm!
    if (run.group.ds.len >= 4 and run.total > run.group.ds.len) return run.run();
    const copy_logits = if (@hasField(@TypeOf(run), "copy_logits")) run.copy_logits else true;
    const key: window_graph.HeadManyKey = .initCopy(run.group.ds, run.group.nexts, run.group.rows, run.total, run.group.scores, copy_logits, s, score_rows);
    try e.graphs.head_many.run(e.gpa, e.stream.*, key, run);
}

//! Grouped experts behind one call: a layer view per format on grouped.zig's plan, decode rows and prompt rows apart.
const std = @import("std");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");
const grouped = @import("grouped.zig");
const driver = @import("driver.zig");
const ggml = @import("ggml.zig");
const prompt_layout = @import("experts_prompt_layout.zig");

const Driver = driver.Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;
const Plan = grouped.Plan;
const Affine3Experts = @import("experts3.zig").Affine3Experts;
pub const Bf16Experts = @import("experts_bf16.zig").Bf16Experts;
pub const Mxfp4Experts = @import("experts_mxfp4.zig").Mxfp4Experts;

pub const Format = enum { affine4, affine3, fp8g, nvfp4, nvfp4_csf0, exl3, iq2xxs, bf16, mxfp4 };

/// One layer's experts on the device as each format's make() lays them out; a family stacks its shared ones last.
pub const Layer = struct {
    format: Format,
    exl3: ?@import("exl3_experts.zig").Layer = null,
    up: u64, // affine4 [E][NI/32][D/64][288] int32; fp8g [E][NI/32][D/32][2][32][2][4]; nvfp4 [E][NI/32][D/32][2][144]; nvfp4_csf0 [E][NI/32] blocks (experts32.zig); iq2xxs [E][NI/16][D/256][1056] bytes (ggml.zig); bf16 [E][NI/32][D/32][4][32] uint4
    // mxfp4's up: [E][2][NI][D/2] (gate, then up) and down: [E][D][NI/2] E2M1 bytes as stored.
    down: u64, // affine4 [E][D/32][NI/64][288]; fp8g [E][D/32][NI/32][1][32][2][4]; nvfp4 [E][D/32][NI/32][1][144]; nvfp4_csf0 [E][D/32] blocks; iq2xxs [E][D/16][NI/256][1056]; bf16 [E][D/32][NI/32][4][32]
    up_scale: u64 = 0, // fp8g [E][2][NI/128][D/128] fp32; nvfp4 [E][2]; mxfp4 [E][2][NI][D/32] E8M0; affine4: in blocks
    down_scale: u64 = 0, // fp8g [E][1][D/128][NI/128]; nvfp4 [E][1]; mxfp4 [E][D][NI/32] E8M0
    width: usize, // NI
    dims: usize, // D
    experts: usize,
    limit: f32 = 0.0, // fp8g, nvfp4: the SwiGLU clamp, 0 for none
    situ: [2]f32 = .{ 0, 0 }, // mxfp4: up's SiTU beta and linear beta (ERNIE 5.5's 4 and 25); 0: no up
    after: bool = false, // exl3: clamp silu's output (min(silu(g), L): Ling), not its input (silu(min(g, L))); others refuse it
    relu2: bool = false, // nvfp4: up is one projection under relu^2 (Nemotron), not SwiGLU's gate and up; iq2xxs: always
    swiglu: bool = false, // affine4: up is gate and up interleaved per group ([E][NI/32][D/64][2][288]) under SwiGLU
    shared: i32 = -1, // affine3: the expert whose tables are 4-bit (a SwiGLU pair at shared_up, down at shared_down)
    shared_up: u64 = 0,
    shared_down: u64 = 0,
};

/// A call's epilogue: up with its format's activation (affine4 relu^2, mxfp4 SiTU, else SwiGLU), down to fp32 or bf16.
pub const Epi = enum { up, down_f32, down_bf16 };

/// The rows in: bf16 `x` rows `stride` apart; `up` reads token rows (`slots` pairs a row), down reads pair rows.
pub const Rows = struct { x: u64, stride: usize, slots: usize = 0 };

/// The kernels of every format a family loaded; a layer whose format is not loaded is refused.
pub const Grouped = struct {
    exl3: ?*@import("exl3_grouped.zig").Grouped = null,
    affine4: ?*const Affine4Experts = null,
    affine3: ?*const Affine3Experts = null,
    fp8g: ?*const Fp8Experts = null,
    nvfp4: ?*const Nvfp4Experts = null,
    nvfp4_csf0: ?*const @import("experts32.zig").Nvfp4b32Experts = null,
    iq2xxs: ?*const Iq2xxsExperts = null,
    bf16: ?*const Bf16Experts = null,
    mxfp4: ?*const Mxfp4Experts = null,

    /// Decode rows: `items` bounds the plan, `pairs` its picks; `tile` 16 or 64 (EXL3 only); `skip` an expert or -1.
    pub fn decode(g: Grouped, s: Stream, epi: Epi, in: Rows, l: Layer, p: Plan, out: u64, items: usize, pairs: usize, tile: usize, skip: i32) !void {
        if (l.after and l.format != .exl3) return error.OptionNotBuilt; // the clamp-after order is built for EXL3 only
        switch (l.format) {
            .exl3 => return (g.exl3 orelse return error.FormatNotLoaded).run(s, epi, in, l, p, out, items, pairs, tile, skip),
            .affine4 => {
                const a = g.affine4 orelse return error.FormatNotLoaded;
                if (epi == .down_bf16) return error.EpilogueNotBuilt;
                if (skip >= 0 or l.limit != 0) return error.OptionNotBuilt;
                const up = epi == .up;
                const nb = (if (up) l.width else l.dims) / 32;
                const w = Affine4Experts.view(l, up);
                return a.run(s, up, up and l.swiglu, in.x, in.stride, if (up) in.slots else 0, w.ptr, w.kg, nb, p, out, w.n, items * nb);
            },
            .affine3 => {
                const a = g.affine3 orelse return error.FormatNotLoaded;
                if (epi == .down_bf16) return error.EpilogueNotBuilt;
                if (skip >= 0 or l.limit != 0 or !l.swiglu) return error.OptionNotBuilt;
                return a.run(s, epi == .up, in, l, p, out, items);
            },
            .fp8g => return (g.fp8g orelse return error.FormatNotLoaded).run(s, epi, in, l, p, false, out, items, skip),
            .nvfp4 => return (g.nvfp4 orelse return error.FormatNotLoaded).run(s, epi, in, l, p, out, items, skip),
            .nvfp4_csf0 => return (g.nvfp4_csf0 orelse return error.FormatNotLoaded).run(s, epi, in, l, p, out, items, skip),
            .iq2xxs => return iq2Run(g.iq2xxs orelse return error.FormatNotLoaded, s, false, epi, in, l, p, out, items, skip),
            .bf16 => return (g.bf16 orelse return error.FormatNotLoaded).run(s, false, epi, in, l, p, out, items, skip),
            .mxfp4 => return (g.mxfp4 orelse return error.FormatNotLoaded).run(s, false, epi, in, l, p, out, items, skip),
        }
    }

    /// Prompt rows: `items` bounds the plan, `pairs` its picks; `tile` 16 or 64 (EXL3 only); `skip` an expert or -1.
    pub fn prompt(g: Grouped, s: Stream, epi: Epi, in: Rows, l: Layer, p: Plan, out: u64, items: usize, pairs: usize, tile: usize, skip: i32) !void {
        if (l.after and l.format != .exl3) return error.OptionNotBuilt; // the clamp-after order is built for EXL3 only
        switch (l.format) {
            .exl3 => return (g.exl3 orelse return error.FormatNotLoaded).run(s, epi, in, l, p, out, items, pairs, tile, skip),
            .affine4 => {
                const a = g.affine4 orelse return error.FormatNotLoaded;
                if (epi == .down_f32) return error.EpilogueNotBuilt;
                if (skip >= 0 or l.limit != 0) return error.OptionNotBuilt;
                const up = epi == .up;
                const nb = (if (up) l.width else l.dims) / 32;
                const w = Affine4Experts.view(l, up);
                return a.runPrompt(s, up, up and l.swiglu, in.x, in.stride, if (up) in.slots else 0, w.ptr, w.kg, nb, p, out, w.n, items);
            },
            .affine3 => {
                const a = g.affine3 orelse return error.FormatNotLoaded;
                if (epi == .down_f32) return error.EpilogueNotBuilt;
                if (skip >= 0 or l.limit != 0 or !l.swiglu) return error.OptionNotBuilt;
                return a.runPrompt(s, epi == .up, in, l, p, out, items);
            },
            .fp8g => return (g.fp8g orelse return error.FormatNotLoaded).run(s, epi, in, l, p, true, out, items, skip),
            .nvfp4 => return (g.nvfp4 orelse return error.FormatNotLoaded).runPrompt(s, epi, in, l, p, out, items, skip),
            .nvfp4_csf0 => return (g.nvfp4_csf0 orelse return error.FormatNotLoaded).runPrompt(s, epi, in, l, p, out, items, skip),
            .iq2xxs => return iq2Run(g.iq2xxs orelse return error.FormatNotLoaded, s, true, epi, in, l, p, out, items, skip),
            .bf16 => return (g.bf16 orelse return error.FormatNotLoaded).run(s, true, epi, in, l, p, out, items, skip),
            .mxfp4 => return (g.mxfp4 orelse return error.FormatNotLoaded).run(s, true, epi, in, l, p, out, items, skip),
        }
    }
};

/// Pairs a prompt item holds, per format (the Python engines' prompt tiles).
pub fn promptTile(f: Format) usize {
    return switch (f) {
        .affine4, .affine3, .fp8g, .nvfp4, .nvfp4_csf0, .exl3, .iq2xxs, .bf16, .mxfp4 => 64,
    };
}

/// IQ2_XXS experts (ggml.cu): relu^2 up, down to fp32 or bf16; packed by Iq2xxsExperts.pack from the raw blocks.
pub const Iq2xxsExperts = ggml.Kernels;

fn iq2Run(k: *const Iq2xxsExperts, s: Stream, prompt: bool, epi: Epi, in: Rows, l: Layer, p: Plan, out: u64, items: usize, skip: i32) !void {
    if (l.limit != 0) return error.OptionNotBuilt;
    const up = epi == .up;
    const o: ggml.Out = switch (epi) {
        .up => .relu2,
        .down_f32 => .f32,
        .down_bf16 => .bf16,
    };
    const n = if (up) l.width else l.dims;
    const kk = if (up) l.dims else l.width;
    return k.experts(s, prompt, .iq2xxs, o, in.x, in.stride, if (up) in.slots else 0, if (up) l.up else l.down, n, kk, p, out, items, skip);
}

fn int(x: usize) c_int {
    return @intCast(x);
}

/// MLX affine-4 experts (experts.cu, experts_prefill.cu, experts_pack.cu): relu^2 up, down to fp32 or bf16 sums.
pub const Affine4Experts = struct {
    up_fn: Function,
    down_fn: Function,
    pair_fn: Function,
    pre_up_fn: Function,
    pre_down_fn: Function,
    pre_pair_fn: Function,
    pack_fn: Function,
    resident: [3]usize, // blocks the decode up, down and pair kernels fill: per SM times SMs

    pub const prompt_smem: u32 = 38400; // Pre<64, 1, 2, 2, 4>: three stages of 800 uint4
    pub const pair_prompt_smem: u32 = 34816; // Pre<64, 2, 2, 2, 4>: two stages of 1088 uint4

    /// The instances' names (cuobjdump -symbols of the experts, experts_prefill and experts_pack fatbins).
    pub const symbols = struct {
        pub const up = "_ZN10tf_experts13expert_kernelILi64ELi1ELi1ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_Pvif";
        pub const down = "_ZN10tf_experts13expert_kernelILi64ELi1ELi0ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_Pvif";
        pub const pair = "_ZN10tf_experts13expert_kernelILi64ELi2ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_Pvif";
        pub const pre_up = "_ZN18tf_experts_prefill14prefill_kernelILi64ELi1ELi1ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_Pvif";
        pub const pre_down = "_ZN18tf_experts_prefill14prefill_kernelILi64ELi1ELi3ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_Pvif";
        pub const pre_pair = "_ZN18tf_experts_prefill14prefill_kernelILi64ELi2ELi2ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_Pvif";
        pub const pack = "_ZN15tf_experts_pack11pack_kernelILi2EEEvPKjPKtS4_Pjiiiiii";
    };

    /// From loaded experts, experts_prefill and experts_pack modules.
    pub fn resolve(decode_mod: Module, prompt_mod: Module, pack_mod: Module, sms: usize) !Affine4Experts {
        var a: Affine4Experts = undefined;
        a.up_fn = try decode_mod.function(symbols.up);
        a.down_fn = try decode_mod.function(symbols.down);
        a.pair_fn = try decode_mod.function(symbols.pair);
        a.pre_up_fn = try prompt_mod.function(symbols.pre_up);
        a.pre_down_fn = try prompt_mod.function(symbols.pre_down);
        a.pre_pair_fn = try prompt_mod.function(symbols.pre_pair);
        a.pack_fn = try pack_mod.function(symbols.pack);
        try a.pre_up_fn.allowDynamicShared(prompt_smem);
        try a.pre_down_fn.allowDynamicShared(prompt_smem);
        try a.pre_pair_fn.allowDynamicShared(pair_prompt_smem);
        a.resident = .{ @max(1, try a.up_fn.occupancy(128, 0)) * sms, @max(1, try a.down_fn.occupancy(128, 0)) * sms, @max(1, try a.pair_fn.occupancy(128, 0)) * sms };
        return a;
    }

    /// The table a call reads: up takes D inputs to NI outputs, down NI to D; K in groups of 64.
    fn view(l: Layer, up: bool) struct { ptr: u64, kg: usize, n: usize } {
        return if (up) .{ .ptr = l.up, .kg = l.dims / 64, .n = l.width } else .{ .ptr = l.down, .kg = l.width / 64, .n = l.dims };
    }

    pub fn argsOf(x: u64, x_stride: usize, slots: usize, w: u64, kg: usize, nb: usize, p: Plan, out: u64, n: usize) launch_.Args {
        var a: launch_.Args = .{};
        a.add(x);
        a.add(int(x_stride));
        a.add(int(slots));
        a.add(w);
        a.add(int(kg));
        a.add(int(nb));
        for ([_]u64{ p.items, p.counts, p.members, out }) |v| a.add(v);
        a.add(int(n));
        a.add(@as(f32, 0.0));
        return a;
    }

    /// experts.run (decode form): `up` takes token rows (relu^2, or SwiGLU over a `pair` table), else pair rows to f32.
    pub fn run(e: *const Affine4Experts, s: Stream, up: bool, pair: bool, x: u64, x_stride: usize, slots: usize, w: u64, kg: usize, nb: usize, p: Plan, out: u64, n: usize, max_units: usize) !void {
        const which: usize = if (!up) 1 else if (pair) 2 else 0;
        const grid = @min((max_units + 3) / 4, e.resident[which]);
        if (grid < 1) return;
        var a = argsOf(x, x_stride, slots, w, kg, nb, p, out, n);
        const cfg: launch_.Config = .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = 128 }, .shared = 0 };
        try launch_.launch(if (!up) e.down_fn else if (pair) e.pair_fn else e.up_fn, cfg, s, &a);
    }

    /// experts.prefill: 64 pairs x 128 columns a CTA; `up` relu^2 (or SwiGLU over a `pair` table), else bf16 sums.
    pub fn runPrompt(e: *const Affine4Experts, s: Stream, up: bool, pair: bool, x: u64, x_stride: usize, slots: usize, w: u64, kg: usize, nb: usize, p: Plan, out: u64, n: usize, max_items: usize) !void {
        const grid = max_items * ((nb + 3) / 4);
        if (grid < 1) return;
        var a = argsOf(x, x_stride, slots, w, kg, nb, p, out, n);
        const smem: u32 = if (up and pair) pair_prompt_smem else prompt_smem;
        const cfg: launch_.Config = .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = 256 }, .shared = smem };
        try launch_.launch(if (!up) e.pre_down_fn else if (pair) e.pre_pair_fn else e.pre_up_fn, cfg, s, &a);
    }

    /// experts.make: e experts' MLX words (n, k/8), scales and biases (n, k/64) on the device into `out`'s blocks.
    pub fn pack(e: *const Affine4Experts, s: Stream, words: u64, scales: u64, biases: u64, out: u64, count: usize, n: usize, k: usize) !void {
        return e.packInto(s, words, scales, biases, out, count, n, k, 1, 0);
    }

    /// pack into the `mi`-th of `m` interleaved tables ([E][n/32][k/64][m][288]): gate then up for the pair form.
    pub fn packInto(e: *const Affine4Experts, s: Stream, words: u64, scales: u64, biases: u64, out: u64, count: usize, n: usize, k: usize, m: usize, mi: usize) !void {
        const kg = k / 64;
        const nb = n / 32;
        var a: launch_.Args = .{};
        for ([_]u64{ words, scales, biases, out }) |v| a.add(v);
        for ([_]usize{ n, k / 8, kg, nb, m, mi }) |v| a.add(int(v));
        try launch_.launch(e.pack_fn, .{ .grid = .{ .x = @intCast(kg), .y = @intCast(nb), .z = @intCast(count) }, .block = .{ .x = 288 } }, s, &a);
    }

    /// Bytes of e experts' blocks for n outputs from k inputs ([E][n/32][k/64][288] int32).
    pub fn bytes(count: usize, n: usize, k: usize) usize {
        return count * (n / 32) * (k / 64) * 288 * 4;
    }

    /// Bytes of e experts' gate-and-up pair tables ([E][n/32][k/64][2][288] int32).
    pub fn pairBytes(count: usize, n: usize, k: usize) usize {
        return 2 * bytes(count, n, k);
    }
};

pub const RowsExperts = @import("experts_rows.zig").RowsExperts;

/// Block-FP8 experts (fp8/experts.cu): the Python packing, kernels and grid choice, decode and prompt forms.
pub const Fp8Experts = struct {
    mod: Module,
    fns: [2][3]Function, // decode, prompt; by Epi
    resident: [2][3]usize, // blocks the grid may hold: per SM times SMs
    p_down_w: Function,
    p_down_w_res: usize,
    quant_k128: Function,
    p_up_q: Function,
    p_up_q_res: usize,
    p_down_w_q: Function,
    p_down_w_q_res: usize,
    p_up_q_128: ?Function = null,
    p_up_q_128_res: usize = 0,
    p_down_w_q_128: ?Function = null,
    p_down_w_q_128_res: usize = 0,
    p_up_q_192: ?Function = null,
    p_up_q_192_res: usize = 0,
    p_down_w_q_192: ?Function = null,
    p_down_w_q_192_res: usize = 0,
    down_w: Function,
    down_w_res: usize,
    up_w1: Function,
    up_w1_res: usize,
    up_w1_sk4: ?Function = null,
    up_w1_sk4_res: usize = 0,
    up_w1_sk8: ?Function = null,
    up_w1_sk8_res: usize = 0,
    down_w_w1: Function,
    down_w_w1_res: usize,
    down_w_w1_sk4: ?Function = null,
    down_w_w1_sk4_res: usize = 0,
    // Producer-packed per-32 E4M3 SwiGLU decode MoE (W8A8 QMMA down, 0 fp8pair ALU, -43.75% s.moe_act)
    up_q: ?Function = null,
    up_q_res: usize = 0,
    up_w1_q: ?Function = null,
    up_w1_q_res: usize = 0,
    up_w1_sk4_q: ?Function = null,
    up_w1_sk4_q_res: usize = 0,
    up_w1_sk8_q: ?Function = null,
    up_w1_sk8_q_res: usize = 0,
    up_qq: ?Function = null,
    up_qq_res: usize = 0,
    up_w1_qq: ?Function = null,
    up_w1_qq_res: usize = 0,
    up_w2_sk2_qq: ?Function = null,
    up_w2_sk2_qq_res: usize = 0,
    up_w4_sk4_qq: ?Function = null,
    up_w4_sk4_qq_res: usize = 0,
    up_w1_sk4_qq: ?Function = null,
    up_w1_sk4_qq_res: usize = 0,
    up_w1_sk8_qq: ?Function = null,
    up_w1_sk8_qq_res: usize = 0,
    down_f32_q: ?Function = null,
    down_f32_q_res: usize = 0,
    down_w_q: ?Function = null,
    down_w_q_res: usize = 0,
    down_w_w1_q: ?Function = null,
    down_w_w1_q_res: usize = 0,
    down_w_w1_sk2_q: ?Function = null,
    down_w_w1_sk2_q_res: usize = 0,
    down_w_w1_sk4_q: ?Function = null,
    down_w_w1_sk4_q_res: usize = 0,
    decode_q: bool = false,
    decode_qq: bool = false,
    pdl: bool = false,
    sms: usize,
    shared_w_init: Function,
    shared_w_add_slot: Function,
    shared_w_add_bf16: Function,
    shared_w_add_f32: ?Function = null,

    pub const cols = 32; // output columns a warp
    pub const block = 128; // the checkpoint's scale block, both ways

    pub const symbols = struct {
        pub const gate_up = "_ZN14tf_fp8_experts17fp8_expert_kernelILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
        pub const gate_up_w1 = "_ZN14tf_fp8_experts17fp8_expert_kernelILi2ELi2ELi1EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
        pub const down_f32 = "_ZN14tf_fp8_experts17fp8_expert_kernelILi1ELi0ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
        pub const down_bf16 = "_ZN14tf_fp8_experts17fp8_expert_kernelILi1ELi3ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
        pub const p_gate_up = "_ZN14tf_fp8_experts24fp8_expert_prompt_kernelILi2ELi2ELi2ELi2EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
        pub const p_down_f32 = "_ZN14tf_fp8_experts24fp8_expert_prompt_kernelILi1ELi0ELi4ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
        pub const p_down_bf16 = "_ZN14tf_fp8_experts24fp8_expert_prompt_kernelILi1ELi3ELi4ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
    };

    pub fn load(d: *const Driver, sms: usize) !Fp8Experts {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.fp8_experts);
        errdefer mod.unload();
        var e: Fp8Experts = .{ .mod = mod, .fns = undefined, .resident = undefined, .p_down_w = undefined, .p_down_w_res = 0, .quant_k128 = undefined, .p_up_q = undefined, .p_up_q_res = 0, .p_down_w_q = undefined, .p_down_w_q_res = 0, .down_w = undefined, .down_w_res = 0, .up_w1 = undefined, .up_w1_res = 0, .down_w_w1 = undefined, .down_w_w1_res = 0, .sms = sms, .shared_w_init = undefined, .shared_w_add_slot = undefined, .shared_w_add_bf16 = undefined };
        const names = [2][3][:0]const u8{ .{ symbols.gate_up, symbols.down_f32, symbols.down_bf16 }, .{ symbols.p_gate_up, symbols.p_down_f32, symbols.p_down_bf16 } };
        for (names, 0..) |set, i| for (set, 0..) |name, j| {
            e.fns[i][j] = try mod.function(name);
            e.resident[i][j] = @max(1, try e.fns[i][j].occupancy(128, 0)) * sms;
        };
        e.p_down_w = try mod.function("fn_fp8_prompt_down_w");
        e.p_down_w_res = @max(1, try e.p_down_w.occupancy(128, 0)) * sms;
        e.quant_k128 = try mod.function("fn_fp8_quant_k128");
        e.p_up_q = try mod.function("fn_fp8_prompt_up_q");
        e.p_up_q_res = @max(1, try e.p_up_q.occupancy(256, 0)) * sms;
        e.p_down_w_q = try mod.function("fn_fp8_prompt_down_w_q");
        e.p_down_w_q_res = @max(1, try e.p_down_w_q.occupancy(256, 0)) * sms;
        e.p_up_q_128 = mod.function("fn_fp8_prompt_up_q_128") catch null;
        if (e.p_up_q_128) |f| {
            try f.allowDynamicShared(58368);
            e.p_up_q_128_res = @max(1, try f.occupancy(512, 58368)) * sms;
        }
        e.p_down_w_q_128 = mod.function("fn_fp8_prompt_down_w_q_128") catch null;
        if (e.p_down_w_q_128) |f| {
            try f.allowDynamicShared(53760);
            e.p_down_w_q_128_res = @max(1, try f.occupancy(512, 53760)) * sms;
        }
        e.p_up_q_192 = mod.function("fn_fp8_prompt_up_q_192") catch null;
        if (e.p_up_q_192) |f| {
            try f.allowDynamicShared(75264);
            e.p_up_q_192_res = @max(1, try f.occupancy(384, 75264)) * sms;
        }
        e.p_down_w_q_192 = mod.function("fn_fp8_prompt_down_w_q_192") catch null;
        if (e.p_down_w_q_192) |f| {
            try f.allowDynamicShared(68352);
            e.p_down_w_q_192_res = @max(1, try f.occupancy(512, 68352)) * sms;
        }
        e.down_w = try mod.function("fn_fp8_down_w");
        e.down_w_res = @max(1, try e.down_w.occupancy(128, 0)) * sms;
        e.up_w1 = try mod.function(symbols.gate_up_w1);
        e.up_w1_res = @max(1, try e.up_w1.occupancy(32, 0)) * sms;
        e.up_w1_sk4 = mod.function("fn_fp8_up_w1_sk4") catch null;
        if (e.up_w1_sk4) |f| e.up_w1_sk4_res = @max(1, (@max(1, try f.occupancy(32, 0)) * sms) / 4);
        e.up_w1_sk8 = mod.function("fn_fp8_up_w1_sk8") catch null;
        if (e.up_w1_sk8) |f| e.up_w1_sk8_res = @max(1, (@max(1, try f.occupancy(32, 0)) * sms) / 8);
        e.down_w_w1 = try mod.function("fn_fp8_down_w_w1");
        e.down_w_w1_res = @max(1, try e.down_w_w1.occupancy(32, 0)) * sms;
        e.down_w_w1_sk4 = mod.function("fn_fp8_down_w_w1_sk4") catch null;
        if (e.down_w_w1_sk4) |f| e.down_w_w1_sk4_res = @max(1, (@max(1, try f.occupancy(32, 0)) * sms) / 4);
        const cap = d.currentCapability() catch 0;
        e.pdl = (cap / 10) >= 12;
        const want_decode_q = @import("sys").environment.read(bool, "TF_FLASHNEXT_MOE_DECODE_FP8", true) catch true;
        if (cap >= 89 and want_decode_q) {
            e.up_q = mod.function("fn_fp8_up_q") catch null;
            if (e.up_q) |f| e.up_q_res = @max(1, try f.occupancy(128, 0)) * sms;
            e.up_w1_q = mod.function("fn_fp8_up_w1_q") catch null;
            if (e.up_w1_q) |f| e.up_w1_q_res = @max(1, try f.occupancy(32, 0)) * sms;
            e.up_w1_sk4_q = mod.function("fn_fp8_up_w1_sk4_q") catch null;
            if (e.up_w1_sk4_q) |f| e.up_w1_sk4_q_res = @max(1, (@max(1, try f.occupancy(32, 0)) * sms) / 4);
            e.up_w1_sk8_q = mod.function("fn_fp8_up_w1_sk8_q") catch null;
            if (e.up_w1_sk8_q) |f| e.up_w1_sk8_q_res = @max(1, (@max(1, try f.occupancy(32, 0)) * sms) / 8);
            e.down_f32_q = mod.function("fn_fp8_down_f32_q") catch null;
            if (e.down_f32_q) |f| e.down_f32_q_res = @max(1, try f.occupancy(128, 0)) * sms;
            e.down_w_q = mod.function("fn_fp8_down_w_q") catch null;
            if (e.down_w_q) |f| e.down_w_q_res = @max(1, try f.occupancy(128, 0)) * sms;
            e.down_w_w1_q = mod.function("fn_fp8_down_w_w1_q") catch null;
            if (e.down_w_w1_q) |f| e.down_w_w1_q_res = @max(1, try f.occupancy(32, 0)) * sms;
            e.down_w_w1_sk2_q = mod.function("fn_fp8_down_w_w1_sk2_q") catch null;
            if (e.down_w_w1_sk2_q) |f| e.down_w_w1_sk2_q_res = @max(1, (@max(1, try f.occupancy(32, 0)) * sms) / 2);
            e.down_w_w1_sk4_q = mod.function("fn_fp8_down_w_w1_sk4_q") catch null;
            if (e.down_w_w1_sk4_q) |f| e.down_w_w1_sk4_q_res = @max(1, (@max(1, try f.occupancy(32, 0)) * sms) / 4);
            e.up_qq = mod.function("fn_fp8_up_qq") catch null;
            if (e.up_qq) |f| e.up_qq_res = @max(1, try f.occupancy(128, 0)) * sms;
            e.up_w1_qq = mod.function("fn_fp8_up_w1_qq") catch null;
            if (e.up_w1_qq) |f| e.up_w1_qq_res = @max(1, try f.occupancy(32, 0)) * sms;
            e.up_w2_sk2_qq = mod.function("fn_fp8_up_w2_sk2_qq") catch null;
            if (e.up_w2_sk2_qq) |f| e.up_w2_sk2_qq_res = @max(1, try f.occupancy(64, 0)) * sms;
            e.up_w4_sk4_qq = mod.function("fn_fp8_up_w4_sk4_qq") catch null;
            if (e.up_w4_sk4_qq) |f| e.up_w4_sk4_qq_res = @max(1, try f.occupancy(128, 0)) * sms;
            e.up_w1_sk4_qq = mod.function("fn_fp8_up_w1_sk4_qq") catch null;
            if (e.up_w1_sk4_qq) |f| e.up_w1_sk4_qq_res = @max(1, (@max(1, try f.occupancy(32, 0)) * sms) / 4);
            e.up_w1_sk8_qq = mod.function("fn_fp8_up_w1_sk8_qq") catch null;
            if (e.up_w1_sk8_qq) |f| e.up_w1_sk8_qq_res = @max(1, (@max(1, try f.occupancy(32, 0)) * sms) / 8);
            e.decode_q = e.up_q != null and e.up_w1_q != null and e.down_f32_q != null and e.down_w_q != null and e.down_w_w1_q != null;
            e.decode_qq = e.decode_q and e.up_qq != null and e.up_w1_qq != null;
        }
        e.shared_w_init = try mod.function("fn_shared_weighted_init");
        e.shared_w_add_slot = try mod.function("fn_shared_weighted_add_slot");
        e.shared_w_add_bf16 = try mod.function("fn_shared_weighted_add_to_bf16");
        e.shared_w_add_f32 = mod.function("fn_shared_weighted_add_f32") catch null;
        return e;
    }

    pub fn unload(e: *Fp8Experts) void {
        e.mod.unload();
    }

    /// One call of fp8/experts.py's _run on a plan of at most `items` items.
    pub fn run(e: *const Fp8Experts, s: Stream, epi: Epi, in: Rows, l: Layer, p: Plan, prompt: bool, out: u64, items: usize, skip: i32) !void {
        const gate = epi == .up;
        const kg = (if (gate) l.dims else l.width) / 32;
        const nb = (if (gate) l.width else l.dims) / cols;
        const n = if (gate) l.width else l.dims;
        const pi: usize = @intFromBool(prompt);
        const ei: usize = @backingInt(epi);
        // On high-SM GPUs (>=96 SMs, e.g. 188-SM TP4) at low M where 16 CTAs/expert starves SMs, use 4-CTA Cluster Split-K (64 CTAs/expert).
        // EP-sharded TP (skip <= 64 for EP64 / <= 128 for EP128) overestimates maxItems by ~2-4x, so raise thresholds to keep M=1..16 saturated.
        const ep_scale: usize = if (skip > 0 and skip <= 64) 4 else if (skip > 0 and skip <= 128) 2 else 1;
        // Low-M TP4 EP64 (M<=4, e.g. M=1 only 128 CTAs at sk4): use 8-CTA Cluster Split-K (256 CTAs = 100% of 188 SMs!).
        const use_sk8 = !prompt and gate and e.sms >= 96 and e.up_w1_sk8 != null and kg % 32 == 0 and items * nb <= e.sms * 2 and ep_scale >= 4;
        // Keep 4-CTA Cluster Split-K for CONC_1/CONC_2 (n=1..24 on EP64 188 SMs); switch CONC_4/CONC_8 (M>=28, already 688-928 CTAs) to zero-sync up_w1!
        const use_sk4 = !use_sk8 and !prompt and gate and e.sms >= 96 and e.up_w1_sk4 != null and kg % 16 == 0 and items * nb <= (e.sms * 5 * ep_scale) / 3;
        const use_w1 = !use_sk8 and !use_sk4 and !prompt and gate and items * nb <= e.sms * 8 * ep_scale;
        const grid: usize = if (use_sk8) @min(items * nb, @min(e.up_w1_sk8_res, e.sms)) else if (use_sk4) @min(items * nb, e.up_w1_sk4_res) else if (prompt) @min(items * (nb / @as(usize, if (gate) 2 else 4)), e.resident[pi][ei]) else if (use_w1) @min(items * nb, e.up_w1_res) else @min((items * nb + 3) / 4, e.resident[pi][ei]);
        if (grid < 1) return;
        var a: launch_.Args = .{};
        a.add(in.x);
        a.add(@as(i32, @intCast(in.stride)));
        a.add(@as(i32, @intCast(if (gate) in.slots else 0)));
        a.add(if (gate) l.up else l.down);
        a.add(if (gate) l.up_scale else l.down_scale);
        a.add(@as(i32, @intCast(kg)));
        a.add(@as(i32, @intCast(nb)));
        for ([_]u64{ p.items, p.counts, p.members, out }) |v| a.add(v);
        a.add(@as(i32, @intCast(n)));
        a.add(if (gate) l.limit else @as(f32, 0.0));
        a.add(skip);
        if (use_sk8) {
            return launch_.launch(e.up_w1_sk8.?, .{
                .grid = .{ .x = @intCast(grid), .y = 1, .z = 8 },
                .block = .{ .x = 32, .y = 1, .z = 1 },
                .cluster = .{ .x = 1, .y = 1, .z = 8 },
                .pdl = e.pdl,
            }, s, &a);
        }
        if (use_sk4) {
            return launch_.launch(e.up_w1_sk4.?, .{
                .grid = .{ .x = @intCast(grid), .y = 1, .z = 4 },
                .block = .{ .x = 32, .y = 1, .z = 1 },
                .cluster = .{ .x = 1, .y = 1, .z = 4 },
                .pdl = e.pdl,
            }, s, &a);
        }
        try launch_.launch(if (use_w1) e.up_w1 else e.fns[pi][ei], .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = if (use_w1) 32 else 128, .y = 1, .z = 1 }, .pdl = e.pdl }, s, &a);
    }

    pub fn sharedWeightedInit(e: *const Fp8Experts, s: Stream, shared_out: u64, wts: u64, moe_f32: u64, n: usize, dims: usize, slots: usize) !void {
        var a: launch_.Args = .{};
        for ([_]u64{ shared_out, wts, moe_f32 }) |v| a.add(v);
        a.add(@as(i32, @intCast(n)));
        a.add(@as(i32, @intCast(dims)));
        a.add(@as(i32, @intCast(slots)));
        try launch_.launch(e.shared_w_init, .{ .grid = .{ .x = @intCast(n), .y = @intCast((dims + 255) / 256), .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &a);
    }

    pub fn sharedWeightedAddSlot(e: *const Fp8Experts, s: Stream, y: u64, wts: u64, moe_f32: u64, n: usize, dims: usize, slots: usize) !void {
        var a: launch_.Args = .{};
        for ([_]u64{ y, wts, moe_f32 }) |v| a.add(v);
        a.add(@as(i32, @intCast(n)));
        a.add(@as(i32, @intCast(dims)));
        a.add(@as(i32, @intCast(slots)));
        try launch_.launch(e.shared_w_add_slot, .{ .grid = .{ .x = @intCast(n), .y = @intCast((dims + 255) / 256), .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &a);
    }

    pub fn sharedWeightedAddToBf16(e: *const Fp8Experts, s: Stream, moe_f32: u64, shared_out: u64, wts: u64, branch: u64, n: usize, dims: usize, slots: usize) !void {
        var a: launch_.Args = .{};
        for ([_]u64{ moe_f32, shared_out, wts, branch }) |v| a.add(v);
        a.add(@as(i32, @intCast(n)));
        a.add(@as(i32, @intCast(dims)));
        a.add(@as(i32, @intCast(slots)));
        try launch_.launch(e.shared_w_add_bf16, .{ .grid = .{ .x = @intCast(n), .y = @intCast((dims + 255) / 256), .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &a);
    }

    pub fn sharedWeightedAddF32(e: *const Fp8Experts, s: Stream, moe_f32: u64, shared_out: u64, wts: u64, n: usize, dims: usize, slots: usize) !void {
        var a: launch_.Args = .{};
        for ([_]u64{ moe_f32, shared_out, wts }) |v| a.add(v);
        a.add(@as(i32, @intCast(n)));
        a.add(@as(i32, @intCast(dims)));
        a.add(@as(i32, @intCast(slots)));
        try launch_.launch(e.shared_w_add_f32.?, .{ .grid = .{ .x = @intCast(n), .y = @intCast((dims + 255) / 256), .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &a);
    }

    pub fn runDownWeighted(e: *const Fp8Experts, s: Stream, x: u64, x_stride: usize, slots: usize, l: Layer, p: Plan, wts: u64, out: u64, items: usize, skip: i32) !void {
        const kg = l.width / 32;
        const nb = l.dims / cols;
        // Lock-free 4-way Split-K for low M (n=1..6 on EP64 188-SM TP4); switch M>=7 (already 1024-3712 CTAs) to 1x-atomic down_w_w1!
        const ep_scale: usize = if (skip > 0 and skip <= 64) 4 else if (skip > 0 and skip <= 128) 2 else 1;
        const use_sk4 = e.sms >= 96 and e.down_w_w1_sk4 != null and kg % 16 == 0 and items * nb <= e.sms * 5 * ep_scale;
        // TP2/TP4 maxItems assumes all pairs hit owned experts (~2-4.5x overestimate); allow w1 up to sms*24*ep_scale so CONC_4/8 stays saturated.
        const use_w1 = !use_sk4 and items * nb <= e.sms * 24 * ep_scale;
        const grid: usize = if (use_sk4) @min(items * nb, @min(e.down_w_w1_sk4_res, e.sms * 2)) else if (use_w1) @min(items * nb, e.down_w_w1_res) else @min((items * nb + 3) / 4, e.down_w_res);
        if (grid < 1) return;
        var a: launch_.Args = .{};
        a.add(x);
        a.add(@as(i32, @intCast(x_stride)));
        a.add(@as(i32, @intCast(slots)));
        a.add(l.down);
        a.add(l.down_scale);
        a.add(@as(i32, @intCast(kg)));
        a.add(@as(i32, @intCast(nb)));
        for ([_]u64{ p.items, p.counts, p.members, wts, out }) |v| a.add(v);
        a.add(@as(i32, @intCast(l.dims)));
        a.add(skip);
        if (use_sk4) {
            return launch_.launch(e.down_w_w1_sk4.?, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 4 }, .block = .{ .x = 32, .y = 1, .z = 1 }, .pdl = e.pdl }, s, &a);
        }
        try launch_.launch(if (use_w1) e.down_w_w1 else e.down_w, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = if (use_w1) 32 else 128, .y = 1, .z = 1 }, .pdl = e.pdl }, s, &a);
    }

    pub fn hasDecodeQ(e: *const Fp8Experts) bool {
        return e.decode_q;
    }

    pub fn hasDecodeQQ(e: *const Fp8Experts) bool {
        return e.decode_qq;
    }

    /// Pure W8A8 FP8 decode gate+up (1x128 E4M3 Xq -> QMMA.16832 -> per-32 E4M3 SwiGLU): <=128r (16 w/SM), intra-CTA SK=4/2 on TP4!
    pub fn runDecodeUpQQ(e: *const Fp8Experts, s: Stream, xq: u64, xs: u64, x_stride: usize, slots: usize, l: Layer, p: Plan, out_q: u64, out_s: u64, items: usize, skip: i32) !void {
        const kg = l.dims / 32;
        const nb = l.width / cols;
        const ep_scale: usize = if (skip > 0 and skip <= 64) 4 else if (skip > 0 and skip <= 128) 2 else 1;
        // On TP4 EP64 (sms>=96, ep_scale=4):
        // - M=1..4 (items*nb <= 576): cluster sk8_qq (scatters 2..8 active experts across 188 SMs)
        // - M=5..6 (items*nb <= 960): cluster sk4_qq (when w4_sk4 unavailable) or intra-CTA w4_sk4_qq (0 cluster/DSMEM)
        // - M=7..40 (items*nb <= 1408, incl. M=9 MTP-8 & M=36 CONC_4!): intra-CTA w4_sk4_qq (doubles CONC_4 7.4 -> 14.9 w/SM!)
        // - M=41..96 (items*nb <= 3008, incl. M=72 CONC_8!): intra-CTA w2_sk2_qq
        const use_sk8 = e.sms >= 96 and e.up_w1_sk8_qq != null and kg % 32 == 0 and items * nb <= e.sms * 3 and ep_scale >= 4;
        const use_w4_sk4 = !use_sk8 and e.sms >= 96 and e.up_w4_sk4_qq != null and kg % 16 == 0 and items * nb <= e.sms * 2 * ep_scale;
        const use_sk4 = !use_sk8 and !use_w4_sk4 and e.sms >= 96 and e.up_w1_sk4_qq != null and kg % 16 == 0 and items * nb <= (e.sms * 5 * ep_scale) / 3;
        const use_sk2 = !use_sk8 and !use_w4_sk4 and !use_sk4 and e.sms >= 96 and e.up_w2_sk2_qq != null and kg % 8 == 0 and items * nb <= e.sms * 4 * ep_scale;
        const use_w1 = !use_sk8 and !use_w4_sk4 and !use_sk4 and !use_sk2 and items * nb <= e.sms * 8 * ep_scale;
        const grid: usize = if (use_sk8) @min(items * nb, @min(e.up_w1_sk8_qq_res, e.sms)) else if (use_w4_sk4) @min(items * nb, e.up_w4_sk4_qq_res) else if (use_sk4) @min(items * nb, e.up_w1_sk4_qq_res) else if (use_sk2) @min(items * nb, e.up_w2_sk2_qq_res) else if (use_w1) @min(items * nb, e.up_w1_qq_res) else @min((items * nb + 3) / 4, e.up_qq_res);
        if (grid < 1) return;
        var a: launch_.Args = .{};
        a.add(xq);
        a.add(xs);
        a.add(@as(i32, @intCast(x_stride)));
        a.add(@as(i32, @intCast(slots)));
        a.add(l.up);
        a.add(l.up_scale);
        a.add(@as(i32, @intCast(kg)));
        a.add(@as(i32, @intCast(nb)));
        for ([_]u64{ p.items, p.counts, p.members, out_q, out_s }) |v| a.add(v);
        a.add(@as(i32, @intCast(l.width)));
        a.add(l.limit);
        a.add(skip);
        if (use_sk8) {
            return launch_.launch(e.up_w1_sk8_qq.?, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 8 }, .block = .{ .x = 32, .y = 1, .z = 1 }, .cluster = .{ .x = 1, .y = 1, .z = 8 }, .pdl = e.pdl }, s, &a);
        }
        if (use_w4_sk4) {
            return launch_.launch(e.up_w4_sk4_qq.?, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 }, .pdl = e.pdl }, s, &a);
        }
        if (use_sk4) {
            return launch_.launch(e.up_w1_sk4_qq.?, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 4 }, .block = .{ .x = 32, .y = 1, .z = 1 }, .cluster = .{ .x = 1, .y = 1, .z = 4 }, .pdl = e.pdl }, s, &a);
        }
        if (use_sk2) {
            return launch_.launch(e.up_w2_sk2_qq.?, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = 64, .y = 1, .z = 1 }, .pdl = e.pdl }, s, &a);
        }
        try launch_.launch(if (use_w1) e.up_w1_qq.? else e.up_qq.?, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = if (use_w1) 32 else 128, .y = 1, .z = 1 }, .pdl = e.pdl }, s, &a);
    }

    pub fn runDecodeUpQ(e: *const Fp8Experts, s: Stream, in: Rows, l: Layer, p: Plan, out_q: u64, out_s: u64, items: usize, skip: i32) !void {
        const kg = l.dims / 32;
        const nb = l.width / cols;
        const ep_scale: usize = if (skip > 0 and skip <= 64) 4 else if (skip > 0 and skip <= 128) 2 else 1;
        const use_sk8 = e.sms >= 96 and e.up_w1_sk8_q != null and kg % 32 == 0 and items * nb <= e.sms * 2 and ep_scale >= 4;
        const use_sk4 = !use_sk8 and e.sms >= 96 and e.up_w1_sk4_q != null and kg % 16 == 0 and items * nb <= (e.sms * 5 * ep_scale) / 3;
        const use_w1 = !use_sk8 and !use_sk4 and items * nb <= e.sms * 8 * ep_scale;
        const grid: usize = if (use_sk8) @min(items * nb, @min(e.up_w1_sk8_q_res, e.sms)) else if (use_sk4) @min(items * nb, e.up_w1_sk4_q_res) else if (use_w1) @min(items * nb, e.up_w1_q_res) else @min((items * nb + 3) / 4, e.up_q_res);
        if (grid < 1) return;
        var a: launch_.Args = .{};
        a.add(in.x);
        a.add(@as(i32, @intCast(in.stride)));
        a.add(@as(i32, @intCast(in.slots)));
        a.add(l.up);
        a.add(l.up_scale);
        a.add(@as(i32, @intCast(kg)));
        a.add(@as(i32, @intCast(nb)));
        for ([_]u64{ p.items, p.counts, p.members, out_q, out_s }) |v| a.add(v);
        a.add(@as(i32, @intCast(l.width)));
        a.add(l.limit);
        a.add(skip);
        if (use_sk8) {
            return launch_.launch(e.up_w1_sk8_q.?, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 8 }, .block = .{ .x = 32, .y = 1, .z = 1 }, .cluster = .{ .x = 1, .y = 1, .z = 8 }, .pdl = e.pdl }, s, &a);
        }
        if (use_sk4) {
            return launch_.launch(e.up_w1_sk4_q.?, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 4 }, .block = .{ .x = 32, .y = 1, .z = 1 }, .cluster = .{ .x = 1, .y = 1, .z = 4 }, .pdl = e.pdl }, s, &a);
        }
        try launch_.launch(if (use_w1) e.up_w1_q.? else e.up_q.?, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = if (use_w1) 32 else 128, .y = 1, .z = 1 }, .pdl = e.pdl }, s, &a);
    }

    pub fn runDecodeDownF32Q(e: *const Fp8Experts, s: Stream, xq: u64, xs: u64, x_stride: usize, l: Layer, p: Plan, out: u64, items: usize, skip: i32) !void {
        const kg = l.width / 32;
        const nb = l.dims / cols;
        const grid: usize = @min((items * nb + 3) / 4, e.down_f32_q_res);
        if (grid < 1) return;
        var a: launch_.Args = .{};
        a.add(xq);
        a.add(xs);
        a.add(@as(i32, @intCast(x_stride)));
        a.add(l.down);
        a.add(l.down_scale);
        a.add(@as(i32, @intCast(kg)));
        a.add(@as(i32, @intCast(nb)));
        for ([_]u64{ p.items, p.counts, p.members, out }) |v| a.add(v);
        a.add(@as(i32, @intCast(l.dims)));
        a.add(skip);
        try launch_.launch(e.down_f32_q.?, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 }, .pdl = e.pdl }, s, &a);
    }

    pub fn runDecodeDownWeightedQ(e: *const Fp8Experts, s: Stream, xq: u64, xs: u64, x_stride: usize, slots: usize, l: Layer, p: Plan, wts: u64, out: u64, items: usize, skip: i32) !void {
        const kg = l.width / 32;
        const nb = l.dims / cols;
        const ep_scale: usize = if (skip > 0 and skip <= 64) 4 else if (skip > 0 and skip <= 128) 2 else 1;
        const use_sk4 = e.sms >= 96 and e.down_w_w1_sk4_q != null and kg % 16 == 0 and items * nb <= e.sms * 5 * ep_scale;
        const use_sk2 = !use_sk4 and e.sms >= 96 and e.down_w_w1_sk2_q != null and kg % 8 == 0 and items * nb <= e.sms * 7 * ep_scale;
        const use_w1 = !use_sk4 and !use_sk2 and items * nb <= e.sms * 24 * ep_scale;
        const grid: usize = if (use_sk4) @min(items * nb, @min(e.down_w_w1_sk4_q_res, e.sms * 2)) else if (use_sk2) @min(items * nb, @min(e.down_w_w1_sk2_q_res, e.sms * 4)) else if (use_w1) @min(items * nb, e.down_w_w1_q_res) else @min((items * nb + 3) / 4, e.down_w_q_res);
        if (grid < 1) return;
        var a: launch_.Args = .{};
        a.add(xq);
        a.add(xs);
        a.add(@as(i32, @intCast(x_stride)));
        a.add(@as(i32, @intCast(slots)));
        a.add(l.down);
        a.add(l.down_scale);
        a.add(@as(i32, @intCast(kg)));
        a.add(@as(i32, @intCast(nb)));
        for ([_]u64{ p.items, p.counts, p.members, wts, out }) |v| a.add(v);
        a.add(@as(i32, @intCast(l.dims)));
        a.add(skip);
        if (use_sk4) {
            return launch_.launch(e.down_w_w1_sk4_q.?, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 4 }, .block = .{ .x = 32, .y = 1, .z = 1 }, .pdl = e.pdl }, s, &a);
        }
        if (use_sk2) {
            return launch_.launch(e.down_w_w1_sk2_q.?, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 2 }, .block = .{ .x = 32, .y = 1, .z = 1 }, .pdl = e.pdl }, s, &a);
        }
        try launch_.launch(if (use_w1) e.down_w_w1_q.? else e.down_w_q.?, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = if (use_w1) 32 else 128, .y = 1, .z = 1 }, .pdl = e.pdl }, s, &a);
    }

    pub fn quantK128(e: *const Fp8Experts, s: Stream, x: u64, x_stride: usize, xq: u64, xs: u64, rows: usize, k: usize) !void {
        const total = rows * (k / 128);
        if (total == 0) return;
        var a: launch_.Args = .{};
        a.add(x);
        a.add(@as(i32, @intCast(x_stride)));
        a.add(xq);
        a.add(xs);
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(k)));
        // On 48-SM GPUs (GB10), multi-wave prompt MoE kernels already saturate SMs and SMEM; PDL between
        // persistent p_up_q (24 KiB SMEM) and p_down_w_q (26 KiB SMEM) starves tail waves. Enable prompt PDL on >=96 SMs (TP4).
        try launch_.launch(e.quant_k128, .{ .grid = .{ .x = @intCast((total + 15) / 16), .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 }, .pdl = e.pdl and e.sms >= 96 }, s, &a);
    }

    pub fn hasPrompt128(e: *const Fp8Experts) bool {
        return e.p_up_q_128 != null and e.p_down_w_q_128 != null;
    }

    pub fn hasPrompt192(e: *const Fp8Experts) bool {
        return e.p_up_q_192 != null and e.p_down_w_q_192 != null;
    }

    /// Canonical prefill MoE tile size shared by side-stream routeEp and moe_native:
    /// - 192 on >=96-SM TP4 (188 SMs, 4x TFLOPS/tok): kills 76% 2nd-item weight tail at M=4352 (-43% CTAs & weight passes).
    /// - 128 on <96-SM GB10 (48 SMs, TC-bound): keeps 512t 16 w/SM + ldmatrix.x4 + unrolled K128 part-buffered up_q_128!
    pub fn promptTileFor(e: *const Fp8Experts, n: usize) usize {
        if (e.sms >= 96 and n >= 3072 and e.hasPrompt192()) return 192;
        if (n >= 2048 and e.hasPrompt128()) return 128;
        return promptTile(.fp8g);
    }

    pub fn runPromptUpQ192(e: *const Fp8Experts, s: Stream, xq: u64, xs: u64, x_stride: usize, slots: usize, l: Layer, p: Plan, out_q: u64, out_s: u64, items: usize, skip: i32) !void {
        const kg = l.dims / 32;
        const nb = l.width / cols;
        const grid: usize = @min(items * (nb / 2), e.p_up_q_192_res);
        if (grid < 1) return;
        var a: launch_.Args = .{};
        a.add(xq);
        a.add(xs);
        a.add(@as(i32, @intCast(x_stride)));
        a.add(@as(i32, @intCast(slots)));
        a.add(l.up);
        a.add(l.up_scale);
        a.add(@as(i32, @intCast(kg)));
        a.add(@as(i32, @intCast(nb)));
        for ([_]u64{ p.items, p.counts, p.members, out_q, out_s }) |v| a.add(v);
        a.add(@as(i32, @intCast(l.width)));
        a.add(l.limit);
        a.add(skip);
        try launch_.launch(e.p_up_q_192.?, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = 384, .y = 1, .z = 1 }, .shared = 75264, .pdl = e.pdl and e.sms >= 96 }, s, &a);
    }

    pub fn runPromptDownWeightedQ192(e: *const Fp8Experts, s: Stream, xq: u64, xs: u64, x_stride: usize, slots: usize, l: Layer, p: Plan, wts: u64, out: u64, items: usize, skip: i32) !void {
        const kg = l.width / 32;
        const nb = l.dims / cols;
        const grid: usize = @min(items * (nb / 4), e.p_down_w_q_192_res);
        if (grid < 1) return;
        var a: launch_.Args = .{};
        a.add(xq);
        a.add(xs);
        a.add(@as(i32, @intCast(x_stride)));
        a.add(@as(i32, @intCast(slots)));
        a.add(l.down);
        a.add(l.down_scale);
        a.add(@as(i32, @intCast(kg)));
        a.add(@as(i32, @intCast(nb)));
        for ([_]u64{ p.items, p.counts, p.members, wts, out }) |v| a.add(v);
        a.add(@as(i32, @intCast(l.dims)));
        a.add(skip);
        try launch_.launch(e.p_down_w_q_192.?, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = 512, .y = 1, .z = 1 }, .shared = 68352, .pdl = e.pdl and e.sms >= 96 }, s, &a);
    }

    pub fn runPromptUpQ128(e: *const Fp8Experts, s: Stream, xq: u64, xs: u64, x_stride: usize, slots: usize, l: Layer, p: Plan, out_q: u64, out_s: u64, items: usize, skip: i32) !void {
        const kg = l.dims / 32;
        const nb = l.width / cols;
        const grid: usize = @min(items * (nb / 2), e.p_up_q_128_res);
        if (grid < 1) return;
        var a: launch_.Args = .{};
        a.add(xq);
        a.add(xs);
        a.add(@as(i32, @intCast(x_stride)));
        a.add(@as(i32, @intCast(slots)));
        a.add(l.up);
        a.add(l.up_scale);
        a.add(@as(i32, @intCast(kg)));
        a.add(@as(i32, @intCast(nb)));
        for ([_]u64{ p.items, p.counts, p.members, out_q, out_s }) |v| a.add(v);
        a.add(@as(i32, @intCast(l.width)));
        a.add(l.limit);
        a.add(skip);
        try launch_.launch(e.p_up_q_128.?, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = 512, .y = 1, .z = 1 }, .shared = 58368, .pdl = e.pdl and e.sms >= 96 }, s, &a);
    }

    pub fn runPromptDownWeightedQ128(e: *const Fp8Experts, s: Stream, xq: u64, xs: u64, x_stride: usize, slots: usize, l: Layer, p: Plan, wts: u64, out: u64, items: usize, skip: i32) !void {
        const kg = l.width / 32;
        const nb = l.dims / cols;
        const grid: usize = @min(items * (nb / 4), e.p_down_w_q_128_res);
        if (grid < 1) return;
        var a: launch_.Args = .{};
        a.add(xq);
        a.add(xs);
        a.add(@as(i32, @intCast(x_stride)));
        a.add(@as(i32, @intCast(slots)));
        a.add(l.down);
        a.add(l.down_scale);
        a.add(@as(i32, @intCast(kg)));
        a.add(@as(i32, @intCast(nb)));
        for ([_]u64{ p.items, p.counts, p.members, wts, out }) |v| a.add(v);
        a.add(@as(i32, @intCast(l.dims)));
        a.add(skip);
        try launch_.launch(e.p_down_w_q_128.?, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = 512, .y = 1, .z = 1 }, .shared = 53760, .pdl = e.pdl and e.sms >= 96 }, s, &a);
    }

    pub fn runPromptUpQ(e: *const Fp8Experts, s: Stream, xq: u64, xs: u64, x_stride: usize, slots: usize, l: Layer, p: Plan, out_q: u64, out_s: u64, items: usize, skip: i32) !void {
        const kg = l.dims / 32;
        const nb = l.width / cols;
        const grid: usize = @min(items * (nb / 2), e.p_up_q_res);
        if (grid < 1) return;
        var a: launch_.Args = .{};
        a.add(xq);
        a.add(xs);
        a.add(@as(i32, @intCast(x_stride)));
        a.add(@as(i32, @intCast(slots)));
        a.add(l.up);
        a.add(l.up_scale);
        a.add(@as(i32, @intCast(kg)));
        a.add(@as(i32, @intCast(nb)));
        for ([_]u64{ p.items, p.counts, p.members, out_q, out_s }) |v| a.add(v);
        a.add(@as(i32, @intCast(l.width)));
        a.add(l.limit);
        a.add(skip);
        try launch_.launch(e.p_up_q, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 }, .pdl = e.pdl and e.sms >= 96 }, s, &a);
    }

    pub fn runPromptDownWeightedQ(e: *const Fp8Experts, s: Stream, xq: u64, xs: u64, x_stride: usize, slots: usize, l: Layer, p: Plan, wts: u64, out: u64, items: usize, skip: i32) !void {
        const kg = l.width / 32;
        const nb = l.dims / cols;
        const grid: usize = @min(items * (nb / 4), e.p_down_w_q_res);
        if (grid < 1) return;
        var a: launch_.Args = .{};
        a.add(xq);
        a.add(xs);
        a.add(@as(i32, @intCast(x_stride)));
        a.add(@as(i32, @intCast(slots)));
        a.add(l.down);
        a.add(l.down_scale);
        a.add(@as(i32, @intCast(kg)));
        a.add(@as(i32, @intCast(nb)));
        for ([_]u64{ p.items, p.counts, p.members, wts, out }) |v| a.add(v);
        a.add(@as(i32, @intCast(l.dims)));
        a.add(skip);
        try launch_.launch(e.p_down_w_q, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 }, .pdl = e.pdl and e.sms >= 96 }, s, &a);
    }

    pub fn runPromptDownWeighted(e: *const Fp8Experts, s: Stream, x: u64, x_stride: usize, slots: usize, l: Layer, p: Plan, wts: u64, out: u64, items: usize, skip: i32) !void {
        const kg = l.width / 32;
        const nb = l.dims / cols;
        const grid: usize = @min(items * (nb / 4), e.p_down_w_res);
        if (grid < 1) return;
        var a: launch_.Args = .{};
        a.add(x);
        a.add(@as(i32, @intCast(x_stride)));
        a.add(@as(i32, @intCast(slots)));
        a.add(l.down);
        a.add(l.down_scale);
        a.add(@as(i32, @intCast(kg)));
        a.add(@as(i32, @intCast(nb)));
        for ([_]u64{ p.items, p.counts, p.members, wts, out }) |v| a.add(v);
        a.add(@as(i32, @intCast(l.dims)));
        a.add(skip);
        try launch_.launch(e.p_down_w, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &a);
    }

    /// e4m3 [n, k] of one expert as int32 [n/32][k/32][32][2][4]: lane (gq, t)'s half h, tile j (fp8/experts.py pack).
    pub fn packOne(out: []u32, w: []const u8, n: usize, k: usize) void {
        std.debug.assert(n % block == 0 and k % block == 0 and out.len == n * k / 4 and w.len == n * k);
        const words = std.mem.bytesAsSlice(u32, @as([]align(1) const u8, w));
        var i: usize = 0;
        for (0..n / cols) |cb| for (0..k / 32) |g| for (0..8) |gq| for (0..4) |t| for (0..2) |h| for (0..4) |j| {
            const row = cb * cols + j * 8 + gq;
            out[i] = words[row * (k / 4) + g * 8 + h * 4 + t];
            i += 1;
        };
    }

    /// Gate and up interleaved per (column block, k32 group) as make() stacks them: [n/32][k/32][2][32][2][4].
    pub fn packGateUp(gpa: std.mem.Allocator, out: []u32, gate: []const u8, up: []const u8, n: usize, k: usize) !void {
        const half = n * k / 4;
        std.debug.assert(out.len == 2 * half);
        const g = try gpa.alloc(u32, half);
        defer gpa.free(g);
        const u = try gpa.alloc(u32, half);
        defer gpa.free(u);
        packOne(g, gate, n, k);
        packOne(u, up, n, k);
        const unit = 32 * 2 * 4; // a lane block of one k32 group
        for (0..half / unit) |b| {
            @memcpy(out[(2 * b) * unit ..][0..unit], g[b * unit ..][0..unit]);
            @memcpy(out[(2 * b + 1) * unit ..][0..unit], u[b * unit ..][0..unit]);
        }
    }
};

/// NVFP4 experts (nvfp4_experts.cu): decode rows 16 pairs at a time; prompt rows staged, 64 pairs a CTA.
pub const Nvfp4Experts = struct {
    mod: Module,
    fns: [7]Function, // by Epi, then relu^2 up, then experts_waves.zig's
    resident: [7]usize, // blocks the grid may hold: per SM times SMs
    prompt_fns: [3]Function, // relu^2 up, SwiGLU gate-up, bf16 sums down
    pair_fns: [2]Function, // paired prompt SwiGLU gate-up and bf16 down, 128 pairs an item
    fact_fns: [2]Function, // the decode form's sums on prompt tiles: SwiGLU gate-up, fp32 down
    warps: usize = 4,

    pub const cols = 32; // output columns a block
    pub const words = 144; // int32 a (32 columns, 32 inputs) block: 128 code words, then 16 of e4m3 scales

    pub const symbols = struct {
        pub const gate_up = "_ZN16tf_nvfp4_experts19nvfp4_expert_kernelILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
        pub const down_f32 = "_ZN16tf_nvfp4_experts19nvfp4_expert_kernelILi1ELi0ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
        pub const down_bf16 = "_ZN16tf_nvfp4_experts19nvfp4_expert_kernelILi1ELi3ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
        pub const up_relu2 = "_ZN16tf_nvfp4_experts19nvfp4_expert_kernelILi1ELi1ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
        pub const prompt = [3][:0]const u8{ "tf_nvfp4_prompt_relu2", "tf_nvfp4_prompt_swiglu", "tf_nvfp4_prompt_down" };
        pub const fact = [2][:0]const u8{ "tf_nvfp4_fact_swiglu", "tf_nvfp4_fact_down_f32" };
        pub const pair_prompt = [2][:0]const u8{ "tf_nvfp4_pair_prompt_swiglu", "tf_nvfp4_pair_prompt_down" };
    };

    /// The fact entries' warps a CTA (32-column blocks): SwiGLU gate-up, fp32 down; their parts, 2 and 1.
    pub const fact_wn = [2]usize{ 4, 8 };

    /// The prompt entries' warps (32-column blocks) a CTA: relu^2 up, SwiGLU gate-up, down (GB10's fastest tiles).
    pub const prompt_wn = [3]usize{ 8, 4, 8 };
    pub const pair_prompt_wn = [2]usize{ 4, 8 };

    pub fn promptSmem(parts: usize, wn: usize) u32 {
        return prompt_layout.promptSmem(parts, wn);
    }

    pub fn decodeWarps(value: ?[]const u8) !usize {
        const selected = @import("sys").environment.parse("TF_NVFP4_DECODE_WARPS", value) catch return error.BadExpertWarps;
        return if (selected) |index| @as(usize, if (index == 0) 1 else 4) else 4;
    }

    pub fn load(d: *const Driver, sms: usize) !Nvfp4Experts {
        const value = @import("sys").environment.rawText("TF_NVFP4_DECODE_WARPS");
        return loadWarps(d, sms, try decodeWarps(value));
    }

    /// Every warp owns independent tiles; changing CTA grouping preserves each tile's arithmetic.
    pub fn loadWarps(d: *const Driver, sms: usize, warps: usize) !Nvfp4Experts {
        if (warps != 1 and warps != 4) return error.BadExpertWarps;
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.nvfp4_experts);
        errdefer mod.unload();
        var e: Nvfp4Experts = .{ .mod = mod, .fns = undefined, .resident = undefined, .prompt_fns = undefined, .pair_fns = undefined, .fact_fns = undefined, .warps = warps };
        for ([_][:0]const u8{ symbols.gate_up, symbols.down_f32, symbols.down_bf16, symbols.up_relu2 } ++ @import("experts_waves.zig").symbols, 0..) |name, i| {
            var narrow: [256]u8 = undefined;
            const selected = if (warps == 1) blk: {
                const marker = std.mem.indexOf(u8, name, "ELi4E") orelse return error.MissingSymbol;
                @memcpy(narrow[0..name.len], name);
                narrow[marker + 3] = '1';
                narrow[name.len] = 0;
                break :blk narrow[0..name.len :0];
            } else name;
            e.fns[i] = try mod.function(selected);
            e.resident[i] = @max(1, try e.fns[i].occupancy(@intCast(warps * 32), 0)) * sms;
        }
        for (symbols.prompt, &e.prompt_fns, [3]usize{ 1, 2, 1 }, prompt_wn) |name, *f, parts, wn| {
            f.* = try mod.function(name);
            try f.allowDynamicShared(prompt_layout.promptSmem(parts, wn));
        }
        for (symbols.pair_prompt, &e.pair_fns, [2]usize{ 2, 1 }, pair_prompt_wn) |name, *f, parts, wn| {
            f.* = try mod.function(name);
            try f.allowDynamicShared(prompt_layout.pairPromptSmem(parts, wn));
        }
        for (symbols.fact, &e.fact_fns, [2]usize{ 2, 1 }, fact_wn) |name, *f, parts, wn| {
            f.* = try mod.function(name);
            try f.allowDynamicShared(prompt_layout.promptSmem(parts, wn));
        }
        return e;
    }

    pub fn unload(e: *Nvfp4Experts) void {
        e.mod.unload();
    }

    /// One call of nvfp4/experts.py's _run on a plan of at most `items` items.
    pub fn run(e: *const Nvfp4Experts, s: Stream, epi: Epi, in: Rows, l: Layer, p: Plan, out: u64, items: usize, skip: i32) !void {
        const gate = epi == .up;
        const kg = (if (gate) l.dims else l.width) / 32;
        const nb = (if (gate) l.width else l.dims) / cols;
        const ei: usize = if (gate and l.relu2) 3 else @backingInt(epi);
        const grid = @min((items * nb + e.warps - 1) / e.warps, e.resident[ei]);
        if (grid < 1) return;
        var a: launch_.Args = .{};
        a.add(in.x);
        a.add(@as(i32, @intCast(in.stride)));
        a.add(@as(i32, @intCast(if (gate) in.slots else 0)));
        a.add(if (gate) l.up else l.down);
        a.add(if (gate) l.up_scale else l.down_scale);
        a.add(@as(i32, @intCast(kg)));
        a.add(@as(i32, @intCast(nb)));
        for ([_]u64{ p.items, p.counts, p.members, out }) |v| a.add(v);
        a.add(@as(i32, @intCast(if (gate) l.width else l.dims)));
        a.add(if (gate) l.limit else @as(f32, 0.0));
        a.add(skip);
        try launch_.launch(e.fns[ei], .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = @intCast(e.warps * 32), .y = 1, .z = 1 } }, s, &a);
    }

    /// Prompt rows on a plan of at most `items` items of 64 pairs: up (relu^2 or SwiGLU by the layer), bf16 sums down.
    pub fn runPrompt(e: *const Nvfp4Experts, s: Stream, epi: Epi, in: Rows, l: Layer, p: Plan, out: u64, items: usize, skip: i32) !void {
        if (epi == .down_f32) return error.EpilogueNotBuilt;
        const gate = epi == .up;
        const parts: usize = if (gate and !l.relu2) 2 else 1;
        const nb = (if (gate) l.width else l.dims) / cols;
        if (items < 1) return;
        var a: launch_.Args = .{};
        a.add(in.x);
        a.add(@as(i32, @intCast(in.stride)));
        a.add(@as(i32, @intCast(if (gate) in.slots else 0)));
        a.add(if (gate) l.up else l.down);
        a.add(if (gate) l.up_scale else l.down_scale);
        a.add(@as(i32, @intCast((if (gate) l.dims else l.width) / 32)));
        a.add(@as(i32, @intCast(nb)));
        for ([_]u64{ p.items, p.counts, p.members, out }) |v| a.add(v);
        a.add(@as(i32, @intCast(if (gate) l.width else l.dims)));
        a.add(if (gate) l.limit else @as(f32, 0.0));
        a.add(skip);
        const fi: usize = if (!gate) 2 else if (l.relu2) 0 else 1;
        const cfg: launch_.Config = .{ .grid = .{ .x = @intCast(items * ((nb + prompt_wn[fi] - 1) / prompt_wn[fi])), .y = 1, .z = 1 }, .block = .{ .x = @intCast(prompt_wn[fi] * 32), .y = 1, .z = 1 }, .shared = prompt_layout.promptSmem(parts, prompt_wn[fi]) };
        try launch_.launch(e.prompt_fns[fi], cfg, s, &a);
    }

    /// The decode form's sums on the prompt tiles (experts_fact.zig).
    pub const runFact = @import("experts_fact.zig").runFact;

    /// Bytes of `count` experts' blocks for n outputs from k inputs: [E][n/32][k/32][parts][144] int32.
    pub fn bytes(count: usize, n: usize, k: usize, parts: usize) usize {
        return count * (n / cols) * (k / 32) * parts * words * 4;
    }

    /// Where input 16h + 4t + q of a lane's word sits: nibble 2h + q/2 + 4(q%2) (fp4pair's field order).
    pub fn slot(h: usize, q: usize) u5 {
        return @intCast(4 * (2 * h + q / 2 + 4 * (q % 2)));
    }

    /// One expert's words [n, k/2] (low nibble first) and e4m3 scales [n, k/16] as blocks [n/32][k/32][144] (_pack).
    pub fn packOne(out: []u32, codes: []const u8, scales: []const u8, n: usize, k: usize) void {
        packPart(out, 1, 0, codes, scales, n, k);
    }

    /// Gate and up interleaved as make() stacks them, [n/32][k/32][2][144], packed in place (a loader packs thousands).
    pub fn packGateUp(out: []u32, gate: [2][]const u8, up: [2][]const u8, n: usize, k: usize) void {
        packPart(out, 2, 0, gate[0], gate[1], n, k);
        packPart(out, 2, 1, up[0], up[1], n, k);
    }

    /// packOne into matrix `part` of `parts` stacked per (column block, k32 group).
    fn packPart(out: []u32, parts: usize, part: usize, codes: []const u8, scales: []const u8, n: usize, k: usize) void {
        const kg = k / 32;
        std.debug.assert(n % cols == 0 and k % 32 == 0 and out.len == n / cols * kg * parts * words and part < parts);
        std.debug.assert(codes.len == n * k / 2 and scales.len == n * k / 16);
        for (0..n / cols) |cb| for (0..kg) |g| {
            const block = out[((cb * kg + g) * parts + part) * words ..][0..words];
            for (0..8) |gq| for (0..4) |t| for (0..4) |j| {
                const row = cb * cols + j * 8 + gq;
                var w: u32 = 0;
                for (0..2) |h| for (0..4) |q| {
                    const input = g * 32 + h * 16 + t * 4 + q;
                    const byte = codes[row * (k / 2) + input / 2];
                    const nib: u32 = if (input & 1 == 0) byte & 0xF else byte >> 4;
                    w |= nib << slot(h, q);
                };
                block[(gq * 4 + t) * 4 + j] = w;
            };
            const sc = std.mem.sliceAsBytes(block[128..]);
            for (0..4) |t| for (0..2) |h| for (0..4) |j| for (0..2) |c| {
                const row = cb * cols + j * 8 + t * 2 + c;
                sc[((t * 2 + h) * 4 + j) * 2 + c] = scales[row * (k / 16) + g * 2 + h];
            };
        };
    }
};

test "a packed nvfp4 block puts each nibble and scale where nvfp4/experts.py's _pack does" {
    const gpa = std.testing.allocator;
    const n = 64;
    const k = 64;
    const codes = try gpa.alloc(u8, n * k / 2);
    defer gpa.free(codes);
    for (codes, 0..) |*c, i| c.* = @truncate(i * 29 + 3);
    var scales: [n * k / 16]u8 = undefined;
    for (&scales, 0..) |*c, i| c.* = @truncate(i * 7 + 1);
    var out: [n / 32 * (k / 32) * Nvfp4Experts.words]u32 = undefined;
    Nvfp4Experts.packOne(&out, codes, &scales, n, k);
    const words = Nvfp4Experts.words;
    // block (cb 1, g 1), lane gq 3, t 2, tile j 1: row 32 + 8 + 3 = 43; input 32 + 16 + 8 + 3 (h 1, q 3) -> slot 7
    const w = out[(1 * 2 + 1) * words + (3 * 4 + 2) * 4 + 1];
    try std.testing.expectEqual(@as(u32, codes[43 * 32 + 59 / 2] >> 4), (w >> Nvfp4Experts.slot(1, 3)) & 0xF);
    // its scale byte (t 2, h 1, j 1, c 0): row 32 + 8 + 4 = 44, k16 group 3
    const sc = std.mem.sliceAsBytes(out[(1 * 2 + 1) * words + 128 ..][0..16]);
    try std.testing.expectEqual(scales[44 * 4 + 3], sc[((2 * 2 + 1) * 4 + 1) * 2]);
}

test "packGateUp stacks packOne's gate and up blocks per (column block, k32 group)" {
    const n = 64;
    const k = 64;
    const words = Nvfp4Experts.words;
    var codes: [2][n * k / 2]u8 = undefined;
    var scales: [2][n * k / 16]u8 = undefined;
    for (0..2) |m| {
        for (&codes[m], 0..) |*c, i| c.* = @truncate(i * 29 + 3 + m * 101);
        for (&scales[m], 0..) |*c, i| c.* = @truncate(i * 7 + 1 + m * 13);
    }
    var one: [2][n / 32 * (k / 32) * words]u32 = undefined;
    for (0..2) |m| Nvfp4Experts.packOne(&one[m], &codes[m], &scales[m], n, k);
    var both: [2 * one[0].len]u32 = undefined;
    Nvfp4Experts.packGateUp(&both, .{ &codes[0], &scales[0] }, .{ &codes[1], &scales[1] }, n, k);
    for (0..one[0].len / words) |b| for (0..2) |m| {
        try std.testing.expectEqualSlices(u32, one[m][b * words ..][0..words], both[(2 * b + m) * words ..][0..words]);
    };
}

test "nvfp4 rows of either kind are refused when the format is not loaded" {
    const g: Grouped = .{};
    const l: Layer = .{ .format = .nvfp4, .up = 0, .down = 0, .width = 64, .dims = 64, .experts = 2, .relu2 = true };
    const s: Stream = undefined; // never reached: the refusal comes first
    const p: Plan = .{ .members = 0, .items = 0, .counts = 0, .rank = 0, .hist = 0 };
    try std.testing.expectError(error.FormatNotLoaded, g.prompt(s, .up, .{ .x = 0, .stride = 64 }, l, p, 0, 1, 1, 64, -1));
    try std.testing.expectError(error.FormatNotLoaded, g.decode(s, .down_bf16, .{ .x = 0, .stride = 64 }, l, p, 0, 1, 1, 16, -1));
    try std.testing.expectEqual(@as(usize, 2 * 2 * 3 * 144 * 4), Nvfp4Experts.bytes(2, 64, 96, 1));
}

test "a packed fp8 expert puts each word where fp8/experts.py's pack does" {
    const gpa = std.testing.allocator;
    const n = 128;
    const k = 128;
    const w = try gpa.alloc(u8, n * k);
    defer gpa.free(w);
    for (w, 0..) |*b, i| b.* = @truncate(i * 31 + 7);
    const out = try gpa.alloc(u32, n * k / 4);
    defer gpa.free(out);
    Fp8Experts.packOne(out, w, n, k);
    // (cb 1, g 2, gq 5, t 3, h 1, j 2): row 32 + 16 + 5 = 53, word 2 * 8 + 4 + 3 = 23
    const idx = (((((1 * 4 + 2) * 8 + 5) * 4 + 3) * 2 + 1) * 4) + 2;
    const words = std.mem.bytesAsSlice(u32, @as([]align(1) const u8, w));
    try std.testing.expectEqual(words[53 * (k / 4) + 23], out[idx]);
}

test {
    _ = @import("experts_host_test.zig"); // Grouped's refusals before any launch
}

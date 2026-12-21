//! Looped Qwen4-35B-A3B (`sliderforthewin/Looped-Qwen4-35B-A3B`) sidecar loader, slot mapping, and kernel launchers.
//! Supports Open-Channel v4 pure-recurrence adapters (`HCWorkspaceEntry` + 4 `HCCrossPassMixer`s + `LoopCD-Hidden`)
//! with zero base-weight duplication and full per-pass KV/QSA/GDN state isolation.

const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const wt = @import("cuda_prompt_wt.zig");

pub const core_start: usize = 12;
pub const core_end: usize = 28;
pub const core_layers: usize = core_end - core_start; // 16
pub const core_linear_n: usize = 12;
pub const core_attn_n: usize = 4;
pub const max_passes: usize = 3;
pub const max_linear_slots: usize = wt.linear_n + (max_passes - 1) * core_linear_n; // 54
pub const max_attn_slots: usize = wt.attn_n + (max_passes - 1) * core_attn_n; // 18
pub const mixer_count: usize = 4;
pub const mixer_layers = [mixer_count]usize{ 15, 19, 23, 27 };
pub const tile_rows: usize = 256;
pub const max_rank: usize = 128;

/// Active recurrent passes `T` (1 = stock, 2 = T=2, 3 = T=3). Set once at engine startup before any state allocation.
pub var active_passes: usize = 1;

pub fn enabled() bool {
    return active_passes > 1;
}

/// Total attention KV/QSA slots per sequence (pass 0's 10 + (T-1) * 4 extra core QSA slots).
pub fn attnSlots() usize {
    return wt.attn_n + (active_passes - 1) * core_attn_n;
}

/// Total GDN linear-attention slots per sequence (pass 0's 30 + (T-1) * 12 extra core GDN slots).
pub fn linearSlots() usize {
    return wt.linear_n + (active_passes - 1) * core_linear_n;
}

/// GDN slot index for physical `layer` on recurrent pass `pass` (`0..active_passes-1`).
pub fn gdnSlot(pass: usize, layer: usize) usize {
    const base = wt.linearIndex(layer);
    if (pass == 0) return base;
    return wt.linear_n + (pass - 1) * core_linear_n + (base - wt.linearIndex(core_start));
}

/// QSA slot index for physical `layer` on recurrent pass `pass` (`0..active_passes-1`).
pub fn attnSlot(pass: usize, layer: usize) usize {
    const base = wt.attnIndex(layer);
    if (pass == 0) return base;
    return wt.attn_n + (pass - 1) * core_attn_n + (base - wt.attnIndex(core_start));
}

/// If physical `layer` has an `HCCrossPassMixer` on extra passes (`15, 19, 23, 27`), returns its index `0..3`.
pub fn mixerSlot(layer: usize) ?usize {
    inline for (mixer_layers, 0..) |ml, idx| {
        if (layer == ml) return idx;
    }
    return null;
}

/// Physical layer index for a GDN slot `li` (`0..linearSlots()-1`).
pub fn gdnPhysicalLayer(li: usize) usize {
    if (li < wt.linear_n) {
        var c: usize = 0;
        for (0..wt.layers_n) |l| {
            if (!wt.linearLayer(l)) continue;
            if (c == li) return l;
            c += 1;
        }
        unreachable;
    }
    const off = (li - wt.linear_n) % core_linear_n;
    var c: usize = 0;
    for (core_start..core_end) |l| {
        if (!wt.linearLayer(l)) continue;
        if (c == off) return l;
        c += 1;
    }
    unreachable;
}

/// Device scratch sizes (fixed regardless of sequence length, tiled at `tile_rows = 256`).
pub const cat_bytes: usize = tile_rows * (2 * wt.wide) * @sizeOf(f32); // 16 MiB
pub const z_bytes: usize = tile_rows * max_rank * @sizeOf(f32); // 128 KiB
pub const rms_bytes: usize = tile_rows * wt.streams * 2 * @sizeOf(f32); // 8 KiB ([a_rms, s_hat_scale] per stream)

pub const MixerShared = struct {
    norm_w: cuda.DeviceBuffer, // F32 [4, 2048] (zero-centered: 1 + w)
    mix_a_t: cuda.DeviceBuffer, // BF16 [8192, rank]
    mix_b_t: cuda.DeviceBuffer, // BF16 [rank, 8192]

    fn deinit(self: *MixerShared) void {
        self.norm_w.free();
        self.mix_a_t.free();
        self.mix_b_t.free();
    }
};

pub const MixerPass = struct {
    gamma_eff: cuda.DeviceBuffer, // F32 [4, 2048]
    one_plus_dk: cuda.DeviceBuffer, // F32 [4, 2048]

    fn deinit(self: *MixerPass) void {
        self.gamma_eff.free();
        self.one_plus_dk.free();
    }
};

pub const PassWeights = struct {
    gs_eff: cuda.DeviceBuffer, // F32 [4, 2048]
    gm_eff: cuda.DeviceBuffer, // F32 [4, 2048]
    mixers: [mixer_count]MixerPass,

    fn deinit(self: *PassWeights) void {
        self.gs_eff.free();
        self.gm_eff.free();
        for (&self.mixers) |*m| m.deinit();
    }
};

pub const Kernels = struct {
    entry_norm: cuda.Function,
    mixer_norm: cuda.Function,
    proj_a: cuda.Function,
    entry_out: cuda.Function,
    mixer_out: cuda.Function,
    cd_hidden: cuda.Function,

    pub fn load(mod: *const cuda.Module) !Kernels {
        return .{
            .entry_norm = try mod.function("fn_loop_entry_norm"),
            .mixer_norm = try mod.function("fn_loop_mixer_norm"),
            .proj_a = try mod.function("fn_loop_proj_a"),
            .entry_out = try mod.function("fn_loop_entry_out"),
            .mixer_out = try mod.function("fn_loop_mixer_out"),
            .cd_hidden = try mod.function("fn_loop_cd_hidden"),
        };
    }
};

pub const Adapter = struct {
    num_passes: usize,
    rank: usize,
    s_hat_rms_match: bool,
    delta_rms_match: bool,
    cd_omega: f32,
    cd_ref_first: bool,
    cd_rms_match: bool,
    cd_per_stream: bool,
    cd_outlier_thresh: f32,
    norm_s_w: cuda.DeviceBuffer, // F32 [4, 2048]
    norm_a_w: cuda.DeviceBuffer, // F32 [4, 2048]
    entry_a_t: cuda.DeviceBuffer, // BF16 [16384, rank]
    entry_b_t: cuda.DeviceBuffer, // BF16 [rank, 8192]
    mixers: [mixer_count]MixerShared,
    passes: [max_passes - 1]PassWeights,
    loaded_passes: usize,

    pub fn deinit(self: *Adapter) void {
        self.norm_s_w.free();
        self.norm_a_w.free();
        self.entry_a_t.free();
        self.entry_b_t.free();
        for (&self.mixers) |*m| m.deinit();
        for (self.passes[0..self.loaded_passes]) |*p| p.deinit();
    }

    fn uploadTensor(
        driver: *const cuda.Driver,
        stream: cuda.Stream,
        f: *const core.safetensors.File,
        name: []const u8,
        expect_dtype: core.safetensors.DType,
        expect_shape: []const u64,
    ) !cuda.DeviceBuffer {
        const t = f.get(name) orelse {
            std.log.err("flashnext loop: missing tensor '{s}'", .{name});
            return error.MissingLoopTensor;
        };
        if (t.dtype != expect_dtype) {
            std.log.err("flashnext loop: tensor '{s}' dtype {s} != expected {s}", .{ name, @tagName(t.dtype), @tagName(expect_dtype) });
            return error.BadLoopTensorShape;
        }
        if (t.rank != expect_shape.len) {
            std.log.err("flashnext loop: tensor '{s}' rank {d} != expected {d}", .{ name, t.rank, expect_shape.len });
            return error.BadLoopTensorShape;
        }
        for (expect_shape, 0..) |d, i| {
            if (t.dim(i) != d) {
                std.log.err("flashnext loop: tensor '{s}' dim[{d}]={d} != expected {d}", .{ name, i, t.dim(i), d });
                return error.BadLoopTensorShape;
            }
        }
        var buf = try cuda.DeviceBuffer.alloc(driver, t.bytes.len);
        errdefer buf.free();
        try buf.uploadAsync(0, t.bytes, stream.handle);
        return buf;
    }

    fn jsonInt(obj: std.json.ObjectMap, key: []const u8, default: i64) !i64 {
        const v = obj.get(key) orelse return default;
        return switch (v) {
            .integer => v.integer,
            else => error.BadLoopMetadata,
        };
    }

    fn jsonBool(obj: std.json.ObjectMap, key: []const u8, default: bool) !bool {
        const v = obj.get(key) orelse return default;
        return switch (v) {
            .bool => v.bool,
            else => error.BadLoopMetadata,
        };
    }

    fn jsonFloat(obj: std.json.ObjectMap, key: []const u8, default: f64) !f64 {
        const v = obj.get(key) orelse return default;
        return switch (v) {
            .float => v.float,
            .integer => @floatFromInt(v.integer),
            else => error.BadLoopMetadata,
        };
    }

    fn jsonStr(obj: std.json.ObjectMap, key: []const u8, default: []const u8) ![]const u8 {
        const v = obj.get(key) orelse return default;
        return switch (v) {
            .string => v.string,
            else => error.BadLoopMetadata,
        };
    }

    /// Reads `TF_FLASHNEXT_LOOP_DIR`, `TF_FLASHNEXT_LOOP_PASSES`, and `TF_FLASHNEXT_LOOP_CD_OMEGA`.
    /// Returns null when looping is disabled (`TF_FLASHNEXT_LOOP_DIR` unset or `TF_FLASHNEXT_LOOP_PASSES=1`).
    pub fn loadFromEnv(gpa: std.mem.Allocator, io: std.Io, driver: *const cuda.Driver, stream: cuda.Stream) !?Adapter {
        const env = @import("sys").environment;
        const dir_opt = try env.path("TF_FLASHNEXT_LOOP_DIR", env.rawText("TF_FLASHNEXT_LOOP_DIR"));
        const req_passes_opt = try env.read(?usize, "TF_FLASHNEXT_LOOP_PASSES", null);
        if (dir_opt == null or dir_opt.?.len == 0) {
            if (req_passes_opt) |rp| if (rp > 1) {
                std.log.err("flashnext loop: TF_FLASHNEXT_LOOP_PASSES={d} requires TF_FLASHNEXT_LOOP_DIR", .{rp});
                return error.MissingLoopDir;
            };
            return null;
        }
        const dir = dir_opt.?;
        if (req_passes_opt) |rp| if (rp == 1) return null;

        const cd_omega_opt = try env.read(?f64, "TF_FLASHNEXT_LOOP_CD_OMEGA", null);

        const json_path = try std.fs.path.join(gpa, &.{ dir, "loop_adapter_mlx.json" });
        defer gpa.free(json_path);
        const st_path = try std.fs.path.join(gpa, &.{ dir, "loop_adapter_mlx.safetensors" });
        defer gpa.free(st_path);

        const json_text = try std.Io.Dir.cwd().readFileAlloc(io, json_path, gpa, .limited(1 << 20));
        defer gpa.free(json_text);
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, json_text, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.BadLoopMetadata;
        const root = parsed.value.object;

        const cs = try jsonInt(root, "core_start", core_start);
        const ce = try jsonInt(root, "core_end", core_end);
        const hc = try jsonInt(root, "hc_count", wt.streams);
        const hs = try jsonInt(root, "hidden_size", wt.dims);
        if (cs != core_start or ce != core_end or hc != wt.streams or hs != wt.dims) {
            std.log.err("flashnext loop: unsupported geometry core={d}..{d} hc={d} hidden={d}", .{ cs, ce, hc, hs });
            return error.BadLoopMetadata;
        }

        const json_passes_i = try jsonInt(root, "num_passes", 3);
        if (json_passes_i < 2 or json_passes_i > max_passes) return error.UnsupportedLoopPasses;
        const json_passes: usize = @intCast(json_passes_i);
        const num_passes = req_passes_opt orelse json_passes;
        if (num_passes != json_passes) {
            std.log.err("flashnext loop: pre-folded bundle {s} has num_passes={d}, cannot run T={d} (use default_t{d})", .{ dir, json_passes, num_passes, num_passes });
            return error.UnsupportedLoopPasses;
        }

        const s_hat_str = try jsonStr(root, "s_hat_mode", "rms_match");
        const s_hat_rms_match = if (std.mem.eql(u8, s_hat_str, "rms_match"))
            true
        else if (std.mem.eql(u8, s_hat_str, "mul_ref_rms"))
            false
        else {
            std.log.err("flashnext loop: unsupported s_hat_mode '{s}'", .{s_hat_str});
            return error.BadLoopMetadata;
        };

        const delta_rms_match = try jsonBool(root, "delta_rms_match", true);
        const json_omega = try jsonFloat(root, "loop_cd_omega", 0.0);
        const cd_omega_f64 = cd_omega_opt orelse json_omega;
        const cd_omega: f32 = @floatCast(cd_omega_f64);
        if (!std.math.isFinite(cd_omega)) return error.BadLoopMetadata;

        const cd_ref_str = try jsonStr(root, "loop_cd_ref", "first");
        const cd_ref_first = if (std.mem.eql(u8, cd_ref_str, "first"))
            true
        else if (std.mem.eql(u8, cd_ref_str, "penult"))
            false
        else {
            std.log.err("flashnext loop: unsupported loop_cd_ref '{s}'", .{cd_ref_str});
            return error.BadLoopMetadata;
        };

        const cd_rms_mode_str = try jsonStr(root, "loop_cd_rms_mode", "per_stream");
        const cd_per_stream = if (std.mem.eql(u8, cd_rms_mode_str, "per_stream"))
            true
        else if (std.mem.eql(u8, cd_rms_mode_str, "global"))
            false
        else {
            std.log.err("flashnext loop: unsupported loop_cd_rms_mode '{s}'", .{cd_rms_mode_str});
            return error.BadLoopMetadata;
        };

        const cd_rms_match = try jsonBool(root, "loop_cd_rms_match", true);
        const cd_outlier_thresh: f32 = if (cd_per_stream) 0.0 else 8.0;

        var f = try core.safetensors.File.open(gpa, io, st_path);
        defer f.close(io);

        const entry_a = f.get("workspace_entry.entry_a_t") orelse return error.MissingLoopTensor;
        if (entry_a.dtype != .bf16 or entry_a.rank != 2 or entry_a.dim(0) != 2 * wt.wide) {
            std.log.err("flashnext loop: bad workspace_entry.entry_a_t shape/dtype", .{});
            return error.BadLoopTensorShape;
        }
        const rank: usize = @intCast(entry_a.dim(1));
        if (rank == 0 or rank > max_rank) {
            std.log.err("flashnext loop: unsupported rank {d} (max {d})", .{ rank, max_rank });
            return error.BadLoopTensorShape;
        }

        const shape_hc = [_]u64{ wt.streams, wt.dims };
        const shape_ea = [_]u64{ 2 * wt.wide, rank };
        const shape_eb = [_]u64{ rank, wt.wide };
        const shape_ma = [_]u64{ wt.wide, rank };

        var norm_s_w = try uploadTensor(driver, stream, &f, "workspace_entry.norm_s.weight", .f32, &shape_hc);
        errdefer norm_s_w.free();
        var norm_a_w = try uploadTensor(driver, stream, &f, "workspace_entry.norm_a.weight", .f32, &shape_hc);
        errdefer norm_a_w.free();
        var entry_a_t = try uploadTensor(driver, stream, &f, "workspace_entry.entry_a_t", .bf16, &shape_ea);
        errdefer entry_a_t.free();
        var entry_b_t = try uploadTensor(driver, stream, &f, "workspace_entry.entry_b_t", .bf16, &shape_eb);
        errdefer entry_b_t.free();

        var mixers: [mixer_count]MixerShared = undefined;
        var made_mixers: usize = 0;
        errdefer for (mixers[0..made_mixers]) |*m| m.deinit();
        var key_buf: [128]u8 = undefined;
        for (mixer_layers, 0..) |lid, mi| {
            const k_nw = try std.fmt.bufPrint(&key_buf, "mixer.{d}.norm.weight", .{lid});
            var nw = try uploadTensor(driver, stream, &f, k_nw, .f32, &shape_hc);
            errdefer nw.free();
            const k_a = try std.fmt.bufPrint(&key_buf, "mixer.{d}.mix_a_t", .{lid});
            var ma = try uploadTensor(driver, stream, &f, k_a, .bf16, &shape_ma);
            errdefer ma.free();
            const k_b = try std.fmt.bufPrint(&key_buf, "mixer.{d}.mix_b_t", .{lid});
            var mb = try uploadTensor(driver, stream, &f, k_b, .bf16, &shape_eb);
            errdefer mb.free();
            mixers[mi] = .{ .norm_w = nw, .mix_a_t = ma, .mix_b_t = mb };
            made_mixers += 1;
        }

        const extra_passes = num_passes - 1;
        var passes: [max_passes - 1]PassWeights = undefined;
        var made_passes: usize = 0;
        errdefer for (passes[0..made_passes]) |*p| p.deinit();

        const gm_suffix = if (delta_rms_match) "gm_tanh" else "gm";
        const g_suffix = if (delta_rms_match) "gamma_tanh" else "gamma";
        const dk_suffix = if (delta_rms_match) "one_plus_dkappa_tanh" else "one_plus_dkappa";

        for (0..extra_passes) |pi| {
            const p = pi + 1;
            const k_gs = try std.fmt.bufPrint(&key_buf, "pass.{d}.workspace_entry.gs_tanh", .{p});
            var gs_eff = try uploadTensor(driver, stream, &f, k_gs, .f32, &shape_hc);
            errdefer gs_eff.free();
            const k_gm = try std.fmt.bufPrint(&key_buf, "pass.{d}.workspace_entry.{s}", .{ p, gm_suffix });
            var gm_eff = try uploadTensor(driver, stream, &f, k_gm, .f32, &shape_hc);
            errdefer gm_eff.free();

            var pmix: [mixer_count]MixerPass = undefined;
            var made_pm: usize = 0;
            errdefer for (pmix[0..made_pm]) |*m| m.deinit();
            for (mixer_layers, 0..) |lid, mi| {
                const k_g = try std.fmt.bufPrint(&key_buf, "pass.{d}.mixer.{d}.{s}", .{ p, lid, g_suffix });
                var g_eff = try uploadTensor(driver, stream, &f, k_g, .f32, &shape_hc);
                errdefer g_eff.free();
                const k_dk = try std.fmt.bufPrint(&key_buf, "pass.{d}.mixer.{d}.{s}", .{ p, lid, dk_suffix });
                var dk_eff = try uploadTensor(driver, stream, &f, k_dk, .f32, &shape_hc);
                errdefer dk_eff.free();
                pmix[mi] = .{ .gamma_eff = g_eff, .one_plus_dk = dk_eff };
                made_pm += 1;
            }
            passes[pi] = .{ .gs_eff = gs_eff, .gm_eff = gm_eff, .mixers = pmix };
            made_passes += 1;
        }

        try stream.synchronize();
        std.log.info(
            "flashnext: loaded looped adapter from {s} (T={d}, core=L{d}..{d}, rank={d}, s_hat={s}, delta_rms_match={}, cd_omega={d:.3}, cd_mode={s}, attn_slots={d}, linear_slots={d})",
            .{ dir, num_passes, core_start, core_end - 1, rank, s_hat_str, delta_rms_match, cd_omega, cd_rms_mode_str, wt.attn_n + extra_passes * core_attn_n, wt.linear_n + extra_passes * core_linear_n },
        );

        return .{
            .num_passes = num_passes,
            .rank = rank,
            .s_hat_rms_match = s_hat_rms_match,
            .delta_rms_match = delta_rms_match,
            .cd_omega = cd_omega,
            .cd_ref_first = cd_ref_first,
            .cd_rms_match = cd_rms_match,
            .cd_per_stream = cd_per_stream,
            .cd_outlier_thresh = cd_outlier_thresh,
            .norm_s_w = norm_s_w,
            .norm_a_w = norm_a_w,
            .entry_a_t = entry_a_t,
            .entry_b_t = entry_b_t,
            .mixers = mixers,
            .passes = passes,
            .loaded_passes = extra_passes,
        };
    }

    fn cint(v: usize) c_int {
        return @intCast(v);
    }

    fn kSplits(rows: usize, k_dim: usize) u32 {
        if (rows <= 4) return if (k_dim >= 16384) 32 else 16;
        if (rows <= 16) return 8;
        if (rows <= 64) return 4;
        return 2;
    }

    /// Runs `HCWorkspaceEntry(anchor, s_prev) -> out` in tiles of `tile_rows` rows.
    pub fn runEntry(
        self: *const Adapter,
        k: *const Kernels,
        stream: cuda.Stream,
        cat_buf: u64,
        z_buf: u64,
        rms_buf: u64,
        anchor: u64,
        s_prev: u64,
        out: u64,
        pass_idx: usize,
        rows: usize,
    ) !void {
        const pw = &self.passes[pass_idx - 1];
        const drm: c_int = @intFromBool(self.delta_rms_match);
        const shm: c_int = @intFromBool(self.s_hat_rms_match);
        var r0: usize = 0;
        while (r0 < rows) {
            const nr = @min(tile_rows, rows - r0);
            const off_h = r0 * wt.wide * 2;
            const splits = kSplits(nr, 2 * wt.wide);

            var a1: cuda.Args = .{};
            a1.add(anchor + off_h);
            a1.add(s_prev + off_h);
            a1.add(self.norm_s_w.ptr);
            a1.add(self.norm_a_w.ptr);
            a1.add(cat_buf);
            a1.add(rms_buf);
            a1.add(z_buf);
            a1.add(cint(nr));
            a1.add(cint(self.rank));
            a1.add(shm);
            try cuda.launch.launch(k.entry_norm, .{ .grid = .{ .x = @intCast(nr), .y = wt.streams }, .block = .{ .x = 256 } }, stream, &a1);

            var a2: cuda.Args = .{};
            a2.add(cat_buf);
            a2.add(self.entry_a_t.ptr);
            a2.add(z_buf);
            a2.add(cint(nr));
            a2.add(cint(2 * wt.wide));
            a2.add(cint(self.rank));
            a2.add(@as(c_int, @intCast(splits)));
            try cuda.launch.launch(k.proj_a, .{ .grid = .{ .x = @intCast(nr), .y = splits }, .block = .{ .x = 128 } }, stream, &a2);

            var a3: cuda.Args = .{};
            a3.add(anchor + off_h);
            a3.add(cat_buf);
            a3.add(rms_buf);
            a3.add(z_buf);
            a3.add(self.entry_b_t.ptr);
            a3.add(pw.gs_eff.ptr);
            a3.add(pw.gm_eff.ptr);
            a3.add(out + off_h);
            a3.add(cint(nr));
            a3.add(cint(self.rank));
            a3.add(drm);
            try cuda.launch.launch(k.entry_out, .{ .grid = .{ .x = @intCast(nr), .y = wt.streams }, .block = .{ .x = 256 } }, stream, &a3);

            r0 += nr;
        }
    }

    /// Runs `HCCrossPassMixer(x_inout, m_prev) -> x_inout` in tiles of `tile_rows` rows.
    pub fn runMixer(
        self: *const Adapter,
        k: *const Kernels,
        stream: cuda.Stream,
        cat_buf: u64,
        z_buf: u64,
        rms_buf: u64,
        x_inout: u64,
        m_prev: u64,
        pass_idx: usize,
        mixer_idx: usize,
        rows: usize,
    ) !void {
        const ms = &self.mixers[mixer_idx];
        const mp = &self.passes[pass_idx - 1].mixers[mixer_idx];
        const drm: c_int = @intFromBool(self.delta_rms_match);
        var r0: usize = 0;
        while (r0 < rows) {
            const nr = @min(tile_rows, rows - r0);
            const off_h = r0 * wt.wide * 2;
            const splits = kSplits(nr, wt.wide);

            var a1: cuda.Args = .{};
            a1.add(x_inout + off_h);
            a1.add(m_prev + off_h);
            a1.add(ms.norm_w.ptr);
            a1.add(cat_buf);
            a1.add(rms_buf);
            a1.add(z_buf);
            a1.add(cint(nr));
            a1.add(cint(self.rank));
            try cuda.launch.launch(k.mixer_norm, .{ .grid = .{ .x = @intCast(nr), .y = wt.streams }, .block = .{ .x = 256 } }, stream, &a1);

            var a2: cuda.Args = .{};
            a2.add(cat_buf);
            a2.add(ms.mix_a_t.ptr);
            a2.add(z_buf);
            a2.add(cint(nr));
            a2.add(cint(wt.wide));
            a2.add(cint(self.rank));
            a2.add(@as(c_int, @intCast(splits)));
            try cuda.launch.launch(k.proj_a, .{ .grid = .{ .x = @intCast(nr), .y = splits }, .block = .{ .x = 128 } }, stream, &a2);

            var a3: cuda.Args = .{};
            a3.add(x_inout + off_h);
            a3.add(rms_buf);
            a3.add(z_buf);
            a3.add(ms.mix_b_t.ptr);
            a3.add(mp.one_plus_dk.ptr);
            a3.add(mp.gamma_eff.ptr);
            a3.add(cint(nr));
            a3.add(cint(self.rank));
            a3.add(drm);
            try cuda.launch.launch(k.mixer_out, .{ .grid = .{ .x = @intCast(nr), .y = wt.streams }, .block = .{ .x = 256 } }, stream, &a3);

            r0 += nr;
        }
    }

    /// Runs `LoopCD-Hidden` in-place on `m_prev` if `cd_omega != 0.0`.
    pub fn runCdHidden(
        self: *const Adapter,
        k: *const Kernels,
        stream: cuda.Stream,
        m_prev: u64,
        m_ref: u64,
        rows: usize,
    ) !void {
        if (self.cd_omega == 0.0) return;
        const grid_y: u32 = if (self.cd_per_stream) wt.streams else 1;
        var a: cuda.Args = .{};
        a.add(m_prev);
        a.add(m_ref);
        a.add(self.cd_omega);
        a.add(self.cd_outlier_thresh);
        a.add(@as(c_int, @intFromBool(self.cd_rms_match)));
        a.add(@as(c_int, @intFromBool(self.cd_per_stream)));
        a.add(cint(rows));
        try cuda.launch.launch(k.cd_hidden, .{ .grid = .{ .x = @intCast(rows), .y = grid_y }, .block = .{ .x = 256 } }, stream, &a);
    }
};

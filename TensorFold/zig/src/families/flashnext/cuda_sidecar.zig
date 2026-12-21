//! Universal Lossless Low-Rank Sidecar 4-slot GPU bank, alpha hot-swapper, TFCAP01 online capture tap,
//! and kernel launchers for FlashNext (`qwen4_moe` / `Cyber-Frost-35B-FP8`).
//!
//! Pre-allocates all decoder layers `0..n_layers-1` in FP32 with fixed `rank = total_bank_rank` (8)
//! and fixed 32-byte `d_alpha` (`[8]f32`) so `DECODE_GRAPH=1` and `WINDOW_GRAPH_PARITY=1` graphs
//! never recapture on alpha sweeps, slot reloads, or new layer targets.
//! Supports both `universal-sidecar-bank/v2` (`bank.json`) and legacy `universal-sidecar/v1` (`sidecar.json`).

const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const wt = @import("cuda_prompt_wt.zig");
const sm = @import("sidecar_manifest.zig");

pub const max_rank: usize = sm.max_rank;
pub const max_slots: usize = sm.max_slots;
pub const slot_rank: usize = sm.max_slot_rank;
pub const bank_rank: usize = sm.total_bank_rank; // 8
pub const DType = sm.DType;
pub const Site = sm.Site;

pub const SiteWeights = struct {
    layer: usize,
    site: Site,
    u_t: cuda.DeviceBuffer, // [bank_rank, d_out] in F32
    v_t: cuda.DeviceBuffer, // [bank_rank, d_in] in F32
    g_t: cuda.DeviceBuffer, // [bank_rank, d_in] in F32 (ramp-hinge gate vectors)
    gate_params: cuda.DeviceBuffer, // [bank_rank * 2]f32: {flag_k, tau_k}
    dtype: DType,
    d_out: usize,
    d_in: usize,
    rank: usize,

    fn deinit(self: *SiteWeights) void {
        self.u_t.free();
        self.v_t.free();
        self.g_t.free();
        self.gate_params.free();
    }
};

pub const Kernels = struct {
    proj_v_f32: cuda.Function,
    proj_v_bf16: cuda.Function,
    add_u_f32: cuda.Function,
    add_u_bf16: cuda.Function,
    add_u_out_bf16_f32w: cuda.Function,
    add_u_out_bf16_bf16w: cuda.Function,

    pub fn load(mod: *const cuda.Module) !Kernels {
        return .{
            .proj_v_f32 = try mod.function("fn_sidecar_proj_v_f32"),
            .proj_v_bf16 = try mod.function("fn_sidecar_proj_v_bf16"),
            .add_u_f32 = try mod.function("fn_sidecar_add_u_f32"),
            .add_u_bf16 = try mod.function("fn_sidecar_add_u_bf16"),
            .add_u_out_bf16_f32w = try mod.function("fn_sidecar_add_u_out_bf16_f32w"),
            .add_u_out_bf16_bf16w = try mod.function("fn_sidecar_add_u_out_bf16_bf16w"),
        };
    }
};

const CaptureBuf = struct {
    x_mean: []f32 = &.{},
    y_mean: []f32 = &.{},
    rows_pooled: u32 = 0,

    fn deinit(self: *CaptureBuf, gpa: std.mem.Allocator) void {
        if (self.x_mean.len != 0) gpa.free(self.x_mean);
        if (self.y_mean.len != 0) gpa.free(self.y_mean);
        self.x_mean = &.{};
        self.y_mean = &.{};
        self.rows_pooled = 0;
    }
};

const CaptureState = struct {
    ctl_path: []u8,
    captures_dir: []u8,
    last_ctl_mtime: ?std.Io.Timestamp = null,
    armed: bool = false,
    in_prefill: bool = false,
    req_id: ?[]u8 = null,
    tail_k: usize = 8,
    entries: [wt.layers_n][2]CaptureBuf = @splat(@splat(.{})),

    fn deinit(self: *CaptureState, gpa: std.mem.Allocator) void {
        gpa.free(self.ctl_path);
        gpa.free(self.captures_dir);
        if (self.req_id) |id| gpa.free(id);
        for (&self.entries) |*layer_pair| {
            for (layer_pair) |*e| e.deinit(gpa);
        }
    }

    fn resetEntries(self: *CaptureState) void {
        for (&self.entries) |*layer_pair| {
            for (layer_pair) |*e| e.rows_pooled = 0;
        }
    }

    fn reqId(self: *const CaptureState) []const u8 {
        return self.req_id orelse "";
    }
};

fn bf16BitsToF32(bits: u16) f32 {
    const u: u32 = @as(u32, bits) << 16;
    return @bitCast(u);
}

fn convertToF32Bytes(gpa: std.mem.Allocator, raw: []const u8, src_dtype: DType) ![]u8 {
    return switch (src_dtype) {
        .f32 => try gpa.dupe(u8, raw),
        .bf16 => blk: {
            const count = raw.len / 2;
            const out = try gpa.alloc(u8, count * 4);
            for (0..count) |i| {
                const bits = std.mem.readInt(u16, raw[2 * i ..][0..2], .little);
                const f = bf16BitsToF32(bits);
                std.mem.writeInt(u32, out[4 * i ..][0..4], @bitCast(f), .little);
            }
            break :blk out;
        },
    };
}

fn allocZeroF32(driver: *const cuda.Driver, stream: cuda.Stream, elems: usize) !cuda.DeviceBuffer {
    var buf = try cuda.DeviceBuffer.alloc(driver, elems * @sizeOf(f32));
    errdefer buf.free();
    try buf.fill8(0, stream.handle);
    return buf;
}

pub const Adapter = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: []u8,
    bank_mode: bool,
    n_layers: usize,
    dtype: DType = .f32,
    d_alpha: cuda.DeviceBuffer, // Fixed 32-byte [8]f32 address for CUDA-graph-safe hot-swap
    current_alphas: [bank_rank]f32 = @splat(0.0),
    slot_gens: [max_slots]u64 = @splat(0),
    slot_dirs: [max_slots]?[]u8 = @splat(null),
    bank_json_path: []u8,
    alpha_file_path: ?[]u8 = null,
    last_bank_mtime: ?std.Io.Timestamp = null,
    last_alpha_mtime: ?std.Io.Timestamp = null,
    zero_scratch: []u8,
    attn_out: [wt.layers_n]?SiteWeights = @splat(null),
    shared_down: [wt.layers_n]?SiteWeights = @splat(null),
    cap: *CaptureState,

    pub fn deinit(self: *Adapter) void {
        self.gpa.free(self.dir);
        self.gpa.free(self.bank_json_path);
        if (self.alpha_file_path) |p| self.gpa.free(p);
        for (&self.slot_dirs) |*sd| {
            if (sd.*) |p| self.gpa.free(p);
        }
        self.gpa.free(self.zero_scratch);
        for (&self.attn_out) |*slot| if (slot.*) |*w| w.deinit();
        for (&self.shared_down) |*slot| if (slot.*) |*w| w.deinit();
        self.cap.deinit(self.gpa);
        self.gpa.destroy(self.cap);
        self.d_alpha.free();
    }

    pub fn hasAttnOut(self: *const Adapter, layer: usize) bool {
        if (layer >= wt.layers_n) return false;
        return self.attn_out[layer] != null;
    }

    pub fn hasSharedDown(self: *const Adapter, layer: usize) bool {
        if (layer >= wt.layers_n) return false;
        return self.shared_down[layer] != null;
    }

    pub fn isCapturing(self: *const Adapter) bool {
        return self.cap.armed;
    }

    pub fn beginPrefillWindow(self: *Adapter) void {
        if (!self.cap.armed) return;
        self.cap.resetEntries();
        self.cap.in_prefill = true;
    }

    pub fn endPrefillWindow(self: *Adapter) void {
        if (!self.cap.in_prefill) return;
        self.cap.in_prefill = false;
        if (!self.cap.armed) return;
        self.cap.armed = false;
        self.flushCapture() catch |err| {
            std.log.warn("flashnext sidecar: TFCAP01 flush failed: {s}", .{@errorName(err)});
        };
    }

    fn flushCapture(self: *Adapter) !void {
        const req_id = self.cap.req_id orelse return;
        if (req_id.len == 0) return;

        var list: std.ArrayList(sm.CaptureEntry) = .empty;
        defer list.deinit(self.gpa);

        for (0..self.n_layers) |l| {
            inline for (0..2) |si| {
                const e = self.cap.entries[l][si];
                if (e.rows_pooled > 0 and e.x_mean.len > 0 and e.y_mean.len > 0) {
                    try list.append(self.gpa, .{
                        .layer = @intCast(l),
                        .site_id = @intCast(si),
                        .rows_pooled = e.rows_pooled,
                        .x_mean = e.x_mean,
                        .y_mean = e.y_mean,
                    });
                }
            }
        }
        if (list.items.len == 0) return;

        const bytes = try sm.encodeTfcapBytes(self.gpa, 0, 1, @intCast(self.cap.tail_k), list.items);
        defer self.gpa.free(bytes);

        const cwd = std.Io.Dir.cwd();
        try cwd.createDirPath(self.io, self.cap.captures_dir);
        const final_name = try std.fmt.allocPrint(self.gpa, "{s}_rank0.bin", .{req_id});
        defer self.gpa.free(final_name);
        const tmp_name = try std.fmt.allocPrint(self.gpa, "{s}_rank0.bin.tmp", .{req_id});
        defer self.gpa.free(tmp_name);
        const final_path = try std.fs.path.join(self.gpa, &.{ self.cap.captures_dir, final_name });
        defer self.gpa.free(final_path);
        const tmp_path = try std.fs.path.join(self.gpa, &.{ self.cap.captures_dir, tmp_name });
        defer self.gpa.free(tmp_path);

        try cwd.writeFile(self.io, .{ .sub_path = tmp_path, .data = bytes });
        cwd.rename(tmp_path, cwd, final_path, self.io) catch |err| {
            cwd.deleteFile(self.io, tmp_path) catch {};
            return err;
        };
        std.log.info("flashnext sidecar: wrote TFCAP01 capture {s} ({d} sites, {d} bytes)", .{ final_path, list.items.len, bytes.len });
    }

    pub fn loadFromEnv(
        gpa: std.mem.Allocator,
        io: std.Io,
        driver: *const cuda.Driver,
        stream: cuda.Stream,
        layers: anytype,
        shared_width: usize,
    ) !?Adapter {
        const env = @import("sys").environment;
        const dir_opt = try env.path("TF_FLASHNEXT_SIDECAR_PATH", env.rawText("TF_FLASHNEXT_SIDECAR_PATH"));
        if (dir_opt == null or dir_opt.?.len == 0) return null;
        const alpha_opt = try env.read(?f64, "TF_FLASHNEXT_SIDECAR_ALPHA", null);
        const override_alpha: ?f32 = if (alpha_opt) |af| blk: {
            const f: f32 = @floatCast(af);
            if (!std.math.isFinite(f)) return error.InvalidSidecarAlpha;
            break :blk f;
        } else null;
        return try loadFromDir(gpa, io, driver, stream, dir_opt.?, override_alpha, layers, shared_width);
    }

    pub fn loadFromDir(
        gpa: std.mem.Allocator,
        io: std.Io,
        driver: *const cuda.Driver,
        stream: cuda.Stream,
        dir: []const u8,
        override_alpha: ?f32,
        layers: anytype,
        shared_width: usize,
    ) !Adapter {
        const n_layers = @min(wt.layers_n, layers.len);
        const bank_json_path = try std.fs.path.join(gpa, &.{ dir, "bank.json" });
        errdefer gpa.free(bank_json_path);

        const has_bank_json = blk: {
            _ = std.Io.Dir.cwd().statFile(io, bank_json_path, .{}) catch break :blk false;
            break :blk true;
        };

        var alpha_buf = try cuda.DeviceBuffer.alloc(driver, bank_rank * @sizeOf(f32));
        errdefer alpha_buf.free();
        const zero_alphas: [bank_rank]f32 = @splat(0.0);
        try alpha_buf.uploadAsync(0, std.mem.sliceAsBytes(&zero_alphas), stream.handle);

        const ctl_path = try std.fs.path.join(gpa, &.{ dir, "capture_ctl.json" });
        errdefer gpa.free(ctl_path);
        const captures_dir = try std.fs.path.join(gpa, &.{ dir, "captures" });
        errdefer gpa.free(captures_dir);
        const cap_ptr = try gpa.create(CaptureState);
        errdefer gpa.destroy(cap_ptr);
        cap_ptr.* = .{ .ctl_path = ctl_path, .captures_dir = captures_dir };

        var max_row_elems: usize = shared_width;
        for (0..n_layers) |i| {
            max_row_elems = @max(max_row_elems, layers[i].out.k);
            max_row_elems = @max(max_row_elems, layers[i].out.n);
        }
        const zero_scratch = try gpa.alloc(u8, slot_rank * max_row_elems * @sizeOf(f32));
        errdefer gpa.free(zero_scratch);
        @memset(zero_scratch, 0);

        const dir_dup = try gpa.dupe(u8, dir);
        errdefer gpa.free(dir_dup);

        var self: Adapter = .{
            .gpa = gpa,
            .io = io,
            .dir = dir_dup,
            .bank_mode = has_bank_json,
            .n_layers = n_layers,
            .d_alpha = alpha_buf,
            .bank_json_path = bank_json_path,
            .zero_scratch = zero_scratch,
            .cap = cap_ptr,
        };
        errdefer self.deinit();

        // Pre-allocate all decoder layers in FP32 with fixed rank=8 so new slot targets never recapture graphs.
        for (0..n_layers) |i| {
            const attn_d_out = layers[i].out.n;
            const attn_d_in = layers[i].out.k;
            var au = try allocZeroF32(driver, stream, bank_rank * attn_d_out);
            errdefer au.free();
            var av = try allocZeroF32(driver, stream, bank_rank * attn_d_in);
            errdefer av.free();
            var ag = try allocZeroF32(driver, stream, bank_rank * attn_d_in);
            errdefer ag.free();
            const agp = try allocZeroF32(driver, stream, bank_rank * 2);
            self.attn_out[i] = .{
                .layer = i,
                .site = .attn_out,
                .u_t = au,
                .v_t = av,
                .g_t = ag,
                .gate_params = agp,
                .dtype = .f32,
                .d_out = attn_d_out,
                .d_in = attn_d_in,
                .rank = bank_rank,
            };

            const sh_d_out = wt.dims;
            const sh_d_in = shared_width;
            var su = try allocZeroF32(driver, stream, bank_rank * sh_d_out);
            errdefer su.free();
            var sv = try allocZeroF32(driver, stream, bank_rank * sh_d_in);
            errdefer sv.free();
            var sg = try allocZeroF32(driver, stream, bank_rank * sh_d_in);
            errdefer sg.free();
            const sgp = try allocZeroF32(driver, stream, bank_rank * 2);
            self.shared_down[i] = .{
                .layer = i,
                .site = .shared_down,
                .u_t = su,
                .v_t = sv,
                .g_t = sg,
                .gate_params = sgp,
                .dtype = .f32,
                .d_out = sh_d_out,
                .d_in = sh_d_in,
                .rank = bank_rank,
            };
        }
        try stream.synchronize();

        if (has_bank_json) {
            var st_mut = stream;
            self.reloadBankLocked(&st_mut, true) catch |err| {
                std.log.warn("flashnext sidecar: initial bank.json load failed: {s}", .{@errorName(err)});
            };
            std.log.info(
                "flashnext sidecar: pre-allocated {d} layers x rank {d} (4-slot bank v2) from {s}",
                .{ n_layers, bank_rank, dir },
            );
        } else {
            // Legacy v1 single-sidecar directory mapped into slot 0.
            var st_mut = stream;
            const manifest_path = try std.fs.path.join(gpa, &.{ dir, "sidecar.json" });
            defer gpa.free(manifest_path);
            const manifest_text = try std.Io.Dir.cwd().readFileAlloc(io, manifest_path, gpa, .limited(1 << 22));
            defer gpa.free(manifest_text);
            var manifest = try sm.parseManifest(gpa, manifest_text);
            defer manifest.deinit();

            const initial_alpha: f32 = override_alpha orelse manifest.default_alpha;
            self.alpha_file_path = try std.fs.path.join(gpa, &.{ dir, manifest.alpha_file });
            const r_load = try self.loadSlotDir(0, dir, &st_mut);
            var alphas: [bank_rank]f32 = @splat(0.0);
            for (0..@min(r_load, slot_rank)) |r| alphas[r] = initial_alpha;
            self.current_alphas = alphas;
            try self.d_alpha.uploadAsync(0, std.mem.sliceAsBytes(&alphas), stream.handle);
            try stream.synchronize();
            if (std.Io.Dir.cwd().statFile(io, self.alpha_file_path.?, .{})) |st_info| {
                self.last_alpha_mtime = st_info.mtime;
            } else |_| {}
            std.log.info(
                "flashnext sidecar: loaded legacy v1 sidecar into slot 0 (rank={d}, alpha={d:.4}) from {s}",
                .{ r_load, initial_alpha, dir },
            );
        }
        return self;
    }

    fn zeroSlotRows(self: *Adapter, slot: usize, stream: *cuda.Stream) !void {
        const row_lo = slot * slot_rank;
        const zero_gp: [slot_rank * 2]f32 = @splat(0.0);
        const zero_gp_bytes = std.mem.sliceAsBytes(&zero_gp);
        for (0..self.n_layers) |l| {
            if (self.attn_out[l]) |sw| {
                const u_bytes = slot_rank * sw.d_out * @sizeOf(f32);
                const v_bytes = slot_rank * sw.d_in * @sizeOf(f32);
                try sw.u_t.uploadAsync(row_lo * sw.d_out * @sizeOf(f32), self.zero_scratch[0..u_bytes], stream.handle);
                try sw.v_t.uploadAsync(row_lo * sw.d_in * @sizeOf(f32), self.zero_scratch[0..v_bytes], stream.handle);
                try sw.g_t.uploadAsync(row_lo * sw.d_in * @sizeOf(f32), self.zero_scratch[0..v_bytes], stream.handle);
                try sw.gate_params.uploadAsync(row_lo * 2 * @sizeOf(f32), zero_gp_bytes, stream.handle);
            }
            if (self.shared_down[l]) |sw| {
                const u_bytes = slot_rank * sw.d_out * @sizeOf(f32);
                const v_bytes = slot_rank * sw.d_in * @sizeOf(f32);
                try sw.u_t.uploadAsync(row_lo * sw.d_out * @sizeOf(f32), self.zero_scratch[0..u_bytes], stream.handle);
                try sw.v_t.uploadAsync(row_lo * sw.d_in * @sizeOf(f32), self.zero_scratch[0..v_bytes], stream.handle);
                try sw.g_t.uploadAsync(row_lo * sw.d_in * @sizeOf(f32), self.zero_scratch[0..v_bytes], stream.handle);
                try sw.gate_params.uploadAsync(row_lo * 2 * @sizeOf(f32), zero_gp_bytes, stream.handle);
            }
        }
    }

    fn loadSlotDir(self: *Adapter, slot: usize, slot_dir: []const u8, stream: *cuda.Stream) !usize {
        const manifest_path = try std.fs.path.join(self.gpa, &.{ slot_dir, "sidecar.json" });
        defer self.gpa.free(manifest_path);
        const manifest_text = try std.Io.Dir.cwd().readFileAlloc(self.io, manifest_path, self.gpa, .limited(1 << 22));
        defer self.gpa.free(manifest_text);

        var manifest = try sm.parseManifest(self.gpa, manifest_text);
        defer manifest.deinit();

        const st_path = try std.fs.path.join(self.gpa, &.{ slot_dir, manifest.safetensors_file });
        defer self.gpa.free(st_path);
        var st = try core.safetensors.File.open(self.gpa, self.io, st_path);
        defer st.close(self.io);

        // Zero this slot's rows across all layers first so omitted layers stay strictly zero.
        try self.zeroSlotRows(slot, stream);
        const row_lo = slot * slot_rank;
        var max_r_loaded: usize = 0;

        for (manifest.targets) |t| {
            if (t.layer >= self.n_layers) continue;
            const sw_opt = switch (t.site) {
                .attn_out => self.attn_out[t.layer],
                .shared_down => self.shared_down[t.layer],
            };
            const sw = sw_opt orelse continue;
            const r_use = @min(t.rank, slot_rank);
            if (r_use == 0) continue;
            if (t.d_out != sw.d_out or t.d_in != sw.d_in) {
                std.log.warn("flashnext sidecar: slot {d} L{d} {s} shape mismatch ({d}x{d} vs {d}x{d}), skipping", .{ slot, t.layer, @tagName(t.site), t.d_out, t.d_in, sw.d_out, sw.d_in });
                continue;
            }
            const tu = st.get(t.u_tensor) orelse return error.MissingSidecarTensor;
            const tv = st.get(t.v_tensor) orelse return error.MissingSidecarTensor;
            const eb = manifest.dtype.elemBytes();
            const need_u = t.rank * t.d_out * eb;
            const need_v = t.rank * t.d_in * eb;
            if (tu.bytes.len != need_u or tv.bytes.len != need_v) return error.UnexpectedSidecarSize;

            const u_f32 = try convertToF32Bytes(self.gpa, tu.bytes[0 .. r_use * t.d_out * eb], manifest.dtype);
            defer self.gpa.free(u_f32);
            const v_f32 = try convertToF32Bytes(self.gpa, tv.bytes[0 .. r_use * t.d_in * eb], manifest.dtype);
            defer self.gpa.free(v_f32);

            try sw.u_t.uploadAsync(row_lo * sw.d_out * @sizeOf(f32), u_f32, stream.handle);
            try sw.v_t.uploadAsync(row_lo * sw.d_in * @sizeOf(f32), v_f32, stream.handle);

            if (t.gate_enabled) {
                const g_name = t.g_tensor orelse return error.MissingSidecarTensor;
                const tg = st.get(g_name) orelse return error.MissingSidecarTensor;
                if (tg.bytes.len != need_v) return error.UnexpectedSidecarSize;
                const g_f32 = try convertToF32Bytes(self.gpa, tg.bytes[0 .. r_use * t.d_in * eb], manifest.dtype);
                defer self.gpa.free(g_f32);
                try sw.g_t.uploadAsync(row_lo * sw.d_in * @sizeOf(f32), g_f32, stream.handle);

                var gp: [slot_rank * 2]f32 = @splat(0.0);
                for (0..r_use) |r| {
                    gp[2 * r] = 1.0;
                    gp[2 * r + 1] = t.gate_tau[r];
                }
                try sw.gate_params.uploadAsync(row_lo * 2 * @sizeOf(f32), std.mem.sliceAsBytes(&gp), stream.handle);
            }
            max_r_loaded = @max(max_r_loaded, r_use);
        }
        try stream.synchronize();
        return max_r_loaded;
    }

    fn reloadBankLocked(self: *Adapter, stream: *cuda.Stream, force: bool) !void {
        const st_info = std.Io.Dir.cwd().statFile(self.io, self.bank_json_path, .{}) catch return;
        if (!force) {
            if (self.last_bank_mtime) |prev| if (std.meta.eql(prev, st_info.mtime)) return;
        }
        const text = std.Io.Dir.cwd().readFileAlloc(self.io, self.bank_json_path, self.gpa, .limited(1 << 20)) catch return;
        defer self.gpa.free(text);
        var bm = sm.parseBankManifest(self.gpa, text) catch |err| {
            std.log.warn("flashnext sidecar: invalid bank.json: {s}", .{@errorName(err)});
            return;
        };
        defer bm.deinit();

        var next_alphas: [bank_rank]f32 = @splat(0.0);
        for (bm.slots, 0..) |spec, s| {
            const prev_dir = self.slot_dirs[s] orelse "";
            const dir_changed = !std.mem.eql(u8, prev_dir, spec.dir);
            if (spec.dir.len > 0 and spec.rank > 0) {
                if (force or spec.generation != self.slot_gens[s] or dir_changed) {
                    const full_slot_dir = if (std.fs.path.isAbsolute(spec.dir))
                        try self.gpa.dupe(u8, spec.dir)
                    else
                        try std.fs.path.join(self.gpa, &.{ self.dir, spec.dir });
                    defer self.gpa.free(full_slot_dir);
                    const r_loaded = self.loadSlotDir(s, full_slot_dir, stream) catch |err| {
                        std.log.warn("flashnext sidecar: failed loading slot {d} ({s}): {s}", .{ s, full_slot_dir, @errorName(err) });
                        continue;
                    };
                    if (self.slot_dirs[s]) |old| self.gpa.free(old);
                    self.slot_dirs[s] = try self.gpa.dupe(u8, spec.dir);
                    self.slot_gens[s] = spec.generation;
                    std.log.info("flashnext sidecar: loaded slot {d} gen={d} rank={d} dir={s}", .{ s, spec.generation, r_loaded, spec.dir });
                }
                if (spec.enabled and spec.alpha != 0.0) {
                    const r_active = @min(spec.rank, slot_rank);
                    for (0..r_active) |r| next_alphas[s * slot_rank + r] = spec.alpha;
                }
            } else if (self.slot_gens[s] != 0 or prev_dir.len > 0) {
                try self.zeroSlotRows(s, stream);
                try stream.synchronize();
                if (self.slot_dirs[s]) |old| {
                    self.gpa.free(old);
                    self.slot_dirs[s] = null;
                }
                self.slot_gens[s] = 0;
                std.log.info("flashnext sidecar: cleared slot {d}", .{s});
            }
        }
        self.last_bank_mtime = st_info.mtime;
        if (!std.mem.eql(f32, &next_alphas, &self.current_alphas)) {
            self.current_alphas = next_alphas;
            try self.d_alpha.uploadAsync(0, std.mem.sliceAsBytes(&next_alphas), stream.handle);
            std.log.info(
                "flashnext sidecar: hot-swapped alphas -> [{d:.3},{d:.3},{d:.3},{d:.3}]",
                .{ next_alphas[0], next_alphas[2], next_alphas[4], next_alphas[6] },
            );
        }
    }

    fn syncCaptureCtl(self: *Adapter) void {
        const st_info = std.Io.Dir.cwd().statFile(self.io, self.cap.ctl_path, .{}) catch return;
        if (self.cap.last_ctl_mtime) |prev| if (std.meta.eql(prev, st_info.mtime)) return;
        const text = std.Io.Dir.cwd().readFileAlloc(self.io, self.cap.ctl_path, self.gpa, .limited(4096)) catch return;
        defer self.gpa.free(text);
        var ctl = sm.parseCaptureCtl(self.gpa, text) catch return;
        defer ctl.deinit();
        self.cap.last_ctl_mtime = st_info.mtime;

        if (ctl.req_id.len == 0) {
            self.cap.armed = false;
            return;
        }
        if (self.cap.req_id) |old| self.gpa.free(old);
        self.cap.req_id = self.gpa.dupe(u8, ctl.req_id) catch return;
        self.cap.tail_k = ctl.tail_k;
        self.cap.resetEntries();
        self.cap.armed = true;
        std.log.info("flashnext sidecar: armed TFCAP01 capture req_id={s} tail_k={d}", .{ ctl.req_id, ctl.tail_k });
    }

    pub fn syncBank(self: *Adapter, stream: *cuda.Stream) void {
        if (self.bank_mode) {
            self.reloadBankLocked(stream, false) catch {};
        } else if (self.alpha_file_path) |path| {
            if (std.Io.Dir.cwd().statFile(self.io, path, .{})) |st_info| {
                const changed = if (self.last_alpha_mtime) |prev| !std.meta.eql(prev, st_info.mtime) else true;
                if (changed) {
                    if (std.Io.Dir.cwd().readFileAlloc(self.io, path, self.gpa, .limited(256))) |text| {
                        defer self.gpa.free(text);
                        if (sm.parseAlphaText(text)) |next_alpha| {
                            self.last_alpha_mtime = st_info.mtime;
                            var next_alphas: [bank_rank]f32 = @splat(0.0);
                            next_alphas[0] = next_alpha;
                            next_alphas[1] = next_alpha;
                            if (!std.mem.eql(f32, &next_alphas, &self.current_alphas)) {
                                self.current_alphas = next_alphas;
                                self.d_alpha.uploadAsync(0, std.mem.sliceAsBytes(&next_alphas), stream.handle) catch {};
                            }
                        } else |_| {}
                    } else |_| {}
                }
            } else |_| {}
        }
        self.syncCaptureCtl();
    }

    pub fn syncAlpha(self: *Adapter, stream: *cuda.Stream) void {
        self.syncBank(stream);
    }

    pub fn setAlpha(self: *Adapter, stream: *cuda.Stream, alpha: f32) !void {
        if (!std.math.isFinite(alpha)) return error.InvalidSidecarAlpha;
        var next_alphas: [bank_rank]f32 = @splat(0.0);
        next_alphas[0] = alpha;
        next_alphas[1] = alpha;
        self.current_alphas = next_alphas;
        try self.d_alpha.uploadAsync(0, std.mem.sliceAsBytes(&next_alphas), stream.handle);
    }

    fn capturePreSidecar(
        self: *const Adapter,
        stream: cuda.Stream,
        site: SiteWeights,
        x_bf16: u64,
        y_f32: u64,
        rows: usize,
        out_stride: usize,
        out_offset: usize,
    ) !void {
        const m = @min(rows, self.cap.tail_k);
        if (m == 0) return;
        const r_start = rows - m;
        try stream.synchronize();

        const x_bytes_len = m * site.d_in * 2;
        const x_raw = try self.gpa.alloc(u8, x_bytes_len);
        defer self.gpa.free(x_raw);
        try cuda.memory.download(stream.d, x_bf16 + r_start * site.d_in * 2, x_raw);

        const y_bytes_len = m * out_stride * 4;
        const y_raw = try self.gpa.alloc(u8, y_bytes_len);
        defer self.gpa.free(y_raw);
        try cuda.memory.download(stream.d, y_f32 + r_start * out_stride * 4, y_raw);

        const slot_buf = &self.cap.entries[site.layer][@intFromEnum(site.site)];
        if (slot_buf.x_mean.len != site.d_in) {
            if (slot_buf.x_mean.len != 0) self.gpa.free(slot_buf.x_mean);
            slot_buf.x_mean = try self.gpa.alloc(f32, site.d_in);
        }
        if (slot_buf.y_mean.len != site.d_out) {
            if (slot_buf.y_mean.len != 0) self.gpa.free(slot_buf.y_mean);
            slot_buf.y_mean = try self.gpa.alloc(f32, site.d_out);
        }
        const inv_m: f64 = 1.0 / @as(f64, @floatFromInt(m));
        for (0..site.d_in) |j| {
            var acc: f64 = 0.0;
            for (0..m) |r| {
                const bits = std.mem.readInt(u16, x_raw[(r * site.d_in + j) * 2 ..][0..2], .little);
                acc += @floatCast(bf16BitsToF32(bits));
            }
            slot_buf.x_mean[j] = @floatCast(acc * inv_m);
        }
        for (0..site.d_out) |c| {
            var acc: f64 = 0.0;
            for (0..m) |r| {
                const bits = std.mem.readInt(u32, y_raw[(r * out_stride + out_offset + c) * 4 ..][0..4], .little);
                const f: f32 = @bitCast(bits);
                acc += @floatCast(f);
            }
            slot_buf.y_mean[c] = @floatCast(acc * inv_m);
        }
        slot_buf.rows_pooled = @intCast(m);
    }

    /// Launch `y[r, out_offset .. out_offset + d_out] += sum_k d_alpha[k] * U_t[k] * (V_t[k] . x[r])` into FP32.
    pub fn applyF32(
        self: *const Adapter,
        k: *const Kernels,
        stream: cuda.Stream,
        site: SiteWeights,
        x_bf16: u64,
        z_buf: u64,
        y_f32: u64,
        rows: usize,
        out_stride: usize,
        out_offset: usize,
    ) !void {
        if (rows == 0) return;
        // Capture pre-sidecar (base frozen linear output) before adding the sidecar delta.
        if (self.cap.armed and self.cap.in_prefill) {
            try self.capturePreSidecar(stream, site, x_bf16, y_f32, rows, out_stride, out_offset);
        }
        const proj_fn = switch (site.dtype) {
            .f32 => k.proj_v_f32,
            .bf16 => k.proj_v_bf16,
        };
        const add_fn = switch (site.dtype) {
            .f32 => k.add_u_f32,
            .bf16 => k.add_u_bf16,
        };

        var a1: cuda.Args = .{};
        a1.add(x_bf16);
        a1.add(site.v_t.ptr);
        a1.add(site.g_t.ptr);
        a1.add(z_buf);
        a1.add(self.d_alpha.ptr);
        a1.add(site.gate_params.ptr);
        a1.add(@as(c_int, @intCast(site.d_in)));
        a1.add(@as(c_int, @intCast(site.rank)));
        a1.add(@as(c_int, @intCast(max_rank)));
        try cuda.launch.launch(
            proj_fn,
            .{ .grid = .{ .x = @intCast(rows), .y = @intCast(site.rank) }, .block = .{ .x = 256 } },
            stream,
            &a1,
        );

        var a2: cuda.Args = .{};
        a2.add(y_f32);
        a2.add(z_buf);
        a2.add(site.u_t.ptr);
        a2.add(self.d_alpha.ptr);
        a2.add(@as(c_int, @intCast(site.d_out)));
        a2.add(@as(c_int, @intCast(site.rank)));
        a2.add(@as(c_int, @intCast(max_rank)));
        a2.add(@as(c_int, @intCast(out_stride)));
        a2.add(@as(c_int, @intCast(out_offset)));
        try cuda.launch.launch(
            add_fn,
            .{ .grid = .{ .x = @intCast(rows), .y = @intCast((site.d_out + 255) / 256) }, .block = .{ .x = 256 } },
            stream,
            &a2,
        );
    }

    /// BF16 output variant for TP `s.branch`.
    pub fn applyBf16(
        self: *const Adapter,
        k: *const Kernels,
        stream: cuda.Stream,
        site: SiteWeights,
        x_bf16: u64,
        z_buf: u64,
        y_bf16: u64,
        rows: usize,
        out_stride: usize,
        out_offset: usize,
    ) !void {
        if (rows == 0) return;
        const proj_fn = switch (site.dtype) {
            .f32 => k.proj_v_f32,
            .bf16 => k.proj_v_bf16,
        };
        const add_fn = switch (site.dtype) {
            .f32 => k.add_u_out_bf16_f32w,
            .bf16 => k.add_u_out_bf16_bf16w,
        };

        var a1: cuda.Args = .{};
        a1.add(x_bf16);
        a1.add(site.v_t.ptr);
        a1.add(site.g_t.ptr);
        a1.add(z_buf);
        a1.add(self.d_alpha.ptr);
        a1.add(site.gate_params.ptr);
        a1.add(@as(c_int, @intCast(site.d_in)));
        a1.add(@as(c_int, @intCast(site.rank)));
        a1.add(@as(c_int, @intCast(max_rank)));
        try cuda.launch.launch(
            proj_fn,
            .{ .grid = .{ .x = @intCast(rows), .y = @intCast(site.rank) }, .block = .{ .x = 256 } },
            stream,
            &a1,
        );

        var a2: cuda.Args = .{};
        a2.add(y_bf16);
        a2.add(z_buf);
        a2.add(site.u_t.ptr);
        a2.add(self.d_alpha.ptr);
        a2.add(@as(c_int, @intCast(site.d_out)));
        a2.add(@as(c_int, @intCast(site.rank)));
        a2.add(@as(c_int, @intCast(max_rank)));
        a2.add(@as(c_int, @intCast(out_stride)));
        a2.add(@as(c_int, @intCast(out_offset)));
        try cuda.launch.launch(
            add_fn,
            .{ .grid = .{ .x = @intCast(rows), .y = @intCast((site.d_out + 255) / 256) }, .block = .{ .x = 256 } },
            stream,
            &a2,
        );
    }
};

test {
    _ = sm;
}

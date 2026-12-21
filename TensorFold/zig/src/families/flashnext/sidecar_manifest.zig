//! Pure-host parser and validator for Universal Lossless Low-Rank Sidecar manifests (`sidecar.json`),
//! 4-slot bank manifests (`bank.json`, `universal-sidecar-bank/v2`), capture control files
//! (`capture_ctl.json`), and `TFCAP01` binary capture writer.
//! Kept free of CUDA imports so `zig test sidecar_manifest.zig` runs cleanly on any CPU host.

const std = @import("std");

pub const max_layers: usize = 48;
pub const max_slots: usize = 4;
pub const max_slot_rank: usize = 2;
pub const total_bank_rank: usize = max_slots * max_slot_rank; // 8
pub const max_rank: usize = 32;
pub const schema_version = "universal-sidecar/v1";
pub const bank_schema_version = "universal-sidecar-bank/v2";
pub const tfcap_magic = "TFCAP01\x00";

pub const DType = enum {
    f32,
    bf16,

    pub fn parse(s: []const u8) !DType {
        if (std.mem.eql(u8, s, "fp32") or std.mem.eql(u8, s, "f32") or std.mem.eql(u8, s, "F32")) return .f32;
        if (std.mem.eql(u8, s, "bf16") or std.mem.eql(u8, s, "BF16")) return .bf16;
        return error.UnsupportedSidecarDType;
    }

    pub fn elemBytes(self: DType) usize {
        return switch (self) {
            .f32 => 4,
            .bf16 => 2,
        };
    }
};

pub const Site = enum {
    attn_out,
    shared_down,

    pub fn parse(s: []const u8) !Site {
        if (std.mem.eql(u8, s, "attn_out")) return .attn_out;
        if (std.mem.eql(u8, s, "shared_down")) return .shared_down;
        return error.UnsupportedSidecarSite;
    }
};

pub const TargetMeta = struct {
    layer: usize,
    site: Site,
    u_tensor: []u8,
    v_tensor: []u8,
    d_out: usize,
    d_in: usize,
    rank: usize,
    gate_enabled: bool = false,
    g_tensor: ?[]u8 = null,
    gate_tau: [max_rank]f32 = @splat(0.0),
    gate_tau_tp2: [2][max_rank]f32 = @splat(@splat(0.0)),
    has_tau_tp2: bool = false,
};

pub const Manifest = struct {
    gpa: std.mem.Allocator,
    dtype: DType,
    default_alpha: f32,
    rank_max: usize,
    alignment: usize,
    safetensors_file: []u8,
    alpha_file: []u8,
    targets: []TargetMeta,

    pub fn deinit(self: *Manifest) void {
        self.gpa.free(self.safetensors_file);
        self.gpa.free(self.alpha_file);
        for (self.targets) |t| {
            self.gpa.free(t.u_tensor);
            self.gpa.free(t.v_tensor);
            if (t.g_tensor) |gt| self.gpa.free(gt);
        }
        self.gpa.free(self.targets);
    }
};

pub const BankSlotSpec = struct {
    slot: usize,
    enabled: bool,
    alpha: f32,
    rank: usize,
    generation: u64,
    dir: []u8,
};

pub const BankManifest = struct {
    gpa: std.mem.Allocator,
    slots: [max_slots]BankSlotSpec,

    pub fn deinit(self: *BankManifest) void {
        for (&self.slots) |*s| self.gpa.free(s.dir);
    }
};

pub const CaptureCtl = struct {
    gpa: std.mem.Allocator,
    req_id: []u8,
    tail_k: usize,

    pub fn deinit(self: *CaptureCtl) void {
        self.gpa.free(self.req_id);
    }
};

pub fn parseAlphaText(text: []const u8) !f32 {
    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    if (trimmed.len == 0) return error.InvalidSidecarAlpha;
    const val = std.fmt.parseFloat(f32, trimmed) catch return error.InvalidSidecarAlpha;
    if (!std.math.isFinite(val)) return error.InvalidSidecarAlpha;
    return val;
}

fn jsonUsize(obj: std.json.ObjectMap, key: []const u8) !usize {
    const v = obj.get(key) orelse return error.InvalidSidecarManifest;
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else error.InvalidSidecarManifest,
        else => error.InvalidSidecarManifest,
    };
}

fn jsonU64(obj: std.json.ObjectMap, key: []const u8) !u64 {
    const v = obj.get(key) orelse return error.InvalidSidecarManifest;
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else error.InvalidSidecarManifest,
        else => error.InvalidSidecarManifest,
    };
}

fn jsonF32(obj: std.json.ObjectMap, key: []const u8) !f32 {
    const v = obj.get(key) orelse return error.InvalidSidecarManifest;
    const f: f32 = switch (v) {
        .float => |x| @floatCast(x),
        .integer => |i| @floatFromInt(i),
        else => return error.InvalidSidecarManifest,
    };
    if (!std.math.isFinite(f)) return error.InvalidSidecarManifest;
    return f;
}

fn jsonString(obj: std.json.ObjectMap, key: []const u8) ![]const u8 {
    const v = obj.get(key) orelse return error.InvalidSidecarManifest;
    return switch (v) {
        .string => |s| s,
        else => error.InvalidSidecarManifest,
    };
}

fn jsonBool(obj: std.json.ObjectMap, key: []const u8) !bool {
    const v = obj.get(key) orelse return error.InvalidSidecarManifest;
    return switch (v) {
        .bool => |b| b,
        else => error.InvalidSidecarManifest,
    };
}

pub fn parseManifest(gpa: std.mem.Allocator, json_text: []const u8) !Manifest {
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, json_text, .{});
    defer parsed.deinit();
    const root = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidSidecarManifest,
    };
    const ver = try jsonString(root, "schema_version");
    if (!std.mem.eql(u8, ver, schema_version)) return error.UnsupportedSidecarSchema;

    const dtype = try DType.parse(try jsonString(root, "dtype"));
    const default_alpha = try jsonF32(root, "default_alpha");
    const rank_max = try jsonUsize(root, "max_rank");
    if (rank_max == 0 or rank_max > max_rank) return error.InvalidSidecarRank;

    const alignment: usize = if (root.get("alignment")) |av| switch (av) {
        .integer => |i| if (i > 0) @intCast(i) else return error.InvalidSidecarManifest,
        else => return error.InvalidSidecarManifest,
    } else 256;

    const st_name = try jsonString(root, "safetensors_file");
    const alpha_name = if (root.get("alpha_file")) |af| switch (af) {
        .string => |s| s,
        else => "alpha.txt",
    } else "alpha.txt";

    const t_arr = switch (root.get("targets") orelse return error.InvalidSidecarManifest) {
        .array => |a| a.items,
        else => return error.InvalidSidecarManifest,
    };

    var targets = try gpa.alloc(TargetMeta, t_arr.len);
    var filled: usize = 0;
    errdefer {
        for (targets[0..filled]) |t| {
            gpa.free(t.u_tensor);
            gpa.free(t.v_tensor);
            if (t.g_tensor) |gt| gpa.free(gt);
        }
        gpa.free(targets);
    }

    for (t_arr, 0..) |item, i| {
        const to = switch (item) {
            .object => |o| o,
            else => return error.InvalidSidecarManifest,
        };
        const layer = try jsonUsize(to, "layer");
        if (layer >= max_layers) return error.InvalidSidecarLayer;
        const site = try Site.parse(try jsonString(to, "site"));
        const d_out = try jsonUsize(to, "d_out");
        const d_in = try jsonUsize(to, "d_in");
        const rank = try jsonUsize(to, "rank");
        if (d_out == 0 or d_in == 0 or rank == 0 or rank > max_rank) return error.InvalidSidecarShape;
        const u_dup = try gpa.dupe(u8, try jsonString(to, "u_tensor"));
        errdefer gpa.free(u_dup);
        const v_dup = try gpa.dupe(u8, try jsonString(to, "v_tensor"));
        errdefer gpa.free(v_dup);

        const gate_enabled: bool = if (to.get("gate_enabled")) |_| try jsonBool(to, "gate_enabled") else false;
        var g_dup: ?[]u8 = null;
        errdefer if (g_dup) |gt| gpa.free(gt);
        var gate_tau: [max_rank]f32 = @splat(0.0);
        var gate_tau_tp2: [2][max_rank]f32 = @splat(@splat(0.0));
        var has_tau_tp2: bool = false;

        if (gate_enabled) {
            g_dup = try gpa.dupe(u8, try jsonString(to, "g_tensor"));
            const tau_val = to.get("gate_tau") orelse return error.InvalidSidecarManifest;
            const tau_items = switch (tau_val) {
                .array => |a| a.items,
                else => return error.InvalidSidecarManifest,
            };
            if (tau_items.len != rank) return error.InvalidSidecarManifest;
            for (tau_items, 0..) |tv, ri| {
                const tf: f32 = switch (tv) {
                    .float => |x| @floatCast(x),
                    .integer => |n| @floatFromInt(n),
                    else => return error.InvalidSidecarManifest,
                };
                if (!std.math.isFinite(tf)) return error.InvalidSidecarManifest;
                gate_tau[ri] = tf;
            }
            if (to.get("gate_tau_tp2")) |tp2_val| {
                const rows_tp2 = switch (tp2_val) {
                    .array => |a| a.items,
                    else => return error.InvalidSidecarManifest,
                };
                if (rows_tp2.len != 2) return error.InvalidSidecarManifest;
                for (rows_tp2, 0..) |rv, r_idx| {
                    const col_items = switch (rv) {
                        .array => |a| a.items,
                        else => return error.InvalidSidecarManifest,
                    };
                    if (col_items.len != rank) return error.InvalidSidecarManifest;
                    for (col_items, 0..) |tv, ri| {
                        const tf: f32 = switch (tv) {
                            .float => |x| @floatCast(x),
                            .integer => |n| @floatFromInt(n),
                            else => return error.InvalidSidecarManifest,
                        };
                        if (!std.math.isFinite(tf)) return error.InvalidSidecarManifest;
                        gate_tau_tp2[r_idx][ri] = tf;
                    }
                }
                has_tau_tp2 = true;
            }
        }

        targets[i] = .{
            .layer = layer,
            .site = site,
            .u_tensor = u_dup,
            .v_tensor = v_dup,
            .d_out = d_out,
            .d_in = d_in,
            .rank = rank,
            .gate_enabled = gate_enabled,
            .g_tensor = g_dup,
            .gate_tau = gate_tau,
            .gate_tau_tp2 = gate_tau_tp2,
            .has_tau_tp2 = has_tau_tp2,
        };
        filled += 1;
    }

    const st_dup = try gpa.dupe(u8, st_name);
    errdefer gpa.free(st_dup);
    const al_dup = try gpa.dupe(u8, alpha_name);
    return .{
        .gpa = gpa,
        .dtype = dtype,
        .default_alpha = default_alpha,
        .rank_max = rank_max,
        .alignment = alignment,
        .safetensors_file = st_dup,
        .alpha_file = al_dup,
        .targets = targets,
    };
}

pub fn parseBankManifest(gpa: std.mem.Allocator, json_text: []const u8) !BankManifest {
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, json_text, .{});
    defer parsed.deinit();
    const root = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidBankManifest,
    };
    const ver = try jsonString(root, "schema_version");
    if (!std.mem.eql(u8, ver, bank_schema_version)) return error.UnsupportedBankSchema;
    const s_arr = switch (root.get("slots") orelse return error.InvalidBankManifest) {
        .array => |a| a.items,
        else => return error.InvalidBankManifest,
    };
    if (s_arr.len != max_slots) return error.InvalidBankSlots;

    var out: BankManifest = .{ .gpa = gpa, .slots = undefined };
    var filled: usize = 0;
    errdefer {
        for (0..filled) |j| gpa.free(out.slots[j].dir);
    }
    for (s_arr, 0..) |item, i| {
        const so = switch (item) {
            .object => |o| o,
            else => return error.InvalidBankManifest,
        };
        const slot_idx = try jsonUsize(so, "slot");
        if (slot_idx != i) return error.InvalidBankSlots;
        const enabled = try jsonBool(so, "enabled");
        const alpha = try jsonF32(so, "alpha");
        const rank = try jsonUsize(so, "rank");
        if (rank > max_slot_rank) return error.InvalidSidecarRank;
        const generation = try jsonU64(so, "generation");
        const dir_str = try jsonString(so, "dir");
        out.slots[i] = .{
            .slot = slot_idx,
            .enabled = enabled,
            .alpha = alpha,
            .rank = rank,
            .generation = generation,
            .dir = try gpa.dupe(u8, dir_str),
        };
        filled += 1;
    }
    return out;
}

pub fn parseCaptureCtl(gpa: std.mem.Allocator, json_text: []const u8) !CaptureCtl {
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, json_text, .{});
    defer parsed.deinit();
    const root = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidCaptureCtl,
    };
    const req_id = try jsonString(root, "req_id");
    const tail_k: usize = if (root.get("tail_k")) |_| try jsonUsize(root, "tail_k") else 8;
    return .{
        .gpa = gpa,
        .req_id = try gpa.dupe(u8, req_id),
        .tail_k = if (tail_k == 0) 8 else @min(tail_k, 128),
    };
}

pub const CaptureEntry = struct {
    layer: u32,
    site_id: u32,
    rows_pooled: u32,
    x_mean: []const f32,
    y_mean: []const f32,
};

pub fn encodeTfcapBytes(
    gpa: std.mem.Allocator,
    rank: u32,
    world: u32,
    tail_k: u32,
    entries: []const CaptureEntry,
) ![]u8 {
    var total: usize = 24;
    for (entries) |e| total += 20 + (e.x_mean.len + e.y_mean.len) * 4;
    const buf = try gpa.alloc(u8, total);
    @memcpy(buf[0..8], tfcap_magic);
    std.mem.writeInt(u32, buf[8..12], rank, .little);
    std.mem.writeInt(u32, buf[12..16], world, .little);
    std.mem.writeInt(u32, buf[16..20], @intCast(entries.len), .little);
    std.mem.writeInt(u32, buf[20..24], tail_k, .little);
    var off: usize = 24;
    for (entries) |e| {
        std.mem.writeInt(u32, buf[off..][0..4], e.layer, .little);
        std.mem.writeInt(u32, buf[off + 4 ..][0..4], e.site_id, .little);
        std.mem.writeInt(u32, buf[off + 8 ..][0..4], e.rows_pooled, .little);
        std.mem.writeInt(u32, buf[off + 12 ..][0..4], @intCast(e.x_mean.len), .little);
        std.mem.writeInt(u32, buf[off + 16 ..][0..4], @intCast(e.y_mean.len), .little);
        off += 20;
        const xb = std.mem.sliceAsBytes(e.x_mean);
        @memcpy(buf[off..][0..xb.len], xb);
        off += xb.len;
        const yb = std.mem.sliceAsBytes(e.y_mean);
        @memcpy(buf[off..][0..yb.len], yb);
        off += yb.len;
    }
    return buf;
}

test "parse valid sidecar manifest and alpha text" {
    const sample =
        \\{
        \\  "schema_version": "universal-sidecar/v1",
        \\  "arch": "qwen4_moe",
        \\  "dtype": "fp32",
        \\  "default_alpha": 0.5,
        \\  "max_rank": 2,
        \\  "alignment": 256,
        \\  "safetensors_file": "sidecar.safetensors",
        \\  "alpha_file": "alpha.txt",
        \\  "targets": [
        \\    {"layer": 12, "site": "attn_out", "u_tensor": "u", "v_tensor": "v", "d_out": 2048, "d_in": 4096, "rank": 2}
        \\  ]
        \\}
    ;
    var m = try parseManifest(std.testing.allocator, sample);
    defer m.deinit();
    try std.testing.expectEqual(DType.f32, m.dtype);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), m.default_alpha, 1e-6);
    try std.testing.expectEqual(@as(usize, 2), m.rank_max);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), try parseAlphaText("  0.25  "), 1e-7);
    try std.testing.expectError(error.InvalidSidecarAlpha, parseAlphaText("nan"));
}

test "parse bank v2 manifest, capture ctl, and encode TFCAP01" {
    const bank_json =
        \\{
        \\  "schema_version": "universal-sidecar-bank/v2",
        \\  "slots": [
        \\    {"slot": 0, "enabled": true, "alpha": 1.0, "rank": 2, "generation": 3, "dir": "slots/slot_0"},
        \\    {"slot": 1, "enabled": false, "alpha": 0.0, "rank": 0, "generation": 0, "dir": ""},
        \\    {"slot": 2, "enabled": false, "alpha": 0.0, "rank": 0, "generation": 0, "dir": ""},
        \\    {"slot": 3, "enabled": false, "alpha": 0.0, "rank": 0, "generation": 0, "dir": ""}
        \\  ]
        \\}
    ;
    var bm = try parseBankManifest(std.testing.allocator, bank_json);
    defer bm.deinit();
    try std.testing.expect(bm.slots[0].enabled);
    try std.testing.expectEqual(@as(u64, 3), bm.slots[0].generation);
    try std.testing.expectEqualStrings("slots/slot_0", bm.slots[0].dir);

    var ctl = try parseCaptureCtl(std.testing.allocator, "{\"req_id\":\"sw_1\",\"tail_k\":6}");
    defer ctl.deinit();
    try std.testing.expectEqualStrings("sw_1", ctl.req_id);
    try std.testing.expectEqual(@as(usize, 6), ctl.tail_k);

    const x = [_]f32{ 1.0, 2.0 };
    const y = [_]f32{ 3.0, 4.0, 5.0 };
    const bytes = try encodeTfcapBytes(std.testing.allocator, 0, 2, 6, &.{.{ .layer = 14, .site_id = 0, .rows_pooled = 6, .x_mean = &x, .y_mean = &y }});
    defer std.testing.allocator.free(bytes);
    try std.testing.expectEqualStrings(tfcap_magic, bytes[0..8]);
    try std.testing.expectEqual(@as(usize, 24 + 20 + 20), bytes.len);
}

test "parse gated ramp-hinge manifest with tp2 thresholds" {
    const gated_json =
        \\{
        \\  "schema_version": "universal-sidecar/v1",
        \\  "arch": "deepseek_v4_flash",
        \\  "dtype": "fp32",
        \\  "default_alpha": 1.0,
        \\  "max_rank": 2,
        \\  "alignment": 256,
        \\  "gate_mode": "ramp_hinge",
        \\  "safetensors_file": "sidecar.safetensors",
        \\  "alpha_file": "alpha.txt",
        \\  "targets": [
        \\    {
        \\      "layer": 14,
        \\      "site": "attn_out",
        \\      "u_tensor": "u",
        \\      "v_tensor": "v",
        \\      "d_out": 5120,
        \\      "d_in": 8192,
        \\      "rank": 2,
        \\      "gate_enabled": true,
        \\      "g_tensor": "g",
        \\      "gate_tau": [1.25, 1.5],
        \\      "gate_tau_tp2": [[0.5, 0.7], [0.75, 0.8]]
        \\    }
        \\  ]
        \\}
    ;
    var m = try parseManifest(std.testing.allocator, gated_json);
    defer m.deinit();
    try std.testing.expect(m.targets[0].gate_enabled);
    try std.testing.expectEqualStrings("g", m.targets[0].g_tensor.?);
    try std.testing.expectApproxEqAbs(@as(f32, 1.25), m.targets[0].gate_tau[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.5), m.targets[0].gate_tau[1], 1e-6);
    try std.testing.expect(m.targets[0].has_tau_tp2);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), m.targets[0].gate_tau_tp2[0][0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), m.targets[0].gate_tau_tp2[1][1], 1e-6);
}

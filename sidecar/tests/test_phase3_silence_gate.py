"""Unit tests for Phase 3 bounded ramp-hinge silence gates, TP=2 shard gates, and refusal-axis policy."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import selfwrite_surgeon as sw
import universal_sidecar as us


def _make_separable_data(
    rng: np.random.Generator,
    n_target: int = 24,
    n_steady: int = 32,
    d_in: int = 512,
    signal_scale: float = 1.8,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate separable target vs steady activations across both contiguous TP=2 halves."""
    direction = np.zeros(d_in, dtype=np.float64)
    direction[: d_in // 2] = rng.standard_normal(d_in // 2)
    direction[: d_in // 2] /= np.linalg.norm(direction[: d_in // 2])
    direction[d_in // 2 :] = rng.standard_normal(d_in // 2)
    direction[d_in // 2 :] /= np.linalg.norm(direction[d_in // 2 :])

    X_steady = rng.standard_normal((n_steady, d_in)) * 0.25
    X_target = rng.standard_normal((n_target, d_in)) * 0.25 + signal_scale * direction[None, :]
    return X_target, X_steady


def test_fit_silence_gate_world1_and_world2() -> None:
    rng = np.random.default_rng(2027)
    Xt, Xs = _make_separable_data(rng, n_target=24, n_steady=32, d_in=512, signal_scale=2.0)

    # World 1
    g1 = sw.fit_silence_gate_fp64(Xt, Xs, rank=2, world=1, silence_margin=0.25)
    assert g1["passed"] is True
    assert g1["G"].shape == (512, 2)
    assert len(g1["gate_tau"]) == 2
    assert g1["gate_tau_per_rank"] is None
    assert g1["steady_fire_rate"] == 0.0
    assert g1["max_steady_margin"] <= -0.25 + 1e-6
    assert g1["target_fire_rate"] >= 0.5
    assert g1["heldout_auc"] >= 0.9

    # Verify strict 0.0 firing on steady & clamped [0, 1] in FP32
    G1_32 = g1["G"].astype(np.float32)
    tau1_32 = np.asarray(g1["gate_tau"], dtype=np.float32)
    s_gate = np.clip(Xs.astype(np.float32) @ G1_32 - tau1_32[None, :], 0.0, 1.0)
    t_gate = np.clip(Xt.astype(np.float32) @ G1_32 - tau1_32[None, :], 0.0, 1.0)
    assert float(np.max(s_gate)) == 0.0
    assert float(np.mean(t_gate > 0.0)) >= 0.5

    # World 2 (contiguous TP=2 shard gates)
    g2 = sw.fit_silence_gate_fp64(Xt, Xs, rank=2, world=2, silence_margin=0.25)
    assert g2["passed"] is True
    assert g2["G"].shape == (512, 2)
    assert g2["gate_tau_per_rank"] is not None
    assert len(g2["gate_tau_per_rank"]) == 2
    assert g2["steady_fire_rate"] == 0.0
    assert g2["max_steady_margin"] <= -0.25 + 1e-6
    assert g2["target_fire_rate"] >= 0.5

    # Independently check each TP=2 rank shard in FP32
    G2_32 = g2["G"].astype(np.float32)
    for r_idx, (lo, hi) in enumerate(((0, 256), (256, 512))):
        tau_r = np.asarray(g2["gate_tau_per_rank"][r_idx], dtype=np.float32)
        sr = np.clip(Xs[:, lo:hi].astype(np.float32) @ G2_32[lo:hi, :] - tau_r[None, :], 0.0, 1.0)
        tr = np.clip(Xt[:, lo:hi].astype(np.float32) @ G2_32[lo:hi, :] - tau_r[None, :], 0.0, 1.0)
        assert float(np.max(sr)) == 0.0
        assert float(np.mean(tr > 0.0)) >= 0.5


def test_fit_silence_gate_fails_closed_on_gaussian_noise() -> None:
    rng = np.random.default_rng(999)
    Xt = rng.standard_normal((16, 512))
    Xs = rng.standard_normal((16, 512))

    for world in (1, 2):
        res = sw.fit_silence_gate_fp64(Xt, Xs, rank=2, world=world, silence_margin=0.25, min_heldout_auc=0.75)
        assert res["passed"] is False
        assert float(np.linalg.norm(res["G"])) == 0.0
        assert res["steady_fire_rate"] == 0.0
        assert res["target_fire_rate"] == 0.0


def test_gated_export_runtime_hook_and_frob_bound(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    d_out, d_in, rank = 64, 128, 2
    Xt, Xs = _make_separable_data(rng, n_target=20, n_steady=24, d_in=d_in, signal_scale=2.5)
    gate = sw.fit_silence_gate_fp64(Xt, Xs, rank=rank, world=1, silence_margin=0.25)
    assert gate["passed"] is True

    W = torch.randn(d_out, d_in, dtype=torch.float32)
    U_raw = torch.randn(d_out, rank, dtype=torch.float64)
    V_raw = torch.randn(d_in, rank, dtype=torch.float64) * 5.0  # force Frobenius cap
    spec = us.TargetSpec(
        layer=8,
        site="attn_out",
        weight_key="target",
        expected_shape=(d_out, d_in),
    )
    sc = us.build_layer_sidecar(spec, W, U_raw, V_raw, alpha_cap=1.0, max_rel_frob=0.05)
    sc.gate_enabled = True
    sc.G = torch.from_numpy(gate["G"].astype(np.float32))
    sc.gate_tau = gate["gate_tau"]

    out_dir = tmp_path / "gated_sc"
    manifest = us.export_flat_sidecar([sc], out_dir, arch="qwen4_moe", dtype="fp32", default_alpha=1.0)
    assert manifest["gate_mode"] == "ramp_hinge"
    assert manifest["targets"][0]["gate_enabled"] is True
    assert manifest["targets"][0]["g_tensor"] == "layers.8.attn_out.G_t"

    # Build tiny wrapper module matching weight_key="target"
    class TinyModel(nn.Module):
        def __init__(self, weight: torch.Tensor):
            super().__init__()
            self.target = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
            with torch.no_grad():
                self.target.weight.copy_(weight)

    model = TinyModel(W)
    x_steady = torch.from_numpy(Xs.astype(np.float32))
    x_target = torch.from_numpy(Xt.astype(np.float32))
    x_outlier = x_target * 100.0

    with torch.no_grad():
        y_steady_base = model.target(x_steady)
        y_target_base = model.target(x_target)
        y_outlier_base = model.target(x_outlier)

    mgr = us.SidecarRuntimeManager(model, out_dir, alpha=1.0)
    try:
        with torch.no_grad():
            y_steady_gated = model.target(x_steady)
            y_target_gated = model.target(x_target)
            y_outlier_gated = model.target(x_outlier)

        # Strictly zero collateral firing on steady prompts
        assert float(torch.max(torch.abs(y_steady_gated - y_steady_base)).item()) == 0.0
        # Exact nonzero delta on target prompts
        diff_t = y_target_gated - y_target_base
        assert float(torch.linalg.matrix_norm(diff_t, ord="fro").item()) > 1e-3
        # Exact equivalence to analytical formula on target
        g_t = torch.from_numpy(gate["G"].astype(np.float32))
        tau_t = torch.tensor(gate["gate_tau"], dtype=torch.float32)
        gv = torch.clamp(x_target @ g_t - tau_t, 0.0, 1.0)
        expected_delta = ((x_target @ sc.V) * gv) @ sc.U.T
        assert float(torch.max(torch.abs(diff_t - expected_delta)).item()) < 1e-5
        # Even at 100x outlier inputs, operator delta stays bounded by <= 0.05 * ||W||_F * ||x||
        w_frob = float(torch.linalg.matrix_norm(W, ord="fro").item())
        for i in range(x_outlier.shape[0]):
            d_norm = float(torch.linalg.vector_norm(y_outlier_gated[i] - y_outlier_base[i]).item())
            x_norm = float(torch.linalg.vector_norm(x_outlier[i]).item())
            assert d_norm <= (0.05 + 1e-5) * w_frob * x_norm
    finally:
        mgr.remove()


def test_load_protected_basis_include_refusal_policy(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    num_layers, d_out = 12, 64
    u_lang = rng.standard_normal(d_out)
    u_lang /= np.linalg.norm(u_lang)
    ref_dirs = rng.standard_normal((num_layers, d_out))
    # Make refusal orthogonal to u_lang for clear dimension checks
    ref_dirs = ref_dirs - np.outer(ref_dirs @ u_lang, u_lang)
    bank_path = tmp_path / "bank.safetensors"
    us.write_aligned_safetensors(
        bank_path,
        {
            "u_lang": torch.from_numpy(u_lang),
            "r_X_mean_clean": torch.from_numpy(ref_dirs),
        },
    )

    b_strict = us.load_protected_basis(bank_path, num_layers, d_out, refusal_start_layer=8, include_refusal=True)
    b_relax = us.load_protected_basis(bank_path, num_layers, d_out, refusal_start_layer=8, include_refusal=False)

    assert b_strict[10].shape == (d_out, 2)
    assert b_relax[10].shape == (d_out, 1)

    # Orthogonalizing against b_relax keeps u_lang strictly < 1e-12
    U_raw = torch.from_numpy(u_lang[:, None] + 0.5 * rng.standard_normal((d_out, 1)))
    U_orth, rec = us.orthogonalize_u_fp64(U_raw, protected=b_relax[10])
    assert rec["orth_max_cos"] < 1e-12
    cos_lang = float(torch.abs(torch.from_numpy(u_lang) @ U_orth[:, 0]).item())
    assert cos_lang < 1e-12


def test_solve_context_keyed_silence_gate_reject_and_bank_persist(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    d_out, d_in = 32, 64
    W = torch.randn(d_out, d_in, dtype=torch.float32)
    spec = us.TargetSpec(layer=10, site="shared_down", weight_key="layers.10.shared_down.weight", expected_shape=(d_out, d_in))

    # Noise steady vs target -> must gate off cleanly
    Xn_noise = rng.standard_normal((12, d_in))
    Xp_noise = Xn_noise + 0.05 * rng.standard_normal((12, d_in))
    Yn_noise = rng.standard_normal((12, d_out))
    Yp_noise = Yn_noise + 1.0 * np.ones((1, d_out))
    Xs_noise = rng.standard_normal((12, d_in))

    sc_rej, rec_rej = sw.solve_context_keyed_selfwrite(
        spec,
        W,
        Xp_noise,
        Yp_noise,
        Xn_noise,
        Yn_noise,
        protected=None,
        rank=2,
        X_steady=Xs_noise,
        use_silence_gate=True,
    )
    assert rec_rej["gated_active"] is False
    assert rec_rej["solver"] == "silence_gate_rejected"
    assert float(torch.linalg.matrix_norm(sc_rej.V, ord="fro").item()) == 0.0
    assert float(torch.linalg.matrix_norm(sc_rej.G, ord="fro").item()) == 0.0

    # Separable -> active + exported + persisted in bank.json
    Xt_sep, Xs_sep = _make_separable_data(rng, n_target=16, n_steady=20, d_in=d_in, signal_scale=2.5)
    u_sig = rng.standard_normal(d_out)
    u_sig /= np.linalg.norm(u_sig)
    Yn_sep = rng.standard_normal((16, d_out)) * 0.05
    Yp_sep = Yn_sep + 2.0 * u_sig[None, :]
    sc_ok, rec_ok = sw.solve_context_keyed_selfwrite(
        spec,
        W,
        Xt_sep + 0.01 * rng.standard_normal(Xt_sep.shape),
        Yp_sep,
        Xt_sep,
        Yn_sep,
        protected=None,
        rank=2,
        X_steady=Xs_sep,
        use_silence_gate=True,
    )
    assert rec_ok["gated_active"] is True
    assert rec_ok["steady_fire_rate"] == 0.0
    assert sc_ok.gate_enabled is True

    src_dir = tmp_path / "lib_sc"
    us.export_flat_sidecar([sc_ok], src_dir, arch="qwen4_moe", dtype="fp32", default_alpha=1.0)
    (src_dir / "surgical_receipt.json").write_text(
        json.dumps(
            {
                "gate_mode": "ramp_hinge",
                "active_target_count": 1,
                "steady_fire_rate": 0.0,
                "target_fire_rate": rec_ok["target_fire_rate"],
                "max_orth_cos": rec_ok["orth_max_cos"],
                "max_rel_frob": rec_ok["rel_frob"],
            }
        )
    )
    bank = us.SidecarBankManager(tmp_path / "bank", arch="qwen4_moe")
    bank.ensure_initialized()
    data = bank.load_slot(1, src_dir, name="math_gated", alpha=0.5, enabled=True)
    slot1 = data["slots"][1]
    assert slot1["gate_mode"] == "ramp_hinge"
    assert slot1["active_target_count"] == 1
    assert slot1["steady_fire_rate"] == 0.0
    assert slot1["target_fire_rate"] == pytest.approx(rec_ok["target_fire_rate"], abs=1e-6)

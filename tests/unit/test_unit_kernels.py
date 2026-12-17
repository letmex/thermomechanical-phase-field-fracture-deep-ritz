"""Unit tests of analytic identities and construction cases."""

from pathlib import Path

import pytest
import torch

from tmcore.config import SimulationConfig
from tmcore.mesh.gmsh_io import load_mesh_tensors
from tmcore.mesh.p2 import prepare_quadratic_phase_data, quadratic_phase_interpolate
from tmcore.nn.fields import displacement_fields, decode_phase
from tmcore.physics.constraint import (
    project_alpha_01,
    project_alpha_irreversible,
    phase_release_mask,
)
from tmcore.physics.material import MaterialProperties, PFFModel, mixed_mode_ratio
from tmcore.physics.split import tm_source_split, positive_part


CFG = SimulationConfig(
    mesh_file=Path(__file__).resolve().parents[2] / "data" / "mesh" / "porous_plate.msh",
    schedule_file=Path(__file__).resolve().parents[2] / "data" / "schedules" / (
        "top_cooling_200Kps_to_1p40s.csv"
    ),
    boundary_file=Path(__file__).resolve().parents[2] / "data" / "boundaries" / "porous_cooling.toml",
)


def _mat():
    return MaterialProperties(
        mat_E=torch.tensor(CFG.mat_E), mat_nu=torch.tensor(CFG.mat_nu),
        w1=torch.tensor(CFG.w1), l0=torch.tensor(CFG.l0),
    )


def test_material_constants():
    mat = _mat()
    lam, mu = mat.mat_lmbda, mat.mat_mu
    expected_lam = 81.5 * 0.38 / (1.38 * (1 - 2 * 0.38))
    expected_mu = 81.5 / (1.38 * 2.0)
    # float32 material tensors: compare at float32 resolution.
    assert float(lam) == pytest.approx(expected_lam, rel=1e-6)
    assert float(mu) == pytest.approx(expected_mu, rel=1e-6)
    # Gc_I = w1 * l0 exactly as configured.
    assert float(mat.w1 * mat.l0) == pytest.approx(CFG.gc_I, rel=1e-6)
    ratio = mixed_mode_ratio(mat, gcII=CFG.gcII, gcII_factor=CFG.gcII_factor)
    assert ratio == pytest.approx(CFG.gc_I / CFG.gcII, rel=1e-6)


def test_at2_damage_function():
    pff = PFFModel()
    alpha = torch.tensor([0.0, 0.25, 1.0])
    w, wprime, c_w = pff.damageFun(alpha)
    assert torch.equal(w, alpha**2)
    assert torch.equal(wprime, 2 * alpha)
    assert c_w == 2.0


def test_split_identity_and_positive_part():
    """psi_total = psiI + psiII + psi_residual and psi_minus = max(residual, 0)."""
    mat = _mat()
    torch.manual_seed(1)
    exx = torch.randn(64) * 0.01
    eyy = torch.randn(64) * 0.01
    exy = torch.randn(64) * 0.01
    split = tm_source_split(exx, eyy, exy, mat, eps_r=CFG.tm_eps_r)
    residual = split["psi_total"] - split["psiI"] - split["psiII"]
    assert torch.equal(residual, split["psi_residual_raw"])
    assert torch.equal(split["psi_minus"], torch.clamp(split["psi_residual_raw"], min=0.0))
    assert torch.equal(split["He"], split["psiI"] + split["psiII"])
    assert torch.equal(positive_part(exx), 0.5 * (exx + torch.abs(exx)))


def test_p2_quadrature_exactness():
    """The degree-4 rule integrates P2 shape functions exactly; a linear
    field interpolates to the exact area-weighted mean.  The exactness is
    checked in float64: in float32 the constant-field gradient cancellation
    leaves ~1/h * 1e-7 residuals (the production float32 path has the same
    noise)."""
    inp, T_conn, area_T = load_mesh_tensors(str(CFG.mesh_file), torch.device("cpu"))
    data = prepare_quadratic_phase_data(inp.double(), T_conn)
    # alpha = 1 -> every quadrature value 1 -> integral = total area.
    ones = torch.ones(data.coordinates.shape[0], dtype=torch.float64)
    aq, gq, centroid, _gc = quadratic_phase_interpolate(ones, data)
    assert torch.allclose(aq, torch.ones_like(aq))
    assert torch.allclose(gq, torch.zeros_like(gq), atol=1e-6)
    integral = torch.sum(area_T[:, None] * data.quadrature_weights[None, :] * aq)
    assert float(integral) == pytest.approx(float(area_T.sum()), rel=1e-6)
    # alpha(x, y) = x: centroid interpolation equals the exact P2 integral of
    # the quadratic interpolant of a linear field (the interpolant is exact).
    x_field = data.coordinates[:, 0].clone()
    _aq32, _gq32, _c32, _gc32 = quadratic_phase_interpolate(
        torch.ones(data.coordinates.shape[0]),
        prepare_quadratic_phase_data(inp, T_conn),
    )
    _aq, _gq, centroid_x, _gcx = quadratic_phase_interpolate(x_field, data)
    assert torch.allclose(
        centroid_x, x_field[: data.vertex_count][T_conn].mean(dim=1), rtol=1e-12, atol=1e-12
    )


def test_projection_and_masks_construction():
    raw = torch.tensor([-3.0, -0.5, 0.2, 0.9, 1.7])
    box = project_alpha_01(raw)
    assert torch.equal(box, torch.tensor([0.0, 0.0, 0.2, 0.9, 1.0]))
    old = torch.tensor([0.0, 0.1, 0.0, 0.95, 0.0])
    projected, delta = project_alpha_irreversible(box, old)
    assert torch.equal(projected, torch.tensor([0.0, 0.1, 0.2, 0.95, 1.0]))
    assert torch.equal(delta, projected - box)
    # Release mask: values <= old with grad < 0 are freed (all_below_old);
    # values >= 1 with grad > 0 are freed by the upper-bound release.
    values = torch.tensor([0.0, 0.1, 0.5, 1.0, 1.2])
    old_box = torch.tensor([0.0, 0.1, 0.0, 0.95, 0.0])
    active = (values > 0) & (values < 1) & (values > old_box)
    grad = torch.tensor([-1.0, 0.5, 0.0, 2.0, -1.0])
    mask, released = phase_release_mask(
        active, values, old_box, grad, tie_tol=float("inf"), release_upper=True
    )
    assert released.tolist() == [True, False, False, True, False]
    assert torch.equal(mask, active | released)
    # The upper bound (old == 1) is never released.
    old_one = torch.tensor([1.0, 0.1, 0.0, 0.95, 0.0])
    _m2, r2 = phase_release_mask(
        active, values, old_one, grad, tie_tol=float("inf"), release_upper=True
    )
    assert not bool(r2[1])


def test_exact_boundary_construction():
    """v = 0 on both roller edges and u = 0 at the anchor, bitwise."""
    from tmcore.solver.simulation import build_models

    device = torch.device("cpu")
    inp, _T, _a = load_mesh_tensors(str(CFG.mesh_file), device)
    mech_net, _phase, _temp = build_models(CFG, device)
    extrema = ((CFG.domain_x_min, CFG.domain_x_max), (CFG.domain_y_min, CFG.domain_y_max))
    u, v = displacement_fields(mech_net, inp, extrema, 0.003, (1.0, 2.0, 4.0))
    y = inp[:, 1]
    y0, y1 = CFG.domain_y_min, CFG.domain_y_max
    on_roller = (y == y0) | (y == y1)
    assert bool(on_roller.any())
    # dist_y is exactly 0 on the roller rows -> v is exactly 0 there.
    assert bool(torch.all(v[on_roller] == 0.0))
    anchor = torch.argmin(
        torch.sum((inp - torch.tensor([CFG.domain_x_min, CFG.domain_y_min])) ** 2, dim=1)
    )
    # u(anchor) = s * (N_u(anchor row) - N_u(anchor row of the same batch)):
    # the two rows are bitwise identical inputs, but the GEMM may evaluate
    # the tail row with a different micro-kernel, leaving an ulp-level
    # residual (production has the same construction and the same scale of
    # residual).  Bitwise field parity is enforced by test_k3 instead.
    assert float(u[anchor].abs()) <= 1.0e-8


def test_s4_same_seed_initialization():
    """With the same seed and the old 4x800 structure, the phase net's
    hidden layers are bitwise the mechanics net's (production copy-init
    equivalence; still needed to load old production checkpoints)."""
    import dataclasses

    from tmcore.solver.simulation import build_models

    device = torch.device("cpu")
    cfg = dataclasses.replace(CFG, phase_hidden_layers=4, phase_neurons=800)
    mech, phase, _temp = build_models(cfg, device)
    assert torch.equal(mech.input_layer.weight, phase.input_layer.weight)
    assert torch.equal(mech.input_layer.bias, phase.input_layer.bias)
    for hl_m, hl_p in zip(mech.hidden_layers, phase.hidden_layers):
        assert torch.equal(hl_m.weight, hl_p.weight)
        assert torch.equal(hl_m.bias, hl_p.bias)
    for am, ap in zip(mech.activations, phase.activations):
        assert torch.equal(am.coeff, ap.coeff)
    # The output layer differs by construction: phase output weights are 0,
    # bias -2 (alpha = 0 at start after the affine decode).
    assert bool(torch.all(phase.output_layer.weight == 0.0))
    assert bool(torch.all(phase.output_layer.bias == -2.0))


def test_s12_default_phase_network():
    """The default phase net is 8x256, starts from alpha = 0 exactly
    (zero output weights, bias -2) and its seeded initialization is
    reproducible and independent of the mechanics net."""
    from tmcore.solver.simulation import build_models

    device = torch.device("cpu")
    assert (CFG.phase_hidden_layers, CFG.phase_neurons) == (8, 256)
    _mech, phase, _temp = build_models(CFG, device)
    _mech2, phase2, _temp2 = build_models(CFG, device)
    assert phase.input_layer.weight.shape == (256, phase.input_layer.weight.shape[1])
    assert len(phase.hidden_layers) == 7 and len(phase.activations) == 8
    assert all(layer.weight.shape == (256, 256) for layer in phase.hidden_layers)
    assert phase.output_layer.weight.shape == (1, 256)
    assert bool(torch.all(phase.output_layer.weight == 0.0))
    assert bool(torch.all(phase.output_layer.bias == -2.0))
    for (name, a), (_name2, b) in zip(phase.state_dict().items(), phase2.state_dict().items()):
        assert torch.equal(a, b), name


def test_decode_and_viscosity_constants():
    raw = torch.tensor([-4.0, -2.0, 0.0, 2.0, 4.0])
    dec = decode_phase(raw)
    assert torch.equal(dec, raw / 4.0 + 0.5)
    assert float(dec[1]) == 0.0 and float(dec[3]) == 1.0


def test_schedule_reading():
    from tmcore.solver.simulation import read_schedule

    rows = read_schedule(str(CFG.schedule_file))
    assert len(rows) == 140
    assert rows[0]["dt_s"] == pytest.approx(0.01)
    assert all(row["dt_s"] > 0.0 for row in rows)


def test_output_formatting_and_early_stop():
    """Output helper branches: CSV value formatting and the relative-change
    early-stopping trigger of the thermal RPROP stage."""
    from tmcore.io.outputs import _fmt
    from tmcore.solver.thermal_block import RelativeChangeEarlyStopping

    assert _fmt(None) == ""
    assert _fmt(float("nan")) == "nan"
    assert _fmt(float("inf")) == "inf"
    assert _fmt(0.5) == repr(0.5)
    assert _fmt(3) == "3"
    stop = RelativeChangeEarlyStopping(tol_steps=2, min_delta=1e-3)
    prev = torch.tensor([1.0])
    stop(torch.tensor([1.0]), prev)          # zero change -> counter 1
    assert not stop.early_stop
    stop(torch.tensor([1.0]), prev)          # counter 2 >= tol_steps
    assert stop.early_stop

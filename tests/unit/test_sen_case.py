"""W4 tests: SEN boundary exactness and the energy-conjugate top reaction."""

from pathlib import Path

import pytest
import torch

from tmcore.config import SimulationConfig
from tmcore.mesh.gmsh_io import load_mesh_tensors
from tmcore.nn.fields import displacement_fields
from tmcore.physics.material import MaterialProperties
from tmcore.physics.reaction import top_reaction_kN_per_mm

ROOT = Path(__file__).resolve().parents[2]
CFG = SimulationConfig(
    mesh_file=ROOT / "data" / "mesh" / "sen.msh",
    schedule_file=ROOT / "data" / "schedules" / "sen_cooling_200Kps_to_1p10s.csv",
    boundary_file=ROOT / "data" / "boundaries" / "sen_cooling.toml",
)


def _sen_models(device):
    from tmcore.solver.simulation import build_models

    return build_models(CFG, device)


def _sen_mesh(device):
    return load_mesh_tensors(str(CFG.mesh_file), device)


@pytest.mark.parametrize("delta", [0.0, 1.0e-5, 6.0e-5])
def test_sen_boundary_exactness(delta):
    """v(y0) = 0 bitwise; v(y1) = Delta to float32 exactness; u(anchor) = 0."""
    device = torch.device("cpu")
    inp, _T, _a = _sen_mesh(device)
    mech, _phase, _temp = _sen_models(device)
    u, v = displacement_fields(
        mech, inp, CFG.domain_extrema, 0.003, (1.0, 2.0, 4.0),
        top_displacement_mm=delta,
    )
    y = inp[:, 1]
    y0, y1 = CFG.domain_y_min, CFG.domain_y_max
    assert bool(torch.all(v[y == y0] == 0.0))
    top = y == y1
    assert bool(top.any())
    expected = delta * (y[top] - y0) / (y1 - y0)
    assert float((v[top] - expected).abs().max()) <= 1e-15 * max(abs(delta), 1e-30) \
        or float((v[top] - expected).abs().max()) == 0.0
    anchor = torch.argmin(
        torch.sum((inp - torch.tensor([CFG.domain_x_min, CFG.domain_y_min])) ** 2, dim=1)
    )
    assert float(u[anchor].abs()) <= 1.0e-8


def test_porous_case_lift_is_bitwise_neutral():
    """With Delta = 0 the lift term must not change the porous fields at all."""
    device = torch.device("cpu")
    inp, _T, _a = _sen_mesh(device)
    mech, _phase, _temp = _sen_models(device)
    u_old, v_old = displacement_fields(
        mech, inp, CFG.domain_extrema, 0.002, (1.0, 2.0, 4.0),
    )
    u_new, v_new = displacement_fields(
        mech, inp, CFG.domain_extrema, 0.002, (1.0, 2.0, 4.0),
        top_displacement_mm=0.0,
    )
    assert torch.equal(u_old, u_new) and torch.equal(v_old, v_new)


def test_top_reaction_matches_finite_difference():
    """The autograd reaction equals a central finite difference of E_el.

    Run in float64: a float32 finite difference drowns in cancellation noise
    at the displacement magnitudes of this problem.
    """
    device = torch.device("cpu")
    inp, T_conn, area_T = _sen_mesh(device)
    mech, _phase, _temp = _sen_models(device)
    data = _p2(inp, T_conn)
    matprop = MaterialProperties(
        mat_E=torch.tensor(CFG.mat_E), mat_nu=torch.tensor(CFG.mat_nu),
        w1=torch.tensor(CFG.w1), l0=torch.tensor(CFG.l0),
    )
    # float64 views of everything the energy touches.
    inp = inp.double()
    area_T = area_T.double()
    data = data.to_float64()
    matprop = MaterialProperties(
        mat_E=matprop.mat_E.double(), mat_nu=matprop.mat_nu.double(),
        w1=matprop.w1.double(), l0=matprop.l0.double(),
    )
    mech = mech.double()
    scale, delta = 0.003, 1.0e-5
    u, v = displacement_fields(
        mech, inp, CFG.domain_extrema, scale, (1.0, 2.0, 4.0),
        top_displacement_mm=delta,
    )
    y_max = float(inp[:, 1].max())
    top = torch.nonzero(inp[:, 1] == y_max, as_tuple=False).reshape(-1)
    kwargs = dict(
        area_elem=area_T, T_conn=T_conn, data=data,
        alpha_quadratic=torch.zeros(data.coordinates.shape[0], dtype=torch.float64),
        alpha_old_quadratic=torch.zeros(data.coordinates.shape[0], dtype=torch.float64),
        thermal_temperature=torch.full((inp.shape[0],), CFG.thermal_Tref,
                                       dtype=torch.float64),
        thermal_alpha_T=CFG.thermal_alpha_T, thermal_Tref=CFG.thermal_Tref,
        matprop=matprop, tm_eps_r=CFG.tm_eps_r, eta_residual=CFG.eta_residual,
        split_mode=CFG.split_mode,
        thermal_strain=CFG.thermal_strain_mode,
    )
    reaction = top_reaction_kN_per_mm(inp, u, v, top_nodes=top, **kwargs)

    def energy_with(v_shift):
        _u, vv = displacement_fields(
            mech, inp, CFG.domain_extrema, scale, (1.0, 2.0, 4.0),
            top_displacement_mm=delta,
        )
        vv = vv.clone()
        vv[top] = vv[top] + v_shift
        from tmcore.physics.elastic import mechanics_elastic_energy

        return mechanics_elastic_energy(
            inp, u, vv, **kwargs,
        )

    h = 1.0e-9
    fd = (float(energy_with(+h)) - float(energy_with(-h))) / (2.0 * h)
    assert float(reaction) == pytest.approx(fd, rel=1e-6)


def _p2(inp, T_conn):
    from tmcore.mesh.p2 import prepare_quadratic_phase_data

    return prepare_quadratic_phase_data(inp, T_conn)

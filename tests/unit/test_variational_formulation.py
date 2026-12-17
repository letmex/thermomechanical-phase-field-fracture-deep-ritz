"""The variational formulation (SimulationConfig.formulation = "variational").

No history field: the phase block is driven by the
current released energy psiI + psiII (weight 1), irreversibility is only
alpha >= alpha_old, and the thermal strain of the mechanics energy is the
element mean, so that both blocks minimise one total energy.  These tests pin

- the exact identity behind that claim: the element drive of the phase
  energy is the g(alpha) term of the mechanics energy (float64, roundoff);
  with the quadrature thermal strain of the history formulation the identity
  fails, which shows the test is sensitive;
- the drive refresh and the accelerator carry no history (floor 0, weight 1);
- the FE residual is the gradient of the same energy (element thermal strain);
- the lagged FE scheme and inconsistent configurations are rejected.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from tmcore.config import SimulationConfig, check_physical_consistency
from tmcore.mesh.p2 import prepare_quadratic_phase_data
from tmcore.physics.elastic import mechanics_elastic_energy
from tmcore.physics.history import HistoryState, psi_split_from_displacement
from tmcore.physics.material import MaterialProperties, PFFModel
from tmcore.physics.phase import quadratic_phase_history_energy
from tmcore.solver.accelerator import DriveAccelerator
from tmcore.solver.am_step import _refresh_drive
from verification.fem.mechanics import FEMech
from verification.fem.schemes import ChainContext, lagged_step

TREF = 533.15
ALPHA_T = 1.7e-5


def _mesh():
    """Four float64 triangles around an interior vertex (mm), P2 phase data."""
    xy = torch.tensor([[0., 0.], [.01, 0.], [.01, .01], [0., .01], [.004, .006]],
                      dtype=torch.float64)
    conn = torch.tensor([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    x, y = xy[:, 0], xy[:, 1]
    area = 0.5 * torch.abs((x[conn[:, 1]] - x[conn[:, 0]]) * (y[conn[:, 2]] - y[conn[:, 0]])
                           - (x[conn[:, 2]] - x[conn[:, 0]]) * (y[conn[:, 1]] - y[conn[:, 0]]))
    return xy, conn, area, prepare_quadratic_phase_data(xy, conn)


def _material():
    return MaterialProperties(mat_E=torch.tensor(117.0, dtype=torch.float64),
                              mat_nu=torch.tensor(0.33, dtype=torch.float64),
                              w1=torch.tensor(0.015, dtype=torch.float64),
                              l0=torch.tensor(1.5e-4, dtype=torch.float64))


def _state():
    """Displacement with tension and shear, strongly non-uniform temperature."""
    xy, conn, area, data = _mesh()
    u = torch.tensor([0., 2.0e-5, 3.0e-5, 1.0e-5, 1.2e-5], dtype=torch.float64)
    v = torch.tensor([0., -1.0e-5, 2.5e-5, 3.0e-5, 1.5e-5], dtype=torch.float64)
    temperature = torch.tensor([380., 450., 520., 400., 470.], dtype=torch.float64)
    return xy, conn, area, data, u, v, temperature


def _mechanics(alpha, thermal_strain):
    xy, conn, area, data, u, v, temperature = _state()
    zeros = torch.zeros(data.coordinates.shape[0], dtype=torch.float64)
    return mechanics_elastic_energy(xy, u, v, area, conn, data, alpha, zeros, temperature,
                                    ALPHA_T, TREF, _material(), 1.0e-5, 1.0e-5,
                                    split_mode="voldev", thermal_strain=thermal_strain)


def _phase(alpha, drive):
    _xy, _conn, area, data, _u, _v, _t = _state()
    zeros_elem = torch.zeros_like(area)
    return quadratic_phase_history_energy(
        alpha, zeros_elem, zeros_elem, _material(), PFFModel(), area, data,
        eta_residual=1.0e-5, gcII=1.0, gcII_factor=1.0,
        alpha_old_quadratic=torch.zeros_like(alpha), phase_viscous_etaPF=0.0,
        phase_viscous_dt_s=1.0, drive=drive)


def _drive():
    xy, conn, area, _data, u, v, temperature = _state()
    split = psi_split_from_displacement(xy, u, v, area, conn, _material(), temperature,
                                        TREF, ALPHA_T, 1.0e-5, split_mode="voldev")
    return (split["psiI"] + split["psiII"]).reshape(-1)


@pytest.mark.parametrize("thermal_strain, exact", [("element", True), ("quadrature", False)])
def test_phase_drive_is_the_degradation_term_of_the_mechanics_energy(thermal_strain, exact):
    """E_mech(a1) - E_mech(a2) = sum A w (g(a1) - g(a2)) * drive, the phase-energy part."""
    _xy, _conn, _area, data, _u, _v, _t = _state()
    n = data.coordinates.shape[0]
    alpha1 = torch.linspace(0.05, 0.85, n, dtype=torch.float64)
    alpha2 = torch.linspace(0.6, 0.0, n, dtype=torch.float64) ** 2
    drive = _drive()
    zero = torch.zeros_like(drive)
    mechanics_change = _mechanics(alpha1, thermal_strain) - _mechanics(alpha2, thermal_strain)
    phase_change = ((_phase(alpha1, drive) - _phase(alpha1, zero))
                    - (_phase(alpha2, drive) - _phase(alpha2, zero)))
    mismatch = abs(float(mechanics_change - phase_change)) / abs(float(phase_change))
    if exact:
        assert mismatch <= 1.0e-12
    else:
        assert mismatch > 1.0e-4          # the identity really needs the P0 thermal strain


def test_refresh_drive_has_no_memory_in_the_variational_formulation():
    big = torch.full((4,), 10.0)
    history = HistoryState(HI=big, HII=big, He=big + big, alpha_old=torch.zeros(5),
                           alpha_old_quadratic=torch.zeros(13))
    split = {"psiI": torch.full((4,), 1.0), "psiII": torch.full((4,), 2.0)}
    current = _refresh_drive(history, split, ratio=1.5, variational=True)
    assert torch.equal(current["HI"], split["psiI"]) and torch.equal(current["HII"], split["psiII"])
    assert torch.equal(current["He"], torch.full((4,), 3.0))
    legacy = _refresh_drive(history, split, ratio=1.5, variational=False)
    assert torch.equal(legacy["He"], torch.full((4,), 25.0))


def test_variational_accelerator_has_floor_zero_and_weight_one():
    history = HistoryState(HI=torch.full((4,), 5.0), HII=torch.full((4,), 5.0),
                           He=torch.full((4,), 10.0), alpha_old=torch.zeros(5),
                           alpha_old_quadratic=torch.zeros(13))
    area = torch.full((4,), 0.25)
    material = MaterialProperties(torch.tensor(117.0), torch.tensor(0.33),
                                  w1=torch.tensor(0.015), l0=torch.tensor(1.5e-4))
    accelerator = DriveAccelerator(history, area, material, 1.0e-6, 0.5, variational=True)
    assert accelerator.ratio == 1.0
    assert torch.equal(accelerator.h_lo, torch.zeros(8, dtype=torch.float64))
    refreshed = {"HI": torch.full((4,), 1.0), "HII": torch.full((4,), 2.0)}
    drive = accelerator.phase_history(refreshed)        # first call: the refreshed drive itself
    assert torch.equal(drive["He"], torch.full((4,), 3.0))
    legacy = DriveAccelerator(history, area, material, 1.0e-6, 0.5)
    assert torch.equal(legacy.h_lo, torch.full((8,), 5.0, dtype=torch.float64))


@pytest.mark.parametrize("thermal_strain", ["element", "quadrature"])
def test_fe_residual_is_the_gradient_of_the_shared_energy(thermal_strain):
    """The FE reference solves the equilibrium of the same mechanics energy."""
    xy, conn, area, data, u, v, temperature = _state()
    U = torch.stack([u, v], dim=1).requires_grad_(True)
    alpha = torch.linspace(0.0, 0.4, data.coordinates.shape[0], dtype=torch.float64)
    energy = mechanics_elastic_energy(xy, U[:, 0], U[:, 1], area, conn, data, alpha, alpha,
                                      temperature, ALPHA_T, TREF, _material(), 1.0e-5, 1.0e-5,
                                      split_mode="voldev", thermal_strain=thermal_strain)
    expected = torch.autograd.grad(energy, U)[0].reshape(-1)
    fe = FEMech(xy, conn, area, data, alpha, temperature, _material(), eta_residual=1.0e-5,
                eps_r=1.0e-5, thermal_alpha_T=ALPHA_T, thermal_Tref=TREF,
                split_mode="voldev", thermal_strain=thermal_strain)
    torch.testing.assert_close(fe.residual(U.detach()), expected, rtol=1.0e-12, atol=1.0e-18)


def test_lagged_scheme_rejects_the_variational_formulation():
    xy, conn, area, data, *_rest = _state()
    ctx = ChainContext(xy, conn, area, data, _material(), 2.25e-6, 1.0, 1.0e-5, 1.0e-5,
                       ALPHA_T, TREF, 1.0e-10, 0.01, np.array([0, 1]), np.array([2, 3]), 0,
                       split_mode="voldev", formulation="variational")
    assert ctx.ratio == 1.0 and ctx.thermal_strain == "element"
    with pytest.raises(ValueError, match="history formulation only"):
        lagged_step(ctx, np.zeros(data.coordinates.shape[0]),
                    (torch.zeros(4, dtype=torch.float64),) * 2, torch.full((5,), TREF), None)


def _variational_config(**changes):
    cfg = SimulationConfig(mesh_file=Path("m.msh"), schedule_file=Path("s.csv"),
                           boundary_file=Path("b.toml"), split_mode="voldev",
                           formulation="variational", gcII=2.4e-6, gcII_factor=1.0)
    return replace(cfg, **changes)


def test_variational_configuration_constraints():
    check_physical_consistency(_variational_config())
    assert _variational_config().thermal_strain_mode == "element"
    assert replace(_variational_config(), formulation="history").thermal_strain_mode == "quadrature"
    for changes, message in (({"split_mode": "tm_source"}, "voldev"),
                             ({"gcII": 1.5e-6, "gcII_factor": 0.625}, "gcII must equal"),
                             ({"chi_strength": 0.6131}, "chi_strength cannot"),
                             ({"formulation": "hybrid"}, "unknown formulation")):
        with pytest.raises(ValueError, match=message):
            check_physical_consistency(_variational_config(**changes))

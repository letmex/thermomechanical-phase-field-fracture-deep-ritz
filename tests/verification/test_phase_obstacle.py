"""Independent known-optimum and energy-gradient tests for the FE obstacle.

The PDAS tests prescribe exact active-set KKT solutions of coupled positive
definite quadratics.  The assembly test differentiates the actual P2 energy
by central finite differences, so it checks signs, coefficients and shared
midpoint assembly independently of the sparse-matrix implementation.
"""

import numpy as np
import pytest
import scipy.sparse as sp
import torch

from tmcore.mesh.p2 import prepare_quadratic_phase_data
from tmcore.physics.material import MaterialProperties, PFFModel
from tmcore.physics.phase import quadratic_phase_history_energy
from verification.fem.phase import assemble_quadratic, solve_obstacle, solve_obstacle_classic


@pytest.mark.parametrize("solver", [solve_obstacle, solve_obstacle_classic])
@pytest.mark.parametrize("case", ["interior", "all_bounds", "mixed", "irreversible"])
def test_pdas_known_coupled_bound_optimum(solver, case):
    """Both solvers recover independently constructed exact KKT solutions."""
    matrix = np.array([[4.0, 0.7, 0.2], [0.7, 3.0, 0.4], [0.2, 0.4, 2.0]])
    lower = np.zeros(3)
    upper = np.ones(3)
    if case == "interior":
        exact, multiplier = np.array([0.2, 0.5, 0.8]), np.zeros(3)
    elif case == "all_bounds":
        exact, multiplier = np.array([0.0, 1.0, 0.0]), np.array([0.8, -0.6, 0.5])
    elif case == "mixed":
        exact, multiplier = np.array([0.0, 0.45, 1.0]), np.array([0.5, 0.0, -0.4])
    else:
        lower = np.array([0.25, 0.15, 0.05])
        exact, multiplier = np.array([0.25, 0.55, 1.0]), np.array([0.9, 0.0, -0.7])
    # K*exact-f = multiplier: nonnegative at a lower bound, zero in
    # the interior, nonpositive at an upper bound.  Strict SPD gives uniqueness.
    load = matrix @ exact - multiplier
    initial = np.array([1.5, -0.3, 0.4])
    result = solver(sp.csr_matrix(matrix), load, lower, upper, initial)
    solution, _iterations, reported_kkt = result[:3]
    assert np.all(solution >= lower) and np.all(solution <= upper)
    assert np.max(np.abs(solution - exact)) <= 1e-10
    gradient = matrix @ solution - load
    projected = np.clip(solution - gradient / np.diag(matrix), lower, upper)
    independently_computed_kkt = np.max(np.abs(projected - solution))
    assert independently_computed_kkt <= 1e-9
    assert reported_kkt == pytest.approx(independently_computed_kkt, abs=1e-14)


def test_classic_limit_fallback_preserves_exact_kkt_solution():
    """An insufficient PDAS budget still needs a feasible accurate fallback."""
    matrix = sp.csr_matrix([[4.0, 1.1, 0.3], [1.1, 3.0, 0.2], [0.3, 0.2, 2.0]])
    exact = np.array([0.0, 0.4, 1.0])
    load = matrix @ exact - np.array([0.4, 0.0, -0.8])
    result = solve_obstacle_classic(matrix, load, np.zeros(3), np.ones(3),
                                    np.array([0.7, 0.2, 0.3]), max_iter=1)
    assert np.max(np.abs(result[0] - exact)) <= 1e-9
    assert result[2] <= 1e-9


def test_p2_quadratic_assembly_gradient_matches_core_energy_finite_difference():
    """Drive, fracture and viscosity use the same P2 energy coefficients."""
    dtype = torch.float64
    xy = torch.tensor([[0., 0.], [1., 0.], [1., 1.], [0., 1.]], dtype=dtype)
    triangles = torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.long)
    data = prepare_quadratic_phase_data(xy, triangles)
    area = torch.tensor([0.5, 0.5], dtype=dtype)
    drive = np.array([0.08, 0.13])
    old = np.linspace(0.05, 0.12, len(data.coordinates))
    candidate = np.linspace(0.3, 0.65, len(data.coordinates))
    mat = MaterialProperties(mat_E=torch.tensor(10.0, dtype=dtype),
                             mat_nu=torch.tensor(0.2, dtype=dtype),
                             w1=torch.tensor(0.5, dtype=dtype),
                             l0=torch.tensor(0.13, dtype=dtype))
    c_visc, dt = 0.17, 0.4
    matrix, load = assemble_quadratic(data, area.numpy(), drive, 0.25, 0.13, c_visc, old)

    def energy(values):
        return float(quadratic_phase_history_energy(
            torch.tensor(values, dtype=dtype), torch.tensor(drive, dtype=dtype),
            torch.zeros(2, dtype=dtype), mat, PFFModel(), area, data,
            eta_residual=1e-5, gcII=float(mat.w1 * mat.l0), gcII_factor=1.0,
            alpha_old_quadratic=torch.tensor(old, dtype=dtype),
            phase_viscous_etaPF=c_visc * dt, phase_viscous_dt_s=dt))

    h = 1e-6
    finite_difference = np.zeros_like(candidate)
    for index in range(len(candidate)):
        plus, minus = candidate.copy(), candidate.copy()
        plus[index] += h
        minus[index] -= h
        finite_difference[index] = (energy(plus) - energy(minus)) / (2 * h)
    expected = matrix @ candidate - load
    assert np.max(np.abs(expected - finite_difference)) <= 1e-8 * max(np.max(np.abs(expected)), 1e-12)
    assert np.max(np.abs((matrix - matrix.T).data)) <= 1e-14 if (matrix - matrix.T).nnz else True
    assert np.min(np.linalg.eigvalsh(matrix.toarray())) > 0.0

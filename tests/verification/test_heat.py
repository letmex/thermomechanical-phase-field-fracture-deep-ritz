"""Verification tests for the P1 backward-Euler heat reference solver."""

import numpy as np

from verification.fem.heat import P1HeatSolver, assemble_heat_system


def _square_solver():
    # Two CCW unit-mm triangles form a square.  The explicit boundary map is
    # the same shape returned by the Gmsh parser used by the verification code.
    coordinates = np.array(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64
    )
    connectivity = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    boundary = {
        1: [(0, 1)], 2: [(1, 2)], 3: [(2, 3)], 4: [(3, 0)]
    }
    return P1HeatSolver(
        coordinates, connectivity, thermal_k0_W_per_mK=1.0,
        thermal_rho_kg_per_m3=1.0, thermal_c_J_per_kgK=1.0,
        line_edges_by_entity=boundary,
    )


def test_linear_dirichlet_field_is_reproduced():
    """A P1 linear profile is exact when both horizontal sides are fixed."""
    solver = _square_solver()
    result = solver.step(
        np.zeros(4), 1.0,
        dirichlet={0: 0.0, 1: 0.0, 2: 1.0, 3: 1.0},
    )
    np.testing.assert_array_equal(result, [0.0, 0.0, 1.0, 1.0])


def test_storage_uses_element_mean_convention():
    """A constant previous field remains constant without boundary forcing."""
    solver = _square_solver()
    result = solver.step(np.full(4, 7.5), 0.2, dirichlet={0: 7.5})
    np.testing.assert_allclose(result, 7.5, rtol=0.0, atol=2.0e-13)


def test_flux_and_source_have_the_expected_sign_and_units():
    """Inward flux and volumetric source enter the right-hand side positively."""
    solver = _square_solver()
    matrix, rhs = solver.assemble(
        np.zeros(4), 1.0, heat_flux={1: 2.0}, heat_source=3.0
    )
    # Entity 1 is one unit-mm segment.  Its inward q contribution is
    # q * (1e-3 m) / 2 at each endpoint; the source is Q*A_m2/3 per vertex.
    expected = np.array([1.001e-3, 1.0005e-3, 1.0e-6, 0.5e-6])
    np.testing.assert_allclose(rhs, expected, rtol=0.0, atol=1.0e-15)
    assert matrix.shape == (4, 4)


def test_convection_adds_line_mass_and_load():
    """The Robin term is the exact two-node line integral for P1 traces."""
    solver = _square_solver()
    matrix, rhs = assemble_heat_system(
        solver.coordinates, solver.connectivity, np.zeros(4), 1.0,
        thermal_k0_W_per_mK=1.0, thermal_rho_kg_per_m3=1.0,
        thermal_c_J_per_kgK=1.0, line_edges_by_entity=solver.line_edges_by_entity,
        convection={1: (100.0, 4.0)},
    )
    # The bottom edge has length 1e-3 m and contributes h*L/6*[2,1;1,2].
    expected = 100.0 * 1.0e-3 / 6.0
    # Include the tiny default conductivity residual in the diagonal.
    baseline_diag = 1.0 + 1.0e-5 + 1.0e-6 / 9.0
    np.testing.assert_allclose(matrix[0, 0], baseline_diag + 2.0 * expected,
                               rtol=0.0, atol=1.0e-14)
    np.testing.assert_allclose(matrix[0, 1], -0.5 * (1.0 + 1.0e-5)
                               + 0.5e-6 / 9.0 + expected,
                               rtol=0.0, atol=1.0e-14)
    np.testing.assert_allclose(rhs[:2], [0.2, 0.2], rtol=0.0, atol=1.0e-14)


def test_damage_reduces_conductivity_without_changing_storage():
    """Element damage uses the additive residual conductivity convention."""
    solver = _square_solver()
    matrix_0, _ = solver.assemble(np.zeros(4), 1.0, alpha=np.zeros(2))
    matrix_1, _ = solver.assemble(np.zeros(4), 1.0, alpha=np.ones(2))
    assert np.all(np.diag(matrix_1.toarray()) < np.diag(matrix_0.toarray()))

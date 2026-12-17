"""Physical-data validation and supported boundary inputs of the heat oracle.

The tests use a two-element square and analytic data equivalence.  Invalid
geometry, conflicting essential values and singular solves must fail instead
of becoming an apparently valid reference temperature.
"""

import numpy as np
import pytest
import torch

from verification.fem.heat import (
    P1HeatSolver,
    assemble_heat_system,
    element_conductivity,
    solve_heat_step,
)


XY = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
CONN = np.array([[0, 1, 2], [0, 2, 3]])
PREVIOUS = np.full(4, 300.0)


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"coordinates": np.zeros((4, 3))}, "coordinates must"),
        ({"connectivity": np.array([[0, 1]])}, "coordinates must"),
        ({"connectivity": np.array([[0, 1, 4]])}, "invalid node index"),
        ({"connectivity": np.array([[0, 2, 1]])}, "counter-clockwise"),
        ({"previous_temperature_K": np.zeros(3)}, "one value per node"),
        ({"time_step_s": 0.0}, "time_step_s must"),
        ({"time_step_s": float("nan")}, "time_step_s must"),
        ({"area_elem_mm2": [0.5]}, "one value per element"),
        ({"area_elem_mm2": [0.5, -0.5]}, "positive finite"),
        ({"heat_source": [1.0, 2.0, 3.0]}, "scalar or one value per element"),
        ({"alpha": [0.1, 0.2, 0.3]}, "one value per element or P1 node"),
        ({"line_edges_by_entity": {1: [(0, 1, 2)]}}, "must contain two nodes"),
        ({"line_edges_by_entity": {1: [(0, 0)]}}, "zero-length boundary"),
        ({"line_edges_by_entity": {1: [(0, 1)]}, "convection": {1: {"T_inf_K": 300.0}}},
         "requires h and T_inf"),
        ({"line_edges_by_entity": {1: [(0, 1)]}, "convection": {1: [100.0]}},
         r"requires \(h, T_inf\)"),
        ({"line_edges_by_entity": {1: [(0, 1)]}, "convection": {1: 100.0}},
         r"requires \(h, T_inf\)"),
    ],
)
def test_heat_assembly_rejects_invalid_physical_data(overrides, message):
    """Reject malformed problem data at the FE boundary rather than solving it."""
    inputs = dict(coordinates=XY, connectivity=CONN,
                  previous_temperature_K=PREVIOUS, time_step_s=0.1)
    inputs.update(overrides)
    with pytest.raises(ValueError, match=message):
        assemble_heat_system(**inputs)


@pytest.mark.parametrize(
    "data,message",
    [
        ({"dirichlet_nodes": [0]}, "dirichlet_values is required"),
        ({"dirichlet": ([0, 1], [300.0])}, "same length"),
        ({"dirichlet": ([-1], [300.0])}, "non-negative"),
        ({"dirichlet": ([0, 0], [300.0, 301.0])}, "conflicting Dirichlet"),
        ({"dirichlet": {4: 300.0}}, "exceeds the mesh size"),
        ({"dirichlet": ([0], [300.0], [1])}, "dirichlet must"),
    ],
)
def test_heat_solver_rejects_ambiguous_essential_conditions(data, message):
    """Conflicting or out-of-range essential data cannot define a reference."""
    with pytest.raises(ValueError, match=message):
        solve_heat_step(XY, CONN, PREVIOUS, 0.1, **data)


def test_supported_heat_boundary_forms_describe_the_same_physical_problem():
    """Wrapped/string/scalar flux forms and duplicate agreeing Dirichlet data agree."""
    groups = {1: [(0, 1)]}
    previous = torch.full((4,), 300.0, dtype=torch.float64)
    solver = P1HeatSolver(torch.as_tensor(XY), torch.as_tensor(CONN),
                          line_edges_by_entity={"line_edges_by_entity": groups},
                          area_elem_mm2=[0.5, 0.5])
    expected = solver.solve(previous, 0.1, dirichlet={2: 280.0, 3: 280.0},
                            heat_flux={1: 100.0}, convection={1: (50.0, 350.0)})
    forms = [
        dict(dirichlet_nodes=[3, 2], dirichlet_values=[280.0, 280.0],
             heat_flux={"1": 100.0}, convection={"1": {"h_W_per_m2K": 50.0, "T_inf_K": 350.0}}),
        dict(dirichlet={"nodes": [2, 3], "values": [280.0, 280.0]},
             heat_flux={"q": 100.0}, convection={"value": (50.0, 350.0)}),
        dict(dirichlet=([2, 2, 3], [280.0, 280.0, 280.0]),
             heat_flux=100.0, convection={1: (50.0, 350.0)}),
    ]
    for form in forms:
        actual = solver.step(previous, 0.1, **form)
        np.testing.assert_array_equal(actual, expected)
    # A bare segment list also defines one natural boundary.  Unknown entity
    # entries contribute no force rather than applying to the whole boundary.
    ref_matrix, ref_rhs = assemble_heat_system(XY, CONN, previous, 0.1,
                                               line_edges_by_entity=groups,
                                               heat_flux={1: 100.0})
    matrix, rhs = assemble_heat_system(XY, CONN, previous, 0.1,
                                       line_edges_by_entity=[(0, 1)], heat_flux=100.0)
    np.testing.assert_array_equal(matrix.toarray(), ref_matrix.toarray())
    np.testing.assert_array_equal(rhs, ref_rhs)
    baseline, baseline_rhs = assemble_heat_system(XY, CONN, previous, 0.1)
    unused, unused_rhs = assemble_heat_system(XY, CONN, previous, 0.1,
                                             line_edges_by_entity=groups,
                                             heat_flux={9: 100.0}, convection={9: (50.0, 350.0)})
    np.testing.assert_array_equal(unused.toarray(), baseline.toarray())
    np.testing.assert_array_equal(unused_rhs, baseline_rhs)


def test_damage_inputs_match_declared_element_and_p2_vertex_conventions():
    """Uniform nodal/P2 damage equals element damage; out-of-range values clip."""
    expected = element_conductivity(np.full(2, 0.25), 2, CONN, 10.0, 0.01)
    assert expected[0] == pytest.approx(10.0 * (0.75**2 + 0.01))
    np.testing.assert_array_equal(element_conductivity(np.full(4, 0.25), 2, CONN, 10.0, 0.01), expected)
    # Midpoint values do not enter the documented P1 vertex heat convention.
    p2 = np.r_[np.full(4, 0.25), np.full(5, 0.9)]
    np.testing.assert_array_equal(element_conductivity(p2, 2, CONN, 10.0, 0.01), expected)
    clipped = element_conductivity([-0.5, 1.5], 2, CONN, 10.0, 0.01)
    np.testing.assert_allclose(clipped, [10.1, 0.1], rtol=0.0, atol=1.0e-14)


@pytest.mark.parametrize("area", [[0.5], [0.5, 0.0]])
def test_reusable_heat_solver_rejects_invalid_area_views(area):
    """A cached area view must match every element and remain positive."""
    with pytest.raises(ValueError, match="area_elem_mm2"):
        P1HeatSolver(XY, CONN, area_elem_mm2=area)


def test_singular_heat_problem_does_not_return_a_fake_temperature():
    """With no storage, conductivity or boundary support there is no solution."""
    from scipy.sparse.linalg import MatrixRankWarning

    with pytest.warns(MatrixRankWarning):
        with pytest.raises(ValueError, match="non-finite temperatures"):
            solve_heat_step(XY, CONN, PREVIOUS, 0.1, thermal_k0_W_per_mK=0.0,
                            thermal_rho_kg_per_m3=0.0)

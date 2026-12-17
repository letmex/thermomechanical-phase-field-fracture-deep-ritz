"""Thermal patch tests against the differentiable tmcore objective.

The analytic tests cover a fixed top temperature with either inward bottom
flux or bottom convection.  Previous temperature is set to the analytic
profile, so the element-mean backward-Euler storage gradient vanishes.
The transient tests insert an independently solved FE temperature into the
tmcore energy and check all free-node gradients, including natural-boundary
nodes.  All calculations run on CPU in float64.
"""

import numpy as np
import pytest
import torch

from tmcore.physics.heat import heat_energy_fields
from verification.fem.heat import P1HeatSolver


K0 = 418.0
RESIDUAL = 1.0e-5
RHO = 1040.0
HEAT_CAPACITY = 170.0
WIDTH_MM = 0.013
HEIGHT_MM = 0.01


def _mesh():
    """Build a small rectangle with interior nodes and CCW triangles."""
    nx, ny = 6, 5
    xx, yy = np.meshgrid(np.linspace(0.0, WIDTH_MM, nx),
                         np.linspace(0.0, HEIGHT_MM, ny))
    xy = np.column_stack((xx.ravel(), yy.ravel()))
    triangles = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            lower_left = j * nx + i
            lower_right = lower_left + 1
            upper_left = lower_left + nx
            upper_right = upper_left + 1
            # Alternating diagonals reduce dependence on a symmetric mesh.
            if (i + j) % 2:
                triangles.extend(((lower_left, lower_right, upper_left),
                                  (lower_right, upper_right, upper_left)))
            else:
                triangles.extend(((lower_left, lower_right, upper_right),
                                  (lower_left, upper_right, upper_left)))
    conn = np.asarray(triangles, dtype=np.int64)
    vertices = xy[conn]
    area = 0.5 * (
        (vertices[:, 1, 0] - vertices[:, 0, 0])
        * (vertices[:, 2, 1] - vertices[:, 0, 1])
        - (vertices[:, 2, 0] - vertices[:, 0, 0])
        * (vertices[:, 1, 1] - vertices[:, 0, 1])
    )
    edges = {
        1: [(i, i + 1) for i in range(nx - 1)],
        2: [(j * nx + nx - 1, (j + 1) * nx + nx - 1)
            for j in range(ny - 1)],
        3: [((ny - 1) * nx + i, (ny - 1) * nx + i + 1)
            for i in range(nx - 1)],
        4: [(j * nx, (j + 1) * nx) for j in range(ny - 1)],
    }
    top = np.arange((ny - 1) * nx, ny * nx)
    interior = ((xy[:, 0] > 0.0) & (xy[:, 0] < WIDTH_MM)
                & (xy[:, 1] > 0.0) & (xy[:, 1] < HEIGHT_MM))
    return xy, conn, area, edges, top, interior


def _solver(mesh):
    """Use the same material and area view in FE and tmcore evaluations."""
    xy, conn, area, edges, _top, _interior = mesh
    return P1HeatSolver(
        xy, conn, thermal_k0_W_per_mK=K0,
        thermal_rho_kg_per_m3=RHO, thermal_c_J_per_kgK=HEAT_CAPACITY,
        thermal_conductivity_residual=RESIDUAL,
        line_edges_by_entity=edges, area_elem_mm2=area,
    )


def _energy_gradient(mesh, temperature, previous, dt, *, alpha=None,
                     heat_flux=None, convection=None, source=None):
    """Differentiate the actual tmcore objective with respect to nodal T."""
    xy, conn, area, edges, _top, _interior = mesh
    values = torch.tensor(temperature, dtype=torch.float64, requires_grad=True)
    # The constant baseline has no spatial gradient.  Subtract it just as the
    # thermal network does, to avoid cancellation in the conductivity term.
    gradient_field = values - 773.15
    energy, _fields = heat_energy_fields(
        torch.tensor(xy, dtype=torch.float64), values,
        torch.tensor(area, dtype=torch.float64), torch.tensor(conn),
        thermal_k0_W_per_mK=K0, previous_temperature_K=previous,
        time_step_s=dt, thermal_rho_kg_per_m3=RHO,
        thermal_c_J_per_kgK=HEAT_CAPACITY, alpha=alpha,
        damage_dependent_conductivity=True,
        thermal_conductivity_residual=RESIDUAL,
        temperature_gradient_field_K=gradient_field,
        line_edges_by_entity=edges, heat_flux=heat_flux,
        convection=convection, heat_source_Q_W_per_m3=source,
    )
    return torch.autograd.grad(energy, values)[0].detach().numpy()


@pytest.mark.parametrize("bottom_condition", ["flux", "convection"])
def test_analytic_linear_temperature_is_stationary(bottom_condition):
    """A 1D steady profile satisfies FE and tmcore natural boundary laws."""
    mesh = _mesh()
    xy, _conn, _area, _edges, top, _interior = mesh
    height_m = HEIGHT_MM * 1.0e-3
    y_m = xy[:, 1] * 1.0e-3
    effective_k = K0 * (1.0 + RESIDUAL)
    top_temperature = 650.0
    heat_flux, convection = None, None
    if bottom_condition == "flux":
        inward_flux = 2.0e9
        # At y=0, n=-e_y and k*grad(T).n=q, hence dT/dy=-q/k.
        analytic = top_temperature + inward_flux / effective_k * (height_m - y_m)
        heat_flux = {1: inward_flux}
    else:
        h, ambient = 2.0e7, 300.0
        slope = (top_temperature - ambient) / (height_m + effective_k / h)
        analytic = top_temperature + slope * (y_m - height_m)
        convection = {1: (h, ambient)}
    fixed = np.zeros(len(xy), dtype=bool)
    fixed[top] = True
    gradient = _energy_gradient(
        mesh, analytic, analytic, 0.01,
        heat_flux=heat_flux, convection=convection,
    )
    # A nonzero Dirichlet reaction gives a physical force scale; using it
    # prevents a small but incorrect gradient from passing a unit-scale test.
    scale = np.max(np.abs(gradient[fixed]))
    assert scale > 1.0
    assert np.max(np.abs(gradient[~fixed])) / scale <= 1.0e-10
    result = _solver(mesh).step(
        analytic, 0.01, dirichlet=(top, np.full(top.size, top_temperature)),
        heat_flux=heat_flux, convection=convection,
    )
    np.testing.assert_allclose(result, analytic, rtol=1.0e-12, atol=1.0e-10)
    np.testing.assert_array_equal(result[top], top_temperature)


@pytest.mark.parametrize("source_kind", ["none", "uniform", "element"])
@pytest.mark.parametrize("essential_top", [False, True])
def test_fe_transient_solution_is_stationary_in_tmcore(source_kind, essential_top):
    """FE solutions remain stationary with variable damage and mixed forcing."""
    mesh = _mesh()
    xy, conn, _area, _edges, top, interior = mesh
    x = xy[:, 0] / WIDTH_MM
    y = xy[:, 1] / HEIGHT_MM
    previous = 773.15 + 30.0 * np.sin(np.pi * x) * (1.0 - y)
    alpha = 0.12 + 0.3 * x + 0.2 * y
    heat_flux = {"2": 2.0e8, 4: -1.0e8}
    # With no essential T boundary, convection and the transient storage
    # determine the temperature level.  The top is then a natural boundary.
    convection = {1: {"h_W_per_m2K": 2.0e7, "T_inf_K": 450.0}}
    if not essential_top:
        convection[3] = (1.0e7, 300.0)
    source = None
    if source_kind == "uniform":
        source = 1.0e14
    elif source_kind == "element":
        source = np.linspace(-1.0e14, 2.0e14, len(conn))
    dt = 1.0e-8
    fixed = np.zeros(len(xy), dtype=bool)
    fixed[top] = essential_top
    essential = (top, np.full(top.size, 300.0)) if essential_top else None
    solver = _solver(mesh)
    solution = solver.step(
        previous, dt, dirichlet=essential, alpha=alpha,
        heat_flux=heat_flux, convection=convection, heat_source=source,
    )
    gradient = _energy_gradient(
        mesh, solution, previous, dt, alpha=alpha,
        heat_flux=heat_flux, convection=convection, source=source,
    )
    probe = previous.copy()
    if essential_top:
        probe[top] = 300.0
    initial_gradient = _energy_gradient(
        mesh, probe, previous, dt, alpha=alpha,
        heat_flux=heat_flux, convection=convection, source=source,
    )
    scale = np.max(np.abs(initial_gradient[~fixed]))
    assert scale > 1.0
    assert np.max(np.abs(gradient[~fixed])) / scale <= 1.0e-8
    assert np.max(np.abs(gradient[interior])) / scale <= 1.0e-8
    if essential_top:
        np.testing.assert_array_equal(solution[top], 300.0)


def test_fe_assembled_residual_matches_tmcore_energy_gradient():
    """Off-equilibrium equality checks each forcing sign independently."""
    mesh = _mesh()
    xy, conn, _area, _edges, _top, _interior = mesh
    temperature = 700.0 + 35.0 * (xy[:, 0] / WIDTH_MM) ** 2
    previous = 730.0 + 20.0 * xy[:, 1] / HEIGHT_MM
    alpha = np.linspace(0.05, 0.7, len(xy))
    heat_flux = {1: 2.0e8}
    convection = {4: (5.0e7, 450.0)}
    source = np.linspace(-1.0e14, 1.0e14, len(conn))
    matrix, rhs = _solver(mesh).assemble(
        previous, 1.0e-8, alpha=alpha, heat_flux=heat_flux,
        convection=convection, heat_source=source,
    )
    residual = matrix @ temperature - rhs
    gradient = _energy_gradient(
        mesh, temperature, previous, 1.0e-8, alpha=alpha,
        heat_flux=heat_flux, convection=convection, source=source,
    )
    assert np.max(np.abs(residual)) > 1.0
    relative_difference = np.max(np.abs(residual - gradient)) / np.max(np.abs(residual))
    assert relative_difference <= 1.0e-12

"""Constant-strain patches with formal energy-conjugate tractions.

The four acceptance cases use the formal residual stiffness, spectral split,
plane-stress closure and P1/P2 kernel.  A separate eta=0 classical solution
is only a diagnostic control.  Every unconstrained boundary DOF participates;
the error denominator is max(abs(gradient)) over all potential-energy DOFs,
including essential-boundary reactions.
"""

from __future__ import annotations

import json

import pytest
import torch

from tmcore.config import SimulationConfig, StepState
from tmcore.mesh.boundary_spec import load_boundary_file, validate_boundary_spec
from tmcore.mesh.gmsh_io import parse_mesh_boundary_groups
from tmcore.mesh.p2 import prepare_quadratic_phase_data
from tmcore.physics.elastic import mechanics_elastic_energy
from tmcore.physics.material import MaterialProperties
from tmcore.solver.simulation import _apply_boundary_data_step


DTYPE = torch.float64
MAT = MaterialProperties(
    mat_E=torch.tensor(81.5, dtype=DTYPE),
    mat_nu=torch.tensor(0.38, dtype=DTYPE),
    w1=torch.tensor(0.016, dtype=DTYPE),
    l0=torch.tensor(1.5e-4, dtype=DTYPE),
)
TM_EPS_R = 1.0e-5
ETA_RESIDUAL = 1.0e-5
THERMAL_ALPHA = 1.0e-5
TREF = 300.0
LENGTH = 1.0e-2
SIDE_IDS = {"bottom": 1, "right": 2, "top": 3, "left": 4}
NORMALS = {"bottom": (0.0, -1.0), "right": (1.0, 0.0),
           "top": (0.0, 1.0), "left": (-1.0, 0.0)}


def _grid_mesh():
    """Make a 5x5-vertex square with 32 positively oriented triangles."""
    coordinates = torch.tensor(
        [[LENGTH * x / 4, LENGTH * y / 4] for y in range(5) for x in range(5)],
        dtype=DTYPE,
    )
    triangles = []
    for y in range(4):
        for x in range(4):
            a = 5 * y + x
            triangles.extend(((a, a + 1, a + 6), (a, a + 6, a + 5)))
    conn = torch.tensor(triangles, dtype=torch.long)
    p = coordinates[conn]
    area = ((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
            - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1])) / 2
    edges = {
        1: [(i, i + 1) for i in range(4)],
        2: [(4 + 5 * i, 9 + 5 * i) for i in range(4)],
        3: [(20 + i, 21 + i) for i in range(4)],
        4: [(5 * i, 5 * (i + 1)) for i in range(4)],
    }
    return coordinates, conn, area, edges


def _write_mesh(path, coordinates, conn, edges):
    """Write a small Gmsh v4 mesh so the actual boundary-file path is used."""
    n = len(coordinates)
    rows = ["$MeshFormat", "4.1 0 8", "$EndMeshFormat",
            "$Nodes", f"1 {n} 1 {n}", f"2 1 0 {n}"]
    rows.extend(str(i + 1) for i in range(n))
    rows.extend(f"{float(x):.17g} {float(y):.17g} 0" for x, y in coordinates)
    rows.extend(("$EndNodes", "$Elements"))
    count = sum(len(group) for group in edges.values()) + len(conn)
    rows.append(f"5 {count} 1 {count}")
    tag = 1
    for entity, group in edges.items():
        rows.append(f"1 {entity} 1 {len(group)}")
        for i, j in group:
            rows.append(f"{tag} {i + 1} {j + 1}")
            tag += 1
    rows.append(f"2 1 2 {len(conn)}")
    for a, b, c in conn:
        rows.append(f"{tag} {int(a) + 1} {int(b) + 1} {int(c) + 1}")
        tag += 1
    rows.append("$EndElements")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _energy_kwargs(coordinates, conn, area, data, delta_t, eta):
    """Common untouched formal physics arguments for bulk and patch energy."""
    alpha = coordinates.new_zeros(data.coordinates.shape[0])
    return dict(
        area_elem=area, T_conn=conn, data=data,
        alpha_quadratic=alpha, alpha_old_quadratic=alpha.clone(),
        thermal_temperature=coordinates.new_full((len(coordinates),), TREF + delta_t),
        thermal_alpha_T=THERMAL_ALPHA, thermal_Tref=TREF,
        matprop=MAT, tm_eps_r=TM_EPS_R, eta_residual=eta, split_mode="tm_source",
        thermal_strain="quadrature",
    )


def _stress_from_formal_energy(strain, delta_t, eta=ETA_RESIDUAL):
    """Autodifferentiate the actual energy kernel, rather than a stress formula.

    A single P1 triangle produces constant strain.  Division by its area and
    the quadrature-weight sum exposes the density; the derivative with respect
    to tensor shear is 2*sigma_xy.
    """
    coordinates = torch.tensor([[0.0, 0.0], [LENGTH, 0.0], [0.0, LENGTH]], dtype=DTYPE)
    conn = torch.tensor([[0, 1, 2]], dtype=torch.long)
    area = coordinates.new_tensor([LENGTH**2 / 2])
    data = prepare_quadratic_phase_data(coordinates, conn)
    eps = coordinates.new_tensor(strain).requires_grad_()
    u = eps[0] * coordinates[:, 0] + 2 * eps[2] * coordinates[:, 1]
    v = eps[1] * coordinates[:, 1]
    energy = mechanics_elastic_energy(
        coordinates, u, v, **_energy_kwargs(coordinates, conn, area, data, delta_t, eta)
    )
    density = energy / (area.sum() * data.quadrature_weights.sum())
    grad = torch.autograd.grad(density, eps)[0]
    return torch.stack((grad[0], grad[1], grad[2] / 2)).detach()


def _case_data(name):
    """Prescribe affine fields whose essential traces are spatially constant."""
    if name == "shear":
        # u=gamma*y, v=0; sigma_xy also requires side-boundary y tractions.
        return (0.0, 0.0, 5.0e-4), 0.0, (
            ("u", "bottom"), ("u", "top"), ("v", "bottom"), ("v", "top"))
    if name == "uniaxial":
        # Classical plane-stress extension in y; formal eta adds small lateral
        # tractions, so only the actual energy-conjugate loading is accepted.
        return (-0.38e-3, 1.0e-3, 0.0), 0.0, (("v", "bottom"),)
    if name == "biaxial":
        return (7.0e-4, 1.0e-3, 0.0), 0.0, (("u", "left"), ("v", "bottom"))
    if name == "thermal":
        return (1.7e-3, 2.0e-3, 0.0), 120.0, (("u", "left"), ("v", "bottom"))
    raise AssertionError(name)


def _patch_result(tmp_path, case, eta=ETA_RESIDUAL, classical_control=False):
    """Resolve a real boundary file and report every unconstrained DOF gradient."""
    coordinates, conn, area, edges = _grid_mesh()
    mesh_file = tmp_path / f"{case}.msh"
    _write_mesh(mesh_file, coordinates, conn, edges)
    data = prepare_quadratic_phase_data(coordinates, conn)
    strain, delta_t, essential = _case_data(case)
    exx, eyy, exy = strain
    u = (exx * coordinates[:, 0] + 2 * exy * coordinates[:, 1]).requires_grad_()
    v = (eyy * coordinates[:, 1]).requires_grad_()
    sigma = _stress_from_formal_energy(strain, delta_t, eta)
    if classical_control:
        # Eta=0 is not an acceptance shortcut: this control uses the independent
        # classical stress sigma_yy=E*eyy and zero lateral/shear stress.
        sigma = coordinates.new_tensor([0.0, float(MAT.mat_E) * eyy, 0.0])

    row = {}
    boundary_rows = ['anchor_xy_mm = [0.0, 0.0]']
    for field, side in essential:
        value = float((u if field == "u" else v).detach()[edges[SIDE_IDS[side]][0][0]])
        column = f"{field}_{side}"
        row[column] = value
        boundary_rows.extend(("[[dirichlet]]", f'field = "{field}"',
                              f"edges = [{SIDE_IDS[side]}]", f'column = "{column}"'))
    for side, entity in SIDE_IDS.items():
        nx, ny = NORMALS[side]
        values = (float(sigma[0] * nx + sigma[2] * ny),
                  float(sigma[2] * nx + sigma[1] * ny))
        columns = []
        for field, value in zip(("u", "v"), values):
            if (field, side) in essential:
                columns.append("")
            else:
                column = f"traction_{field}_{side}"
                columns.append(column)
                # Named zero columns intentionally remain prescribed natural
                # components, notably tx on the uniaxial bottom boundary.
                row[column] = value
        if any(columns):
            boundary_rows.extend(("[[traction]]", f"edges = [{entity}]",
                                  f"columns = {json.dumps(columns)}"))
    boundary_file = tmp_path / f"{case}.toml"
    boundary_file.write_text("\n".join(boundary_rows) + "\n", encoding="utf-8")
    spec = load_boundary_file(boundary_file)
    validate_boundary_spec(spec, mesh_file, row.keys())
    cfg = SimulationConfig(mesh_file=mesh_file, schedule_file=tmp_path / "unused.csv",
                           boundary_file=boundary_file)
    step_state = StepState()
    groups = parse_mesh_boundary_groups(mesh_file)
    _apply_boundary_data_step(cfg, step_state, row, spec, groups)
    energy = mechanics_elastic_energy(
        coordinates, u, v, **_energy_kwargs(coordinates, conn, area, data, delta_t, eta),
        line_edges_by_entity=step_state.line_edges_by_entity,
        traction=step_state.traction_values,
    )
    grads = torch.stack(torch.autograd.grad(energy, (u, v)))
    free = torch.ones_like(grads, dtype=torch.bool)
    for field, side in essential:
        nodes = groups["line_nodes_by_entity"][SIDE_IDS[side]]
        free[0 if field == "u" else 1, nodes] = False
    for index, field in enumerate(("u", "v")):
        if not any(f == field for f, _side in essential):
            free[index, 0] = False  # One actual anchor DOF, no side filtering.
    scale = float(grads.abs().max())
    assert scale > 0.0  # Nontrivial constrained reactions give a defined scale.
    free_max = float(grads[free].abs().max())
    result = dict(case=case, eta_residual=eta, stress=sigma.tolist(),
                  free_dof_count=int(free.sum()), max_free_gradient=free_max,
                  max_all_gradient=scale, relative_gradient=free_max / scale)
    if case == "uniaxial":
        assert "traction_u_bottom" in row and row["traction_u_bottom"] == 0.0
        assert step_state.traction_values[SIDE_IDS["bottom"]][0] == 0.0
    return result


@pytest.mark.parametrize("case", ["shear", "uniaxial", "biaxial", "thermal"])
def test_formal_affine_patch_has_equilibrium_with_energy_conjugate_tractions(tmp_path, case):
    """Acceptance uses eta=1e-5 in all four cases, never the eta=0 control."""
    result = _patch_result(tmp_path, case)
    print(json.dumps(result, sort_keys=True))
    assert result["relative_gradient"] <= 1.0e-10
    # Confirm that the reference really retains the residual stiffness term.
    strain, delta_t, _essential = _case_data(case)
    sigma_without_eta = _stress_from_formal_energy(strain, delta_t, eta=0.0)
    assert not torch.equal(torch.tensor(result["stress"], dtype=DTYPE), sigma_without_eta)


def test_classical_eta_zero_uniaxial_patch_is_diagnostic_control(tmp_path):
    """Keep the classical eta=0 solution as root-cause isolation only."""
    result = _patch_result(tmp_path, "uniaxial", eta=0.0, classical_control=True)
    print(json.dumps(result, sort_keys=True))
    assert result["relative_gradient"] <= 1.0e-10

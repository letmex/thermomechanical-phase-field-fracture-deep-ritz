"""Mechanics elastic energy E_el on the P2 quadrature (partitioned objective).

Residual degradation of the intact state: eta_residual = 1e-5 (config).

Units: energy in kN*mm (area mm^2 * stress kN/mm^2), coordinates mm,
temperature K.

The formal objective is the fixed-damage (partitioned) mechanics energy with
the thermal strain evaluated at the six quadrature points:

    E_el = sum_e A_e sum_q w_q [ psi_total(eps_q) + (g(alpha_q) - 1) * P+(eps_q) ]

with eps_q = P1 strain - alpha_T * (T_q - Tref) * I, g detached, and P+ the
in-plane positive potential conjugate to the verified plus stress.  The
variational formulation (SimulationConfig.formulation) takes the element mean
of the nodal T - Tref instead of T_q (``thermal_strain = "element"``), so that
P+ is constant per element and equals the element drive of the phase block.

The strain and energy evaluation is adapted from source/compute_energy.py
of the public code of Manav et al. (2024), GPL-3.0.
"""

import torch

from ..device_constants import device_constant
from ..mesh.p1 import field_grads
from ..mesh.p2 import quadratic_phase_interpolate
from .split import (
    tm_source_split, tm_source_inplane_positive_potential,
    energy_split, inplane_positive_potential,
)
from .constraint import project_alpha_01, project_alpha_irreversible
from .history import element_mean_delta_T


def traction_external_work(inp, u, v, line_edges_by_entity=None, traction=None):
    """Return ``∫ t·u ds`` for piecewise-linear boundary traces.

    Tractions are supplied in kN/mm² and coordinates/displacements in mm.
    The mechanics potential subtracts this work from the stored elastic
    energy.  A two-point Gauss rule on each edge is exact for the linear
    displacement trace and is shared with the natural-boundary verification.
    """
    if line_edges_by_entity is None or traction is None:
        return torch.zeros((), device=inp.device, dtype=inp.dtype)
    groups = (line_edges_by_entity.get("line_edges_by_entity", line_edges_by_entity)
              if isinstance(line_edges_by_entity, dict) else line_edges_by_entity)
    total = torch.zeros((), device=inp.device, dtype=inp.dtype)
    # The rule is explicit rather than a node-endpoint shortcut so the
    # natural-boundary implementation has the same quadrature contract as the
    # heat and patch-test kernels.  ``xi`` is the reference line coordinate.
    # Cached host constants: no host-to-device copy / stream sync per call.
    gauss_offset = 1.0 / torch.sqrt(device_constant(3.0, inp))
    gauss_points = (-gauss_offset, gauss_offset)
    gauss_weight = device_constant(1.0, inp)
    for entity, edges in groups.items():
        value = traction.get(entity, traction.get(str(entity))) if isinstance(traction, dict) else traction
        if value is None:
            continue
        tx, ty = value
        tx = device_constant(float(tx), inp)
        ty = device_constant(float(ty), inp)
        for edge in edges:
            i, j = int(edge[0]), int(edge[1])
            length_mm = torch.linalg.vector_norm(inp[j] - inp[i])
            u_i, u_j = u[i], u[j]
            v_i, v_j = v[i], v[j]
            edge_work = torch.zeros((), device=inp.device, dtype=inp.dtype)
            for xi in gauss_points:
                # Isoparametric line interpolation; J = |x_j-x_i|/2.
                u_q = 0.5 * ((1.0 - xi) * u_i + (1.0 + xi) * u_j)
                v_q = 0.5 * ((1.0 - xi) * v_i + (1.0 + xi) * v_j)
                edge_work = edge_work + gauss_weight * (tx * u_q + ty * v_q)
            total = total + 0.5 * length_mm * edge_work
    return total


def _quadratic_phase_quantities(alpha_quadratic, alpha_old_quadratic, data):
    """Project + irreversibility + quadrature interpolation of the mechanics
    alpha (P2 branch)."""
    alpha_raw = alpha_quadratic.reshape(-1)
    alpha_box = project_alpha_01(alpha_raw)
    if alpha_old_quadratic is None:
        raise ValueError("partitioned mechanics requires alpha_old_quadratic")
    alpha_old_quadratic = torch.as_tensor(
        alpha_old_quadratic,
        device=alpha_box.device,
        dtype=alpha_box.dtype,
    ).reshape(-1)
    alpha_projected, _delta = project_alpha_irreversible(
        alpha_box, alpha_old_quadratic
    )
    alpha_q, _gradient_q, _alpha_centroid, _gradient_centroid = (
        quadratic_phase_interpolate(alpha_projected, data)
    )
    return alpha_q


def thermal_delta_T_at_quadrature(inp, T_conn, data, thermal_temperature, thermal_Tref):
    """P1-interpolate the nodal temperature at the six quadrature points and
    subtract Tref.  ``thermal_temperature`` must be nodal (n,)."""
    barycentric = data.quadrature_barycentric
    value = torch.as_tensor(thermal_temperature, device=inp.device, dtype=inp.dtype)
    if value.ndim != 1 or value.shape[0] != inp.shape[0]:
        raise ValueError("thermal_temperature must be a P1 nodal field")
    return torch.einsum("qi,ei->eq", barycentric, value[T_conn]) - device_constant(thermal_Tref, inp)


def thermal_delta_T_for_mechanics(inp, T_conn, data, thermal_temperature, thermal_Tref,
                                  thermal_strain):
    """T - Tref of the mechanics energy at the quadrature points, (E, Q).

    ``thermal_strain = "quadrature"``: P1 interpolation at the quadrature
    points (history formulation).  ``"element"``: the element mean of the
    nodal T - Tref (history.element_mean_delta_T, the value the phase drive
    uses), repeated at every quadrature point (variational formulation).
    """
    if thermal_strain == "quadrature":
        return thermal_delta_T_at_quadrature(inp, T_conn, data, thermal_temperature, thermal_Tref)
    if thermal_strain == "element":
        value = torch.as_tensor(thermal_temperature, device=inp.device, dtype=inp.dtype)
        if value.ndim != 1 or value.shape[0] != inp.shape[0]:
            raise ValueError("thermal_temperature must be a P1 nodal field")
        mean = element_mean_delta_T(value, T_conn, thermal_Tref)
        return mean[:, None].expand(-1, data.quadrature_weights.shape[0])
    raise ValueError("thermal_strain must be 'quadrature' or 'element'; got %r" % (thermal_strain,))


def mechanics_elastic_energy(
    inp,
    u,
    v,
    area_elem,
    T_conn,
    data,
    alpha_quadratic,
    alpha_old_quadratic,
    thermal_temperature,
    thermal_alpha_T,
    thermal_Tref,
    matprop,
    tm_eps_r,
    eta_residual,
    line_edges_by_entity=None,
    traction=None,
    *,
    split_mode,
    thermal_strain,
):
    """E_el of the partitioned mechanics block (kN*mm).

    ``alpha_quadratic`` is the fixed damage of this block (P2 dofs, detached
    in production); ``alpha_old_quadratic`` is the committed P2 history.
    The strain is the P1 gradient of the network displacement only (the
    production evaluator also differentiates the alpha channel there, but the
    result is discarded).

    ``split_mode`` (required keyword) selects the energy decomposition:
      ``"tm_source"``: COMSOL-aligned spectral split (legacy);
      ``"voldev"``: exact plane-stress vol/dev split.
    ``thermal_strain`` (required keyword): ``"quadrature"`` or ``"element"``
    (thermal_delta_T_for_mechanics; SimulationConfig.thermal_strain_mode).
    """
    grad_u_x, grad_u_y = field_grads(inp, u, area_elem, T_conn)
    grad_v_x, grad_v_y = field_grads(inp, v, area_elem, T_conn)
    strain_11 = grad_u_x
    strain_22 = grad_v_y
    strain_12 = 0.5 * (grad_u_y + grad_v_x)
    alpha_q = _quadratic_phase_quantities(alpha_quadratic, alpha_old_quadratic, data)
    delta_t_q = thermal_delta_T_for_mechanics(
        inp, T_conn, data, thermal_temperature, thermal_Tref, thermal_strain
    )
    thermal_strain_q = float(thermal_alpha_T) * delta_t_q.detach()
    exx_q = strain_11[:, None] - thermal_strain_q
    eyy_q = strain_22[:, None] - thermal_strain_q
    exy_q = strain_12[:, None].expand_as(thermal_strain_q)
    mechanics_split_q = energy_split(exx_q, eyy_q, exy_q, matprop,
                                     split_mode=split_mode, eps_r=tm_eps_r)
    mechanics_positive_q = inplane_positive_potential(
        mechanics_split_q, matprop, split_mode=split_mode,
    )
    g_q = (1.0 - alpha_q) ** 2 + eta_residual
    mechanics_q = (
        mechanics_split_q["psi_total"]
        + (g_q.detach() - 1.0) * mechanics_positive_q
    )
    weights = data.quadrature_weights
    elastic = torch.sum(area_elem[:, None] * weights[None, :] * mechanics_q)
    return elastic - traction_external_work(
        inp, u, v, line_edges_by_entity=line_edges_by_entity, traction=traction
    )

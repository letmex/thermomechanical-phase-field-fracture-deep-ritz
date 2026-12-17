"""Energy-conjugate top-boundary reaction (per unit specimen thickness).

Units: kN/mm (reaction force per mm of specimen thickness), displacement mm.

    top_reaction = sum_{i on y = y1} dE_el / dv_i

evaluated by automatic differentiation of the same P2-quadrature elastic
energy the mechanics block minimizes (fixed damage input, detached), so the
value is the exact energy conjugate of the applied top displacement.  The
finite-difference test in tests/unit/test_reaction.py validates it.
"""

import torch

from .elastic import mechanics_elastic_energy


def boundary_reaction_kN_per_mm(
    inp, u, v, area_elem, T_conn, data, alpha_quadratic, alpha_old_quadratic,
    thermal_temperature, thermal_alpha_T, thermal_Tref, matprop, tm_eps_r,
    eta_residual, nodes, field="v", line_edges_by_entity=None, traction=None,
    *, split_mode, thermal_strain,
):
    """Sum the energy gradient for one essential displacement component."""
    if field not in {"u", "v"}:
        raise ValueError("reaction field must be u or v")
    u_leaf = u.detach().clone().requires_grad_(True)
    v_leaf = v.detach().clone().requires_grad_(True)
    energy = mechanics_elastic_energy(
        inp, u_leaf, v_leaf, area_elem, T_conn, data,
        alpha_quadratic=alpha_quadratic,
        alpha_old_quadratic=alpha_old_quadratic,
        thermal_temperature=thermal_temperature,
        thermal_alpha_T=thermal_alpha_T,
        thermal_Tref=thermal_Tref,
        matprop=matprop, tm_eps_r=tm_eps_r, eta_residual=eta_residual,
        line_edges_by_entity=line_edges_by_entity, traction=traction,
        split_mode=split_mode, thermal_strain=thermal_strain,
    )
    gradient = torch.autograd.grad(energy, u_leaf if field == "u" else v_leaf)[0]
    return torch.sum(gradient[nodes]).detach()


def top_reaction_kN_per_mm(
    inp, u, v, area_elem, T_conn, data, alpha_quadratic, alpha_old_quadratic,
    thermal_temperature, thermal_alpha_T, thermal_Tref, matprop, tm_eps_r,
    eta_residual, top_nodes, line_edges_by_entity=None, traction=None,
    *, split_mode, thermal_strain,
):
    """Sum of dE_el/dv over the given top-boundary nodes (kN/mm).

    ``u`` and ``v`` are treated as leaves (the caller passes detached
    network outputs); ``top_nodes`` is the Long tensor of node indices on
    y = y1.
    """
    return boundary_reaction_kN_per_mm(
        inp, u, v, area_elem, T_conn, data, alpha_quadratic,
        alpha_old_quadratic, thermal_temperature, thermal_alpha_T,
        thermal_Tref, matprop, tm_eps_r, eta_residual, top_nodes,
        field="v", line_edges_by_entity=line_edges_by_entity,
        traction=traction, split_mode=split_mode, thermal_strain=thermal_strain,
    )

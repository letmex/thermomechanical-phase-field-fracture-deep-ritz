"""P1 triangle gradients and stress kernel.

Units: coordinates in mm, displacement in mm, stress in kN/mm^2.
Adapted from the public code of Manav et al. (2024), GPL-3.0:
source/compute_energy.py::field_grads / gradients / stress.  Only the
``T_conn`` (numerical) branch is kept; autodiff gradients are rejected.
"""

import torch


def field_grads(inp, field, area_elem, T):
    """Per-element gradient of a P1 nodal field via triangle shape functions.

    inp: (n, 2) nodal coordinates; field: (n,); area_elem: (e,);
    T: (e, 3) zero-based connectivity.
    """
    grad_x = (
        (inp[T[:, 1], -1] - inp[T[:, 2], -1]) * field[T[:, 0]]
        + (inp[T[:, 2], -1] - inp[T[:, 0], -1]) * field[T[:, 1]]
        + (inp[T[:, 0], -1] - inp[T[:, 1], -1]) * field[T[:, 2]]
    )
    grad_y = (
        (inp[T[:, 2], -2] - inp[T[:, 1], -2]) * field[T[:, 0]]
        + (inp[T[:, 0], -2] - inp[T[:, 2], -2]) * field[T[:, 1]]
        + (inp[T[:, 1], -2] - inp[T[:, 0], -2]) * field[T[:, 2]]
    )
    grad_x = grad_x / area_elem / 2
    grad_y = grad_y / area_elem / 2
    return grad_x, grad_y


def gradients(inp, u, v, alpha, area_elem, T_conn):
    """Strain components (P1) and phase gradient of the projected alpha."""
    grad_u_x, grad_u_y = field_grads(inp, u, area_elem, T_conn)
    grad_v_x, grad_v_y = field_grads(inp, v, area_elem, T_conn)
    grad_alpha_x, grad_alpha_y = field_grads(inp, alpha, area_elem, T_conn)

    strain_11 = grad_u_x
    strain_22 = grad_v_y
    strain_12 = 0.5 * (grad_u_y + grad_v_x)

    return strain_11, strain_22, strain_12, grad_alpha_x, grad_alpha_y

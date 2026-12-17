"""Frozen-drive P2 AT2 phase energy (the phase-block objective).

Units: energy in kN*mm; alpha dimensionless; l0 in mm.

    E_d = sum_e A_e sum_q w_q [ g(alpha_q) * (HI + r * HII)
                                + (w1/c_w) * (alpha_q^2 + l0^2 |grad alpha_q|^2)
                                + eta/dt * (alpha_q - alpha_old_q)^2 / 2 ]

with g(alpha) = (1 - alpha)^2 + eta_residual, AT2 c_w = 2, the drive
(HI, HII) detached, and alpha_q the hard-irreversible projection of
clamp01(network alpha).  The variational formulation passes the element drive
itself (``drive`` = current psiI + psiII, weight exactly 1) instead of
HI + r * HII.  The viscous term uses alpha_old interpolated at the
quadrature points.

No soft-irreversibility penalty is included (irreversibility is imposed by
the projection against alpha_old).
"""

import torch

from ..mesh.p2 import quadratic_phase_interpolate
from .material import mixed_mode_ratio
from .constraint import project_alpha_01, project_alpha_irreversible


def quadratic_phase_history_energy(
    alpha_quadratic,
    HI_old,
    HII_old,
    matprop,
    pffmodel,
    area_elem,
    data,
    eta_residual,
    gcII,
    gcII_factor,
    alpha_old_quadratic,
    phase_viscous_etaPF,
    phase_viscous_dt_s,
    *,
    drive=None,
):
    """Phase-block objective for one candidate alpha (P2 dofs).

    ``alpha_old_quadratic`` must be provided (the committed P2 phase); the
    viscous term is active whenever phase_viscous_etaPF > 0.  ``drive``
    (variational formulation): the (n_elem,) element drive used instead of
    HI_old + r * HII_old; None keeps the history formulation.
    """
    alpha_raw = torch.as_tensor(alpha_quadratic).reshape(-1)
    expected_dofs = int(data.coordinates.shape[0])
    if alpha_raw.numel() != expected_dofs:
        raise ValueError(
            "quadratic phase field must contain one value per P2 node; "
            f"got {alpha_raw.numel()} and expected {expected_dofs}"
        )
    area_elem = torch.as_tensor(
        area_elem, device=alpha_raw.device, dtype=alpha_raw.dtype
    ).reshape(-1)
    HI_old = torch.as_tensor(HI_old, device=alpha_raw.device, dtype=alpha_raw.dtype).reshape(-1)
    HII_old = torch.as_tensor(HII_old, device=alpha_raw.device, dtype=alpha_raw.dtype).reshape(-1)
    if HI_old.shape != area_elem.shape or HII_old.shape != area_elem.shape:
        raise ValueError("quadratic phase history and area fields must have matching shapes")
    if int(data.element_count) != area_elem.numel():
        raise ValueError("quadratic phase data element count does not match area_elem")
    if alpha_old_quadratic is None:
        raise ValueError("hard irreversibility requires alpha_old_quadratic")
    alpha_old_quadratic = torch.as_tensor(
        alpha_old_quadratic,
        device=alpha_raw.device,
        dtype=alpha_raw.dtype,
    ).reshape(-1)
    if alpha_old_quadratic.shape != alpha_raw.shape:
        raise ValueError(
            "quadratic phase history must match the P2 phase field shape; "
            f"got {tuple(alpha_old_quadratic.shape)} and {tuple(alpha_raw.shape)}"
        )

    alpha_box = project_alpha_01(alpha_raw)
    alpha_projected, _delta = project_alpha_irreversible(alpha_box, alpha_old_quadratic)
    connectivity = data.connectivity
    local_alpha = alpha_projected[connectivity]
    alpha_q = torch.einsum(
        "ei,qi->eq",
        local_alpha,
        data.quadrature_shapes,
    )
    gradient_q = torch.einsum(
        "ei,eqik->eqk",
        local_alpha,
        data.quadrature_shape_gradients,
    )

    if drive is None:
        ratio = mixed_mode_ratio(matprop, gcII=gcII, gcII_factor=gcII_factor)
        phase_drive = HI_old.detach() + ratio * HII_old.detach()
    else:
        phase_drive = torch.as_tensor(
            drive, device=alpha_raw.device, dtype=alpha_raw.dtype
        ).detach().reshape(-1)
        if phase_drive.shape != area_elem.shape:
            raise ValueError("the element drive must have one value per element")
    g_q = (1.0 - alpha_q) ** 2 + eta_residual
    damage_q, _, c_w = pffmodel.damageFun(alpha_q)
    fracture_q = matprop.w1 / c_w * (
        damage_q + matprop.l0**2 * torch.sum(gradient_q**2, dim=2)
    )
    weights = data.quadrature_weights
    phase_q = g_q * phase_drive[:, None] + fracture_q
    phase_energy = torch.sum(area_elem[:, None] * weights[None, :] * phase_q)

    if float(phase_viscous_etaPF) > 0.0:
        old_local_alpha = project_alpha_01(alpha_old_quadratic)[connectivity]
        alpha_old_q = torch.einsum(
            "ei,qi->eq",
            old_local_alpha,
            data.quadrature_shapes,
        )
        eta_over_dt = float(phase_viscous_etaPF) / max(
            float(phase_viscous_dt_s),
            1.0e-12,
        )
        viscous_q = 0.5 * eta_over_dt * (alpha_q - alpha_old_q) ** 2
        phase_energy = phase_energy + torch.sum(
            area_elem[:, None] * weights[None, :] * viscous_q
        )
    return phase_energy

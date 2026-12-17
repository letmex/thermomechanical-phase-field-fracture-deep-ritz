"""Phase projections (STE), irreversibility commit, and gradient masks.

Units: alpha dimensionless in [0, 1].
"""

import torch

def project_alpha_01(alpha):
    """STE two-sided projection onto [0, 1].

    Forward: clamped value.  Backward: identity (pass-through), so the
    optimizer sees the gradient of the raw network output.
    """
    clamped = torch.clamp(alpha, 0.0, 1.0)
    return alpha + (clamped - alpha).detach()


def project_alpha_irreversible(alpha_projected, alpha_old):
    """Nodal lower bound alpha >= clamp01(alpha_old) with a straight-through
    gradient.  Returns (projected, delta) with delta = projected - input."""
    alpha_old = torch.as_tensor(
        alpha_old,
        device=alpha_projected.device,
        dtype=alpha_projected.dtype,
    )
    lower_bound = torch.clamp(alpha_old, 0.0, 1.0)
    irreversible = torch.maximum(alpha_projected, lower_bound)
    projected = alpha_projected + (irreversible - alpha_projected).detach()
    return projected, projected - alpha_projected


def phase_release_mask(active, alpha_quadratic, old_box, grad,
                       tie_tol=float("inf"), release_upper=True):
    """Epsilon-active-set release mask for the bound-constrained phase block.

    The phase subproblem under hard irreversibility is
    t = max(clamp01(dec), old) >= old.  A degree of freedom that sits on the
    lower bound (or within ``tie_tol`` below it) is freed when moving it up
    lowers the energy: the incoming STE pseudo-gradient w.r.t. dec is a
    positive factor times the one-sided derivative of an upward move, so the
    sign test is ``grad < 0``.  ``release_upper`` additionally frees dofs at
    or above 1 (with old < 1) when moving down lowers the energy (grad > 0).

    Returns (mask, released): the gradient keeps ``active | released``.
    """
    with torch.no_grad():
        values = alpha_quadratic.detach()
        released = (
            (~active)
            & (values <= old_box)
            & (values >= old_box - tie_tol)
            & (old_box < 1.0)
            & (grad < 0)
        )
        if release_upper:
            released = released | (
                (~active) & (values >= 1.0) & (old_box < 1.0) & (grad > 0)
            )
    return active | released, released

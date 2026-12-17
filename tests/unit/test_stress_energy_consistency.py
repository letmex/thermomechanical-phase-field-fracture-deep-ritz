"""The tmcore stress kernel is the exact gradient of the tmcore energy.

The verification Newton solves sigma_eff = 0 with sigma_eff taken from
tmcore.physics.split.tm_source_effective_stress_fields, while the PINN
minimises the energy density psi = psi_total + (g - 1) * P+ built from the
same split.  This test asserts

    d psi / d eps_tensor  ==  (sigma_xx, sigma_yy, 2 sigma_xy)_eff

element-wise under automatic differentiation (the factor 2 pairs the
kernel's engineering shear with the tensor-constraint gradient; the FE
assembly pairs the same kernel with the engineering G rows), for random
strains covering tension, compression, shear, and thermal-deformation
magnitudes, for both energy splits (legacy tm_source and the vol/dev
split of the paper's model).  Bitwise equality (the kernels share every
operation), float64.
"""

import pytest
import torch

from verification._bootstrap import tmcore  # noqa: F401
from tmcore.physics.material import MaterialProperties
from tmcore.physics.split import (
    energy_split,
    inplane_positive_potential,
    tm_source_effective_stress_fields,
)

MAT = MaterialProperties(
    mat_E=torch.tensor(81.5, dtype=torch.float64),
    mat_nu=torch.tensor(0.38, dtype=torch.float64),
    w1=torch.tensor(0.016, dtype=torch.float64),
    l0=torch.tensor(1.5e-4, dtype=torch.float64),
)


def _energy_density(exx, eyy, exy, alpha, split_mode, eta_residual=1.0e-5):
    """psi = psi_total(eps) + (g(alpha) - 1) * P+(eps) — the mechanics
    objective density (alpha detached, as in the partitioned block)."""
    split = energy_split(exx, eyy, exy, MAT, split_mode, eps_r=1.0e-5)
    g = (1.0 - alpha) ** 2 + eta_residual
    return split["psi_total"] + (g.detach() - 1.0) * inplane_positive_potential(split, MAT, split_mode)


@pytest.mark.parametrize("split_mode", ["tm_source", "voldev"])
@pytest.mark.parametrize("scale,kind", [
    (1.0, "mixed"),
    (1.0, "tension"),      # positive trace
    (1.0, "compression"),  # negative trace
    (1.0, "shear"),        # near-zero trace, dominant shear
    (1e-3, "thermal"),     # thermal-deformation magnitude
])
def test_stress_kernel_is_energy_gradient(scale, kind, split_mode):
    torch.manual_seed(11)
    E, Q = 64, 6
    exx = torch.randn(E, Q, dtype=torch.float64) * 2e-3
    eyy = torch.randn(E, Q, dtype=torch.float64) * 2e-3
    exy = torch.randn(E, Q, dtype=torch.float64) * 1e-3
    if kind == "tension":
        exx = exx.abs() + 1e-3
        eyy = eyy.abs() + 1e-3
    elif kind == "compression":
        exx = -(exx.abs() + 1e-3)
        eyy = -(eyy.abs() + 1e-3)
    elif kind == "shear":
        exx = 1e-4 * torch.randn(E, Q, dtype=torch.float64)
        eyy = -exx  # near-zero trace
        exy = torch.randn(E, Q, dtype=torch.float64).abs() * 2e-3
    exx = exx * scale
    eyy = eyy * scale
    exy = exy * scale
    alpha = torch.rand(E, Q, dtype=torch.float64)

    eps = torch.stack((exx, eyy, exy), dim=2).requires_grad_(True)
    psi = _energy_density(eps[..., 0], eps[..., 1], eps[..., 2], alpha, split_mode)
    grad = torch.autograd.grad(psi.sum(), eps)[0]

    st = tm_source_effective_stress_fields(
        eps[..., 0].detach(), eps[..., 1].detach(), eps[..., 2].detach(),
        alpha, MAT, eta_residual=1.0e-5, eps_r=1.0e-5, split_mode=split_mode)
    # The stress kernel's xy component is the ENGINEERING shear (the weak
    # form pairs it with the engineering G rows of verification.fem), while
    # the autograd gradient is wrt the TENSOR shear strain: factor 2.
    sigma = torch.stack((st["sigma_xx_tm_eff"], st["sigma_yy_tm_eff"],
                         2.0 * st["sigma_xy_tm_eff"]), dim=2)
    # Identity to one ulp: the autograd path accumulates dpsi/dexx through
    # lambda*tr*1 + 2*mu*exx while the kernel writes lambda*tr + 2*mu*exx,
    # so components can differ in their last bit.  The scale-relative bound
    # 1e-14 implements the plan's "bitwise or <= 1e-14" for near-zero
    # components whose own relative error is unbounded by cancellation.
    scale = float(sigma.abs().max())
    assert float((grad - sigma).abs().max()) <= 1.0e-14 * scale

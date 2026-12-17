"""Energy splits for the dual-history phase-field model.

Two splits are available, selected by the ``split_mode`` argument at every
call site:

  ``"tm_source"`` (default, legacy)
    COMSOL-aligned spectral split with the 3-D closure
    ``eps_zz = -nu/(1-nu) * (eps_xx + eps_yy)``.
    psi_I = 0.5*lambda*<tr(eps)>_+^2,
    psi_II = mu * (positive principal strain energy).

  ``"voldev"`` (recommended for new runs)
    Exact plane-stress volumetric/deviatoric split:
    psi_I  = 0.5 * K2 * <e>_+^2,   K2 = E / (2*(1-nu)),  e = eps_xx + eps_yy
    psi_II = mu * (eps_D : eps_D),  eps_D = in-plane deviatoric strain
    psi_-  = 0.5 * K2 * <e>_-^2

    The sum psi_I + psi_II + psi_- equals the plane-stress energy exactly.
    The mechanics energy uses g*(psi_I + psi_II) + psi_- with the same split,
    so the model is variationally consistent at omega = 1 (GcI = GcII).

    chi and omega are related by chi^2 = (1 + (1-nu)/(omega*(1+nu))) / 4,
    i.e. omega = (1-nu) / ((4*chi^2 - 1)*(1+nu)), valid for chi > 0.5.

Units: strains dimensionless, energy densities in kN/mm^2.
"""

import torch

from ..device_constants import device_constant


def positive_part(x):
    """<x>_+ = 0.5*(x + |x|)."""
    return 0.5 * (x + torch.abs(x))


def _material_tensors(eps_xx, matprop):
    lam = torch.as_tensor(matprop.mat_lmbda, device=eps_xx.device, dtype=eps_xx.dtype)
    mu = torch.as_tensor(matprop.mat_mu, device=eps_xx.device, dtype=eps_xx.dtype)
    nu = torch.as_tensor(matprop.mat_nu, device=eps_xx.device, dtype=eps_xx.dtype)
    return lam, mu, nu


def _total_energy_density(eps_xx, eps_yy, eps_xy, eps_zz, lam, mu):
    tr = eps_xx + eps_yy + eps_zz
    eps_contract = eps_xx**2 + eps_yy**2 + eps_zz**2 + 2.0 * eps_xy**2
    return 0.5 * lam * tr**2 + mu * eps_contract


def _finish_split(eps_xx, eps_yy, eps_xy, eps_zz, psiI, psiII, lam, mu, extra):
    psi_total = _total_energy_density(eps_xx, eps_yy, eps_xy, eps_zz, lam, mu)
    psi_residual_raw = psi_total - psiI - psiII
    psi_minus = torch.clamp(psi_residual_raw, min=0.0)
    fields = {
        "eps_xx": eps_xx,
        "eps_yy": eps_yy,
        "eps_xy": eps_xy,
        "eps_zz": eps_zz,
        "psiI": psiI,
        "psiII": psiII,
        "He": psiI + psiII,
        "psi_minus": psi_minus,
        "psi_residual_raw": psi_residual_raw,
        "psi_total": psi_total,
    }
    if extra:
        fields.update(extra)
    return fields


def tm_source_split(eps_xx, eps_yy, eps_xy, matprop, eps_r=0.0):
    """Dual-history split used both by the trial history refresh (element
    level, P1 gradients) and the quadrature-level mechanics objective."""
    lam, mu, nu = _material_tensors(eps_xx, matprop)
    eps_r = device_constant(eps_r, eps_xx)
    eps_zz = -nu / (1.0 - nu) * (eps_xx + eps_yy)
    em = 0.5 * (eps_xx + eps_yy)
    ed = 0.5 * (eps_xx - eps_yy)
    r = torch.sqrt(ed**2 + eps_xy**2 + eps_r**2)
    safe_r = torch.where(r > 0.0, r, torch.ones_like(r))
    r0 = r - eps_r
    e1 = em + r0
    e2 = em - r0
    e3 = eps_zz
    e1p = positive_part(e1)
    e2p = positive_part(e2)
    e3p = positive_part(e3)
    sp = e1p + e2p
    dp = e1p - e2p
    chi = ed / safe_r
    eta = eps_xy / safe_r
    epxx = 0.5 * sp + 0.5 * dp * chi
    epyy = 0.5 * sp - 0.5 * dp * chi
    epxy = 0.5 * dp * eta
    epzz = e3p
    ep2 = epxx**2 + epyy**2 + epzz**2 + 2.0 * epxy**2
    tr_e = eps_xx + eps_yy + eps_zz
    tr_p = positive_part(tr_e)
    psiI = 0.5 * lam * tr_p**2
    psiII = mu * ep2

    return _finish_split(
        eps_xx, eps_yy, eps_xy, eps_zz, psiI, psiII, lam, mu,
        {
            "em": em, "ed": ed, "r": r, "r0": r0,
            # Same values as full_like(eps_xx, float(eps_r)) without the
            # device-to-host read of the scalar.
            "eps_r": eps_r.detach().expand_as(eps_xx).contiguous(),
            "e1": e1, "e2": e2, "e3": e3, "e1p": e1p, "e2p": e2p, "e3p": e3p,
            "epxx": epxx, "epyy": epyy, "epxy": epxy, "epzz": epzz, "ep2": ep2,
            "tr_pos": tr_p, "chi": chi, "eta": eta,
        },
    )


def tm_source_inplane_positive_potential(split, matprop):
    """2-D potential P+ conjugate to the in-plane positive stress.

    P+ = 0.5*lambda*(1 - nu/(1-nu)) * <eps_xx+eps_yy>_+^2
         + mu * (e1p^2 + e2p^2).

    The mechanics objective uses psi_total + (g - 1) * P+; this potential must
    not replace psiI/psiII in the dual-history phase drive.
    """
    eps_xx = split["eps_xx"]
    eps_yy = split["eps_yy"]
    lam, mu, nu = _material_tensors(eps_xx, matprop)
    plane_stress_coefficient = -nu / (1.0 - nu)
    trace_2d_positive = positive_part(eps_xx + eps_yy)
    volumetric = (
        0.5
        * lam
        * (1.0 + plane_stress_coefficient)
        * trace_2d_positive**2
    )
    deviatoric = mu * (split["e1p"] ** 2 + split["e2p"] ** 2)
    return volumetric + deviatoric


def apply_thermal_strain(exx, eyy, exy, delta_T, alpha_T):
    """Subtract the isotropic thermal normal strain; shear is unchanged.

    eps_e = eps - alpha_T * (T - Tref) * I (in-plane components).
    """
    exx = torch.as_tensor(exx)
    eyy = torch.as_tensor(eyy, device=exx.device, dtype=exx.dtype)
    exy = torch.as_tensor(exy, device=exx.device, dtype=exx.dtype)
    delta_T = torch.as_tensor(delta_T, device=exx.device, dtype=exx.dtype)
    thermal_normal = torch.as_tensor(alpha_T, device=exx.device, dtype=exx.dtype) * delta_T
    return {
        "eps_xx": exx - thermal_normal,
        "eps_yy": eyy - thermal_normal,
        "eps_xy": exy,
    }


def voldev_split(eps_xx, eps_yy, eps_xy, matprop):
    """Exact plane-stress volumetric/deviatoric split.

    Decomposes the plane-stress elastic energy into:
      psi_I  = 0.5 * K2 * <e>_+^2    dilatational (opening)
      psi_II = mu * eps_D:eps_D       distortional (shearing)
      psi_-  = 0.5 * K2 * <e>_-^2    compressive volumetric (never degraded)

    where  K2  = E / (2*(1-nu)),  e = eps_xx + eps_yy  (in-plane trace),
    eps_D = eps - 0.5*e*I  (in-plane deviatoric),  mu = E / (2*(1+nu)).

    The sum psi_I + psi_II + psi_- equals the plane-stress energy exactly:
      psi_0 = 0.5*K2*e^2 + mu*eps_D:eps_D  (identity checked in tests).

    The mechanics degradation releases exactly psi_I + psi_II, so the model
    is variationally consistent at omega = 1 (GcI = GcII).

    chi and omega are related by:
      chi^2 = (1 + (1-nu) / (omega*(1+nu))) / 4,  for chi > 0.5.

    Returns a dict with keys eps_xx, eps_yy, eps_xy (inputs), plus:
      K2, e, ep, em, eps_Dxx, eps_Dyy,
      psiI, psiII, psi_minus, He (= psiI + psiII), psi_total.
    """
    eps_xx = torch.as_tensor(eps_xx)
    eps_yy = torch.as_tensor(eps_yy, device=eps_xx.device, dtype=eps_xx.dtype)
    eps_xy = torch.as_tensor(eps_xy, device=eps_xx.device, dtype=eps_xx.dtype)
    E = torch.as_tensor(matprop.mat_E, device=eps_xx.device, dtype=eps_xx.dtype)
    nu = torch.as_tensor(matprop.mat_nu, device=eps_xx.device, dtype=eps_xx.dtype)
    mu = torch.as_tensor(matprop.mat_mu, device=eps_xx.device, dtype=eps_xx.dtype)
    K2 = E / (2.0 * (1.0 - nu))                  # plane-stress area modulus

    e = eps_xx + eps_yy                           # in-plane trace
    ep = positive_part(e)                         # <e>_+
    em = e - ep                                   # <e>_- = e - <e>_+

    # In-plane deviatoric strain
    eps_Dxx = eps_xx - 0.5 * e
    eps_Dyy = eps_yy - 0.5 * e
    dev2 = eps_Dxx**2 + eps_Dyy**2 + 2.0 * eps_xy**2   # eps_D:eps_D

    psiI = 0.5 * K2 * ep**2
    psiII = mu * dev2
    psi_minus = 0.5 * K2 * em**2
    psi_total = psiI + psiII + psi_minus            # exact identity

    return {
        "eps_xx": eps_xx,
        "eps_yy": eps_yy,
        "eps_xy": eps_xy,
        "K2": K2,
        "e": e,
        "ep": ep,
        "em": em,
        "eps_Dxx": eps_Dxx,
        "eps_Dyy": eps_Dyy,
        "psiI": psiI,
        "psiII": psiII,
        "He": psiI + psiII,
        "psi_minus": psi_minus,
        "psi_total": psi_total,
    }


def voldev_inplane_positive_potential(split):
    """In-plane positive potential for the vol/dev split.

    P+ = psi_I + psi_II = 0.5*K2*<e>_+^2 + mu*eps_D:eps_D.

    The mechanics objective uses psi_total + (g - 1)*P+, which simplifies to
    g*(psi_I + psi_II) + psi_-.  P+ is the degraded part.
    """
    return split["psiI"] + split["psiII"]


def energy_split(eps_xx, eps_yy, eps_xy, matprop, split_mode, eps_r=0.0):
    """Dispatch to the chosen split kernel.

    split_mode ``"tm_source"``: legacy COMSOL spectral split.
    split_mode ``"voldev"``: exact plane-stress vol/dev split.

    Returns the split dict (keys psiI, psiII, He, psi_total guaranteed).
    Raises ValueError for an unrecognised split_mode.
    """
    if split_mode == "voldev":
        return voldev_split(eps_xx, eps_yy, eps_xy, matprop)
    if split_mode == "tm_source":
        return tm_source_split(eps_xx, eps_yy, eps_xy, matprop, eps_r=eps_r)
    raise ValueError(
        "unknown split_mode %r; expected 'tm_source' or 'voldev'" % split_mode
    )


def inplane_positive_potential(split, matprop, split_mode):
    """P+ for the mechanics objective, dispatched by split_mode."""
    if split_mode == "voldev":
        return voldev_inplane_positive_potential(split)
    if split_mode == "tm_source":
        return tm_source_inplane_positive_potential(split, matprop)
    raise ValueError(
        "unknown split_mode %r; expected 'tm_source' or 'voldev'" % split_mode
    )


def tm_source_effective_stress_fields(eps_xx, eps_yy, eps_xy, alpha, matprop,
                                      eta_residual=1.0e-8, eps_r=0.0,
                                      *, split_mode):
    """Effective stress for the chosen split.

    split_mode ``"tm_source"``: COMSOL spectral split.
    split_mode ``"voldev"``: exact plane-stress vol/dev split.
    split_mode has no default: every caller states the configured split.

    sigma_eff = sigma_total + (g(alpha) - 1) * sigma_plus.
    """
    # energy_split raises for an unknown split_mode, so the branches below
    # only ever see one of the two supported names.
    split = energy_split(eps_xx, eps_yy, eps_xy, matprop, split_mode, eps_r=eps_r)
    lam, mu, _nu = _material_tensors(eps_xx, matprop)
    g_alpha = (1.0 - alpha) ** 2 + float(eta_residual)

    if split_mode == "voldev":
        # Plane-stress total stress (2-D, no eps_zz contribution to sigma_xy).
        K2 = split["K2"]
        e = split["e"]
        sigma_xx_total = K2 * e + 2.0 * mu * split["eps_Dxx"]
        sigma_yy_total = K2 * e + 2.0 * mu * split["eps_Dyy"]
        sigma_xy_total = 2.0 * mu * eps_xy
        # Plus stress: K2 <e>_+ I + 2 mu eps_D (released by degradation).
        ep = split["ep"]
        sigma_xx_plus = K2 * ep + 2.0 * mu * split["eps_Dxx"]
        sigma_yy_plus = K2 * ep + 2.0 * mu * split["eps_Dyy"]
        sigma_xy_plus = 2.0 * mu * eps_xy
    else:
        tr_e = eps_xx + eps_yy + split["eps_zz"]
        sigma_xx_total = lam * tr_e + 2.0 * mu * eps_xx
        sigma_yy_total = lam * tr_e + 2.0 * mu * eps_yy
        sigma_xy_total = 2.0 * mu * eps_xy
        sigma_xx_plus = lam * split["tr_pos"] + 2.0 * mu * split["epxx"]
        sigma_yy_plus = lam * split["tr_pos"] + 2.0 * mu * split["epyy"]
        sigma_xy_plus = 2.0 * mu * split["epxy"]

    split.update(
        {
            "sigma_xx_tm_total": sigma_xx_total,
            "sigma_yy_tm_total": sigma_yy_total,
            "sigma_xy_tm_total": sigma_xy_total,
            "sigma_xx_tm_plus": sigma_xx_plus,
            "sigma_yy_tm_plus": sigma_yy_plus,
            "sigma_xy_tm_plus": sigma_xy_plus,
            "sigma_xx_tm_minus": sigma_xx_total - sigma_xx_plus,
            "sigma_yy_tm_minus": sigma_yy_total - sigma_yy_plus,
            "sigma_xy_tm_minus": sigma_xy_total - sigma_xy_plus,
            "sigma_xx_tm_eff": sigma_xx_total + (g_alpha - 1.0) * sigma_xx_plus,
            "sigma_yy_tm_eff": sigma_yy_total + (g_alpha - 1.0) * sigma_yy_plus,
            "sigma_xy_tm_eff": sigma_xy_total + (g_alpha - 1.0) * sigma_xy_plus,
        }
    )
    return split

"""Material constants, AT2 phase-field model and mixed-mode ratio.

Units: stresses and moduli in kN/mm^2, lengths in mm, fracture energies in
kN/mm, temperature in K, time in s.

The material constants and the AT2 model follow
source/material_properties.py::MaterialProperties and
source/pff_model.py::PFFModel of the public code of Manav et al. (2024), GPL-3.0.
Only the executed AT2 + volumetric-split branch is kept.

The voldev split relates the drive weight omega = Gc_I / Gc_II (the ratio r
of mixed_mode_ratio, from gc_I and the explicit gcII) to the homogeneous
AT2 shear/tension strength ratio chi = tau_c / sigma_t:
  chi^2 = (1 + (1-nu) / (omega*(1+nu))) / 4.
The solver always takes omega from gc_I / gcII; the optional configuration
value chi_strength only documents chi and is checked against gc_I / gcII by
tmcore.config.load_config.
"""

import torch

from ..device_constants import device_constant


class MaterialProperties:
    """Lame constants from Young's modulus and Poisson ratio (kN/mm^2)."""

    def __init__(self, mat_E, mat_nu, w1, l0):
        self.mat_E = mat_E
        self.mat_nu = mat_nu
        self.w1 = w1
        self.l0 = l0
        self.mat_lmbda = self.mat_E * self.mat_nu / (1 + self.mat_nu) / (1 - 2 * self.mat_nu)
        self.mat_mu = self.mat_E / (1 + self.mat_nu) / 2.0


class PFFModel:
    """AT2 phase-field model (w(alpha) = alpha^2, c_w = 2).

    ``tol_ir`` only enters the soft-irreversibility penalty, which the formal
    route never uses (hard irreversibility); it is kept as a constructor
    constant for completeness of the AT2 definition.
    """

    def __init__(self, tol_ir=5.0e-3):
        self.tol_ir = tol_ir

    def damageFun(self, alpha):
        """Return (w(alpha), w'(alpha), c_w) for AT2."""
        return alpha**2, 2 * alpha, 2.0


def chi_to_omega(chi, nu):
    """Convert shear/tension strength ratio chi to GcI/GcII weight omega.

    For the plane-stress vol/dev split, homogeneous AT2 strengths under
    uniaxial stress and pure shear give
      chi^2 = (1 + (1-nu) / (omega*(1+nu))) / 4
    solving for omega:
      omega = (1-nu) / ((4*chi^2 - 1) * (1+nu))

    Valid for chi > 0.5 (omega > 0).  chi -> 0.5 is the limit omega -> inf,
    in which only the in-plane deviatoric energy drives the damage.

    Returns a plain Python float.
    """
    chi, nu = float(chi), float(nu)
    denom = (4.0 * chi**2 - 1.0) * (1.0 + nu)
    if denom <= 0.0:
        raise ValueError(
            "chi must be > 0.5 for the vol/dev split; got chi=%.4g" % chi
        )
    return (1.0 - nu) / denom


def omega_to_chi(omega, nu):
    """Inverse of chi_to_omega: GcI/GcII weight -> shear/tension ratio.

    chi = 0.5 * sqrt(1 + (1-nu) / (omega*(1+nu)))
    Valid for omega > 0.
    """
    omega, nu = float(omega), float(nu)
    if omega <= 0.0:
        raise ValueError("omega must be > 0; got %.4g" % omega)
    return 0.5 * (1.0 + (1.0 - nu) / (omega * (1.0 + nu))) ** 0.5


def resolve_gc(matprop):
    """Gc_I = w1 * l0 (kN/mm).  w1 = Gc_I / l0 by construction."""
    return matprop.w1 * matprop.l0


def resolve_gcII(matprop, gcII, gcII_factor):
    """Mode-II toughness (explicit value required)."""
    if gcII is None:
        raise ValueError("mixed_mode_ratio requires the explicit Gc_II value")
    # Cached host constant: no host-to-device copy / stream sync per call.
    return device_constant(gcII, matprop.w1)


def mixed_mode_ratio(matprop, gcII, gcII_factor):
    """r = Gc_I / Gc_II (float).

    The value is computed on the device as before but only once per
    material instance and (gcII, gcII_factor): the phase energy asks for it
    in every epoch, and each device-to-host read synchronised the stream.
    The cache entry keeps the w1 and l0 tensors it was computed from and
    their version counters, so replacing or modifying either recomputes it.
    """
    w1, l0 = matprop.w1, matprop.l0
    versions = (getattr(w1, "_version", None), getattr(l0, "_version", None))
    cache = matprop.__dict__.setdefault("_mixed_mode_ratio_cache", {})
    entry = cache.get((gcII, gcII_factor))
    if entry is None or entry[0] is not w1 or entry[1] is not l0 or entry[2] != versions:
        gc = resolve_gc(matprop)
        gcII_value = resolve_gcII(matprop, gcII=gcII, gcII_factor=gcII_factor)
        entry = (w1, l0, versions, float((gc / gcII_value).detach().cpu()))
        cache[(gcII, gcII_factor)] = entry
    return entry[3]

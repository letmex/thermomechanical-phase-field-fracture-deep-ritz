"""Tests for the vol/dev energy split and related material helpers.

Covered:
- identity: psiI + psiII + psi_minus == plane-stress energy (random strains);
- mode separation: pure dilatation -> HII = 0; pure distortion -> HI = 0;
- chi_to_omega / omega_to_chi round-trip;
- chi_to_omega raises for chi <= 0.5;
- AT2 uniaxial tensile strength matches the closed form (homogeneous);
- sigma_eff stress: sigma_xy released in pure shear (fully damaged);
- energy_split and inplane_positive_potential dispatch correctly.
"""

import math

import pytest
import torch

from tmcore.physics.material import (
    MaterialProperties,
    chi_to_omega,
    omega_to_chi,
)
from tmcore.physics.split import (
    energy_split,
    inplane_positive_potential,
    voldev_split,
    tm_source_effective_stress_fields,
    tm_source_split,
)


def _mat(E=81.5, nu=0.38):
    return MaterialProperties(
        torch.tensor(E, dtype=torch.float64),
        torch.tensor(nu, dtype=torch.float64),
        w1=torch.tensor(1.0, dtype=torch.float64),
        l0=torch.tensor(1.0, dtype=torch.float64),
    )


def _plane_stress_energy(exx, eyy, exy, E, nu):
    """Exact plane-stress elastic energy density."""
    K2 = E / (2.0 * (1.0 - nu))
    mu = E / (2.0 * (1.0 + nu))
    e = exx + eyy
    dev2 = (exx - eyy) ** 2 / 2.0 + 2.0 * exy**2
    return 0.5 * K2 * e**2 + mu * dev2


class TestVoldevSplitIdentity:
    """psiI + psiII + psi_minus == plane-stress energy for all strains."""

    def test_random_strains(self):
        mat = _mat()
        rng = torch.Generator().manual_seed(42)
        exx = torch.randn(500, generator=rng, dtype=torch.float64) * 1e-3
        eyy = torch.randn(500, generator=rng, dtype=torch.float64) * 1e-3
        exy = torch.randn(500, generator=rng, dtype=torch.float64) * 1e-3
        sp = voldev_split(exx, eyy, exy, mat)
        psi0 = _plane_stress_energy(exx, eyy, exy, 81.5, 0.38)
        err = (sp["psiI"] + sp["psiII"] + sp["psi_minus"] - psi0).abs() / psi0.abs().clamp(min=1e-30)
        assert float(err.max()) < 1e-13, "identity error %.2e" % float(err.max())

    def test_pure_dilatation_hi_only(self):
        """Pure dilatation (exx = eyy, exy = 0): eps_D = 0, so psiII = 0."""
        mat = _mat()
        e = torch.tensor([1e-3])
        sp = voldev_split(e, e, torch.zeros(1), mat)
        assert float(sp["psiII"]) == pytest.approx(0.0, abs=1e-20)
        assert float(sp["psiI"]) > 0.0

    def test_pure_distortion_hii_only(self):
        """Pure shear (exx = -eyy, exy = 0): in-plane trace = 0, so psiI = 0."""
        mat = _mat()
        e = torch.tensor([1e-3])
        sp = voldev_split(e, -e, torch.zeros(1), mat)
        assert float(sp["psiI"]) == pytest.approx(0.0, abs=1e-20)
        assert float(sp["psiII"]) > 0.0

    def test_compression_psi_minus(self):
        """Uniform compression: psiI = 0, psi_minus = K2/2 * e^2."""
        mat = _mat(E=81.5, nu=0.38)
        K2 = 81.5 / (2.0 * (1.0 - 0.38))
        e = -1e-3
        # float64 strains: the kernel computes in the strain dtype.
        sp = voldev_split(torch.tensor([e / 2], dtype=torch.float64),
                          torch.tensor([e / 2], dtype=torch.float64),
                          torch.zeros(1, dtype=torch.float64), mat)
        assert float(sp["psiI"]) == pytest.approx(0.0, abs=1e-20)
        assert float(sp["psi_minus"]) == pytest.approx(0.5 * K2 * e**2, rel=1e-12)


class TestChiOmegaConversion:
    """chi_to_omega and omega_to_chi round-trip."""

    @pytest.mark.parametrize("chi", [0.51, 0.6, 1.0 / 3.0**0.5, 0.75, 0.9])
    def test_round_trip(self, chi):
        nu = 0.38
        omega = chi_to_omega(chi, nu)
        assert omega > 0.0
        chi_back = omega_to_chi(omega, nu)
        assert chi_back == pytest.approx(chi, rel=1e-12)

    @pytest.mark.parametrize("chi", [0.5, 0.3, 0.0, -0.1])
    def test_invalid_chi_raises(self, chi):
        with pytest.raises(ValueError, match="chi must be > 0.5"):
            chi_to_omega(chi, 0.38)

    def test_chi_60_omega_near_1_for_nu38(self):
        """chi = 0.60 at nu = 0.38 gives omega very close to 1."""
        omega = chi_to_omega(0.60, 0.38)
        # closed form: omega = (1-nu)/((4*chi^2 - 1)*(1+nu))
        expected = (1 - 0.38) / ((4 * 0.6**2 - 1) * (1 + 0.38))
        assert omega == pytest.approx(expected, rel=1e-12)
        assert abs(omega - 1.0) < 0.1  # near variational


class TestAt2Strength:
    """Homogeneous AT2 strengths of the vol/dev split, computed with the kernels.

    One plane-stress element, local AT2 damage a = He / (He + w1/2) with
    He = psiI + omega * psiII (tmcore phase energy (w1/2)(a^2 + l0^2|grad a|^2)).
    Along uniaxial stress the lateral strain is solved from sigma_yy = 0 at
    every point (no assumed ratio); pure shear has eps_xx = eps_yy = 0.
    Closed forms (uniaxial stress, eps_yy = -nu eps_xx while e > 0):
      sigma_t = 9/16 * E * sqrt(w1 / (6 B)),  B = E((1-nu) + omega(1+nu))/4,
      tau_c / sigma_t = chi(omega) (omega_to_chi), compression / tension = 2 chi.
    omega = 1 is the production variational model (sigma_t = 9/16 sqrt(E w1 / 3),
    chi = 0.6131 for nu = 0.33); omega = 1.5113 (chi = 1/sqrt(3)) checks the
    general weight.
    """

    E, NU, W1 = 117.0, 0.33, 0.015115433460845222
    OMEGA = 1.0

    def _state(self, exx, eyy, exy):
        mat = MaterialProperties(torch.tensor(self.E, dtype=torch.float64),
                                 torch.tensor(self.NU, dtype=torch.float64),
                                 w1=torch.tensor(self.W1, dtype=torch.float64),
                                 l0=torch.tensor(1.5e-4, dtype=torch.float64))
        args = [torch.tensor([value], dtype=torch.float64) for value in (exx, eyy, exy)]
        sp = voldev_split(*args, mat)
        He = float(sp["psiI"]) + self.OMEGA * float(sp["psiII"])
        a = He / (He + 0.5 * self.W1)
        st = tm_source_effective_stress_fields(*args, torch.tensor([a], dtype=torch.float64), mat,
                                               eta_residual=0.0, split_mode="voldev")
        return (float(st["sigma_xx_tm_eff"]), float(st["sigma_yy_tm_eff"]),
                float(st["sigma_xy_tm_eff"]))

    def _uniaxial_stress(self, exx):
        """|sigma_xx| at fixed eps_xx with sigma_yy = 0 solved by secant steps."""
        e0 = -self.NU * exx
        e1 = e0 * (1.0 + 1e-6) + 1e-12
        f0 = self._state(exx, e0, 0.0)[1]
        for _ in range(60):
            f1 = self._state(exx, e1, 0.0)[1]
            if f1 == f0:
                break
            e0, f0, e1 = e1, f1, e1 - f1 * (e1 - e0) / (f1 - f0)
        sxx, syy, _ = self._state(exx, e1, 0.0)
        assert abs(syy) <= 1e-12 * max(1.0, abs(sxx))
        return abs(sxx)

    @staticmethod
    def _peak(function, upper):
        """Maximum of a unimodal function on (0, upper] by golden-section search."""
        ratio = (math.sqrt(5.0) - 1.0) / 2.0
        lo, hi = 0.0, upper
        for _ in range(60):
            x1, x2 = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
            if function(x1) < function(x2):
                lo = x1
            else:
                hi = x2
        return function(0.5 * (lo + hi))

    @pytest.mark.parametrize("omega", [1.0, 1.5112781954887218])
    def test_tension_shear_compression_strengths(self, omega):
        self.OMEGA = omega
        sigma_t = self._peak(self._uniaxial_stress, 1e-2)
        B = self.E * ((1.0 - self.NU) + self.OMEGA * (1.0 + self.NU)) / 4.0
        assert sigma_t == pytest.approx(9.0 / 16.0 * self.E * math.sqrt(self.W1 / (6.0 * B)), rel=1e-9)
        tau = self._peak(lambda exy: self._state(0.0, 0.0, exy)[2], 1e-2)
        chi = omega_to_chi(self.OMEGA, self.NU)
        assert tau / sigma_t == pytest.approx(chi, rel=1e-9)
        sigma_c = self._peak(lambda e: self._uniaxial_stress(-e), 1e-2)
        assert sigma_c / sigma_t == pytest.approx(2.0 * chi, rel=1e-9)
        if omega == 1.0:
            # Production values (tools/d2cu_configs.py documents them).
            assert 1e3 * sigma_t == pytest.approx(431.9, abs=0.05)
            assert chi == pytest.approx(0.6131, abs=5e-5)
            assert sigma_t == pytest.approx(9.0 / 16.0 * math.sqrt(self.E * self.W1 / 3.0), rel=1e-9)
        else:
            assert chi == pytest.approx(1.0 / math.sqrt(3.0), rel=1e-12)


class TestDispatch:
    """energy_split and inplane_positive_potential dispatch by split_mode."""

    def test_tm_source_dispatch_matches_direct(self):
        mat = _mat()
        exx = torch.tensor([1e-3])
        eyy = torch.tensor([-5e-4])
        exy = torch.tensor([2e-4])
        direct = tm_source_split(exx, eyy, exy, mat, eps_r=1e-5)
        via_dispatch = energy_split(exx, eyy, exy, mat, split_mode="tm_source", eps_r=1e-5)
        assert float((via_dispatch["psiI"] - direct["psiI"]).abs()) == pytest.approx(0.0, abs=1e-20)
        assert float((via_dispatch["psiII"] - direct["psiII"]).abs()) == pytest.approx(0.0, abs=1e-20)

    def test_voldev_dispatch_matches_direct(self):
        mat = _mat()
        exx = torch.tensor([1e-3])
        eyy = torch.tensor([-5e-4])
        exy = torch.tensor([2e-4])
        direct = voldev_split(exx, eyy, exy, mat)
        via_dispatch = energy_split(exx, eyy, exy, mat, split_mode="voldev")
        assert float((via_dispatch["psiI"] - direct["psiI"]).abs()) == pytest.approx(0.0, abs=1e-20)

    def test_inplane_positive_potential_voldev(self):
        """For the vol/dev split, P+ = psiI + psiII (released by degradation)."""
        mat = _mat()
        exx = torch.tensor([1e-3])
        eyy = torch.tensor([-5e-4])
        exy = torch.tensor([2e-4])
        sp = voldev_split(exx, eyy, exy, mat)
        Pplus = inplane_positive_potential(sp, mat, split_mode="voldev")
        expected = sp["psiI"] + sp["psiII"]
        assert float((Pplus - expected).abs()) == pytest.approx(0.0, abs=1e-20)

    def test_unknown_split_mode_raises(self):
        mat = _mat()
        with pytest.raises((KeyError, AttributeError, ValueError)):
            energy_split(torch.zeros(1), torch.zeros(1), torch.zeros(1),
                         mat, split_mode="nonexistent")

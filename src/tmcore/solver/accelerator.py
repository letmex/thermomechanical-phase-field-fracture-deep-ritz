"""H-space drive accelerator: Anderson mixing with over-relaxation fallback.

One AM iteration maps the drive h fed to the previous phase block to
G(h) = max(H_old, psi(u(alpha(h)))) (history formulation) or to
G(h) = psi(u(alpha(h))) with the floor 0 and weight 1 (variational
formulation, ``variational=True``).  The accelerator returns another drive
for the phase block only; the refreshed (true) trial history is what the step
commits, and alpha is still the phase network's output.  At the fixed point
both coincide.

  relax           h_new = max(H_old, h + omega (G(h) - h)).
  anderson_hybrid Anderson mixing (type II, memory m, area-weighted least
                  squares, gelsd) while the weighted residual keeps falling;
                  a stall (< 10% decrease over ``window`` calls) or a damage
                  increment retreat (< 0.9 x step maximum) switches to relax
                  for the rest of the step.  A residual above 10x the best so
                  far resets the secant history.

Acceptance: a convergence claim is accepted only after plain iterations
(Anderson: ``check`` iterations that must not grow the increment, last <= 1.5x
first; relax: one).
"""

import torch


class DriveAccelerator:
    """Fixed-load AM drive accelerator for one load step."""

    def __init__(self, history, area_T, matprop, gcII, gcII_factor,
                 omega=1.5, memory=5, window=5, check=3, *, variational=False):
        self.omega = float(omega)
        self.memory = int(memory)
        self.window = int(window)
        self.check = int(check)
        if not (1.0 <= self.omega < 2.0):
            raise ValueError("fixed_load_am_drive_relax_omega must be in [1, 2)")
        if self.memory < 1 or self.window < 2 or self.check < 1:
            raise ValueError("anderson memory >= 1, window >= 2, check >= 1 required")
        from ..physics.material import mixed_mode_ratio

        hi = history.HI.detach().reshape(-1)
        hii = history.HII.detach().reshape(-1)
        self.E = int(hi.numel())
        if variational:
            # No history: the drive is the released energy (weight 1) and the
            # only floor is psi >= 0; irreversibility is alpha >= alpha_old.
            self.ratio = 1.0
            self.h_lo = torch.zeros(2 * self.E, device=hi.device, dtype=torch.float64)
        else:
            self.ratio = float(mixed_mode_ratio(matprop, gcII=gcII, gcII_factor=gcII_factor))
            self.h_lo = torch.cat([hi, hii]).to(torch.float64)
        w = torch.sqrt(area_T.detach().reshape(-1).to(device=hi.device, dtype=torch.float64))
        self.weights = torch.cat([w, w])
        self.mode = "anderson"
        self.h_prev = None
        self.hist_h = []
        self.hist_g = []
        self.res_hist = []
        self.inc_peak = 0.0
        self.inc_last = None
        self.check_left = 0
        self.check_deltas = []
        self.check_return = None
        self.n_checks = 0
        self.n_restarts = 0
        self.best_res = float("inf")
        self.switch_reason = ""
        self.last_h_res = float("nan")

    def _relax(self, h, f):
        """Over-relaxed drive, projected onto the floor (H_old or 0)."""
        return torch.maximum(self.h_lo, h + self.omega * f)

    def _reset_anderson(self):
        self.hist_h = []
        self.hist_g = []
        self.res_hist = []
        self.best_res = float("inf")

    def _switch_to_relax(self, reason):
        self.mode = "relax"
        self.switch_reason = reason
        self._reset_anderson()

    def phase_history(self, refreshed):
        """History dict for the phase block with the accelerated HI / HII / He.

        ``refreshed`` is a dict with HI / HII element tensors; it is not
        modified.
        """
        hi = refreshed["HI"].detach().reshape(-1)
        hii = refreshed["HII"].detach().reshape(-1)
        g = torch.cat([hi, hii]).to(torch.float64)
        if self.h_prev is None:
            h_new = g
        else:
            f = g - self.h_prev
            denom = float(torch.max(torch.abs(self.h_prev)).cpu())
            self.last_h_res = (
                float(torch.max(torch.abs(f)).cpu()) / denom if denom > 0.0 else float("inf")
            )
            if self.mode == "check":
                h_new = g
            elif self.mode == "relax":
                h_new = self._relax(self.h_prev, f)
            else:
                res = float(torch.linalg.vector_norm(f * self.weights).cpu())
                if res > 10.0 * self.best_res:
                    self._reset_anderson()
                    self.n_restarts += 1
                self.best_res = min(self.best_res, res)
                stall = (
                    len(self.res_hist) >= self.window
                    and res > 0.9 * self.res_hist[-self.window]
                )
                retreat = self.inc_last is not None and self.inc_last < 0.9 * self.inc_peak
                if stall or retreat:
                    self._switch_to_relax("stall" if stall else "retreat")
                    h_new = self._relax(self.h_prev, f)
                else:
                    self.res_hist.append(res)
                    self.hist_h.append(self.h_prev)
                    self.hist_g.append(g)
                    if len(self.hist_h) > self.memory + 1:
                        self.hist_h.pop(0)
                        self.hist_g.pop(0)
                    if len(self.hist_h) >= 2:
                        F = torch.stack(
                            [(gg - hh) * self.weights for hh, gg in zip(self.hist_h, self.hist_g)],
                            dim=1,
                        )
                        dF = F[:, 1:] - F[:, :-1]
                        gs = torch.stack(self.hist_g, dim=1)
                        dG = gs[:, 1:] - gs[:, :-1]
                        # Least squares on the full (2E x m) matrix with the
                        # rank-revealing gelsd driver (m <= memory).
                        gamma = torch.linalg.lstsq(
                            dF.cpu(), F[:, -1:].cpu(), driver="gelsd"
                        ).solution
                        h_new = torch.maximum(
                            self.h_lo, g - (dG @ gamma.to(dG.device)).reshape(-1)
                        )
                    else:
                        h_new = g
        self.h_prev = h_new
        out = dict(refreshed)
        hi_new = h_new[: self.E].to(dtype=refreshed["HI"].dtype).reshape(refreshed["HI"].shape)
        hii_new = h_new[self.E:].to(dtype=refreshed["HII"].dtype).reshape(refreshed["HII"].shape)
        out["HI"] = hi_new
        out["HII"] = hii_new
        out["He"] = hi_new + self.ratio * hii_new
        return out

    def note_increment(self, inc_max):
        """Record the damage increment of the latest phase output."""
        self.inc_last = float(inc_max)
        self.inc_peak = max(self.inc_peak, self.inc_last)

    def filter_convergence(self, converged, delta_max):
        """Accept convergence only on a plain iteration."""
        if self.mode == "check":
            self.check_deltas.append(float(delta_max))
            self.check_left -= 1
            if self.check_left > 0:
                return False
            self.n_checks += 1
            if self.check_return == "anderson" and not (
                self.check_deltas[-1] <= 1.5 * self.check_deltas[0]
            ):
                self._switch_to_relax("unstable_check")
                return False
            if converged:
                return True
            self.mode = self.check_return
            self._reset_anderson()
            return False
        if converged:
            self.check_return = self.mode
            self.mode = "check"
            self.check_left = self.check if self.check_return == "anderson" else 1
            self.check_deltas = []
        return False

    def restart(self):
        """Restart acceleration state after a mechanics-network jump restart.

        All secant and plain-check history came from the old mechanics
        trajectory.  The restarted phase iteration must begin as at the
        beginning of a load step, while retaining the configured mode.
        """

        self.mode = "anderson"
        self.h_prev = None
        self._reset_anderson()
        self.inc_peak = 0.0
        self.inc_last = None
        self.check_left = 0
        self.check_deltas = []
        self.check_return = None
        self.switch_reason = "mechanics_reinit"

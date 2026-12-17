"""Phase RPROP block on the separate phase network.

Units: energy kN*mm; alpha dimensionless.

Per epoch: decode alpha on the P2 dofs (affine decoder), build the strict
active set, register the release-mask hook (all_below_old: tie_tol = inf;
upper-bound release on), evaluate the frozen-drive P2 AT2 energy, rank the
candidate by the float64 re-evaluation (initial state and final state are
candidates too), and restore the best parameters at the end.  The loss is
log10(E_d) (proximal weight 0).  The mechanics network
must not change: it is asserted bitwise after the block.
"""

import torch

from ..physics.phase import quadratic_phase_history_energy
from ..physics.constraint import phase_release_mask
from ..nn.fields import decode_phase, phase_network_alpha
from .mechanics_block import log10_energy, new_invalid_flag, raise_if_invalid_energy
from .optim import rprop
from .replay import run_epochs


class _ReleaseHook:
    """Backward hook masking the STE pseudo-gradient on the decoded alpha."""

    def __init__(self, active, values, old_box, release_cell):
        self.active = active
        self.values = values
        self.old_box = old_box
        self.release_cell = release_cell

    def __call__(self, grad):
        mask, released = phase_release_mask(
            self.active, self.values, self.old_box, grad,
            tie_tol=float("inf"), release_upper=True,
        )
        self.release_cell.append(released)
        return grad * mask.to(grad.dtype)


def _drive_kwargs(history, config):
    """Element drive of the variational formulation: the current psiI + psiII
    (history.He, weight exactly 1).  The history formulation lets the energy
    recompute HI + r * HII, as before."""
    return {"drive": history.He} if config.formulation == "variational" else {}


def _float64_energy(
    alpha_quadratic, history, matprop, pffmodel, area_T, data64, config,
    phase_viscous_dt_s,
):
    """Phase energy re-evaluated in float64 for candidate ranking
    (``data64`` = data.to_float64(), converted once per block)."""
    return quadratic_phase_history_energy(
        alpha_quadratic.detach().to(torch.float64),
        history.HI,
        history.HII,
        matprop,
        pffmodel,
        area_T,
        data64,
        eta_residual=config.eta_residual,
        gcII=config.gcII,
        gcII_factor=config.gcII_factor,
        alpha_old_quadratic=history.alpha_old_quadratic,
        phase_viscous_etaPF=config.phase_viscous_etaPF_kN_per_mm2_s,
        phase_viscous_dt_s=phase_viscous_dt_s,
        **_drive_kwargs(history, config),
    )


def run_phase_block(
    phase_net, inp, area_T, data, history, matprop, pffmodel, config,
    step_state, num_epochs, mechanics_net,
):
    """One phase block; returns (losses, best_candidate_index).

    ``history`` carries the (possibly accelerated) frozen drive; the committed
    alpha_old_quadratic inside it is the irreversibility floor.  The phase
    network input features use the same 14-column map as the mechanics net.
    """
    coordinates = data.coordinates
    params = list(phase_net.parameters())
    optimizer = rprop(
        params,
        lr=config.separate_phase_lr,
        step_sizes=(min(1.0e-10, config.separate_phase_lr),
                    config.separate_phase_rprop_max_step),
    )
    old_box = torch.clamp(history.alpha_old_quadratic.reshape(-1), 0.0, 1.0)
    if old_box.numel() != coordinates.shape[0]:
        raise ValueError("old_box numel does not match phase-net alpha")
    mech_before = [p.detach().clone() for p in mechanics_net.parameters()]

    # Candidate selection stays on the device: no host synchronisation in
    # the epoch loop.  ``best_phase_energy`` / ``best_candidate_index`` /
    # ``best_params`` follow exactly the former Python rule (strict float64
    # decrease, NaN never selected, ties keep the earlier candidate) through
    # torch.where; the scalars are read once at the end.  Every quantity
    # that changes between epochs is a tensor updated in place, so the
    # loop can be replayed from a CUDA graph (solver/replay.py).
    data64 = data.to_float64()
    device = coordinates.device
    initial_phase_energy = torch.full((), float("nan"), dtype=torch.float64, device=device)
    best_phase_energy = torch.full((), float("inf"), dtype=torch.float64, device=device)
    best_params = [p.detach().clone() for p in params]
    best_candidate_index = torch.zeros((), dtype=torch.int64, device=device)
    candidate_index = torch.zeros((), dtype=torch.int64, device=device)
    invalid = new_invalid_flag(device)
    nonfinite_loss = torch.zeros((), dtype=torch.bool, device=device)

    def selection_energy(alpha_quadratic, energy32):
        """Candidate ranking energy: float64 re-evaluation (formal route,
        separate_phase_select_float64=True; the float32 value is only the
        backward carrier).  A float64 device scalar."""
        del energy32
        return _float64_energy(alpha_quadratic, history, matprop, pffmodel, area_T,
                               data64, config, step_state.time_step_s).detach()

    def consider(energy):
        """Keep the current parameters (candidate ``candidate_index``) if
        ``energy`` is a strict improvement."""
        improved = energy < best_phase_energy
        best_phase_energy.copy_(torch.where(improved, energy, best_phase_energy))
        best_candidate_index.copy_(torch.where(improved, candidate_index, best_candidate_index))
        for best, param in zip(best_params, params):
            best.copy_(torch.where(improved, param.detach(), best))

    def epoch(first):
        optimizer.zero_grad()
        alpha_quadratic = decode_phase(
            phase_network_alpha(phase_net, coordinates, config.domain_extrema,
                                config.mechanics_fourier_frequencies)
        )
        with torch.no_grad():
            active = (
                (alpha_quadratic > 0)
                & (alpha_quadratic < 1)
                & (alpha_quadratic > old_box)
            )
        release_cell = []
        alpha_quadratic.register_hook(
            _ReleaseHook(active, alpha_quadratic.detach(), old_box, release_cell)
        )
        loss_E_d = quadratic_phase_history_energy(
            alpha_quadratic,
            history.HI,
            history.HII,
            matprop,
            pffmodel,
            area_T,
            data,
            eta_residual=config.eta_residual,
            gcII=config.gcII,
            gcII_factor=config.gcII_factor,
            alpha_old_quadratic=history.alpha_old_quadratic,
            phase_viscous_etaPF=config.phase_viscous_etaPF_kN_per_mm2_s,
            phase_viscous_dt_s=step_state.time_step_s,
            **_drive_kwargs(history, config),
        )
        phase_energy_value = selection_energy(alpha_quadratic, loss_E_d)
        if first:
            initial_phase_energy.copy_(phase_energy_value)
        consider(phase_energy_value)
        candidate_index.add_(1)
        loss = log10_energy(loss_E_d, invalid)
        nonfinite_loss.logical_or_(~torch.isfinite(loss.detach()))
        loss.backward()
        optimizer.step()
        return loss.detach()

    losses = run_epochs(epoch, num_epochs, device)
    # Deferred checks, in the former order of the per-epoch checks.
    raise_if_invalid_energy(invalid)
    if bool(nonfinite_loss):
        raise FloatingPointError("non-finite separate phase net loss")
    losses = losses.tolist()

    with torch.no_grad():
        final_alpha_raw = phase_network_alpha(
            phase_net, coordinates, config.domain_extrema,
            config.mechanics_fourier_frequencies,
        )
        final_alpha = decode_phase(final_alpha_raw)
        final_energy32 = quadratic_phase_history_energy(
            final_alpha,
            history.HI,
            history.HII,
            matprop,
            pffmodel,
            area_T,
            data,
            eta_residual=config.eta_residual,
            gcII=config.gcII,
            gcII_factor=config.gcII_factor,
            alpha_old_quadratic=history.alpha_old_quadratic,
            phase_viscous_etaPF=config.phase_viscous_etaPF_kN_per_mm2_s,
            phase_viscous_dt_s=step_state.time_step_s,
            **_drive_kwargs(history, config),
        )
        final_phase_energy = selection_energy(final_alpha, final_energy32)
        if num_epochs <= 0:   # zero-epoch block: the final state is the first candidate
            initial_phase_energy.copy_(final_phase_energy)
        consider(final_phase_energy)
        for dst, best in zip(params, best_params):
            dst.copy_(best)
        for before, now in zip(mech_before, mechanics_net.parameters()):
            if not torch.equal(
                before.reshape(-1).view(torch.uint8),
                now.detach().reshape(-1).view(torch.uint8),
            ):
                raise RuntimeError("mechanics net changed during the phase block")
    # Relative energy decrease of the block (monitoring only): the formal
    # route's "best candidate is always the initial state" signature means
    # this is exactly 0 at a phase fixed point.
    initial_phase_energy = float(initial_phase_energy)
    best_phase_energy = float(best_phase_energy)
    rel_decrease = 0.0
    if initial_phase_energy > 0.0:
        rel_decrease = (initial_phase_energy - best_phase_energy) / initial_phase_energy
    return losses, int(best_candidate_index), rel_decrease

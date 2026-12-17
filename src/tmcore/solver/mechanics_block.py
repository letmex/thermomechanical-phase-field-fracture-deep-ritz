"""Mechanics RPROP block: fixed budget, no early stopping.

Units: energy kN*mm, displacement mm.

    loss = log10(E_el) - W_ext / (ln(10) * max(E_el.detach(), tiny))
           + weight_decay * sum_W ||W||^2

The phase term is zero in this block (mechanics_only: fixed damage input,
detached) and essential boundaries are imposed by an exact output lift.
The detached denominator makes the physical gradient equal to the total
potential gradient scaled by the current elastic energy.  The loss value
need not order signed total potentials: this block uses a fixed RPROP
budget without early stopping or candidate selection.  Only "weight" matrices are
penalized; trainable activation slopes and biases are not.
"""

import math

import torch

from ..physics.elastic import mechanics_elastic_energy, traction_external_work
from .optim import rprop
from .replay import run_epochs


def log10_energy(energy, invalid=None):
    """log10 of a non-negative scalar energy (clamped at the dtype tiny).

    Without ``invalid`` a non-finite or negative energy raises at once
    (each check reads the device value back, a host synchronisation).
    The training loops pass ``invalid``, a device bool tensor that
    accumulates the failures without a sync, and raise through
    :func:`raise_if_invalid_energy` once the block is done.
    """
    energy = torch.as_tensor(energy)
    if energy.numel() != 1:
        raise ValueError("log10 energy expects a scalar energy")
    energy = energy.reshape(())
    detached = energy.detach()
    if invalid is None:
        if not bool(torch.isfinite(detached).item()):
            raise ValueError("log10 energy requires a finite scalar energy")
        if bool((detached < 0).item()):
            raise ValueError("log10 energy requires a non-negative scalar energy")
    else:
        # Bit 1: non-finite, bit 2: negative (reported in that order).
        invalid.bitwise_or_(torch.where(torch.isfinite(detached), 0, 1)
                            + torch.where(detached < 0, 2, 0))
    min_positive = torch.finfo(energy.dtype).tiny
    return torch.log10(torch.clamp(energy, min=min_positive))


def new_invalid_flag(device):
    """Device accumulator of deferred energy checks (see log10_energy)."""
    return torch.zeros((), dtype=torch.int64, device=device)


def raise_if_invalid_energy(invalid):
    """Raise the error log10_energy would have raised (one host read)."""
    flags = int(invalid)
    if flags & 1:
        raise ValueError("log10 energy requires a finite scalar energy")
    if flags & 2:
        raise ValueError("log10 energy requires a non-negative scalar energy")


def weight_decay_penalty(net):
    """sum of squares over all weight matrices (there is no alpha row)."""
    loss_reg = 0.0
    for name, param in net.named_parameters():
        if "weight" not in name:
            continue
        loss_reg = loss_reg + torch.sum(param**2)
    return loss_reg


def mechanics_energy_loss(elastic_energy, external_work, invalid=None):
    """Scale the total-potential gradient without taking its signed logarithm.

    At a positive elastic energy above the dtype floor, the gradient is
    ``grad(E_el - W_ext) / (ln(10) * E_el)``.  The external-work denominator
    is detached so it adds no spurious energy-dependent force term.  The
    zero-work correction is exactly zero, preserving the original loss and
    gradient without a loading-mode branch.  The floor also covers the
    zero-displacement initial state of a pure-traction problem.
    """
    loss_log10 = log10_energy(elastic_energy, invalid)
    denominator = math.log(10.0) * torch.clamp(
        elastic_energy.detach(), min=torch.finfo(elastic_energy.dtype).tiny,
    )
    return loss_log10 - external_work / denominator


def evaluate_mechanics_loss(
    net, inp, T_conn, area_T, data, alpha_mech_p2, alpha_old_quadratic,
    temperature, matprop, config, step_state, diagnostics=None, invalid=None,
):
    """Mechanics block objective at the current parameters (u, v from net).

    ``invalid``: deferred energy-check accumulator (see log10_energy).
    """
    from ..nn.fields import displacement_fields_for_state

    u, v = displacement_fields_for_state(
        net, inp, config.domain_extrema, step_state.mechanics_output_scale_mm,
        config.mechanics_fourier_frequencies,
        step_state,
    )
    loss_E_el = mechanics_elastic_energy(
        inp, u, v, area_T, T_conn, data,
        alpha_quadratic=alpha_mech_p2,
        alpha_old_quadratic=alpha_old_quadratic,
        thermal_temperature=temperature,
        thermal_alpha_T=config.thermal_alpha_T,
        thermal_Tref=config.thermal_Tref,
        matprop=matprop,
        tm_eps_r=config.tm_eps_r,
        eta_residual=config.eta_residual,
        split_mode=config.split_mode,
        thermal_strain=config.thermal_strain_mode,
    )
    external_work = traction_external_work(
        inp, u, v, line_edges_by_entity=step_state.line_edges_by_entity,
        traction=step_state.traction_values,
    )
    total_energy = loss_E_el - external_work
    loss_var = mechanics_energy_loss(loss_E_el, external_work, invalid)
    loss_reg = weight_decay_penalty(net) if config.weight_decay != 0 else 0.0
    loss = loss_var + config.weight_decay * loss_reg
    if diagnostics is not None:
        # Reuse this evaluation for reporting; do not repeat a physics or
        # network pass just to distinguish the loss from signed potential.
        diagnostics.update(
            mechanics_elastic_energy=loss_E_el.detach(),
            mechanics_external_work=external_work.detach(),
            mechanics_total_potential=total_energy.detach(),
        )
    return loss, loss_var, total_energy


def run_mechanics_block(
    net, inp, T_conn, area_T, data, alpha_mech_p2, alpha_old_quadratic,
    temperature, matprop, config, step_state, num_epochs, lr_override=None,
    diagnostics=None,
):
    """One fresh-Rprop block (lr = mechanics_rprop_lr, cap 50), fixed budget.

    Returns the per-epoch loss list; the network is updated in place.  The
    optimizer is rebuilt every AM iteration and never stops early
    (mechanics_rprop_early_stopping=False).
    """
    # The override is used only by the mechanics restart after a crack jump.  The ordinary
    # path keeps the configured learning rate and operation order unchanged.
    mechanics_lr = config.mechanics_rprop_lr if lr_override is None else float(lr_override)
    optimizer = rprop(
        net.parameters(),
        lr=mechanics_lr,
        step_sizes=(min(1.0e-10, mechanics_lr), 50),
    )
    # No host synchronisation inside the epoch loop: the losses stay on the
    # device and the energy checks accumulate in ``invalid``; both are read
    # once after the loop (values unchanged, failures raised then).  On CUDA
    # the epochs are replayed from a CUDA graph (solver/replay.py).
    invalid = new_invalid_flag(inp.device)

    def epoch(_first):
        # Same kernel sequence as optimizer.step(closure): RPROP evaluates
        # the closure exactly once before its update.
        optimizer.zero_grad()
        loss, _loss_var, _total_energy = evaluate_mechanics_loss(
            net, inp, T_conn, area_T, data, alpha_mech_p2,
            alpha_old_quadratic, temperature, matprop, config, step_state,
            diagnostics=diagnostics, invalid=invalid,
        )
        loss.backward()
        optimizer.step()
        return loss.detach()

    losses = run_epochs(epoch, num_epochs, inp.device)
    raise_if_invalid_energy(invalid)
    return losses.tolist()

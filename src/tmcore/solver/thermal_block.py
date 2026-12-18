"""Thermal block: Adam -> RPROP (early stop) -> LBFGS on the heat energy.

Units: see physics.heat (energy W/m).  One sequence per load step: its
inputs - previous temperature, boundary temperature, committed-alpha
conductivity - are constant within a step, so repeating it in every AM
iteration would return the same temperature bitwise.

RelativeChangeEarlyStopping and the epoch loop of _fit_block are adapted from
source/fit.py::EarlyStopping / fit of the public code of Manav et al. (2024),
GPL-3.0.
"""

import torch

from ..physics.heat import heat_energy_fields
from .optim import rprop


class RelativeChangeEarlyStopping:
    """Stop after ``tol_steps`` consecutive epochs with relative loss change
    below ``min_delta`` (production EarlyStopping, thermal + rate use)."""

    def __init__(self, tol_steps=10, min_delta=1e-3, device="cpu"):
        self.tol_steps = torch.tensor([tol_steps], dtype=torch.int, device=device)
        self.min_delta = torch.tensor([min_delta], dtype=torch.float, device=device)
        self.counter = torch.tensor([0], dtype=torch.int, device=device)
        self.early_stop = False

    def __call__(self, train_loss, train_loss_prev):
        delta = torch.abs(train_loss - train_loss_prev) / (
            torch.abs(train_loss_prev) + 1e-16
        )
        if delta > self.min_delta:
            self.counter = self.counter * 0
        else:
            self.counter += 1
            if self.counter >= self.tol_steps:
                self.early_stop = True


def _positive_energy_scale(heat_energy, floor):
    """max(|E|, floor) as a Python float (production _positive_thermal_energy_scale)."""
    detached = torch.abs(heat_energy.detach()).reshape(())
    if not bool(torch.isfinite(detached).item()):
        raise ValueError("thermal energy scale requires a finite heat energy")
    return max(float(detached.cpu()), float(floor))


def evaluate_thermal_loss(
    temp_field, inp, T_conn, area_T, config, step_state, conductivity_alpha_elem,
    energy_scale,
):
    """Dimensionless heat loss of one evaluation (verbatim order).

    ``energy_scale`` is frozen at block entry (production stores it in the
    training dict for the duration of one fit_thermal_tm_block call).
    """
    temperature, gradient_field = temp_field.temperature_and_gradient_field(inp)
    heat_energy, _fields = heat_energy_fields(
        inp,
        temperature,
        area_T,
        T_conn,
        thermal_k0_W_per_mK=config.thermal_k0_W_per_mK,
        previous_temperature_K=step_state.previous_temperature_K,
        time_step_s=step_state.time_step_s,
        thermal_rho_kg_per_m3=config.thermal_rho_kg_per_m3,
        thermal_c_J_per_kgK=config.thermal_c_J_per_kgK,
        alpha=conductivity_alpha_elem,
        damage_dependent_conductivity=config.thermal_damage_conductivity,
        thermal_conductivity_residual=config.thermal_conductivity_residual,
        temperature_gradient_field_K=gradient_field,
        line_edges_by_entity=step_state.line_edges_by_entity,
        heat_flux=step_state.heat_flux_values,
        convection=step_state.convection_values,
        heat_source_Q_W_per_m3=step_state.heat_source_Q_W_per_m3,
    )
    loss_var = heat_energy / torch.as_tensor(
        energy_scale, device=heat_energy.device, dtype=heat_energy.dtype
    )
    loss_reg = _weight_l2_penalty(temp_field.net)
    loss = loss_var + config.weight_decay * loss_reg
    return loss, loss_var, heat_energy


def _weight_l2_penalty(net):
    loss_reg = 0.0
    for name, param in net.named_parameters():
        if "weight" not in name:
            continue
        loss_reg = loss_reg + torch.sum(param**2)
    return loss_reg


def _make_optimizer(parameters, optimizer_type, config):
    parameters = list(parameters)
    if optimizer_type == "ADAM":
        return torch.optim.Adam(
            parameters,
            lr=float(config.thermal_adam_lr),
            betas=(0.9, 0.999),
            eps=1.0e-12,
        )
    if optimizer_type == "LBFGS":
        max_iter = int(config.thermal_lbfgs_max_iter)
        return torch.optim.LBFGS(
            parameters,
            lr=0.2,
            max_iter=max_iter,
            max_eval=max(2 * max_iter, max_iter + 20),
            history_size=min(100, max_iter),
            line_search_fn="strong_wolfe",
            tolerance_change=1.0e-12,
            tolerance_grad=1.0e-10,
        )
    if optimizer_type == "RPROP":
        return rprop(parameters, lr=1e-5, step_sizes=(1e-10, 50))
    raise ValueError("optimizer type not recognized: %r" % optimizer_type)


def _fit_block(temp_field, inp, T_conn, area_T, config, step_state,
               conductivity_alpha_elem, optimizer, num_epochs, min_delta):
    """One optimizer stage over ``num_epochs`` (closure loop verbatim).

    The dimensionless energy scale is frozen at the block-entry heat energy,
    exactly as production's fit_thermal_tm_block does for its duration.
    """
    loss_data = []
    early_stopping = None
    loss_prev = torch.tensor([0.0], device=area_T.device)
    if min_delta is not None:
        early_stopping = RelativeChangeEarlyStopping(
            tol_steps=10, min_delta=min_delta, device=area_T.device
        )
    closure_metrics = None
    _initial_energy, _entry_fields = _block_entry_energy(
        temp_field, inp, T_conn, area_T, config, step_state,
        conductivity_alpha_elem
    )
    energy_scale = _positive_energy_scale(
        _initial_energy, config.thermal_energy_scale_floor_W_per_m
    )

    def closure():
        nonlocal closure_metrics
        optimizer.zero_grad()
        loss, loss_var, heat_energy = evaluate_thermal_loss(
            temp_field, inp, T_conn, area_T, config, step_state, conductivity_alpha_elem,
            energy_scale,
        )
        # No finiteness raise here (production has none): a non-finite trial
        # loss inside the LBFGS line search is handled by its own backtracking.
        closure_metrics = (loss.detach(), loss_var.detach(), heat_energy.detach())
        loss.backward()
        return loss

    for epoch in range(num_epochs):
        step_result = optimizer.step(closure=closure)
        if closure_metrics is None or isinstance(optimizer, torch.optim.LBFGS) \
                or early_stopping is not None:
            loss, loss_var, heat_energy = evaluate_thermal_loss(
                temp_field, inp, T_conn, area_T, config, step_state, conductivity_alpha_elem,
                energy_scale,
            )
        else:
            loss, loss_var, heat_energy = closure_metrics
        loss_data.append(loss.item())
        last_loss = loss.detach() if torch.is_tensor(loss) else step_result
        if early_stopping is not None:
            current = last_loss if last_loss is not None else torch.tensor(
                loss_data[-1], device=area_T.device
            )
            early_stopping(current, loss_prev)
            if early_stopping.early_stop:
                break
            loss_prev = current.detach()
    return loss_data


def _block_entry_energy(temp_field, inp, T_conn, area_T, config, step_state,
                        conductivity_alpha_elem):
    """Heat energy at the current parameters (block-entry scale source)."""
    temperature, gradient_field = temp_field.temperature_and_gradient_field(inp)
    return heat_energy_fields(
        inp,
        temperature,
        area_T,
        T_conn,
        thermal_k0_W_per_mK=config.thermal_k0_W_per_mK,
        previous_temperature_K=step_state.previous_temperature_K,
        time_step_s=step_state.time_step_s,
        thermal_rho_kg_per_m3=config.thermal_rho_kg_per_m3,
        thermal_c_J_per_kgK=config.thermal_c_J_per_kgK,
        alpha=conductivity_alpha_elem,
        damage_dependent_conductivity=config.thermal_damage_conductivity,
        thermal_conductivity_residual=config.thermal_conductivity_residual,
        temperature_gradient_field_K=gradient_field,
        line_edges_by_entity=step_state.line_edges_by_entity,
        heat_flux=step_state.heat_flux_values,
        convection=step_state.convection_values,
        heat_source_Q_W_per_m3=step_state.heat_source_Q_W_per_m3,
    )


def run_thermal_sequence(temp_field, inp, T_conn, area_T, config, step_state,
                         conductivity_alpha_elem):
    """Adam -> RPROP (early stopping) -> LBFGS; the production epoch keys are
    thermal_adam_epochs / n_epochs_RPROP / thermal_lbfgs_steps."""
    loss_data = []
    if config.thermal_adam_epochs > 0:
        optimizer = _make_optimizer(temp_field.net.parameters(), "ADAM", config)
        loss_data += _fit_block(
            temp_field, inp, T_conn, area_T, config, step_state,
            conductivity_alpha_elem, optimizer, config.thermal_adam_epochs, None,
        )
    if config.n_epochs_RPROP > 0:
        optimizer = _make_optimizer(temp_field.net.parameters(), "RPROP", config)
        loss_data += _fit_block(
            temp_field, inp, T_conn, area_T, config, step_state,
            conductivity_alpha_elem, optimizer, config.n_epochs_RPROP,
            config.optim_rel_tol,
        )
    if config.thermal_lbfgs_steps > 0:
        optimizer = _make_optimizer(temp_field.net.parameters(), "LBFGS", config)
        loss_data += _fit_block(
            temp_field, inp, T_conn, area_T, config, step_state,
            conductivity_alpha_elem, optimizer, config.thermal_lbfgs_steps, None,
        )
    return loss_data

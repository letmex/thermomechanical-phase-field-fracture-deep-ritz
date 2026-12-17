"""One load step: thermal block once, fixed-load AM iterations, commit.

Per step:
  1. thermal block once with the committed alpha in the conductivity;
  2. freeze the temperature, set the thermal-characteristic output scale;
  3. AM iterations i = 0, 1, ...: mechanics block (fixed damage) ->
     refresh the drive from the current displacement (history formulation:
     H = max(H_old, psi(u)); variational formulation: psi(u) itself, weight
     1, no history) -> accelerate the drive (Anderson hybrid) -> phase block
     on the accelerated drive -> convergence decision (rate + drift +
     accelerator check);
  4. commit: alpha <- max(clamp01(phase net P2), clamp01(alpha_old)),
     H <- last refreshed true drive, T_prev <- this step's temperature.
     In the variational formulation the stored HI / HII are the current
     psiI / psiII (diagnostics only; nothing is bounded by them).
"""

from dataclasses import dataclass, field

import torch

from ..mesh.p2 import quadratic_phase_interpolate
from ..physics.constraint import project_alpha_01, project_alpha_irreversible
from ..physics.material import mixed_mode_ratio
from ..physics.history import HistoryState, commit_history_from_fields, psi_split_from_displacement
from ..nn.fields import (
    displacement_fields_for_state,
    phase_network_alpha,
    decode_phase,
    compute_mechanics_output_scale_mm,
)
from .thermal_block import run_thermal_sequence
from .mechanics_block import run_mechanics_block
from .phase_block import run_phase_block
from .accelerator import DriveAccelerator
from .convergence import AMConvergenceTracker
from .mechanics_restart import (
    mechanics_jump_config,
    retrain_mechanics_after_jump,
    should_restart,
)


@dataclass
class AMIterationLog:
    """Quantities of one AM iteration (one am_iterations.csv row)."""

    iteration: int
    inc_max: float = float("nan")
    inc_avg: float = float("nan")
    inc_proc: float = float("nan")
    delta_max: float = float("nan")
    delta_avg: float = float("nan")
    drift_max: float = float("nan")
    drift_proc_rel: float = float("nan")
    rhohat_max: float = float("nan")
    rhohat_avg: float = float("nan")
    err_est_max: float = float("nan")
    err_est_avg: float = float("nan")
    accel_mode: str = ""
    accel_checks: int = 0
    accel_h_res: float = float("nan")
    converged: bool = False
    mechanics_jump_reinit: int = 0
    phase_best_index: int = 0
    phase_energy_rel_decrease: float = float("nan")
    thermal_seconds: float = 0.0
    mechanics_seconds: float = 0.0
    mechanics_elastic_energy: float = float("nan")
    mechanics_external_work: float = float("nan")
    mechanics_total_potential: float = float("nan")
    phase_seconds: float = 0.0
    iteration_seconds: float = 0.0
    # Trend-gate record of this iteration (AMConvergenceTracker.trend_record;
    # None when fixed_load_am_trend_gate is off).  Written to trend_gate.csv,
    # not to am_iterations.csv, so the existing columns are unchanged.
    trend: tuple = None


@dataclass
class StepResult:
    """Committed state and per-step quantities (explicit returns)."""

    am_logs: list = field(default_factory=list)
    converged: bool = False
    iterations_used: int = 0
    temperature_K: object = None
    u: object = None
    v: object = None
    alpha_committed_p2: object = None
    alpha_centroid: object = None
    top_reaction_kN_per_mm: float = None
    reactions: dict = field(default_factory=dict)


def _refresh_drive(history, split, ratio, variational):
    """Drive of the next phase block from the current element energies.

    History formulation: H = max(H_committed, psi), He = HI + r HII.
    Variational formulation: the floors are zero, so H = psi and
    He = psiI + psiII (``ratio`` is 1.0 there).
    """
    if variational:
        zeros = torch.zeros_like(split["psiI"])
        return commit_history_from_fields(zeros, zeros, split["psiI"], split["psiII"], ratio=1.0)
    return commit_history_from_fields(
        history.HI, history.HII, split["psiI"], split["psiII"], ratio=ratio
    )


@torch.no_grad()
def _drive_from_displacement(mech_net, inp, T_conn, area_T, matprop, temperature,
                             cfg, step_state, history, ratio, variational):
    """(element energy split, refreshed drive) of the current displacement.

    Computed without an autograd graph.  The refreshed drive is
    detached anyway (commit_history_from_fields), and the split is read only
    by the commit, which detaches it as well.  Grad mode only decides whether
    autograd records; the forward kernels are the same, so the values are
    bitwise those of the former grad-mode code
    (tests/unit/test_drive_refresh_no_grad.py).  The former graph, kept alive
    by the loop variables u, v and split, held the mechanics network's
    activations at every P1 node through the phase block and the next
    mechanics block: about 1.1 GB for the 4 x 800 network on gen_p050.
    """
    u, v = displacement_fields_for_state(
        mech_net, inp, cfg.domain_extrema, step_state.mechanics_output_scale_mm,
        cfg.mechanics_fourier_frequencies,
        step_state,
    )
    split = psi_split_from_displacement(
        inp, u, v, area_T, T_conn, matprop,
        thermal_temperature=temperature,
        thermal_Tref=cfg.thermal_Tref,
        thermal_alpha_T=cfg.thermal_alpha_T,
        eps_r=cfg.tm_eps_r,
        split_mode=cfg.split_mode,
    )
    return split, _refresh_drive(history, split, ratio, variational)


class _PhaseDrive:
    """History view handed to the phase block: accelerated HI / HII with the
    committed alpha_old_quadratic as the irreversibility floor."""

    def __init__(self, drive, history):
        self.HI = drive["HI"]
        self.HII = drive["HII"]
        self.He = drive["He"]
        self.alpha_old_quadratic = history.alpha_old_quadratic


def _effective_trial_alpha_p2(phase_net, data, history, cfg):
    """max(clamp01(phase net P2), clamp01(alpha_old_quadratic)) (detached).

    Evaluated on all P2 dofs.
    """
    with torch.no_grad():
        alpha_nodes = decode_phase(
            phase_network_alpha(phase_net, data.coordinates, cfg.domain_extrema,
                                cfg.mechanics_fourier_frequencies)
        )
        box = torch.clamp(alpha_nodes, 0.0, 1.0)
        old = torch.clamp(history.alpha_old_quadratic.reshape(-1), 0.0, 1.0)
        return torch.maximum(box, old).detach().clone()


def run_load_step(mech_net, phase_net, temp_field, inp, T_conn, area_T, data,
                  history, matprop, pffmodel, cfg, step_state,
                  top_nodes=None, on_iteration=None):
    """Run one load step in place (history / step_state are updated).

    ``on_iteration(log, mechanics_losses, phase_losses)``, if given, is called
    after every AM iteration with its AMIterationLog and the per-epoch losses
    of the two blocks (host lists the blocks return anyway); it observes only
    (live monitoring, io.outputs.LiveRecorder).
    """
    import time

    am_logs = []

    # 1. Thermal block once; conductivity alpha = committed vertex alpha.
    t0 = time.perf_counter()
    run_thermal_sequence(
        temp_field, inp, T_conn, area_T, cfg, step_state,
        conductivity_alpha_elem=history.alpha_old,
    )
    thermal_seconds = time.perf_counter() - t0

    # 2. Freeze temperature and set the displacement output scale.
    fixed_temperature = temp_field.temperature(inp).detach()
    step_state.mechanics_output_scale_mm = compute_mechanics_output_scale_mm(
        fixed_temperature, cfg.thermal_Tref, cfg.thermal_alpha_T,
        cfg.domain_extrema,
        cfg.mechanics_output_scale_delta_T_floor_K,
        cfg.mechanics_output_scale_factor,
        top_displacement_mm=step_state.top_displacement_mm,
        traction_values=step_state.traction_values,
        mat_E=cfg.mat_E,
        dirichlet_values=(
            [value for _side, value in (step_state.u_side_values or ())]
            + [value for _side, value in (step_state.v_side_values or ())]
        ),
    )

    variational = cfg.formulation == "variational"
    # Drive weight of psiII: exactly 1 in the variational formulation.
    ratio = 1.0 if variational else mixed_mode_ratio(
        matprop, gcII=cfg.gcII, gcII_factor=cfg.gcII_factor)
    accelerator = DriveAccelerator(
        history, area_T, matprop, cfg.gcII, cfg.gcII_factor,
        omega=cfg.fixed_load_am_drive_relax_omega,
        memory=cfg.fixed_load_am_anderson_memory,
        window=cfg.fixed_load_am_anderson_window,
        check=cfg.fixed_load_am_anderson_check,
        variational=variational,
    )
    tracker = AMConvergenceTracker(cfg)
    jump_controls = mechanics_jump_config(cfg)
    jump_restarted = False
    old_p2 = torch.clamp(history.alpha_old_quadratic.reshape(-1), 0.0, 1.0)
    vertex_count = data.vertex_count

    converged = False
    iterations_used = 0
    refreshed = None
    split = None
    eff_p2 = None
    for iteration in range(cfg.fixed_load_am_max_iterations):
        iter_t0 = time.perf_counter()
        iterations_used = iteration + 1

        # (a) Mechanics block: fixed damage = committed (i = 0) or the
        # previous iteration's effective trial alpha (i >= 1).
        alpha_mech_p2 = history.alpha_old_quadratic if iteration == 0 else eff_p2
        mech_t0 = time.perf_counter()
        mechanics_diagnostics = {}
        mechanics_losses = run_mechanics_block(
            mech_net, inp, T_conn, area_T, data, alpha_mech_p2,
            history.alpha_old_quadratic, fixed_temperature, matprop, cfg,
            step_state, cfg.mechanics_rprop_epochs,
            diagnostics=mechanics_diagnostics,
        )
        mechanics_seconds = time.perf_counter() - mech_t0

        # (b) Refresh the true drive from the current displacement (without an
        # autograd graph, see _drive_from_displacement).
        split, refreshed = _drive_from_displacement(
            mech_net, inp, T_conn, area_T, matprop, fixed_temperature, cfg,
            step_state, history, ratio, variational,
        )

        # (c) Accelerated drive for the phase block only (commit still uses
        # the true refreshed history).
        phase_t0 = time.perf_counter()
        drive = accelerator.phase_history(refreshed)

        # (d) Phase block on the accelerated drive.
        phase_losses, phase_best_index, phase_rel_decrease = run_phase_block(
            phase_net, inp, area_T, data,
            _PhaseDrive(drive, history), matprop, pffmodel, cfg, step_state,
            cfg.separate_phase_epochs, mech_net,
        )
        phase_seconds = time.perf_counter() - phase_t0

        # (e) Convergence decision on the effective trial alpha.
        eff_p2 = _effective_trial_alpha_p2(phase_net, data, history, cfg)
        metrics = tracker.evaluate(eff_p2, old_p2, T_conn, area_T, vertex_count)
        # Store this iteration's effective trial alpha: the next iteration's
        # delta (and therefore every convergence clause) depends on it.
        tracker.remember(eff_p2)
        accelerator.note_increment(metrics["inc_max"])
        converged = accelerator.filter_convergence(
            metrics["converged"], metrics["delta_max"]
        )
        # Mechanics restart: a converged iterate with a sufficiently large damage jump
        # is logged first, then forces one mechanics-network restart and fresh
        # convergence/acceleration history before the AM loop continues.
        jump_reinit_now = bool(
            converged
            and should_restart(
                iteration, cfg.fixed_load_am_max_iterations,
                metrics["inc_max"], jump_restarted, jump_controls,
            )
        )
        if jump_reinit_now:
            converged = False
        am_logs.append(AMIterationLog(
            iteration=iteration,
            inc_max=metrics["inc_max"], inc_avg=metrics["inc_avg"],
            inc_proc=metrics["inc_proc"],
            delta_max=metrics["delta_max"], delta_avg=metrics["delta_avg"],
            drift_max=metrics["drift_max"],
            drift_proc_rel=metrics["drift_proc_rel"],
            rhohat_max=metrics["rhohat_max"], rhohat_avg=metrics["rhohat_avg"],
            err_est_max=metrics["err_est_max"], err_est_avg=metrics["err_est_avg"],
            accel_mode=accelerator.mode, converged=converged,
            accel_checks=accelerator.n_checks, accel_h_res=accelerator.last_h_res,
            mechanics_jump_reinit=int(jump_reinit_now),
            phase_best_index=phase_best_index,
            phase_energy_rel_decrease=phase_rel_decrease,
            thermal_seconds=thermal_seconds if iteration == 0 else 0.0,
            mechanics_seconds=mechanics_seconds, phase_seconds=phase_seconds,
            # These are the final RPROP closure values before its last update;
            # recording them adds no extra forward or backward evaluation.
            mechanics_elastic_energy=float(mechanics_diagnostics.get("mechanics_elastic_energy", float("nan"))),
            mechanics_external_work=float(mechanics_diagnostics.get("mechanics_external_work", float("nan"))),
            mechanics_total_potential=float(mechanics_diagnostics.get("mechanics_total_potential", float("nan"))),
            iteration_seconds=time.perf_counter() - iter_t0,
            trend=tracker.trend_record if cfg.fixed_load_am_trend_gate else None,
        ))
        if on_iteration is not None:
            on_iteration(am_logs[-1], mechanics_losses, phase_losses)
        if jump_reinit_now:
            # The current effective trial alpha is the load held fixed during
            # the fresh mechanics-only training block.
            retrain_mechanics_after_jump(
                mech_net, inp, T_conn, area_T, data,
                eff_p2, history.alpha_old_quadratic, fixed_temperature,
                matprop, cfg, step_state, jump_controls,
            )
            jump_restarted = True
            tracker.restart_after_mechanics_jump()
            accelerator.restart()
            continue
        if converged:
            break

    # 3. Commit (P2 branch):
    # u/v and psi are unchanged by the phase block, so max(H_refreshed, psi)
    # is the refreshed history; alpha is projected against alpha_old.
    with torch.no_grad():
        u, v = displacement_fields_for_state(
            mech_net, inp, cfg.domain_extrema, step_state.mechanics_output_scale_mm,
            cfg.mechanics_fourier_frequencies,
            step_state,
        )
        alpha_raw_p2 = decode_phase(
            phase_network_alpha(phase_net, data.coordinates, cfg.domain_extrema,
                                cfg.mechanics_fourier_frequencies)
        )
        alpha_box = project_alpha_01(alpha_raw_p2)
        alpha_committed_p2, _delta = project_alpha_irreversible(
            alpha_box, torch.clamp(history.alpha_old_quadratic, 0.0, 1.0)
        )
        _aq, _gq, alpha_centroid, _gc = quadratic_phase_interpolate(
            alpha_committed_p2, data
        )
        new_history = commit_history_from_fields(
            refreshed["HI"], refreshed["HII"], split["psiI"], split["psiII"],
            ratio=ratio,
        )
        history.HI = new_history["HI"]
        history.HII = new_history["HII"]
        history.He = new_history["He"]
        history.alpha_old = alpha_committed_p2[:vertex_count].detach().clone()
        history.alpha_old_quadratic = alpha_committed_p2.detach().clone()
        step_state.previous_temperature_K = fixed_temperature.detach().clone()

    # 4. Energy-conjugate top-boundary reaction (W4; porous case keeps the
    # value but its schedule displacement is 0).
    top_reaction = None
    reactions = {}
    from ..physics.reaction import top_reaction_kN_per_mm, boundary_reaction_kN_per_mm
    if top_nodes is not None and len(top_nodes) > 0:
        top_reaction = top_reaction_kN_per_mm(
            inp, u, v, area_T, T_conn, data,
            alpha_quadratic=history.alpha_old_quadratic,
            alpha_old_quadratic=history.alpha_old_quadratic,
            thermal_temperature=fixed_temperature,
            thermal_alpha_T=cfg.thermal_alpha_T,
            thermal_Tref=cfg.thermal_Tref,
            matprop=matprop, tm_eps_r=cfg.tm_eps_r,
            eta_residual=cfg.eta_residual, top_nodes=top_nodes,
            line_edges_by_entity=step_state.line_edges_by_entity,
            traction=step_state.traction_values,
            split_mode=cfg.split_mode,
            thermal_strain=cfg.thermal_strain_mode,
        )
    for name, nodes in (step_state.essential_node_groups or {}).items():
        reactions[name] = float(boundary_reaction_kN_per_mm(
            inp, u, v, area_T, T_conn, data,
            alpha_quadratic=history.alpha_old_quadratic,
            alpha_old_quadratic=history.alpha_old_quadratic,
            thermal_temperature=fixed_temperature,
            thermal_alpha_T=cfg.thermal_alpha_T,
            thermal_Tref=cfg.thermal_Tref, matprop=matprop,
            tm_eps_r=cfg.tm_eps_r, eta_residual=cfg.eta_residual,
            nodes=nodes.to(inp.device), field=name[0],
            line_edges_by_entity=step_state.line_edges_by_entity,
            traction=step_state.traction_values,
            split_mode=cfg.split_mode,
            thermal_strain=cfg.thermal_strain_mode,
        ).cpu())

    return StepResult(
        am_logs=am_logs,
        converged=converged,
        iterations_used=iterations_used,
        temperature_K=fixed_temperature,
        u=u.detach(), v=v.detach(),
        alpha_committed_p2=alpha_committed_p2.detach(),
        alpha_centroid=alpha_centroid.detach(),
        top_reaction_kN_per_mm=(
            float(top_reaction.detach().cpu()) if top_reaction is not None else None
        ),
        reactions=reactions,
    )

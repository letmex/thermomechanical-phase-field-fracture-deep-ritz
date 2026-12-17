"""Real small-mesh AM integration and one damage-jump restart.

Only this synthetic fixture uses small networks and short optimizer budgets.
The thermal, mechanics, phase, convergence, accelerator and commit kernels
remain real.  Observing wrappers record events without replacing their
results, so the tests exercise the actual coupled control flow.
"""

import csv
import math
from pathlib import Path

import pytest
import torch

from tmcore.config import SimulationConfig, StepState
from tmcore.io.outputs import append_am_iteration_row
from tmcore.mesh.p2 import prepare_quadratic_phase_data
from tmcore.nn.fields import decode_phase, phase_network_alpha
from tmcore.physics.history import initialize_history, psi_split_from_displacement
from tmcore.physics.material import MaterialProperties, PFFModel, mixed_mode_ratio
from tmcore.solver import am_step
from tmcore.solver.simulation import build_models


def _context(*, initial_phase=0.0, restart=False, max_iterations=20):
    """Four P1 triangles with interior node and a full shared-edge P2 phase."""
    cfg = SimulationConfig(
        mesh_file=Path("unused.msh"), schedule_file=Path("unused.csv"),
        boundary_file=Path("unused.toml"),
        mechanics_hidden_layers=2, mechanics_neurons=8,
        phase_hidden_layers=2, phase_neurons=8,
        thermal_hidden_layers=2, thermal_neurons=6,
        mechanics_fourier_frequencies=(),
        thermal_adam_epochs=1, n_epochs_RPROP=2,
        thermal_lbfgs_steps=1, thermal_lbfgs_max_iter=2,
        mechanics_rprop_epochs=2, separate_phase_epochs=2,
        mechanics_jump_reinit_epochs=3, mechanics_jump_reinit_lr=2.0e-6,
        mechanics_jump_reinit_seed=99,
        fixed_load_am_max_iterations=max_iterations,
        fixed_load_am_abs_tol_max=1.0e-3,
        fixed_load_am_abs_tol_avg=1.0e-3,
        fixed_load_am_drift_window=2,
        fixed_load_am_drift_rel=1.0,
        load_jump_inc_threshold=0.3 if restart else 1.1,
    )
    inp = torch.tensor([[0.0, 0.0], [0.01, 0.0], [0.01, 0.01],
                        [0.0, 0.01], [0.005, 0.005]], dtype=torch.float32)
    conn = torch.tensor([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    area = torch.full((4,), 0.000025, dtype=inp.dtype)
    data = prepare_quadratic_phase_data(inp, conn)
    # Isolate construction's intentional seeded draws from the test caller.
    with torch.random.fork_rng():
        mech, phase, thermal = build_models(cfg, torch.device("cpu"))
    with torch.no_grad():
        phase.output_layer.weight.zero_()
        phase.output_layer.bias.fill_(4.0 * initial_phase - 2.0)
    temperature_sides = (("top", cfg.thermal_Tref - 10.0),)
    history = initialize_history(area, len(inp), len(data.coordinates), inp.device, inp.dtype)
    material = MaterialProperties(
        torch.tensor(cfg.mat_E), torch.tensor(cfg.mat_nu),
        torch.tensor(cfg.w1), torch.tensor(cfg.l0),
    )
    top = torch.tensor([2, 3], dtype=torch.long)
    state = StepState(
        previous_temperature_K=torch.full((len(inp),), cfg.thermal_initial_K),
        time_step_s=0.01,
        u_side_values=(), v_side_values=(("bottom", 0.0), ("top", 2.0e-5)),
        temperature_side_values=temperature_sides, anchor_xy_mm=(0.0, 0.0),
        line_edges_by_entity={1: ((0, 1),), 2: ((1, 2),),
                              3: ((2, 3),), 4: ((3, 0),)},
        traction_values={2: (0.005, 0.0)},
        essential_node_groups={"u_anchor": torch.tensor([0]),
                               "v_bottom": torch.tensor([0, 1]), "v_top": top},
    )
    # Per-step temperature data, as the simulation loop prepares it.
    thermal.prepare_step(inp, state.previous_temperature_K, temperature_sides, state.time_step_s)
    args = (mech, phase, thermal, inp, conn, area, data, history,
            material, PFFModel(), cfg, state)
    return args, top


def _assert_committed_physics(args, result, previous_temperature, old_hi, old_hii, old_alpha):
    """Commit carries final temperature and true final drives, independent of mixing."""
    mech, phase, thermal, inp, conn, area, data, history, mat, _pff, cfg, state = args
    assert result.iterations_used == len(result.am_logs)
    assert torch.equal(state.previous_temperature_K, result.temperature_K)
    assert state.previous_temperature_K.data_ptr() != result.temperature_K.data_ptr()
    assert not torch.equal(previous_temperature, result.temperature_K)
    assert torch.equal(thermal.temperature(inp).detach(), result.temperature_K)
    assert bool(torch.all(result.temperature_K[torch.tensor([2, 3])] == cfg.thermal_Tref - 10.0))
    assert torch.equal(history.alpha_old_quadratic, result.alpha_committed_p2)
    assert bool(torch.all(result.alpha_committed_p2 >= old_alpha))
    assert bool(torch.all((result.alpha_committed_p2 >= 0.0) & (result.alpha_committed_p2 <= 1.0)))
    final_split = psi_split_from_displacement(
        inp, result.u, result.v, area, conn, mat,
        thermal_temperature=result.temperature_K, thermal_Tref=cfg.thermal_Tref,
        thermal_alpha_T=cfg.thermal_alpha_T, eps_r=cfg.tm_eps_r,
        split_mode=cfg.split_mode,
    )
    assert torch.equal(history.HI, torch.maximum(old_hi, final_split["psiI"]))
    assert torch.equal(history.HII, torch.maximum(old_hii, final_split["psiII"]))
    ratio = mixed_mode_ratio(mat, cfg.gcII, cfg.gcII_factor)
    assert torch.equal(history.He, history.HI + ratio * history.HII)
    assert set(result.reactions) == {"u_anchor", "v_bottom", "v_top"}
    assert math.isfinite(result.top_reaction_kN_per_mm)
    assert all(math.isfinite(value) for value in result.reactions.values())
    assert result.am_logs[0].thermal_seconds > 0.0
    assert all(log.thermal_seconds == 0.0 for log in result.am_logs[1:])
    for log in result.am_logs:
        assert math.isfinite(log.mechanics_elastic_energy) and log.mechanics_elastic_energy > 0.0
        assert math.isfinite(log.mechanics_external_work)
        # The three scalars were computed in the model dtype before promotion
        # to Python float.  Their balance has that dtype's rounding tolerance.
        tolerance = torch.finfo(inp.dtype).eps * (
            abs(log.mechanics_elastic_energy) + abs(log.mechanics_external_work)
        )
        assert log.mechanics_total_potential == pytest.approx(
            log.mechanics_elastic_energy - log.mechanics_external_work,
            rel=0.0, abs=tolerance,
        )


def test_real_tiny_am_commits_temperature_damage_and_true_history(tmp_path):
    """A real coupled step converges and writes the defined first-delta contract."""
    args, top = _context()
    history, state = args[7], args[-1]
    old_hi, old_hii, old_alpha = (history.HI.clone(), history.HII.clone(),
                                 history.alpha_old_quadratic.clone())
    previous = state.previous_temperature_K.clone()
    rng_before = torch.get_rng_state().clone()
    result = am_step.run_load_step(*args, top_nodes=top)
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert result.converged and result.am_logs[-1].converged
    assert not any(log.mechanics_jump_reinit for log in result.am_logs)
    _assert_committed_physics(args, result, previous, old_hi, old_hii, old_alpha)
    for log in result.am_logs:
        append_am_iteration_row(tmp_path, 0, log)
    with (tmp_path / "am_iterations.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["delta_max"] == rows[0]["delta_avg"] == "nan"
    assert rows[0]["converged"] == "0"
    for row in rows[1:]:
        assert math.isfinite(float(row["delta_max"])) and float(row["delta_max"]) >= 0.0
        assert math.isfinite(float(row["delta_avg"])) and float(row["delta_avg"]) >= 0.0
    assert rows[-1]["converged"] == "1"
    assert float(rows[-1]["mechanics_total_potential"]) == result.am_logs[-1].mechanics_total_potential


def test_real_tiny_damage_jump_restarts_once_and_checks_after_reset(monkeypatch):
    """Observe real restart ordering, retained trial, plain checks and RNG preservation."""
    args, top = _context(initial_phase=0.35, restart=True)
    mech, phase, _thermal, _inp, _conn, _area, data, history, _mat, _pff, cfg, state = args
    old_hi, old_hii, old_alpha = (history.HI.clone(), history.HII.clone(),
                                 history.alpha_old_quadratic.clone())
    previous = state.previous_temperature_K.clone()
    events, trial_alpha, phase_drives, true_drives = [], [], [], []
    original_log = am_step.AMIterationLog
    original_phase = am_step.run_phase_block
    original_restart = am_step.retrain_mechanics_after_jump
    original_commit = am_step.commit_history_from_fields
    original_tracker_reset = am_step.AMConvergenceTracker.restart_after_mechanics_jump
    original_accelerator_reset = am_step.DriveAccelerator.restart

    def observe_log(**values):
        events.append(("log", values["iteration"], values["mechanics_jump_reinit"]))
        return original_log(**values)

    def observe_phase(*phase_args, **kwargs):
        drive = phase_args[4]
        phase_drives.append((drive.HI.clone(), drive.HII.clone()))
        result = original_phase(*phase_args, **kwargs)
        with torch.no_grad():
            raw = decode_phase(phase_network_alpha(phase, data.coordinates,
                                                   cfg.domain_extrema, cfg.mechanics_fourier_frequencies))
            trial_alpha.append(torch.maximum(raw.clamp(0.0, 1.0), old_alpha).clone())
        events.append(("phase", len(trial_alpha) - 1))
        return result

    def observe_commit(*commit_args, **kwargs):
        result = original_commit(*commit_args, **kwargs)
        true_drives.append((result["HI"].clone(), result["HII"].clone()))
        return result

    def observe_restart(*restart_args, **kwargs):
        events.append(("restart",))
        phase_before = [parameter.detach().clone() for parameter in phase.parameters()]
        mech_before = [parameter.detach().clone() for parameter in mech.parameters()]
        rng_before = torch.get_rng_state().clone()
        result = original_restart(*restart_args, **kwargs)
        assert torch.equal(torch.get_rng_state(), rng_before)
        assert all(torch.equal(before, now) for before, now in zip(phase_before, phase.parameters()))
        assert any(not torch.equal(before, now) for before, now in zip(mech_before, mech.parameters()))
        events.append(("retrain_complete",))
        return result

    def observe_tracker_reset(tracker):
        previous_trial = tracker._prev_eff_p2.clone()
        assert tracker.delta_max_seq and tracker.inc_max_seq
        original_tracker_reset(tracker)
        assert tracker.delta_max_seq == tracker.delta_avg_seq == []
        assert tracker.inc_max_seq == tracker.inc_proc_seq == []
        assert torch.equal(tracker._prev_eff_p2, previous_trial)
        events.append(("tracker_reset",))

    def observe_accelerator_reset(accelerator):
        original_accelerator_reset(accelerator)
        assert accelerator.mode == "anderson" and accelerator.h_prev is None
        assert accelerator.hist_h == accelerator.hist_g == accelerator.res_hist == []
        assert accelerator.check_left == 0 and accelerator.check_deltas == []
        events.append(("accelerator_reset",))

    monkeypatch.setattr(am_step, "AMIterationLog", observe_log)
    monkeypatch.setattr(am_step, "run_phase_block", observe_phase)
    monkeypatch.setattr(am_step, "commit_history_from_fields", observe_commit)
    monkeypatch.setattr(am_step, "retrain_mechanics_after_jump", observe_restart)
    monkeypatch.setattr(am_step.AMConvergenceTracker, "restart_after_mechanics_jump", observe_tracker_reset)
    monkeypatch.setattr(am_step.DriveAccelerator, "restart", observe_accelerator_reset)
    rng_before = torch.get_rng_state().clone()
    result = am_step.run_load_step(*args, top_nodes=top)
    assert torch.equal(torch.get_rng_state(), rng_before)
    restart_rows = [log for log in result.am_logs if log.mechanics_jump_reinit]
    assert len(restart_rows) == 1
    trigger = restart_rows[0]
    assert trigger.inc_max > cfg.load_jump_inc_threshold and not trigger.converged
    index = events.index(("log", trigger.iteration, 1))
    assert events[index + 1:index + 5] == [
        ("restart",), ("retrain_complete",), ("tracker_reset",), ("accelerator_reset",),
    ]
    assert result.converged and result.am_logs[-1].converged
    later = result.am_logs[trigger.iteration + 1:]
    assert len(later) >= cfg.fixed_load_am_anderson_check + 1
    assert sum(log.accel_mode == "check" for log in later) >= cfg.fixed_load_am_anderson_check
    assert result.am_logs[-1].accel_checks >= 2
    expected_delta = float(torch.max(torch.abs(trial_alpha[trigger.iteration + 1]
                                               - trial_alpha[trigger.iteration])))
    assert later[0].delta_max == expected_delta
    assert math.isnan(result.am_logs[0].delta_max) and math.isnan(result.am_logs[0].delta_avg)
    assert all(math.isfinite(log.delta_max) for log in result.am_logs[1:])
    # Acceleration must actually have changed at least one phase drive in this
    # run, while the committed history still uses the final true stress field.
    assert any(not torch.equal(hi_phase, hi_true) or not torch.equal(hii_phase, hii_true)
               for (hi_phase, hii_phase), (hi_true, hii_true) in zip(phase_drives, true_drives))
    _assert_committed_physics(args, result, previous, old_hi, old_hii, old_alpha)


def test_real_tiny_iteration_limit_keeps_nonconverged_flag_and_commits_current_state():
    """A one-iteration cap follows the defined failure path without fabricating convergence."""
    args, top = _context(max_iterations=1)
    history, state = args[7], args[-1]
    previous = state.previous_temperature_K.clone()
    old_hi, old_hii, old_alpha = (history.HI.clone(), history.HII.clone(),
                                 history.alpha_old_quadratic.clone())
    result = am_step.run_load_step(*args, top_nodes=top)
    assert result.iterations_used == 1 and not result.converged
    assert math.isnan(result.am_logs[0].delta_max) and not result.am_logs[0].converged
    _assert_committed_physics(args, result, previous, old_hi, old_hii, old_alpha)

"""Unit tests for the mechanics restart after a crack jump."""

from types import SimpleNamespace

import pytest
import torch

from tmcore.nn.mlp import MechanicsNet, init_xavier
from tmcore.physics.material import MaterialProperties
from tmcore.solver.accelerator import DriveAccelerator
from tmcore.solver.convergence import AMConvergenceTracker
from tmcore.solver.mechanics_restart import (
    mechanics_jump_config,
    reinitialize_mechanics_network,
    should_restart,
)


def _controls(**overrides):
    values = dict(
        load_jump_inc_threshold=0.3,
        mechanics_jump_reinit_epochs=30000,
        mechanics_jump_reinit_lr=1.0e-5,
        mechanics_jump_reinit_seed=None,
        mechanics_network_seed=13,
        fixed_load_am_drift_window=5,
    )
    values.update(overrides)
    return mechanics_jump_config(SimpleNamespace(**values))


def test_jump_config_and_trigger_boundaries():
    """The threshold, remaining-iteration guard, and one-restart guard match the restart rule."""
    controls = _controls()
    assert controls.min_post_iterations == 7
    assert controls.seed == 13
    assert should_restart(0, 20, 0.31, False, controls)
    assert not should_restart(0, 7, 0.31, False, controls)
    assert not should_restart(0, 20, 0.30, False, controls)
    assert not should_restart(0, 20, 0.31, True, controls)
    assert not should_restart(0, 20, float("nan"), False, controls)
    # A numeric threshold above one is the documented off setting.
    assert not should_restart(0, 20, 0.99, False, _controls(load_jump_inc_threshold=1.1))


@pytest.mark.parametrize(
    "field,value",
    [
        ("load_jump_inc_threshold", -1.0),
        ("load_jump_inc_threshold", float("nan")),
        ("mechanics_jump_reinit_epochs", 0),
        ("mechanics_jump_reinit_lr", 0.0),
        ("mechanics_jump_reinit_lr", float("inf")),
    ],
)
def test_jump_config_rejects_invalid_numbers(field, value):
    with pytest.raises(ValueError):
        _controls(**{field: value})


def test_reinitialize_matches_seeded_fresh_net_and_preserves_rng():
    """Restart is bitwise equal to seeded construction and leaves RNG untouched."""
    args = (14, 2, 3, 12, 3.0)
    torch.manual_seed(5)
    net = MechanicsNet(*args)
    init_xavier(net)
    with torch.no_grad():
        for parameter in net.parameters():
            parameter.add_(0.1)
    rng_before = torch.get_rng_state()
    reinitialize_mechanics_network(net, 13)
    assert torch.equal(torch.get_rng_state(), rng_before)

    torch.manual_seed(13)
    expected = MechanicsNet(*args)
    init_xavier(expected)
    for got, want in zip(net.state_dict().values(), expected.state_dict().values()):
        assert torch.equal(got, want)


def test_restart_clears_tracker_and_accelerator_state():
    """Reset windows while keeping the triggering trial alpha for next delta."""
    tracker = AMConvergenceTracker(SimpleNamespace(
        fixed_load_am_rel_increment_tol=1.0e-6,
        fixed_load_am_abs_tol_max=1.0,
        fixed_load_am_abs_tol_avg=1.0,
        fixed_load_am_convergence_mode="rate",
        fixed_load_am_drift_window=2,
        fixed_load_am_drift_rel=None,
        fixed_load_am_drift_alpha_floor=0.01,
    ))
    tracker.delta_max_seq[:] = [1.0]
    tracker.delta_avg_seq[:] = [2.0]
    tracker.inc_max_seq[:] = [3.0]
    tracker.inc_proc_seq[:] = [4.0]
    previous_trial = torch.tensor([0.4, 0.3, 0.2, 0.35, 0.25, 0.3])
    tracker.remember(previous_trial)
    tracker.restart_after_mechanics_jump()
    assert tracker.delta_max_seq == []
    assert tracker.delta_avg_seq == []
    assert tracker.inc_max_seq == []
    assert tracker.inc_proc_seq == []
    # The restart clears the windows but compares the next trial against the
    # restart-triggering trial.  Include a P2 midpoint with the largest change
    # so this checks both the full-P2 max and the vertex area-weighted mean.
    next_trial = torch.tensor([0.45, 0.32, 0.21, 0.55, 0.27, 0.31])
    metrics = tracker.evaluate(
        next_trial, torch.zeros_like(previous_trial),
        torch.tensor([[0, 1, 2]], dtype=torch.long), torch.ones(1), vertex_count=3,
    )
    expected_delta_max = float(torch.max(torch.abs(next_trial - previous_trial)))
    expected_delta_avg = float(torch.abs(next_trial[:3].mean() - previous_trial[:3].mean()))
    assert torch.isfinite(torch.tensor(metrics["delta_max"]))
    assert torch.isfinite(torch.tensor(metrics["delta_avg"]))
    assert metrics["delta_max"] == expected_delta_max
    assert metrics["delta_avg"] == expected_delta_avg
    assert tracker.delta_max_seq == [expected_delta_max]
    assert tracker.delta_avg_seq == [expected_delta_avg]

    history = SimpleNamespace(HI=torch.ones(2), HII=torch.ones(2))
    matprop = MaterialProperties(
        torch.tensor(1.0), torch.tensor(0.3), torch.tensor(1.0), torch.tensor(1.0)
    )
    acc = DriveAccelerator(
        history, torch.ones(2), matprop,
        1.0, 1.0,
    )
    acc.mode = "check"
    acc.h_prev = torch.ones(4)
    acc.hist_h = [torch.ones(4)]
    acc.hist_g = [torch.ones(4)]
    acc.res_hist = [1.0]
    acc.inc_peak = 0.5
    acc.inc_last = 0.4
    acc.check_left = 2
    acc.check_deltas = [1.0]
    acc.check_return = "anderson"
    acc.restart()
    assert acc.mode == "anderson"
    assert acc.h_prev is None
    assert acc.hist_h == [] and acc.hist_g == [] and acc.res_hist == []
    assert acc.inc_peak == 0.0 and acc.inc_last is None
    assert acc.check_left == 0 and acc.check_deltas == [] and acc.check_return is None
    assert acc.switch_reason == "mechanics_reinit"

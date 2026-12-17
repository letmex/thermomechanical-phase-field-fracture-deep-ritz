"""Live per-iteration record of the step in progress (io.outputs.LiveRecorder).

The monitor (tools/monitor) reads live/step_XXXX.npz while a step runs; the
solver never reads it.  These tests pin the file contents and that a real
load step calls the observer once per AM iteration with the block losses.
"""

from types import SimpleNamespace

import numpy as np

from tmcore.io.outputs import LiveRecorder
from tmcore.solver import am_step
from test_tiny_am_integration import _context


def _log(iteration, inc):
    return SimpleNamespace(iteration=iteration, inc_max=inc, delta_max=inc / 2, delta_avg=inc / 4,
                           mechanics_elastic_energy=1.0, mechanics_total_potential=0.5,
                           phase_energy_rel_decrease=1e-3, iteration_seconds=2.0,
                           phase_best_index=3, converged=False, accel_mode="anderson")


def _read(path):
    """Copy every array and close the file (as the monitor does)."""
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def test_live_file_holds_every_iteration_of_one_attempt(tmp_path):
    recorder = LiveRecorder(tmp_path)
    recorder.begin_step(3, 0.25)
    recorder.record(_log(0, 0.2), [1.0, 0.5, 0.25], [2.0, 1.0])
    recorder.record(_log(1, 0.1), [0.9, 0.4], [1.5, 0.75])      # shorter mechanics block
    data = _read(tmp_path / "live" / "step_0003.npz")
    assert int(data["step"]) == 3 and float(data["t_s"]) == 0.25
    assert data["iteration"].tolist() == [0, 1]
    assert data["inc_max"].tolist() == [0.2, 0.1]
    assert data["mechanics_losses"].shape == (2, 3) and np.isnan(data["mechanics_losses"][1, 2])
    assert data["phase_losses"].tolist() == [[2.0, 1.0], [1.5, 0.75]]
    assert data["accel_mode"].tolist() == ["anderson", "anderson"]
    assert np.all(np.diff(data["wall_time"]) >= 0.0)
    assert not list((tmp_path / "live").glob("*.tmp.npz"))    # replaced atomically
    # A resumed attempt of the same step starts the file again.
    recorder.begin_step(3, 0.25)
    recorder.record(_log(0, 0.3), [1.0], [2.0])
    assert _read(tmp_path / "live" / "step_0003.npz")["iteration"].tolist() == [0]


def test_a_reader_holding_the_file_never_stops_the_run(tmp_path):
    """Windows refuses to replace an open file; recording skips, it does not raise."""
    recorder = LiveRecorder(tmp_path)
    recorder.REPLACE_PAUSE_S = 0.0
    recorder.begin_step(0, 0.01)
    recorder.record(_log(0, 0.2), [1.0], [2.0])
    path = tmp_path / "live" / "step_0000.npz"
    with open(path, "rb"):
        recorder.record(_log(1, 0.1), [0.5], [1.0])            # must not raise
    recorder.record(_log(2, 0.05), [0.25], [0.5])              # the next write catches up
    assert _read(path)["iteration"].tolist() == [0, 1, 2]


def test_load_step_reports_every_iteration_with_block_losses():
    args, top = _context()
    calls = []
    result = am_step.run_load_step(*args, top_nodes=top,
                                   on_iteration=lambda log, mech, phase: calls.append((log, mech, phase)))
    cfg = args[10]
    assert len(calls) == result.iterations_used == len(result.am_logs)
    assert [call[0] for call in calls] == result.am_logs
    assert all(len(mech) == cfg.mechanics_rprop_epochs for _log_, mech, _phase in calls)
    assert all(len(phase) == cfg.separate_phase_epochs for _log_, _mech, phase in calls)

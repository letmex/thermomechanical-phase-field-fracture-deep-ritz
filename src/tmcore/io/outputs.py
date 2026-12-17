"""Run outputs: per-step field files, AM iteration log, step summary, run log.

Outputs:
  fields/step_XXXX.npz, am_iterations.csv, steps.csv, run.log
  (checkpoints live in io.checkpoint).
They are written when a step is committed.  For live monitoring
(tools/monitor), live/step_XXXX.npz is rewritten after every AM iteration of
the step in progress (LiveRecorder): the iteration scalars and the per-epoch
losses of the mechanics and phase blocks.  It is never read by the solver.
"""

import csv
import os
import time

import numpy as np
import torch


AM_ITERATION_COLUMNS = (
    "step", "iteration", "inc_max", "inc_avg", "inc_proc",
    "delta_max", "delta_avg", "drift_max", "drift_proc_rel",
    "rhohat_max", "rhohat_avg", "err_est_max", "err_est_avg",
    "accel_mode", "converged", "mechanics_jump_reinit",
    "phase_best_index", "phase_energy_rel_decrease",
    "thermal_seconds", "mechanics_seconds", "phase_seconds",
    "iteration_seconds",
    "mechanics_elastic_energy", "mechanics_external_work", "mechanics_total_potential",
    "accel_checks", "accel_h_res",
)

STEP_COLUMNS = ("step", "t", "am_iterations", "converged", "T_max_K",
                "alpha_max", "top_v_mm", "top_reaction_kN_per_mm", "seconds",
                "dt_s", "dt_reason")

# trend_gate.csv (written only with fixed_load_am_trend_gate): one row per AM
# iteration with the decision path of tmcore.solver.convergence's trend gate.
# stalled / stall_run: stalled alternation and length of the stall run;
# n, mk_s, mk_p: window size, Mann-Kendall statistic and two-sided p;
# sen_size_l0sq: Sen slope times (n - 1) in units of l0^2; trend, rate,
# noise, drift_ok: the clauses; accepted_by: rate / noise / inherit / cap
# when the tracker claims convergence (the accelerator may still ask for a
# check iteration before the step is accepted).
TREND_GATE_COLUMNS = ("step", "iteration", "stalled", "stall_run", "n", "mk_s", "mk_p",
                      "sen_size_l0sq", "trend", "rate", "noise", "drift_ok", "accepted_by")


def _fmt(value):
    if value is None:
        return ""
    if isinstance(value, float):
        if value != value:  # NaN
            return "nan"
        if value == float("inf"):
            return "inf"
        return repr(value)
    return str(value)


def append_trend_gate_row(run_dir, step_index, iteration, record):
    """Append one row to trend_gate.csv (header written on demand).

    ``record`` is AMConvergenceTracker.trend_record (11 entries, already
    formatted as the columns expect)."""
    path = run_dir / "trend_gate.csv"
    new_file = not path.exists()
    with open(path, "a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if new_file:
            writer.writerow(TREND_GATE_COLUMNS)
        writer.writerow([step_index, iteration] + list(record))


def append_am_iteration_row(run_dir, step_index, log):
    """Append one row to am_iterations.csv (header written on demand)."""
    path = run_dir / "am_iterations.csv"
    new_file = not path.exists()
    with open(path, "a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if new_file:
            writer.writerow(AM_ITERATION_COLUMNS)
        writer.writerow([
            step_index, log.iteration, _fmt(log.inc_max), _fmt(log.inc_avg),
            _fmt(log.inc_proc), _fmt(log.delta_max), _fmt(log.delta_avg),
            _fmt(log.drift_max), _fmt(log.drift_proc_rel),
            _fmt(log.rhohat_max), _fmt(log.rhohat_avg),
            _fmt(log.err_est_max), _fmt(log.err_est_avg),
            log.accel_mode, int(bool(log.converged)), log.mechanics_jump_reinit,
            log.phase_best_index, _fmt(log.phase_energy_rel_decrease),
            _fmt(log.thermal_seconds), _fmt(log.mechanics_seconds),
            _fmt(log.phase_seconds), _fmt(log.iteration_seconds),
            _fmt(log.mechanics_elastic_energy), _fmt(log.mechanics_external_work),
            _fmt(log.mechanics_total_potential),
            log.accel_checks, _fmt(log.accel_h_res),
        ])


class LiveRecorder:
    """live/step_XXXX.npz of the step in progress, rewritten per AM iteration.

    Arrays (one entry per AM iteration of the current attempt of the step):
    iteration, wall_time (s since the epoch), inc_max, delta_max, delta_avg,
    mechanics_elastic_energy, mechanics_total_potential,
    phase_energy_rel_decrease, phase_best_index, iteration_seconds,
    converged, accel_mode (str); mechanics_losses / phase_losses
    (iterations x epochs, NaN-padded if a block length differs); and the
    scalars step and t_s (load time at the end of the step).  A resumed step
    starts its file again, so one file never mixes two attempts.  The file is
    written to a temporary name and then replaced, so a reader never sees a
    partial file.  Recording is best effort: on Windows a reader holding the
    file open blocks the replace; it is retried briefly and otherwise skipped
    until the next iteration, and no error ever reaches the solver.
    """

    REPLACE_ATTEMPTS = 5
    REPLACE_PAUSE_S = 0.2

    SCALARS = ("inc_max", "delta_max", "delta_avg", "mechanics_elastic_energy",
               "mechanics_total_potential", "phase_energy_rel_decrease",
               "iteration_seconds")

    def __init__(self, run_dir):
        self.directory = run_dir / "live"
        self.step = None
        self.t_s = None
        self.rows = []

    def begin_step(self, step_index, t_s):
        """Start the record of a step attempt (the file appears with its first row)."""
        self.step, self.t_s, self.rows = int(step_index), float(t_s), []

    def record(self, log, mechanics_losses, phase_losses):
        """Add one AM iteration (an AMIterationLog and the two loss lists)."""
        self.rows.append((log, list(mechanics_losses or []), list(phase_losses or []),
                          time.time()))
        try:
            self._write()
        except OSError:
            pass    # monitoring output only; the next iteration writes it again

    @staticmethod
    def _matrix(lists):
        width = max((len(values) for values in lists), default=0)
        matrix = np.full((len(lists), width), np.nan, dtype=np.float32)
        for index, values in enumerate(lists):
            matrix[index, :len(values)] = np.asarray(values, dtype=np.float32)
        return matrix

    def _write(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        logs = [row[0] for row in self.rows]
        arrays = {key: np.asarray([float(getattr(log, key)) for log in logs], dtype=np.float64)
                  for key in self.SCALARS}
        arrays.update(
            step=np.asarray(self.step), t_s=np.asarray(self.t_s),
            iteration=np.asarray([int(log.iteration) for log in logs], dtype=np.int64),
            wall_time=np.asarray([row[3] for row in self.rows], dtype=np.float64),
            phase_best_index=np.asarray([int(log.phase_best_index) for log in logs], dtype=np.int64),
            converged=np.asarray([bool(log.converged) for log in logs]),
            accel_mode=np.asarray([str(log.accel_mode) for log in logs]),
            mechanics_losses=self._matrix([row[1] for row in self.rows]),
            phase_losses=self._matrix([row[2] for row in self.rows]),
        )
        path = self.directory / ("step_%04d.npz" % self.step)
        temporary = self.directory / ("step_%04d.tmp.npz" % self.step)
        np.savez(temporary, **arrays)
        for attempt in range(self.REPLACE_ATTEMPTS):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:      # a reader holds the file (Windows)
                if attempt + 1 == self.REPLACE_ATTEMPTS:
                    raise
                time.sleep(self.REPLACE_PAUSE_S)


def append_step_row(run_dir, step_index, time_s, am_logs, temperature, alpha_p2,
                    seconds, top_v_mm=0.0, top_reaction_kN_per_mm=None,
                    dt_s=None, dt_reason=0, reaction_values=None):
    """Append one row to steps.csv."""
    path = run_dir / "steps.csv"
    new_file = not path.exists()
    reaction_values = reaction_values or {}
    dynamic_columns = tuple("reaction_%s_kN_per_mm" % key for key in sorted(reaction_values))
    row = [
        step_index, _fmt(float(time_s)), len(am_logs),
        int(bool(am_logs[-1].converged) if am_logs else False),
        _fmt(float(torch.max(temperature).detach().cpu())),
        _fmt(float(torch.max(alpha_p2).detach().cpu())),
        _fmt(float(top_v_mm)),
        _fmt(top_reaction_kN_per_mm),
        _fmt(float(seconds)),
        _fmt(None if dt_s is None else float(dt_s)),
        int(dt_reason),
    ]
    row.extend(_fmt(reaction_values[key]) for key in sorted(reaction_values))
    with open(path, "a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if new_file:
            writer.writerow(STEP_COLUMNS + dynamic_columns)
        writer.writerow(row)


def save_step_fields(run_dir, step_index, inp, T_conn, data, result, history):
    """Write fields/step_XXXX.npz (vertices, triangles, alpha P2, centroid
    alpha, u, v, temperature, HI, HII)."""
    fields_dir = run_dir / "fields"
    fields_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        fields_dir / ("step_%04d.npz" % step_index),
        vertices=inp.detach().cpu().numpy(),
        triangles=T_conn.detach().cpu().numpy(),
        alpha_p2=result.alpha_committed_p2.detach().cpu().numpy(),
        alpha_elem=result.alpha_centroid.detach().cpu().numpy(),
        u=result.u.detach().cpu().numpy(),
        v=result.v.detach().cpu().numpy(),
        temperature_K=result.temperature_K.detach().cpu().numpy(),
        HI=history.HI.detach().cpu().numpy(),
        HII=history.HII.detach().cpu().numpy(),
    )


class RunLog:
    """run.log: configuration, resume differences, per-step lines."""

    def __init__(self, run_dir):
        run_dir.mkdir(parents=True, exist_ok=True)
        self.path = run_dir / "run.log"
        self._t0 = time.perf_counter()

    def write(self, message):
        stamp = time.perf_counter() - self._t0
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write("[%8.1fs] %s\n" % (stamp, message))

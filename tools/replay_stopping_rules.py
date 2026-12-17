"""Replay loss-plateau stopping rules on recorded fixed-load AM trajectories.

    python tools/replay_stopping_rules.py --out <table.csv> <run dir> [<run dir> ...]

Every AM iteration of a tmcore run is logged in am_iterations.csv, with the
mechanics block's final total potential (``mechanics_total_potential``), the
relative decrease of the phase block's own loss during that block
(``phase_energy_rel_decrease``) and the damage increment of the step so far
(``inc_max``, ``inc_avg``).  The step itself was stopped by the damage
fixed-point criterion (solver/convergence.py).  This tool asks, offline, when
a stopping rule that watches the losses instead would have ended the same
trajectory, and how far the damage was from the committed state at that
iteration:

  energy   relative change of the mechanics total potential between two
           consecutive AM iterations below ``tol`` for ``window`` iterations
           in a row (loss plateau across iterations);
  phase    relative decrease of the phase block's loss within the block below
           ``tol`` for ``window`` iterations in a row (training stagnation,
           the per-step rule of Manav et al. 2024 applied to a block);
  both     both conditions at the same iterations.

No rule may stop at iteration 0, which has no predecessor (the damage
criterion cannot stop there either).  The replay is exact up to the stopping
iteration, because the logged iterations are the ones that would have been
computed; what would have happened after an early stop (later steps) is not
modelled.  A step whose committed damage increment exceeds the jump threshold
(``--jump``, 0.3 as load_jump_inc_threshold) is a jump step; a rule "misses"
the jump when its stopping iteration still has an increment below the
threshold.
"""

import argparse
import csv
import math
import statistics
import sys
from pathlib import Path

RULES = ("energy", "phase", "both")


def read_trajectories(run_dir):
    """Per-step AM trajectories of a run: {step: [row dict, ...]} in iteration order."""
    steps = {}
    with (Path(run_dir) / "am_iterations.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            steps.setdefault(int(row["step"]), []).append(row)
    for rows in steps.values():
        rows.sort(key=lambda row: int(row["iteration"]))
    return steps


def _float(row, key):
    """Logged value as float (NaN for missing or 'nan')."""
    try:
        return float(row.get(key, "nan"))
    except ValueError:
        return float("nan")


def plateau_flags(rows, rule, tol):
    """Per-iteration flag: does this iteration satisfy the rule's condition?"""
    flags = []
    previous = None
    for row in rows:
        potential = _float(row, "mechanics_total_potential")
        energy_ok = False
        if previous is not None and math.isfinite(potential) and potential != 0.0:
            energy_ok = abs(potential - previous) / abs(potential) < tol
        previous = potential
        phase_ok = _float(row, "phase_energy_rel_decrease") < tol
        flags.append({"energy": energy_ok, "phase": phase_ok,
                      "both": energy_ok and phase_ok}[rule])
    return flags


def stop_iteration(rows, rule, tol, window):
    """Index (into rows) at which the rule stops, or the last index if never."""
    flags = plateau_flags(rows, rule, tol)
    run = 0
    for index, flag in enumerate(flags):
        run = run + 1 if (flag and index >= 1) else 0
        if run >= window:
            return index
    return len(rows) - 1


def replay(run_dir, rule, tol, window, jump):
    """Rows of the replay table for one run and one rule setting."""
    out = []
    for step, rows in sorted(read_trajectories(run_dir).items()):
        stop = stop_iteration(rows, rule, tol, window)
        final, stopped = rows[-1], rows[stop]
        inc_final, inc_stop = _float(final, "inc_max"), _float(stopped, "inc_max")
        avg_final, avg_stop = _float(final, "inc_avg"), _float(stopped, "inc_avg")
        out.append({
            "run": Path(run_dir).name, "rule": rule, "tol": tol, "window": window,
            "step": step, "iterations": len(rows), "stop_iteration": stop,
            "early": int(stop < len(rows) - 1),
            "inc_max_final": inc_final, "inc_max_stop": inc_stop,
            "inc_avg_final": avg_final, "inc_avg_stop": avg_stop,
            "inc_max_rel_error": (abs(inc_final - inc_stop) / inc_final
                                  if inc_final > 0.0 else float("nan")),
            "inc_avg_rel_error": (abs(avg_final - avg_stop) / avg_final
                                  if avg_final > 0.0 else float("nan")),
            "jump_step": int(inc_final > jump),
            "missed_jump": int(inc_final > jump and not inc_stop > jump),
        })
    return out


def summarize(rows):
    """One summary line per (run, rule, tol, window)."""
    groups = {}
    for row in rows:
        groups.setdefault((row["run"], row["rule"], row["tol"], row["window"]), []).append(row)
    summary = []
    for (run, rule, tol, window), items in groups.items():
        smooth = [r["inc_avg_rel_error"] for r in items
                  if not r["jump_step"] and math.isfinite(r["inc_avg_rel_error"])]
        summary.append({
            "run": run, "rule": rule, "tol": tol, "window": window,
            "steps": len(items), "early_steps": sum(r["early"] for r in items),
            "jump_steps": sum(r["jump_step"] for r in items),
            "missed_jumps": sum(r["missed_jump"] for r in items),
            "smooth_inc_avg_rel_error_median": statistics.median(smooth) if smooth else float("nan"),
            "smooth_inc_avg_rel_error_max": max(smooth) if smooth else float("nan"),
            "iterations_kept": sum(r["stop_iteration"] + 1 for r in items),
            "iterations_logged": sum(r["iterations"] for r in items),
        })
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", help="tmcore run directories")
    parser.add_argument("--out", required=True, help="per-step replay table (CSV)")
    parser.add_argument("--summary", default=None, help="summary table (CSV)")
    parser.add_argument("--tols", default="1e-3,1e-4,1e-5,1e-6")
    parser.add_argument("--windows", default="1,3")
    parser.add_argument("--jump", type=float, default=0.3)
    args = parser.parse_args()
    tols = [float(v) for v in args.tols.split(",")]
    windows = [int(v) for v in args.windows.split(",")]
    rows = [row for run in args.runs for rule in RULES for tol in tols for window in windows
            for row in replay(run, rule, tol, window, args.jump)]
    with open(args.out, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    if args.summary:
        with open(args.summary, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
    for line in summary:
        print("%-36s %-6s tol %-6g w %d  early %3d/%3d  missed jumps %d/%d  "
              "smooth inc_avg err median %.2e max %.2e  iterations %d/%d" % (
                  line["run"][:36], line["rule"], line["tol"], line["window"],
                  line["early_steps"], line["steps"], line["missed_jumps"], line["jump_steps"],
                  line["smooth_inc_avg_rel_error_median"], line["smooth_inc_avg_rel_error_max"],
                  line["iterations_kept"], line["iterations_logged"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())

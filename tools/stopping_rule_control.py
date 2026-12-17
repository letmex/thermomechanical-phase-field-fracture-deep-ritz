"""Control runs for the stopping-rule study: tmcore with a loss-plateau stopping rule.

    python tools/stopping_rule_control.py --rule phase --tol 1e-5 --window 3 -- \
        --config <config> --run-dir <run dir> --device cuda [--resume ...] [--stop-time ...]

This is the control group of the stopping-rule study.  It is identical to scripts/run.py
except for the decision that ends the fixed-load AM iterations of a load step:

* tmcore ends a step on the damage fixed point (solver/convergence.py: rate
  estimate, drift window) and accepts a claim only after plain-iteration
  checks (DriveAccelerator.filter_convergence).
* Here both are replaced by one of the loss-plateau rules replayed offline by
  tools/replay_stopping_rules.py:

    energy  |P_i - P_{i-1}| / |P_i| < tol for ``window`` consecutive AM
            iterations, P = mechanics total potential at the end of the
            mechanics block;
    phase   the phase block's loss decreased by a relative amount < tol within
            the block, for ``window`` consecutive AM iterations.

  Neither rule may stop at iteration 0.

Everything else is unchanged and runs as usual:
- the mechanics and phase blocks;
- the Anderson/relaxation iteration map;
- the restart after a damage jump (triggered, as in tmcore, by a converged
  iterate whose damage increment exceeds the jump threshold);
- the step-size control;
- all outputs.

The patches are applied in-process to the tmcore modules, so the core package
keeps its single path.  run.log records the rule.
"""

import argparse
import contextlib
import importlib.util
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tmcore.solver import accelerator, am_step  # noqa: E402

RULES = ("energy", "phase")


class _Latest:
    """Loss values of the current AM iteration, captured from the block calls."""

    def __init__(self):
        self.potential = math.nan
        self.phase_rel_decrease = math.nan


def _wrap_mechanics(function, latest):
    """run_mechanics_block that also records the block's final total potential."""

    def wrapper(*args, **kwargs):
        result = function(*args, **kwargs)
        diagnostics = kwargs.get("diagnostics")
        value = math.nan if diagnostics is None else diagnostics.get(
            "mechanics_total_potential", math.nan)
        latest.potential = float(value)
        return result

    return wrapper


def _wrap_phase(function, latest):
    """run_phase_block that also records the block's relative loss decrease."""

    def wrapper(*args, **kwargs):
        losses, best_index, rel_decrease = function(*args, **kwargs)
        latest.phase_rel_decrease = float(rel_decrease)
        return losses, best_index, rel_decrease

    return wrapper


def make_tracker_class(base, latest, rule, tol, window):
    """Convergence tracker whose decision is the loss-plateau rule.

    The base evaluation still runs, so every logged diagnostic (increments,
    deltas, rate estimates) is computed exactly as in tmcore; only the
    ``converged`` entry is replaced.
    """

    class LossPlateauTracker(base):
        """AMConvergenceTracker with a loss-plateau decision (control runs)."""

        def __init__(self, config):
            super().__init__(config)
            self.rule_previous_potential = None
            self.rule_run = 0
            self.rule_iteration = 0

        def evaluate(self, *args, **kwargs):
            metrics = super().evaluate(*args, **kwargs)
            potential = latest.potential
            if rule == "energy":
                ok = (self.rule_previous_potential is not None
                      and math.isfinite(potential) and potential != 0.0
                      and abs(potential - self.rule_previous_potential) / abs(potential) < tol)
            else:
                ok = latest.phase_rel_decrease < tol
            self.rule_previous_potential = potential
            ok = ok and self.rule_iteration >= 1
            self.rule_iteration += 1
            self.rule_run = self.rule_run + 1 if ok else 0
            metrics["converged"] = self.rule_run >= window
            return metrics

    return LossPlateauTracker


def _accept_claim(self, converged, delta_max):
    """Accept the rule's decision at once (no plain-iteration check)."""
    return bool(converged)


@contextlib.contextmanager
def stopping_rule(rule, tol, window):
    """Patch tmcore's AM stopping decision for the duration of the block."""
    if rule not in RULES:
        raise ValueError("rule must be one of %s" % (RULES,))
    if not (math.isfinite(tol) and tol > 0.0) or int(window) < 1:
        raise ValueError("tol must be a finite positive number and window >= 1")
    latest = _Latest()
    saved = (am_step.run_mechanics_block, am_step.run_phase_block,
             am_step.AMConvergenceTracker, accelerator.DriveAccelerator.filter_convergence)
    am_step.run_mechanics_block = _wrap_mechanics(saved[0], latest)
    am_step.run_phase_block = _wrap_phase(saved[1], latest)
    am_step.AMConvergenceTracker = make_tracker_class(saved[2], latest, rule, float(tol), int(window))
    accelerator.DriveAccelerator.filter_convergence = _accept_claim
    try:
        yield
    finally:
        (am_step.run_mechanics_block, am_step.run_phase_block,
         am_step.AMConvergenceTracker, accelerator.DriveAccelerator.filter_convergence) = saved


def main():
    argv = sys.argv[1:]
    if "--" not in argv:
        raise SystemExit("usage: stopping_rule_control.py --rule R --tol T --window W -- <run.py arguments>")
    split = argv.index("--")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rule", required=True, choices=RULES)
    parser.add_argument("--tol", type=float, required=True)
    parser.add_argument("--window", type=int, required=True)
    args = parser.parse_args(argv[:split])
    run_args = argv[split + 1:]
    if "--run-dir" not in run_args:
        raise SystemExit("the run.py arguments need --run-dir")
    run_dir = Path(run_args[run_args.index("--run-dir") + 1])
    run_dir.mkdir(parents=True, exist_ok=True)
    from tmcore.io.outputs import RunLog

    RunLog(run_dir).write(
        "CONTROL run (tools/stopping_rule_control.py): AM stops on the loss-plateau rule "
        "%s, tol=%g, window=%d; damage fixed-point criterion and plain-iteration checks "
        "replaced" % (args.rule, args.tol, args.window))
    spec = importlib.util.spec_from_file_location("tmcore_run_script", ROOT / "scripts" / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.argv = [str(ROOT / "scripts" / "run.py")] + run_args
    with stopping_rule(args.rule, args.tol, args.window):
        return module.main()


if __name__ == "__main__":
    sys.exit(main())

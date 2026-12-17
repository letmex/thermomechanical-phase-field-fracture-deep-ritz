"""The single entry point of tmcore.

    python scripts/run.py --config configs/porous_cooling.toml \
        --run-dir out/<name> [--resume checkpoints/step_XXXX.pt] [--device cuda]

The device is a runtime parameter; the method itself has no switches.
"""

import argparse
import shutil
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from tmcore.config import load_config  # noqa: E402
from tmcore.io.outputs import RunLog  # noqa: E402
from tmcore.solver.simulation import run_simulation  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="tmcore simulation runner")
    parser.add_argument("--config", required=True, help="TOML configuration file")
    parser.add_argument("--run-dir", required=True, help="output directory")
    parser.add_argument("--resume", default=None, help="step checkpoint to resume from")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--max-steps", type=int, default=None,
                        help="run only the first N steps of the schedule")
    parser.add_argument("--stop-time", type=float, default=None,
                        help="stop after the first step that ends at or after this load "
                             "time in s; the run resumes later with the same config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device(args.device)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    # Keep a copy of the exact configuration in the run directory: provenance
    # for the run and the total step count for the monitor window.
    shutil.copy2(Path(args.config).resolve(), run_dir / "config.toml")
    log = RunLog(run_dir)
    log.write("config=%s device=%s resume=%s max_steps=%s stop_time=%s"
              % (args.config, device, args.resume, args.max_steps, args.stop_time))
    if cfg.fixed_load_am_trend_gate:
        # Acceptance by the trend gate (tmcore.solver.convergence); its
        # decision path goes to trend_gate.csv.
        log.write("AM trend gate on: window %d, alpha %g, eps %g l0^2, stall cap %d; "
                  "phase-block initial RPROP step %g"
                  % (cfg.fixed_load_am_trend_window, cfg.fixed_load_am_trend_alpha,
                     cfg.fixed_load_am_trend_eps_l0sq, cfg.fixed_load_am_stall_cap,
                     cfg.separate_phase_lr))
    final_step = run_simulation(
        cfg, run_dir, device,
        max_steps=args.max_steps,
        resume_checkpoint=args.resume,
        log=log,
        stop_time_s=args.stop_time,
    )
    log.write("finished at step %d" % final_step)
    return 0


if __name__ == "__main__":
    sys.exit(main())

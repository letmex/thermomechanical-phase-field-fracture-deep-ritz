"""Replay chosen load steps of an FE reference chain with the complete
alternation history.

    python tools/fe_step_replay.py --chain-dir <chain dir> --config <toml>
                                   --steps 36-46 --out <json>

The FE reference chains (verification/chain.py) store the committed P2
damage and the temperature of every load step, but of the alternation only
its number of iterations.  This tool recomputes chosen steps with the same
algorithm (verification.fem.schemes.fe_am_step: Newton for the displacement,
the classic obstacle solver for the damage, stop when the largest damage
change falls below ctx.am_tol) and records per alternation:

  inc_max, delta_max, delta_avg   damage increment of the step so far, largest
                                  and mean change since the last alternation;
  e_el_after_u                    elastic energy after the displacement step
                                  (with the damage of the previous alternation);
  e_el, e_fv, e_total             elastic, fracture + viscous, and total energy
                                  after the damage step (tmcore's energy
                                  functions; the same discrete energy that the
                                  networks minimize).

Inputs of step n: the committed damage of step n-1, the stored temperature
of step n, the load row at t_n and the actual dt_n (phase viscosity).  The
start displacement is the equilibrium of step n-1 (one Newton solve), as in
the chain.  Check: the replay must reproduce the recorded number of
alternations and damage increment of every step; both are written to the
output, and the total energy must not increase between alternations (both
blocks minimize it).
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from tmcore.physics.elastic import mechanics_elastic_energy  # noqa: E402
from tools.case_field_maps import CaseMechanics  # noqa: E402
from verification.fem.mechanics import FEMech, newton  # noqa: E402
from verification.fem.phase import solve_obstacle_classic  # noqa: E402
from verification.fem.schemes import assembled, psi_fields  # noqa: E402

AM_MAX = 20000          # cap of the reference chains of this work


def parse_steps(text):
    """'36-46' or '36,40,44' (or a mix) -> sorted list of step indices."""
    steps = set()
    for part in text.split(","):
        if "-" in part:
            first, last = (int(v) for v in part.split("-"))
            steps.update(range(first, last + 1))
        else:
            steps.add(int(part))
    return sorted(steps)


def elastic_energy(ctx, U, alpha, alpha_old, temperature):
    """Elastic energy of the discrete problem (kN mm), tmcore's evaluator."""
    U = torch.as_tensor(U, dtype=torch.float64)
    with torch.no_grad():
        value = mechanics_elastic_energy(
            ctx.xy64, U[:, 0], U[:, 1], ctx.area64, ctx.conn, ctx.qdata64,
            torch.as_tensor(alpha, dtype=torch.float64),
            torch.as_tensor(alpha_old, dtype=torch.float64),
            torch.as_tensor(temperature, dtype=torch.float64),
            ctx.thermal_alpha_T, ctx.thermal_Tref, ctx.matprop, ctx.eps_r,
            ctx.eta_residual, ctx.line_edges_by_entity, ctx.traction,
            split_mode=ctx.split_mode, thermal_strain=ctx.thermal_strain)
    return float(value)


def replay_step(case, alpha_old, temperature, t, dt, U_start):
    """Alternation of one step with the full history (see module docstring)."""
    ctx = case.ctx
    ctx.set_time_step(dt)
    ctx.set_boundary_spec(case.spec, case.groups, case.path.value_at(t))
    oldc = np.clip(np.asarray(alpha_old, dtype=np.float64), 0.0, 1.0)
    n_elem = int(ctx.conn.shape[0])
    # Variational formulation: the drive has no history floor.
    floor = (torch.zeros(n_elem, dtype=torch.float64), torch.zeros(n_elem, dtype=torch.float64))
    if not ctx.variational:
        raise ValueError("the replay is written for the variational formulation")
    # Fracture and viscous energy: the phase quadratic without the drive,
    # 1/2 x^T K0 x - f0^T x + 1/2 c a_old^T M a_old (constant per step).
    K0, f0 = assembled(ctx, np.zeros(n_elem), oldc)
    fv_const = 0.5 * float(oldc @ f0)
    U = ctx.apply_boundary(torch.as_tensor(U_start, dtype=torch.float64), t)
    alpha_trial, x, hist = oldc.copy(), oldc.copy(), []
    for it in range(AM_MAX):
        fe = FEMech(ctx.xy64, ctx.conn, ctx.area64, ctx.qdata64, alpha_trial, temperature,
                    ctx.matprop, eta_residual=ctx.eta_residual, eps_r=ctx.eps_r,
                    thermal_alpha_T=ctx.thermal_alpha_T, thermal_Tref=ctx.thermal_Tref,
                    line_edges_by_entity=ctx.line_edges_by_entity, traction=ctx.traction,
                    split_mode=ctx.split_mode, thermal_strain=ctx.thermal_strain)
        U, newton_its, residual = newton(fe, U, ctx.free, ctx.newton_tol)
        e_el_after_u = elastic_energy(ctx, U, alpha_trial, oldc, temperature)
        pf = psi_fields(ctx.xy64, ctx.conn, ctx.area64, ctx.qdata64, U, floor, temperature,
                        ctx.matprop, ctx.eta_residual, ctx.eps_r, ctx.thermal_alpha_T,
                        ctx.thermal_Tref, ctx.gcII, ctx.gcII_factor, split_mode=ctx.split_mode)
        drive = (pf["HI"] + ctx.ratio * pf["HII"]).numpy()
        K_as, f_as = assembled(ctx, drive, oldc)
        x_new, obstacle_its, kkt, _method, _seconds = solve_obstacle_classic(
            K_as, f_as, oldc, np.ones_like(oldc), x0=np.maximum(x, oldc))
        delta = np.abs(x_new - alpha_trial) if it > 0 else np.abs(x_new - oldc)
        e_el = elastic_energy(ctx, U, x_new, oldc, temperature)
        e_fv = 0.5 * float(x_new @ (K0 @ x_new)) - float(f0 @ x_new) + fv_const
        hist.append({"it": it, "inc_max": float(np.max(x_new - oldc)),
                     "delta_max": float(delta.max()), "delta_avg": float(delta.mean()),
                     "e_el_after_u": e_el_after_u, "e_el": e_el, "e_fv": e_fv,
                     "e_total": e_el + e_fv, "newton_its": int(newton_its),
                     "newton_res_inf": float(residual), "obstacle_its": int(obstacle_its),
                     "kkt": float(kkt)})
        x, alpha_trial = x_new, x_new
        if it > 0 and float(delta.max()) < ctx.am_tol:
            break
    return hist, x, U


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--chain-dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--steps", required=True, help="e.g. 36-46 or 36,40,44")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    chain_dir = Path(args.chain_dir)
    with (chain_dir / "chain.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    state = np.load(chain_dir / "chain_dvert.npz")
    times, alphas, temperatures = state["t"], state["alpha_p2"], state["temperature_K"]
    case = CaseMechanics(args.config)
    case.ctx.newton_tol = 1.0e-13
    case.ctx.am_max = AM_MAX
    steps = parse_steps(args.steps)
    if steps[0] < 1:
        raise ValueError("step 0 has no stored predecessor; replay steps >= 1")
    out = {"chain_dir": Path(chain_dir).name, "config": Path(args.config).name, "am_tol": case.ctx.am_tol,
           "steps": []}
    # Start displacement: equilibrium of the step before the first replayed one.
    first = steps[0] - 1
    _fe, U, _its, _res = case.solve(alphas[:, first], temperatures[:, first],
                                    float(times[first]), np.zeros((case.ctx.xy64.shape[0], 2)))
    for n in steps:
        t0 = time.perf_counter()
        hist, x, U = replay_step(case, alphas[:, n - 1], temperatures[:, n], float(times[n]),
                                 float(rows[n]["dt_s"]), U.numpy())
        totals = [h["e_total"] for h in hist]
        increases = [b - a for a, b in zip(totals, totals[1:]) if b > a]
        entry = {"step": n, "t": float(times[n]), "dt_s": float(rows[n]["dt_s"]),
                 "recorded_am_iterations": int(rows[n]["am_iterations"]),
                 "recorded_inc_max": float(rows[n]["inc_max"]),
                 "replay_am_iterations": len(hist), "replay_inc_max": hist[-1]["inc_max"],
                 "max_committed_alpha_difference": float(np.max(np.abs(x - alphas[:, n]))),
                 "total_energy_increases": len(increases),
                 "largest_total_energy_increase": max(increases) if increases else 0.0,
                 "seconds": time.perf_counter() - t0, "hist": hist}
        out["steps"].append(entry)
        Path(args.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
        print("step %d t %.6f: AM %d (recorded %d), inc %.4f (recorded %.4f), "
              "|x - stored| %.1e, E increases %d (max %.1e), %.0f s"
              % (n, entry["t"], entry["replay_am_iterations"], entry["recorded_am_iterations"],
                 entry["replay_inc_max"], entry["recorded_inc_max"],
                 entry["max_committed_alpha_difference"], entry["total_energy_increases"],
                 entry["largest_total_energy_increase"], entry["seconds"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

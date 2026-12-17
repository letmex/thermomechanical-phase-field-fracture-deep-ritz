"""Finite element alternation stopped by the paper's rule, chained along its own
trajectory.

    <CPU prefix> python tools/fe_rule_chain.py --chain-dir <FE chain> --config <network config>
        --steps 36-41 --variant base|gated|fe --out <json>

tools/fe_criterion_replay.py restarts every step from the stored FE state, so a
step accepted too early cannot delay the next event there.  Here step n starts
from the state that the rule accepted in step n-1 (from the stored FE state of
step k0-1 for the first step), on the FE chain's time grid and with its stored
temperatures.  The same exact alternation as in fe_criterion_replay
(Newton for u, obstacle solver for alpha, no acceleration) is stopped by
  base   the paper's rule (tmcore AMConvergenceTracker with the scheme config);
  gated  the same rule, but the rate clause, too, may accept only when the trend
         test finds no trend (the absolute clause already needs this);
  fe     the FE tolerance (largest damage change < am_tol = 1e-6).
Per step: alternations, the clause that accepted, the damage increment I_max of
the step and the comparison functional after it.  A crack event is a step with
I_max >= 0.3.  The question is whether the rule itself, on the exact iteration,
delays the event (then the delay is a property of the rule, not of the network)
and whether the gated variant removes the delay and at what cost.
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

from tmcore.config import load_config  # noqa: E402
from tmcore.solver.convergence import AMConvergenceTracker  # noqa: E402
from tools.case_field_maps import CaseMechanics  # noqa: E402
from tools.fe_step_replay import parse_steps  # noqa: E402
from verification.fem.mechanics import FEMech, newton  # noqa: E402
from verification.fem.phase import solve_obstacle_classic  # noqa: E402
from verification.fem.schemes import assembled, psi_fields  # noqa: E402

AM_MAX = 20000


def rule_step(case, cfg, variant, alpha_old, temperature, t, dt, U_start):
    ctx = case.ctx
    ctx.set_time_step(dt)
    ctx.set_boundary_spec(case.spec, case.groups, case.path.value_at(t))
    oldc = np.clip(np.asarray(alpha_old, dtype=np.float64), 0.0, 1.0)
    n_elem = int(ctx.conn.shape[0])
    floor = (torch.zeros(n_elem, dtype=torch.float64), torch.zeros(n_elem, dtype=torch.float64))
    conn = torch.as_tensor(np.asarray(ctx.conn), dtype=torch.long)
    area = torch.as_tensor(np.asarray(ctx.area64), dtype=torch.float64)
    nv = int(ctx.xy64.shape[0])
    old_t = torch.as_tensor(oldc)
    tracker = AMConvergenceTracker(cfg)
    U = ctx.apply_boundary(torch.as_tensor(U_start, dtype=torch.float64), t)
    alpha_trial, x = oldc.copy(), oldc.copy()
    by, hist, vetoed = "", [], 0
    for it in range(AM_MAX):
        fe = FEMech(ctx.xy64, ctx.conn, ctx.area64, ctx.qdata64, alpha_trial, temperature,
                    ctx.matprop, eta_residual=ctx.eta_residual, eps_r=ctx.eps_r,
                    thermal_alpha_T=ctx.thermal_alpha_T, thermal_Tref=ctx.thermal_Tref,
                    line_edges_by_entity=ctx.line_edges_by_entity, traction=ctx.traction,
                    split_mode=ctx.split_mode, thermal_strain=ctx.thermal_strain)
        U, _its, _res = newton(fe, U, ctx.free, ctx.newton_tol)
        pf = psi_fields(ctx.xy64, ctx.conn, ctx.area64, ctx.qdata64, U, floor, temperature,
                        ctx.matprop, ctx.eta_residual, ctx.eps_r, ctx.thermal_alpha_T,
                        ctx.thermal_Tref, ctx.gcII, ctx.gcII_factor, split_mode=ctx.split_mode)
        drive = (pf["HI"] + ctx.ratio * pf["HII"]).numpy()
        K_as, f_as = assembled(ctx, drive, oldc)
        x_new, _oi, _kkt, _m, _s = solve_obstacle_classic(K_as, f_as, oldc, np.ones_like(oldc),
                                                          x0=np.maximum(x, oldc))
        delta = np.abs(x_new - alpha_trial) if it > 0 else np.abs(x_new - oldc)
        x, alpha_trial = x_new, x_new
        hist.append((float(np.max(x_new - oldc)), float(delta.max())))
        if variant == "fe":
            if it > 0 and float(delta.max()) < ctx.am_tol:
                by = "fe_tol"
                break
            continue
        eff = torch.as_tensor(x_new)
        res = tracker.evaluate(eff, old_t, conn, area, nv)
        tracker.remember(eff)
        rec = tracker.trend_record
        if res["converged"] and variant == "gated" and rec and rec[6] == 1:
            vetoed += 1          # rate clause while a trend is detected: not accepted
            continue
        if res["converged"]:
            by = rec[-1] if rec else "rate"
            break
    return x, U, {"alternations": len(hist), "accepted_by": by, "rate_vetoed": vetoed,
                  "inc_max": float(np.max(x - oldc)), "hist": hist}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--chain-dir", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--steps", required=True)
    p.add_argument("--variant", choices=("base", "gated", "fe"), required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    chain = Path(a.chain_dir)
    with (chain / "chain.csv").open(encoding="utf-8", newline="") as h:
        rows = list(csv.DictReader(h))
    st = np.load(chain / "chain_dvert.npz")
    times, alphas, temps = st["t"], st["alpha_p2"], st["temperature_K"]
    cfg = load_config(a.config)
    case = CaseMechanics(a.config)
    case.ctx.newton_tol = 1.0e-13
    steps = parse_steps(a.steps)
    k0 = steps[0]
    alpha = alphas[:, k0 - 1].astype(np.float64)
    _fe, U, _i, _r = case.solve(alpha, temps[:, k0 - 1], float(times[k0 - 1]),
                                np.zeros((case.ctx.xy64.shape[0], 2)))
    U = U.numpy()
    gamma = getattr(case, "gamma_um", None)
    out = {"chain_dir": str(chain), "config": a.config, "variant": a.variant, "steps": []}
    for n in steps:
        t0 = time.perf_counter()
        alpha, U_t, r = rule_step(case, cfg, a.variant, alpha, temps[:, n], float(times[n]),
                                  float(rows[n]["dt_s"]), U)
        U = U_t.numpy() if hasattr(U_t, "numpy") else U_t
        r.update({"step": n, "t0": float(times[n - 1]), "t": float(times[n]),
                  "fe_chain_inc_max": float(rows[n]["inc_max"]),
                  "fe_chain_alternations": int(rows[n]["am_iterations"]),
                  "max_abs_to_chain": float(np.max(np.abs(alpha - alphas[:, n]))),
                  "seconds": time.perf_counter() - t0})
        np.save(Path(a.out).with_name(Path(a.out).stem + "_step%04d_alpha.npy" % n), alpha)
        out["steps"].append(r)
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
        print("%s step %d (%.6f, %.6f]: %d alt (%s, vetoed %d), I %.4f | chain I %.4f, %d alt | max|a-chain| %.3f, %.0f s"
              % (a.variant, n, r["t0"], r["t"], r["alternations"], r["accepted_by"], r["rate_vetoed"],
                 r["inc_max"], r["fe_chain_inc_max"], r["fe_chain_alternations"], r["max_abs_to_chain"],
                 r["seconds"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

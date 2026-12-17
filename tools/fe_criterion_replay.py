"""Apply the paper's stopping rule to the finite element alternation (are fewer
alternations a property of the rule or of the network?).

    python tools/fe_criterion_replay.py --chain-dir <FE chain> --config <network config>
                                        [--steps 1-50] --out <json>

For every chosen step n the FE alternation of tools/fe_step_replay.py is run
from the stored committed damage of step n-1 (Newton for u, obstacle solver
for alpha, no acceleration), and after each alternation the solver's own
tmcore.solver.convergence.AMConvergenceTracker (trend gate, drift, rate and
absolute clauses, stall cap, read from the scheme config) is evaluated on the
P2 damage.  The step is stopped at the first acceptance, or at the FE rule
(largest change < 1e-6) if that comes first.  Recorded per step: alternations
to acceptance, the damage increment I_max there, the stored FE increment of
the step, and the alternations of the FE chain.  The next step starts again
from the stored FE state, so the comparison is step by step on the reference
trajectory (no drift of the chain).  The FE alternation has no acceleration,
so an acceptance of the rule is final (no confirmation alternations).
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


def criterion_step(case, cfg, alpha_old, temperature, t, dt, U_start):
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
    accepted, accepted_by, inc_acc = None, "", None
    fe_stop = None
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
        eff = torch.as_tensor(x_new)
        res = tracker.evaluate(eff, old_t, conn, area, nv)
        tracker.remember(eff)
        x, alpha_trial = x_new, x_new
        if res["converged"] and accepted is None:
            accepted, inc_acc = it + 1, float(np.max(x_new - oldc))
            accepted_by = tracker.trend_record[-1] if tracker.trend_record else ""
            break
        if it > 0 and float(delta.max()) < ctx.am_tol:
            fe_stop = it + 1
            break
    return {"accepted_at": accepted, "accepted_by": accepted_by, "inc_at_accept": inc_acc,
            "fe_rule_stop": fe_stop, "inc_final_replay": float(np.max(x - oldc))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--chain-dir", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--steps", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--lpanel-load", default=None,
                   help="load file of the L-panel (tools/lpanel/winkler.py); applies its FE patch")
    a = p.parse_args()
    if a.lpanel_load:
        import contextlib
        from tools.lpanel.winkler import fe_patch, load_segment
        stack = contextlib.ExitStack()
        stack.enter_context(fe_patch(load_segment(Path(a.lpanel_load))))
    chain = Path(a.chain_dir)
    with (chain / "chain.csv").open(encoding="utf-8", newline="") as h:
        rows = list(csv.DictReader(h))
    st = np.load(chain / "chain_dvert.npz")
    times, alphas, temps = st["t"], st["alpha_p2"], st["temperature_K"]
    cfg = load_config(a.config)
    case = CaseMechanics(a.config)
    case.ctx.newton_tol = 1.0e-13
    case.ctx.am_max = AM_MAX
    steps = parse_steps(a.steps) if a.steps else list(range(1, len(rows)))
    out = {"chain_dir": str(chain), "config": a.config, "steps": []}
    outp = Path(a.out)
    if outp.exists():
        out = json.loads(outp.read_text(encoding="utf-8"))
    done = {e["step"] for e in out["steps"]}
    for n in steps:
        if n in done:
            continue
        t0 = time.perf_counter()
        _fe, U, _i, _r = case.solve(alphas[:, n - 1], temps[:, n - 1], float(times[n - 1]),
                                    np.zeros((case.ctx.xy64.shape[0], 2)))
        r = criterion_step(case, cfg, alphas[:, n - 1], temps[:, n], float(times[n]),
                           float(rows[n]["dt_s"]), U.numpy())
        r.update({"step": n, "t": float(times[n]), "fe_alternations": int(rows[n]["am_iterations"]),
                  "fe_inc_max": float(rows[n]["inc_max"]), "seconds": time.perf_counter() - t0})
        out["steps"].append(r)
        outp.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
        print("step %d: rule %s (%s) at inc %s / FE %d alt, inc %.4f, %.0f s"
              % (n, r["accepted_at"], r["accepted_by"],
                 "%.4f" % r["inc_at_accept"] if r["inc_at_accept"] is not None else "-",
                 r["fe_alternations"], r["fe_inc_max"], r["seconds"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

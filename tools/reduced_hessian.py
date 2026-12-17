"""Reduced Hessian of the discrete incremental energy at stored finite element
states.

At the converged state of load step n (stored P2 damage, nodal temperature,
displacement from Newton) the Hessian of the incremental energy E(u, a) of the
alternating minimization is assembled on the free displacement dofs and on the
inactive damage dofs I (a_old + tol < a < 1 - tol):

    K_uu  mechanics tangent              (FEMech.tangent)
    K_aa  phase quadratic at fixed u     (verification.fem.phase.assemble_quadratic,
                                          drive = psi(u), viscosity c = eta_PF / dt)
    K_ua  d(internal force)/d(a)         (autograd of FEMech.stress_int w.r.t. the
                                          damage at the quadrature points, mapped to P2)

    H = K_aa - K_au K_uu^{-1} K_ua       reduced Hessian on I
    lam_min(H)                           shift-invert Lanczos (sigma = 0), H^{-1} b
                                         from the factorized coupled Hessian
    omega = lam_max(K_aa^{-1} K_au K_uu^{-1} K_ua)
                                         linearized contraction factor of the
                                         alternation on I; 1 - omega is the
                                         smallest eigenvalue of (H, K_aa)

The symmetry of the coupling is checked against a finite difference of the
phase gradient in u (printed as sym_err).

    <CPU prefix> python tools/reduced_hessian.py --chain-dir <FE chain> --config <toml>
                 --steps 26-33 --out <json> [--lpanel-load <toml>]
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from tmcore.physics.split import tm_source_effective_stress_fields  # noqa: E402
from tools.case_field_maps import CaseMechanics  # noqa: E402
from tools.fe_step_replay import parse_steps  # noqa: E402
from verification.fem.schemes import assembled, psi_fields  # noqa: E402

TOL_ACTIVE = 1.0e-8


def coupling(fe, U, qdata):
    """K_ua (2V x n_p2): derivative of the internal force with respect to the
    P2 damage (constant strain per element, damage at the six quadrature points)."""
    eps = fe.strain(U).detach()
    aq = fe.alpha_q.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        exx = eps[:, 0:1] - fe.th_q
        eyy = eps[:, 1:2] - fe.th_q
        exy = eps[:, 2:3].expand_as(exx)
        st = tm_source_effective_stress_fields(exx, eyy, exy, aq, fe.matprop, eta_residual=fe.eta_residual,
                                               eps_r=fe.eps_r, split_mode=fe.split_mode)
        w = fe.wq[None, :]
        comps = [w * st["sigma_xx_tm_eff"], w * st["sigma_yy_tm_eff"], w * st["sigma_xy_tm_eff"]]
        # dS_k/d a_q per element (E, 3, 6): the stress at quadrature point q
        # depends only on a_q of its own element.
        dS = torch.stack([torch.autograd.grad(c.sum(), aq, retain_graph=(k < 2))[0]
                          for k, c in enumerate(comps)], dim=1)
    shp = qdata.quadrature_shapes.double()                      # (6 q, 6 dofs)
    dS_dofs = torch.einsum("ekq,qj->ekj", dS, shp)               # (E, 3, 6 P2 dofs)
    Ke = fe.area[:, None, None] * torch.einsum("eki,ekj->eij", fe.Gm, dS_dofs)  # (E, 6 u, 6 a)
    conn = fe.conn
    edofs = torch.stack([2 * conn[:, 0], 2 * conn[:, 0] + 1, 2 * conn[:, 1], 2 * conn[:, 1] + 1,
                         2 * conn[:, 2], 2 * conn[:, 2] + 1], dim=1)
    adofs = qdata.connectivity.long()
    rows = edofs[:, :, None].expand(-1, 6, 6).reshape(-1).numpy()
    cols = adofs[:, None, :].expand(-1, 6, 6).reshape(-1).numpy()
    n_p2 = int(qdata.coordinates.shape[0])
    return sp.coo_matrix((Ke.detach().reshape(-1).numpy(), (rows, cols)), shape=(2 * fe.V, n_p2)).tocsr()


def phase_gradient(ctx, U, temp, alpha, oldc):
    floor = (torch.zeros(ctx.E, dtype=torch.float64), torch.zeros(ctx.E, dtype=torch.float64))
    pf = psi_fields(ctx.xy64, ctx.conn, ctx.area64, ctx.qdata64, U, floor, temp, ctx.matprop,
                    ctx.eta_residual, ctx.eps_r, ctx.thermal_alpha_T, ctx.thermal_Tref, ctx.gcII,
                    ctx.gcII_factor, split_mode=ctx.split_mode)
    drive = (pf["HI"] + ctx.ratio * pf["HII"]).numpy()
    K, f = assembled(ctx, drive, oldc)
    return K, K @ alpha - f


def analyse(case, alpha_old, alpha, temp, t, dt, U):
    ctx = case.ctx
    ctx.set_time_step(dt)
    fe, U, _its, res = case.solve(alpha, temp, t, U)
    Uv = U.reshape(-1, 2) if U.dim() == 1 else U
    oldc = np.clip(alpha_old, 0.0, 1.0)
    K_aa, g = phase_gradient(ctx, Uv, temp, alpha, oldc)
    K_uu = fe.tangent(Uv)
    K_ua = coupling(fe, Uv, ctx.qdata64)
    free = np.flatnonzero(ctx.free)
    inact = np.flatnonzero((alpha > oldc + TOL_ACTIVE) & (alpha < 1.0 - TOL_ACTIVE))
    # symmetry check: d(phase gradient)/du . du  vs  K_ua^T du
    du = np.zeros(2 * fe.V)
    du[free] = np.random.default_rng(0).standard_normal(free.size)
    h = 1e-7 * max(1e-12, float(np.abs(Uv.numpy()).max())) / max(1e-12, np.abs(du).max())
    _K2, g2 = phase_gradient(ctx, Uv + h * torch.as_tensor(du.reshape(-1, 2)), temp, alpha, oldc)
    fd = (g2 - g) / h
    an = K_ua.T @ du
    sym_err = float(np.abs(fd[inact] - an[inact]).max() / max(1e-300, np.abs(an[inact]).max()))

    Kuu = K_uu[free][:, free].tocsc()
    Kua = K_ua[free][:, inact].tocsc()
    Kaa = K_aa[inact][:, inact].tocsc()
    nu, na = free.size, inact.size
    lu_uu = spla.splu(Kuu)
    C = spla.LinearOperator((na, na), dtype=np.float64, matvec=lambda x: Kua.T @ lu_uu.solve(Kua @ x))
    H = spla.LinearOperator((na, na), dtype=np.float64, matvec=lambda x: Kaa @ x - C.matvec(x))
    J = sp.bmat([[Kuu, Kua], [Kua.T, Kaa]], format="csc")
    lu_J = spla.splu(J)

    def hinv(b):
        z = np.zeros(nu + na)
        z[nu:] = b
        return lu_J.solve(z)[nu:]

    Hinv = spla.LinearOperator((na, na), dtype=np.float64, matvec=hinv)
    lam = spla.eigsh(H, k=1, sigma=0.0, which="LM", OPinv=Hinv, return_eigenvectors=False)
    lu_aa = spla.splu(Kaa)
    Minv = spla.LinearOperator((na, na), dtype=np.float64, matvec=lu_aa.solve)
    om = spla.eigsh(C, k=1, M=Kaa, Minv=Minv, which="LA", return_eigenvectors=False)
    # scale of K_aa for a dimensionless lam: smallest eigenvalue of K_aa itself
    lam_aa = spla.eigsh(Kaa, k=1, sigma=0.0, which="LM", return_eigenvectors=False)
    return {"lam_min_H": float(lam[0]), "lam_min_Kaa": float(lam_aa[0]), "omega": float(om[0]),
            "one_minus_omega": float(1.0 - om[0]), "n_free_u": int(nu), "n_inactive": int(na),
            "newton_res": float(res), "sym_err": sym_err}, U


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--chain-dir", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--steps", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--lpanel-load", default=None)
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
    case = CaseMechanics(a.config)
    case.ctx.newton_tol = 1.0e-13
    out = {"chain_dir": str(chain), "config": a.config, "steps": []}
    U = np.zeros((case.ctx.xy64.shape[0], 2))
    for n in parse_steps(a.steps):
        t0 = time.perf_counter()
        r, Ut = analyse(case, alphas[:, n - 1].astype(np.float64), alphas[:, n].astype(np.float64), temps[:, n].astype(np.float64), float(times[n]),
                        float(rows[n]["dt_s"]), U)
        U = Ut.reshape(-1, 2).numpy()
        r.update({"step": n, "t": float(times[n]), "fe_alternations": int(rows[n]["am_iterations"]),
                  "fe_inc_max": float(rows[n]["inc_max"]), "seconds": time.perf_counter() - t0})
        out["steps"].append(r)
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
        print("step %d t %.6g: lam_min(H) %.4e  lam_min(Kaa) %.4e  omega %.6f  inactive %d  alt %d  sym %.1e  %.0f s"
              % (n, r["t"], r["lam_min_H"], r["lam_min_Kaa"], r["omega"], r["n_inactive"],
                 r["fe_alternations"], r["sym_err"], r["seconds"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

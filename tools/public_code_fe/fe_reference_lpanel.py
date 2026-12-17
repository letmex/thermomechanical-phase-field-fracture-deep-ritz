"""Finite element reference for the public L-panel of Manav et al. (2024)
(Appendix B of the article: nucleation load of the same discrete problem).

Solves the discrete energy that the public code minimizes on its fine mesh
(examples/Lpanel_initiation, meshed_geom2.msh) with nodal (P1) fields, exactly
as source/compute_energy.py evaluates it for gradient_type = numerical:
  - strains and phase-field gradients from the P1 shape functions (their
    formula, signed element area);
  - damage, degradation and irreversibility penalty with the element mean of
    the nodal phase field;
  - AT2, volumetric split with K = lambda + 2/3 mu and eps33 = 0 (plane strain),
    E = 1, nu = 0.18, w1 = 1, l0 = 0.01, penalty weight 1/tol_ir^2 - 1,
    tol_ir = 5e-3;
  - boundary conditions of field_computation.py: u = v = 0 where the fixing
    window of y = -0.5, -0.5 < x < 0 equals one, v = U_p where the load window
    of y = 0, 0.44 < x < 0.5 equals one (u free); the end nodes of both
    segments are free, as in the public code (check_fe_vs_net_lpanel.py);
  - load steps of config.py (0.05 ... 0.5, then 0.55, 0.56, ...).
Alternating minimization per step: mechanics (piecewise quadratic; Newton on
the sign pattern of tr eps), then phase field (quadratic with the active set
of the penalty), until the largest nodal phase-field change < 1e-6.  A
residual stiffness of 1e-9 keeps the mechanics solvable once elements are
fully damaged (absent in the public code; it affects only steps after
nucleation).  Nucleation: first step with alpha_max >= 0.99 (as Appendix A).

    python tools/public_code_fe/fe_reference_lpanel.py --public-code <clone> <out.csv>
           [--stop 0.80] [--rule ours --config configs/network/lpanel_seed13.toml]

<clone> is a checkout of the public code with the patch of
patches/manav2024/ applied (its source/ and examples/Lpanel_initiation/ are read).

--rule ours: the same solver, but each step stops at the first
alternation accepted by the paper's stopping rule (the solver's own
tmcore.solver.convergence.AMConvergenceTracker with the criterion keys of the
given scheme config, l0 replaced by 0.01), evaluated on the nodal phase field
against the committed field of the previous step; the 1e-6 rule stays as a
fallback.  The accepted state is committed and starts the next step, so the
run is the load path of an exact solver under our rule.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

ROOT = Path(__file__).resolve().parents[2]
parse_mesh = None   # from the public code (utils.py), bound in main()

E_, NU, W1, L0, TOL_IR = 1.0, 0.18, 1.0, 0.01, 5e-3
LMB = E_ * NU / (1 + NU) / (1 - 2 * NU)
MU = E_ / (1 + NU) / 2.0
K = LMB + 2.0 / 3.0 * MU
WP = 1.0 / TOL_IR ** 2 - 1.0
C_W = 2.0
ETA = 1e-9
AM_TOL, AM_MAX = 1e-6, 20000


def operators(X, Y, T, A):
    ne, nn = T.shape[0], X.shape[0]
    rows = np.repeat(np.arange(ne), 3)
    cols = T.ravel()
    # public-code formula (compute_energy.field_grads), signed area
    bx = np.stack([Y[T[:, 1]] - Y[T[:, 2]], Y[T[:, 2]] - Y[T[:, 0]], Y[T[:, 0]] - Y[T[:, 1]]], 1) / (2 * A[:, None])
    by = np.stack([X[T[:, 2]] - X[T[:, 1]], X[T[:, 0]] - X[T[:, 2]], X[T[:, 1]] - X[T[:, 0]]], 1) / (2 * A[:, None])
    Bx = sp.csr_matrix((bx.ravel(), (rows, cols)), shape=(ne, nn))
    By = sp.csr_matrix((by.ravel(), (rows, cols)), shape=(ne, nn))
    M = sp.csr_matrix((np.full(3 * ne, 1.0 / 3.0), (rows, cols)), shape=(ne, nn))
    return Bx, By, M


def strains(Bx, By, u, v):
    e11, e22 = Bx @ u, By @ v
    e12 = 0.5 * (By @ u + Bx @ v)
    return e11, e22, e12


def psi_plus(e11, e22, e12):
    tr = e11 + e22
    return 0.5 * K * np.maximum(tr, 0) ** 2 + MU * (e11 ** 2 + e22 ** 2 - tr ** 2 / 3.0 + 2 * e12 ** 2), tr


def mechanics(Bx, By, A, g, x0, fixed, values, nn):
    Z = sp.csr_matrix(Bx.shape)
    E11, E22 = sp.hstack([Bx, Z]).tocsr(), sp.hstack([Z, By]).tocsr()
    E12 = 0.5 * sp.hstack([By, Bx]).tocsr()
    TR = E11 + E22
    gd = g + ETA
    free = np.setdiff1d(np.arange(2 * nn), fixed)
    x = x0.copy()
    x[fixed] = values
    sign = (TR @ x) > 0
    for _ in range(60):
        kv = K * np.where(sign, gd, 1.0)
        D = lambda w: sp.diags(A * w)  # noqa: E731
        H = (TR.T @ D(kv) @ TR + 2 * MU * (E11.T @ D(gd) @ E11 + E22.T @ D(gd) @ E22
                                           - TR.T @ D(gd / 3.0) @ TR + 2 * E12.T @ D(gd) @ E12)).tocsr()
        rhs = -H[free][:, fixed] @ values
        x[free] = spsolve(H[free][:, free].tocsc(), rhs)
        new = (TR @ x) > 0
        if np.array_equal(new, sign):
            break
        sign = new
    return x


def phase(Bx, By, M, A, psip, hist, a0):
    hbar = M @ hist
    act = (M @ a0) < hbar
    Klap = W1 / C_W * 2 * L0 ** 2 * (Bx.T @ sp.diags(A) @ Bx + By.T @ sp.diags(A) @ By)
    for _ in range(60):
        w = A * (2 * psip + 2 * W1 / C_W + act * W1 * WP)
        H = (M.T @ sp.diags(w) @ M + Klap).tocsc()
        f = M.T @ (A * (2 * psip + act * W1 * WP * hbar))
        a = spsolve(H, f)
        new = (M @ a) < hbar
        if np.array_equal(new, act):
            break
        act = new
    return a


def energies(Bx, By, M, A, x, a, hist, nn):
    u, v = x[:nn], x[nn:]
    e11, e22, e12 = strains(Bx, By, u, v)
    psip, tr = psi_plus(e11, e22, e12)
    ab = M @ a
    g = (1 - ab) ** 2
    E_el = np.sum(A * (g * psip + 0.5 * K * np.minimum(tr, 0) ** 2))
    gx, gy = Bx @ a, By @ a
    E_d = np.sum(A * W1 / C_W * (ab ** 2 + L0 ** 2 * (gx ** 2 + gy ** 2)))
    E_h = np.sum(A * 0.5 * W1 * WP * np.maximum(M @ hist - ab, 0) ** 2)
    return E_el, E_d, E_h


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--public-code", required=True, help="checkout of the public code")
    p.add_argument("--stop", type=float, default=0.80)
    p.add_argument("--rule", choices=("fe", "ours"), default="fe")
    p.add_argument("--config", default=str(ROOT / "configs" / "network" / "lpanel_seed13.toml"))
    args = p.parse_args()
    code = Path(args.public_code)
    sys.path.insert(0, str(code / "source"))
    global parse_mesh
    from utils import parse_mesh  # noqa: E402
    X, Y, T, A = parse_mesh(str(code / "examples" / "Lpanel_initiation" / "meshed_geom2.msh"))
    X, Y, T, A = np.asarray(X, float), np.asarray(Y, float), np.asarray(T), np.asarray(A, float)
    assert np.all(A > 0), "element orientation"
    nn = X.shape[0]
    Bx, By, M = operators(X, Y, T, A)
    # Constrained nodes exactly where the public code's distance functions
    # (field_computation.py) equal one: u = fix_window * N vanishes only there,
    # and v equals the load only there.  The function vanishes at the ends of
    # each line (relu(x (L - x))), so the end nodes of both segments are free.
    import torch
    from utils import DistanceFunction
    xy = torch.from_numpy(np.column_stack((X, Y))).to(torch.float)  # float32, as the public code
    fix_w = DistanceFunction(x_init=-0.5, y_init=-0.5, theta=0, L=0.5, d0=0.1, order=2)(xy).numpy()
    load_w = DistanceFunction(x_init=0.44, y_init=0, theta=0, L=0.06, d0=0.1, order=2)(xy).numpy()
    fix_nodes = np.flatnonzero(fix_w == 1.0)
    load_nodes = np.flatnonzero(load_w == 1.0)
    fixed = np.concatenate([fix_nodes, nn + fix_nodes, nn + load_nodes])
    disp = np.concatenate((np.linspace(0.0, 0.5, 11), np.linspace(0.55, 1.4, 86)))[1:]
    print("nodes %d elements %d fixed nodes %d load nodes %d" % (nn, T.shape[0], fix_nodes.size, load_nodes.size), flush=True)
    tracker_cfg = None
    if args.rule == "ours":
        import types
        sys.path[:0] = [str(ROOT), str(ROOT / "src")]
        from tmcore.config import load_config
        from tmcore.solver.convergence import AMConvergenceTracker
        c = load_config(args.config)
        tracker_cfg = types.SimpleNamespace(**{k: getattr(c, k) for k in vars(c)})
        tracker_cfg.l0 = L0
        conn_t = torch.as_tensor(T, dtype=torch.long)
        area_t = torch.as_tensor(A, dtype=torch.float64)
        print("rule ours: " + ", ".join("%s=%s" % (k, getattr(tracker_cfg, k)) for k in sorted(vars(tracker_cfg))
                                         if k.startswith("fixed_load_am_") and "anderson" not in k
                                         and "relax" not in k), flush=True)
    hist = np.zeros(nn)
    x = np.zeros(2 * nn)
    a = np.zeros(nn)
    out = Path(args.out)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["step", "disp", "am_iterations", "alpha_max", "inc_max", "E_el", "E_d", "E_hist", "seconds",
                    "stop_by"])
        for n, Up in enumerate(disp):
            if Up > args.stop + 1e-12:
                break
            t0 = time.perf_counter()
            values = np.concatenate([np.zeros(2 * fix_nodes.size), np.full(load_nodes.size, Up)])
            a_prev = a.copy()
            stop_by = "max_iter"
            if tracker_cfg is not None:
                tracker = AMConvergenceTracker(tracker_cfg)
                old_t = torch.from_numpy(hist.copy())
            for it in range(1, AM_MAX + 1):
                g = (1 - M @ a) ** 2
                x = mechanics(Bx, By, A, g, x, fixed, values, nn)
                e11, e22, e12 = strains(Bx, By, x[:nn], x[nn:])
                psip, _tr = psi_plus(e11, e22, e12)
                a_new = phase(Bx, By, M, A, psip, hist, a)
                change = float(np.max(np.abs(a_new - a)))
                a = a_new
                if tracker_cfg is not None:
                    eff = torch.from_numpy(a.copy())
                    res = tracker.evaluate(eff, old_t, conn_t, area_t, nn)
                    tracker.remember(eff)
                    if res["converged"]:
                        rec = tracker.trend_record
                        stop_by = "rule_" + (rec[-1] if rec and rec[-1] else "accept")
                        break
                if it > 1 and change < AM_TOL:
                    stop_by = "tol_1e-6"
                    break
            E_el, E_d, E_h = energies(Bx, By, M, A, x, a, hist, nn)
            row = [n, "%.2f" % Up, it, float(a.max()), float(np.max(a - a_prev)), E_el, E_d, E_h,
                   time.perf_counter() - t0, stop_by]
            w.writerow(row)
            fh.flush()
            print("step %d U_p %.2f: %d AM (%s), alpha_max %.4f, inc %.4f, %.0f s"
                  % (n, Up, it, stop_by, a.max(), row[4], row[-2]), flush=True)
            hist = a.copy()
    return 0


if __name__ == "__main__":
    sys.exit(main())

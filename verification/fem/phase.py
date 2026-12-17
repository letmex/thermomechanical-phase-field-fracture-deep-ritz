"""P2 obstacle problem: assembly and primal-dual active-set (PDAS) solver.

The frozen-drive phase subproblem is the bound-constrained quadratic

    min  1/2 a^T K a - f^T a   subject to  clamp01(alpha_old) <= a <= 1,

with K/f assembled from the SAME discrete terms as
tmcore.physics.phase.quadratic_phase_history_energy (drive (1-a)^2 term,
AT2 fracture a^2 + l0^2|grad a|^2, viscosity 1/2 c (a - a_old)^2).

The classic solver ports decision_polish_obstacle_ref.py::solve_obstacle
(PDAS with the projected-trial active-set rule, L-BFGS-B fallback).  The
improved solver keeps the same fixed point but escalates deliberately:
PDAS rounds continue while the KKT residual still decreases, then one
Hintermueller-style complementarity re-initialisation, and only then the
L-BFGS-B polish - so a cracked-state solve reaches KKT <= KKT_TOL without
silently accepting the 100-round cap.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

KKT_TOL = 1.0e-9
# Stage 1 of the improved solver stops once the KKT residual is below this
# fraction of KKT_TOL (well inside the acceptance tolerance, so the box
# projection at the exit cannot push it over).
STAGE1_KKT_FACTOR = 1.0e-3


def assemble_quadratic(qdata, area64, drive, w1_cw, l0, c_visc, old_box):
    """Assemble E(a) = 1/2 a^T K a - f^T a + const as K (CSR) and f (float64).

    Term-by-term against the production energy: drive D (1-a)^2 contributes
    K += 2D M_e, f += 2D int N; the AT2 fracture (w1/c_w)(a^2 + l0^2|grad a|^2)
    contributes K += 2 (w1/c_w) (M_e + l0^2 S_e); the viscosity
    1/2 c (a - a_old)^2 contributes K += c M_e, f += c M a_old.
    ``qdata`` is the float64 tmcore QuadraticPhaseData.
    """
    conn = qdata.connectivity.numpy().astype(np.int64)
    shp = qdata.quadrature_shapes.numpy()
    grd = qdata.quadrature_shape_gradients.numpy()
    wq = qdata.quadrature_weights.numpy()
    ndof = int(qdata.coordinates.shape[0])
    aw = area64[:, None] * wq[None, :]
    mass_e = np.einsum("eq,qi,qj->eij", aw, shp, shp)
    stiff_e = np.einsum("eq,eqik,eqjk->eij", aw, grd, grd)
    load_e = np.einsum("eq,qi->ei", aw, shp)
    rows = np.repeat(conn, 6, axis=1).reshape(-1)
    cols = np.tile(conn, (1, 6)).reshape(-1)
    k_e = (2.0 * drive + 2.0 * w1_cw + c_visc)[:, None, None] * mass_e \
        + 2.0 * w1_cw * l0 ** 2 * stiff_e
    K = sp.coo_matrix((k_e.reshape(-1), (rows, cols)),
                      shape=(ndof, ndof)).tocsr()
    M = sp.coo_matrix((mass_e.reshape(-1), (rows, cols)),
                      shape=(ndof, ndof)).tocsr()
    f = np.zeros(ndof)
    np.add.at(f, conn, 2.0 * drive[:, None] * load_e)
    f += c_visc * (M @ old_box)
    return K, f


def _kkt_residual(x, grad, lb, ub, diag):
    trial = np.clip(x - grad / diag, lb, ub)
    return float(np.max(np.abs(x - trial)))


def _lbfgsb_polish(K, f, lb, ub, x):
    """Scaled L-BFGS-B polish from the current point."""
    from scipy.optimize import minimize

    scale = 1.0 / max(abs(0.5 * x @ (K @ x) - f @ x), 1e-300)

    def fun(z):
        kz = K @ z
        return scale * (0.5 * z @ kz - f @ z), scale * (kz - f)

    res = minimize(fun, np.clip(x, lb, ub), jac=True, method="L-BFGS-B",
                   bounds=list(zip(lb, ub)),
                   options={"maxiter": 20000, "maxfun": 40000,
                            "ftol": 0.0, "gtol": 1e-16, "maxcor": 50})
    return res.x


def solve_obstacle(K, f, lb, ub, x0, kkt_tol=KKT_TOL):
    """min 1/2 x^T K x - f^T x with lb <= x <= ub (improved PDAS).

    Stage 1: the classic projected-trial PDAS (identical fixed point to the
    production reference; stops when the active set repeats).  Stage 2: while
    the KKT residual still decreases, keep running PDAS rounds past the set
    repeat (handles the slowly-converging cracked states).  Stage 3: a
    Hintermueller complementarity re-initialisation of the active sets.
    Stage 4: the L-BFGS-B polish.  Returns (x, rounds, kkt, method).
    """
    import time

    t0 = time.perf_counter()
    diag = K.diagonal()
    x = np.clip(x0, lb, ub)
    grad = K @ x - f
    prev_sets = None
    rounds = 0
    method = "pdas"

    def pdas_round(x, grad):
        trial = x - grad / diag
        low = trial <= lb
        up = (trial >= ub) & ~low
        return low, up

    # Stage 1: classic PDAS until the active set repeats or the KKT residual
    # is below STAGE1_KKT_FACTOR * kkt_tol.  The KKT exit matters in cracked
    # states: there hundreds of weakly active dofs (x = lb with a zero
    # multiplier) flip status every round at round-off level, so the set never
    # repeats and the loop ran to its 100-round cap although the KKT residual
    # had met the tolerance after a few rounds (porous specimen at t = 1.2 s:
    # kkt 5e-10 at round 3, 1e-13 at round 9, the capped loop took 65 s).
    # The point is projected onto the box at the exit (it is feasible to
    # round-off since the KKT residual bounds the bound violation).
    low, up = pdas_round(x, grad)
    while rounds < 100:
        rounds += 1
        if prev_sets is not None and np.array_equal(low, prev_sets[0]) \
                and np.array_equal(up, prev_sets[1]):
            break
        prev_sets = (low, up)
        x = np.where(low, lb, np.where(up, ub, x))
        free = ~(low | up)
        fixed = ~free
        k_ff = K[free][:, free].tocsc()
        rhs = f[free] - K[free][:, fixed] @ x[fixed]
        x[free] = spla.spsolve(k_ff, rhs)
        grad = K @ x - f
        if _kkt_residual(x, grad, lb, ub, diag) <= STAGE1_KKT_FACTOR * kkt_tol:
            x = np.clip(x, lb, ub)
            grad = K @ x - f
            break
        low, up = pdas_round(x, grad)
    kkt = _kkt_residual(x, grad, lb, ub, diag)

    # Stage 2: escalate while KKT decreases.
    if kkt > kkt_tol:
        method = "pdas_escalate"
        prev_kkt = kkt
        low, up = pdas_round(x, grad)
        while rounds < 1000:
            rounds += 1
            x = np.where(low, lb, np.where(up, ub, x))
            free = ~(low | up)
            fixed = ~free
            k_ff = K[free][:, free].tocsc()
            rhs = f[free] - K[free][:, fixed] @ x[fixed]
            x[free] = spla.spsolve(k_ff, rhs)
            grad = K @ x - f
            kkt = _kkt_residual(x, grad, lb, ub, diag)
            low, up = pdas_round(x, grad)
            if kkt <= kkt_tol:
                break
            if kkt >= 0.5 * prev_kkt:
                prev_kkt = kkt
                continue
            prev_kkt = kkt

    # Stage 3: complementarity re-initialisation (Hintermueller rule).
    if kkt > kkt_tol:
        method = "pdas_semismooth"
        c_speed = max(float(np.max(diag)), 1e-300)
        low = (x - c_speed * grad / diag) < lb - 1e-15
        up = ((x - c_speed * grad / diag) > ub + 1e-15) & ~low
        prev_sets = None
        while rounds < 1200:
            rounds += 1
            if prev_sets is not None and np.array_equal(low, prev_sets[0]) \
                    and np.array_equal(up, prev_sets[1]):
                break
            prev_sets = (low, up)
            x = np.where(low, lb, np.where(up, ub, x))
            free = ~(low | up)
            fixed = ~free
            k_ff = K[free][:, free].tocsc()
            rhs = f[free] - K[free][:, fixed] @ x[fixed]
            x[free] = spla.spsolve(k_ff, rhs)
            grad = K @ x - f
            kkt = _kkt_residual(x, grad, lb, ub, diag)
            if kkt <= kkt_tol:
                break
            low = (x - grad / diag) < lb
            up = ((x - grad / diag) > ub) & ~low

    # Stage 4: L-BFGS-B polish.
    feasible = bool(np.all(x >= lb - 1e-15) and np.all(x <= ub + 1e-15))
    if kkt > kkt_tol or not feasible:
        x = _lbfgsb_polish(K, f, lb, ub, x)
        grad = K @ x - f
        kkt = _kkt_residual(x, grad, lb, ub, diag)
        method += "+lbfgsb"
    return x, rounds, kkt, method


def solve_obstacle_classic(K, f, lb, ub, x0, kkt_tol=KKT_TOL, max_iter=100):
    """Classic active-set reference solver (for A/B tests)."""
    import time

    t0 = time.perf_counter()
    diag = K.diagonal()
    x = np.clip(x0, lb, ub)
    grad = K @ x - f
    prev_sets = None
    method, it = "pdas", 0
    for it in range(1, max_iter + 1):
        trial = x - grad / diag
        low = trial <= lb
        up = (trial >= ub) & ~low
        if prev_sets is not None and np.array_equal(low, prev_sets[0]) \
                and np.array_equal(up, prev_sets[1]):
            break
        prev_sets = (low, up)
        x = np.where(low, lb, np.where(up, ub, x))
        free = ~(low | up)
        fixed = ~free
        k_ff = K[free][:, free].tocsc()
        rhs = f[free] - K[free][:, fixed] @ x[fixed]
        x[free] = spla.spsolve(k_ff, rhs)
        grad = K @ x - f
    else:
        method = "pdas_maxiter"
    kkt = _kkt_residual(x, grad, lb, ub, diag)
    feasible = bool(np.all(x >= lb - 1e-15) and np.all(x <= ub + 1e-15))
    if kkt > kkt_tol or not feasible:
        x = _lbfgsb_polish(K, f, lb, ub, x)
        grad = K @ x - f
        kkt = _kkt_residual(x, grad, lb, ub, diag)
        method += "+lbfgsb"
    return x, it, kkt, method, time.perf_counter() - t0

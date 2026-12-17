"""Time-integration schemes of the verification chains.

Both schemes step the SAME discrete equations (tmcore kernels + the P1
Newton mechanics of verification.fem.mechanics and the P2 obstacle of
verification.fem.phase):

  am_converged  each load step iterates [Newton mechanics at fixed damage ->
                refresh trial history H = max(H_old, psi(u)) -> obstacle
                solve with the frozen drive] until the phase increment
                converges (the network AM analogue).  In the
                variational formulation the drive is psi(u) itself (floor 0,
                weight 1) and the thermal strain is the element mean, so the
                Newton and obstacle solves minimise one total energy; the
                obstacle keeps alpha >= alpha_old.
  lagged        one pass per step with the PREVIOUS step's drive
                (d_n = argmin E(d; He_{n-1}), u_n = Newton(alpha_n),
                He_n = max(He_{n-1}, psi(u_n)); mimics COMSOL).

Both use the tmcore kernels, so that the finite element reference and the
network solver evaluate the same discrete energy.
"""

import numpy as np
import torch

from .mechanics import FEMech, newton
from .phase import KKT_TOL, solve_obstacle, solve_obstacle_classic


def psi_fields(xy64, conn, area64, qdata64, U, H_old, temperature,
               matprop, eta_residual, eps_r, thermal_alpha_T, thermal_Tref,
               gcII, gcII_factor, *, split_mode):
    """psiI, psiII and the trial HI/HII = max(H_old, psi) in float64.

    Uses the P1 branch of the energy field evaluator; tmcore provides the
    split kernels.

    ``split_mode`` selects the energy decomposition (``"tm_source"`` or
    ``"voldev"``); it must match the split used in the PINN mechanics block.
    """
    from tmcore.physics.split import energy_split, apply_thermal_strain
    from tmcore.physics.history import element_mean_delta_T
    from tmcore.mesh.p1 import gradients as p1_gradients

    strain_11, strain_22, strain_12, _gx, _gy = p1_gradients(
        xy64, U[:, 0], U[:, 1], torch.zeros_like(U[:, 0]), area64, conn
    )
    temperature = torch.as_tensor(temperature, dtype=torch.float64)
    delta_T_elem = element_mean_delta_T(temperature, conn, thermal_Tref)
    elastic = apply_thermal_strain(
        strain_11, strain_22, strain_12, delta_T=delta_T_elem,
        alpha_T=thermal_alpha_T,
    )
    split = energy_split(elastic["eps_xx"], elastic["eps_yy"],
                         elastic["eps_xy"], matprop,
                         split_mode=split_mode, eps_r=eps_r)
    HI = torch.maximum(H_old[0].detach(), split["psiI"].detach()).detach()
    HII = torch.maximum(H_old[1].detach(), split["psiII"].detach()).detach()
    return {"psiI": split["psiI"], "psiII": split["psiII"],
            "HI": HI, "HII": HII,
            "He": HI + float(gcII_factor_map(gcII, gcII_factor, matprop)) * HII}


def gcII_factor_map(gcII, gcII_factor, matprop):
    """r = Gc_I / Gc_II as a float (explicit gcII required).

    Production computes this ratio on FLOAT32 material tensors, so the
    division is reproduced in float32 here; the float64 evaluation differs
    by ~1.3e-7 relative, which the AM amplifies over a step.
    """
    if gcII is None:
        raise ValueError("explicit Gc_II required")
    gc32 = torch.tensor(float(matprop.w1) * float(matprop.l0), dtype=torch.float32)
    gcII32 = torch.tensor(float(gcII), dtype=torch.float32)
    return float((gc32 / gcII32).detach().cpu())


class ChainContext:
    """Everything the schemes need for one mesh / one case.

    xy64 (V, 2) mm float64, conn (E, 3), area64 (E,), qdata64
    (QuadraticPhaseData float64), matprop (float64 tensors), ratio, c_visc,
    eta_residual, eps_r, thermal_alpha_T, thermal_Tref, w1_cw, l0, free dofs,
    and the boundary node sets bottom / top / anchor.
    """

    def __init__(self, xy64, conn, area64, qdata64, matprop, gcII, gcII_factor,
                 eta_residual, eps_r, thermal_alpha_T, thermal_Tref,
                 phase_viscous_etaPF_kN_per_mm2_s, phase_viscous_dt_s,
                 bottom, top, anchor, *, split_mode, formulation):
        self.xy64 = xy64
        self.conn = conn
        self.area64 = area64
        self.qdata64 = qdata64
        self.matprop = matprop
        self.V = int(xy64.shape[0])
        self.E = int(conn.shape[0])
        # Formulation of the configuration (SimulationConfig.formulation):
        # the variational one drives with psiI + psiII (weight exactly 1),
        # has no history floor and uses the element-mean thermal strain.
        if formulation not in ("history", "variational"):
            raise ValueError("unknown formulation %r" % (formulation,))
        self.formulation = formulation
        self.variational = formulation == "variational"
        self.thermal_strain = "element" if self.variational else "quadrature"
        self.ratio = 1.0 if self.variational else gcII_factor_map(gcII, gcII_factor, matprop)
        self.gcII = gcII
        self.gcII_factor = gcII_factor
        self.eta_residual = float(eta_residual)
        self.eps_r = float(eps_r)
        self.thermal_alpha_T = float(thermal_alpha_T)
        self.thermal_Tref = float(thermal_Tref)
        eta_pf = float(phase_viscous_etaPF_kN_per_mm2_s)
        self.phase_viscous_etaPF_kN_per_mm2_s = eta_pf
        dt = max(float(phase_viscous_dt_s), 1.0e-12)
        self.c_visc = eta_pf / dt if eta_pf > 0.0 else 0.0
        self.w1_cw = float(matprop.w1) / 2.0  # AT2: c_w = 2
        self.l0 = float(matprop.l0)
        self.free = None
        self.bottom = bottom
        self.top = top
        self.anchor = int(anchor)
        self.split_mode = split_mode  # energy split of the configuration
        self.newton_tol = 1.0e-13
        self.am_tol = 1.0e-6
        self.am_max = 800
        self.line_edges_by_entity = None
        self.traction = None
        self.essential_values = {}

    def set_time_step(self, time_step_s):
        """Use the actual load dt in the unchanged phase-viscosity term."""
        dt = float(time_step_s)
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("time_step_s must be positive and finite")
        eta = self.phase_viscous_etaPF_kN_per_mm2_s
        self.c_visc = eta / max(dt, 1.0e-12) if eta > 0.0 else 0.0

    def _set_nodal_constraints(self, values):
        """Share nodal elimination between old oracle calls and boundary data."""
        self.essential_values = dict(values)
        self.constrained = np.asarray(sorted(values), dtype=np.int64)
        self.free = np.ones(2 * self.V, dtype=bool)
        self.free[self.constrained] = False

    def set_boundary_spec(self, spec, boundary_groups, row):
        """Resolve the common BoundarySpec into FE nodal values and loads.

        An unconstrained component is fixed at the specified anchor, matching
        the network subtraction there.  The anchor must coincide with a
        vertex for this nodal-elimination FE reference.
        """
        groups = boundary_groups["line_nodes_by_entity"]
        values = {}
        for field, component in (("u", 0), ("v", 1)):
            entries = [item for item in spec.dirichlet if item.field == field]
            for item in entries:
                value = 0.0 if not item.column else float(row[item.column])
                for entity in item.edges:
                    for node in groups[entity]:
                        values[2 * node + component] = value
            if not entries:
                anchor_xy = torch.as_tensor(spec.anchor_xy_mm, dtype=self.xy64.dtype)
                distance = torch.max(torch.abs(self.xy64 - anchor_xy), dim=1).values
                anchor = int(torch.argmin(distance))
                scale = max(float(torch.max(self.xy64.max(0).values - self.xy64.min(0).values)), 1.0e-300)
                if float(distance[anchor]) > 1.0e-7 * scale:
                    # The mesh view is float32-promoted; permit that storage
                    # rounding only, never silently snap an interior anchor.
                    raise ValueError("FE anchor must coincide with a mesh vertex")
                values[2 * anchor + component] = 0.0
        self._set_nodal_constraints(values)
        self.line_edges_by_entity = boundary_groups
        self.traction = {}
        for item in spec.traction:
            for entity in item.edges:
                value = list(self.traction.get(entity, (0.0, 0.0)))
                for component, column in enumerate(item.columns):
                    if column:
                        value[component] = float(row[column])
                self.traction[entity] = tuple(value)
        self.top_displacement = 0.0
        for item in spec.dirichlet:
            if item.field == "v":
                nodes = [node for entity in item.edges for node in groups[entity]]
                if nodes and bool(torch.all(self.xy64[nodes, 1] == self.xy64[:, 1].max())):
                    self.top_displacement = 0.0 if not item.column else float(row[item.column])

    def apply_boundary(self, U, t):
        """Set the prescribed values on a fresh displacement guess."""
        U = U.clone()
        flat = U.reshape(-1)
        for dof, value in self.essential_values.items():
            flat[dof] = value
        return U

def fe_am_step(ctx, alpha_old_p2, H_old, temp, U0, solver="classic"):
    """One load step of the converged AM scheme."""
    oldc = torch.clamp(
        torch.as_tensor(alpha_old_p2, dtype=torch.float64), 0.0, 1.0
    ).numpy()
    alpha_trial = oldc.copy()
    U = U0.clone()
    hist = []
    x = oldc.copy()
    drive = None
    pf = None
    # Lower bound of the refreshed drive: the committed history, or zero in
    # the variational formulation (drive = current psi).
    floor = (tuple(torch.zeros_like(value) for value in H_old) if ctx.variational
             else H_old)
    for it in range(ctx.am_max):
        fe = FEMech(ctx.xy64, ctx.conn, ctx.area64, ctx.qdata64, alpha_trial,
                    temp, ctx.matprop, eta_residual=ctx.eta_residual,
                    eps_r=ctx.eps_r, thermal_alpha_T=ctx.thermal_alpha_T,
                    thermal_Tref=ctx.thermal_Tref,
                    line_edges_by_entity=ctx.line_edges_by_entity,
                    traction=ctx.traction,
                    split_mode=ctx.split_mode,
                    thermal_strain=ctx.thermal_strain)
        U, n_its, res_inf = newton(fe, U, ctx.free, ctx.newton_tol)
        pf = psi_fields(ctx.xy64, ctx.conn, ctx.area64, ctx.qdata64, U,
                        floor, temp, ctx.matprop, ctx.eta_residual,
                        ctx.eps_r, ctx.thermal_alpha_T, ctx.thermal_Tref,
                        ctx.gcII, ctx.gcII_factor,
                        split_mode=ctx.split_mode)
        drive = (pf["HI"] + ctx.ratio * pf["HII"]).numpy()
        K_as, f_as = assembled(ctx, drive, oldc)
        if solver == "classic":
            # classic returns (x, iters, kkt, method, seconds)
            x_new, o_it, kkt, meth, _secs = solve_obstacle_classic(
                K_as, f_as, oldc, np.ones_like(oldc), x0=np.maximum(x, oldc))
        else:
            x_new, o_it, kkt, meth = solve_obstacle(
                K_as, f_as, oldc, np.ones_like(oldc), x0=np.maximum(x, oldc))
        delta = np.abs(x_new - alpha_trial) if it > 0 else np.abs(x_new - oldc)
        hist.append({
            "it": it, "inc_max": float(np.max(x_new - oldc)),
            "delta_max": float(delta.max()), "delta_avg": float(delta.mean()),
            "newton_its": n_its, "res_inf": res_inf, "obst_its": o_it,
            "kkt": kkt, "method": meth,
        })
        x = x_new
        alpha_trial = x_new
        if it > 0 and float(delta.max()) < ctx.am_tol:
            break
    return {"x": x, "U": U, "hist": hist, "drive": drive, "pf": pf}


def assembled(ctx, drive, oldc):
    """Assemble the obstacle quadratic for a drive (float64 numpy out)."""
    from .phase import assemble_quadratic

    K, f = assemble_quadratic(
        ctx.qdata64, ctx.area64.numpy() if torch.is_tensor(ctx.area64)
        else np.asarray(ctx.area64),
        np.asarray(drive, dtype=np.float64),
        ctx.w1_cw, ctx.l0, ctx.c_visc, oldc,
    )
    return K, f


def lagged_step(ctx, alpha_old_p2, H_old, temp, U0):
    """One load step of the lagged one-pass scheme.

    d_n = argmin E(d; He_{n-1}) with d >= d_{n-1}; u_n = Newton(alpha_n);
    He_n = max(He_{n-1}, psi(u_n)).  History formulation only.
    """
    if ctx.variational:
        raise ValueError("the lagged scheme is defined for the history formulation only")
    drive_prev = (H_old[0] + ctx.ratio * H_old[1]).numpy()
    oldc = torch.clamp(
        torch.as_tensor(alpha_old_p2, dtype=torch.float64), 0.0, 1.0
    ).numpy()
    K_as, f_as = assembled(ctx, drive_prev, oldc)
    x, rounds, kkt, meth = solve_obstacle(
        K_as, f_as, oldc, np.ones_like(oldc), x0=oldc)
    fe = FEMech(ctx.xy64, ctx.conn, ctx.area64, ctx.qdata64, x, temp,
                ctx.matprop, eta_residual=ctx.eta_residual, eps_r=ctx.eps_r,
                thermal_alpha_T=ctx.thermal_alpha_T, thermal_Tref=ctx.thermal_Tref,
                line_edges_by_entity=ctx.line_edges_by_entity,
                traction=ctx.traction,
                split_mode=ctx.split_mode,
                thermal_strain=ctx.thermal_strain)
    U, n_its, res = newton(fe, U0, ctx.free, ctx.newton_tol)
    pf = psi_fields(ctx.xy64, ctx.conn, ctx.area64, ctx.qdata64, U,
                    H_old, temp, ctx.matprop,
                    ctx.eta_residual, ctx.eps_r, ctx.thermal_alpha_T,
                    ctx.thermal_Tref, ctx.gcII, ctx.gcII_factor,
                    split_mode=ctx.split_mode)
    H_new = (pf["HI"].clone(), pf["HII"].clone())
    return {"x": x, "U": U, "H": H_new, "pf": pf,
            "kkt": kkt, "method": meth, "newton_its": n_its,
            "res_inf": res}

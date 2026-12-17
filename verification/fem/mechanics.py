"""P1 finite-element mechanics solver (the equilibrium reference).

Solves R(U) = 0 for the nodal displacements U (V, 2), dof order 2n / 2n + 1
matching tmcore, on the SAME discrete equation as the PINN: per-element
constant strain from P1 shape functions, the tm_source effective stress at
the six P2 quadrature points, and the same weak-residual assembly.

Everything runs in float64 on the float64 mesh view (the FE reference and
the network-vs-FE comparisons use the float64 area, not the float32
storage area of the solver).
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from verification._bootstrap import tmcore  # noqa: F401  (adds src/ to sys.path)
from tmcore.mesh.p2 import quadratic_phase_interpolate
from tmcore.physics.constraint import project_alpha_01
from tmcore.physics.split import tm_source_effective_stress_fields, tm_source_split, energy_split, inplane_positive_potential
from tmcore.physics.elastic import thermal_delta_T_for_mechanics


def assemble_traction_load(xy, line_edges_by_entity=None, traction=None):
    """Assemble ``∫ N_i t ds`` in kN/mm on two-node boundary segments.

    The same two-point Gauss rule as the natural-boundary energy is exact
    for a constant traction and a P1 trace.  Components are supplied
    independently by the boundary data resolver; an omitted component is 0.
    """
    xy = torch.as_tensor(xy, dtype=torch.float64)
    force = torch.zeros((xy.shape[0], 2), dtype=torch.float64)
    if line_edges_by_entity is None or traction is None:
        return force.reshape(-1)
    groups = line_edges_by_entity.get("line_edges_by_entity", line_edges_by_entity)
    r = np.sqrt(1.0 / 3.0)
    shapes = ((0.5 * (1.0 + r), 0.5 * (1.0 - r)),
              (0.5 * (1.0 - r), 0.5 * (1.0 + r)))
    for entity, edges in groups.items():
        value = traction.get(entity, traction.get(str(entity)))
        if value is None:
            continue
        load = torch.as_tensor(value, dtype=torch.float64)
        if load.shape != (2,) or not bool(torch.isfinite(load).all()):
            raise ValueError("traction must contain two finite components")
        for edge in edges:
            i, j = int(edge[0]), int(edge[1])
            half_length = 0.5 * torch.linalg.vector_norm(xy[j] - xy[i])
            for ni, nj in shapes:
                force[i] += half_length * ni * load
                force[j] += half_length * nj * load
    return force.reshape(-1)


class FEMech:
    """P1 mechanical equilibrium R(U) = 0 for given P2 alpha and nodal T.

    Inputs are float64 torch tensors from the tmcore mesh view:
      xy (V, 2) mm, conn (E, 3), area (E,) float64, qdata (QuadraticPhaseData,
      float64), alpha_p2 (n_p2,), temperature (V,) K, and the material
      constants container (tmcore MaterialProperties with float64 tensors).
    """

    def __init__(self, xy, conn, area, qdata, alpha_p2, temperature, matprop,
                 eta_residual=1.0e-5, eps_r=1.0e-5, thermal_alpha_T=1.89e-5,
                 thermal_Tref=773.15, line_edges_by_entity=None, traction=None,
                 *, split_mode, thermal_strain):
        self.xy = xy
        self.conn = conn
        self.area = area
        self.V = int(xy.shape[0])
        self.matprop = matprop
        self.eta_residual = float(eta_residual)
        self.eps_r = float(eps_r)
        self.split_mode = split_mode
        self.external_force = assemble_traction_load(xy, line_edges_by_entity, traction)
        self.Gx = qdata.barycentric_gradients[:, :, 0]  # (E, 3) dN_i/dx
        self.Gy = qdata.barycentric_gradients[:, :, 1]
        self.wq = qdata.quadrature_weights  # (6,), sums to 1
        alpha_proj = project_alpha_01(
            torch.as_tensor(alpha_p2, dtype=torch.float64).reshape(-1)
        ).detach()
        self.alpha_q = quadratic_phase_interpolate(alpha_proj, qdata)[0].detach()
        self.temperature = torch.as_tensor(temperature, dtype=torch.float64).reshape(-1)
        # Same thermal strain representation as the PINN mechanics energy
        # (tmcore.physics.elastic.thermal_delta_T_for_mechanics).
        dT_q = thermal_delta_T_for_mechanics(
            xy, conn, qdata, self.temperature, thermal_Tref, thermal_strain
        )
        self.th_q = (float(thermal_alpha_T) * dT_q).detach()  # (E, 6)
        edofs = torch.stack(
            [2 * conn[:, 0], 2 * conn[:, 0] + 1,
             2 * conn[:, 1], 2 * conn[:, 1] + 1,
             2 * conn[:, 2], 2 * conn[:, 2] + 1], dim=1)
        rows = edofs[:, :, None].expand(-1, 6, 6).reshape(-1).numpy()
        cols = edofs[:, None, :].expand(-1, 6, 6).reshape(-1).numpy()
        self.rc = (rows, cols)
        E = conn.shape[0]
        # B: tensor strain; G: assembly with the engineering shear row.
        Bm = torch.zeros((E, 3, 6), dtype=torch.float64)
        Gm = torch.zeros((E, 3, 6), dtype=torch.float64)
        for i in range(3):
            Bm[:, 0, 2 * i] = self.Gx[:, i]
            Bm[:, 1, 2 * i + 1] = self.Gy[:, i]
            Bm[:, 2, 2 * i] = 0.5 * self.Gy[:, i]
            Bm[:, 2, 2 * i + 1] = 0.5 * self.Gx[:, i]
            Gm[:, 0, 2 * i] = self.Gx[:, i]
            Gm[:, 1, 2 * i + 1] = self.Gy[:, i]
            Gm[:, 2, 2 * i] = self.Gy[:, i]
            Gm[:, 2, 2 * i + 1] = self.Gx[:, i]
        self.Bm, self.Gm = Bm, Gm

    def strain(self, U):
        """Per-element constant strain (E, 3): exx, eyy, exy (tensor shear)."""
        ue = U[self.conn]
        exx = (self.Gx * ue[:, :, 0]).sum(1)
        eyy = (self.Gy * ue[:, :, 1]).sum(1)
        exy = 0.5 * ((self.Gy * ue[:, :, 0]).sum(1) + (self.Gx * ue[:, :, 1]).sum(1))
        return torch.stack([exx, eyy, exy], dim=1)

    def stress_int(self, eps):
        """Sum_q w_q sigma_eff,q via the chosen split kernel, (E, 3)."""
        exx_q = eps[:, 0:1] - self.th_q
        eyy_q = eps[:, 1:2] - self.th_q
        exy_q = eps[:, 2:3].expand_as(exx_q)
        st = tm_source_effective_stress_fields(
            exx_q, eyy_q, exy_q, self.alpha_q, self.matprop,
            eta_residual=self.eta_residual, eps_r=self.eps_r,
            split_mode=self.split_mode,
        )
        w = self.wq[None, :]
        return torch.stack(
            [(w * st["sigma_xx_tm_eff"]).sum(1),
             (w * st["sigma_yy_tm_eff"]).sum(1),
             (w * st["sigma_xy_tm_eff"]).sum(1)], dim=1)

    def residual(self, U):
        """Total-potential gradient: internal force minus external traction."""
        with torch.no_grad():
            S = self.stress_int(self.strain(U))
            a = self.area[:, None] if hasattr(self, "area") else None
            fu = a * (self.Gx * S[:, 0:1] + self.Gy * S[:, 2:3])
            fv = a * (self.Gy * S[:, 1:2] + self.Gx * S[:, 2:3])
            R = torch.zeros((self.V, 2), dtype=torch.float64)
            R[:, 0].index_add_(0, self.conn.reshape(-1), fu.reshape(-1))
            R[:, 1].index_add_(0, self.conn.reshape(-1), fv.reshape(-1))
        return R.reshape(-1) - self.external_force

    def tangent(self, U):
        """K = sum_e A_e G_e^T (dS/deps)_e B_e; the 3x3 block via autograd."""
        eps = self.strain(U).detach().clone().requires_grad_(True)
        with torch.enable_grad():
            S = self.stress_int(eps)
            J = torch.stack(
                [torch.autograd.grad(S[:, k].sum(), eps,
                                     retain_graph=(k < 2))[0] for k in range(3)],
                dim=1)
        Ke = self.area[:, None, None] * torch.einsum(
            "eki,ekj,ejl->eil", self.Gm, J.detach(), self.Bm)
        n = 2 * self.V
        return sp.coo_matrix((Ke.reshape(-1).numpy(), self.rc),
                             shape=(n, n)).tocsr()


def newton(fe, U0, free, tol, max_it=60):
    """Newton on the free dofs with a residual-norm backtracking line search.

    Returns (U, iterations, final residual inf-norm on the free dofs).
    """
    U = U0.clone()
    free_t = torch.as_tensor(free)
    r = fe.residual(U)[free_t]
    if r.numel() == 0:
        # Nodal elimination can prescribe every dof on a minimal mesh.  No
        # Newton solve is required, and the free residual is exactly empty.
        return U, 0, 0.0
    its = 0
    for its in range(1, max_it + 1):
        if float(r.abs().max()) <= tol:
            its -= 1
            break
        K = fe.tangent(U)
        Kff = K[free][:, free].tocsc()
        du = spla.spsolve(Kff, -r.numpy())
        du_t = torch.as_tensor(du, dtype=torch.float64)
        n0 = float(torch.linalg.vector_norm(r))
        step = 1.0
        while True:
            Ut = U.clone().reshape(-1)
            Ut[free_t] += step * du_t
            Ut = Ut.reshape(-1, 2)
            rt = fe.residual(Ut)[free_t]
            if float(torch.linalg.vector_norm(rt)) <= (1.0 - 1.0e-4 * step) * n0 \
                    or step < 1.0e-6:
                break
            step *= 0.5
        U, r = Ut, rt
    return U, its, float(r.abs().max())

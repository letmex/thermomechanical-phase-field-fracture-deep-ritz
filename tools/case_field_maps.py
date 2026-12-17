"""Field maps of one PINN-vs-FE case at chosen step ends: damage,
displacement, von Mises stress and temperature (used by case_figures.py).

The PINN runs store every committed field (alpha_p2, u, v, temperature)
per step.  The FE chains store alpha (P2), vertex damage and temperature
per step but only the final displacement, so the FE displacement at a step
end is recomputed here: one Newton solve of the same FE mechanics
(verification.fem.mechanics.FEMech, the equilibrium the chain itself
solved) with the FE damage and temperature of that step and the load row of
that time.  At a step end the FE chain recorded, the recomputed reaction
force is compared with the recorded one (``fe_reaction_check``; it must
agree to solver tolerance, otherwise the recomputation is wrong).

Stress: element-average effective stress of the model (the configured
split: tm_source spectral split with the plane-stress closure eps_zz =
-nu/(1-nu)(exx+eyy), or the vol/dev split; degraded positive part,
thermal strain at the quadrature points), evaluated with the same kernel
for PINN and FE; von Mises in plane stress,
sqrt(sxx^2 - sxx syy + syy^2 + 3 sxy^2).  Units in the maps: displacement
nm, stress MPa, temperature K.
"""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from tmcore.config import load_config  # noqa: E402
from tmcore.mesh.boundary_spec import load_boundary_file, validate_boundary_spec  # noqa: E402
from tmcore.mesh.gmsh_io import parse_mesh_boundary_groups  # noqa: E402
from tmcore.solver.simulation import _prepare_load_path, read_schedule  # noqa: E402
from verification.chain import _reaction_groups, build_context  # noqa: E402
from verification.fem.mechanics import FEMech, newton  # noqa: E402

MM_TO_NM = 1.0e6
KN_PER_MM2_TO_MPA = 1.0e3
BAND = 0.9          # element damage that separates fragments (fully damaged band)


def fragment_rigid_motion(xy, tri, element_damage, diff, band=BAND, min_vertices=20, keep=6):
    """Least-squares rigid motion (translation + small rotation) of a vertex field on every fragment.

    Fragments: edge-connected sets of elements with damage < ``band`` (a fully
    damaged band separates them).  ``diff`` (V, 2) is typically u_PINN - u_FE.
    Why: in the porous cases v is fixed on the top and bottom sides and u only
    at the anchor point, so a piece cut off by a through crack is held
    horizontally only by the residual stiffness of the band; its rigid
    position is then set by tiny details of the band and is not a stress error
    (tools/mechanics_check.py).  Returns the rigid-motion field
    (V, 2), zero on vertices of no fragment (a vertex of several fragments
    takes the fit of the largest), the number of fragments and the largest
    ``keep`` fragments with size, centroid, fitted motion and error shares."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    xy = np.asarray(xy, dtype=np.float64)
    tri = np.asarray(tri)
    intact = np.flatnonzero(np.asarray(element_damage, dtype=np.float64) < band)
    # Element adjacency through shared edges, intact elements only.
    edges = np.concatenate([tri[intact][:, [0, 1]], tri[intact][:, [1, 2]], tri[intact][:, [2, 0]]])
    owner = np.tile(np.arange(len(intact)), 3)
    key = np.sort(edges, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    key, owner = key[order], owner[order]
    same = np.all(key[1:] == key[:-1], axis=1)
    a, b = owner[:-1][same], owner[1:][same]
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(intact), len(intact)))
    n_comp, label = connected_components(graph, directed=False)
    rigid = np.zeros_like(diff, dtype=np.float64)
    taken = np.zeros(len(xy), dtype=np.int64)          # fragment size that set the vertex
    total = max(float(np.sum(diff ** 2)), 1e-300)
    info = []
    sizes = np.bincount(label, minlength=n_comp)
    for comp in np.argsort(-sizes):
        nodes = np.unique(tri[intact[label == comp]])
        if len(nodes) < min_vertices:
            break
        x, y = xy[nodes, 0], xy[nodes, 1]
        xc, yc = x.mean(), y.mean()
        # e_x = tx - th (y - yc), e_y = ty + th (x - xc)
        n = len(nodes)
        A = np.zeros((2 * n, 3))
        A[:n, 0] = 1.0
        A[:n, 2] = -(y - yc)
        A[n:, 1] = 1.0
        A[n:, 2] = x - xc
        rhs = np.concatenate([diff[nodes, 0], diff[nodes, 1]])
        coef, *_ = np.linalg.lstsq(A, rhs, rcond=None)
        fit = (A @ coef).reshape(2, n).T
        update = taken[nodes] < n
        rigid[nodes[update]] = fit[update]
        taken[nodes[update]] = n
        if len(info) < keep:
            info.append({"vertices": int(n), "centroid": [float(xc), float(yc)],
                         "tx": float(coef[0]), "ty": float(coef[1]), "theta_rad": float(coef[2]),
                         "error_share": float(np.sum(diff[nodes] ** 2) / total),
                         "rigid_share": float(np.sum(fit ** 2) / total)})
    return rigid, int(np.sum(sizes >= 1)), info


def vertex_average(element_values, xy, tri):
    """Area-weighted average of element values at the vertices (display only)."""
    xy = np.asarray(xy, dtype=np.float64)
    tri = np.asarray(tri)
    p0, p1, p2 = xy[tri[:, 0]], xy[tri[:, 1]], xy[tri[:, 2]]
    area = 0.5 * np.abs((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1]))
    weights = np.repeat(area[:, None], 3, axis=1).ravel()
    values = np.repeat(np.asarray(element_values, dtype=np.float64)[:, None], 3, axis=1).ravel()
    total = np.bincount(tri.ravel(), weights=weights * values, minlength=len(xy))
    norm = np.bincount(tri.ravel(), weights=weights, minlength=len(xy))
    return total / np.maximum(norm, 1e-300)


class CaseMechanics:
    """FE mechanics context of one configuration (mesh, boundary, loads)."""

    def __init__(self, config_path):
        self.cfg = load_config(config_path)
        self.ctx, self.mesh, _ = build_context(self.cfg)
        self.path, _digest = _prepare_load_path(read_schedule(self.cfg.schedule_file), self.cfg)
        self.spec = load_boundary_file(self.cfg.boundary_file)
        geometry = validate_boundary_spec(self.spec, self.cfg.mesh_file, self.path.columns)
        self.groups = parse_mesh_boundary_groups(self.cfg.mesh_file)
        self.reactions = _reaction_groups(self.spec, geometry, self.groups)

    def model(self, alpha_p2, temperature, time_s):
        """FEMech for given P2 damage and nodal temperature at ``time_s``
        (boundary values and tractions of that load row)."""
        ctx = self.ctx
        ctx.set_boundary_spec(self.spec, self.groups, self.path.value_at(time_s))
        return FEMech(ctx.xy64, ctx.conn, ctx.area64, ctx.qdata64,
                      np.asarray(alpha_p2, dtype=np.float64), np.asarray(temperature, dtype=np.float64),
                      ctx.matprop, eta_residual=ctx.eta_residual, eps_r=ctx.eps_r,
                      thermal_alpha_T=ctx.thermal_alpha_T, thermal_Tref=ctx.thermal_Tref,
                      line_edges_by_entity=ctx.line_edges_by_entity, traction=ctx.traction,
                      split_mode=ctx.split_mode, thermal_strain=ctx.thermal_strain)

    def solve(self, alpha_p2, temperature, time_s, guess):
        """FE displacement (V, 2) for the given damage and temperature."""
        fe = self.model(alpha_p2, temperature, time_s)
        start = self.ctx.apply_boundary(torch.as_tensor(guess, dtype=torch.float64), time_s)
        # Cracked states converge slowly from the PINN guess (non-smooth
        # split); the chain itself warm-starts from the previous step.
        displacement, iterations, residual = newton(fe, start, self.ctx.free, self.ctx.newton_tol,
                                                    max_it=300)
        return fe, displacement, iterations, residual

    def reactions_of(self, fe, displacement):
        """Reaction per boundary group (the chain's definition)."""
        residual = fe.residual(displacement).reshape(-1, 2)
        return {column: float(residual[torch.as_tensor(nodes), component].sum())
                for column, nodes, component in self.reactions}


def von_mises_mpa(fe, displacement):
    """Element-average von Mises stress (MPa) of a displacement field."""
    stress = fe.stress_int(fe.strain(torch.as_tensor(displacement, dtype=torch.float64)))
    stress = stress / fe.wq.sum()   # weights sum to 1; kept explicit
    sxx, syy, sxy = stress[:, 0], stress[:, 1], stress[:, 2]
    return (torch.sqrt(sxx ** 2 - sxx * syy + syy ** 2 + 3.0 * sxy ** 2) * KN_PER_MM2_TO_MPA).numpy()


def snapshot_fields(mechanics, pinn_fields, fe_state, time_s, fe_row_exact=None, fe_recorded=None):
    """All maps of one snapshot.

    ``pinn_fields``: the run's step npz contents; ``fe_state``: dict with the
    FE ``alpha_p2`` and ``temperature`` at ``time_s`` (a recorded step end or
    the time interpolation of two).  ``fe_recorded``: the chain's recorded
    reactions at that step end, for the consistency check.
    """
    V = int(pinn_fields["u"].shape[0])
    u_pinn = np.stack([pinn_fields["u"], pinn_fields["v"]], axis=1).astype(np.float64)
    pinn_model = mechanics.model(pinn_fields["alpha_p2"], pinn_fields["temperature_K"], time_s)
    fe_model, u_fe, iterations, residual = mechanics.solve(
        fe_state["alpha_p2"], fe_state["temperature"], time_s, u_pinn)
    u_fe = u_fe.numpy()
    out = {
        "damage": (pinn_fields["alpha_p2"][:V].astype(np.float64), fe_state["alpha_p2"][:V].astype(np.float64)),
        "displacement_nm": (u_pinn * MM_TO_NM, u_fe * MM_TO_NM),
        "von_mises_mpa": (von_mises_mpa(pinn_model, u_pinn), von_mises_mpa(fe_model, u_fe)),
        "temperature_K": (pinn_fields["temperature_K"].astype(np.float64),
                          np.asarray(fe_state["temperature"], dtype=np.float64)),
        "newton": {"iterations": int(iterations), "residual_inf": float(residual)},
    }
    if fe_recorded is not None:
        recomputed = mechanics.reactions_of(fe_model, torch.as_tensor(u_fe))
        out["fe_reaction_check"] = {
            key: {"recorded": fe_recorded[key], "recomputed": value,
                  "rel_diff": abs(value - fe_recorded[key]) / max(abs(fe_recorded[key]), 1e-300)}
            for key, value in recomputed.items() if key in fe_recorded}
    return out


def element_damage(maps, tri):
    """Element damage for the fragment split: mean vertex damage, the larger of PINN and FE."""
    tri = np.asarray(tri)
    pinn, fe = (np.asarray(values, dtype=np.float64) for values in maps["damage"])
    return np.maximum(pinn[tri].mean(axis=1), fe[tri].mean(axis=1))


def nonrigid_displacement_difference(maps, xy, tri):
    """u_PINN - u_FE (nm) without the rigid motion of separated pieces, when the plate is cut.

    Returns (difference (V, 2), number of fragments, share of the squared
    difference carried by the fragment rigid motions).  With one fragment the
    raw difference is returned (nothing is separated)."""
    u_pinn, u_fe = maps["displacement_nm"]
    raw = np.asarray(u_pinn) - np.asarray(u_fe)
    rigid, count, _info = fragment_rigid_motion(np.asarray(xy) * 1e3, tri, element_damage(maps, tri), raw)
    if count < 2:
        return raw, count, 0.0
    return raw - rigid, count, float(np.sum(rigid ** 2) / max(np.sum(raw ** 2), 1e-300))


def map_metrics(maps, xy=None, tri=None):
    """Relative L2 and max abs difference per quantity (FE = reference).

    With the mesh, also the displacement difference without the rigid motion
    of separated pieces (fragment_rigid_motion) and the share it removed."""
    metrics = {}
    for key in ("damage", "displacement_nm", "von_mises_mpa", "temperature_K"):
        pinn, fe = maps[key]
        diff = np.asarray(pinn) - np.asarray(fe)
        metrics[key] = {"rel_l2": float(np.linalg.norm(diff) / max(np.linalg.norm(fe), 1e-300)),
                        "max_abs": float(np.max(np.abs(diff)))}
    if xy is not None and tri is not None:
        diff, count, share = nonrigid_displacement_difference(maps, xy, tri)
        fe = np.asarray(maps["displacement_nm"][1])
        # Vertices inside the damaged band (vertex damage >= BAND in PINN or FE)
        # carry the whole crack opening where the two bands are offset; the
        # second block leaves them out.
        outside = np.maximum(np.asarray(maps["damage"][0]), np.asarray(maps["damage"][1])) < BAND
        metrics["displacement_nm_without_fragment_rigid_motion"] = {
            "fragments": count, "rigid_share_of_difference_norm2": share,
            "rel_l2": float(np.linalg.norm(diff) / max(np.linalg.norm(fe), 1e-300)),
            "max_abs": float(np.max(np.linalg.norm(diff, axis=1))),
            "outside_band_rel_l2": float(np.linalg.norm(diff[outside]) / max(np.linalg.norm(fe[outside]), 1e-300)),
            "outside_band_max_abs": float(np.max(np.linalg.norm(diff[outside], axis=1))) if np.any(outside) else 0.0}
    return metrics


def draw_snapshot(maps, xy, tri, title, out_path, t_pinn, t_fe, fe_label, time_unit=("s", 1.0)):
    """4 x 3 panels: damage, displacement magnitude, von Mises, temperature
    (rows) for PINN, FE and their difference (columns).  PINN and FE share
    each row's colour limits; von Mises limits are the 99th percentile
    (crack-tip peaks would wash out the map), the clipped maximum is named
    in the title.

    Details:
    - von Mises is drawn smooth from area-weighted vertex averages of the
      element values (flat element colours showed the triangles of the mesh);
      the titles keep the element maxima.
    - When a crack has cut the plate into pieces, the displacement difference
      panel shows u_PINN - u_FE without the rigid motion of each piece
      (fragment_rigid_motion: under the porous boundary conditions a cut-off
      piece is held horizontally only by the residual stiffness of the band,
      so its rigid position is not a stress error); the raw maximum and the
      removed share are named in the title."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.tri import Triangulation

    from tools.fe_compare_figure import AXIS, OUTLINE, SURFACE, TEXT, TEXT_SECONDARY, boundary_segments

    mesh = Triangulation(xy[:, 0] * 1e3, xy[:, 1] * 1e3, tri)
    outline = boundary_segments(xy * 1e3, tri)
    unit, scale = time_unit
    u_pinn, u_fe = maps["displacement_nm"]
    vm_pinn_elem, vm_fe_elem = (np.asarray(values, dtype=np.float64) for values in maps["von_mises_mpa"])
    vm_pinn, vm_fe = vertex_average(vm_pinn_elem, xy, tri), vertex_average(vm_fe_elem, xy, tri)
    rows = [
        ("damage", maps["damage"][0], maps["damage"][1], "gouraud", (0.0, 1.0), "signed"),
        ("|u| (nm)", np.linalg.norm(u_pinn, axis=1), np.linalg.norm(u_fe, axis=1), "gouraud", None, "vector"),
        ("von Mises (MPa)", vm_pinn, vm_fe, "gouraud", "p99", "signed"),
        ("temperature (K)", maps["temperature_K"][0], maps["temperature_K"][1], "gouraud", None, "signed"),
    ]
    fig, axes = plt.subplots(len(rows), 3, figsize=(12.8, 3.55 * len(rows) + 0.7), facecolor=SURFACE)
    for r, (name, pinn, fe, shading, limits, diff_kind) in enumerate(rows):
        both = np.concatenate([np.ravel(pinn), np.ravel(fe)])
        if limits == "p99":
            low, high = 0.0, float(np.percentile(both, 99.0))
            note = ", colour <= p99 %.0f (element max %.0f)" % (
                high, float(max(vm_pinn_elem.max(), vm_fe_elem.max())))
        elif limits is None:
            low, high = float(both.min()), float(both.max())
            note = ""
            if name.startswith("temperature") and high - low < 0.01:
                # A uniform field (isothermal load case): a +-0.5 K window
                # instead of stretching float32 rounding over the colours.
                centre = 0.5 * (low + high)
                low, high, note = centre - 0.5, centre + 0.5, ", uniform %.2f K" % centre
        else:
            (low, high), note = limits, ""
        if high <= low:
            high = low + 1e-12
        if diff_kind == "vector":
            raw = np.linalg.norm(u_pinn - u_fe, axis=1)
            nonrigid, count, share = nonrigid_displacement_difference(maps, xy, tri)
            difference = np.linalg.norm(nonrigid, axis=1)
            d_low, d_high, d_cmap = 0.0, max(float(difference.max()), 1e-12), "viridis"
            if count >= 2:
                # Vertices inside the damaged band belong to no piece; where the two
                # bands are offset they carry the whole crack opening, so the colours
                # stop at the 99th percentile and the maxima inside and outside the
                # band (vertex damage >= BAND in PINN or FE) are named separately.
                d_high = max(float(np.percentile(difference, 99.0)), 1e-12)
                in_band = np.maximum(np.asarray(maps["damage"][0]), np.asarray(maps["damage"][1])) >= BAND
                outside = float(difference[~in_band].max()) if np.any(~in_band) else 0.0
                inside = float(difference[in_band].max()) if np.any(in_band) else 0.0
                d_title = ("|u_PINN - u_FE| without rigid motion of the %d separated pieces (%.0f %% of the raw)\n"
                           "colour <= p99 %.3g nm; max %.3g nm outside the crack band, %.3g nm inside it"
                           % (count, 100.0 * share, d_high, outside, inside))
            else:
                d_title = "|u_PINN - u_FE| (max %.3g nm)" % float(raw.max())
        else:
            difference = np.asarray(pinn) - np.asarray(fe)
            bound = (float(np.percentile(np.abs(difference), 99.0)) if limits == "p99"
                     else float(np.max(np.abs(difference))))
            bound = max(bound, 1e-12)
            d_low, d_high, d_cmap = -bound, bound, "RdBu_r"
            if name.startswith("von Mises"):
                d_title = "PINN - FE (colour <= p99 %.3g; element max |diff| %.3g)" % (
                    bound, float(np.max(np.abs(vm_pinn_elem - vm_fe_elem))))
            else:
                d_title = "PINN - FE (max |diff| %.3g)" % float(np.max(np.abs(difference)))
        panels = ((pinn, "viridis", low, high, "PINN, t = %.6g %s: %s%s" % (t_pinn * scale, unit, name, note)),
                  (fe, "viridis", low, high, "%s %.6g %s" % (fe_label, t_fe * scale, unit)),
                  (difference, d_cmap, d_low, d_high, d_title))
        for c, (values, cmap, vmin, vmax, panel_title) in enumerate(panels):
            ax = axes[r, c]
            if shading == "flat":
                # No anti-aliasing: flat-shaded triangles then tile without
                # seams (tools/plot_fe_fields.py has the details).
                image = ax.tripcolor(mesh, facecolors=np.asarray(values), cmap=cmap, vmin=vmin, vmax=vmax,
                                     edgecolors="none", antialiased=False)
            else:
                image = ax.tripcolor(mesh, np.asarray(values), shading="gouraud", cmap=cmap, vmin=vmin, vmax=vmax)
            # Geometry outline: holes, notch, and the boundary pixels that
            # the rasteriser leaves uncovered.
            ax.add_collection(LineCollection(outline, colors=OUTLINE, linewidths=1.0))
            ax.set_aspect("equal")
            ax.set_title(panel_title, fontsize=8, color=TEXT)
            ax.tick_params(colors=TEXT_SECONDARY, labelsize=7)
            ax.set_xlabel("x (um)", fontsize=7.5, color=TEXT_SECONDARY)
            ax.set_ylabel("y (um)", fontsize=7.5, color=TEXT_SECONDARY)
            for spine in ax.spines.values():
                spine.set_color(AXIS)
            bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
            bar.ax.tick_params(labelsize=7, colors=TEXT_SECONDARY)
            bar.formatter.set_useOffset(False)   # absolute values on the bar
            bar.update_ticks()
    fig.suptitle(title, fontsize=10.5, color=TEXT)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.975))
    fig.savefig(out_path, dpi=120, facecolor=SURFACE)
    plt.close(fig)

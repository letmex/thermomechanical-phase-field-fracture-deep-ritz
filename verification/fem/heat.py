"""P1 finite-element transient heat conduction.

This module is the finite-element reference for the thermal equation used by
``tmcore.physics.heat``.  Coordinates are in millimetres, temperatures are in
kelvin, and the material data use SI units.  The element storage term follows
the project convention exactly: it uses the *element mean* temperature rather
than a consistent P1 mass matrix.  Consequently, the storage matrix of one
triangle is ``rho*c*A_m2/dt/9 * ones((3, 3))``.

The public ``P1HeatSolver`` class is intentionally small.  It assembles one
linear backward-Euler system and solves it with SciPy.  Natural boundary data
may be supplied as edge mappings, while ``line_edges_by_entity`` is the same
structure returned by ``tmcore.mesh.gmsh_io.parse_mesh_boundary_groups``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


MM_TO_M = 1.0e-3


def _array(value: Any, dtype: Any = np.float64) -> np.ndarray:
    """Convert NumPy, Torch, or array-like input without retaining aliases."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _triangle_geometry(coordinates: np.ndarray, connectivity: np.ndarray):
    """Return positive triangle areas and P1 shape-function gradients."""
    xy = coordinates[connectivity]
    twice_area = (
        (xy[:, 1, 0] - xy[:, 0, 0]) * (xy[:, 2, 1] - xy[:, 0, 1])
        - (xy[:, 2, 0] - xy[:, 0, 0]) * (xy[:, 1, 1] - xy[:, 0, 1])
    )
    if np.any(twice_area <= 0.0):
        bad = np.flatnonzero(twice_area <= 0.0)[:5].tolist()
        raise ValueError("P1 heat mesh must have counter-clockwise triangles; "
                         f"invalid element indices: {bad}")
    area = 0.5 * twice_area
    # These are dN_i/dx and dN_i/dy in inverse millimetres.
    gx = np.column_stack((xy[:, 1, 1] - xy[:, 2, 1],
                          xy[:, 2, 1] - xy[:, 0, 1],
                          xy[:, 0, 1] - xy[:, 1, 1])) / twice_area[:, None]
    gy = np.column_stack((xy[:, 2, 0] - xy[:, 1, 0],
                          xy[:, 0, 0] - xy[:, 2, 0],
                          xy[:, 1, 0] - xy[:, 0, 0])) / twice_area[:, None]
    return area, gx, gy


def element_conductivity(alpha, n_elements: int, connectivity: np.ndarray,
                         thermal_k0_W_per_mK: float,
                         thermal_conductivity_residual: float) -> np.ndarray:
    """Return one conductivity per element from nodal or element damage.

    ``alpha`` may be omitted, contain one value per element, contain one value
    per P1 vertex, or contain a P2 vector whose leading vertex block is used.
    The latter follows the existing tmcore heat kernel, which averages the
    three vertex entries when computing element conductivity.
    """
    if alpha is None:
        damage = np.zeros(n_elements, dtype=np.float64)
    else:
        raw = _array(alpha).reshape(-1)
        if raw.size == n_elements:
            damage = raw
        elif raw.size >= connectivity.max() + 1:
            # A submitted P2 field starts with the vertex values in tmcore's
            # storage layout.  The existing heat kernel uses those vertex
            # entries for its element mean, so keep the same discrete rule
            # here rather than silently introducing a different P2 average.
            damage = raw[: connectivity.max() + 1][connectivity].mean(axis=1)
        else:
            raise ValueError("alpha must have one value per element or P1 node")
    damage = np.clip(damage, 0.0, 1.0)
    return float(thermal_k0_W_per_mK) * (
        (1.0 - damage) ** 2 + float(thermal_conductivity_residual)
    )


def _segments(line_edges_by_entity, selected=None):
    """Yield ``(entity, node_a, node_b)`` from a mesh boundary mapping."""
    if line_edges_by_entity is None:
        return
    if isinstance(line_edges_by_entity, Mapping) and "line_edges_by_entity" in line_edges_by_entity:
        line_edges_by_entity = line_edges_by_entity["line_edges_by_entity"]
    wanted = None if selected is None else {int(v) for v in np.atleast_1d(selected)}
    if isinstance(line_edges_by_entity, Mapping):
        groups = line_edges_by_entity.items()
    else:
        groups = [(None, line_edges_by_entity)]
    for entity, edges in groups:
        if wanted is not None and entity not in wanted:
            continue
        for edge in edges:
            edge = tuple(int(v) for v in edge)
            if len(edge) != 2:
                raise ValueError("each P1 boundary segment must contain two nodes")
            yield entity, edge[0], edge[1]


def _entity_values(spec, entity, default=None):
    """Resolve a scalar boundary value from common mapping forms."""
    if spec is None:
        return default
    if np.isscalar(spec):
        return float(spec)
    if isinstance(spec, Mapping):
        if entity in spec:
            return spec[entity]
        if str(entity) in spec:
            return spec[str(entity)]
        # A single explicit value mapping is convenient for one boundary.
        for key in ("value", "q", "q_in_W_per_m2", "T_inf_K", "h_W_per_m2K"):
            if key in spec:
                return spec[key]
    return default


def _edge_pair(value, entity):
    """Extract ``(h, T_inf)`` from a convection value specification."""
    if isinstance(value, Mapping):
        if "h_W_per_m2K" not in value or "T_inf_K" not in value:
            raise ValueError(f"convection entity {entity} requires h and T_inf")
        return float(value["h_W_per_m2K"]), float(value["T_inf_K"])
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) != 2:
            raise ValueError(f"convection entity {entity} requires (h, T_inf)")
        return float(value[0]), float(value[1])
    raise ValueError(f"convection entity {entity} requires (h, T_inf)")


def _normalise_dirichlet(dirichlet, dirichlet_nodes=None, dirichlet_values=None):
    """Return sorted unique node indices and values for essential data."""
    if dirichlet is None and dirichlet_nodes is None:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    if dirichlet_nodes is not None:
        nodes = _array(dirichlet_nodes, np.int64).reshape(-1)
        if dirichlet_values is None:
            raise ValueError("dirichlet_values is required with dirichlet_nodes")
        vals = _array(dirichlet_values).reshape(-1)
    elif isinstance(dirichlet, Mapping):
        if "nodes" in dirichlet:
            nodes = _array(dirichlet["nodes"], np.int64).reshape(-1)
            vals = _array(dirichlet.get("values"), np.float64).reshape(-1)
        else:
            nodes = _array(list(dirichlet.keys()), np.int64).reshape(-1)
            vals = _array(list(dirichlet.values()), np.float64).reshape(-1)
    else:
        if len(dirichlet) != 2:
            raise ValueError("dirichlet must be {node: value} or (nodes, values)")
        nodes = _array(dirichlet[0], np.int64).reshape(-1)
        vals = _array(dirichlet[1], np.float64).reshape(-1)
    if nodes.size != vals.size:
        raise ValueError("Dirichlet nodes and values must have the same length")
    if np.any(nodes < 0):
        raise ValueError("Dirichlet node indices must be non-negative")
    order = np.argsort(nodes)
    nodes, vals = nodes[order], vals[order]
    if nodes.size and np.any(np.diff(nodes) == 0):
        # Duplicate values are harmless only when they agree exactly.
        for node in np.unique(nodes[np.diff(nodes, prepend=-1) == 0]):
            if not np.all(vals[nodes == node] == vals[nodes == node][0]):
                raise ValueError(f"conflicting Dirichlet values at node {node}")
        keep = np.r_[True, np.diff(nodes) != 0]
        nodes, vals = nodes[keep], vals[keep]
    return nodes, vals


def assemble_heat_system(
    coordinates,
    connectivity,
    previous_temperature_K,
    time_step_s,
    thermal_k0_W_per_mK=418.0,
    thermal_rho_kg_per_m3=1040.0,
    thermal_c_J_per_kgK=170.0,
    alpha=None,
    thermal_conductivity_residual=1.0e-5,
    line_edges_by_entity=None,
    heat_flux=None,
    convection=None,
    heat_source=None,
    area_elem_mm2=None,
):
    """Assemble ``A @ T = b`` for one backward-Euler heat step.

    The returned matrix and vector exclude Dirichlet elimination.  ``heat_flux``
    maps boundary entity IDs to inward flux in W/m². ``convection`` maps an
    entity ID to ``(h_W_per_m2K, T_inf_K)``.  ``heat_source`` is either a
    scalar W/m³ or one value per element.  Boundary integrals use the exact
    two-node Gauss result for linear P1 traces.
    """
    xy = _array(coordinates)
    conn = _array(connectivity, np.int64)
    if xy.ndim != 2 or xy.shape[1] != 2 or conn.ndim != 2 or conn.shape[1] != 3:
        raise ValueError("coordinates must be (n, 2) and connectivity (e, 3)")
    if np.any(conn < 0) or np.any(conn >= xy.shape[0]):
        raise ValueError("connectivity contains an invalid node index")
    prev = _array(previous_temperature_K).reshape(-1)
    if prev.size != xy.shape[0]:
        raise ValueError("previous_temperature_K must contain one value per node")
    dt = float(time_step_s)
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("time_step_s must be positive")

    area, gx, gy = _triangle_geometry(xy, conn)
    if area_elem_mm2 is not None:
        supplied_area = _array(area_elem_mm2).reshape(-1)
        if supplied_area.size != conn.shape[0]:
            raise ValueError("area_elem_mm2 must contain one value per element")
        if np.any(~np.isfinite(supplied_area)) or np.any(supplied_area <= 0.0):
            raise ValueError("area_elem_mm2 must contain positive finite values")
        area = supplied_area
    ne, nn = conn.shape[0], xy.shape[0]
    conductivity = element_conductivity(
        alpha, ne, conn, thermal_k0_W_per_mK,
        thermal_conductivity_residual,
    )
    # Conduction: area_m2 * (grad_K/mm / MM_TO_M)^2.  Keeping the unit
    # conversion explicit documents why the numerical area_mm2 factor remains.
    cond_scale = area * (MM_TO_M ** 2) / (MM_TO_M ** 2)
    ke = conductivity[:, None, None] * cond_scale[:, None, None] * (
        gx[:, :, None] * gx[:, None, :] + gy[:, :, None] * gy[:, None, :]
    )
    # Element-mean storage exactly matches tmcore.physics.heat.
    storage_coeff = (
        float(thermal_rho_kg_per_m3) * float(thermal_c_J_per_kgK)
        / dt * area * MM_TO_M ** 2 / 9.0
    )
    me = storage_coeff[:, None, None] * np.ones((ne, 3, 3), dtype=np.float64)
    rows = np.repeat(conn, 3, axis=1).reshape(-1)
    cols = np.tile(conn, (1, 3)).reshape(-1)
    matrix = sp.coo_matrix(
        ((ke + me).reshape(-1), (rows, cols)), shape=(nn, nn)
    ).tocsr()
    rhs = np.zeros(nn, dtype=np.float64)
    # M_storage @ T_previous, assembled without forming a global dense vector.
    np.add.at(rhs, conn, storage_coeff[:, None] * prev[conn].sum(axis=1)[:, None])

    if heat_source is not None:
        source = _array(heat_source).reshape(-1)
        if source.size == 1:
            source = np.full(ne, float(source[0]))
        elif source.size != ne:
            raise ValueError("heat_source must be scalar or one value per element")
        source_load = source * area * MM_TO_M ** 2 / 3.0
        np.add.at(rhs, conn, source_load[:, None])

    # Natural line terms: use the exact two-node line mass matrix (equivalent
    # to two-point Gauss for the quadratic integrands in this problem).
    # Convection entries are collected as triplets and added once: editing
    # the global matrix per segment would cost O(nnz) for every segment.
    edge_rows, edge_cols, edge_values = [], [], []
    for entity, i, j in _segments(line_edges_by_entity):
        length_m = float(np.linalg.norm(xy[j] - xy[i])) * MM_TO_M
        if length_m <= 0.0:
            raise ValueError(f"zero-length boundary segment on entity {entity}")
        q = _entity_values(heat_flux, entity, None)
        if q is not None:
            qload = float(q) * length_m / 2.0
            rhs[i] += qload
            rhs[j] += qload
        cv = _entity_values(convection, entity, None)
        if cv is not None:
            h, t_inf = _edge_pair(cv, entity)
            edge_matrix = h * length_m / 6.0 * np.array([[2.0, 1.0], [1.0, 2.0]])
            edge_rows.extend((i, i, j, j))
            edge_cols.extend((i, j, i, j))
            edge_values.extend(edge_matrix.reshape(-1))
            rhs[[i, j]] += h * t_inf * length_m / 2.0
    if edge_values:
        matrix = matrix + sp.coo_matrix((edge_values, (edge_rows, edge_cols)), shape=(nn, nn)).tocsr()
    return matrix, rhs


def solve_heat_step(
    coordinates,
    connectivity,
    previous_temperature_K,
    time_step_s,
    *,
    dirichlet=None,
    dirichlet_nodes=None,
    dirichlet_values=None,
    **assembly_kwargs,
):
    """Solve one transient P1 heat step and return nodal temperatures."""
    matrix, rhs = assemble_heat_system(
        coordinates, connectivity, previous_temperature_K, time_step_s,
        **assembly_kwargs,
    )
    nodes, values = _normalise_dirichlet(
        dirichlet, dirichlet_nodes=dirichlet_nodes,
        dirichlet_values=dirichlet_values,
    )
    n = matrix.shape[0]
    if np.any(nodes >= n):
        raise ValueError("Dirichlet node index exceeds the mesh size")
    result = np.empty(n, dtype=np.float64)
    result[nodes] = values
    constrained = np.zeros(n, dtype=bool)
    constrained[nodes] = True
    free = ~constrained
    if np.any(free):
        rhs_free = rhs[free].copy()
        if np.any(constrained):
            rhs_free -= matrix[free][:, constrained] @ values
        try:
            result[free] = spla.spsolve(matrix[free][:, free].tocsc(), rhs_free)
        except Exception as exc:  # make singular no-Dirichlet cases explicit
            raise ValueError("heat system is singular; add a Dirichlet or "
                             "convection boundary") from exc
    elif n == 0:
        return result
    if not np.all(np.isfinite(result)):
        raise ValueError("heat system solve returned non-finite temperatures")
    return result


@dataclass
class P1HeatSolver:
    """Reusable P1 transient heat solver for a fixed mesh and material."""

    coordinates: Any
    connectivity: Any
    thermal_k0_W_per_mK: float = 418.0
    thermal_rho_kg_per_m3: float = 1040.0
    thermal_c_J_per_kgK: float = 170.0
    thermal_conductivity_residual: float = 1.0e-5
    line_edges_by_entity: Any = None
    area_elem_mm2: Any = None

    def __post_init__(self):
        self.coordinates = _array(self.coordinates)
        self.connectivity = _array(self.connectivity, np.int64)
        computed_area, self.grad_x, self.grad_y = _triangle_geometry(
            self.coordinates, self.connectivity
        )
        if self.area_elem_mm2 is None:
            self.area_elem_mm2 = computed_area
        else:
            self.area_elem_mm2 = _array(self.area_elem_mm2).reshape(-1)
            if self.area_elem_mm2.size != self.connectivity.shape[0]:
                raise ValueError("area_elem_mm2 must contain one value per element")
            if np.any(~np.isfinite(self.area_elem_mm2)) or np.any(self.area_elem_mm2 <= 0.0):
                raise ValueError("area_elem_mm2 must contain positive finite values")

    def assemble(self, previous_temperature_K, time_step_s, **kwargs):
        """Assemble a system using this solver's mesh and material defaults."""
        defaults = {
            "thermal_k0_W_per_mK": self.thermal_k0_W_per_mK,
            "thermal_rho_kg_per_m3": self.thermal_rho_kg_per_m3,
            "thermal_c_J_per_kgK": self.thermal_c_J_per_kgK,
            "thermal_conductivity_residual": self.thermal_conductivity_residual,
            "line_edges_by_entity": self.line_edges_by_entity,
            "area_elem_mm2": self.area_elem_mm2,
        }
        defaults.update(kwargs)
        return assemble_heat_system(
            self.coordinates, self.connectivity, previous_temperature_K,
            time_step_s, **defaults,
        )

    def step(self, previous_temperature_K, time_step_s, **kwargs):
        """Solve one step; all extra keyword arguments follow solve_heat_step."""
        defaults = {
            "thermal_k0_W_per_mK": self.thermal_k0_W_per_mK,
            "thermal_rho_kg_per_m3": self.thermal_rho_kg_per_m3,
            "thermal_c_J_per_kgK": self.thermal_c_J_per_kgK,
            "thermal_conductivity_residual": self.thermal_conductivity_residual,
            "line_edges_by_entity": self.line_edges_by_entity,
            "area_elem_mm2": self.area_elem_mm2,
        }
        defaults.update(kwargs)
        return solve_heat_step(
            self.coordinates, self.connectivity, previous_temperature_K,
            time_step_s, **defaults,
        )

    solve = step


__all__ = [
    "P1HeatSolver", "assemble_heat_system", "solve_heat_step",
    "element_conductivity",
]

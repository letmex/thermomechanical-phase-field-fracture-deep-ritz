"""COMSOL export reader and crack-quantity kernels (SEN reference data).

Ports the verified parsing and crack measures of
diagnostics/decision_S1_sen_comsol.py.  Inputs are SI (metres); the module
returns metres and lets callers scale (the chain reports µm / mm).

Crack quantities:
  crack_length: Gamma = int [ d^2 / (2 l0) + (l0 / 2) |grad d|^2 ] dA (P1);
  tip_x: largest x among nodes with d >= thr, connected to the notch tip
  (within 3 l0 of TIP0) and inside the crack band |y - YC| <= 3 l0; the
  unconstrained variant (any component) is returned alongside for drift
  detection.
"""

import re
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def read_comsol(path, expressions=("T", "d", "He", "HI", "HII", "u", "v")):
    """COMSOL spreadsheet export -> (xy (N, 2) m, times (K,), {expr: (N, K)}).

    The last %-comment row is the column header (>= 2 spaces separated);
    every data column is ``<expr> (unit) @ t=<time>``.
    """
    if not expressions or len(set(expressions)) != len(expressions):
        raise ValueError("expressions must contain unique requested field names")
    header = None
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith("%"):
                break
            header = line
    if header is None:
        raise ValueError(f"{path}: missing COMSOL %-comment column header")
    cols = [c.strip() for c in re.split(r"\s{2,}", header.lstrip("%").strip())]
    data = np.loadtxt(path, comments="%", dtype=np.float64, ndmin=2)
    if data.shape[1] != len(cols):
        raise ValueError(
            f"{path}: {data.shape[1]} data columns vs {len(cols)} header columns"
        )
    times, fields = [], {e: [] for e in expressions}
    field_times = {e: [] for e in expressions}
    for j, c in enumerate(cols[2:], start=2):
        m = re.match(r"(\w+)(?: \([^)]*\))? @ t=([0-9.eE+-]+)$", c)
        if not m or m.group(1) not in fields:
            raise ValueError(f"{path}: unrecognized column {c!r}")
        name, t = m.group(1), float(m.group(2))
        if name == expressions[0]:
            times.append(t)
        fields[name].append(data[:, j])
        field_times[name].append(t)
    if any(not values for values in fields.values()):
        raise ValueError(f"{path}: a requested field is missing")
    out = {k: np.stack(v, axis=1) for k, v in fields.items()}
    if any(a.shape[1] != len(times) for a in out.values()):
        raise ValueError(f"{path}: inconsistent time counts across expressions")
    # Equal column counts alone cannot establish that T(t) and d(t) refer to
    # the same time.  Reject a shifted/reordered field before pairing results.
    if any(not np.array_equal(values, times) for values in field_times.values()):
        raise ValueError(f"{path}: inconsistent time values across expressions")
    return data[:, :2], np.asarray(times), out


def read_mphtxt_tri(path):
    """COMSOL native text mesh -> (all node xy (N, 2) m, tri2 (E, 6) corners)."""
    txt = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    i = next(k for k, s in enumerate(txt)
             if "number of mesh vertices" in s or "number of mesh points" in s)
    nv = int(txt[i].split("#")[0])
    j = next(k for k in range(i, len(txt))
             if "Mesh vertex coordinates" in txt[k] or "Mesh point coordinates" in txt[k])
    xy = np.array([[float(v) for v in txt[j + 1 + n].split()[:2]] for n in range(nv)])
    k = next(q for q, s in enumerate(txt) if re.match(r"\s*\d+\s+tri2\s+# type name", s))
    ne_line = next(q for q in range(k, k + 12) if "number of elements" in txt[q])
    start = next(q for q in range(ne_line, ne_line + 4)
                 if txt[q].strip().startswith("# Elements")) + 1
    ne = int(txt[ne_line].split("#")[0])
    el = np.array([[int(v) for v in txt[start + n].split()[:6]] for n in range(ne)])
    return xy, el


MATCH_TOL = 1.0e-15  # m: the two exports round differently in their last digit


def map_nodes(xy_export, xy_mesh, tri_corner):
    """Bijective nearest-neighbour map export nodes -> mesh corner nodes.

    Returns the triangles re-indexed by export node numbering and the maximum
    match distance (must be <= MATCH_TOL; second neighbours must be far).
    """
    from scipy.spatial import cKDTree

    corner_ids = np.unique(tri_corner)
    if len(corner_ids) != len(xy_export):
        raise ValueError(
            f"mesh corners {len(corner_ids)} vs export nodes {len(xy_export)}"
        )
    dist, idx = cKDTree(xy_export).query(xy_mesh[corner_ids])
    if float(dist.max()) > MATCH_TOL or len(np.unique(idx)) != len(idx):
        raise ValueError(
            f"node mapping failed: max distance {dist.max():.3e} m, "
            f"unique {len(np.unique(idx))}/{len(idx)}"
        )
    d2, _ = cKDTree(xy_export).query(xy_mesh[corner_ids], k=2)
    if float(d2[:, 1].min()) <= 100 * MATCH_TOL:
        raise ValueError("nearly coincident nodes present - needs handling")
    remap = np.full(len(xy_mesh), -1, dtype=np.int64)
    remap[corner_ids] = idx
    return remap[tri_corner], float(dist.max())


def p1_operators(xy, tri):
    """P1 triangle areas and shape-function gradients (for Gamma)."""
    p = xy[tri]
    d1, d2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    area = 0.5 * np.abs(det)
    inv = np.stack(
        [np.stack([d2[:, 1], -d1[:, 1]], 1),
         np.stack([-d2[:, 0], d1[:, 0]], 1)], 1) / det[:, None, None]
    gref = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    grad = np.einsum("ij,ejk->eik", gref, inv)
    return area, grad


def crack_length(d, tri, area, grad, l0):
    """Gamma = int [ d^2 / (2 l0) + (l0 / 2) |grad d|^2 ] dA (P1, SI units)."""
    de = d[tri]
    mass = ((de ** 2).sum(1) + de[:, 0] * de[:, 1]
            + de[:, 1] * de[:, 2] + de[:, 2] * de[:, 0])
    g = np.einsum("eik,ei->ek", grad, de)
    return float(np.sum(area * (mass / 6.0 / (2.0 * l0)
                                + 0.5 * l0 * (g ** 2).sum(1))))


def tip_x(xy, d, edges, thr, tip0, l0, band_center):
    """Connected crack tip x at threshold ``thr``.

    Nodes with d >= thr, connected (via mesh edges) to the notch tip seed set
    (within 3 l0 of ``tip0``) and inside the band |y - band_center| <= 3 l0;
    plus the un-banded variant (drift detection).  NaN when no damage set.
    """
    dmg = d >= thr
    if not dmg.any():
        return np.nan, np.nan
    keep = dmg[edges[:, 0]] & dmg[edges[:, 1]]
    e = edges[keep]
    n = len(d)
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    r = np.hypot(xy[:, 0] - tip0[0], xy[:, 1] - tip0[1])
    seeds = np.where(dmg & (r <= 3 * l0))[0]
    if not len(seeds):
        return np.nan, np.nan
    comp = np.isin(lab, np.unique(lab[seeds])) & dmg
    band = np.abs(xy[:, 1] - band_center) <= 3 * l0
    in_band = comp & band
    return (float(xy[in_band, 0].max()) if in_band.any() else np.nan,
            float(xy[comp, 0].max()))


def edges_of(tri):
    """Undirected triangle edges (deduplicated)."""
    e = np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    return np.unique(e, axis=0)

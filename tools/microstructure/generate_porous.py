"""Random porous microstructures for tmcore: Gaussian-random-field pores + Gmsh mesh.

The pore phase is the excursion set {z < c} of a stationary Gaussian random
field z (unit variance, Gaussian covariance with correlation length l_c),
the "one-cut" construction used for sintered-metal microstructures in the
phase-field literature (e.g. Su et al., CMAME 2021).  The threshold c is
calibrated so that the area fraction of the final pores equals the target
porosity.  Pores are cleaned so that the mesh can resolve every solid
feature:

  * holes inside a pore are filled (no solid islands inside pores);
  * pores smaller than an equivalent diameter d_min are removed;
  * pores closer than ``edge_margin`` to the square's boundary are removed,
    so the outer edges (which carry the rollers and the temperature) stay
    straight and unbroken;
  * of two pores closer than ``min_gap`` (thinner ligaments cannot be meshed
    with enough elements) the smaller one is removed.

Each pore boundary is the iso-line z = c (sub-pixel accurate), resampled to
about half the mesh size and entered into Gmsh/OpenCASCADE as one closed
spline; the solid is the square minus the pores, meshed with uniform P1
triangles of size h (the formal porous mesh has median edge 0.05 um).  The
script writes, for a case name N:

  data/mesh/N.msh             Gmsh 4.1 ASCII in mm; one physical group per
                              boundary curve named N_boundary_<curve tag>
  data/boundaries/N.toml      rollers (v = 0) on the bottom and top edges,
                              top-edge temperature from thermal_T_top_K,
                              anchor at (0, 0) - the porous-cooling setting
  configs/N.toml              configs/porous_cooling.toml with this mesh
                              and boundary file
  data/mesh/N.json            parameters and measured statistics

Lengths are given in micrometres on the command line.  Example:

  python tools/microstructure/generate_porous.py --name gen_p065_s1 \
      --porosity 0.065 --corr-length-um 0.35 --seed 1
"""

import argparse
import os
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
UM_TO_MM = 1.0e-3


# ---------------------------------------------------------------- random field
def gaussian_random_field(n_pixels, size_um, corr_length_um, seed):
    """Periodic stationary Gaussian field on an n x n pixel grid.

    White noise smoothed by a Gaussian kernel of standard deviation l_c / 2
    gives the covariance exp(-r^2 / l_c^2); the field is normalized to zero
    mean and unit variance.  Returns (z, pixel_um).
    """
    pixel = size_um / n_pixels
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((n_pixels, n_pixels))
    z = ndimage.gaussian_filter(noise, sigma=0.5 * corr_length_um / pixel, mode="wrap")
    z = (z - z.mean()) / z.std()
    return z, pixel


# --------------------------------------------------------------- pore geometry
def polygon_area(poly):
    """Signed shoelace area (positive for counter-clockwise)."""
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def resample_closed(poly, spacing):
    """Resample a closed polygon (first != last) to about ``spacing`` arc length."""
    closed = np.vstack([poly, poly[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(8, int(math.ceil(arc[-1] / spacing)))
    s = np.linspace(0.0, arc[-1], n, endpoint=False)
    return np.column_stack([np.interp(s, arc, closed[:, 0]), np.interp(s, arc, closed[:, 1])])


def extract_pores(z, pixel, size_um, threshold, *, min_diameter_um, edge_margin_um,
                  min_gap_um, spacing_um):
    """Closed CCW pore polygons (um) of {z < threshold} after the cleaning rules."""
    import contourpy

    mask = ndimage.binary_fill_holes(z < threshold)
    labels, count = ndimage.label(mask)
    work = z.copy()
    work[mask] = np.minimum(work[mask], threshold - 1.0e-9)   # filled holes count as pore
    centers = (np.arange(z.shape[0]) + 0.5) * pixel
    generator = contourpy.contour_generator(centers, centers, work, line_type="Separate")
    polygons = []
    for line in generator.lines(threshold):
        if len(line) < 4 or not np.allclose(line[0], line[-1]):
            continue  # open lines only occur at the grid border; such pores are dropped
        poly = line[:-1]
        if polygon_area(poly) < 0.0:
            poly = poly[::-1]
        polygons.append(poly)
    # Nested iso-lines (a hole boundary inside a pore) are removed: keep outer loops.
    keep = []
    for i, poly in enumerate(polygons):
        inside_other = False
        for j, other in enumerate(polygons):
            if i != j and polygon_area(other) > polygon_area(poly) and _point_in_polygon(poly[0], other):
                inside_other = True
                break
        if not inside_other:
            keep.append(poly)
    polygons = keep
    # Size and edge rules.
    result = []
    for poly in polygons:
        diameter = 2.0 * math.sqrt(polygon_area(poly) / math.pi)
        if diameter < min_diameter_um:
            continue
        edge_distance = min(poly[:, 0].min(), poly[:, 1].min(),
                            size_um - poly[:, 0].max(), size_um - poly[:, 1].max())
        if edge_distance < edge_margin_um:
            continue
        result.append(resample_closed(poly, spacing_um))
    # Gap rule: remove the smaller pore of every pair closer than min_gap.
    while True:
        pair = _closest_pair(result)
        if pair is None or pair[2] >= min_gap_um:
            break
        i, j, _gap = pair
        drop = i if polygon_area(result[i]) < polygon_area(result[j]) else j
        result.pop(drop)
    return result


def _point_in_polygon(point, poly):
    """Even-odd ray casting test."""
    x, y = point
    inside = False
    xs, ys = poly[:, 0], poly[:, 1]
    j = len(poly) - 1
    for i in range(len(poly)):
        if (ys[i] > y) != (ys[j] > y):
            x_cross = xs[i] + (y - ys[i]) * (xs[j] - xs[i]) / (ys[j] - ys[i])
            if x < x_cross:
                inside = not inside
        j = i
    return inside


def _closest_pair(polygons):
    """(i, j, distance) of the two closest pores (vertex distance), or None.

    One k-d tree per pore over the vertices of all other pores: O(P N log N),
    fast for the tens of pores and ~1e4 vertices of a 10 um square.
    """
    if len(polygons) < 2:
        return None
    points = np.vstack(polygons)
    owner = np.concatenate([np.full(len(p), k) for k, p in enumerate(polygons)])
    best = (None, None, math.inf)
    for k, poly in enumerate(polygons):
        others = owner != k
        distances, indices = cKDTree(points[others]).query(poly, k=1)
        m = int(np.argmin(distances))
        if distances[m] < best[2]:
            best = (k, int(owner[others][indices[m]]), float(distances[m]))
    return best


def porosity_of(polygons, size_um):
    return sum(polygon_area(p) for p in polygons) / size_um ** 2


def calibrate(z, pixel, size_um, target, tolerance, **rules):
    """Bisection on the threshold so that the cleaned pores hit the target porosity."""
    low, high = float(np.quantile(z, 1.0e-4)), float(np.quantile(z, min(0.99, 4.0 * target)))
    best = None
    for _ in range(60):
        mid = 0.5 * (low + high)
        pores = extract_pores(z, pixel, size_um, mid, **rules)
        phi = porosity_of(pores, size_um)
        if best is None or abs(phi - target) < abs(best[2] - target):
            best = (mid, pores, phi)
        if abs(phi - target) <= tolerance:
            break
        if phi < target:
            low = mid
        else:
            high = mid
    return best


# ---------------------------------------------------------------------- mesh
def build_mesh(polygons_um, size_um, h_um, msh_path, prefix):
    """Mesh the square minus the pores; returns {curve tag: side or 'pore'}."""
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(prefix)
        occ = gmsh.model.occ
        size = size_um * UM_TO_MM
        h = h_um * UM_TO_MM
        rect = occ.addRectangle(0.0, 0.0, 0.0, size, size)
        holes = []
        for poly in polygons_um:
            tags = [occ.addPoint(x * UM_TO_MM, y * UM_TO_MM, 0.0) for x, y in poly]
            curve = occ.addSpline(tags + [tags[0]])        # closed periodic spline
            loop = occ.addCurveLoop([curve])
            holes.append((2, occ.addPlaneSurface([loop])))
        if holes:
            occ.cut([(2, rect)], holes)
        occ.synchronize()
        surfaces = gmsh.model.getEntities(2)
        if len(surfaces) != 1:
            raise RuntimeError("expected one solid surface, got %d" % len(surfaces))
        surface = surfaces[0][1]
        boundary = gmsh.model.getBoundary([(2, surface)], oriented=False)
        sides = {}
        # OpenCASCADE bounding boxes are enlarged by the shape tolerance, so
        # compare with 1e-3 of the square (10 nm); pores keep edge_margin away.
        tol = 1.0e-3 * size
        for _dim, tag in boundary:
            x0, y0, _z0, x1, y1, _z1 = gmsh.model.getBoundingBox(1, abs(tag))
            if abs(y0) < tol and abs(y1) < tol:
                sides[abs(tag)] = "bottom"
            elif abs(y0 - size) < tol and abs(y1 - size) < tol:
                sides[abs(tag)] = "top"
            elif abs(x0) < tol and abs(x1) < tol:
                sides[abs(tag)] = "left"
            elif abs(x0 - size) < tol and abs(x1 - size) < tol:
                sides[abs(tag)] = "right"
            else:
                sides[abs(tag)] = "pore"
        gmsh.model.addPhysicalGroup(2, [surface], tag=1)
        gmsh.model.setPhysicalName(2, 1, prefix + "_domain")
        for tag in sorted(sides):
            physical = gmsh.model.addPhysicalGroup(1, [tag], tag=1000 + tag)
            gmsh.model.setPhysicalName(1, physical, "%s_boundary_%d" % (prefix, tag))
        gmsh.option.setNumber("Mesh.MeshSizeMin", 0.5 * h)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 16)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.option.setNumber("Mesh.ElementOrder", 1)
        gmsh.model.mesh.generate(2)
        gmsh.model.mesh.optimize("Laplace2D")
        gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
        gmsh.option.setNumber("Mesh.Binary", 0)
        Path(msh_path).parent.mkdir(parents=True, exist_ok=True)
        gmsh.write(str(msh_path))
    finally:
        gmsh.finalize()
    return sides


def write_boundary_file(path, sides, name):
    """Porous-cooling boundary data: rollers bottom/top, top temperature, corner anchor."""
    bottom = sorted(t for t, s in sides.items() if s == "bottom")
    top = sorted(t for t, s in sides.items() if s == "top")
    text = (
        "# Generated by tools/microstructure/generate_porous.py for %s.\n"
        "# Same boundary conditions as data/boundaries/porous_cooling.toml.\n"
        "anchor_xy_mm = [0.0, 0.0]\n"
        "heat_source_column = \"\"\n\n"
        "[[dirichlet]]\nfield = \"v\"\nedges = %s\ncolumn = \"\"\n\n"
        "[[dirichlet]]\nfield = \"v\"\nedges = %s\ncolumn = \"\"\n\n"
        "[[dirichlet]]\nfield = \"T\"\nedges = %s\ncolumn = \"thermal_T_top_K\"\n"
    ) % (name, bottom, top, top)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")


def write_config(path, name, out_root=ROOT):
    """configs/porous_cooling.toml with the generated mesh and boundary file.

    Mesh and boundary paths are relative to out_root; when that is not the
    repository the schedule is referenced by its absolute repository path.
    """
    base = (ROOT / "configs" / "porous_cooling.toml").read_text(encoding="utf-8")
    if Path(out_root).resolve() != ROOT:
        match = re.search(r'(?m)^schedule_file = "(.*)"$', base)
        absolute = (ROOT / match.group(1)).as_posix()
        base = re.sub(r"(?m)^schedule_file = .*$", 'schedule_file = "%s"' % absolute, base)
    base = re.sub(r"(?m)^mesh_file = .*$", 'mesh_file = "data/mesh/%s.msh"' % name, base)
    base = re.sub(r"(?m)^boundary_file = .*$", 'boundary_file = "data/boundaries/%s.toml"' % name, base)
    header = "# Generated microstructure %s (tools/microstructure/generate_porous.py).\n" % name
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(header + base, encoding="utf-8")


# ----------------------------------------------------------------- statistics
def mesh_statistics(msh_path, size_um):
    """Porosity from the meshed area, element sizes, orientation check."""
    sys.path.insert(0, str(ROOT / "src"))
    import torch
    from tmcore.mesh.gmsh_io import load_mesh_tensors

    inp, conn, area = load_mesh_tensors(str(msh_path), torch.device("cpu"))
    xy = inp.double().numpy() / UM_TO_MM
    c = conn.numpy()
    a = area.double().numpy() / UM_TO_MM ** 2
    edges = np.concatenate([np.linalg.norm(xy[c[:, i]] - xy[c[:, (i + 1) % 3]], axis=1) for i in range(3)])
    return {
        "vertices": int(len(xy)), "elements": int(len(c)),
        "min_signed_area_um2": float(a.min()),
        "porosity_meshed": 1.0 - float(a.sum()) / size_um ** 2,
        "edge_um_p5_median_p95_max": [float(v) for v in np.percentile(edges, [5, 50, 95, 100])],
    }


def pore_statistics(polygons, size_um):
    diameters = sorted(2.0 * math.sqrt(polygon_area(p) / math.pi) for p in polygons)
    pair = _closest_pair(polygons)
    edge = min((min(p[:, 0].min(), p[:, 1].min(), size_um - p[:, 0].max(), size_um - p[:, 1].max())
                for p in polygons), default=float("nan"))
    return {
        "pores": len(polygons),
        "equivalent_diameter_um_min_median_max": (
            [diameters[0], float(np.median(diameters)), diameters[-1]] if diameters else []),
        "min_ligament_um": pair[2] if pair else float("nan"),
        "min_edge_distance_um": edge,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True, help="case name (file stem)")
    ap.add_argument("--porosity", type=float, required=True)
    ap.add_argument("--corr-length-um", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--size-um", type=float, default=10.0)
    ap.add_argument("--pixels", type=int, default=500)
    ap.add_argument("--h-um", type=float, default=0.07,
                    help="maximum element size (l0/2 = 0.075 um); the formal porous mesh has median 0.05")
    ap.add_argument("--min-diameter-um", type=float, default=0.2)
    ap.add_argument("--edge-margin-um", type=float, default=0.15)
    ap.add_argument("--min-gap-um", type=float, default=0.1)
    ap.add_argument("--tolerance", type=float, default=0.001, help="absolute porosity tolerance")
    ap.add_argument("--out-root", type=Path, default=ROOT)
    args = ap.parse_args()
    root = Path(args.out_root)
    parameters = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    # the output folder relative to the repository (no machine-specific path in the record)
    parameters["out_root"] = os.path.relpath(Path(args.out_root).resolve(), ROOT).replace("\\", "/")
    summary = generate_case(
        parameters, root / "data" / "mesh" / (args.name + ".msh"),
        root / "data" / "boundaries" / (args.name + ".toml"),
        root / "data" / "mesh" / (args.name + ".json"))
    if summary is None:
        raise SystemExit("porosity %.4f not reached; change the seed or l_c" % args.porosity)
    write_config(root / "configs" / (args.name + ".toml"), args.name, root)
    print(json.dumps({k: v for k, v in summary.items() if k != "pore_polygons_um"}, indent=1))


def generate_case(parameters, msh_path, boundary_path, json_path):
    """Field, pores, mesh, boundary file and statistics of one microstructure.

    ``parameters`` holds the command-line values (name, porosity,
    corr_length_um, seed, size_um, pixels, h_um, min_diameter_um,
    edge_margin_um, min_gap_um, tolerance; further keys are recorded only).
    Returns the summary written to ``json_path``, or None (nothing written)
    when the porosity cannot be calibrated within the tolerance.
    """
    p = parameters
    z, pixel = gaussian_random_field(p["pixels"], p["size_um"], p["corr_length_um"], p["seed"])
    rules = dict(min_diameter_um=p["min_diameter_um"], edge_margin_um=p["edge_margin_um"],
                 min_gap_um=p["min_gap_um"], spacing_um=0.5 * p["h_um"])
    threshold, pores, phi = calibrate(z, pixel, p["size_um"], p["porosity"], p["tolerance"], **rules)
    if abs(phi - p["porosity"]) > p["tolerance"]:
        return None
    sides = build_mesh(pores, p["size_um"], p["h_um"], msh_path, p["name"])
    write_boundary_file(boundary_path, sides, p["name"])
    summary = {"name": p["name"], "parameters": dict(p),
               "threshold": threshold, "porosity_polygons": phi,
               "pore_statistics": pore_statistics(pores, p["size_um"]),
               "mesh_statistics": mesh_statistics(msh_path, p["size_um"]),
               "boundary_curves": {s: sorted(t for t, v in sides.items() if v == s)
                                   for s in ("bottom", "top", "left", "right")},
               "pore_polygons_um": [poly.round(6).tolist() for poly in pores]}
    Path(json_path).parent.mkdir(parents=True, exist_ok=True)
    Path(json_path).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


if __name__ == "__main__":
    main()

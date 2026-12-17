"""Per-case result figures of the manuscript, drawn on the data side from the
stored calculation records (no simulation is run except the Newton recompute
of the FE displacement from the stored FE phase field and temperature).

Conventions after the result figures of Duan et al. (2026, EFM 347, 112668):
every map has its own colour bar; curves and field maps are separate figures;
the curve plots show global responses only (energies, force-displacement).
So each case has its own figures, chosen for what it must show; only the
drawing conventions are shared (line styles, colour bars, the field-grid rows
FE reference / deep Ritz / deep Ritz minus FE, every map with its own colour
bar; the FE and deep Ritz maps of a column share their range, every signed
difference map has its own symmetric range).

  tension  successive crack jumps: case_tension_curves = (a) force-displacement
           curve with the jump cascade enlarged, (b) energies over the cascade
           with the four jump steps numbered; case_tension_phase = phase field
           before the first jump and after the run-through jump
  shear    curved crack path: case_shear_curves = (a) force-displacement curve,
           (b) crack paths (alpha = 0.5 contours) at the stages I-III;
           case_shear_phase = phase field at I-III; case_shear_fields
           (supplement) = displacement and von Mises stress at III
  shock    transient temperature driving the crack: case_shock_curves = (a)
           temperature along x = 8 um at three times, (b) energies against
           time; case_shock_fields = temperature at the three times and the
           phase field at the last one
  lpanel   nucleation without a pre-crack: case_lpanel_curves = force against
           the prescribed displacement with the nucleation enlarged;
           case_lpanel_phase = phase field near the re-entrant corner before
           and after nucleation and at the end of loading
  copper   sintered copper, 5 % porosity: case_copper_curves = energies of the
           FE reference and of the three network initializations against the
           temperature drop, (b) the main-crack jump enlarged;
           case_copper_fields = phase field and von Mises stress before the
           main crack forms and the phase field after it

Not taken from Duan et al.: the rainbow colour map (jet; its yellow and cyan
bands draw contours that are not in the data, and its two dark ends look alike
in grey-scale print and to colour-blind readers), FE maps exported from another
program, absolute errors.

Energies (both solutions, the same discrete functional as the solver):
  elastic  tmcore.physics.elastic.mechanics_elastic_energy at the committed
           state (tools/mechanics_check.elastic_energy); for a deep Ritz run it
           equals the logged mechanics_elastic_energy of the last alternation
           to 1e-5 (checked on the shear run);
  fracture AT2, P2 phase field at the solver's quadrature points:
           sum_e A_e sum_q w_q (w1 / 2) (alpha_q^2 + l0^2 |grad alpha_q|^2),
           w1 = G_c / l0 (tmcore.physics.phase without drive and viscous terms);
  total    elastic + fracture.
The FE displacement of every step is recomputed by Newton, warm-started from
the previous step, from the stored FE phase field and temperature at the FE
step end; its reactions are checked against the recorded ones.  Energies are
cached in the folder cache/ of the data record (fe_<tag> / nn_<tag>; delete
both files of a cache to recompute).

Same step end: the adaptive step grids of the two solvers differ slightly
(tension 24.3 us, thermal shock 0.030 ns, L-panel 0.32 ms, copper up to
0.13 ms before the jump); a map pair takes the deep Ritz step end and the
nearest FE step end, whose distance must stay below the case tolerance; both
times are in the record of every figure.

    python tools/paper_case_figures.py [figure name ...]   (default: all; CPU only)
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from matplotlib import colormaps  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.tri import LinearTriInterpolator, Triangulation  # noqa: E402

from tools import paper_result_figures as prf  # noqa: E402
from tools.fe_compare_figure import boundary_segments  # noqa: E402
from tools.paper_result_figures import (FE, INK, LIGHT, MUTED,  # noqa: E402
                                        Network, axes_mm, new_figure, panel_label, save, tr, um)
from tools import paper_data  # noqa: E402

FE_DIR, NETWORK, CACHE = paper_data.FE, paper_data.NETWORK, paper_data.CACHE
CONFIGS = ROOT / "configs" / "network"     # configurations of the network runs
# optional panel-alignment check: folder holding audit_panel_alignment.py
QA_SCRIPTS = Path(os.environ["TM_FIGURE_QA"]) if os.environ.get("TM_FIGURE_QA") else None
TIMES = "Times New Roman"
# colour bar of every map (mm): gap map-bar, bar width, room of the tick labels, gap to the next map
CB_GAP, CB_W, CB_ROOM, COL_GAP = 1.2, 1.8, 6.8, 3.0
# left margin of the field grids (room of the rotated row labels)
GRID_LEFT = 8.0
UJ_PER_M = 1e9          # tmcore energy per unit thickness: kN mm / mm = kN = 1e3 J/m; shown in uJ/m
# Colours of the curves.  Every (solver, quantity) pair has its own colour: the
# network curve a dark hue, solid; the FE curve a light contrasting hue, dashed
# and drawn on top with the same width, so that where the two coincide the
# network colour shows in the gaps of the dashes.  No markers.  The energy
# colours differ by at least 15.9 OKLab x 100 in pairs under normal, protan,
# deutan and tritan vision (Machado et al. 2009 simulation).
FE_COLOUR = "#A6A6A6"                     # FE partner of a single network quantity
ENERGIES = (("elastic", "#0072B2", "#A6A6A6", "el"),
            ("fracture", "#D55E00", "#56B4E9", "frac"),
            ("total", "#6A3D9A", "#E69F00", "tot"))
NN_FORCE = "#0072B2"
FE_DASH = (0, (2.6, 1.6))
# FE dashed and network solid; where the two solutions coincide the network
# line shows in the gaps of the FE dashes.
NN_LINE = dict(lw=1.5, solid_capstyle="butt")
FE_LINE = dict(lw=1.5, ls=FE_DASH, dash_capstyle="butt")
# three ordered times of the thermal shock, deep Ritz profiles (Okabe-Ito
# orange, sky blue, bluish green; pairwise >= 11.2 under all three simulated
# deficiencies; not the energy colours red, blue, purple of the panel beside)
STAGE_COLOURS = ("#1B9E77", "#D95F02", "#7570B3")          # network, dark
STAGE_FE_COLOURS = ("#B2DF8A", "#FDBF6F", "#CAB2D6")       # FE partners, light


# ------------------------------------------------------------------ helpers ----

def nice_floor(x):
    """Largest value of the form 1, 2 or 5 x 10^k that does not exceed x (x > 0)."""
    k = np.floor(np.log10(x))
    for m in (5.0, 2.0, 1.0):
        if m * 10.0 ** k <= x:
            return float(m * 10.0 ** k)
    return float(10.0 ** (k - 1) * 5.0)


def difference_ticks(lim):
    """Five ticks -t, -t/2, 0, t/2, t of the symmetric range +-lim and the power
    of ten written above the bar (only for t < 0.01).  t is lim rounded to two
    significant figures, as the numbers quoted in the text; the caller extends
    the colour range to max(lim, t), so that the end tick is the bar end."""
    k = int(np.floor(np.log10(lim)))
    t = float(np.round(lim / 10.0 ** (k - 1)) * 10.0 ** (k - 1))
    return [-t, -0.5 * t, 0.0, 0.5 * t, t], (int(np.floor(np.log10(t))) if t < 0.01 else 0)


def range_ticks(lo, hi):
    """Up to five ticks on round values inside [lo, hi] (+ 0.0 turns -0.0 into 0.0)."""
    step = nice_floor((hi - lo) / 4.0)
    first = np.ceil(lo / step - 1e-9) * step + 0.0
    ticks = [float(v) + 0.0 for v in np.arange(first, hi + 1e-9 * max(abs(hi), 1.0), step)]
    return ticks[:5] if len(ticks) >= 2 else [lo, hi]


def fe_index(fe, t, tol):
    """FE step whose end is nearest to t; its distance must stay below tol."""
    j = int(np.argmin(np.abs(fe.t - t)))
    if abs(fe.t[j] - t) > tol:
        raise ValueError("%s has no step end within %g s of t = %r" % (fe.dir, tol, t))
    return j


def step_index(net, t, tol):
    """Index (into net.steps) of the deep Ritz step end nearest to t."""
    k = int(np.argmin(np.abs(net.t - t)))
    if abs(net.t[k] - t) > tol:
        raise ValueError("%s has no step end within %g s of t = %r" % (net.dir, tol, t))
    return k


def reaction_series(rows, column):
    return np.array([float(r[column]) for r in rows]) * 1e6        # kN/mm -> N/m


def boxed(ax, minor=True):
    """Closed frame with inward major (and minor) ticks on all four sides."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)
    if minor:
        ax.minorticks_on()
    ax.tick_params(which="both", direction="in", top=True, right=True, pad=2.0)
    ax.tick_params(which="major", length=2.5, width=0.5)
    ax.tick_params(which="minor", length=1.4, width=0.4)


def mark_stages(ax, xs, names, y=1.035, colours=None):
    """Stage marks above an axes: a small triangle at the load of each stage
    and its name (names may be empty; colours link the marks to coloured curves)."""
    trans = ax.get_xaxis_transform()
    for i, (x, name) in enumerate(zip(xs, names)):
        colour = colours[i] if colours else INK
        ax.plot([x], [y], marker="v", ms=3.4, color=colour, transform=trans, clip_on=False, zorder=4)
        if name:
            ax.text(x, y + 0.04, name, transform=trans, ha="center", va="bottom", fontsize=6.5,
                    fontfamily=TIMES)


def inner_label(ax, letter, color, box=False):
    """Panel letter in the upper-left corner of a field map; with box=True ink
    on a white box (maps whose corners hold pores)."""
    extra = {"bbox": dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=1.0)} if box else {}
    ax.text(0.035, 0.965, "(%s)" % letter, transform=ax.transAxes, ha="left", va="top", fontsize=8,
            color=INK if box else color, fontfamily=TIMES, zorder=6, **extra)


def own_colorbar(fig, image, x_map, y_map, size, ticks, unit="", exponent=0, labels=None):
    """Colour bar of one field map, right of the map.  Tick labels are plain
    numbers (true minus sign); the power of ten common to them and the unit
    stand above the bar at 7.2 pt, so that a superscript keeps 5 pt."""
    height = size - 9.0
    cax = axes_mm(fig, x_map + size + CB_GAP, y_map + 3.0, CB_W, height)
    bar = fig.colorbar(image, cax=cax, orientation="vertical", ticks=ticks)
    bar.outline.set_linewidth(0.5)
    bar.ax.tick_params(labelsize=6.5, length=1.8, width=0.5, pad=1)
    def tick_text(i, t):
        # every tick carries its number
        s = "%g" % round(t / 10.0 ** exponent, 6)
        return s.replace("-", "−")
    bar.ax.set_yticklabels(labels or [tick_text(i, t) for i, t in enumerate(ticks)])
    text = " ".join(part for part in ((r"$\times10^{%d}$" % exponent) if exponent else "", unit) if part)
    if text:
        # 2.2 mm above the bar: the top tick sits at the bar end (difference_ticks)
        # and its label would otherwise reach the power of ten
        bar.ax.text(0.0, 1.0 + 2.2 / height, text, transform=bar.ax.transAxes, ha="left", va="bottom",
                    fontsize=7.2, fontfamily=TIMES)
    return bar


def row_label(fig, x_mm, y_mm, text):
    w, h = prf.layout_mm(fig)          # layout millimetres (prf.PRINT_SCALE)
    fig.text(x_mm / w, y_mm / h, text, rotation=90, ha="center", va="center", fontsize=7.5)


def header(fig, x_mm, y_mm, text, times=True):
    """Text centred above a field map; Times New Roman unless it holds Chinese characters."""
    w, h = prf.layout_mm(fig)          # layout millimetres (prf.PRINT_SCALE)
    fig.text(x_mm / w, y_mm / h, text, ha="center", va="bottom", fontsize=7.5,
             **({"fontfamily": TIMES} if times else {}))


def clip_segment(p, q, window):
    """Liang-Barsky: the part of the segment pq inside the window, or None."""
    x0, x1, y0, y1 = window
    dx, dy = q[0] - p[0], q[1] - p[1]
    t0, t1 = 0.0, 1.0
    for pk, qk in ((-dx, p[0] - x0), (dx, x1 - p[0]), (-dy, p[1] - y0), (dy, y1 - p[1])):
        if pk == 0.0:
            if qk < 0.0:
                return None
            continue
        r = qk / pk
        if pk < 0.0:
            t0 = max(t0, r)
        else:
            t1 = min(t1, r)
    if t0 > t1:
        return None
    return [(p[0] + t0 * dx, p[1] + t0 * dy), (p[0] + t1 * dx, p[1] + t1 * dy)]


def outline_in_window(xy, tri, window):
    """Geometric outline cut exactly to the window.  The axes would clip the
    rest for display, but the PDF would keep the whole outline as paths across
    the figure (and the collision audit, which ignores clip paths, reads them
    as crossing the labels)."""
    out = []
    for p, q in np.asarray(boundary_segments(xy, tri)):
        piece = clip_segment(p, q, window)
        if piece is not None:
            out.append(piece)
    return np.asarray(out).reshape(-1, 2, 2)


def draw_map(ax, xy, tri, values, cmap, lo, hi, window):
    """Vertex field with Gouraud shading (as paper_result_figures.draw_field),
    the geometric outline cut to the window, no axes."""
    # linear interpolation onto a pixel grid instead of Gouraud
    # tripcolor; Agg drew each triangle with antialiased edges, and a run of
    # nearly collinear mesh edges left a seam line across every map
    x0, x1, y0, y1 = window
    nx = 900
    ny = max(2, int(round(nx * (y1 - y0) / (x1 - x0))))
    gx, gy = np.meshgrid(np.linspace(x0, x1, nx), np.linspace(y0, y1, ny))
    z = LinearTriInterpolator(Triangulation(xy[:, 0], xy[:, 1], tri), np.asarray(values, float))(gx, gy)
    # opaque raster (pixels outside the mesh white, not transparent): a soft mask
    # made some PDF viewers draw the maps in tiles with white seams
    image = ax.imshow(np.ma.masked_invalid(z), origin="lower", extent=(x0, x1, y0, y1),
                      cmap=colormaps[cmap].with_extremes(bad="white"),
                      vmin=lo, vmax=hi, interpolation="nearest", rasterized=True)
    ax.add_collection(LineCollection(outline_in_window(xy, tri, window), colors=INK, linewidths=0.45))
    ax.set_xlim(window[0], window[1])
    ax.set_ylim(window[2], window[3])
    ax.set_aspect("equal")
    ax.set_axis_off()
    return image


def window_scale_bar(ax, length_um, window, color):
    """Scale bar in the lower-left corner of a (zoomed) map."""
    x0, x1, y0, y1 = window
    xs, ys = x0 + 0.06 * (x1 - x0), y0 + 0.06 * (y1 - y0)
    ax.plot([xs, xs + length_um], [ys, ys], color=color, lw=1.6, solid_capstyle="butt", zorder=5)
    ax.text(xs + 0.5 * length_um, ys + 0.025 * (y1 - y0), "%g µm" % length_um, color=color,
            ha="center", va="bottom", fontsize=6.5, fontfamily=TIMES, zorder=5)


def alignment_audit(fig, name, axes, ids, rows, cols):
    """Optional panel-alignment audit (TM_FIGURE_QA) on the final layout; the
    report goes next to the previews.  Raises when the layout is misaligned."""
    if QA_SCRIPTS is None or not (QA_SCRIPTS / "audit_panel_alignment.py").exists() or len(axes) < 2:
        return None
    if str(QA_SCRIPTS) not in sys.path:
        sys.path.append(str(QA_SCRIPTS))
    from audit_panel_alignment import require_matplotlib_panel_alignment
    out = prf.OUT_PREVIEW / ("fig_%s%s.alignment.json" % (name, "" if prf.LANG == "en" else "_zh"))
    prf.OUT_PREVIEW.mkdir(parents=True, exist_ok=True)
    report = require_matplotlib_panel_alignment(fig, axes=axes, panel_ids=ids, row_groups=rows,
                                                column_groups=cols, json_out=out)
    return report.get("verdict")


def label_colour(values, xy, cmap, lo, hi, point):
    """White or ink for text drawn on a map at ``point`` (um), by the lightness
    of the colour under it."""
    v = values[int(np.argmin(np.sum((xy - np.asarray(point)) ** 2, axis=1)))]
    r, g, b, _a = colormaps[cmap]((v - lo) / max(hi - lo, 1e-300))
    return INK if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.55 else "white"


def field_grid(fig, xy, tri, columns, left, bottom, size, gy, letters, window=None, bar_um=2.0,
               porous=False):
    """Rows FE reference / deep Ritz / deep Ritz - FE, one column per entry of
    ``columns`` (dicts: fe, nn, cmap, lo, hi, ticks, unit, header, header_times,
    overlay(ax, row) optional); every map with its own colour bar.  ``window``
    (x0, x1, y0, y1) in um zooms all maps (square).  The difference range is
    the largest absolute difference inside the shown window (nothing clipped).
    ``porous``: maps whose corners hold pores get boxed letters and the scale
    bar below the lowest left map (needs 5 mm more bottom margin).
    A column may carry its own mesh ("xy", "tri"; e.g. different specimens);
    xy, tri are the default.
    Returns the axes (row-major), their ids and per-column numbers."""
    pitch = size + CB_GAP + CB_W + CB_ROOM + COL_GAP
    top = bottom + 3 * size + 2 * gy
    shared_mesh, shared_window = (xy, tri), window
    n = len(columns)
    axes, ids, info = [], [], []
    for c, col in enumerate(columns):
        xy, tri = col.get("xy", shared_mesh[0]), col.get("tri", shared_mesh[1])
        window = shared_window or (xy[:, 0].min(), xy[:, 0].max(), xy[:, 1].min(), xy[:, 1].max())
        x0, x1, y0, y1 = window
        inside = (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)
        x = left + c * pitch
        diff = col["nn"] - col["fe"]
        lim = float(np.max(np.abs(diff[inside])))
        lim = max(lim, difference_ticks(lim)[0][-1])       # bar end = rounded end tick (4.2 #4)
        rows = ((col["fe"], col["cmap"], col["lo"], col["hi"]), (col["nn"], col["cmap"], col["lo"], col["hi"]),
                (diff, "RdBu_r", -lim, lim))
        for r, (values, cmap, lo, hi) in enumerate(rows):
            y = bottom + (2 - r) * (size + gy)
            ax = axes_mm(fig, x, y, size, size)
            image = draw_map(ax, xy, tri, values, cmap, lo, hi, window)
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            if col.get("overlay") is not None and r < 2:
                col["overlay"](ax, r)
            letter = letters[r * n + c]
            if porous:
                # above the map's upper-left corner: inside the map the letter
                # box covered pores; callers give 5 mm row gaps
                fw, fh = prf.layout_mm(fig)
                fig.text(x / fw, (y + size + 0.6) / fh, "(%s)" % letter, ha="left", va="bottom", fontsize=8,
                         color=INK, fontfamily=TIMES)
            else:
                inner_label(ax, letter, label_colour(values, xy, cmap, lo, hi,
                                                     (x0 + 0.08 * (x1 - x0), y1 - 0.08 * (y1 - y0))))
            axes.append(ax)
            ids.append(letter)
            if r < 2:
                own_colorbar(fig, image, x, y, size, col["ticks"], unit=col.get("unit", ""),
                             labels=col.get("tick_labels"))
            else:
                ticks, exponent = difference_ticks(lim)
                # the difference of the phase field has no unit (no alpha above its bar)
                diff_unit = "" if col.get("unit") == r"$\alpha$" else col.get("unit", "")
                own_colorbar(fig, image, x, y, size, ticks, unit=diff_unit, exponent=exponent)
            if r == 0 and c == 0 and not porous:
                bar_colour = label_colour(values, xy, cmap, lo, hi, (x0 + 0.12 * (x1 - x0), y0 + 0.07 * (y1 - y0)))
                window_scale_bar(ax, bar_um, window, bar_colour)
            if r == 2 and c == 0 and porous:
                # below the lowest left map, in ink (inside the maps it would cross pores)
                yb = y0 - 0.055 * (y1 - y0)
                ax.plot([x0, x0 + bar_um], [yb, yb], color=INK, lw=1.6, solid_capstyle="butt", clip_on=False)
                ax.text(x0 + bar_um + 0.03 * (x1 - x0), yb, "%g µm" % bar_um, color=INK, ha="left",
                        va="center", fontsize=6.5, fontfamily=TIMES, clip_on=False)
        # porous grids: the header above the panel letters of the top row
        header(fig, x + size / 2, top + (4.4 if porous else 1.6), col["header"],
               times=col.get("header_times", True))
        # area-weighted mean absolute difference over the whole mesh (e_phi of
        # Duan et al. 2026, eq. 43, for the phase field), element mean of the vertex values
        p0, p1, p2 = xy[tri[:, 0]], xy[tri[:, 1]], xy[tri[:, 2]]
        area = 0.5 * np.abs((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1]))
        info.append({"header": col["header"], "max_abs_difference_in_window": lim,
                     "max_abs_difference_whole_mesh": float(np.max(np.abs(diff))),
                     "mean_abs_difference_area_weighted": float((np.abs(diff)[tri].mean(1) * area).sum() / area.sum())})
    row_label(fig, left - 4.0, bottom + 2.5 * size + 2 * gy, tr("FE reference", "有限元参考解"))
    row_label(fig, left - 4.0, bottom + 1.5 * size + gy, tr("Deep Ritz", "深度 $\\mathrm{Ritz}$ 解"))
    row_label(fig, left - 4.0, bottom + 0.5 * size, tr("Deep Ritz − FE", "深度 $\\mathrm{Ritz}$ 解 $-$ 有限元参考解"))
    # axes and ids in row-major order (letters run along the rows), so that
    # ids[r*n:(r+1)*n] is row r and ids[c::n] is column c
    order = sorted(range(len(ids)), key=lambda i: letters.index(ids[i]))
    return [axes[i] for i in order], [ids[i] for i in order], info


def grid_size(n, size, left, gy=3.5, top_extra=0.0):
    """Figure width and height (mm) of a three-row field grid with n columns
    (row gap gy; top_extra: more room above the top row, e.g. for the panel
    letters of porous grids, which stand above their maps)."""
    pitch = size + CB_GAP + CB_W + CB_ROOM + COL_GAP
    return left + n * pitch - COL_GAP + 2.0, 5.0 + 3 * size + 2 * gy + 9.0 + top_extra


def fit_size(n, left=None, frame=190.0):
    """Map size (mm) at which an n-column grid fills the layout frame."""
    left = GRID_LEFT if left is None else left
    return round((frame - left - 2.0 + COL_GAP) / n - (CB_GAP + CB_W + CB_ROOM + COL_GAP), 1)


def alpha_column(a_fe, a_nn, head):
    return {"fe": a_fe, "nn": a_nn, "cmap": "viridis", "lo": 0.0, "hi": 1.0, "ticks": [0, 0.25, 0.5, 0.75, 1],
            "unit": r"$\alpha$", "header": head}


def crack_contour(xy, tri, alpha, colour="white", lw=0.6, ls="solid"):
    """overlay(ax, row) drawing the alpha = 0.5 contour of the FE (row 0) or deep Ritz (row 1) field."""
    tri_obj = Triangulation(xy[:, 0], xy[:, 1], tri)

    def overlay(ax, row):
        values = alpha[row]
        if values.max() >= 0.5:
            ax.tricontour(tri_obj, values, levels=[0.5], colors=colour, linewidths=lw, linestyles=ls)
    return overlay


# ---------------------------------------------------------------- energies ----

def fracture_energy(mech, alpha_p2):
    """AT2 fracture energy of tmcore (kN mm / mm): P2 phase field (clamped to
    [0, 1], as the solver projects it) at the solver's quadrature points."""
    import torch
    ctx = mech.ctx
    q = ctx.qdata64
    local = torch.as_tensor(np.clip(alpha_p2, 0.0, 1.0), dtype=torch.float64).reshape(-1)[q.connectivity]
    alpha_q = torch.einsum("ei,qi->eq", local, q.quadrature_shapes)
    grad_q = torch.einsum("ei,eqik->eqk", local, q.quadrature_shape_gradients)
    m = ctx.matprop
    density = m.w1 / 2.0 * (alpha_q ** 2 + m.l0 ** 2 * torch.sum(grad_q ** 2, dim=2))
    return float(torch.sum(ctx.area64[:, None] * q.quadrature_weights[None, :] * density))


def _cache(tag):
    return CACHE / ("%s_energies.npz" % tag), CACHE / ("%s_energies.json" % tag)


def _load_cache(tag):
    path, path_checks = _cache(tag)
    if path.exists() and path_checks.exists():               # valid only with both files
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}, json.loads(path_checks.read_text(encoding="utf-8"))
    return None


def _store_cache(tag, data, checks):
    path, path_checks = _cache(tag)
    CACHE.mkdir(parents=True, exist_ok=True)
    path_checks.write_text(json.dumps(checks, indent=1, default=float), encoding="utf-8")
    np.savez(path, **data)


def fe_energies(tag, fe, config, t_last):
    """Elastic and fracture energy (uJ/m) of every FE step up to t_last; cached."""
    cached = _load_cache("fe_" + tag)
    if cached:
        return cached
    from tools.case_field_maps import CaseMechanics
    from tools.mechanics_check import elastic_energy
    mech = CaseMechanics(config)
    t_out, el, fr, worst, newton_max = [], [], [], 0.0, 0
    guess = np.zeros((len(fe.xy), 2))
    for j in np.flatnonzero(fe.t <= t_last):
        alpha, temperature = fe.alpha_p2[:, j].astype(np.float64), fe.temperature[:, j].astype(np.float64)
        model, u, iterations, _residual = mech.solve(alpha, temperature, float(fe.t[j]), guess)
        guess = u.numpy()
        for key, value in mech.reactions_of(model, u).items():
            recorded = float(fe.rows[j][key])
            if abs(recorded) > 1e-12:
                worst = max(worst, abs(value - recorded) / abs(recorded))
        newton_max = max(newton_max, int(iterations))
        t_out.append(float(fe.t[j]))
        el.append(elastic_energy(mech, guess, alpha, temperature) * UJ_PER_M)
        fr.append(fracture_energy(mech, alpha) * UJ_PER_M)
    gc = float(mech.ctx.matprop.w1) * float(mech.ctx.matprop.l0)          # kN/mm
    data = {"t": np.array(t_out), "elastic": np.array(el), "fracture": np.array(fr)}
    checks = {"reaction_recompute_max_rel_diff": worst, "newton_iterations_max": newton_max,
              "fracture_energy_last_step_P2_uJ_per_m": fr[-1],
              "Gc_times_Gamma_P1_last_step_uJ_per_m": gc * fe.gamma[len(t_out) - 1] * 1e-3 * UJ_PER_M,
              "steps": len(t_out), "config": Path(config).name, "fe_dir": Path(fe.dir).name}
    _store_cache("fe_" + tag, data, checks)
    return data, checks


def nn_energies(tag, net, config):
    """Elastic and fracture energy (uJ/m) of every deep Ritz step with a full field file; cached."""
    cached = _load_cache("nn_" + tag)
    if cached:
        return cached
    from tools.case_field_maps import CaseMechanics
    from tools.mechanics_check import elastic_energy
    mech = CaseMechanics(config)
    t_out, el, fr = [], [], []
    for s, t in zip(net.steps, net.t):
        path = net.dir / "fields" / ("step_%04d.npz" % s)
        if not path.exists():
            continue
        with np.load(path, allow_pickle=False) as z:
            u = np.stack([z["u"], z["v"]], axis=1).astype(np.float64)
            alpha, temperature = z["alpha_p2"].astype(np.float64), z["temperature_K"].astype(np.float64)
        t_out.append(float(t))
        el.append(elastic_energy(mech, u, alpha, temperature) * UJ_PER_M)
        fr.append(fracture_energy(mech, alpha) * UJ_PER_M)
    data = {"t": np.array(t_out), "elastic": np.array(el), "fracture": np.array(fr)}
    checks = {"steps": len(t_out), "config": Path(config).name, "run_dir": Path(net.dir).name}
    _store_cache("nn_" + tag, data, checks)
    return data, checks


def energy_value(data, key):
    return data["elastic"] + data["fracture"] if key == "total" else data[key]


def clip_curve(x, y, window=None):
    """The polyline (x, y), x increasing, cut to window = (lo, hi) with linearly
    interpolated end points, and the mask of the points that are data (not
    interpolated).  Curves of an enlarged window are drawn this way rather
    than clipped by the axes: an axes clip leaves the full path in the PDF,
    which then runs across the whole figure for any reader that ignores clip
    paths (the collision audit does)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if window is None:
        return x, y, np.ones(len(x), dtype=bool)
    lo, hi = window
    keep = (x >= lo) & (x <= hi)
    xs, ys, real = list(x[keep]), list(y[keep]), [True] * int(keep.sum())
    if x[0] < lo < x[-1]:
        xs.insert(0, lo)
        ys.insert(0, float(np.interp(lo, x, y)))
        real.insert(0, False)
    if x[0] < hi < x[-1]:
        xs.append(hi)
        ys.append(float(np.interp(hi, x, y)))
        real.append(False)
    return np.array(xs), np.array(ys), np.array(real, dtype=bool)


LEGEND_SIZE = 7.5       # legends with subscripts: 0.7 x 7.5 = 5.25 pt >= 5 pt
# markers of the two solutions: FE open
# squares (black), network open circles, both in the colour of their curve
FE_MARK = dict(marker="s", ms=3.0, mfc="white", mew=0.8, ls="none")
NN_MARK = dict(marker="o", ms=3.4, mfc="white", mew=0.8, ls="none")
MARK_SPACING_MM = 7.0


def solver_curve(ax, x, y, colour, solver, window=None, scale=1.0, zorder=None):
    """One solution curve: the network coloured and wider underneath, the FE
    black, thin and dashed on top (callers pass FE_COLOUR for "fe"); tagged
    for place_markers (markers on data points only)."""
    xs, ys, real = clip_curve(x, y, window)
    style = NN_LINE if solver == "nn" else FE_LINE
    width = style["lw"] * max(scale, 0.7)
    line = ax.plot(xs, ys, color=colour, zorder=zorder or (2 if solver == "nn" else 3),
                   **dict(style, lw=width))[0]
    line.solver_tag = (solver, real, scale)
    return line


def place_markers(ax, spacing=MARK_SPACING_MM):
    """Markers along every tagged curve at data points, about ``spacing`` mm of
    curve length apart on the page (at least 0.9 spacing, and at least 1.5
    times the median distance of the data points, so that on a sparse step
    grid each solution takes at most every other point).  The FE curves are
    marked first, from a quarter spacing on; the network curves then from three
    quarters on, skipping every data point within 0.35 spacing of a marker
    already placed in the axes.  Both solutions mostly share their step points,
    and choosing the nearest point to each target put a network circle under an
    FE square at most points (fig_case_tension_curves); on the enlarged
    windows the FE squares took every step point (fig_case_lpanel_curves b).
    With these rules coinciding curves show alternating squares and circles.
    Call after the axis limits are final.

    Disabled: the curves are told apart by colour and line style (no markers)."""
    return
    fig = ax.figure
    to_mm = 25.4 / fig.dpi
    (x0, x1), (y0, y1) = sorted(ax.get_xlim()), sorted(ax.get_ylim())
    tagged = [line for line in ax.lines if getattr(line, "solver_tag", None) is not None]
    tagged.sort(key=lambda line: line.solver_tag[0] != "fe")        # FE first; stable otherwise
    placed = np.empty((0, 2))                                       # page positions (mm) of the markers
    for line in tagged:
        solver, real, scale = line.solver_tag
        x, y = np.asarray(line.get_xdata(), float), np.asarray(line.get_ydata(), float)
        finite = np.isfinite(x) & np.isfinite(y)     # profiles sampled outside the mesh give NaN
        x, y, real = x[finite], y[finite], np.asarray(real)[finite]
        if len(x) < 2:
            continue
        pts = ax.transData.transform(np.column_stack([x, y])) * to_mm
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
        candidates = np.flatnonzero(real & (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1))
        start = (0.25 if solver == "fe" else 0.75) * spacing
        separation = 0.9 * spacing
        if candidates.size > 2:
            separation = max(separation, 1.5 * float(np.median(np.diff(s[candidates]))))
        chosen, last = [], -np.inf
        for i in candidates:
            if s[i] < start or s[i] - last < separation:
                continue
            if placed.size and np.min(np.hypot(*(placed - pts[i]).T)) < 0.35 * spacing:
                continue
            chosen.append(i)
            last = s[i]
        if not chosen:
            continue
        placed = np.vstack([placed, pts[chosen]])
        style = dict(FE_MARK if solver == "fe" else NN_MARK)
        style["ms"] *= max(scale, 0.75)
        ax.plot(x[chosen], y[chosen], color=line.get_color(), mec=line.get_color(), zorder=5, **style)


def solver_handle(colour, solver):
    """Legend handle: the line style and the marker of a solution, overlaid."""
    style = NN_LINE if solver == "nn" else FE_LINE
    return Line2D([], [], color=colour, **style)


def frame(ax, x_range, y_range, right=0.04, top=0.08, bottom=0.03, left=0.0):
    """Axis limits with margins, so that no curve runs along the frame: a
    vertical drop at the last step or a curve
    near zero would otherwise coincide with the right or the bottom edge."""
    (x0, x1), (y0, y1) = x_range, y_range
    dx, dy = x1 - x0, y1 - y0
    ax.set_xlim(x0 - left * dx, x1 + right * dx)
    ax.set_ylim(y0 - bottom * dy, y1 + top * dy)


def energy_panel(ax, fe_data, nn_list, scale, legend_loc="upper left", legend=True, window=None,
                 keys=("elastic", "fracture", "total")):
    """Energy curves after Duan et al. (2026) Fig. 13 (FE dashed, network
    solid), with the colours of the two solutions kept apart (see FE_COLOUR):
    the network curve of each energy in its own colour, wider underneath, and
    the FE curves black, thin and dashed on top; solver markers by
    place_markers.  Legend: one entry per energy of the network, then one
    entry for the FE curves.  The symbols carry one subscript (energy, solver),
    e.g. E_el,theta: stacked super- and subscripts are read as overlapping text
    by the collision audit.  ``keys`` selects the energies (copper: elastic and
    fracture only, since the total coincides with the elastic energy until the
    main crack forms)."""
    shown = [e for e in ENERGIES if e[0] in keys]
    for key, colour, fe_colour, _sup in shown:
        for nn in nn_list:
            solver_curve(ax, scale * nn["t"], energy_value(nn, key), colour, "nn", window)
        solver_curve(ax, scale * fe_data["t"], energy_value(fe_data, key), fe_colour, "fe", window)
    if legend:
        # column 1 network, column 2 FE (the legend fills column by column)
        handles = ([solver_handle(c, "nn") for _k, c, _f, _s in shown]
                   + [solver_handle(f, "fe") for _k, _c, f, _s in shown])
        labels = ([r"$\mathcal{E}_{\mathrm{%s},\theta}$" % s for _k, _c, _f, s in shown]
                  + [r"$\mathcal{E}_{\mathrm{%s,FE}}$" % s for _k, _c, _f, s in shown])
        # no legend box: an opaque box cut the shaded band of jump 1 in two
        # (fig_case_tension_curves b); the band continues behind
        # the text; no curve passes behind any of the energy legends
        ax.legend(handles, labels, ncol=2, loc=legend_loc,
                  handlelength=2.0, columnspacing=0.8, handletextpad=0.4, labelspacing=0.3, borderpad=0.3,
                  frameon=False, fontsize=LEGEND_SIZE, handler_map={tuple: HandlerTuple(ndivide=None)})
    ax.set_ylabel(tr(r"Energy $\mathcal{E}$ (µJ/m)", r"能量 $\mathcal{E}$（µJ/m）"))


def force_lines(ax, x_fe, f_fe, x_nn, f_nn, scale=1.0, window=None):
    """Network coloured (NN_FORCE) and wider underneath, FE black, thin and
    dashed on top, solver markers by place_markers (scale < 1 for insets;
    window: see clip_curve)."""
    solver_curve(ax, x_nn, f_nn, NN_FORCE, "nn", window, scale)
    solver_curve(ax, x_fe, f_fe, FE_COLOUR, "fe", window, scale)


def force_legend(ax, loc, **kw):
    ax.legend([solver_handle(NN_FORCE, "nn"), solver_handle(FE_COLOUR, "fe")],
              [r"$F_{\theta}$", r"$F_{\mathrm{FE}}$"], loc=loc, handlelength=2.6, fontsize=LEGEND_SIZE,
              handler_map={tuple: HandlerTuple(ndivide=None)}, **kw)


def energy_numbers(fe_data, nn_data):
    return {key: {"fe_end": float(energy_value(fe_data, key)[-1]), "deep_ritz_end": float(energy_value(nn_data, key)[-1]),
                  "fe_max": float(energy_value(fe_data, key).max()),
                  "deep_ritz_max": float(energy_value(nn_data, key).max())} for key, _c, _f, _s in ENERGIES}


def finish(fig, name, axes, ids, rows, cols, record):
    # solver markers on every tagged curve, now that the limits are final
    for ax in fig.axes:
        place_markers(ax)
        for child in getattr(ax, "child_axes", []):
            place_markers(child)
    record["panel_alignment"] = alignment_audit(fig, name, axes, ids, rows, cols)
    save(fig, name, json.loads(json.dumps(record, default=float)))


# ----------------------------------------------------------------- tension ----

TENSION = dict(fe=FE_DIR / "sen_tension", run=NETWORK / "sen_tension_seed13",
               config=CONFIGS / "sen_tension_seed13.toml", rate=40.0, tol=5e-5,
               window=(22.2, 23.45), column="reaction_v_top_kN_per_mm")


def _tension():
    fe = FE(TENSION["fe"])
    net = Network(TENSION["run"], fe.xy, fe.tri)
    t_last = net.t[-1] + TENSION["tol"]
    return fe, net, t_last


def fig_tension_curves():
    """(a) Force-displacement curve; inset: the jump cascade.  (b) Energies over
    the cascade window, the four FE jump steps shaded and numbered."""
    fe, net, t_last = _tension()
    rate, (w0, w1) = TENSION["rate"], TENSION["window"]
    keep = fe.t <= t_last
    v_fe, v_nn = rate * fe.t[keep], rate * net.t
    f_fe = reaction_series(fe.rows, TENSION["column"])[keep]
    f_nn = reaction_series(net.rows, TENSION["column"])
    sign = 1.0 if f_fe[np.argmax(np.abs(f_fe))] >= 0 else -1.0
    jumps = [jp for jp in fe.jumps() if jp[1] <= t_last]
    fig = new_figure(190, 66)
    a = axes_mm(fig, 17, 11, 70, 44)
    b = axes_mm(fig, 113, 11, 70, 44)
    force_lines(a, v_fe, sign * f_fe, v_nn, sign * f_nn)
    frame(a, (0, rate * net.t[-1]), (0, float(np.max(sign * f_fe))))
    a.set_xlabel(tr(r"Top displacement $v_\mathrm{top}$ (nm)", r"顶边位移 $v_\mathrm{top}$（$\mathrm{nm}$）"))
    a.set_ylabel(tr("Reaction force $F$ (N/m)", "支反力 $F$（$\\mathrm{N/m}$）"))
    force_legend(a, "upper left")
    boxed(a)
    # inset: the cascade; the window it enlarges is shaded in the main panel
    # (connector lines would cross the curve)
    a.axvspan(w0, w1, color="#ececec", lw=0, zorder=0)
    ins = a.inset_axes([0.50, 0.12, 0.38, 0.35])
    force_lines(ins, v_fe, sign * f_fe, v_nn, sign * f_nn, scale=0.75, window=(w0, w1))
    ins.set_xlim(w0, w1)
    # head room for the jump numbers; below zero, so that the force after the
    # run-through does not lie on the frame
    ins.set_ylim(-0.06 * np.max(sign * f_fe), 1.3 * np.max(sign * f_fe))
    ins.set_yticks([0, 500, 1000])                      # a 1500 label would meet the main curve
    for k, (t0, t1, *_r) in enumerate(jumps, start=1):
        ins.axvspan(rate * t0, rate * t1, color=LIGHT, alpha=0.8, lw=0, zorder=0)
        ins.text(rate * 0.5 * (t0 + t1), 1.06 * np.max(sign * f_fe), str(k), ha="center", va="bottom",
                 fontsize=6, fontfamily=TIMES, color=MUTED)
    for side in ("top", "right"):
        ins.spines[side].set_visible(True)
    # inward ticks on the left and bottom only (top ticks would cut the jump numbers)
    ins.tick_params(which="both", direction="in", top=False, right=False, labelsize=6, pad=1.5, length=2.5)
    # (b) energies in the cascade window
    e_fe, chk_fe = fe_energies("tension", fe, TENSION["config"], t_last)
    e_nn, _chk = nn_energies("tension", net, TENSION["config"])
    for k, (t0, t1, *_r) in enumerate(jumps, start=1):
        b.axvspan(rate * t0, rate * t1, color=LIGHT, alpha=0.8, lw=0, zorder=0)
    energy_panel(b, e_fe, [e_nn], rate, legend_loc="center left", window=(w0, w1))
    in_win = (rate * e_fe["t"] >= w0) & (rate * e_fe["t"] <= w1)
    frame(b, (w0, w1), (0.0, float(np.max(energy_value(e_fe, "total")[in_win]))), right=0.0)
    top = b.get_ylim()[1]
    for k, (t0, t1, *_r) in enumerate(jumps, start=1):
        b.text(rate * 0.5 * (t0 + t1), 1.012 * top, str(k), ha="center", va="bottom", fontsize=6.5,
               fontfamily=TIMES, color=MUTED, clip_on=False)
    b.set_xlabel(tr(r"Top displacement $v_\mathrm{top}$ (nm)", r"顶边位移 $v_\mathrm{top}$（$\mathrm{nm}$）"))
    boxed(b)
    for ax, letter in ((a, "a"), (b, "b")):
        panel_label(ax, letter)
    # FE work of the top reaction (displacement control) against elastic + fracture energy
    u_m = v_fe * 1e-9
    work = float(np.sum(0.5 * (f_fe[1:] + f_fe[:-1]) * np.diff(u_m)) + 0.5 * f_fe[0] * u_m[0]) * 1e6 * sign
    finish(fig, "case_tension_curves", [a, b], ["a", "b"], [["a", "b"]], None,
           {"fe_jumps": jumps, "window_nm": [w0, w1], "energies_uJ_per_m": energy_numbers(e_fe, e_nn),
            "energy_checks_fe": chk_fe, "fe_work_of_top_reaction_uJ_per_m": work,
            "t_end": {"fe": float(fe.t[keep][-1]), "deep_ritz": float(net.t[-1])}})


def fig_tension_phase():
    """Phase field at three stages of the jump cascade: I end of the step of the
    peak force, before the first jump; II end
    of the third jump step, the last one before the run-through; III end of
    loading, after the run-through jump."""
    fe, net, t_last = _tension()
    f_fe = np.abs(reaction_series(fe.rows, TENSION["column"]))
    j_peak = int(np.argmax(np.where(fe.t <= net.t[-1] + TENSION["tol"], f_fe, -1)))
    jumps = [jp for jp in fe.jumps() if jp[1] <= t_last]
    ks = [step_index(net, fe.t[j_peak], TENSION["tol"]), step_index(net, jumps[-2][1], TENSION["tol"]),
          len(net.t) - 1]
    xy = um(fe.xy)
    columns, record = [], []
    for name, k in zip(("I", "II", "III"), ks):
        j = fe_index(fe, net.t[k], TENSION["tol"])
        columns.append(alpha_column(fe.d_vert[:, j].astype(float), net.vertex_alpha(net.steps[k]),
                                    r"%s   $v_\mathrm{top} = %.2f$ nm" % (name, TENSION["rate"] * net.t[k])))
        record.append({"stage": name, "t_fe": float(fe.t[j]), "t_deep_ritz": float(net.t[k]),
                       "gamma_um": {"fe": float(fe.gamma[j]), "deep_ritz": float(net.gamma(net.steps[k]))}})
    width, height = grid_size(3, fit_size(3), GRID_LEFT)
    fig = new_figure(width, height)
    axes, ids, info = field_grid(fig, xy, fe.tri, columns, GRID_LEFT, 5.0, fit_size(3), 3.5, "abcdefghi")
    finish(fig, "case_tension_phase", axes, ids, [ids[0:3], ids[3:6], ids[6:9]],
           [ids[0::3], ids[1::3], ids[2::3]],
           {"stages": record, "columns": info,
            "stage_definition": "I end of the step of the peak FE reaction force (before the first jump); "
                                "II end of the third jump step (last before the run-through); "
                                "III end of loading (after the run-through jump)"})


# ------------------------------------------------------------------- shear ----

# Seed 13, compared up to the FE separation at 0.815 s.
SHEAR_S13 = NETWORK / "sen_shear_seed13"
SHEAR = dict(fe=FE_DIR / "sen_shear", run=SHEAR_S13,
             config=CONFIGS / "sen_shear_seed13.toml", rate=80.0, tol=1e-4, t_end=0.815,
             column="reaction_u_top_kN_per_mm")


def _shear():
    fe = FE(SHEAR["fe"])
    net = Network(SHEAR["run"], fe.xy, fe.tri)
    keep = fe.t <= SHEAR["t_end"] + 1e-12
    f_fe = reaction_series(fe.rows, SHEAR["column"])
    j_peak = int(np.argmax(np.where(keep, f_fe, -np.inf)))
    jumps = [jp for jp in fe.jumps() if jp[1] <= SHEAR["t_end"] + 1e-12]
    t_jump = jumps[0][1]   # end of the first jump step (the separation is stage III)
    ks = [step_index(net, t, SHEAR["tol"]) for t in (fe.t[j_peak], t_jump, SHEAR["t_end"])]
    return fe, net, keep, ks


def fig_shear_curves():
    """(a) Force-displacement curve with the stages I-III of the phase-field
    figure.  (b) Elastic, fracture and total energy of both solutions, the FE
    jump step shaded.  The crack path is shown by case_shear_phase."""
    fe, net, keep, ks = _shear()
    rate = SHEAR["rate"]
    f_fe = reaction_series(fe.rows, SHEAR["column"])[keep]
    f_nn = reaction_series(net.rows, SHEAR["column"])
    jumps = [jp for jp in fe.jumps() if jp[1] <= SHEAR["t_end"] + 1e-12]
    fig = new_figure(190, 66)
    a = axes_mm(fig, 17, 11, 70, 44)
    b = axes_mm(fig, 113, 11, 70, 44)
    force_lines(a, rate * fe.t[keep], f_fe, rate * net.t, f_nn)
    frame(a, (0, rate * SHEAR["t_end"]), (0, float(np.max(f_fe))))
    a.set_xlabel(tr(r"Top displacement $u_\mathrm{top}$ (nm)", r"顶边位移 $u_\mathrm{top}$（$\mathrm{nm}$）"))
    a.set_ylabel(tr("Reaction force $F$ (N/m)", "支反力 $F$（$\\mathrm{N/m}$）"))
    force_legend(a, "lower right")
    boxed(a)
    mark_stages(a, [rate * net.t[k] for k in ks], ("I", "II", "III"))
    # (b) energies over the whole loading, computed with the solver's own functionals
    e_fe, chk_fe = fe_energies("shear_s13", fe, SHEAR["config"], SHEAR["t_end"] + 1e-12)
    e_nn, _chk = nn_energies("shear_s13", net, SHEAR["config"])
    for t0, t1, *_r in jumps:
        b.axvspan(rate * t0, rate * t1, color=LIGHT, alpha=0.8, lw=0, zorder=0)
    energy_panel(b, e_fe, [e_nn], rate, legend_loc="upper left")
    frame(b, (0, rate * SHEAR["t_end"]), (0.0, float(np.max(energy_value(e_fe, "total")))))
    b.set_xlabel(tr(r"Top displacement $u_\mathrm{top}$ (nm)", r"顶边位移 $u_\mathrm{top}$（$\mathrm{nm}$）"))
    boxed(b)
    mark_stages(b, [rate * net.t[k] for k in ks], ("I", "II", "III"))
    for ax, letter in ((a, "a"), (b, "b")):
        panel_label(ax, letter)
    # FE work of the top reaction (displacement control) against elastic + fracture energy
    u_m = rate * fe.t[keep] * 1e-9
    work = float(np.sum(0.5 * (f_fe[1:] + f_fe[:-1]) * np.diff(u_m)) + 0.5 * f_fe[0] * u_m[0]) * 1e6
    record = [{"stage": name, "t_fe": float(fe.t[fe_index(fe, net.t[k], SHEAR["tol"])]),
               "t_deep_ritz": float(net.t[k]), "load_nm": rate * float(net.t[k])}
              for name, k in zip(("I", "II", "III"), ks)]
    finish(fig, "case_shear_curves", [a, b], ["a", "b"], [["a", "b"]], None,
           {"stages": record, "fe_jumps": jumps, "energies_uJ_per_m": energy_numbers(e_fe, e_nn),
            "energy_checks_fe": chk_fe, "fe_work_of_top_reaction_uJ_per_m": work,
            "stage_definition": "I peak FE reaction force, II end of the first FE jump step, III end of loading (after the separation)"})


def fig_shear_phase():
    """Phase field at the stages I-III: FE reference, deep Ritz, difference."""
    fe, net, _keep, ks = _shear()
    xy = um(fe.xy)
    columns, record = [], []
    for name, k in zip(("I", "II", "III"), ks):
        j = fe_index(fe, net.t[k], SHEAR["tol"])
        columns.append(alpha_column(fe.d_vert[:, j].astype(float), net.vertex_alpha(net.steps[k]),
                                    r"%s   $u_\mathrm{top} = %.1f$ nm" % (name, SHEAR["rate"] * net.t[k])))
        record.append({"stage": name, "t_fe": float(fe.t[j]), "t_deep_ritz": float(net.t[k]),
                       "gamma_um": {"fe": float(fe.gamma[j]), "deep_ritz": float(net.gamma(net.steps[k]))}})
    width, height = grid_size(3, fit_size(3), GRID_LEFT)
    fig = new_figure(width, height)
    axes, ids, info = field_grid(fig, xy, fe.tri, columns, GRID_LEFT, 5.0, fit_size(3), 3.5, "abcdefghi")
    finish(fig, "case_shear_phase", axes, ids, [ids[0:3], ids[3:6], ids[6:9]],
           [ids[0::3], ids[1::3], ids[2::3]], {"stages": record, "columns": info})


def snapshot(config, fe, j, run_dir, step):
    """FE displacement recomputed at the FE step end j and the deep Ritz fields of a step."""
    from tools.case_field_maps import CaseMechanics, snapshot_fields, vertex_average
    with np.load(Path(run_dir) / "fields" / ("step_%04d.npz" % step), allow_pickle=False) as z:
        pinn = {k: z[k] for k in z.files}
    recorded = {k: float(fe.rows[j][k]) for k in fe.rows[j] if k.startswith("reaction_")}
    maps = snapshot_fields(CaseMechanics(config), pinn,
                           {"alpha_p2": fe.alpha_p2[:, j], "temperature": fe.temperature[:, j]},
                           float(fe.t[j]), fe_recorded=recorded)
    u_nn, u_fe = (np.linalg.norm(v, axis=1) for v in maps["displacement_nm"])
    vm_nn, vm_fe = (vertex_average(v, fe.xy, fe.tri) for v in maps["von_mises_mpa"])
    return maps, (u_fe, u_nn), (vm_fe, vm_nn)


def fig_shear_fields():
    """Supplement: displacement magnitude and von Mises stress at stage III."""
    fe, net, _keep, ks = _shear()
    k = ks[2]
    j = fe_index(fe, net.t[k], SHEAR["tol"])
    maps, (u_fe, u_nn), (vm_fe, vm_nn) = snapshot(SHEAR["config"], fe, j, SHEAR["run"], net.steps[k])
    vm_top = float(np.percentile(np.concatenate([vm_nn, vm_fe]), 99))
    u_top = float(max(u_fe.max(), u_nn.max()))
    columns = [{"fe": u_fe, "nn": u_nn, "cmap": "cividis", "lo": 0.0, "hi": u_top, "ticks": range_ticks(0, u_top),
                "unit": "nm", "header": tr(r"Displacement magnitude $|\mathbf{u}|$", r"位移大小 $|\mathbf{u}|$"),
                "header_times": prf.LANG == "en"},
               {"fe": vm_fe, "nn": vm_nn, "cmap": "magma", "lo": 0.0, "hi": vm_top, "ticks": range_ticks(0, vm_top),
                "unit": "MPa", "header": tr("von Mises stress", "冯·米塞斯应力"), "header_times": prf.LANG == "en"}]
    width, height = grid_size(2, 42.0, GRID_LEFT)
    fig = new_figure(width, height + 8.0)
    axes, ids, info = field_grid(fig, um(fe.xy), fe.tri, columns, GRID_LEFT, 5.0, 42.0, 3.5, "abcdef")
    header(fig, 14.0 + 21.0, 5.0 + 3 * 42.0 + 7.0 + 8.0,
           r"III   $u_\mathrm{top} = %.1f$ nm" % (SHEAR["rate"] * net.t[k]))
    finish(fig, "case_shear_fields", axes, ids, [ids[0:2], ids[2:4], ids[4:6]], [ids[0::2], ids[1::2]],
           {"columns": info, "von_mises_p99_MPa": vm_top, "fe_reaction_check": maps.get("fe_reaction_check"),
            "newton": maps["newton"], "t_fe": float(fe.t[j]), "t_deep_ritz": float(net.t[k])})


# ------------------------------------------------------------ thermal shock ----

SHOCK = dict(fe=FE_DIR / "sen_thermal_shock", run=NETWORK / "sen_thermal_shock_seed13",
             config=CONFIGS / "sen_thermal_shock_seed13.toml", tol=1e-10, x_profile=8.0,
             column="reaction_v_top_kN_per_mm")


def _shock():
    fe = FE(SHOCK["fe"])
    net = Network(SHOCK["run"], fe.xy, fe.tri)
    keep = fe.t <= net.t[-1] + SHOCK["tol"]
    f_fe = np.abs(reaction_series(fe.rows, SHOCK["column"]))
    j_peak = int(np.argmax(np.where(keep, f_fe, -1)))
    # times: end of the quench ramp (20 ns, first step end), peak reaction force, end
    ks = [step_index(net, 2e-8, SHOCK["tol"]), step_index(net, fe.t[j_peak], 1e-10), len(net.t) - 1]
    return fe, net, keep, ks


def fig_shock_curves():
    """(a) Temperature along x = 8 um at three times (FE black dashed, network
    solid in the colour of the time); (b) energies against time with the three
    times marked in their colours."""
    fe, net, keep, ks = _shock()
    xy, tri = um(fe.xy), fe.tri
    tri_obj = Triangulation(xy[:, 0], xy[:, 1], tri)
    y = np.linspace(0.0, 10.0, 801)
    xline = np.full_like(y, SHOCK["x_profile"])
    fig = new_figure(190, 66)
    a = axes_mm(fig, 17, 11, 70, 44)
    b = axes_mm(fig, 113, 11, 70, 44)
    record = []
    for k, colour, fe_colour in zip(ks, STAGE_COLOURS, STAGE_FE_COLOURS):
        j = fe_index(fe, net.t[k], SHOCK["tol"])
        p_fe = np.asarray(LinearTriInterpolator(tri_obj, fe.temperature[:, j].astype(float))(xline, y))
        p_nn = np.asarray(LinearTriInterpolator(tri_obj, net.temperature(net.steps[k]))(xline, y))
        solver_curve(a, y, p_nn, colour, "nn")
        solver_curve(a, y, p_fe, fe_colour, "fe")
        record.append({"t_fe_ns": float(fe.t[j] * 1e9), "t_deep_ritz_ns": float(net.t[k] * 1e9),
                       "profile_max_abs_difference_K": float(np.nanmax(np.abs(p_nn - p_fe)))})
    frame(a, (0, 10), (233.15, 533.15), right=0.02, left=0.02, top=0.05, bottom=0.42)
    a.set_xlabel(tr(r"$y$ at $x = 8$ µm (µm)", r"$x = 8$ µm 截线上的 $y$（µm）"))
    a.set_ylabel(tr("Temperature $T$ (K)", "温度 $T$（$\\mathrm{K}$）"))
    handles = ([solver_handle(c, "nn") for c in STAGE_COLOURS]
               + [solver_handle(c, "fe") for c in STAGE_FE_COLOURS])
    labels = ([r"$T_{\theta}$, %.1f ns" % (net.t[k] * 1e9) for k in ks]
              + [r"$T_{\mathrm{FE}}$, %.1f ns" % (net.t[k] * 1e9) for k in ks])
    a.legend(handles, labels, loc="lower left", ncol=2, columnspacing=0.8, handlelength=2.4, labelspacing=0.3,
             fontsize=LEGEND_SIZE, frameon=False,
             handler_map={tuple: HandlerTuple(ndivide=None)})
    boxed(a)
    e_fe, chk_fe = fe_energies("shock", fe, SHOCK["config"], net.t[-1] + SHOCK["tol"])
    e_nn, _chk = nn_energies("shock", net, SHOCK["config"])
    energy_panel(b, e_fe, [e_nn], 1e9, legend_loc="upper left")
    # head room above the curves for the legend (it covered part of them)
    frame(b, (0, net.t[-1] * 1e9), (0, float(np.max(energy_value(e_fe, "total")))), top=0.3)
    b.set_xlabel(tr(r"Time $t$ (ns)", r"时间 $t$（$\mathrm{ns}$）"))
    boxed(b)
    mark_stages(b, [net.t[k] * 1e9 for k in ks], ("", "", ""), colours=STAGE_COLOURS)
    for ax, letter in ((a, "a"), (b, "b")):
        panel_label(ax, letter)
    finish(fig, "case_shock_curves", [a, b], ["a", "b"], [["a", "b"]], None,
           {"times": record, "energies_uJ_per_m": energy_numbers(e_fe, e_nn), "energy_checks_fe": chk_fe,
            "fe_jumps": fe.jumps()})


def fig_shock_fields():
    """Temperature at the three times and the phase field at the last one;
    the alpha = 0.5 contour on the last temperature maps and the profile
    line x = 8 um on all temperature maps."""
    fe, net, _keep, ks = _shock()
    xy, tri = um(fe.xy), fe.tri
    columns, record = [], []
    j_last = fe_index(fe, net.t[ks[2]], SHOCK["tol"])
    alpha_last = (fe.d_vert[:, j_last].astype(float), net.vertex_alpha(net.steps[ks[2]]))
    contour = crack_contour(xy, tri, alpha_last)

    def profile_line(ax, _row):
        ax.plot([SHOCK["x_profile"]] * 2, [0, 10], color="white", lw=0.6, ls=(0, (3, 2)), zorder=4)

    for n, k in enumerate(ks):
        j = fe_index(fe, net.t[k], SHOCK["tol"])

        def overlay(ax, row, last=(n == 2)):
            profile_line(ax, row)
            if last:
                contour(ax, row)
        columns.append({"fe": fe.temperature[:, j].astype(float), "nn": net.temperature(net.steps[k]),
                        "cmap": "inferno", "lo": 233.15, "hi": 533.15, "ticks": [233.15, 308.15, 383.15, 458.15, 533.15],
                        "tick_labels": ["233", "308", "383", "458", "533"], "unit": "K",
                        "header": r"$T$,  $t = %.1f$ ns" % (net.t[k] * 1e9), "overlay": overlay})
        record.append({"t_fe_ns": float(fe.t[j] * 1e9), "t_deep_ritz_ns": float(net.t[k] * 1e9)})
    columns.append(alpha_column(alpha_last[0], alpha_last[1], r"$\alpha$,  $t = %.1f$ ns" % (net.t[ks[2]] * 1e9)))
    size = fit_size(4)
    width, height = grid_size(4, size, GRID_LEFT)
    fig = new_figure(width, 5.0 + 3 * size + 7.0 + 9.0)
    axes, ids, info = field_grid(fig, xy, tri, columns, GRID_LEFT, 5.0, size, 3.5, "abcdefghijkl")
    finish(fig, "case_shock_fields", axes, ids, [ids[0:4], ids[4:8], ids[8:12]],
           [ids[c::4] for c in range(4)], {"times": record, "columns": info,
                                           "gamma_last_um": {"fe": float(fe.gamma[j_last]),
                                                             "deep_ritz": float(net.gamma(net.steps[ks[2]]))}})


# ----------------------------------------------------------------- L-panel ----

LPANEL = dict(fe=FE_DIR / "lpanel", run=NETWORK / "lpanel_seed13", rate=100.0, tol=4e-4, t_end=0.9,
              column="reaction_v_bottom_kN_per_mm", window=(0.835, 0.855))


def _lpanel():
    fe = FE(LPANEL["fe"])
    net = Network(LPANEL["run"], fe.xy, fe.tri)
    jump = fe.jumps()[0]
    # deep Ritz steps: the step before the nucleation jump, its end, the end of loading
    k_after = step_index(net, jump[1], LPANEL["tol"])
    return fe, net, [k_after - 1, k_after, step_index(net, LPANEL["t_end"], 1e-9)]


def fig_lpanel_curves():
    """(a) Force against the prescribed displacement U over the whole loading;
    (b) the nucleation enlarged, with the stages I (end of the step before the
    jump) and II (end of the jump step) of both solutions' own step grids."""
    fe, net, ks = _lpanel()
    rate = LPANEL["rate"]
    keep = fe.t <= LPANEL["t_end"] + 1e-12
    x_fe, x_nn = rate * fe.t[keep], rate * net.t
    f_fe = reaction_series(fe.rows, LPANEL["column"])[keep]
    f_nn = reaction_series(net.rows, LPANEL["column"])
    sign = 1.0 if f_fe[np.argmax(np.abs(f_fe))] >= 0 else -1.0
    f_fe, f_nn = sign * f_fe, sign * f_nn
    w0, w1 = (rate * v for v in LPANEL["window"])
    fig = new_figure(190, 66)
    a = axes_mm(fig, 17, 11, 70, 44)
    b = axes_mm(fig, 113, 11, 70, 44)
    a.axvspan(w0, w1, color="#ececec", lw=0, zorder=0)        # the window of (b)
    force_lines(a, x_fe, f_fe, x_nn, f_nn)
    force_lines(b, x_fe, f_fe, x_nn, f_nn, window=(w0, w1))
    for ax in (a, b):
        ax.set_xlabel(tr(r"Prescribed displacement $U$ (nm)", r"加载位移 $U$（$\mathrm{nm}$）"))
        ax.set_ylabel(tr("Reaction force $F$ (N/m)", "支反力 $F$（$\\mathrm{N/m}$）"))
        boxed(ax)
    frame(a, (0, rate * LPANEL["t_end"]), (0, float(np.max(f_fe))))
    force_legend(a, "upper left")
    mark_stages(a, [x_nn[ks[2]]], ("III",))
    b.set_xlim(w0, w1)
    sel = (x_fe >= w0) & (x_fe <= w1)
    b.set_ylim(0.85 * np.min(f_fe[sel]), 1.06 * np.max(f_fe[sel]))
    mark_stages(b, [x_nn[ks[0]], x_nn[ks[1]]], ("I", "II"))
    for ax, letter in ((a, "a"), (b, "b")):
        panel_label(ax, letter)
    jump = fe.jumps()[0]
    finish(fig, "case_lpanel_curves", [a, b], ["a", "b"], [["a", "b"]], None,
           {"fe_jump": jump, "deep_ritz_steps": [int(net.steps[k]) for k in ks],
            "deep_ritz_times": [float(net.t[k]) for k in ks], "window_nm": [w0, w1], "force_sign": sign,
            "force_at_stages_N_per_m": {"deep_ritz": [float(f_nn[k]) for k in ks]}})


def fig_lpanel_phase():
    """Phase field on the whole panel: before nucleation, after it, end of
    loading."""
    fe, net, ks = _lpanel()
    xy = um(fe.xy)
    columns, record = [], []
    for name, k in zip(("I", "II", "III"), ks):
        j = fe_index(fe, net.t[k], LPANEL["tol"])
        columns.append(alpha_column(fe.d_vert[:, j].astype(float), net.vertex_alpha(net.steps[k]),
                                    r"%s   $U = %.2f$ nm" % (name, LPANEL["rate"] * net.t[k])))
        record.append({"stage": name, "t_fe": float(fe.t[j]), "t_deep_ritz": float(net.t[k]),
                       "gamma_um": {"fe": float(fe.gamma[j]), "deep_ritz": float(net.gamma(net.steps[k]))}})
    width, height = grid_size(3, fit_size(3), GRID_LEFT)
    fig = new_figure(width, height)
    axes, ids, info = field_grid(fig, xy, fe.tri, columns, GRID_LEFT, 5.0, fit_size(3), 3.5, "abcdefghi", bar_um=2.0)
    finish(fig, "case_lpanel_phase", axes, ids, [ids[0:3], ids[3:6], ids[6:9]],
           [ids[0::3], ids[1::3], ids[2::3]],
           {"stages": record, "columns": info, "window_um": "whole panel",
            "stage_definition": "I end of the deep Ritz step before the nucleation jump (FE: its own step "
                                "before the jump), II end of the nucleation jump step, III end of loading"})


# ------------------------------------------------------------- copper 5 % ----

COPPER = dict(fe=FE_DIR / "gen_p050_s1",
              runs={17: NETWORK / "gen_p050_s1_seed17"},      # initialization 2, the run of the maps
              config=CONFIGS / "gen_p050_s1_seed17.toml",
              rate=200.0, tol=1.5e-4, maps_seed=17, column="reaction_v_top_kN_per_mm", window=(168.0, 181.0),
              t_end=0.9)


def clip_energy(data, t_max):
    """Energy arrays restricted to t <= t_max."""
    keep = data["t"] <= t_max
    return {k: v[keep] for k, v in data.items()}


def fig_copper_curves():
    """(a) Elastic and fracture energy against the temperature drop, FE
    reference (dashed) and the deep Ritz run of the field maps (seed 17); (b)
    the main-crack jump enlarged.  The total energy is not drawn: it coincides
    with the elastic energy until the main crack forms (the fracture energy
    stays below 3.3 uJ/m), and the two overlapping lines made the panel hard
    to read.  The three network initializations are compared in
    fig_copper_spread (temperature drop at main-crack formation)."""
    fe = FE(COPPER["fe"])
    nets = {seed: Network(run, fe.xy, fe.tri) for seed, run in COPPER["runs"].items()}
    t_max = COPPER["t_end"] + COPPER["tol"]
    t_last = max(net.t[-1] for net in nets.values()) + COPPER["tol"]
    e_fe, chk_fe = fe_energies("copper", fe, COPPER["config"], t_last)
    e_fe = clip_energy(e_fe, t_max)
    e_nn = {seed: clip_energy(nn_energies("copper_seed%d" % seed, net, COPPER["config"])[0], t_max)
            for seed, net in nets.items()}
    shown = [e_nn[COPPER["maps_seed"]]]
    keys = ("elastic", "fracture")
    rate = COPPER["rate"]
    w0, w1 = COPPER["window"]
    fig = new_figure(190, 66)
    a = axes_mm(fig, 17, 11, 70, 44)
    b = axes_mm(fig, 113, 11, 70, 44)
    a.axvspan(w0, w1, color="#ececec", lw=0, zorder=0)        # the window of (b)
    energy_panel(a, e_fe, shown, rate, legend_loc="upper left", keys=keys)
    top = float(np.max(e_fe["elastic"]))
    frame(a, (0, rate * COPPER["t_end"]), (0, top), right=0.05, top=0.12)
    energy_panel(b, e_fe, shown, rate, legend=False, window=(w0, w1), keys=keys)
    frame(b, (w0, w1), (0, top), right=0.0, top=0.12)
    for ax, letter in ((a, "a"), (b, "b")):
        ax.set_xlabel(tr(r"Temperature drop $\Delta T$ (K)", r"温降 $\Delta T$（$\mathrm{K}$）"))
        boxed(ax)
        panel_label(ax, letter)
    jumps = {"fe": [jp for jp in fe.jumps() if jp[1] <= t_max]}
    for seed, net in nets.items():
        jumps["seed%d" % seed] = [jp for jp in net.history()[2] if jp[1] <= t_max]
    finish(fig, "case_copper_curves", [a, b], ["a", "b"], [["a", "b"]], None,
           {"shown_seed": COPPER["maps_seed"],
            "energies_uJ_per_m": {("seed%d" % s): energy_numbers(e_fe, e) for s, e in e_nn.items()},
            "energy_checks_fe": chk_fe, "jumps": jumps, "window_K": [w0, w1], "t_end": COPPER["t_end"]})


def fig_copper_fields():
    """Before the main crack (end of the step before the jump, peak force):
    phase field and von Mises stress; after the jump: phase field (network
    initialization seed 17)."""
    fe = FE(COPPER["fe"])
    net = Network(COPPER["runs"][COPPER["maps_seed"]], fe.xy, fe.tri)
    xy = um(fe.xy)
    jump = fe.jumps()[-1]
    k_before = step_index(net, jump[0], COPPER["tol"])
    k_after = len(net.t) - 1
    j_before = fe_index(fe, net.t[k_before], COPPER["tol"])
    j_after = fe_index(fe, net.t[k_after], COPPER["tol"])
    maps, _u, (vm_fe, vm_nn) = snapshot(COPPER["config"], fe, j_before, net.dir, net.steps[k_before])
    vm_top = float(np.percentile(np.concatenate([vm_nn, vm_fe]), 99))
    dt = (COPPER["rate"] * net.t[k_before], COPPER["rate"] * net.t[k_after])
    columns = [alpha_column(fe.d_vert[:, j_before].astype(float), net.vertex_alpha(net.steps[k_before]),
                            r"$\alpha$,  $\Delta T = %.2f$ K" % dt[0]),
               {"fe": vm_fe, "nn": vm_nn, "cmap": "magma", "lo": 0.0, "hi": vm_top, "ticks": range_ticks(0, vm_top),
                "unit": "MPa", "header": r"$\sigma_{\mathrm{vM}}$,  $\Delta T = %.2f$ K" % dt[0]},
               alpha_column(fe.d_vert[:, j_after].astype(float), net.vertex_alpha(net.steps[k_after]),
                            r"$\alpha$,  $\Delta T = %.2f$ K" % dt[1])]
    width, height = grid_size(3, fit_size(3), GRID_LEFT, gy=5.0, top_extra=2.8)
    fig = new_figure(width, height + 5.0)
    axes, ids, info = field_grid(fig, xy, fe.tri, columns, GRID_LEFT, 10.0, fit_size(3), 5.0, "abcdefghi",
                                 porous=True)
    finish(fig, "case_copper_fields", axes, ids, [ids[0:3], ids[3:6], ids[6:9]],
           [ids[0::3], ids[1::3], ids[2::3]],
           {"columns": info, "seed": COPPER["maps_seed"], "von_mises_p99_MPa": vm_top,
            "von_mises_max_MPa": {"fe": float(vm_fe.max()), "deep_ritz": float(vm_nn.max())},
            "fe_reaction_check": maps.get("fe_reaction_check"), "newton": maps["newton"],
            "t_before": {"fe": float(fe.t[j_before]), "deep_ritz": float(net.t[k_before])},
            "t_after": {"fe": float(fe.t[j_after]), "deep_ritz": float(net.t[k_after])},
            "gamma_um": {"before": {"fe": float(fe.gamma[j_before]), "deep_ritz": float(net.gamma(net.steps[k_before]))},
                         "after": {"fe": float(fe.gamma[j_after]), "deep_ritz": float(net.gamma(net.steps[k_after]))}}})


# Sintered copper, 6.5 % and 8 % porosity (appendix), in the conventions of the
# main cases: FE chain, network run, label.
EXTRA_COPPER = (("gen_p065_s2", "gen_p065_s2_seed13", ("6.5%", "6.5%")),
                ("gen_p080_s3", "gen_p080_s3_seed13", ("8%", "8%")))
GAMMA_NN = prf.DR                    # deep Ritz crack measure (colour of the copper spread figure)


def _extra_copper(fe_name, run):
    fe = FE(FE_DIR / fe_name)
    net = Network(NETWORK / run, fe.xy, fe.tri)
    t_n, g_n, jumps = net.history()
    return fe, net, t_n, g_n, jumps


def fig_copper_extra_curves():
    """Crack measure Gamma against the temperature drop for the 6.5 % and 8 %
    specimens, FE jump steps shaded, up to just after the last deep Ritz jump."""
    fig = new_figure(190, 66)
    panels = (axes_mm(fig, 17, 11, 70, 44), axes_mm(fig, 113, 11, 70, 44))
    record = {}
    for ax, (fe_name, run, label) in zip(panels, EXTRA_COPPER):
        fe, net, t_n, g_n, jumps = _extra_copper(fe_name, run)
        t_end = jumps[-1][1]
        sel = fe.t <= t_end + 0.003
        keep = t_n <= t_end + 1e-12
        for t0, t1, *_r in fe.jumps():
            if t1 <= t_end + 0.003:
                ax.axvspan(200 * t0, 200 * t1, color=LIGHT, alpha=0.8, lw=0, zorder=0)
        # Gamma = 0 before nucleation: floor 1e-3 um for the log axis; the lower
        # axis limit sits below the floor, so that no curve runs on the frame
        # (frame), and the curves are cut to the
        # shown temperature range (axes clipping would leave the paths in the PDF)
        x_win = (40.0, 200 * t_end + 6)
        solver_curve(ax, 200 * t_n[keep], np.maximum(g_n[keep], 1e-3), GAMMA_NN, "nn", window=x_win)
        solver_curve(ax, 200 * fe.t[sel], np.maximum(fe.gamma[sel], 1e-3), FE_COLOUR, "fe", window=x_win)
        ax.set_yscale("log")
        ax.tick_params(axis="y", labelsize=7.5)   # exponents of 10^k: 0.7 x 7.5 = 5.25 pt >= 5 pt
        ax.set_ylim(4e-4, 40)
        ax.set_xlim(*x_win)
        ax.set_xlabel(tr(r"Temperature drop $\Delta T$ (K)", r"温降 $\Delta T$（$\mathrm{K}$）"))
        # the paper calls Gamma_h the comparison functional (Section 2)
        ax.set_ylabel(tr(r"Comparison functional $\Gamma_h$ (µm)", r"比较泛函 $\Gamma_h$（µm）"))
        ax.text(0.03, 0.95, tr("Porosity %s" % label[0], "孔隙率 %s" % label[1]), transform=ax.transAxes,
                ha="left", va="top", fontsize=7.5)
        boxed(ax)
        record[run] = {"fe_jumps": fe.jumps(), "deep_ritz_jumps": jumps, "t_end_deep_ritz": float(t_end)}
    panels[1].legend([solver_handle(GAMMA_NN, "nn"), solver_handle(FE_COLOUR, "fe")],
                     [r"$\Gamma_{\theta}$", r"$\Gamma_{\mathrm{FE}}$"], loc="lower right", handlelength=2.6,
                     fontsize=LEGEND_SIZE, handler_map={tuple: HandlerTuple(ndivide=None)})
    for ax, letter in zip(panels, "ab"):
        panel_label(ax, letter)
    finish(fig, "case_copper_extra_curves", list(panels), ["a", "b"], [["a", "b"]], None,
           json.loads(json.dumps(record, default=float)))


def fig_copper_extra_fields():
    """Phase field just after the last crack jump of the 6.5 % and 8 % specimens
    (FE: end of its last jump step; deep Ritz: end of its last jump step)."""
    columns, record = [], {}
    for fe_name, run, label in EXTRA_COPPER:
        fe, net, _t, _g, jumps = _extra_copper(fe_name, run)
        t_fe = fe.jumps()[-1][1]
        t_nn = jumps[-1][1]
        j, s = fe.column(t_fe), net.step_at(t_nn)
        # Use the FE event endpoint for the column heading; both actual times
        # remain in the record and manuscript caption.
        col = alpha_column(fe.d_vert[:, j].astype(float), net.vertex_alpha(s),
                           tr(r"Porosity %s,  $\Delta T = %.1f$ K" % (label[0], 200 * t_fe),
                              r"孔隙率 %s，$\Delta T = %.1f$ $\mathrm{K}$" % (label[1], 200 * t_fe)))
        col.update(xy=um(fe.xy), tri=fe.tri, header_times=prf.LANG == "en")
        columns.append(col)
        record[run] = {"t_fe": float(t_fe), "t_deep_ritz": float(t_nn), "delta_T_fe_K": 200 * float(t_fe),
                       "delta_T_deep_ritz_K": 200 * float(t_nn)}
    width, height = grid_size(2, 42.0, GRID_LEFT, gy=5.0, top_extra=2.8)
    fig = new_figure(width, height + 5.0)
    axes, ids, info = field_grid(fig, None, None, columns, GRID_LEFT, 10.0, 42.0, 5.0, "abcdef", porous=True)
    for run, col_info in zip(record, info):
        record[run].update(col_info)
    finish(fig, "case_copper_extra_fields", axes, ids, [ids[0:2], ids[2:4], ids[4:6]], [ids[0::2], ids[1::2]],
           json.loads(json.dumps(record, default=float)))


# ------------------------------------------------ public code of Manav et al. ----

# The paired stopping-rule study in the public L-panel code of Manav et al.
# (2024): two networks 8 x 200, AT2, the same eight random seeds, only the
# stopping rule switched.  Step logs: public_code/<rule>/seed<k>/step_log.csv.
PUBLIC = (("ours", "present_rule", "#0072B2", "s",
           (r"Present rule", r"本文判据")),
          ("phase", "fixed_point", INK, "o",
           (r"Phase-field change $\leq 10^{-3}$", r"相场变化 $\leq 10^{-3}$")),
          ("loss_5e-7", "loss_5e-7", "#E69F00", "^",
           (r"Loss plateau $5\times10^{-7}$ (code)", r"损失平台 $5\times10^{-7}$（代码）")),
          ("loss_5e-6", "loss_5e-6", "#CC79A7", "D",
           (r"Loss plateau $5\times10^{-6}$ (article)", r"损失平台 $5\times10^{-6}$（论文）")))


# Finite element solution of the public code's discrete L-panel (alternation to
# a largest nodal change below 1e-6): nucleation at U_p = 0.62.
PUBLIC_FE = paper_data.PUBLIC / "fe_reference.csv"


def public_logs():
    """Step logs of the study: {(seed, rule): dict of arrays disp, epochs,
    alpha_max, delta_max}, one record per load step (resumed runs repeat steps:
    the first record is kept)."""
    out = {}
    for seed in range(1, 9):
        for rule, folder, _c, _m, _l in PUBLIC:
            first = {}
            for r in prf.read_csv(paper_data.PUBLIC / folder / ("seed%d" % seed) / "step_log.csv"):
                first.setdefault(int(r["step"]), r)
            rows = [first[k] for k in sorted(first)]
            out[(seed, rule)] = {key: np.array([float(r[key]) for r in rows])
                                 for key in ("disp", "epochs", "alpha_max", "delta_max")}
    return out


def nucleation_index(log):
    """First load step with alpha_max >= 0.99 (the nucleation definition of the study)."""
    return int(np.flatnonzero(log["alpha_max"] >= 0.99)[0])


def fig_public_stopping():
    """Public L-panel code of Manav et al. (2024), eight random seeds, four
    stopping rules (drawn from the step logs):
      (a) largest phase-field value against the prescribed displacement U_p,
          one line per seed, the nucleation step (first alpha_max >= 0.99) marked;
      (b) training epochs per load step, median over the seeds with their range:
          the loss-plateau rules end the steps before nucleation after 10-100
          times fewer epochs, while the phase field still changes;
      (c) U_p at nucleation per seed."""
    logs = public_logs()
    fig = new_figure(190, 77)
    a = axes_mm(fig, 15, 11, 48, 44)
    b = axes_mm(fig, 78, 11, 48, 44)
    c = axes_mm(fig, 141, 11, 48, 44)
    x_range = (0.45, 0.76)
    record = {}
    for rule, _s, colour, marker, _label in PUBLIC:
        nucl = []
        for seed in range(1, 9):
            log = logs[(seed, rule)]
            keep = (log["disp"] >= x_range[0] - 1e-9) & (log["disp"] <= x_range[1] + 1e-9)
            a.plot(log["disp"][keep], log["alpha_max"][keep], color=colour, lw=0.8, alpha=0.75, zorder=2)
            k = nucleation_index(log)
            a.plot([log["disp"][k]], [log["alpha_max"][k]], color=colour, marker=marker, ms=3.4, mfc="white",
                   mew=0.8, ls="none", zorder=4)
            nucl.append((seed, float(log["disp"][k]), int(k)))
        # (b): median and range over the seeds at each load step (the same step grid for all seeds)
        disp = logs[(1, rule)]["disp"]
        stack = []
        for seed in range(1, 9):
            log = logs[(seed, rule)]
            n = min(len(disp), len(log["disp"]))
            if not np.allclose(log["disp"][:n], disp[:n]):
                raise ValueError("step grids differ between seeds (%s)" % rule)
            stack.append(np.pad(log["epochs"][:n], (0, len(disp) - n), constant_values=np.nan))
        stack = np.array(stack)
        keep = (disp >= x_range[0] - 1e-9) & (disp <= x_range[1] + 1e-9)
        med = np.nanmedian(stack[:, keep], axis=0)
        lo, hi = np.nanmin(stack[:, keep], axis=0), np.nanmax(stack[:, keep], axis=0)
        b.fill_between(disp[keep], lo, hi, color=colour, alpha=0.15, lw=0, zorder=1)
        b.plot(disp[keep], med, color=colour, lw=1.1, marker=marker, ms=2.8, mfc="white", mew=0.7, zorder=3)
        # (c)
        seeds = np.array([s for s, _u, _k in nucl])
        u_n = np.array([u for _s, u, _k in nucl])
        c.plot(seeds, u_n, color=colour, marker=marker, ms=3.6, mfc="white", mew=0.8, ls="none", zorder=3)
        c.plot([0.6, 8.4], [u_n.mean()] * 2, color=colour, lw=0.8, ls=(0, (3, 2)), zorder=2)
        before = [logs[(s, rule)]["epochs"][k - 4:k] for s, _u, k in nucl]
        record[rule] = {"nucleation_U_p": dict((int(s), u) for s, u, _k in nucl),
                        "mean": float(u_n.mean()), "sample_sd": float(u_n.std(ddof=1)),
                        "epochs_four_steps_before_nucleation_median": float(np.median(np.concatenate(before))),
                        "epochs_nucleation_step_median": float(np.median(
                            [logs[(s, rule)]["epochs"][k] for s, _u, k in nucl]))}
    fe_rows = prf.read_csv(PUBLIC_FE)
    fe_u = np.array([float(r["disp"]) for r in fe_rows])
    fe_a = np.minimum(np.array([float(r["alpha_max"]) for r in fe_rows]), 1.0)   # the public functional has no upper bound (1.024 after nucleation)
    keep = (fe_u >= x_range[0] - 1e-9) & (fe_u <= x_range[1] + 1e-9)
    a.plot(fe_u[keep], fe_a[keep], color="#7f7f7f", zorder=5, **FE_LINE)
    fe_nucl = float(fe_u[int(np.flatnonzero(fe_a >= 0.99)[0])])
    c.axhline(fe_nucl, color="#7f7f7f", zorder=1, **FE_LINE)
    record["finite_element"] = {"nucleation_U_p": fe_nucl, "source": "public_code/fe_reference.csv"}
    a.axhline(0.99, color=MUTED, lw=0.6, ls=(0, (1, 2)), zorder=1)
    frame(a, x_range, (0.0, 1.0), right=0.0, top=0.06, bottom=0.03)
    a.set_ylabel(tr(r"Largest phase field $\alpha_{\max}$", r"相场最大值 $\alpha_{\max}$"))
    b.set_yscale("log")
    b.tick_params(axis="y", labelsize=7.5)        # exponents of 10^k: 0.7 x 7.5 = 5.25 pt >= 5 pt
    b.set_xlim(*x_range)
    b.set_ylabel(tr("Training epochs per load step", "每个载荷步的训练轮数"))
    for ax in (a, b):
        ax.set_xlabel(tr(r"Prescribed displacement $U_p$", r"加载位移 $U_p$"))
    c.set_xlim(0.4, 8.6)
    c.set_xticks(range(1, 9))
    c.set_xlabel(tr("Random seed", "随机种子"))
    c.set_ylabel(tr(r"$U_p$ at nucleation", r"萌生时的 $U_p$"))
    for ax, letter in ((a, "a"), (b, "b"), (c, "c")):
        boxed(ax)
        panel_label(ax, letter)
    c.tick_params(axis="x", which="minor", bottom=False, top=False)
    handles = [Line2D([], [], color=colour, lw=1.0, marker=marker, ms=3.4, mfc="white", mew=0.8)
               for _r, _s, colour, marker, _l in PUBLIC] + [Line2D([], [], color="#7f7f7f", **FE_LINE)]
    # one legend above the three panels (inside (a) it hid part of the curves)
    fig.legend(handles, [tr(*label) for *_x, label in PUBLIC] + [tr("Finite element", "有限元")],
               loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=LEGEND_SIZE, handlelength=1.8, columnspacing=1.8, frameon=False)
    finish(fig, "case_public_stopping", [a, b, c], ["a", "b", "c"], [["a", "b", "c"]], None,
           {"rules": record, "nucleation_definition": "first load step with alpha_max >= 0.99",
            "sources": "public_code/<rule>/seed<k>/step_log.csv"})


# ------------------------------------------ network vs microstructure spread ----

# porosity, microstructure, further FE microstructures, network runs
# (initializations 1-3 of the 5 % specimen: network seeds 13, 17, 29), the run
# drawn in the curve panel
SPREAD = (("5", "gen_p050_s1", range(101, 108), [NETWORK / "gen_p050_s1_seed13", NETWORK / "gen_p050_s1_seed17",
                                                  NETWORK / "gen_p050_s1_seed29"], 1),
          ("6.5", "gen_p065_s2", range(201, 208), [NETWORK / "gen_p065_s2_seed13"], 0),
          ("8", "gen_p080_s3", range(301, 308), [NETWORK / "gen_p080_s3_seed13"], 0))
INIT_MARKERS = ("o", "^", "D")
INIT_COLOURS = ("#0072B2", "#E69F00", "#CC79A7")


def main_crack_drop(t, gamma):
    """Temperature drop (K, 200 K/s) at the end of the step with the largest
    one-step increase of Gamma (the main-crack formation)."""
    t, gamma = np.asarray(t, float), np.asarray(gamma, float)
    return float(200.0 * t[1:][int(np.argmax(np.diff(gamma)))])


def fig_copper_spread():
    """Network initialization against microstructure: (a-c) Gamma against
    the temperature drop for the FE
    reference on eight microstructures per porosity (grey; the microstructure
    of the deep Ritz runs dashed black) and the deep Ritz run on that
    microstructure (open circles at its stored steps; 5 %: initialization 2,
    seed 17, as in the field maps); (d) temperature drop at main-crack
    formation: FE on the eight microstructures, the deep Ritz runs (5 %: the
    three initializations, seeds 13 / 17 / 29, drawn one above the other)."""
    fig = new_figure(190, 128)
    panels = [axes_mm(fig, 16, 68, 72, 42), axes_mm(fig, 112, 68, 72, 42),
              axes_mm(fig, 16, 11, 72, 42), axes_mm(fig, 112, 11, 72, 42)]
    d = panels[3]
    x_range = (100.0, 215.0)
    record = {}
    for row, (label, base, samples, runs, shown) in enumerate(SPREAD):
        ax = panels[row]
        dirs = [FE_DIR / base] + [paper_data.FE_MICRO / ("%s_s%d" % (base.rsplit("_s", 1)[0], s)) for s in samples]
        drops = []
        for i, directory in enumerate(dirs):
            rows = prf.read_csv(directory / "chain.csv")
            t = np.array([float(r["t"]) for r in rows])
            g = np.array([float(r["Gamma_um"]) for r in rows])
            drops.append(main_crack_drop(t, g))
            keep = (200 * t >= x_range[0]) & (200 * t <= x_range[1])
            if i == 0:
                # tagged for place_markers: open squares on the FE curve, as in every
                # curve figure
                line = ax.plot(200 * t[keep], g[keep], color=INK, zorder=3, **FE_LINE)[0]
                line.solver_tag = ("fe", np.ones(int(keep.sum()), dtype=bool), 1.0)
            else:
                ax.plot(200 * t[keep], g[keep], color="#a6a6a6", lw=0.8, zorder=1)
        fe = FE(dirs[0])
        nn_drops = []
        for k, run in enumerate(runs):
            net = Network(run, fe.xy, fe.tri)
            t_n, g_n, jumps = net.history()
            if not (run / "fields").exists():         # run with selected steps only
                # stored steps only: the main crack is the stored jump with the largest Gamma increase
                main = max(jumps, key=lambda jp: jp[4] - jp[3])
                nn_drops.append(200.0 * main[1])
            else:
                nn_drops.append(main_crack_drop(t_n, g_n))
            if k == shown:
                # the run of the curve panel keeps the marker of its initialization in (d)
                keep = (200 * t_n >= x_range[0]) & (200 * t_n <= x_range[1])
                # solid line in the initialization colour under the markers of the
                # stored steps (deep Ritz = coloured solid line, no step markers)
                ax.plot(200 * t_n[keep], g_n[keep], color=INIT_COLOURS[k], lw=1.5, zorder=2)
        frame(ax, x_range, (0.0, 14.5), right=0.0, top=0.04)
        ax.set_xlabel(tr(r"Temperature drop $\Delta T$ (K)", r"温降 $\Delta T$（$\mathrm{K}$）"))
        # the paper calls Gamma_h the comparison functional (Section 2)
        ax.set_ylabel(tr(r"Comparison functional $\Gamma_h$ (µm)", r"比较泛函 $\Gamma_h$（µm）"))
        ax.text(0.04, 0.93, tr("Porosity %s%%" % label, "孔隙率 %s%%" % label), transform=ax.transAxes, ha="left",
                va="top", fontsize=7.5)
        boxed(ax)
        # (d): one row per porosity
        y = 2 - row
        d.plot(drops[1:], [y] * 7, ls="none", marker="o", ms=3.2, color="#a6a6a6", zorder=2)
        d.plot([drops[0]], [y], ls="none", marker="s", ms=3.6, mfc="white", mec=INK, mew=0.9, zorder=3)
        offsets = (0.0,) if len(nn_drops) == 1 else (0.22, 0.0, -0.22)
        for k, (drop, dy) in enumerate(zip(nn_drops, offsets)):
            d.plot([drop], [y + dy + 0.0], ls="none", marker=INIT_MARKERS[k], ms=3.6, mfc="white",
                   mec=INIT_COLOURS[k], mew=0.9, zorder=4)
        m, sd = float(np.mean(drops)), float(np.std(drops, ddof=1))
        d.errorbar([m], [y - 0.36], xerr=[[sd], [sd]], fmt="|", color=MUTED, ms=5, elinewidth=0.8, capsize=0, zorder=1)
        record[label] = {"fe_drops_K": drops, "fe_mean_K": m, "fe_sample_sd_K": sd, "deep_ritz_drops_K": nn_drops,
                         "fe_on_run_microstructure_K": drops[0]}
    d.set_yticks([2, 1, 0])
    d.set_yticklabels(["5%", "6.5%", "8%"])
    d.set_ylim(-0.7, 2.6)
    d.set_xlim(150, 212)
    d.set_xlabel(tr(r"$\Delta T$ at main-crack formation (K)", r"主裂纹形成时的温降 $\Delta T$（$\mathrm{K}$）"))
    d.set_ylabel(tr("Porosity", "孔隙率"))
    boxed(d)
    d.tick_params(axis="y", which="minor", left=False, right=False)
    handles = [Line2D([], [], color="#a6a6a6", lw=0.8, marker="o", ms=3.2),
               Line2D([], [], color=INK, **FE_LINE),
               # initializations 1 and 2 have curves in (a)-(c), 3 only a marker in (d)
               Line2D([], [], color=INIT_COLOURS[0], lw=1.2, marker="o", ms=3.4, mfc="white",
                      mec=INIT_COLOURS[0], mew=0.9),
               Line2D([], [], color=INIT_COLOURS[1], lw=1.2, marker="^", ms=3.4, mfc="white",
                      mec=INIT_COLOURS[1], mew=0.9),
               Line2D([], [], ls="none", marker="D", ms=3.2, mfc="white", mec=INIT_COLOURS[2], mew=0.9),
               Line2D([], [], color=MUTED, lw=0.8, marker="|", ms=5)]
    labels = [tr("FE, other microstructures", "有限元，其他微结构"),
              tr("FE, microstructure of the runs", "有限元，计算所用微结构"),
              tr("Deep Ritz, initialization 1", "深度 $\\mathrm{Ritz}$，初始化 1"),
              tr("Deep Ritz, initialization 2", "深度 $\\mathrm{Ritz}$，初始化 2"),
              tr("Deep Ritz, initialization 3", "深度 $\\mathrm{Ritz}$，初始化 3"),
              tr("FE mean ± sample s.d.", "有限元均值 ± 样本标准差")]
    # one legend for the four panels, above them
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=6.5,
               handlelength=2.0, columnspacing=1.6, frameon=False)
    for ax, letter in zip(panels, "abcd"):
        panel_label(ax, letter)
    finish(fig, "case_copper_spread", panels, list("abcd"), [["a", "b"], ["c", "d"]], [["a", "c"], ["b", "d"]],
           {"porosities": record, "main_crack_definition": "step end of the largest one-step Gamma increase, "
                                                           "Delta T = 200 K/s * t",
            "initializations_5pc": {"1": "seed 13", "2": "seed 17", "3": "seed 29"}})


# ------------------------------------------------ stopping-rule components ----

REPLAY = paper_data.ANALYSIS / "stopping_rule_variants_replay.json"
FE_REPLAY_SHEAR = paper_data.ANALYSIS / "fe_replay_sen_shear_jump.json"
# Rule variants of the same-trajectory replay: what each component of the
# stopping rule does in the event steps.
# Each variant in its own form:
#   S3P     the rule without the trend test; it keeps the plain confirmation of
#           the full rule, approximated by the condition holding on four
#           consecutive logged alternations;
#   M1e-03, M1e-04  a single threshold on the largest nodal change of one
#           alternation, stopping where it is first met (no confirmation), the
#           form of the field-change rules in the literature.
# Colours: Okabe-Ito vermilion, orange, sky blue (palette_check.py: every pair
# with the deep Ritz blue and with black >= 18.9 OKLab x 100 under normal,
# protan, deutan and tritan vision; vermilion-orange 13.1 deutan, told apart by
# the marker shape as well).
RULES = (("S3P", "#D55E00", "D", ("Without trend test", "去掉趋势检验")),
         ("M1e-03", "#E69F00", "v", (r"Single threshold $10^{-3}$", r"单一阈值 $10^{-3}$")),
         ("M1e-04", "#56B4E9", "^", (r"Single threshold $10^{-4}$", r"单一阈值 $10^{-4}$")))
# the 17 crack-event steps of the paper runs (15 events, copper 5 % with three initializations) (step with I_max > 0.3), top to bottom
EVENT_ROWS = (("tension", 44, ("Tension 44", "拉伸 44")), ("tension", 47, ("Tension 47", "拉伸 47")),
              ("tension", 48, ("Tension 48", "拉伸 48")), ("tension", 51, ("Tension 51", "拉伸 51")),
              ("shear", 64, ("Shear 64", "剪切 64")), ("shear", 177, ("Shear 177", "剪切 177")),
              ("shear", 178, ("Shear 178", "剪切 178")),
              ("shock", 149, ("Shock 149", "热冲击 149")), ("shock", 150, ("Shock 150", "热冲击 150")),
              ("copper5_init1_seed13", 34, ("Copper 5% (1) 34", "铜 5%（1）34")),
              ("copper5_init2_seed17", 34, ("Copper 5% (2) 34", "铜 5%（2）34")),
              ("copper5_init3_seed29", 34, ("Copper 5% (3) 34", "铜 5%（3）34")),
              ("copper6.5", 34, ("Copper 6.5% 34", "铜 6.5% 34")),
              ("copper8", 28, ("Copper 8% 28", "铜 8% 28")), ("copper8", 35, ("Copper 8% 35", "铜 8% 35")),
              ("copper8", 61, ("Copper 8% 61", "铜 8% 61")),
              ("lpanel", 33, ("L-panel 33", "L 形板 33")))
EVENT_GROUP_ENDS = (3, 6, 8, 11, 12, 15)      # row indices after which a new case begins
ACCEPT_MARK = dict(marker="*", ms=6.5, color=prf.DR, mec=prf.DR, ls="none")


def _rule_stop(record, key):
    """(alternation counted from 1, I_max, before_full) of a rule variant in one
    event step; before_full = it stops before the full rule's first candidate,
    up to which the logged trajectory is the variant's own (exact there).
    None when the variant is not met in the logged alternations."""
    alt = record.get(key + "_alt")
    if alt is None:
        return None
    return int(alt) + 1, float(record[key + "_inc"]), int(alt) < int(record["full_alt"])


def fig_stopping_components():
    """What the components of the stopping rule do in the crack-event steps.

    (a), (b) The shear jump step (step 64, (0.5200, 0.5225] s): the largest
    damage increment of the step I_max and the largest update of one
    alternation delta_max against the alternation, for the deep Ritz run and
    for the FE reference's own alternations in its step 64, the same load
    interval (replayed from the FE state of step 63, bitwise equal to the
    chain: analysis/fe_replay_sen_shear_jump.json; plain alternation,
    976 alternations to |delta| < 1e-6).  The markers give where the rule
    variants stop on the deep Ritz trajectory; the star the accepted state of
    the full rule.  Horizontal lines in (b): the absolute tolerance tol_max of
    the rule and the two single thresholds.
    (c) All 15 event steps: I_max where each variant stops, divided by the
    accepted I_max of the full rule.  Filled: the variant stops before the
    full rule's first candidate (exact on the logged trajectory).  Open, at 1:
    the variant does not stop before it.
    Data: stopping_rule_variants_replay.json (keys <rule>_alt/_inc, full_alt,
    inc_final), am_iterations.csv of the shear run."""
    replay = json.loads(REPLAY.read_text(encoding="utf-8"))
    rows = [r for r in prf.read_csv(SHEAR_S13 / "am_iterations.csv") if int(r["step"]) == 64]
    rows.sort(key=lambda r: int(r["iteration"]))
    count = np.array([int(r["iteration"]) for r in rows]) + 1          # alternations counted from 1
    inc = np.array([float(r["inc_max"]) for r in rows])
    delta = np.array([float(r["delta_max"]) for r in rows])          # NaN at the first alternation
    restart = [int(r["iteration"]) + 1 for r in rows if r["mechanics_jump_reinit"] in ("1", "1.0", "True")]
    hist = json.loads(FE_REPLAY_SHEAR.read_text(encoding="utf-8"))["steps"][0]["hist"]
    count_fe = np.array([h["it"] for h in hist]) + 1
    inc_fe = np.array([h["inc_max"] for h in hist])
    delta_fe = np.array([h["delta_max"] for h in hist])
    shear = next(r for r in replay["shear"] if r["step"] == 64)

    fig = new_figure(190, 94)
    a = axes_mm(fig, 16, 49, 82, 26)
    b = axes_mm(fig, 16, 12, 82, 26)
    c = axes_mm(fig, 131, 12, 54, 63)
    x_range = (0.0, 1000.0)
    # (a) largest increment of the step
    solver_curve(a, count, inc, prf.DR, "nn")
    solver_curve(a, count_fe, inc_fe, FE_COLOUR, "fe")
    frame(a, x_range, (0.0, 0.6), right=0.0, top=0.06, bottom=0.04)
    a.tick_params(labelbottom=False)
    a.set_ylabel(tr(r"Increment $I_{\max}$", r"增量 $I_{\max}$"))
    # case label in the lower right, which both curves leave free after the jump
    # (upper left: the Chinese label reached the FE curve)
    a.text(0.97, 0.1, tr("Shear, jump step 64", "剪切突跳步（第 64 步）"), transform=a.transAxes, ha="right",
           va="bottom", fontsize=7.5)
    # (b) largest update of one alternation, log scale, with the tolerances.
    # Left out: the first alternation (no previous iterate, NaN) and the
    # mechanics-restart alternation, which the solver logs with delta = 0.
    moving = np.isfinite(delta) & (delta > 0.0)
    solver_curve(b, count[moving], delta[moving], prf.DR, "nn")
    solver_curve(b, count_fe, delta_fe, FE_COLOUR, "fe")
    b.set_yscale("log")
    b.set_xlim(a.get_xlim())
    b.set_ylim(4e-7, 4e-2)
    for value, label, above in ((2.580195665359497e-3, r"$\mathrm{tol}_{\max}$", True),
                                (1e-3, r"$10^{-3}$", False), (1e-4, r"$10^{-4}$", False)):
        b.axhline(value, color=MUTED, lw=0.6, ls=(0, (1.0, 1.5)), zorder=1)
        # 7.2 pt, so that the sub- and superscripts keep 5 pt
        b.text(985.0, value * (1.3 if above else 0.77), label, ha="right", va="bottom" if above else "top",
               fontsize=7.2, color=MUTED)
    b.tick_params(axis="y", which="major", labelsize=7.5)     # 10^-k ticks: superscripts 5.25 pt
    b.set_xlabel(tr("Alternation", "交替次数"))
    b.set_ylabel(tr(r"Update $\delta_{\max}$", r"更新量 $\delta_{\max}$"))
    # stop positions of the variants on the deep Ritz trajectory, accepted state
    stops = {}
    for key, colour, marker, _label in RULES:
        n, i_stop, _before = _rule_stop(shear, key)
        stops[key] = {"alternation": n, "I_max": i_stop, "delta_max": float(delta[n - 1])}
        a.plot([n], [i_stop], marker=marker, color=colour, mec=colour, ms=4.2, ls="none", zorder=6)
        b.plot([n], [delta[n - 1]], marker=marker, color=colour, mec=colour, ms=4.2, ls="none", zorder=6)
    a.plot([count[-1]], [inc[-1]], zorder=6, **ACCEPT_MARK)
    for ax in (a, b):
        boxed(ax)
    # (c) all event steps
    n_rows = len(EVENT_ROWS)
    summary = []
    for i, (case, step, names) in enumerate(EVENT_ROWS):
        record = next(r for r in replay[case] if r["step"] == step)
        y = n_rows - 1 - i
        entry = {"case": case, "step": step, "accepted_I_max": record["inc_final"],
                 "full_rule_first_candidate": int(record["full_alt"]) + 1}
        for j, (key, colour, marker, _label) in enumerate(RULES):
            stop = _rule_stop(record, key)
            yy = y + 0.25 * (1 - j)
            if stop is not None and stop[2]:
                frac = stop[1] / record["inc_final"]
                c.plot([frac], [yy], marker=marker, color=colour, mec=colour, ms=3.8, ls="none", zorder=4)
                entry[key] = {"alternation": stop[0], "I_max": stop[1], "fraction": frac}
            else:
                c.plot([1.0], [yy], marker=marker, color=colour, mec=colour, mfc="white", mew=0.8, ms=3.8,
                       ls="none", zorder=4)
                entry[key] = {"no_stop_before_full_rule": True,
                              "first_met": None if stop is None else stop[0]}
        summary.append(entry)
    c.axvline(1.0, color=MUTED, lw=0.6, zorder=1)
    for end in EVENT_GROUP_ENDS:
        c.axhline(n_rows - 1 - end - 0.5, color=LIGHT, lw=0.6, zorder=0)
    c.set_xlim(-0.04, 1.1)
    c.set_ylim(-0.6, n_rows - 0.4)
    c.set_yticks(range(n_rows))
    c.set_yticklabels([tr(*names) for _c, _s, names in reversed(EVENT_ROWS)], fontsize=6.5)
    c.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    c.set_xlabel(tr(r"Stop $I_{\max}$ / accepted $I_{\max}$", r"停止时 $I_{\max}$ / 接受时 $I_{\max}$"))
    boxed(c, minor=False)
    c.tick_params(axis="y", which="both", length=0, right=False)
    # one legend above the panels: solutions and accepted state, then the variants
    accepted = Line2D([], [], **ACCEPT_MARK)
    handles, labels = [], []
    for first, second in ((solver_handle(FE_COLOUR, "fe"), RULES[0]), (solver_handle(prf.DR, "nn"), RULES[1]),
                          (accepted, RULES[2])):
        handles.append(first)
        _k, colour, marker, names = second
        handles.append(Line2D([], [], marker=marker, color=colour, mec=colour, ms=4.2, ls="none"))
        labels.extend([None, tr(*names)])
    labels[0] = tr("FE", "有限元")
    labels[2] = tr("Deep Ritz", "深度 $\\mathrm{Ritz}$")
    labels[4] = tr("Accepted, full rule", "完整判据接受")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=LEGEND_SIZE,
               handlelength=2.4, columnspacing=2.0, handletextpad=0.5, labelspacing=0.35, frameon=False,
               handler_map={tuple: HandlerTuple(ndivide=None)})
    for ax, letter in ((a, "a"), (b, "b"), (c, "c")):
        panel_label(ax, letter)
    finish(fig, "case_stopping_components", [a, b, c], ["a", "b", "c"], None, [["a", "b"]],
           {"shear_step64": {"deep_ritz_alternations": int(count[-1]), "deep_ritz_restart": restart,
                             "deep_ritz_accepted_I_max": float(inc[-1]),
                             "fe_alternations": int(count_fe[-1]), "fe_I_max": float(inc_fe[-1]),
                             "variant_stops": stops},
            "events": summary,
            "definitions": {"S3P": "rule without the trend test, confirmation approximated by four consecutive "
                                   "logged alternations",
                            "M1e-03/M1e-04": "single threshold on max nodal change of one alternation, first "
                                             "alternation that meets it (no confirmation)",
                            "filled": "stops before the full rule's first candidate (exact on the logged "
                                      "trajectory); fraction = I_max at the stop / accepted I_max",
                            "open": "does not stop before the full rule's first candidate"}})


FIGURES = {"case_tension_curves": fig_tension_curves, "case_tension_phase": fig_tension_phase,
           "case_shear_curves": fig_shear_curves, "case_shear_phase": fig_shear_phase,
           "case_shear_fields": fig_shear_fields,
           "case_shock_curves": fig_shock_curves, "case_shock_fields": fig_shock_fields,
           "case_lpanel_curves": fig_lpanel_curves, "case_lpanel_phase": fig_lpanel_phase,
           "case_public_stopping": fig_public_stopping,
           "case_copper_curves": fig_copper_curves, "case_copper_fields": fig_copper_fields,
           "case_copper_spread": fig_copper_spread,
           "case_copper_extra_curves": fig_copper_extra_curves, "case_copper_extra_fields": fig_copper_extra_fields,
           "case_stopping_components": fig_stopping_components}


def main():
    names = sys.argv[1:] or list(FIGURES)
    for name in names:
        for lang in ("en", "zh"):
            prf.LANG = lang
            prf.style()
            FIGURES[name]()
        print("drew", name, flush=True)


if __name__ == "__main__":
    main()

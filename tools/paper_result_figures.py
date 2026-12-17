"""Shared helpers of the figure scripts of the article (tools/paper_case_figures.py,
tools/paper_figure_instability.py): typography, readers of the finite element
reference chains and of the deep Ritz runs in the data record, layout in
millimetres and saving.  Every figure is written twice, with English labels
(fig_<name>.pdf) and with Chinese labels (fig_<name>_zh.pdf); the numbers
shown in a figure go to preview/fig_<name>.json (paths in tools/paper_data.py).

Conventions:
  - FE reference and deep Ritz solution are compared on the same mesh.  Field
    maps use vertex values (P1 part of the phase field, d_vert of the FE chain)
    and the geometric boundary drawn on top
    (tools/fe_compare_figure.boundary_segments).
  - The comparison functional Gamma_h is the P1 functional of the FE chain
    (verification.comsol.crack_length) applied to the vertex damage of both
    solutions; the FE values are those of chain.csv.
  - A crack event is a load step whose largest nodal phase-field increment
    (P2 dofs) reaches 0.3.
  - Colours: Okabe-Ito; every pair used in one figure differs by at least 8
    OKLab x 100 under simulated protan, deutan and tritan vision.
"""

import csv
import json
import logging
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.tri import LinearTriInterpolator, Triangulation  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from tools.fe_compare_figure import boundary_segments  # noqa: E402
from verification import comsol  # noqa: E402

from tools import paper_data  # noqa: E402

OUT_PDF = paper_data.FIGURE_DIR
OUT_PREVIEW = paper_data.PREVIEW_DIR

INK, MUTED, LIGHT = "#1a1a1a", "#666666", "#d4d4d4"
DR = "#0072B2"                                   # deep Ritz solution
C_ORANGE, C_GREEN, C_PURPLE = "#D55E00", "#009E73", "#CC79A7"
INIT_COLORS = (DR, C_ORANGE, C_GREEN)            # network initializations 1-3
INIT_MARKERS = ("o", "s", "^")
MM = 1.0 / 25.4
# Print size.  The full-width layouts are drawn in a 190 mm frame (the
# double-column width of Elsevier journals) and included at the text width
# of the manuscript (165.9 mm).  The layout is scaled to that width, so that
# fonts, line widths and marker sizes keep their point sizes: the sizes set
# in the code are the printed sizes.
TEXT_WIDTH_MM = 165.9
LAYOUT_FRAME_MM = 190.0
PRINT_SCALE = TEXT_WIDTH_MM / LAYOUT_FRAME_MM
JUMP_THRESHOLD = 0.3
LANG = "en"


def tr(en, zh):
    """Label in the language of the figure being drawn."""
    return zh if LANG == "zh" else en


def style():
    """Typography: Times New Roman with STIX math.  Chinese figures put SimSun
    first, because mathtext renders the plain text of a label that contains
    math with the first family only (no glyph fallback); Latin words and units
    in Chinese labels are therefore written as $\\mathrm{...}$, and tick labels
    are set to Times New Roman in save()."""
    plt.rcParams.update({
        "font.family": ["Times New Roman"] if LANG == "en" else ["SimSun", "Times New Roman"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "out",
        "ytick.direction": "out", "axes.edgecolor": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "legend.handlelength": 1.8, "pdf.fonttype": 42, "savefig.dpi": 400,
        "lines.linewidth": 1.1, "lines.markersize": 3.5})


# ------------------------------------------------------------------ data ----

def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def config_l0_mm(run_dir):
    """Regularization length l0 (mm) from the run's config.toml."""
    for line in (Path(run_dir) / "config.toml").read_text(encoding="utf-8").splitlines():
        text = line.split("#", 1)[0].strip()
        if text.startswith("l0") and text[2:].lstrip().startswith("="):
            return float(text.split("=", 1)[1])
    raise KeyError("l0")


class FE:
    """FE reference chain: chain.csv and chain_dvert.npz."""

    def __init__(self, directory):
        self.dir = Path(directory)
        self.rows = read_csv(self.dir / "chain.csv")
        with np.load(self.dir / "chain_dvert.npz", allow_pickle=False) as z:
            self.t = z["t"].astype(float)
            self.d_vert = z["d_vert"]
            self.alpha_p2 = z["alpha_p2"]
            self.temperature = z["temperature_K"]
            self.xy = z["xy"].astype(float)
            self.tri = z["tri"]
        self.gamma = np.array([float(r["Gamma_um"]) for r in self.rows])
        self.inc = np.array([float(r["inc_max"]) for r in self.rows])

    def column(self, t, tol=1e-7):
        j = int(np.argmin(np.abs(self.t - t)))
        if abs(self.t[j] - t) > tol * max(1.0, abs(t)):
            raise ValueError("%s has no step end at %r" % (self.dir, t))
        return j

    def jumps(self):
        """(t0, t1, increment, Gamma before, Gamma after) of every crack jump."""
        out = []
        for j in np.flatnonzero(self.inc >= JUMP_THRESHOLD):
            out.append((self.t[j - 1] if j else 0.0, self.t[j], self.inc[j],
                        self.gamma[j - 1] if j else 0.0, self.gamma[j]))
        return out


class Network:
    """Deep Ritz run: steps.csv and the stored phase fields (some runs keep
    every step in fields/step_XXXX.npz, others selected steps in
    fields_key/step_XXXX_alpha_p2.npy)."""

    def __init__(self, directory, mesh_xy_mm, tri):
        self.dir = Path(directory)
        self.rows = read_csv(self.dir / "steps.csv")
        self.t = np.array([float(r["t"]) for r in self.rows])
        self.steps = [int(r["step"]) for r in self.rows]
        self.V = len(mesh_xy_mm)
        area, grad = comsol.p1_operators(mesh_xy_mm / 1e3, tri)
        self._gamma_args = (tri, area, grad, config_l0_mm(self.dir) / 1e3)

    def has(self, step):
        return ((self.dir / "fields" / ("step_%04d.npz" % step)).exists()
                or (self.dir / "fields_key" / ("step_%04d_alpha_p2.npy" % step)).exists())

    def alpha_p2(self, step):
        full = self.dir / "fields" / ("step_%04d.npz" % step)
        if full.exists():
            with np.load(full, allow_pickle=False) as z:
                return z["alpha_p2"].astype(float)
        return np.load(self.dir / "fields_key" / ("step_%04d_alpha_p2.npy" % step),
                       allow_pickle=False).astype(float)

    def temperature(self, step):
        full = self.dir / "fields" / ("step_%04d.npz" % step)
        if full.exists():
            with np.load(full, allow_pickle=False) as z:
                return z["temperature_K"].astype(float)
        return np.load(self.dir / "fields_key" / ("step_%04d_temperature_K.npy" % step),
                       allow_pickle=False).astype(float)

    def vertex_alpha(self, step):
        return self.alpha_p2(step)[:self.V]

    def gamma(self, step):
        tri, area, grad, l0_m = self._gamma_args
        return comsol.crack_length(self.vertex_alpha(step), tri, area, grad, l0_m) * 1e6

    def history(self):
        """(t, Gamma) at every stored step and the crack jumps (consecutive stored steps)."""
        stored = [s for s in self.steps if self.has(s)]
        t_of = dict(zip(self.steps, self.t))
        gam = {s: self.gamma(s) for s in stored}
        jumps = []
        for s in stored:
            if s - 1 in gam:
                inc = float(np.max(self.alpha_p2(s) - self.alpha_p2(s - 1)))
                if inc >= JUMP_THRESHOLD:
                    jumps.append((t_of[s - 1], t_of[s], inc, gam[s - 1], gam[s]))
        return np.array([t_of[s] for s in stored]), np.array([gam[s] for s in stored]), jumps

    def step_at(self, t, tol=1e-9):
        k = int(np.argmin(np.abs(self.t - t)))
        if abs(self.t[k] - t) > tol * max(1.0, abs(t)):
            raise ValueError("%s has no step end at %r" % (self.dir, t))
        return self.steps[k]


# --------------------------------------------------------------- drawing ----

def new_figure(width_mm, height_mm):
    """Figure of width_mm x height_mm in layout millimetres, printed at PRINT_SCALE."""
    return plt.figure(figsize=(width_mm * PRINT_SCALE * MM, height_mm * PRINT_SCALE * MM))


def layout_mm(fig):
    """Figure size in layout millimetres, the coordinate frame of axes_mm."""
    return fig.get_size_inches() / MM / PRINT_SCALE


def axes_mm(fig, left, bottom, width, height):
    """Axes placed in layout millimetres from the lower-left corner of the figure."""
    w, h = layout_mm(fig)
    return fig.add_axes([left / w, bottom / h, width / w, height / h])


def panel_label(ax, letter, dx=-1.0, dy=1.5, field=False):
    """'(a)' at the upper-left corner of the axes (offset in layout mm)."""
    fig = ax.figure
    w, h = layout_mm(fig)
    box = ax.get_position()
    x = box.x0 + (dx - (0.0 if field else 7.0)) / w
    y = box.y1 + dy / h
    fig.text(x, y, "(%s)" % letter, ha="left", va="bottom", fontsize=8, fontfamily="Times New Roman")


def draw_field(ax, xy_um, tri, values, cmap, vmin, vmax, title=None):
    """Vertex field with Gouraud shading, geometric outline, no axes."""
    tri_obj = Triangulation(xy_um[:, 0], xy_um[:, 1], tri)
    image = ax.tripcolor(tri_obj, values, shading="gouraud", cmap=cmap, vmin=vmin, vmax=vmax,
                         rasterized=True)
    ax.add_collection(LineCollection(boundary_segments(xy_um, tri), colors=INK, linewidths=0.45))
    ax.set_xlim(xy_um[:, 0].min(), xy_um[:, 0].max())
    ax.set_ylim(xy_um[:, 1].min(), xy_um[:, 1].max())
    ax.set_aspect("equal")
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=7.5, pad=2.5)
    return image


def scale_bar(ax, length_um, xy_um, color="white", outside=False):
    """Scale bar of a field map: in the lower-left corner (white), or with
    outside=True below the map (black), for maps whose corners hold pores."""
    x0 = xy_um[:, 0].min() + (0.0 if outside else 0.06 * np.ptp(xy_um[:, 0]))
    y0 = xy_um[:, 1].min() + (-0.05 if outside else 0.06) * np.ptp(xy_um[:, 1])
    col = INK if outside else color
    ax.plot([x0, x0 + length_um], [y0, y0], color=col, lw=1.6, solid_capstyle="butt", clip_on=False)
    ax.text(x0 + length_um + 0.25, y0, "%g µm" % length_um, color=col, ha="left", va="center",
            fontsize=6.5, fontfamily="Times New Roman", clip_on=False) if outside else         ax.text(x0 + 0.5 * length_um, y0 + 0.025 * np.ptp(xy_um[:, 1]), "%g µm" % length_um,
                color=col, ha="center", va="bottom", fontsize=6.5, fontfamily="Times New Roman")


def colorbar_mm(fig, image, left, bottom, width, height, label, ticks, horizontal=True):
    cax = axes_mm(fig, left, bottom, width, height)
    bar = fig.colorbar(image, cax=cax, orientation="horizontal" if horizontal else "vertical",
                       ticks=ticks)
    bar.outline.set_linewidth(0.5)
    bar.ax.tick_params(labelsize=6.5, length=2, width=0.5, pad=1)
    if max(abs(t) for t in ticks) < 0.01:          # small differences: ticks as a x 10^k
        k = int(np.floor(np.log10(max(abs(t) for t in ticks))))
        labels = ["0" if t == 0 else r"$%g\times10^{%d}$" % (round(t / 10.0 ** k, 6), k) for t in ticks]
        (bar.ax.set_xticklabels if horizontal else bar.ax.set_yticklabels)(labels)
    if horizontal:
        bar.ax.set_xlabel(label, fontsize=7, labelpad=1.5)
    else:
        bar.ax.set_ylabel(label, fontsize=7, labelpad=2)
    return bar


def fe_line(ax, x, y, **kw):
    return ax.plot(x, y, color=INK, lw=1.3, zorder=2, **kw)


def dr_markers(ax, x, y, color=DR, marker="o", ms=3.2, **kw):
    return ax.plot(x, y, ls="none", marker=marker, ms=ms, mfc="white", mec=color, mew=0.7,
                   zorder=3, **kw)


def legend_fe_dr(ax, loc="upper left", markers_only=False, **kw):
    handles = [Line2D([], [], color=INK, lw=1.3),
               Line2D([], [], ls="none", marker="o", ms=3.2, mfc="white", mec=DR, mew=0.8)]
    labels = [tr("FE reference", "有限元参考解"), tr("Deep Ritz", "深度 $\\mathrm{Ritz}$ 解")]
    ax.legend(handles, labels, loc=loc, **kw)


def save(fig, name, record):
    OUT_PDF.mkdir(parents=True, exist_ok=True)
    OUT_PREVIEW.mkdir(parents=True, exist_ok=True)
    suffix = "" if LANG == "en" else "_zh"
    if LANG == "zh":
        # Numbers in Times New Roman, as in the English figures.  Tick labels are
        # filled in only when the figure is drawn, so draw once before setting
        # their font (SimSun lacks the minus sign U+2212 of negative ticks).  The
        # glyph messages of this first draw concern the replaced font only.
        mathtext_log = logging.getLogger("matplotlib.mathtext")
        level = mathtext_log.level
        mathtext_log.setLevel(logging.ERROR)
        fig.canvas.draw()
        mathtext_log.setLevel(level)
        for ax in fig.axes:
            for label in ax.get_xticklabels() + ax.get_yticklabels():
                text = label.get_text()
                # every tick label without Chinese characters (numbers, log-scale
                # powers of ten written as $\mathdefault{10^{-3}}$) in Times New Roman
                if text and not any("⺀" <= ch <= "鿿" or "＀" <= ch <= "￯" for ch in text):
                    label.set_fontfamily("Times New Roman")
    fig.savefig(OUT_PDF / ("fig_%s%s.pdf" % (name, suffix)))
    fig.savefig(OUT_PREVIEW / ("fig_%s%s.png" % (name, suffix)), dpi=300)
    plt.close(fig)
    if LANG == "en" and record is not None:
        (OUT_PREVIEW / ("fig_%s.json" % name)).write_text(json.dumps(record, indent=1),
                                                          encoding="utf-8")


def nice_ceil(x):
    """Smallest value of the form 1, 2 or 5 x 10^k that is not below x (x > 0)."""
    k = np.floor(np.log10(x))
    for m in (1.0, 2.0, 5.0, 10.0):
        if m * 10.0 ** k >= x:
            return float(m * 10.0 ** k)


def um(xy_mm):
    return np.asarray(xy_mm, dtype=float) * 1e3

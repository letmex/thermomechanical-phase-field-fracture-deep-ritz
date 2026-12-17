"""Geometry figures of the manuscript: porous microstructures.

- ``microstructures.pdf``: the generated microstructures with 5 %, 6.5 % and
  8 % porosity; boundary conditions drawn on the first one (not in the
  article).
- ``microstructures_mesh.pdf``: the three microstructures without boundary
  conditions and a close-up of the mesh of the 5 % microstructure with the
  regularization length as scale bar.
- ``porous_setup.tex`` -> ``porous_setup.pdf``: boundary conditions of the
  porous cooling case on the 5 % microstructure, a TikZ standalone file; the
  pores are written from the stored polygons.
- ``sample_set.pdf`` (appendix): the eight microstructures of each porosity
  used for the finite element statistics.

The pores are drawn from the polygons stored with every microstructure
(data/mesh/gen_p0*.json, data/mesh/ms/*.json; micrometres), the porosity in
the panel titles is the meshed porosity of the same files.  The mesh close-up
reads the triangles of data/mesh/gen_p050_s1.msh.  CPU only.

    python tools/paper_figures.py [microstructures|microstructures_mesh|porous_setup|sample_set|all]
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.patches import Circle, Polygon, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools import paper_data  # noqa: E402

OUT = paper_data.FIGURE_DIR
SIZE_UM = 10.0
# Palette (as the result figures).
INK, MUTED, SOLID, COLD = "#0b0b0b", "#52514e", "#c9c8c1", "#0b0b0b"
BASE = {"5 %": "gen_p050_s1", "6.5 %": "gen_p065_s2", "8 %": "gen_p080_s3"}
SEEDS = {"5 %": ("gen_p050_s1", range(101, 108)), "6.5 %": ("gen_p065_s2", range(201, 208)),
         "8 %": ("gen_p080_s3", range(301, 308))}


# Text width of the manuscript (article, 11 pt, 25 mm margins, letter); the
# figures included at \textwidth are drawn at this width, so that their font
# sizes are the printed sizes.
TEXT_WIDTH_IN = 165.9 / 25.4


def _style():
    """Times New Roman with STIX math, as the result figures
    (tools/paper_result_figures.style) and the body text."""
    plt.rcParams.update({"font.family": ["Times New Roman"], "mathtext.fontset": "stix", "font.size": 9,
                         "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "pdf.fonttype": 42})


def _info(name):
    """Stored statistics and pore polygons of a microstructure."""
    for path in (ROOT / "data" / "mesh" / (name + ".json"), ROOT / "data" / "mesh" / "ms" / (name + ".json")):
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError(name)


def draw_microstructure(ax, name, title=None, ticks=True):
    """Solid in light grey, pores white with a dark outline (micrometres)."""
    info = _info(name)
    ax.add_patch(Rectangle((0, 0), SIZE_UM, SIZE_UM, facecolor=SOLID, edgecolor=INK, linewidth=0.9))
    for polygon in info["pore_polygons_um"]:
        ax.add_patch(Polygon(np.asarray(polygon), closed=True, facecolor="white", edgecolor=INK,
                             linewidth=0.5))
    ax.set_xlim(-0.6, SIZE_UM + 0.6)
    ax.set_ylim(-0.9, SIZE_UM + 2.0)   # room above for the boundary conditions of panel (a)
    ax.set_aspect("equal")
    if ticks:
        ax.set_xticks([0, 5, 10])
        ax.set_yticks([0, 5, 10])
        ax.set_xlabel(r"$x$ ($\mu$m)")
        ax.set_ylabel(r"$y$ ($\mu$m)")
    else:
        ax.set_xticks([])
        ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title is None:
        title = "porosity %.1f %%" % (100.0 * info["mesh_statistics"]["porosity_meshed"])
    ax.set_title(title, fontsize=9, color=INK)
    return info


def draw_cooling_bcs(ax):
    """Rollers on bottom and top edges, cooled top edge."""
    for y, sign in ((0.0, -1.0), (SIZE_UM, 1.0)):
        for x in np.arange(0.6, SIZE_UM, 1.2):
            ax.add_patch(Circle((x, y + sign * 0.2), 0.2, facecolor="white", edgecolor=MUTED, linewidth=0.6))
        ax.add_patch(Rectangle((-0.3, y + sign * 0.4 - (0.3 if sign < 0 else 0.0)), SIZE_UM + 0.6, 0.3,
                               facecolor="none", edgecolor=MUTED, hatch="////", linewidth=0.0))
    ax.plot([0, SIZE_UM], [SIZE_UM, SIZE_UM], color=COLD, linewidth=2.6, solid_capstyle="butt")


def microstructures():
    """Main-text figure: one microstructure per porosity."""
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.75))
    for k, (label, name) in enumerate(BASE.items()):
        info = draw_microstructure(axes[k], name, ticks=(k == 0))
        if k == 0:
            draw_cooling_bcs(axes[0])
        axes[k].set_title("(%s) porosity %.1f %%" % ("abc"[k], 100.0 * info["mesh_statistics"]["porosity_meshed"]),
                          fontsize=9)
    axes[0].text(SIZE_UM / 2, SIZE_UM + 0.85, r"$\bar T(t)=T_0-200\,$K/s$\,\cdot t$", color=COLD,
                 ha="center", va="bottom", fontsize=8)
    fig.tight_layout(w_pad=0.6)
    path = OUT / "microstructures.pdf"
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return path


# Mesh close-up of the 5 % microstructure (x0, x1, y0, y1 in um): a 1.6 um
# window around the pore near the centre.
ZOOM_UM = (4.0, 5.6, 4.6, 6.2)
# Regularization length (all paper configs: l0 = 1.5e-4 mm), drawn as scale bar.
L0_UM = 0.15


def _mesh_um(name):
    """Vertices (um) and P1 triangles of a stored mesh (data/mesh/<name>.msh)."""
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    from tmcore.mesh.gmsh_io import parse_mesh_vertices
    x, y, tri, _area = parse_mesh_vertices(str(ROOT / "data" / "mesh" / (name + ".msh")))
    return np.column_stack((x, y)) * 1.0e3, np.asarray(tri)


def _square_with_pores(ax, info):
    """Solid in light grey, pores white with a dark outline, tight limits."""
    ax.add_patch(Rectangle((0, 0), SIZE_UM, SIZE_UM, facecolor=SOLID, edgecolor=INK, linewidth=0.8))
    for polygon in info["pore_polygons_um"]:
        ax.add_patch(Polygon(np.asarray(polygon), closed=True, facecolor="white", edgecolor=INK,
                             linewidth=0.45))
    pad = 0.25
    ax.set_xlim(-pad, SIZE_UM + pad)
    ax.set_ylim(-pad, SIZE_UM + pad)
    ax.set_aspect("equal")
    for spine in ax.spines.values():
        spine.set_visible(False)


def microstructures_mesh():
    """Model-section figure: the three microstructures and a mesh close-up.

    Panels (a)-(c): one microstructure per porosity (meshed porosity in the
    titles), no boundary conditions.  Panel (d): the P1 triangles of the 5 %
    mesh inside ZOOM_UM (the window is outlined in (a)), with the
    regularization length as scale bar.  The phase field adds the edge
    midpoints of these triangles as P2 nodes (not drawn)."""
    _style()
    fig, axes = plt.subplots(1, 4, figsize=(TEXT_WIDTH_IN, 1.95))
    for k, (label, name) in enumerate(BASE.items()):
        ax = axes[k]
        info = _info(name)
        _square_with_pores(ax, info)
        ax.set_xticks([0, 5, 10])
        ax.set_yticks([0, 5, 10])
        ax.set_xlabel(r"$x$ ($\mu$m)")
        if k == 0:
            ax.set_ylabel(r"$y$ ($\mu$m)")
        else:
            ax.set_yticklabels([])
        ax.set_title("(%s) porosity %.1f %%" % ("abc"[k], 100.0 * info["mesh_statistics"]["porosity_meshed"]),
                     fontsize=9, color=INK)
    # Window of the close-up, outlined in (a) and labelled with the panel letter
    # just below its left corner (that spot, x 4.0-5.0 um, y 3.5-4.55 um, is
    # free of pores in gen_p050_s1; above and left of the window there are pores).
    x0, x1, y0, y1 = ZOOM_UM
    axes[0].add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=INK, linewidth=1.0))
    axes[0].text(x0, y0 - 0.12, "(d)", fontsize=7, color=INK, ha="left", va="top")
    # Close-up: triangles whose centroid lies in (a margin around) the window.
    xy, tri = _mesh_um("gen_p050_s1")
    centroids = xy[tri].mean(axis=1)
    margin = 0.2
    keep = ((centroids[:, 0] > x0 - margin) & (centroids[:, 0] < x1 + margin)
            & (centroids[:, 1] > y0 - margin) & (centroids[:, 1] < y1 + margin))
    zoom = axes[3]
    # rasterized (600 dpi at save): the triangles of the margin reach past the
    # axes, and as vector paths they ran under the tick labels and the title in
    # the PDF although clipped on screen
    # opaque white backing, rasterized with the mesh, so that the raster has no
    # transparency and no soft mask (some PDF viewers draw soft-masked rasters in
    # tiles with white seams)
    backing = Rectangle((x0 - margin, y0 - margin), x1 - x0 + 2 * margin, y1 - y0 + 2 * margin,
                        facecolor="white", edgecolor="none", zorder=0.5)
    backing.set_rasterized(True)
    zoom.add_patch(backing)
    mesh = PolyCollection(xy[tri[keep]], facecolor=SOLID, edgecolor=MUTED, linewidths=0.3, zorder=1)
    mesh.set_rasterized(True)
    zoom.add_collection(mesh)
    zoom.set_xlim(x0, x1)
    zoom.set_ylim(y0, y1)
    zoom.set_aspect("equal")
    zoom.set_xticks([x0, x1])
    zoom.set_yticks([y0, y1])
    zoom.set_xlabel(r"$x$ ($\mu$m)")
    zoom.set_title("(d) mesh, detail of (a)", fontsize=9, color=INK)
    for spine in zoom.spines.values():
        spine.set_color(INK)
        spine.set_linewidth(1.0)
    # Scale bar: the regularization length, on a white backing for legibility.
    bx, by = x0 + 0.10, y0 + 0.10
    zoom.add_patch(Rectangle((bx - 0.05, by - 0.06), L0_UM + 0.10, 0.27, facecolor="white",
                             edgecolor="none", zorder=3))
    zoom.plot([bx, bx + L0_UM], [by, by], color=INK, linewidth=1.6, solid_capstyle="butt", zorder=4)
    zoom.text(bx + 0.5 * L0_UM, by + 0.025, r"$\ell_0$", ha="center", va="bottom", fontsize=8,
              color=INK, zorder=4)
    fig.tight_layout(w_pad=0.5)
    path = OUT / "microstructures_mesh.pdf"
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03, dpi=600)   # dpi of the rasterized mesh
    plt.close(fig)
    return path


# TikZ standalone of the porous cooling set-up.  Macros, colours and the drawn
# size of the 10 um square are those of the notched-specimen sketch, so the
# two set-up figures match; the boundary data are data/boundaries/gen_p050_s1.toml
# (v = 0 on the bottom and top edges, anchor u = 0 at (0, 0), temperature on
# the top edge) and the schedule data/schedules/copper_cooling.csv
# (T_top = 533.15 K - 200 K/s * t).
POROUS_SETUP_HEAD = r"""% Fig. of the manuscript: porous cooling example, boundary conditions drawn on
% the 5 % microstructure (data/mesh/gen_p050_s1.json pore polygons).
% GENERATED by tools/paper_figures.py porous_setup -- edit the script, not this file.
% Boundary data: data/boundaries/gen_p050_s1.toml; schedule:
% data/schedules/copper_cooling.csv.
% Build (no cd):
%   pdflatex --disable-installer -interaction=nonstopmode --output-directory=<paper>/figures <paper>/figures/porous_setup.tex
\documentclass[border=4pt]{standalone}
\usepackage{amsmath,amssymb,bm}
\usepackage[T1]{fontenc}
\usepackage{mathptmx}   % Times text and math, as the result figures
\usepackage{siunitx}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,patterns,calc}

\definecolor{ink}{HTML}{0B0B0B}
\definecolor{muted}{HTML}{52514E}
\definecolor{cold}{HTML}{0B0B0B}
\definecolor{solidgrey}{HTML}{C9C8C1}

% Drawn side of the 10 um square (cm).
\newcommand{\Lsq}{4.5}

% Rollers (v = 0) below the bottom edge.
\newcommand{\rollersbottom}{%
  \foreach \x in {0.3,0.9,...,4.2} \draw[muted, fill=white] (\x,-0.07) circle (0.07);
  \fill[pattern=north east lines, pattern color=muted] (-0.1,-0.14) rectangle (\Lsq+0.1,-0.24);
  \draw[muted] (-0.1,-0.14) -- (\Lsq+0.1,-0.14);}
% Rollers (v = 0) above the top edge.
\newcommand{\rollerstop}{%
  \foreach \x in {0.3,0.9,...,4.2} \draw[muted, fill=white] (\x,\Lsq+0.07) circle (0.07);
  \fill[pattern=north east lines, pattern color=muted] (-0.1,\Lsq+0.14) rectangle (\Lsq+0.1,\Lsq+0.24);
  \draw[muted] (-0.1,\Lsq+0.14) -- (\Lsq+0.1,\Lsq+0.14);}
% Anchor of the otherwise free u (bottom-left corner).
\newcommand{\anchor}{\fill[muted] (0,0) circle (0.045);}
% Cooled top edge.
\newcommand{\coldtop}{\draw[cold, line width=2.2pt] (0,\Lsq) -- (\Lsq,\Lsq);}

\begin{document}
\begin{tikzpicture}[font=\footnotesize, >=Stealth]
  \fill[solidgrey] (0,0) rectangle (\Lsq,\Lsq);
"""

POROUS_SETUP_TAIL = r"""  \draw[thick, ink] (0,0) rectangle (\Lsq,\Lsq);
  \rollersbottom \rollerstop \anchor \coldtop
  \node[cold, above, align=center] at (0.5*\Lsq,\Lsq+0.3)
    {$\bar T(t)=T_0-\dot\theta\,t$,\ $\dot\theta=\SI{200}{K/s}$};
  % dimensions
  \draw[<->, muted] (0,-0.45) -- node[below]{\SI{10}{\micro m}} (\Lsq,-0.45);
  \draw[<->, muted] (\Lsq+0.25,0) -- node[right]{\SI{10}{\micro m}} (\Lsq+0.25,\Lsq);
  % initial temperature only (the caption states the adiabatic boundaries)
  \node[muted] at (0.5*\Lsq,-1.0) {$T(\bm x,0)=T_0$};
\end{tikzpicture}
\end{document}
"""


def porous_setup():
    """Write porous_setup.tex (TikZ) to the figure folder and compile it with pdflatex."""
    import subprocess
    scale = 4.5 / SIZE_UM                     # cm per um (\Lsq = 4.5 cm in the TikZ head)
    info = _info("gen_p050_s1")
    lines = ["  %% %d pores of gen_p050_s1 (white), drawn from pore_polygons_um" % len(info["pore_polygons_um"])]
    for polygon in info["pore_polygons_um"]:
        points = " -- ".join("(%.3f,%.3f)" % (scale * x, scale * y) for x, y in polygon)
        lines.append("  \\filldraw[fill=white, draw=ink, line width=0.25pt] %s -- cycle;" % points)
    tex = OUT / "porous_setup.tex"
    tex.write_bytes((POROUS_SETUP_HEAD + "\n".join(lines) + "\n" + POROUS_SETUP_TAIL).encode("utf-8"))
    log = OUT / "porous_setup.build.log"
    with log.open("wb") as handle:
        subprocess.run(["pdflatex", "--disable-installer", "-interaction=nonstopmode",
                        "--output-directory=" + str(OUT), str(tex)], stdout=handle, stderr=subprocess.STDOUT,
                       check=True)
    for suffix in (".aux", ".log"):
        aux = OUT / ("porous_setup" + suffix)
        if aux.exists():
            aux.unlink()
    return OUT / "porous_setup.pdf"


def sample_set():
    """Appendix figure: the eight microstructures of each porosity."""
    _style()
    fig, axes = plt.subplots(3, 8, figsize=(TEXT_WIDTH_IN, 2.75))
    for row, (label, (base, seeds)) in enumerate(SEEDS.items()):
        names = [base] + ["%s%d" % (base[:-1], seed) for seed in seeds]
        for col, name in enumerate(names):
            info = draw_microstructure(axes[row, col], name, title="", ticks=False)
            axes[row, col].set_title("%.2f %%" % (100.0 * info["mesh_statistics"]["porosity_meshed"]),
                                     fontsize=7, pad=2)
        axes[row, 0].set_ylabel(label, fontsize=9, rotation=0, labelpad=16, va="center")
    fig.tight_layout(pad=0.3, w_pad=0.2, h_pad=0.4)
    path = OUT / "sample_set.pdf"
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return path


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    OUT.mkdir(parents=True, exist_ok=True)
    if which in ("microstructures", "all"):
        print(microstructures())
    if which in ("microstructures_mesh", "all"):
        print(microstructures_mesh())
    if which in ("porous_setup", "all"):
        print(porous_setup())
    if which in ("sample_set", "all"):
        print(sample_set())


if __name__ == "__main__":
    main()

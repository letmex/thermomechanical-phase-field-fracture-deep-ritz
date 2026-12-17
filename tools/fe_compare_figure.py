"""Figure of one PINN-vs-FE comparison (tools/fe_compare.py JSON + fields).

Top row: vertex damage maximum and crack length Gamma against time (each run
on its own committed steps; the FE history may extend past a running PINN
run, its crack jumps are marked), and the relative L2 error of the P2 phase
field at the common key-point times.  Bottom row: the vertex phase field of
the PINN step nearest to ``--t``, of the FE step end nearest to that, and
their difference.  Static PNG for reports;
colours: series 1 blue = PINN, series 2 orange = FE (a colour-blind-safe
pair); sequential blue for damage, diverging
blue-gray-red for the difference).  Run with the CPU prefix.

    python tools/fe_compare_figure.py --json cmp.json --t 1.1 --out fig.png
        [--run RUN_DIR] [--fe FE_DIR] [--title TEXT]

``--run`` / ``--fe`` override the directories recorded in the JSON (for a
JSON written on another machine).
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

# Palette.
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
PINN_COLOR = "#2a78d6"   # categorical slot 1
FE_COLOR = "#eb6834"     # categorical slot 2
BLUE_RAMP = ("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b")
DIVERGING = ("#184f95", "#5598e7", "#f0efec", "#ec8a89", "#aa3736")
OUTLINE = "#3a3936"      # geometry outline drawn over field maps


def boundary_segments(xy, tri):
    """Line segments of the geometric boundary of a triangulation (edges of
    exactly one triangle): outer edges, hole outlines and notch faces, as an
    array (segments, 2 points, 2 coordinates) in the units of ``xy``.

    Drawn over a field map (LineCollection, about 1 pt wide) it delimits the
    holes and covers the pixels the rasteriser leaves uncovered at boundary
    vertices, which show as light dots along the edges of flat-shaded maps.
    """
    tri = np.asarray(tri)
    edges = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    return np.asarray(xy)[unique[counts == 1]]


def _style_axis(ax):
    """Recessive grid and axes, text in ink colours."""
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)
    ax.xaxis.label.set_color(TEXT_SECONDARY)
    ax.yaxis.label.set_color(TEXT_SECONDARY)
    ax.title.set_color(TEXT)


def _history_panel(ax, result, key, ylabel):
    """One scalar history of both runs with the FE crack jumps marked."""
    pinn, fe = result["histories"]["pinn"], result["histories"]["fe"]
    for jump in result["jumps"]["fe"]:
        ax.axvline(jump["t_end"], color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)))
    ax.plot(fe["t"], fe[key], color=FE_COLOR, linewidth=1.5, marker="o", markersize=4,
            markeredgecolor=SURFACE, markeredgewidth=0.8, label="FE (converged AM)")
    ax.plot(pinn["t"], pinn[key], color=PINN_COLOR, linewidth=1.5, marker="o", markersize=4,
            markeredgecolor=SURFACE, markeredgewidth=0.8, label="PINN")
    ax.set_xlabel("t (s)")
    ax.set_ylabel(ylabel)
    _style_axis(ax)


def make_figure(result, t_field, out_path, run_dir=None, fe_dir=None, title=None):
    """Draw the six panels and write ``out_path``."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.tri import Triangulation

    run_dir = Path(run_dir or result["run"])
    fe_dir = Path(fe_dir or result["fe"])
    common = result["common_times"]
    # Field panels: the PINN step nearest to t_field and the FE step end
    # nearest to it (equal at key points; otherwise the two controllers'
    # step ends, which differ slightly, are both shown in the titles).
    with (run_dir / "steps.csv").open(encoding="utf-8", newline="") as handle:
        steps = [(int(row["step"]), float(row["t"])) for row in csv.DictReader(handle)]
    pinn_step, t_pinn = min(steps, key=lambda entry: abs(entry[1] - t_field))
    with np.load(fe_dir / "chain_dvert.npz", allow_pickle=False) as data:
        xy, tri = data["xy"], data["tri"]
        fe_row = int(np.argmin(np.abs(data["t"] - t_pinn)))
        t_fe = float(data["t"][fe_row])
        d_fe = data["alpha_p2"][: xy.shape[0], fe_row].astype(np.float64)
    with np.load(run_dir / "fields" / ("step_%04d.npz" % pinn_step), allow_pickle=False) as data:
        d_pinn = data["alpha_p2"][: xy.shape[0]].astype(np.float64)
    mesh = Triangulation(xy[:, 0] * 1e3, xy[:, 1] * 1e3, tri)   # mm -> um

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2), facecolor=SURFACE)
    _history_panel(axes[0, 0], result, "d_max", "max damage (vertex)")
    _history_panel(axes[0, 1], result, "Gamma_um", "crack length Gamma (um)")
    axes[0, 0].legend(frameon=False, fontsize=8, labelcolor=TEXT_SECONDARY, loc="upper left")
    pinn_end = result["histories"]["pinn"]["t"][-1]
    axes[0, 1].annotate("PINN now: t = %.4f s" % pinn_end, xy=(0.02, 0.92), xycoords="axes fraction",
                        fontsize=8, color=TEXT_SECONDARY)

    ax = axes[0, 2]
    times = [entry["t"] for entry in common if entry["t"] >= 0.1 - 1e-12]
    errors = [entry["alpha_p2"]["rel_l2"] for entry in common if entry["t"] >= 0.1 - 1e-12]
    ax.semilogy(times, errors, color=PINN_COLOR, linewidth=1.5, marker="o", markersize=5,
                markeredgecolor=SURFACE, markeredgewidth=0.8)
    ax.set_xlabel("t (s), key points")
    ax.set_ylabel("phase field rel. L2 error vs FE")
    _style_axis(ax)
    ax.set_title("PINN error at common step ends", fontsize=9)

    sequential = LinearSegmentedColormap.from_list("blue_ramp", BLUE_RAMP)
    for ax, values, label, t_value in ((axes[1, 0], d_pinn, "PINN", t_pinn), (axes[1, 1], d_fe, "FE", t_fe)):
        image = ax.tripcolor(mesh, values, shading="gouraud", cmap=sequential, vmin=0.0, vmax=1.0)
        ax.set_aspect("equal")
        ax.set_title("%s phase field, t = %.6g s" % (label, t_value), fontsize=9, color=TEXT)
        ax.set_xlabel("x (um)")
        ax.set_ylabel("y (um)")
        ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)
        for spine in ax.spines.values():
            spine.set_color(AXIS)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03).ax.tick_params(labelsize=8, colors=TEXT_SECONDARY)
    difference = d_pinn - d_fe
    bound = max(float(np.max(np.abs(difference))), 1e-12)
    diverging = LinearSegmentedColormap.from_list("blue_gray_red", DIVERGING)
    ax = axes[1, 2]
    image = ax.tripcolor(mesh, difference, shading="gouraud", cmap=diverging, vmin=-bound, vmax=bound)
    ax.set_aspect("equal")
    ax.set_title("PINN - FE (max |diff| %.2e)" % bound, fontsize=9, color=TEXT)
    ax.set_xlabel("x (um)")
    ax.set_ylabel("y (um)")
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(AXIS)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03).ax.tick_params(labelsize=8, colors=TEXT_SECONDARY)

    if title:
        fig.suptitle(title, fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--json", required=True, help="tools/fe_compare.py --json output")
    parser.add_argument("--t", type=float, required=True, help="field time (nearest PINN step, FE step end nearest to it)")
    parser.add_argument("--out", required=True, help="PNG path")
    parser.add_argument("--run", default=None, help="override the PINN run directory")
    parser.add_argument("--fe", default=None, help="override the FE chain directory")
    parser.add_argument("--title", default=None)
    args = parser.parse_args()
    result = json.loads(Path(args.json).read_text(encoding="utf-8"))
    print(make_figure(result, args.t, args.out, args.run, args.fe, args.title))


if __name__ == "__main__":
    main()

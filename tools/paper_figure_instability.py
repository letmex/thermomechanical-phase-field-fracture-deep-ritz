"""Figures of the manuscript on alternating minimization near a crack
instability: instability_model.pdf and instability_fe.pdf (Chinese versions
with the suffix _zh).

    python tools/paper_figure_instability.py

Top row, model problem of tools/model_problem_series.py (beta = 10) and FE
reference:
  (a) damage of the equilibrium path vs prescribed displacement: stable
      branches, unstable branch, jump at the fold;
  (b) alternations needed near the fold: per decade of convergence before
      the fold, and to cross the bottleneck after it, vs the distance
      |U - U_c|/U_c (slope -1/2);
  (c) FE: (1 - rho)^2, rho the contraction factor of the alternation at the
      end of each step, vs the time to the end of the jump step; porous 5 %
      and the SEN tension chains (standard minimum step and dt_min/4).
Bottom row:
  (d) FE: damage increment of the step vs alternation in the jump step of
      both SEN chains, with the alternations at which loss-plateau rules
      (relative change below tol for three alternations) would end the step;
  (e) relative change of the total and of the elastic energy per
      alternation vs the change of the damage (slopes 2 and 1): model
      problem (lines) and all replayed FE steps (points);
  (f) delay of the jump, (U - U_c)/U_c of the load step in which it is
      committed, vs the load step, for converged steps, fixed numbers of
      alternations per step and a total-energy plateau rule (model problem).
Inputs (folder analysis/ of the data record): model_problem_series.json,
model_problem_steps.json, fe_replay_sen_tension_jump.json,
fe_replay_sen_tension_dtmin_div4_jump.json and
fe_replay_gen_p050_s1_before_jump.json (tools/fe_step_replay.py).  CPU only.
The model lines are coloured and the FE points achromatic; the fitted
numbers are written to preview/instability.json.
"""

import json
import logging
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from tools import paper_result_figures as prf  # noqa: E402
from tools.paper_result_figures import INK, MUTED, axes_mm, new_figure, panel_label, tr  # noqa: E402

from tools import paper_data  # noqa: E402

ANALYSIS = paper_data.ANALYSIS
REPLAYS = {"production": ANALYSIS / "fe_replay_sen_tension_jump.json",
           "dt_min/4": ANALYSIS / "fe_replay_sen_tension_dtmin_div4_jump.json"}
JUMP_STEP = {"production": 44, "dt_min/4": 49}   # first crack jump of each chain
# Porous microstructure (gen p050): replayed steps before the jump; the jump
# step itself (index 34, ending at 0.9 s) was not replayed.
POROUS = ANALYSIS / "fe_replay_gen_p050_s1_before_jump.json"
PORO_JUMP, PORO_T_JUMP = None, 0.9
OUT = paper_data.FIGURE_DIR
PREVIEW = paper_data.PREVIEW_DIR
# optional panel-alignment check: folder holding audit_panel_alignment.py
QA_SCRIPTS = Path(os.environ["TM_FIGURE_QA"]) if os.environ.get("TM_FIGURE_QA") else None
BETA = 10.0
WINDOW = 3                                        # alternations of a plateau rule
# Colours of the case figures (tools/paper_case_figures.py): red, blue,
# reddish purple, bluish green; grey for the elastic-energy FE points.
RED, BLUE, PURPLE, GREEN, GREY = "#d81b1b", "#1f4fc4", "#CC79A7", "#009E73", "#9a9a9a"
# The second FE chain (dt_min/4) in orange: red is the model problem's colour
# (fold marks in (a), bottleneck in (b), elastic energy in (e)); one colour,
# one meaning per figure.
ORANGE = "#E69F00"
CHAIN_STYLE = {"production": (INK, "o", "-"), "dt_min/4": (ORANGE, "s", "--")}
LEGEND = 7.5        # legends with subscripts: 0.7 x 7.5 = 5.25 pt >= 5 pt
TIMES = "Times New Roman"


def chain_label(name):
    """Legend name of an FE chain of the SEN tension specimen."""
    return (tr(r"Standard $\Delta t_{\min}$", r"标准 $\Delta t_{\min}$") if name == "production"
            else r"$\Delta t_{\min}/4$")


def boxed(ax):
    """Closed frame with inward major and minor ticks (as the case figures)."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)
    ax.minorticks_on()
    ax.tick_params(which="both", direction="in", top=True, right=True, labelsize=7.5)
    ax.tick_params(which="major", length=3.0)
    ax.tick_params(which="minor", length=1.6, width=0.5)


def tag(ax, text, x, y, ha, va):
    """Source of a panel (model problem or FE reference), in the axes."""
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=7, color=MUTED)


def _case(data, beta):
    """The model-problem case with compliance ratio beta."""
    return next(c for c in data["cases"] if abs(c["beta"] - beta) < 1e-12)


def slope_line(ax, x0, y0, slope, decades, label, color=MUTED):
    """Reference line of a given log-log slope starting at (x0, y0)."""
    x = np.array([x0, x0 * 10.0 ** decades])
    ax.plot(x, y0 * (x / x0) ** slope, color=color, linewidth=0.7, linestyle=":")
    ax.text(x[1], y0 * (x[1] / x0) ** slope, " " + label, color=color, fontsize=7,
            ha="left", va="center")


def stop_index(hist, key, tol):
    """Alternation at which the relative change of hist[key] stayed below tol
    for WINDOW consecutive alternations (the last one if never)."""
    run = 0
    for i in range(1, len(hist)):
        change = abs(hist[i][key] - hist[i - 1][key]) / abs(hist[i][key])
        run = run + 1 if change < tol else 0
        if run >= WINDOW:
            return i
    return len(hist) - 1


def panel_path(ax, case):
    """(a) Equilibrium path alpha(U) of the model problem, jump at the fold."""
    beta = case["beta"]
    e = np.linspace(1e-4, 4.0, 4000)
    alpha = e * e / (1 + e * e)
    U = (e + beta * e / (1 + e * e) ** 2) / case["U_c"]
    dU = np.gradient(U, e)
    stable = dU > 0
    for mask, style in ((stable, "-"), (~stable, "--")):
        ax.plot(np.where(mask, U, np.nan), np.where(mask, alpha, np.nan), color=INK,
                linewidth=1.0, linestyle=style)
    # Jump at the fold to the stable far branch with the same displacement.
    far = (e > 1.0) & (dU > 0)
    e_far = e[far][np.argmin(np.abs(U[far] - 1.0))]
    ax.annotate("", xy=(1.0, e_far ** 2 / (1 + e_far ** 2)), xytext=(1.0, case["alpha_c"]),
                arrowprops=dict(arrowstyle="->", color=RED, linewidth=0.9))
    ax.plot([1.0], [case["alpha_c"]], "o", color=RED, markersize=3)
    ax.text(1.05, case["alpha_c"] - 0.06, tr("fold", "折点"), color=RED, fontsize=7)
    ax.text(1.05, 0.62, tr("jump", "突跳"), color=RED, fontsize=7)
    ax.set_xlim(0, 1.6)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel(tr(r"Prescribed displacement $U/U_c$", r"加载位移 $U/U_c$"))
    ax.set_ylabel(tr(r"Damage $\alpha$", r"损伤 $\alpha$"))
    # two lines: in one line the tag reached the upper branch of the path
    tag(ax, tr("Model problem\n" + r"$\beta=%g$" % beta, "模型问题\n" + r"$\beta=%g$" % beta), 0.04, 0.95, "left", "top")
    return {"U_c": case["U_c"], "alpha_c": case["alpha_c"]}


def panel_slowing(ax, case):
    """(b) Alternations near the fold vs the distance to it (model)."""
    d = [r["distance"] for r in case["pre_fold"]]
    per_decade = [r["iterations_per_decade"] for r in case["pre_fold"]]
    mu = [r["overshoot"] for r in case["post_fold"]]
    bottleneck = [r["bottleneck"] for r in case["post_fold"]]
    # short labels (the caption explains "per decade" and "bottleneck"): at the
    # printed size the long ones crossed the curves
    ax.loglog(d, per_decade, "o-", color=BLUE, markersize=2.5, linewidth=0.9, mfc="white", mew=0.7,
              label=tr("Before the fold", "折点前"))
    ax.loglog(mu, bottleneck, "s-", color=RED, markersize=2.5, linewidth=0.9, mfc="white", mew=0.7,
              label=tr("After the fold", "折点后"))
    slope_line(ax, 1e-7, 3e4, -0.5, 2.0, r"$-1/2$")
    ax.set_xlabel(tr(r"Distance from the fold $|U-U_c|/U_c$", r"到折点的距离 $|U-U_c|/U_c$"))
    ax.set_ylabel(tr("Alternations", "交替次数"))
    ax.legend(loc="lower left", fontsize=7, handlelength=1.8, borderaxespad=0.3)
    tag(ax, tr(r"Model problem, $\beta=%g$" % BETA, r"模型问题，$\beta=%g$" % BETA), 0.96, 0.95, "right", "top")


def _rho(step):
    """Contraction factor at the end of a step: median of the last ten ratios
    of consecutive largest damage changes."""
    deltas = [h["delta_max"] for h in step["hist"]]
    ratios = [deltas[i] / deltas[i - 1] for i in range(max(2, len(deltas) - 10), len(deltas))]
    return float(np.median(ratios))


def panel_fold(ax, replays, porous):
    """(c) FE: (1 - rho)^2 against the time to the end of the jump step.

    A fold predicts 1 - rho = A (t_c - t)^(1/2), i.e. a straight line in this
    plot that reaches zero at t_c.  Lines: least squares through the four
    steps of the porous microstructure, and through the last two steps before
    the jump of the two SEN chains together in absolute time (both chains
    load the same specimen, so they share the critical time t_c; this is the
    fit reported in the text: R^2 = 0.9996, t_c = 0.5625 s).  The SEN fit is
    drawn once per chain, shifted to that chain's jump-step end; each line
    reaches zero inside its chain's jump step.  The earlier SEN steps grow stably and are shown
    for completeness.  Returns the fits."""
    fits = {}
    # porous microstructure: one chain, its own jump-step end
    pts = [(1e3 * (s["t"] - PORO_T_JUMP), (1.0 - _rho(s)) ** 2) for s in porous["steps"]]
    x, y = map(np.asarray, zip(*pts))
    ax.plot(x, y, marker="D", linestyle="none", color=BLUE, markersize=3.2, mfc="white", mew=0.8,
            label=tr("Sintered copper 5%", r"烧结铜 5%"), zorder=3)
    m, c = np.polyfit(x, y, 1)
    xx = np.array([x.min(), -c / m])
    ax.plot(xx, m * xx + c, color=BLUE, linewidth=0.8, zorder=2)
    r2 = 1.0 - np.sum((y - (m * x + c)) ** 2) / np.sum((y - y.mean()) ** 2)
    fits["porous"] = {"t_c_s": PORO_T_JUMP + 1e-3 * (-c / m), "r2": float(r2),
                      "rho": [float(1.0 - np.sqrt(v)) for v in y]}
    # SEN chains: points relative to each chain's jump-step end; joint fit in absolute time
    t_jump, fit_pts = {}, []
    for name, data in replays.items():
        color, marker, _style = CHAIN_STYLE[name]
        jump = JUMP_STEP[name]
        t_jump[name] = next(s["t"] for s in data["steps"] if s["step"] == jump)
        before = [s for s in data["steps"] if s["step"] < jump]
        x = np.array([1e3 * (s["t"] - t_jump[name]) for s in before])
        y = np.array([(1.0 - _rho(s)) ** 2 for s in before])
        label = (tr("Notched, ", r"缺口，") + r"$\Delta t_{\min}$" if name == "production"
                 else tr("Notched, ", r"缺口，") + r"$\Delta t_{\min}/4$")
        ax.plot(x, y, marker=marker, linestyle="none", color=color, markersize=3.2, mfc="white", mew=0.8,
                label=label, zorder=3)
        fit_pts.extend((s["t"], (1.0 - _rho(s)) ** 2) for s in before[-2:])
    ta, ya = map(np.asarray, zip(*fit_pts))
    m, c = np.polyfit(ta, ya, 1)                    # (1 - rho)^2 = m t + c, t in s
    t_c = -c / m
    r2 = 1.0 - np.sum((ya - (m * ta + c)) ** 2) / np.sum((ya - ya.mean()) ** 2)
    fits["sen"] = {"t_c_s": float(t_c), "r2": float(r2), "jump_step_end_s": {k: float(v) for k, v in t_jump.items()},
                   "zero_relative_ms": {k: float(1e3 * (t_c - v)) for k, v in t_jump.items()}}
    for name in replays:
        color = CHAIN_STYLE[name][0]
        t_line = np.array([ta.min() - 2e-3, t_c])
        ax.plot(1e3 * (t_line - t_jump[name]), m * t_line + c, color=color, linewidth=0.8, zorder=2)
    ax.axvline(0.0, color=MUTED, linewidth=0.6, linestyle=":")
    ax.set_xlim(-30, 2)
    ax.set_ylim(0, 0.056)
    ax.set_xlabel(tr("Time to the jump-step end (ms)", r"距突跳步终点的时间（$\mathrm{ms}$）"))
    ax.set_ylabel(r"$(1-\omega)^2$")
    # upper right, but left of the dotted line t = 0 (the legend text crossed it)
    ax.legend(loc="upper right", bbox_to_anchor=(0.9, 0.985), borderaxespad=0.0, fontsize=LEGEND,
              handlelength=1.2, labelspacing=0.25, title=tr("FE reference", "有限元参考解"), title_fontsize=7)
    return fits


def panel_jump(ax, replays):
    """(d) FE jump steps: damage increment vs alternation, rule stops."""
    rules = ((tr(r"total $10^{-6}$", r"总能量 $10^{-6}$"), "e_total", 1e-6, "v"),
             (tr(r"elastic $10^{-4}$", r"弹性能 $10^{-4}$"), "e_el_after_u", 1e-4, "^"),
             (tr(r"elastic $10^{-5}$", r"弹性能 $10^{-5}$"), "e_el_after_u", 1e-5, "D"))
    record = {}
    for name, data in replays.items():
        color, _marker, style = CHAIN_STYLE[name]
        hist = next(s for s in data["steps"] if s["step"] == JUMP_STEP[name])["hist"]
        k = np.arange(1, len(hist) + 1)
        inc = np.array([h["inc_max"] for h in hist])
        ax.plot(k, inc, linestyle=style, color=color, linewidth=1.0, label=chain_label(name))
        stops = {}
        for label, key, tol, marker in rules:
            i = stop_index(hist, key, tol)
            ax.plot(k[i], inc[i], marker=marker, color=color, markersize=4, markerfacecolor="white",
                    markeredgewidth=0.8, linestyle="none", zorder=4)
            stops["%s_%g" % (key, tol)] = {"alternation": int(k[i]), "increment": float(inc[i])}
        half = int(k[np.argmax(inc >= 0.5 * inc[-1])])
        record[name] = {"alternations": int(len(hist)), "final_increment": float(inc[-1]),
                        "half_increment_at": half, "stops": stops}
    # Two legends in the head room above the curves (one legend of six
    # rows crossed the curves in the narrower Chinese panel): the chains at
    # the top left, the stop rules (chain-independent markers) below them, both
    # left of the rising curves.
    ax.set_xscale("log")
    ax.set_xlim(0.8, 1.6e3)
    ax.set_ylim(-0.02, 0.5)
    ax.set_xlabel(tr("Alternation", "交替序号"))
    ax.set_ylabel(tr("Damage increment of the step", "本步损伤增量"))
    first = ax.legend(loc="upper left", fontsize=LEGEND, handlelength=1.8, borderaxespad=0.3, labelspacing=0.25,
                      title=tr("FE, notched specimen, tension", "有限元，缺口试件拉伸"), title_fontsize=7, frameon=False)
    first._legend_box.align = "left"
    ax.add_artist(first)
    handles = [Line2D([], [], marker=m, color=MUTED, markerfacecolor="white", linestyle="none")
               for _l, _k, _t, m in rules]
    second = ax.legend(handles, [l for l, _k, _t, _m in rules], loc="upper left", bbox_to_anchor=(0.0, 0.66),
                       fontsize=LEGEND,
                       handlelength=1.0, borderaxespad=0.3, labelspacing=0.25,
                       title=tr("Stop rules", "停止判据"), title_fontsize=7, frameon=False)
    second._legend_box.align = "left"
    return record


def panel_energy(ax, case, replays, model=True, fe=True):
    """(e) Relative energy change per alternation vs damage change: model
    problem lines in colour, FE points achromatic (the two never share a
    colour)."""
    rows = case["post_fold"]
    delta = np.array([r["slowest_delta"] for r in rows])
    total = np.array([r["slowest_rel_total_change"] for r in rows])
    elastic = np.array([r["slowest_rel_elastic_change"] for r in rows])
    keep = total > 0
    fe_d, fe_t, fe_e = [], [], []
    for data in replays.values():
        for step in data["steps"]:
            hist = step["hist"]
            for i in range(1, len(hist)):
                fe_d.append(hist[i]["delta_max"])
                fe_t.append((hist[i - 1]["e_total"] - hist[i]["e_total"]) / hist[i]["e_total"])
                fe_e.append(abs(hist[i]["e_el_after_u"] - hist[i - 1]["e_el_after_u"])
                            / hist[i]["e_el_after_u"])
    fe_d, fe_t, fe_e = map(np.asarray, (fe_d, fe_t, fe_e))
    ok = fe_t > 0
    if fe:
        ax.loglog(fe_d[ok], fe_t[ok], ".", color=INK, markersize=1.3, alpha=0.45, zorder=2)
        ax.loglog(fe_d, fe_e, ".", color=GREY, markersize=1.3, alpha=0.6, zorder=2)
    if model:
        ax.loglog(delta[keep], total[keep], "-", color=PURPLE, linewidth=1.4, zorder=3)
        ax.loglog(delta, elastic, "-", color=RED, linewidth=1.4, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    slope_line(ax, 1e-7, 1e-16, 2.0, 2.0, "2")
    # placed so that its label clears the grey FE dots
    slope_line(ax, 1e-7, 1e-10, 1.0, 2.0, "1")
    ax.set_xlabel(tr(r"Damage change per alternation $\delta_{\max}$", r"每次交替的损伤变化 $\delta_{\max}$"))
    ax.set_ylabel(tr("Relative energy change", "能量相对变化"))
    ax.set_ylim(1e-17, 30.0)
    handles = [Line2D([], [], color=PURPLE, lw=1.4), Line2D([], [], color=RED, lw=1.4),
               Line2D([], [], ls="none", marker="o", ms=2.6, color=INK),
               Line2D([], [], ls="none", marker="o", ms=2.6, color=GREY)]
    labels = [tr("Total (loss), model", "总能量（损失），模型问题"), tr("Elastic, model", "弹性能，模型问题"),
              tr("Total, FE", "总能量，有限元"), tr("Elastic, FE", "弹性能，有限元")]
    pick = [i for i, on in enumerate((model, model, fe, fe)) if on]
    ax.legend([handles[i] for i in pick], [labels[i] for i in pick], loc="upper left", fontsize=7,
              handlelength=1.6, borderaxespad=0.3, labelspacing=0.25)
    return {"fe_points": int(len(fe_d)), "fe_points_total_positive": int(ok.sum())}


def panel_delay(ax, steps_case):
    """(f) Delay of the jump vs the load step (model)."""
    delays = steps_case["jump_delay"]
    keys = sorted(delays["converged"], key=float)
    step = np.array([float(k) for k in keys])
    for name, label, color, marker in (
            ("converged", tr("Converged (slope 1)", "收敛（斜率 1）"), INK, "o"),
            ("total_energy_1e-06", tr(r"Energy plateau $10^{-6}$", r"能量平台 $10^{-6}$"), BLUE, "v"),
            ("budget_10", tr("10 per step (slope 2/3)", "每步 10 次（斜率 2/3）"), GREEN, "s"),
            ("budget_1", tr("1 per step (slope 2/3)", "每步 1 次（斜率 2/3）"), PURPLE, "^")):
        ax.loglog(step, [delays[name][k]["overshoot"] for k in keys], marker=marker, color=color,
                  linewidth=0.9, markersize=3.0, mfc="white", mew=0.8, label=label)
    ax.set_ylim(3e-7, 3e3)
    ax.set_xlabel(tr(r"Load step $\Delta U/U_c$", r"载荷步长 $\Delta U/U_c$"))
    ax.set_ylabel(tr(r"Delay of the jump $(U-U_c)/U_c$", r"突跳延迟 $(U-U_c)/U_c$"))
    ax.legend(loc="upper left", fontsize=LEGEND, handlelength=1.8, borderaxespad=0.3, labelspacing=0.25)
    tag(ax, tr(r"Model problem, $\beta=%g$" % BETA, r"模型问题，$\beta=%g$" % BETA), 0.96, 0.05, "right", "bottom")


def save(fig, name):
    """PDF in the figure folder, PNG preview; in the Chinese figure the tick
    labels in Times New Roman (as prf.save: draw once, then set the font of
    every tick label without Chinese characters)."""
    suffix = "" if prf.LANG == "en" else "_zh"
    if prf.LANG == "zh":
        mathtext_log = logging.getLogger("matplotlib.mathtext")
        level = mathtext_log.level
        mathtext_log.setLevel(logging.ERROR)
        fig.canvas.draw()
        mathtext_log.setLevel(level)
        for ax in fig.axes:
            for label in ax.get_xticklabels() + ax.get_yticklabels():
                text = label.get_text()
                if text and not any("⺀" <= ch <= "鿿" or "＀" <= ch <= "￯" for ch in text):
                    label.set_fontfamily(TIMES)
    OUT.mkdir(parents=True, exist_ok=True)
    PREVIEW.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / ("%s%s.pdf" % (name, suffix)))
    fig.savefig(PREVIEW / ("%s%s.png" % (name, suffix)), dpi=300)


def alignment(fig, axes, name, ids="abcdef", rows=(("a", "b", "c"), ("d", "e", "f")),
              cols=(("a", "d"), ("b", "e"), ("c", "f"))):
    """Optional panel-alignment audit (TM_FIGURE_QA; raises on misalignment)."""
    if QA_SCRIPTS is None or not (QA_SCRIPTS / "audit_panel_alignment.py").exists():
        return None
    if str(QA_SCRIPTS) not in sys.path:
        sys.path.append(str(QA_SCRIPTS))
    from audit_panel_alignment import require_matplotlib_panel_alignment
    suffix = "" if prf.LANG == "en" else "_zh"
    report = require_matplotlib_panel_alignment(
        fig, axes=axes, panel_ids=list(ids), row_groups=[list(r) for r in rows],
        column_groups=[list(c) for c in cols] if cols else None,
        json_out=PREVIEW / ("%s%s.alignment.json" % (name, suffix)))
    return report.get("verdict")


def draw():
    """The figure in the current language (prf.LANG)."""
    series = json.loads((ANALYSIS / "model_problem_series.json").read_text(encoding="utf-8"))
    steps = json.loads((ANALYSIS / "model_problem_steps.json").read_text(encoding="utf-8"))
    replays = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in REPLAYS.items()}
    porous = json.loads(POROUS.read_text(encoding="utf-8"))
    fig = new_figure(190, 120)
    left, width, height = (17, 80, 143), 44, 42
    top_row, bottom_row = 70, 12
    axes = [axes_mm(fig, x, y, width, height) for y in (top_row, bottom_row) for x in left]
    a, b, c, d, e, f = axes
    record = {"path": panel_path(a, _case(series, BETA))}
    panel_slowing(b, _case(series, BETA))
    record["fold_fits"] = panel_fold(c, replays, porous)
    record["jump_steps"] = panel_jump(d, replays)
    record["energy"] = panel_energy(e, _case(series, BETA), replays)
    panel_delay(f, _case(steps, BETA))
    for ax, letter in zip(axes, "abcdef"):
        boxed(ax)
        panel_label(ax, letter)
    record["panel_alignment"] = alignment(fig, axes, "instability")
    save(fig, "instability")
    plt.close(fig)
    return record


def draw_model():
    """Section 3, model problem: (a) path, (b) slowing, (c) energy response, (d) delay."""
    series = json.loads((ANALYSIS / "model_problem_series.json").read_text(encoding="utf-8"))
    steps = json.loads((ANALYSIS / "model_problem_steps.json").read_text(encoding="utf-8"))
    fig = new_figure(190, 120)
    left, width, height = (22, 116), 62, 42
    axes = [axes_mm(fig, x, y, width, height) for y in (70, 12) for x in left]
    a, b, c, d = axes
    record = {"path": panel_path(a, _case(series, BETA))}
    panel_slowing(b, _case(series, BETA))
    panel_energy(c, _case(series, BETA), {}, model=True, fe=False)
    tag(c, tr(r"Model problem, $\beta=%g$" % BETA, r"模型问题，$\beta=%g$" % BETA), 0.96, 0.05, "right", "bottom")
    panel_delay(d, _case(steps, BETA))
    for ax, letter in zip(axes, "abcd"):
        boxed(ax)
        panel_label(ax, letter)
    record["panel_alignment"] = alignment(fig, axes, "instability_model", "abcd", (("a", "b"), ("c", "d")),
                                          (("a", "c"), ("b", "d")))
    save(fig, "instability_model")
    plt.close(fig)
    return record


def draw_fe():
    """Section 5: the FE reference solutions show the predicted signature:
    (a) contraction near the fold, (b) increment in the jump step with the
    stops of the energy-plateau rules, (c) energy response."""
    series = json.loads((ANALYSIS / "model_problem_series.json").read_text(encoding="utf-8"))
    replays = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in REPLAYS.items()}
    porous = json.loads(POROUS.read_text(encoding="utf-8"))
    fig = new_figure(190, 62)
    axes = [axes_mm(fig, x, 12, 44, 42) for x in (17, 80, 143)]
    a, b, c = axes
    record = {"fold_fits": panel_fold(a, replays, porous), "jump_steps": panel_jump(b, replays),
              "energy": panel_energy(c, _case(series, BETA), replays, model=False, fe=True)}
    for ax, letter in zip(axes, "abc"):
        boxed(ax)
        panel_label(ax, letter)
    record["panel_alignment"] = alignment(fig, axes, "instability_fe", "abc", (("a", "b", "c"),), None)
    save(fig, "instability_fe")
    plt.close(fig)
    return record


def main():
    for lang in ("en", "zh"):
        prf.LANG = lang
        prf.style()
        record = {"model": draw_model(), "fe": draw_fe()}
        if lang == "en":
            (PREVIEW / "instability.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(OUT / "instability.pdf")
    return 0


if __name__ == "__main__":
    sys.exit(main())

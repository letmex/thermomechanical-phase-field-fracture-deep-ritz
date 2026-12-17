"""Mechanics-solver error of a network run at its own damage and temperature.

    python tools/mechanics_check.py --config <toml> --run <run dir> --steps 31-38[,45-52]
        [--out <json>]

Why: the mechanics restart after a damage jump (tmcore.solver.mechanics_restart)
was introduced because a warm-started mechanics network can stay in an
obsolete solution after a jump (displacement error against FE at the same
damage 1.5e-5 before, 2.9e-2 after a jump in an earlier porous run).  This tool measures that quantity for runs of the current solver, so
that runs with and without the restart can be compared step by step.

For every chosen step with a field file the FE displacement is solved by
Newton (tools.case_field_maps.CaseMechanics: the same mesh, discrete energy,
split, boundary data and load row as tmcore) at the network's own committed
P2 damage and nodal temperature, starting from the network displacement, and
compared with the network displacement (vertex values, as tmcore evaluates
its mechanics energy):

  u_rel       ||u_net - u_FE||_2 / ||u_FE||_2 over all vertex dofs;
  u_max_rel   max |u_net - u_FE| / max |u_FE|;
  dE_rel      (E_el(u_net) - E_el(u_FE)) / |E_el(u_FE)|.  u_FE minimizes the
              same energy over the same P1 space with the same essential
              values, so dE_rel >= 0 up to the Newton tolerance; it is the
              energy excess of the network field.

Rigid part: the porous
cases fix v on the top and bottom sides and u only at the anchor point, so a
crack that cuts the plate leaves a piece whose horizontal position is held
only by the residual stiffness of the cracked band; the energy is then almost
flat along that motion.  The error u_net - u_FE is therefore split into a
least-squares rigid motion (translation and small rotation) on every
fragment (connected elements with element damage < 0.9) and the rest:

  rigid_share_of_error_norm2   share of ||u_net - u_FE||^2 carried by the
                               fragment rigid motions;
  u_rel_after_rigid            u_rel of the error without them;
  dE_rel_band, dE_rel_intact   the energy excess dE_rel split by elements:
                               inside the damaged bands (element damage
                               >= 0.9) and in the rest.

Read-only on the run.  The JSON is rewritten after every step, so a stopped
check keeps the steps done so far.  Run with the CPU prefix
(CUDA_VISIBLE_DEVICES=-1 MKL_THREADING_LAYER=SEQUENTIAL OMP_NUM_THREADS=2).
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _entry in (ROOT, ROOT / "src", ROOT / "tools"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from tmcore.physics.elastic import mechanics_elastic_energy  # noqa: E402
from tools.case_field_maps import CaseMechanics  # noqa: E402


def parse_steps(text):
    """'31-38,45-52,60' -> sorted list of step numbers."""
    steps = set()
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            first, last = (int(value) for value in part.split("-"))
            steps.update(range(first, last + 1))
        elif part:
            steps.add(int(part))
    return sorted(steps)


def elastic_energy(mechanics, displacement, alpha_p2, temperature, element_mask=None):
    """E_el of the mechanics block (kN) at a committed state (alpha_old = alpha), float64.

    Without ``element_mask``: tmcore's own mechanics_elastic_energy.  With a
    mask (E,) the same energy restricted to the masked elements, from
    element_energies (whose total is checked against the tmcore value)."""
    cfg, ctx = mechanics.cfg, mechanics.ctx
    u = torch.as_tensor(displacement, dtype=torch.float64)
    alpha = torch.as_tensor(alpha_p2, dtype=torch.float64).reshape(-1)
    temperature = torch.as_tensor(temperature, dtype=torch.float64).reshape(-1)
    total = float(mechanics_elastic_energy(
        ctx.xy64, u[:, 0], u[:, 1], ctx.area64, ctx.conn, ctx.qdata64, alpha, alpha,
        temperature, cfg.thermal_alpha_T, cfg.thermal_Tref, ctx.matprop, cfg.tm_eps_r, cfg.eta_residual,
        split_mode=cfg.split_mode, thermal_strain=cfg.thermal_strain_mode))
    if element_mask is None:
        return total
    per_element = element_energies(mechanics, u, alpha, temperature)
    # The per-element sum must reproduce tmcore's energy (no traction in these cases).
    if abs(float(per_element.sum()) - total) > 1e-10 * max(abs(total), 1e-300):
        raise RuntimeError("element_energies does not reproduce mechanics_elastic_energy")
    return float(per_element[torch.as_tensor(np.asarray(element_mask, dtype=bool))].sum())


def element_energies(mechanics, u, alpha, temperature):
    """Element contributions area_e * sum_q w_q psi_q of tmcore's mechanics energy.

    Mirrors tmcore.physics.elastic.mechanics_elastic_energy step by step
    (P1 strain, thermal strain at the quadrature points, split, degradation
    g = (1 - alpha)^2 + eta of the positive part) without the final sum and
    without the traction term (the porous and notched cases have none)."""
    from tmcore.mesh.p1 import field_grads
    from tmcore.physics.elastic import _quadratic_phase_quantities, thermal_delta_T_for_mechanics
    from tmcore.physics.split import energy_split, inplane_positive_potential

    cfg, ctx = mechanics.cfg, mechanics.ctx
    grad_u_x, grad_u_y = field_grads(ctx.xy64, u[:, 0], ctx.area64, ctx.conn)
    grad_v_x, grad_v_y = field_grads(ctx.xy64, u[:, 1], ctx.area64, ctx.conn)
    alpha_q = _quadratic_phase_quantities(alpha, alpha, ctx.qdata64)
    delta_t_q = thermal_delta_T_for_mechanics(ctx.xy64, ctx.conn, ctx.qdata64, temperature,
                                              cfg.thermal_Tref, cfg.thermal_strain_mode)
    thermal = float(cfg.thermal_alpha_T) * delta_t_q
    exx = grad_u_x[:, None] - thermal
    eyy = grad_v_y[:, None] - thermal
    exy = (0.5 * (grad_u_y + grad_v_x))[:, None].expand_as(thermal)
    split = energy_split(exx, eyy, exy, ctx.matprop, split_mode=cfg.split_mode, eps_r=cfg.tm_eps_r)
    positive = inplane_positive_potential(split, ctx.matprop, split_mode=cfg.split_mode)
    g = (1.0 - alpha_q) ** 2 + cfg.eta_residual
    density = split["psi_total"] + (g - 1.0) * positive
    return ctx.area64 * torch.sum(ctx.qdata64.quadrature_weights[None, :] * density, dim=1)


def check_step(mechanics, fields, time_s):
    """Errors of one saved network state against the FE solution at its own damage and temperature."""
    u_net = np.stack([fields["u"], fields["v"]], axis=1).astype(np.float64)
    alpha = fields["alpha_p2"].astype(np.float64)
    temperature = fields["temperature_K"].astype(np.float64)
    _fe, u_fe, iterations, residual = mechanics.solve(alpha, temperature, time_s, u_net)
    u_fe = u_fe.numpy()
    diff = u_net - u_fe
    e_net = elastic_energy(mechanics, u_net, alpha, temperature)
    e_fe = elastic_energy(mechanics, u_fe, alpha, temperature)
    out = {"u_rel": float(np.linalg.norm(diff) / max(np.linalg.norm(u_fe), 1e-300)),
           "u_max_rel": float(np.abs(diff).max() / max(np.abs(u_fe).max(), 1e-300)),
           "E_el_net": e_net, "E_el_fe": e_fe,
           "dE_rel": (e_net - e_fe) / max(abs(e_fe), 1e-300),
           "alpha_max": float(alpha.max()),
           "newton_iterations": int(iterations), "newton_residual_inf": float(residual)}
    # Rigid-body part of the error per fragment (pieces separated by fully damaged bands).
    rigid, fragments = rigid_fragment_error(mechanics, diff, fields)
    # Energy excess split by elements: inside the damaged bands and in the intact rest.
    band = np.asarray(fields["alpha_elem"], dtype=np.float64) >= 0.9
    e_band_net = elastic_energy(mechanics, u_net, alpha, temperature, element_mask=band)
    e_band_fe = elastic_energy(mechanics, u_fe, alpha, temperature, element_mask=band)
    out.update({
        "fragments": fragments,
        "u_rel_after_rigid": float(np.linalg.norm(diff - rigid) / max(np.linalg.norm(u_fe), 1e-300)),
        "rigid_share_of_error_norm2": float(np.sum(rigid ** 2) / max(np.sum(diff ** 2), 1e-300)),
        "dE_rel_band": (e_band_net - e_band_fe) / max(abs(e_fe), 1e-300),
        "dE_rel_intact": ((e_net - e_band_net) - (e_fe - e_band_fe)) / max(abs(e_fe), 1e-300),
    })
    return out


def rigid_fragment_error(mechanics, diff, fields, band=0.9, min_vertices=20):
    """Least-squares rigid motion (translation + small rotation) of the error on every fragment.

    Thin wrapper of tools.case_field_maps.fragment_rigid_motion (one
    implementation for the checks and the figures), with the element damage
    of the saved field (``alpha_elem``) and the units of the reports:
    returns the rigid-motion field (V, 2) in mm and {"count", "largest"} with
    centroids in um and motions in nm."""
    from tools.case_field_maps import fragment_rigid_motion

    conn = mechanics.ctx.conn.numpy() if hasattr(mechanics.ctx.conn, "numpy") else np.asarray(mechanics.ctx.conn)
    xy = mechanics.ctx.xy64.numpy()
    rigid, count, info = fragment_rigid_motion(xy, conn, fields["alpha_elem"], diff,
                                               band=band, min_vertices=min_vertices)
    largest = [{"vertices": f["vertices"], "centroid_um": [c * 1e3 for c in f["centroid"]],
                "tx_nm": f["tx"] * 1e6, "ty_nm": f["ty"] * 1e6, "theta_rad": f["theta_rad"],
                "error_share": f["error_share"], "rigid_share": f["rigid_share"]} for f in info]
    return rigid, {"count": count, "largest": largest}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--steps", required=True, help="e.g. 31-38,45-52")
    ap.add_argument("--out", type=Path, default=None, help="JSON (default out/mechanics_check/<run>_mechanics_check.json)")
    args = ap.parse_args()
    out = args.out or (ROOT / "out" / "mechanics_check" / (args.run.name + "_mechanics_check.json"))
    out.parent.mkdir(parents=True, exist_ok=True)

    mechanics = CaseMechanics(args.config)
    with (args.run / "steps.csv").open(encoding="utf-8", newline="") as handle:
        rows = {int(row["step"]): row for row in csv.DictReader(handle)}
    # Steps at which the restart fired (am_iterations.csv), to label the table.
    restarts = set()
    am_path = args.run / "am_iterations.csv"
    if am_path.exists():
        with am_path.open(encoding="utf-8", newline="") as handle:
            restarts = {int(row["step"]) for row in csv.DictReader(handle) if row.get("mechanics_jump_reinit") == "1"}
    result = {"run": str(args.run), "config": str(args.config), "steps": {}}
    print("step  t (s)       alpha_max  restart  u_rel     u_max_rel  dE_rel     | fragments rigid_share u_rel_nonrigid dE_band    dE_intact  | Newton  seconds")
    for step in parse_steps(args.steps):
        path = args.run / "fields" / ("step_%04d.npz" % step)
        if step not in rows or not path.exists():
            print("%4d  (no field file or step row)" % step)
            continue
        start = time.perf_counter()
        entry = check_step(mechanics, np.load(path), float(rows[step]["t"]))
        entry.update({"t_s": float(rows[step]["t"]), "am_iterations": int(rows[step]["am_iterations"]),
                      "restart_in_step": step in restarts, "seconds": time.perf_counter() - start})
        result["steps"][str(step)] = entry
        out.write_bytes((json.dumps(result, indent=1) + "\n").encode("utf-8"))
        print("%4d  %.6f  %.4f     %-7s  %.2e  %.2e   %+.2e  | %5d     %.3f       %.2e       %+.2e  %+.2e  | %3d     %.0f" % (
            step, entry["t_s"], entry["alpha_max"], "yes" if entry["restart_in_step"] else "",
            entry["u_rel"], entry["u_max_rel"], entry["dE_rel"], entry["fragments"]["count"],
            entry["rigid_share_of_error_norm2"], entry["u_rel_after_rigid"], entry["dE_rel_band"],
            entry["dE_rel_intact"], entry["newton_iterations"], entry["seconds"]), flush=True)
    print("written:", out)


if __name__ == "__main__":
    main()

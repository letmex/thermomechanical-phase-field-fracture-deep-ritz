"""Shared-boundary FE chain with fixed/adaptive steps and optional heat solve.

The mechanical and phase equations retain the reference scheme kernels.
Temperature is supplied explicitly or solved by the P1 backward-Euler heat
reference. Equal numerical dt bounds recover the fixed-step special case.
"""

import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from verification._bootstrap import tmcore  # noqa: F401
from tmcore.config import fe_identity_view, load_config
from tmcore.mesh.boundary_spec import load_boundary_file, validate_boundary_spec
from tmcore.mesh.gmsh_io import load_mesh_tensors, parse_mesh_boundary_groups
from tmcore.mesh.p2 import prepare_quadratic_phase_data
from tmcore.physics.material import MaterialProperties
from tmcore.solver.load_path import LoadStepParameters, compute_next_dt, select_step_endpoint
from tmcore.solver.simulation import read_schedule, _prepare_load_path

from . import comsol
from .fem import schemes as S
from .fem.heat import P1HeatSolver
from .fem.mechanics import FEMech

SEN_CASE_T_END = {"tension": 1.50, "cooling": 1.10}
SEN_TIP0_MM, SEN_BAND_YC_MM = (5.0e-3, 5.0e-3), 5.0e-3


def load_mesh_f64(mesh_file):
    """Use the existing float32-promoted mesh and recomputed float64 areas."""
    xy32, conn, _area32 = load_mesh_tensors(mesh_file, torch.device("cpu"))
    xy64, conn = xy32.double(), conn.long()
    x64 = xy64[conn]
    area64 = 0.5 * ((x64[:, 1, 0] - x64[:, 0, 0]) * (x64[:, 2, 1] - x64[:, 0, 1])
                    - (x64[:, 2, 0] - x64[:, 0, 0]) * (x64[:, 1, 1] - x64[:, 0, 1]))
    if bool((area64 <= 0.0).any()):
        raise ValueError("non-CCW element in the converted mesh")
    x, y = xy64[:, 0].numpy(), xy64[:, 1].numpy()
    bottom, top = np.where(y == y.min())[0], np.where(y == y.max())[0]
    anchor = int(np.argmin((x - x.min()) ** 2 + (y - y.min()) ** 2))
    qdata64 = prepare_quadratic_phase_data(xy64, conn)
    return {"xy64": xy64, "conn": conn, "area64": area64,
            "qdata64": qdata64, "V": len(x), "E": int(conn.shape[0]),
            "ndof_p2": int(qdata64.coordinates.shape[0]), "tri": conn.numpy(),
            "bottom": bottom, "top": top, "anchor": anchor}


def build_context(config_path):
    """Construct the shared-boundary FE context for a configured geometry."""
    cfg = config_path if hasattr(config_path, "physical_summary") else load_config(config_path)
    mesh = load_mesh_f64(cfg.mesh_file)
    matprop = MaterialProperties(**{
        key: torch.tensor(getattr(cfg, key), dtype=torch.float64)
        for key in ("mat_E", "mat_nu", "w1", "l0")
    })
    ctx = S.ChainContext(
        xy64=mesh["xy64"], conn=mesh["conn"], area64=mesh["area64"],
        qdata64=mesh["qdata64"], matprop=matprop, gcII=cfg.gcII,
        gcII_factor=cfg.gcII_factor, eta_residual=cfg.eta_residual,
        eps_r=cfg.tm_eps_r, thermal_alpha_T=cfg.thermal_alpha_T,
        thermal_Tref=cfg.thermal_Tref,
        phase_viscous_etaPF_kN_per_mm2_s=cfg.phase_viscous_etaPF_kN_per_mm2_s,
        phase_viscous_dt_s=cfg.load_dt_init_s, bottom=mesh["bottom"],
        top=mesh["top"], anchor=mesh["anchor"], split_mode=cfg.split_mode,
        formulation=cfg.formulation,
    )
    return ctx, mesh, cfg


def _heat_boundary_values(spec, groups, row):
    """Resolve the shared problem-data columns into FE heat arguments."""
    prescribed = {}
    for item in spec.dirichlet:
        if item.field == "T":
            for entity in item.edges:
                for node in groups["line_nodes_by_entity"][entity]:
                    prescribed[node] = float(row[item.column])
    return {
        "dirichlet": prescribed,
        "heat_flux": {entity: (float(row[item.column]) if item.column else 0.0) for item in spec.heat_flux
                      for entity in item.edges},
        "convection": {entity: (item.h_W_per_m2K, float(row[item.column]))
                       for item in spec.convection for entity in item.edges},
        "heat_source": float(row[spec.heat_source_column]) if spec.heat_source_column else None,
    }


def _reaction_groups(spec, geometry, groups):
    """Return energy-conjugate reaction column names and nodal components."""
    result, offsets = [], {"u": 0, "v": 0}
    for item in spec.dirichlet:
        if item.field in offsets:
            side = geometry["field_sides"][item.field][offsets[item.field]]
            offsets[item.field] += 1
            nodes = sorted({node for entity in item.edges
                            for node in groups["line_nodes_by_entity"][entity]})
            result.append(("reaction_%s_%s_kN_per_mm" % (item.field, side),
                           nodes, 0 if item.field == "u" else 1))
    return result


def run_chain(config_path, out_dir, scheme="am_converged", n_steps=None,
              newton_tol=1.0e-13, temperature_provider=None, name="chain",
              tip_origin_mm=SEN_TIP0_MM, band_center_mm=SEN_BAND_YC_MM,
              phase_solver="classic", temperature_provider_id=None, am_max=800):
    """Run the reference chain and save its complete committed state.

    ``temperature_provider(t, row, mesh, cfg)`` can supply nodal temperature;
    omitting it invokes the P1 heat solve. Boundary and load values come from
    the same input files used by tmcore. ``n_steps`` limits the total committed
    count including rows present on resume, not the additional step count.
    ``temperature_provider_id`` explicitly identifies the caller's supplied
    thermal protocol; Python callback contents cannot be automatically hashed.
    ``am_max`` caps the AM iterations of one step (a solver tolerance like
    ``newton_tol``, so not part of the chain identity).  The default 800 can
    leave unstable crack steps unfinished (final AM change up to 2e-2 at the
    cap); the reference chains of the article use 20000 (tools/fe_chain.py).
    """
    if scheme not in {"am_converged", "lagged"}:
        raise ValueError("scheme must be am_converged or lagged")
    if phase_solver not in {"classic", "improved"}:
        raise ValueError("phase_solver must be classic or improved")
    if int(am_max) < 1:
        raise ValueError("am_max must allow at least one AM iteration")
    ctx, mesh, cfg = build_context(config_path)
    ctx.newton_tol = float(newton_tol)
    ctx.am_max = int(am_max)
    path, schedule_digest = _prepare_load_path(read_schedule(cfg.schedule_file), cfg)
    parameters = LoadStepParameters(**{
        key: getattr(cfg, key) for key in LoadStepParameters.__dataclass_fields__
    })
    spec = load_boundary_file(cfg.boundary_file)
    geometry = validate_boundary_spec(spec, cfg.mesh_file, path.columns)
    groups = parse_mesh_boundary_groups(cfg.mesh_file)
    reactions = _reaction_groups(spec, geometry, groups)
    heat_solver = P1HeatSolver(
        mesh["xy64"], mesh["conn"], thermal_k0_W_per_mK=cfg.thermal_k0_W_per_mK,
        thermal_rho_kg_per_m3=cfg.thermal_rho_kg_per_m3,
        thermal_c_J_per_kgK=cfg.thermal_c_J_per_kgK,
        thermal_conductivity_residual=cfg.thermal_conductivity_residual,
        line_edges_by_entity=groups, area_elem_mm2=mesh["area64"],
    )
    V, E = mesh["V"], mesh["E"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path, npz_path = out_dir / (name + ".csv"), out_dir / (name + "_dvert.npz")
    fields = ["t", "dt_s", "dt_reason", "am_iterations", "converged", "seconds",
              "d_max", "inc_max", "Gamma_um", "tip_x_um_thr0.8",
              "top_reaction_kN_per_mm", "top_v_mm", "T_min_K", "T_max_K",
              "kkt_max", "kkt_last", "newton_res_inf", "delta_max"]
    fields.extend(column for column, _nodes, _component in reactions)
    # The controller parameters define the step sequence, so a chain cannot
    # be continued with other ones (chains without this entry are never
    # resumed by this code).
    identity = {"physical": cfg.fe_summary(), "schedule_sha256": schedule_digest,
                "load_controller": {key: getattr(cfg, key)
                                    for key in LoadStepParameters.__dataclass_fields__},
                "scheme": scheme, "phase_solver": phase_solver,
                "temperature_source": "provided" if temperature_provider is not None else "fe",
                "temperature_provider_id": temperature_provider_id}
    a_p2 = np.zeros(mesh["ndof_p2"])
    H_old = (torch.zeros(E, dtype=torch.float64), torch.zeros(E, dtype=torch.float64))
    U, previous_T = torch.zeros((V, 2), dtype=torch.float64), np.full(V, cfg.thermal_initial_K)
    cursor, elapsed, next_dt, next_reason, step = 0, 0.0, cfg.load_dt_init_s, 0, 0
    while cursor < path.n_points and path.endpoint_time_s(cursor) <= elapsed:
        cursor += 1
    d_hist, p2_hist, temp_hist, t_hist = [], [], [], []
    if csv_path.exists():
        with csv_path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        step = len(rows)
        if step:
            if not npz_path.exists():
                raise ValueError("chain CSV has committed rows but its state file is missing")
            with np.load(npz_path, allow_pickle=False) as saved:
                if "state_identity" not in saved or "next_cursor" not in saved:
                    raise ValueError("chain state predates generic load control; use a new output directory")
                if fe_identity_view(json.loads(str(saved["state_identity"]))) != fe_identity_view(identity):
                    raise ValueError("chain physical input or load-path identity mismatch")
                if int(saved["step_count"]) != step:
                    raise ValueError("chain CSV/state committed step counts disagree")
                a_p2, U = saved["last_a_p2"].copy(), torch.as_tensor(saved["U"].copy())
                H_old = tuple(torch.as_tensor(value.copy()) for value in saved["H_old"])
                previous_T = saved["last_temperature"].copy()
                cursor, elapsed = int(saved["next_cursor"]), float(saved["elapsed_time_s"])
                next_dt, next_reason = float(saved["next_dt_s"]), int(saved["next_dt_reason"])
                d_hist = [value.copy() for value in saved["d_vert"].T]
                p2_hist = [value.copy() for value in saved["alpha_p2"].T]
                temp_hist = [value.copy() for value in saved["temperature_K"].T]
                t_hist = list(saved["t"])
                # Resume from the complete committed cursor only; corrupt
                # metadata must not silently select a different physical dt.
                if (not 0 <= cursor <= path.n_points or not np.isfinite(elapsed)
                        or elapsed < 0.0 or elapsed > path.end_time_s
                        or not np.isfinite(next_dt) or not parameters.load_dt_min_s <= next_dt <= parameters.load_dt_max_s
                        or next_reason not in (0, 1, 2, 3)
                        or len(t_hist) != step or len(d_hist) != step
                        or len(p2_hist) != step or len(temp_hist) != step
                        or elapsed != float(rows[-1]["t"]) or elapsed != float(t_hist[-1])):
                    raise ValueError("invalid committed chain cursor, dt or history metadata")
                if ((cursor < path.n_points and path.endpoint_time_s(cursor) <= elapsed)
                        or (cursor > 0 and path.endpoint_time_s(cursor - 1) > elapsed)):
                    raise ValueError("chain key-point cursor does not follow committed time")
                if (a_p2.shape != (mesh["ndof_p2"],) or previous_T.shape != (V,)
                        or U.shape != (V, 2) or any(value.shape != (E,) for value in H_old)):
                    raise ValueError("chain committed field dimensions do not match mesh")
    else:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle, lineterminator="\n").writerow(fields)
    edges = comsol.edges_of(mesh["tri"])
    area_m, grad_m = comsol.p1_operators(mesh["xy64"].numpy() / 1e3, mesh["tri"])
    l0_m = ctx.l0 / 1e3
    while cursor < path.n_points and (n_steps is None or step < n_steps):
        selected = select_step_endpoint(path, cursor, elapsed, next_dt, next_reason, parameters)
        row, dt, endpoint = selected.row, selected.dt_s, selected.time_s
        next_cursor, reason = selected.next_cursor, selected.dt_reason
        ctx.set_time_step(dt)
        ctx.set_boundary_spec(spec, groups, row)
        heat_values = _heat_boundary_values(spec, groups, row)
        t0 = time.perf_counter()
        if temperature_provider is None:
            if not cfg.thermal_damage_conductivity:
                raise ValueError("the formal heat route requires damage-dependent conductivity")
            temp = heat_solver.step(previous_T, dt, alpha=a_p2, **heat_values)
        else:
            temp = np.asarray(temperature_provider(endpoint, row, mesh, cfg), dtype=np.float64)
            if temp.shape != (V,) or not np.all(np.isfinite(temp)):
                raise ValueError("temperature_provider must return one finite value per vertex")
        U0 = ctx.apply_boundary(U, endpoint)
        if scheme == "am_converged":
            result = S.fe_am_step(ctx, a_p2, H_old, temp, U0, solver=phase_solver)
            H_old = (result["pf"]["HI"].clone(), result["pf"]["HII"].clone())
            iterations = len(result["hist"])
            converged = iterations > 1 and result["hist"][-1]["delta_max"] < ctx.am_tol
            diagnostics = {
                "kkt_max": max(item["kkt"] for item in result["hist"]),
                "kkt_last": result["hist"][-1]["kkt"],
                "newton_res_inf": max(item["res_inf"] for item in result["hist"]),
                "delta_max": result["hist"][-1]["delta_max"],
            }
        else:
            result = S.lagged_step(ctx, a_p2, H_old, temp, U0)
            H_old, iterations, converged = result["H"], 1, True
            diagnostics = {"kkt_max": result["kkt"], "kkt_last": result["kkt"],
                           "newton_res_inf": result["res_inf"], "delta_max": float("nan")}
        x, U = np.asarray(result["x"]), result["U"]
        inc_max = float(np.max(x - a_p2))
        internal = np.ones(V, dtype=bool)
        internal[list(heat_values["dirichlet"])] = False
        dT = float(np.max(np.abs(temp[internal] - previous_T[internal]))) if np.any(internal) else 0.0
        # Same controller call as the tmcore loop: the growth bound refers to
        # the requested step, so a key-point cut does not reset it.
        proposal = compute_next_dt(dt, inc_max, dT, parameters,
                                   requested_dt_s=selected.requested_dt_s,
                                   am_reached_iteration_limit=not converged and iterations >= ctx.am_max)
        next_dt, next_reason = proposal.dt_s, proposal.dt_reason
        fe = FEMech(ctx.xy64, ctx.conn, ctx.area64, ctx.qdata64, x, temp,
                    ctx.matprop, eta_residual=ctx.eta_residual, eps_r=ctx.eps_r,
                    thermal_alpha_T=ctx.thermal_alpha_T, thermal_Tref=ctx.thermal_Tref,
                    line_edges_by_entity=ctx.line_edges_by_entity, traction=ctx.traction,
                    split_mode=ctx.split_mode, thermal_strain=ctx.thermal_strain)
        d_v = x[:V]
        output = {"t": endpoint, "dt_s": dt, "dt_reason": reason,
                  "am_iterations": iterations, "converged": int(converged),
                  "seconds": time.perf_counter() - t0, "d_max": float(d_v.max()),
                  "inc_max": inc_max, "top_v_mm": ctx.top_displacement or 0.0,
                  "T_min_K": float(temp.min()), "T_max_K": float(temp.max()),
                  "Gamma_um": comsol.crack_length(d_v, mesh["tri"], area_m, grad_m, l0_m) * 1e6}
        output.update(diagnostics)
        tip, _ = comsol.tip_x(mesh["xy64"].numpy() / 1e3, d_v, edges, 0.8,
                              np.asarray(tip_origin_mm) / 1e3, l0_m, band_center_mm / 1e3)
        output["tip_x_um_thr0.8"] = tip * 1e6
        residual = fe.residual(U).reshape(-1, 2)
        for column, nodes, component in reactions:
            output[column] = float(residual[torch.as_tensor(nodes), component].sum())
        output["top_reaction_kN_per_mm"] = output.get("reaction_v_top_kN_per_mm", float("nan"))
        with csv_path.open("a", newline="", encoding="utf-8") as handle:
            csv.writer(handle, lineterminator="\n").writerow([output[key] for key in fields])
        d_hist.append(d_v.copy())
        p2_hist.append(x.copy())
        temp_hist.append(temp.copy())
        t_hist.append(endpoint)
        step += 1
        cursor, elapsed, a_p2, previous_T = next_cursor, endpoint, x.copy(), temp.copy()
        np.savez_compressed(
            npz_path, t=np.asarray(t_hist), d_vert=np.stack(d_hist, 1),
            alpha_p2=np.stack(p2_hist, 1), temperature_K=np.stack(temp_hist, 1),
            xy=mesh["xy64"].numpy(), tri=mesh["tri"], last_a_p2=a_p2,
            H_old=np.stack([value.numpy() for value in H_old]), U=U.numpy(),
            last_temperature=previous_T, next_cursor=cursor, elapsed_time_s=elapsed,
            next_dt_s=next_dt, next_dt_reason=next_reason, step_count=step,
            state_identity=json.dumps(identity, sort_keys=True),
        )
    return csv_path


def run_sen_chain(config_path, case, out_dir, scheme="am_converged",
                  n_steps=None, newton_tol=1.0e-13):
    """Run the SEN given-temperature comparison through the common path."""
    if case not in SEN_CASE_T_END:
        raise ValueError("case must be tension or cooling")

    def provided_temperature(_t, row, mesh, _cfg):
        return np.full(mesh["V"], row["thermal_T_top_K"])

    return run_chain(config_path, out_dir, scheme=scheme, n_steps=n_steps,
                     newton_tol=newton_tol, temperature_provider=provided_temperature,
                     name="chain_%s_%s" % (case, scheme),
                     temperature_provider_id="uniform thermal_T_top_K from schedule")


def read_chain_csv(path):
    """Read numeric chain diagnostics, including empty-run headers."""
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows, fields = list(reader), reader.fieldnames or []
    return {key: np.asarray([float(row[key]) if row[key] not in ("", "nan", "None")
                             else np.nan for row in rows]) for key in fields}

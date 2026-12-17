"""Simulation: initialization, load-step loop, resume.

Fresh run: networks initialized with fixed seeds (mechanics seed 13
Xavier; phase net seed 13 with zeroed output weights and bias -2 so the
decoded alpha starts at exactly 0; temperature net seed 10013 with zeroed
output).  Resume: physical configuration must match the checkpoint; solver
numerics may differ and are logged.

There is no pretraining step; the phase network is initialized
independently with its own seed.
"""

import time
import hashlib
import json
import math
from pathlib import Path

import torch

from ..config import StepState
from ..io.outputs import (
    LiveRecorder, RunLog, append_am_iteration_row, append_step_row, append_trend_gate_row,
    save_step_fields,
)
from ..io.checkpoint import save_step_checkpoint
from ..mesh.gmsh_io import load_mesh_tensors
from ..mesh.p2 import prepare_quadratic_phase_data
from ..mesh.boundary_spec import load_boundary_file, validate_boundary_spec
from ..mesh.gmsh_io import parse_mesh_boundary_groups
from ..nn.mlp import MechanicsNet, init_xavier, zero_output_layer
from ..nn.fields import TemperatureField, thermal_load_scale_K
from ..physics.material import MaterialProperties, PFFModel
from ..physics.history import initialize_history


def read_schedule(path):
    """Read numeric load rows while retaining problem-data columns.

    The legacy aliases are still emitted for the existing solver path.  Every
    additional numeric column is retained under its CSV spelling so a
    boundary-data file can select heat flux, convection, traction, or a
    volumetric source without changing this method.
    """
    import csv

    rows = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(
            line for line in handle if line.strip() and not line.lstrip().startswith("#")
        )
        if reader.fieldnames is None:
            raise ValueError("cooling schedule file is empty: %s" % path)
        for row in reader:
            normalized = {
                str(k).strip().lower(): v for k, v in row.items() if k is not None
            }
            settings = {}
            # Preserve the original header spelling for BoundarySpec column
            # references; aliases below keep the historical API unchanged.
            for raw_key, raw_value in row.items():
                if raw_key is None or raw_value in (None, ""):
                    continue
                try:
                    settings[str(raw_key).strip()] = float(raw_value)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        "schedule column %r must be numeric" % raw_key
                    ) from exc
            for key, value in normalized.items():
                if value not in (None, ""):
                    try:
                        settings[key] = float(value)
                    except (TypeError, ValueError) as exc:
                        raise ValueError(
                            "schedule column %r must be numeric" % key
                        ) from exc
            for key in ("thermal_t_top_k", "top_k", "ttop_k"):
                if normalized.get(key) not in (None, ""):
                    settings["T_top_K"] = float(normalized[key])
                    break
            for key in ("thermal_time_step_s", "dt_s", "time_step_s"):
                if normalized.get(key) not in (None, ""):
                    settings["dt_s"] = float(normalized[key])
                    break
            for key in ("mechanics_top_v_mm", "top_v_mm", "top_v"):
                if normalized.get(key) not in (None, ""):
                    settings["top_v_mm"] = float(normalized[key])
                    break
            if "dt_s" in settings and settings["dt_s"] <= 0.0:
                raise ValueError("schedule dt_s must be positive")
            rows.append(settings)
    if not rows:
        raise ValueError("cooling schedule file is empty: %s" % path)
    return rows


def build_models(cfg, device):
    """(mech_net, phase_net, temp_field) with the production initialization."""
    input_dimension = 2 + 4 * len(cfg.mechanics_fourier_frequencies)
    torch.manual_seed(cfg.mechanics_network_seed)
    mech_net = MechanicsNet(
        input_dimension, 2, cfg.mechanics_hidden_layers, cfg.mechanics_neurons,
        init_coeff=cfg.mechanics_init_coeff,
    )
    init_xavier(mech_net)
    # Phase network: seeded Xavier initialization (constructed with the
    # mechanics net's output width so that the seeded draws match production),
    # then the single-output head with zero weights and bias -2 (the exact
    # alpha = 0 endpoint of the affine decode raw/4 + 1/2).  With the old 4x800
    # size and equal seeds the hidden layers are bitwise the mechanics net's,
    # which is what production copy-init reproduced; with the 8x256 default
    # it is a fresh seeded initialization.
    torch.manual_seed(cfg.phase_network_seed)
    phase_net = MechanicsNet(
        input_dimension, 2, cfg.phase_hidden_layers, cfg.phase_neurons,
        init_coeff=cfg.mechanics_init_coeff,
    )
    init_xavier(phase_net)
    phase_net.output_layer = torch.nn.Linear(cfg.phase_neurons, 1)
    with torch.no_grad():
        phase_net.output_layer.weight.zero_()
        phase_net.output_layer.bias.fill_(-2.0)
    torch.manual_seed(cfg.thermal_network_seed)
    thermal_frequencies = tuple(cfg.thermal_fourier_frequencies)
    thermal_net = MechanicsNet(
        2 + 4 * len(thermal_frequencies), 1, cfg.thermal_hidden_layers, cfg.thermal_neurons,
        init_coeff=cfg.mechanics_init_coeff,
    )
    init_xavier(thermal_net)
    # Zero output: the first step starts from the Dirichlet blend alone.
    zero_output_layer(thermal_net, bias_value=0.0)
    diffusivity_mm2_per_s = (
        cfg.thermal_k0_W_per_mK / (cfg.thermal_rho_kg_per_m3 * cfg.thermal_c_J_per_kgK) * 1.0e6
    )
    temp_field = TemperatureField(
        thermal_net.to(device), cfg.domain_extrema, thermal_frequencies,
        diffusivity_mm2_per_s, cfg.thermal_initial_K,
        scale_floor_K=cfg.thermal_output_scale_floor_K,
    )
    return mech_net.to(device), phase_net.to(device), temp_field


def _schedule_step(cfg, step_state, schedule_rows, step_index, dt_override=None):
    """Apply one schedule row (top temperature, dt, top displacement)."""
    row = schedule_rows[step_index]
    if "T_top_K" in row:
        step_state.top_temperature_K = row["T_top_K"]
    if dt_override is not None:
        step_state.time_step_s = float(dt_override)
    elif "dt_s" in row:
        step_state.time_step_s = row["dt_s"]
    step_state.top_displacement_mm = float(row.get("top_v_mm", 0.0))
    return step_state.top_temperature_K


def _apply_boundary_data_step(cfg, step_state, row, boundary_spec,
                             line_edges_by_entity=None):
    """Resolve one row's problem-data boundary columns into field lifts."""
    grouped = boundary_spec.dirichlet_fields

    # ``validate_boundary_spec`` returns side lists in declaration order.  A
    # small entity-to-side map makes runtime values independent of declaration
    # order and keeps the data file solver-neutral.
    if line_edges_by_entity is None:
        line_edges_by_entity = parse_mesh_boundary_groups(cfg.mesh_file)
    import numpy as np
    from ..mesh.gmsh_io import parse_mesh_vertices
    x, y, _tri, _area = parse_mesh_vertices(cfg.mesh_file)
    coords = np.column_stack((x, y))
    bounds = (coords[:, 0].min(), coords[:, 0].max(),
              coords[:, 1].min(), coords[:, 1].max())

    def side_for_edges(edges):
        nodes = sorted({n for edge in edges for n in edge})
        vals = coords[nodes]
        x0, x1, y0, y1 = bounds
        # Use the same relative geometric tolerance as BoundarySpec validation.
        tolerance = 1.e-12 * max(x1 - x0, y1 - y0)
        if np.all(np.abs(vals[:, 1] - y0) <= tolerance): return "bottom"
        if np.all(np.abs(vals[:, 1] - y1) <= tolerance): return "top"
        if np.all(np.abs(vals[:, 0] - x0) <= tolerance): return "left"
        if np.all(np.abs(vals[:, 0] - x1) <= tolerance): return "right"
        raise ValueError("essential boundary is not on the bounding box")

    def resolved(field):
        result = []
        for item in grouped[field]:
            value = 0.0 if not item.column else row.get(item.column)
            if value is None:
                raise ValueError("schedule row is missing boundary column %r" % item.column)
            edges = [line_edges_by_entity["line_edges_by_entity"][entity]
                     for entity in item.edges]
            result.append((side_for_edges([edge for group in edges for edge in group]),
                           float(value)))
        return result

    step_state.u_side_values = resolved("u")
    step_state.v_side_values = resolved("v")
    step_state.temperature_side_values = resolved("T")
    t_nodes = set()
    for item in boundary_spec.dirichlet:
        if item.field == "T":
            for entity in item.edges:
                t_nodes.update(line_edges_by_entity["line_nodes_by_entity"][entity])
    step_state.temperature_dirichlet_nodes = torch.as_tensor(
        sorted(t_nodes), dtype=torch.long
    ) if t_nodes else None
    essential = {}
    for item in boundary_spec.dirichlet:
        if item.field not in {"u", "v"}:
            continue
        edges = [line_edges_by_entity["line_edges_by_entity"][entity]
                 for entity in item.edges]
        side = side_for_edges([edge for group in edges for edge in group])
        nodes = sorted({node for group in edges for edge in group for node in edge})
        essential["%s_%s" % (item.field, side)] = torch.as_tensor(
            nodes, dtype=torch.long
        )
    step_state.essential_node_groups = essential
    step_state.anchor_xy_mm = boundary_spec.anchor_xy_mm
    step_state.line_edges_by_entity = line_edges_by_entity
    step_state.heat_flux_values = {
        entity: row.get(item.column) if item.column else 0.0
        for item in boundary_spec.heat_flux for entity in item.edges
    }
    step_state.convection_values = {
        entity: {"h_W_per_m2K": item.h_W_per_m2K,
                 "T_inf_K": row.get(item.column)}
        for item in boundary_spec.convection for entity in item.edges
    }
    # Entries may prescribe different components on the same entity.  Merge
    # those components rather than overwriting the earlier traction entry.
    traction_values = {}
    for item in boundary_spec.traction:
        for entity in item.edges:
            components = list(traction_values.get(entity, (0.0, 0.0)))
            for component, column in enumerate(item.columns):
                if column:
                    if row.get(column) is None:
                        raise ValueError("schedule row is missing traction column %r" % column)
                    components[component] = float(row[column])
            traction_values[entity] = tuple(components)
    step_state.traction_values = traction_values
    step_state.heat_source_Q_W_per_m3 = (
        row.get(boundary_spec.heat_source_column)
        if boundary_spec.heat_source_column else None
    )
    for item in boundary_spec.heat_flux:
        if item.column and row.get(item.column) is None:
            raise ValueError("schedule row is missing boundary column %r" % item.column)
    for item in boundary_spec.convection:
        if row.get(item.column) is None:
            raise ValueError("schedule row is missing boundary column %r" % item.column)
    for item in boundary_spec.traction:
        if any(column and row.get(column) is None for column in item.columns):
            raise ValueError("schedule row is missing traction column(s) %r" % (item.columns,))
    if boundary_spec.heat_source_column and row.get(boundary_spec.heat_source_column) is None:
        raise ValueError("schedule row is missing boundary column %r" % boundary_spec.heat_source_column)


def _prepare_load_path(schedule_rows, cfg):
    """Normalize time aliases and inherited load cells before validation.

    Legacy rows may omit dt or a previously supplied load.  Those omissions
    inherit the prior value; only the two historical T/v loads have known
    first-row defaults.  A new column lacking an initial value is an error.
    Redundant dt aliases are removed so time-step metadata is never treated
    as an interpolated physical load column.
    """
    from .load_path import build_load_path

    dt_keys = {"dt_s", "thermal_time_step_s", "time_step_s"}
    t_keys = {"t_top_k", "thermal_t_top_k", "top_k", "ttop_k"}
    v_keys = {"top_v_mm", "mechanics_top_v_mm", "top_v"}
    all_keys = set().union(*(set(row) for row in schedule_rows))
    explicit_time = any(str(key).lower() == "time_s" for key in all_keys)
    columns = {key for key in all_keys
               if str(key).lower() not in dt_keys | {"time_s"}}
    columns.update(("T_top_K", "top_v_mm"))
    inherited = {}
    for key in columns:
        if str(key).lower() in t_keys:
            inherited[key] = float(cfg.thermal_initial_K)
        elif str(key).lower() in v_keys:
            inherited[key] = 0.0
    current_dt = float(cfg.load_dt_init_s)
    normalized = []
    for index, raw in enumerate(schedule_rows):
        timing = {str(key).lower(): value for key, value in raw.items()
                  if str(key).lower() in dt_keys | {"time_s"}}
        if explicit_time:
            if "time_s" not in timing or any(key in timing for key in dt_keys):
                raise ValueError("key-point rows require time_s and must not contain dt")
        else:
            for key in ("dt_s", "thermal_time_step_s", "time_step_s"):
                if key in timing:
                    current_dt = float(timing[key])
                    break
        values = dict(inherited)
        values.update({key: value for key, value in raw.items()
                       if str(key).lower() not in dt_keys | {"time_s"}})
        # Synchronize known aliases only when the row supplies that load.
        for names, canonical in ((t_keys, "T_top_K"), (v_keys, "top_v_mm")):
            provided = [value for key, value in raw.items() if str(key).lower() in names]
            if provided:
                value = float(provided[-1])
                for key in columns:
                    if str(key).lower() in names:
                        values[key] = value
                values[canonical] = value
        missing = sorted(key for key in columns if key not in values)
        if missing:
            raise ValueError("initial load value missing at row %d for columns %s"
                             % (index, missing))
        inherited = dict(values)
        values["time_s" if explicit_time else "dt_s"] = (
            float(timing["time_s"]) if explicit_time else current_dt
        )
        normalized.append(values)
    _check_initial_boundary_temperature(normalized, columns, t_keys, cfg, explicit_time)
    path = build_load_path(normalized)
    if path.start_time_s < 0.0:
        raise ValueError("load-path time_s must be non-negative")
    digest_data = {"rows": path.rows, "source_dt_s": path.source_dt_s}
    digest = hashlib.sha256(json.dumps(
        digest_data, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")).hexdigest()
    return path, digest


# Absolute tolerance (K) between the t = 0 boundary temperature of a key-point
# table and thermal_initial_K; schedules write both with repr() round-trip.
INITIAL_TEMPERATURE_TOL_K = 1.0e-9


def _check_initial_boundary_temperature(rows, columns, t_keys, cfg, explicit_time):
    """The prescribed top temperature at t = 0 must equal the initial field.

    A key-point table that starts at t = 0 with T_top != thermal_initial_K
    makes the first load step apply that difference as an unintended jump
    (a schedule starting at 773.15 K with T0 = 533.15 K broke the plate in
    the first step).
    Legacy per-row dt tables have no t = 0 row and are not checked.
    """
    if not (explicit_time and rows) or float(rows[0]["time_s"]) != 0.0:
        return
    initial = float(cfg.thermal_initial_K)
    for key in sorted(columns):
        if str(key).lower() in t_keys:
            value = float(rows[0][key])
            if abs(value - initial) > INITIAL_TEMPERATURE_TOL_K:
                raise ValueError(
                    "schedule column %r is %r K at t = 0 but thermal_initial_K is %r K"
                    % (key, value, initial))


# Committed step ends accumulate rounding (twenty 0.0025 s steps after the
# 0.8 s key point end at 0.849999999999999 s), so a step end within a
# relative 1e-12 of a requested stop time counts as reaching it.
STOP_TIME_REL_TOL = 1.0e-12


def stop_time_reached(time_s, stop_time_s):
    """True when the committed load time has reached the optional stop time."""
    return stop_time_s is not None and time_s >= stop_time_s * (1.0 - STOP_TIME_REL_TOL)


def run_simulation(cfg, run_dir, device, max_steps=None, resume_checkpoint=None,
                   log=None, stop_time_s=None):
    """Run the load-step loop; returns the final step index.

    ``max_steps`` bounds the total number of committed steps (resumed ones
    included); ``stop_time_s`` ends the run after the first step that ends
    at or after that load time.  Neither is part of the configuration, so a
    run stopped by either resumes later with the same configuration.

    On a CUDA device the whole run executes on one dedicated stream, which
    lets the training blocks replay their epochs from CUDA graphs
    (solver/replay.py; results bitwise identical to eager execution).
    """
    from .replay import run_stream

    with run_stream(device):
        return _run_simulation(cfg, run_dir, device, max_steps=max_steps,
                               resume_checkpoint=resume_checkpoint, log=log,
                               stop_time_s=stop_time_s)


def _run_simulation(cfg, run_dir, device, max_steps=None, resume_checkpoint=None,
                    log=None, stop_time_s=None):
    """Body of run_simulation (runs on the run's stream)."""
    if stop_time_s is not None:
        stop_time_s = float(stop_time_s)
        if not (math.isfinite(stop_time_s) and stop_time_s > 0.0):
            raise ValueError("stop_time_s must be a finite positive load time")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log = log or RunLog(run_dir)
    live = LiveRecorder(run_dir)

    schedule_rows = read_schedule(cfg.schedule_file)
    load_path, schedule_digest = _prepare_load_path(schedule_rows, cfg)
    from .load_path import LoadStepParameters, compute_next_dt, select_step_endpoint
    parameters = LoadStepParameters(
        cfg.load_dt_init_s, cfg.load_dt_min_s, cfg.load_dt_max_s,
        cfg.load_inc_target, cfg.load_dT_target_K,
        cfg.load_dt_growth_max, cfg.load_dt_shrink_min,
        cfg.load_jump_inc_threshold,
    )

    inp, T_conn, area_T = load_mesh_tensors(cfg.mesh_file, device)
    data = prepare_quadratic_phase_data(inp, T_conn)
    boundary_spec = load_boundary_file(cfg.boundary_file)
    validate_boundary_spec(boundary_spec, cfg.mesh_file,
                           schedule_columns=set(load_path.columns))
    required_columns = {item.column for item in boundary_spec.dirichlet if item.column}
    required_columns.update(item.column for item in boundary_spec.heat_flux if item.column)
    required_columns.update(item.column for item in boundary_spec.convection)
    required_columns.update(column for item in boundary_spec.traction
                            for column in item.columns if column)
    if boundary_spec.heat_source_column:
        required_columns.add(boundary_spec.heat_source_column)
    missing_rows = [index for index, row in enumerate(load_path.rows)
                    if any(row.get(column) is None for column in required_columns)]
    if missing_rows:
        raise ValueError("boundary load columns missing in schedule rows %s" % missing_rows[:5])
    boundary_groups = parse_mesh_boundary_groups(cfg.mesh_file)
    # The boundary file is the sole source of reaction node sets.
    groups = boundary_groups["line_nodes_by_entity"]
    v_nodes = sorted({node for item in boundary_spec.dirichlet if item.field == "v"
                      for entity in item.edges for node in groups[entity]})
    roller_nodes = torch.as_tensor(v_nodes, dtype=torch.long, device=device)
    top_nodes = roller_nodes[
        torch.isclose(inp[roller_nodes, 1], inp[:, 1].max(), atol=1e-12)
    ] if roller_nodes.numel() else roller_nodes
    matprop = MaterialProperties(
        mat_E=torch.tensor(cfg.mat_E, device=device),
        mat_nu=torch.tensor(cfg.mat_nu, device=device),
        w1=torch.tensor(cfg.w1, device=device),
        l0=torch.tensor(cfg.l0, device=device),
    )
    pffmodel = PFFModel()
    mech_net, phase_net, temp_field = build_models(cfg, device)

    history = initialize_history(
        area_T, int(inp.shape[0]), int(data.coordinates.shape[0]), device, inp.dtype
    )
    step_state = StepState(
        previous_temperature_K=torch.full(
            (inp.shape[0],), float(cfg.thermal_initial_K), device=device, dtype=inp.dtype
        ),
        time_step_s=0.01,
        top_temperature_K=cfg.thermal_initial_K,
    )

    # One load-path cursor is used for both fixed and adaptive numerical
    # parameters.  A t=0 key point initializes the loads without a solve.
    cursor = 1 if load_path.start_time_s == 0.0 else 0
    elapsed_time_s = 0.0
    next_dt = parameters.load_dt_init_s
    next_reason = 0
    start_step = 0
    if load_path.start_time_s > 0.0:
        log.write("load table has no t=0 key point; holding its first load before %.17g s"
                  % load_path.start_time_s)
    if resume_checkpoint is not None:
        from ..io.checkpoint import load_step_checkpoint

        payload = load_step_checkpoint(resume_checkpoint, cfg, device)
        start_step = int(payload["next_step_index"])
        if max_steps is not None and start_step >= max_steps:
            raise ValueError("checkpoint already reaches requested step count %d" % max_steps)
        mech_net.load_state_dict({k: v.to(device) for k, v in payload["mech_net"].items()})
        phase_net.load_state_dict({k: v.to(device) for k, v in payload["phase_net"].items()})
        # The temperature network holds no physical state (only the per-step
        # correction; T_{n-1} comes from previous_temperature_K), so a stored
        # network of another architecture (e.g. a converted production
        # checkpoint with the former Tanh net) is replaced by the fresh one.
        try:
            temp_field.net.load_state_dict(
                {k: v.to(device) for k, v in payload["thermal_net"].items()}
            )
        except (RuntimeError, KeyError) as exc:
            log.write("temperature network not restored (%s); starting from the "
                      "fresh network" % str(exc).splitlines()[0])
        step_state.thermal_last_increment_K = float(
            payload.get("thermal_last_increment_K", 0.0))
        history, step_state.previous_temperature_K = _restore_history(
            payload, area_T, inp, data, device
        )
        state = payload.get("load_path_state")
        if state is None:
            # An old checkpoint has no adaptive proposal.  Its endpoint can
            # only be reconstructed unambiguously for fixed numerical bounds.
            if parameters.load_dt_min_s != parameters.load_dt_max_s:
                raise ValueError("legacy checkpoint has no adaptive load-path state")
            if load_path.source_dt_s is None:
                prior = 0.0
                for point_index in range(cursor, load_path.n_points):
                    point_time = load_path.endpoint_time_s(point_index)
                    if not math.isclose(point_time - prior, parameters.load_dt_init_s,
                                        rel_tol=1.0e-12, abs_tol=0.0):
                        raise ValueError("legacy checkpoint cannot recover this key-point cursor")
                    prior = point_time
            cursor += start_step
            if cursor > load_path.n_points:
                raise ValueError("checkpoint step index exceeds the load table")
            elapsed_time_s = (0.0 if start_step == 0 else
                              load_path.endpoint_time_s(cursor - 1))
            log.write("legacy checkpoint: reconstructed time from load-table endpoint index")
        else:
            if state.get("version") != 1 or state.get("schedule_sha256") != schedule_digest:
                raise ValueError("checkpoint load-path state or schedule does not match")
            cursor = int(state["next_keypoint_index"])
            elapsed_time_s = float(state["time_s"])
            next_dt = float(state["next_dt_s"])
            next_reason = int(state["next_dt_reason"])
            if (not 0 <= cursor <= load_path.n_points
                    or not math.isfinite(elapsed_time_s) or elapsed_time_s < 0.0
                    or elapsed_time_s > load_path.end_time_s
                    or not math.isfinite(next_dt) or next_dt <= 0.0
                    or next_reason not in (0, 1, 2, 3)):
                raise ValueError("checkpoint contains invalid load-path state")
            if cursor < load_path.n_points and elapsed_time_s >= load_path.endpoint_time_s(cursor):
                raise ValueError("checkpoint cursor does not follow committed time")
            if cursor > 0 and elapsed_time_s < load_path.endpoint_time_s(cursor - 1):
                raise ValueError("checkpoint time precedes its previously reached key point")
        if cursor >= load_path.n_points:
            raise ValueError("checkpoint already reaches the end of the load path")
        if stop_time_reached(elapsed_time_s, stop_time_s):
            raise ValueError("checkpoint already reaches the requested stop time %.17g s"
                             % stop_time_s)
        log.write("resumed from %s at step %d" % (resume_checkpoint, start_step))

    # A t=0 row is problem data only: it supplies the initial boundary values,
    # but the committed initial temperature remains thermal_initial_K.
    if elapsed_time_s == 0.0 and load_path.start_time_s == 0.0:
        initial_row = load_path.value_at_endpoint(0)
        _schedule_step(cfg, step_state, [initial_row], 0)
        _apply_boundary_data_step(cfg, step_state, initial_row, boundary_spec, boundary_groups)

    step_index = start_step
    last_executed_index = start_step - 1
    while (cursor < load_path.n_points
           and (max_steps is None or step_index < max_steps)
           and not stop_time_reached(elapsed_time_s, stop_time_s)):
        selected = select_step_endpoint(
            load_path, cursor, elapsed_time_s, next_dt, next_reason, parameters
        )
        row, actual_dt, endpoint = selected.row, selected.dt_s, selected.time_s
        next_cursor, dt_reason = selected.next_cursor, selected.dt_reason
        _schedule_step(cfg, step_state, [row], 0, dt_override=actual_dt)
        _apply_boundary_data_step(cfg, step_state, row, boundary_spec, boundary_groups)
        # Per-step temperature data and correction scale: the change imposed
        # by the Dirichlet data, the natural loads, or the last committed
        # interior change, whichever is largest (TemperatureField).
        thermal_extent_mm = max(cfg.domain_x_max - cfg.domain_x_min,
                                cfg.domain_y_max - cfg.domain_y_min)
        step_state.thermal_scale_K = temp_field.prepare_step(
            inp, step_state.previous_temperature_K, step_state.temperature_side_values,
            step_state.time_step_s,
            load_scale_K=max(float(step_state.thermal_last_increment_K),
                             thermal_load_scale_K(step_state, cfg, thermal_extent_mm)),
        )
        # Clone before AM commits T_prev.  The controller must compare the
        # newly committed field to the preceding step even after an in-place
        # commit replaces or modifies StepState.previous_temperature_K.
        previous_temperature = step_state.previous_temperature_K.detach().clone()
        step_t0 = time.perf_counter()
        from .am_step import run_load_step

        # Live record of this step for the monitor (rewritten per AM iteration).
        live.begin_step(step_index, endpoint)
        result = run_load_step(
            mech_net, phase_net, temp_field, inp, T_conn, area_T, data,
            history, matprop, pffmodel, cfg, step_state, top_nodes=top_nodes,
            on_iteration=live.record,
        )
        seconds = time.perf_counter() - step_t0
        inc_max = float(result.am_logs[-1].inc_max) if result.am_logs else 0.0
        temperature_delta = torch.abs(result.temperature_K.reshape(-1) - previous_temperature.reshape(-1))
        essential_T = step_state.temperature_dirichlet_nodes
        if essential_T is not None and essential_T.numel() > 0:
            mask = torch.ones(temperature_delta.numel(), dtype=torch.bool,
                              device=temperature_delta.device)
            mask[essential_T.to(temperature_delta.device)] = False
            temperature_delta = temperature_delta[mask]
        delta_temperature = (float(temperature_delta.max().detach().cpu())
                             if temperature_delta.numel() else 0.0)
        step_state.thermal_last_increment_K = delta_temperature
        am_limit = (not result.converged and
                    result.iterations_used >= cfg.fixed_load_am_max_iterations)
        # The growth bound refers to the requested step, so a key-point cut
        # does not reset the controller's step memory (see compute_next_dt).
        proposal = compute_next_dt(
            actual_dt, inc_max, delta_temperature, parameters,
            requested_dt_s=selected.requested_dt_s,
            am_reached_iteration_limit=am_limit,
        )
        # The current row records the reason for its actual dt.  This new
        # proposal/reason belongs to the next step and is saved for resume.
        next_dt, next_reason = proposal.dt_s, proposal.dt_reason
        cursor, elapsed_time_s = next_cursor, endpoint
        step_state.load_time_s = elapsed_time_s
        step_state.load_next_keypoint_index = cursor
        step_state.load_next_dt_s = next_dt
        step_state.load_next_dt_reason = next_reason
        step_state.load_schedule_sha256 = schedule_digest
        for entry in result.am_logs:
            append_am_iteration_row(run_dir, step_index, entry)
        if cfg.fixed_load_am_trend_gate:
            # Decision path of the trend gate, one row per AM iteration.
            for entry in result.am_logs:
                append_trend_gate_row(run_dir, step_index, entry.iteration, entry.trend)
        append_step_row(
            run_dir, step_index, elapsed_time_s, result.am_logs,
            result.temperature_K, result.alpha_committed_p2, seconds,
            top_v_mm=step_state.top_displacement_mm,
            top_reaction_kN_per_mm=result.top_reaction_kN_per_mm,
            dt_s=actual_dt, dt_reason=dt_reason,
            reaction_values=getattr(result, "reactions", None),
        )
        save_step_fields(run_dir, step_index, inp, T_conn, data, result, history)
        save_step_checkpoint(
            run_dir, step_index, elapsed_time_s, cfg, mech_net, phase_net, temp_field,
            history, step_state,
        )
        log.write(
            "step %d (t=%.17g s, dt=%.17g, reason=%d): %d AM iterations, "
            "converged=%s, alpha_max=%.6f, T-scale=%.4g K, dT_int=%.4g K, %.1f s"
            % (step_index, elapsed_time_s, actual_dt, dt_reason,
               result.iterations_used, result.converged,
               float(torch.max(result.alpha_committed_p2).detach().cpu()),
               float(step_state.thermal_scale_K), delta_temperature, seconds)
        )
        last_executed_index = step_index
        step_index += 1
    if stop_time_reached(elapsed_time_s, stop_time_s) and cursor < load_path.n_points:
        log.write("reached the requested stop time %.17g s at t=%.17g s"
                  % (stop_time_s, elapsed_time_s))
    return last_executed_index


def _restore_history(payload, area_T, inp, data, device):
    """Rebuild the committed state from a checkpoint payload."""
    from ..physics.history import HistoryState

    dtype = inp.dtype
    history = HistoryState(
        HI=torch.as_tensor(payload["HI_old"], device=device, dtype=dtype).reshape(-1),
        HII=torch.as_tensor(payload["HII_old"], device=device, dtype=dtype).reshape(-1),
        He=torch.as_tensor(payload["He"], device=device, dtype=dtype).reshape(-1),
        alpha_old=torch.as_tensor(payload["alpha_old"], device=device, dtype=dtype).reshape(-1),
        alpha_old_quadratic=torch.as_tensor(
            payload["alpha_old_quadratic"], device=device, dtype=dtype
        ).reshape(-1),
    )
    if history.HI.numel() != area_T.numel():
        raise ValueError("checkpoint HI size does not match the mesh")
    if history.alpha_old.numel() != inp.shape[0]:
        raise ValueError("checkpoint alpha_old size does not match the mesh")
    if history.alpha_old_quadratic.numel() != data.coordinates.shape[0]:
        raise ValueError("checkpoint alpha_old_quadratic size does not match the mesh")
    previous_temperature = torch.as_tensor(
        payload["previous_temperature_K"], device=device, dtype=dtype
    ).reshape(-1)
    if previous_temperature.numel() != inp.shape[0]:
        raise ValueError("checkpoint previous temperature size does not match the mesh")
    return history, previous_temperature

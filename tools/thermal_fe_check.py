"""Thermal-block check: tmcore temperature vs the P1 FE heat solution.

Runs only the tmcore thermal block (the TemperatureField and
optimizer sequence of the given configuration) along a prescribed sequence
of step ends, with zero damage, and compares the network temperature with
the P1 finite-element heat solution of the same discrete equation (same
mesh, element-mean storage, damage-dependent conductivity):

  * same-start: one FE step from the network's own previous temperature,
    i.e. the error made by the thermal block in this step alone;
  * chained: the FE chain from the initial temperature (accumulated error).

Typical use: the thermal shock of the notched specimen (top edge 773.15 -> 373.15 K within 1 ns), where
the interior stays hot behind a sub-micrometre boundary layer.  The step
ends are read from the ``t`` and ``dt_s`` columns of a CSV (e.g. an FE chain
written by verification/chain.py).  CPU only.

    python tools/thermal_fe_check.py <config.toml> <steps.csv> <n_steps> <out.csv>
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tmcore.config import StepState, load_config  # noqa: E402
from tmcore.mesh.boundary_spec import load_boundary_file  # noqa: E402
from tmcore.mesh.gmsh_io import load_mesh_tensors, parse_mesh_boundary_groups  # noqa: E402
from tmcore.nn.fields import thermal_load_scale_K  # noqa: E402
from tmcore.solver.simulation import (  # noqa: E402
    _apply_boundary_data_step, _prepare_load_path, _schedule_step, build_models, read_schedule,
)
from tmcore.solver.thermal_block import run_thermal_sequence  # noqa: E402
from verification.chain import _heat_boundary_values, load_mesh_f64  # noqa: E402
from verification.fem.heat import P1HeatSolver  # noqa: E402


def step_ends(csv_path, n_steps):
    """(t, dt) of the first ``n_steps`` rows of a CSV with t and dt_s columns."""
    with open(csv_path, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))[:n_steps]
    return [(float(r["t"]), float(r["dt_s"])) for r in rows]


def run_check(config_path, ends, log=print, replace_net=None):
    """Run the thermal block along ``ends``; returns one record per step.

    ``replace_net(temp_field)`` (ablations only) may swap the temperature
    network before the first step.
    """
    cfg = load_config(config_path)
    device = torch.device("cpu")
    inp, T_conn, area_T = load_mesh_tensors(cfg.mesh_file, device)
    spec = load_boundary_file(cfg.boundary_file)
    groups = parse_mesh_boundary_groups(cfg.mesh_file)
    path, _digest = _prepare_load_path(read_schedule(cfg.schedule_file), cfg)
    _mech, _phase, temp_field = build_models(cfg, device)
    if replace_net is not None:
        replace_net(temp_field)
    state = StepState(
        previous_temperature_K=torch.full((inp.shape[0],), float(cfg.thermal_initial_K),
                                          device=device, dtype=inp.dtype),
        time_step_s=0.01, top_temperature_K=cfg.thermal_initial_K,
    )
    mesh = load_mesh_f64(cfg.mesh_file)
    heat = P1HeatSolver(
        mesh["xy64"], mesh["conn"], thermal_k0_W_per_mK=cfg.thermal_k0_W_per_mK,
        thermal_rho_kg_per_m3=cfg.thermal_rho_kg_per_m3, thermal_c_J_per_kgK=cfg.thermal_c_J_per_kgK,
        thermal_conductivity_residual=cfg.thermal_conductivity_residual,
        line_edges_by_entity=groups, area_elem_mm2=mesh["area64"],
    )
    zero_p2 = np.zeros(mesh["ndof_p2"])
    zero_vertex = torch.zeros(inp.shape[0], device=device, dtype=inp.dtype)
    extent = max(cfg.domain_x_max - cfg.domain_x_min, cfg.domain_y_max - cfg.domain_y_min)
    T_chain = np.full(inp.shape[0], float(cfg.thermal_initial_K))
    records = []
    for k, (t, dt) in enumerate(ends):
        row = path.value_at(t)
        _schedule_step(cfg, state, [row], 0, dt_override=dt)
        _apply_boundary_data_step(cfg, state, row, spec, groups)
        # Same preparation as the simulation loop.
        scale = temp_field.prepare_step(
            inp, state.previous_temperature_K, state.temperature_side_values, state.time_step_s,
            load_scale_K=max(float(state.thermal_last_increment_K),
                             thermal_load_scale_K(state, cfg, extent)))
        T_prev = state.previous_temperature_K.detach().double().numpy().copy()
        t0 = time.perf_counter()
        run_thermal_sequence(temp_field, inp, T_conn, area_T, cfg, state,
                             conductivity_alpha_elem=zero_vertex)
        seconds = time.perf_counter() - t0
        with torch.no_grad():
            T_net_t = temp_field.temperature(inp)
        T_net = T_net_t.double().numpy()
        hv = _heat_boundary_values(spec, groups, row)
        T_same = heat.step(T_prev, dt, alpha=zero_p2, **hv)
        T_chain = heat.step(T_chain, dt, alpha=zero_p2, **hv)
        err = T_net - T_same
        increment = T_same - T_prev
        records.append({
            "step": k, "t_s": t, "dt_s": dt, "scale_K": scale, "seconds": seconds,
            "same_start_max_abs_K": float(np.max(np.abs(err))),
            "same_start_rel_inc_l2": float(np.linalg.norm(err) / max(np.linalg.norm(increment), 1e-300)),
            "fe_increment_max_K": float(np.max(np.abs(increment))),
            "chained_max_abs_K": float(np.max(np.abs(T_net - T_chain))),
            "worst_x_um": float(inp[int(np.argmax(np.abs(err))), 0]) * 1.0e3,
            "worst_y_um": float(inp[int(np.argmax(np.abs(err))), 1]) * 1.0e3,
        })
        log(" | ".join("%s=%.4g" % (key, value) if isinstance(value, float) else "%s=%s" % (key, value)
                       for key, value in records[-1].items()))
        # Commit like the AM step does: the next step starts from this field.
        delta = np.abs(T_net - T_prev)
        if state.temperature_dirichlet_nodes is not None:
            delta[state.temperature_dirichlet_nodes.numpy()] = 0.0
        state.thermal_last_increment_K = float(np.max(delta))
        state.previous_temperature_K = T_net_t.detach().clone()
    return records


def ablation_network(activation, layers, neurons, frequencies, seed):
    """Replacement temperature network for architecture ablations (tool only).

    ``relu``: the production TrainableReLU MLP with the given size;
    ``tanh``: a plain Tanh MLP (Tanh Xavier gain).  Both get a zero output
    layer, like the production network, so every variant starts from the
    Dirichlet blend alone.
    """
    from tmcore.nn.mlp import MechanicsNet, init_xavier, zero_output_layer

    width = 2 + 4 * len(frequencies)
    torch.manual_seed(seed)
    if activation == "relu":
        net = MechanicsNet(width, 1, layers, neurons, init_coeff=3.0)
        init_xavier(net)
    elif activation == "tanh":
        class TanhNet(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.input_layer = torch.nn.Linear(width, neurons)
                self.hidden_layers = torch.nn.ModuleList(
                    [torch.nn.Linear(neurons, neurons) for _ in range(layers - 1)])
                self.output_layer = torch.nn.Linear(neurons, 1)
                gain = torch.nn.init.calculate_gain("tanh")
                for layer in [self.input_layer, *self.hidden_layers]:
                    torch.nn.init.xavier_uniform_(layer.weight, gain=gain)
                    torch.nn.init.zeros_(layer.bias)

            def forward(self, x):
                x = torch.tanh(self.input_layer(x))
                for layer in self.hidden_layers:
                    x = torch.tanh(layer(x))
                return self.output_layer(x)
        net = TanhNet()
    else:
        raise ValueError("activation must be relu or tanh")
    zero_output_layer(net, bias_value=0.0)
    return net


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    ap.add_argument("steps_csv")
    ap.add_argument("n_steps", type=int)
    ap.add_argument("out_csv")
    ap.add_argument("--net-activation", choices=("relu", "tanh"), default=None,
                    help="ablation only: replace the temperature network")
    ap.add_argument("--net-layers", type=int, default=4)
    ap.add_argument("--net-neurons", type=int, default=256)
    ap.add_argument("--net-freqs", type=str, default="1,2,4,8",
                    help="ablation only: Fourier frequencies (comma list, may be empty)")
    args = ap.parse_args()
    torch.set_num_threads(2)
    replace = None
    if args.net_activation is not None:
        freqs = tuple(float(f) for f in args.net_freqs.split(",") if f.strip())

        def replace(temp_field):
            temp_field.net = ablation_network(args.net_activation, args.net_layers,
                                              args.net_neurons, freqs, 10013)
            temp_field.frequencies = freqs
    records = run_check(args.config, step_ends(args.steps_csv, args.n_steps), replace_net=replace)
    with open(args.out_csv, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()

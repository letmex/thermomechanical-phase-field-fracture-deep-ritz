"""Winkler-type load of the project's L-panel, for the tmcore network solver and the FE reference.

    python tools/lpanel/winkler.py network --load data/boundaries/lpanel_load.toml -- <scripts/run.py arguments>
    python tools/lpanel/winkler.py fe --load data/boundaries/lpanel_load.toml -- <config.toml> <out_dir> [--am-max N]

Why a separate program: tmcore prescribes displacements only on complete sides
of the mesh bounding box (tmcore.mesh.boundary_spec), while the L-panel of
Manav et al. (2024, Sec. 4.3) is loaded by a vertical displacement on a short
segment at the end of the lower face of the horizontal arm.  This program adds
that segment to both solvers in-process; the core code is not changed.  The rest of the boundary data
stays in the boundary file that tmcore validates itself
(data/boundaries/lpanel.toml: u = v = 0 on the bottom side, temperature on the
top side).  The geometry, mesh and both files come from
tools/mesh/generate_lpanel.py.

Network: tmcore.nn.fields.displacement_fields_for_state (also the name that
tmcore.solver.am_step imported) is replaced by

    u = s * d_b * N_u
    v = U(t) * d_b / (d_b + d_l) + s * d_b * d_l * N_v

with d_b = (y - y0) / L the normalized distance to the bottom side (on the
L-panel the only boundary on y = y0 is the fixed edge), d_l the distance to
the load segment divided by L, L the larger side of the bounding box, s the
output scale and (N_u, N_v) the network output.  On the bottom side u = v = 0
and on the load segment v = U(t) exactly, whatever the network returns (d_b = 0
there, or d_l = 0 and d_b / d_b = 1).  The lift d_b / (d_b + d_l) blends the two
distances; it is 1 on the segment, 0 on the bottom side and has no tuning
parameter.  u is free on the load segment, as in Manav et al.

Load value: the schedule column named in the load file (mechanics_load_v_mm),
at the step end.  The patched tmcore.solver.simulation._apply_boundary_data_step
writes it to step_state.top_displacement_mm after the original function has
run (the original _schedule_step sets that field to 0 just before, because the
schedule has no top_v_mm column).  That field sets the network output scale
(compute_mechanics_output_scale_mm takes max(|value|, thermal scale)) and is
logged in steps.csv as top_v_mm, which for the L-panel is the load displacement.

FE reference: verification.fem.schemes.ChainContext.set_boundary_spec is
wrapped; after the boundary file's constraints it fixes the v dof of every node
of the load segment at U(t) and sets top_displacement (logged as top_v_mm) to
U(t).  Nodal elimination handles any constrained node set.

Reactions: both solvers report the reactions of the boundary file's node sets;
the vertical reaction of the bottom side balances the load.
"""

import argparse
import contextlib
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _entry in (ROOT, ROOT / "src"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

import torch  # noqa: E402

try:  # Python 3.11+
    import tomllib  # type: ignore
except ImportError:  # Python 3.9 (torch_env)
    import tomli as tomllib  # type: ignore


@dataclass(frozen=True)
class LoadSegment:
    """The loaded boundary segment: horizontal, [x0, x1] x {y} (mm)."""

    edges: tuple
    column: str
    x0: float
    x1: float
    y: float


def load_segment(path):
    """Read and check the [load] table written by tools/mesh/generate_lpanel.py."""
    table = tomllib.loads(Path(path).read_text(encoding="utf-8"))["load"]
    if table.get("field") != "v":
        raise ValueError("only a vertical displacement (field = 'v') is implemented")
    edges = tuple(int(e) for e in table["edges"])
    x0, x1 = (float(v) for v in table["x_mm"])
    if not edges or not table.get("column") or not x0 < x1:
        raise ValueError("load table needs edges, a column and x_mm = [x0, x1] with x0 < x1")
    return LoadSegment(edges=edges, column=str(table["column"]), x0=x0, x1=x1, y=float(table["y_mm"]))


def segment_distance(inp, load):
    """Euclidean distance of every point (rows of inp, mm) to the load segment.

    The constants are converted to the dtype of inp, so a mesh node on the
    segment (same stored coordinates) gets exactly zero.  They come from
    tmcore's cached device constants: a host-to-device copy is not allowed
    while a CUDA graph is being captured (tmcore.solver.replay captures the
    mechanics epochs), and the cache creates each constant once, during the
    eager warm-up epochs."""
    from tmcore.device_constants import device_constant

    x0 = device_constant(load.x0, inp)
    x1 = device_constant(load.x1, inp)
    y = device_constant(load.y, inp)
    dx = torch.clamp(x0 - inp[:, 0], min=0.0) + torch.clamp(inp[:, 0] - x1, min=0.0)
    dy = inp[:, 1] - y
    return torch.sqrt(dx * dx + dy * dy)


def winkler_fields(load):
    """Replacement of tmcore.nn.fields.displacement_fields_for_state (same signature)."""
    from tmcore.device_constants import device_constant
    from tmcore.nn.features import network_input

    def displacement_fields_for_state(net, inp, domain_extrema, scale_mm, frequencies, step_state):
        output = net(network_input(inp, domain_extrema, frequencies))
        if output.ndim != 2 or output.shape[1] < 2:
            raise ValueError("mechanics network must return (N_u, N_v)")
        bounds = device_constant(domain_extrema, inp)        # cached: no copy during graph capture
        length = torch.max(bounds[:, 1] - bounds[:, 0])
        d_b = (inp[:, 1] - bounds[1, 0]) / length          # zero on the fixed bottom edge
        d_l = segment_distance(inp, load) / length           # zero on the load segment
        scale = float(scale_mm)
        load_v = float(step_state.top_displacement_mm)       # U(t), set by the patched boundary step
        u = scale * d_b * output[:, 0]
        v = load_v * d_b / (d_b + d_l) + scale * d_b * d_l * output[:, 1]
        return u, v

    return displacement_fields_for_state


@contextlib.contextmanager
def network_patch(load):
    """Patch the network solver for the duration of the block (restored afterwards)."""
    from tmcore.nn import fields
    from tmcore.solver import am_step, simulation

    saved = [(fields, "displacement_fields_for_state"), (am_step, "displacement_fields_for_state"),
             (simulation, "_apply_boundary_data_step")]
    saved = [(module, attr, getattr(module, attr)) for module, attr in saved]
    original_apply = simulation._apply_boundary_data_step

    def apply_boundary_data_step(cfg, step_state, row, boundary_spec, line_edges_by_entity=None):
        original_apply(cfg, step_state, row, boundary_spec, line_edges_by_entity)
        if load.column not in row:
            raise ValueError("schedule row has no load column %r" % load.column)
        step_state.top_displacement_mm = float(row[load.column])

    replacement = winkler_fields(load)
    try:
        fields.displacement_fields_for_state = replacement
        am_step.displacement_fields_for_state = replacement
        simulation._apply_boundary_data_step = apply_boundary_data_step
        yield
    finally:
        for module, attr, value in saved:
            setattr(module, attr, value)


def add_load_constraints(ctx, load, boundary_groups, row):
    """Fix the v dofs of the load-segment nodes at the row's load value (FE context)."""
    if load.column not in row:
        raise ValueError("schedule row has no load column %r" % load.column)
    value = float(row[load.column])
    values = dict(ctx.essential_values)
    nodes = sorted({int(n) for entity in load.edges for n in boundary_groups["line_nodes_by_entity"][entity]})
    if not nodes:
        raise ValueError("the load segment has no nodes")
    for node in nodes:
        values[2 * node + 1] = value
    ctx._set_nodal_constraints(values)
    ctx.top_displacement = value
    return nodes


@contextlib.contextmanager
def fe_patch(load):
    """Patch the FE reference for the duration of the block (restored afterwards)."""
    from verification.fem import schemes

    original = schemes.ChainContext.set_boundary_spec

    def set_boundary_spec(self, spec, boundary_groups, row):
        original(self, spec, boundary_groups, row)
        add_load_constraints(self, load, boundary_groups, row)

    try:
        schemes.ChainContext.set_boundary_spec = set_boundary_spec
        yield
    finally:
        schemes.ChainContext.set_boundary_spec = original


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    argv = sys.argv[1:]
    if "--" not in argv:
        raise SystemExit("usage: winkler.py {network|fe} --load FILE -- <solver arguments>")
    split = argv.index("--")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("solver", choices=("network", "fe"))
    parser.add_argument("--load", required=True, type=Path)
    args = parser.parse_args(argv[:split])
    solver_args = argv[split + 1:]
    load = load_segment(args.load)
    if args.solver == "network":
        for flag in ("--run-dir", "--config"):
            if flag not in solver_args:
                raise SystemExit("the run.py arguments need %s" % flag)
        from tmcore.io.outputs import RunLog
        run_dir = Path(solver_args[solver_args.index("--run-dir") + 1])
        run_dir.mkdir(parents=True, exist_ok=True)
        RunLog(run_dir).write("WINKLER load (tools/lpanel/winkler.py): v = %s on edges %s, x in [%g, %g] mm, "
                              "y = %g mm" % (load.column, list(load.edges), load.x0, load.x1, load.y))
        module = _module(ROOT / "scripts" / "run.py", "tmcore_run_script")
        sys.argv = [str(ROOT / "scripts" / "run.py")] + solver_args
        with network_patch(load):
            return module.main()
    module = _module(ROOT / "tools" / "fe_chain.py", "tmcore_fe_chain")
    sys.argv = [str(ROOT / "tools" / "fe_chain.py")] + solver_args
    print("WINKLER load (tools/lpanel/winkler.py): v = %s on edges %s" % (load.column, list(load.edges)), flush=True)
    with fe_patch(load):
        return module.main()


if __name__ == "__main__":
    sys.exit(main())

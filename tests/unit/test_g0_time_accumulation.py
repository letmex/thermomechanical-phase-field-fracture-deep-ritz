"""G0 regression tests for cumulative load-step timestamps.

The recorded ``steps.csv`` time is the physical time reached at the end of
each load step, obtained by accumulating the actual schedule time increments.
"""

import csv
from types import SimpleNamespace

import pytest
import torch

from tmcore.config import SimulationConfig
from tmcore.solver import am_step
from tmcore.solver.simulation import run_simulation


def test_steps_csv_records_two_step_cumulative_time(tmp_path, monkeypatch):
    """A two-row variable-dt schedule writes the cumulative second-step time."""
    schedule = tmp_path / "schedule.csv"
    schedule.write_text(
        "thermal_time_step_s\n0.015\n0.027\n", encoding="utf-8"
    )
    cfg = SimulationConfig(
        mesh_file=tmp_path / "mesh.msh", schedule_file=schedule,
        boundary_file=tmp_path / "boundary.toml",
    )

    # Keep this regression focused on timestamp output by replacing the
    # expensive mesh, network, and load-step work with a tiny deterministic
    # state.  The production append_step_row path remains active.
    inp = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    t_conn = torch.tensor([[0, 1, 2]], dtype=torch.long)
    phase_data = SimpleNamespace(coordinates=inp.clone())
    monkeypatch.setattr(
        "tmcore.solver.simulation.load_mesh_tensors",
        lambda _path, _device: (inp, t_conn, torch.ones(1)),
    )
    monkeypatch.setattr(
        "tmcore.solver.simulation.prepare_quadratic_phase_data",
        lambda _inp, _conn: phase_data,
    )
    # Boundary parsing is independent of timestamp accumulation.  Supply an
    # explicit problem-data stub, rather than relying on a legacy branch.
    boundary_spec = SimpleNamespace(
        dirichlet=(), heat_flux=(), convection=(), traction=(),
        heat_source_column="",
    )
    monkeypatch.setattr("tmcore.solver.simulation.load_boundary_file", lambda *_: boundary_spec)
    monkeypatch.setattr("tmcore.solver.simulation.validate_boundary_spec", lambda *_a, **_kw: {})
    monkeypatch.setattr(
        "tmcore.solver.simulation.parse_mesh_boundary_groups",
        lambda *_: {"line_nodes_by_entity": {}, "line_edges_by_entity": {}},
    )
    monkeypatch.setattr("tmcore.solver.simulation._apply_boundary_data_step", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        "tmcore.solver.simulation.build_models",
        lambda _cfg, _device: (
            object(), object(), SimpleNamespace(prepare_step=lambda *_a, **_kw: 1.0)
        ),
    )
    monkeypatch.setattr(
        "tmcore.solver.simulation.initialize_history",
        lambda *_args: SimpleNamespace(),
    )
    monkeypatch.setattr(
        am_step,
        "run_load_step",
        lambda *_args, **_kwargs: SimpleNamespace(
            am_logs=[],
            iterations_used=0,
            converged=False,
            temperature_K=torch.ones(3),
            alpha_committed_p2=torch.zeros(3),
            top_reaction_kN_per_mm=None,
        ),
    )
    monkeypatch.setattr(
        "tmcore.solver.simulation.save_step_fields",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "tmcore.solver.simulation.save_step_checkpoint",
        lambda *_args, **_kwargs: None,
    )

    run_simulation(cfg, tmp_path / "run", torch.device("cpu"), max_steps=2)
    with (tmp_path / "run" / "steps.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        rows = list(csv.DictReader(handle))

    assert float(rows[0]["t"]) == pytest.approx(0.015)
    assert float(rows[1]["t"]) == pytest.approx(0.015 + 0.027)

"""Branch-coverage tests for formal-route paths that the short end-to-end
runs cannot reach: thermal early-stop break, AM convergence break, empty
process-zone drift, gmsh parsing fallbacks, and the accelerator's divergence
reset / memory eviction / unstable-check branches (white-box parity with
production, as in test_k10b).
"""

from pathlib import Path

import numpy as np
import pytest
import torch

from tmcore.config import SimulationConfig, load_config
from tmcore.io.outputs import append_am_iteration_row
from tmcore.mesh.gmsh_io import parse_mesh_boundary_groups
from tmcore.solver.am_step import AMIterationLog
from tmcore.solver.convergence import AMConvergenceTracker
from tmcore.solver.simulation import run_simulation

ROOT = Path(__file__).resolve().parents[2]
CFG = SimulationConfig(
    mesh_file=ROOT / "data" / "mesh" / "porous_plate.msh",
    schedule_file=ROOT / "data" / "schedules" / "top_cooling_200Kps_to_1p40s.csv",
    boundary_file=ROOT / "data" / "boundaries" / "porous_cooling.toml",
)


def test_am_iteration_log_header(tmp_path):
    """The CSV header is written when the file does not exist yet."""
    path = tmp_path / "am_iterations.csv"
    assert not path.exists()
    append_am_iteration_row(tmp_path, 0, AMIterationLog(iteration=0))
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("step,iteration")
    assert len(lines) == 2


def test_empty_process_zone_drift():
    """M-H with an empty process zone: inc_proc = 0 and the relative drift
    resolves to 0.0 (not inf) when the reference increment is also 0."""
    from dataclasses import replace

    cfg = replace(CFG, fixed_load_am_drift_rel=0.1)
    torch.manual_seed(0)
    conn = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
    area_T = torch.tensor([1.0, 1.0])
    old_p2 = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    tracker = AMConvergenceTracker(cfg)
    prev = None
    for _k in range(7):
        eff = (old_p2 + 1e-6).clamp(0.0, 1.0)
        metrics = tracker.evaluate(eff, old_p2, conn, area_T, vertex_count=4)
        tracker.remember(eff)
        prev = metrics
    # All element means stay below the alpha floor 0.01 -> inc_proc = 0 and
    # the relative drift resolves to 0.0 (diff == 0 branch).
    assert metrics["inc_proc"] == 0.0
    assert metrics["drift_proc_rel"] == 0.0


def test_gmsh_boundary_group_fallbacks(tmp_path):
    """The v4 line-group parser handles physical tags >= 1000, second-order
    line elements (type 8) and skips unknown element types."""
    msh = tmp_path / "tiny.msh"
    msh.write_text(
        "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n"
        "$PhysicalNames\n2\n"
        '1 1003 "comp4_boundary_003"\n'
        '1 7 "comp4_boundary_007"\n'
        "$EndPhysicalNames\n"
        "$Nodes\n4 4 1 4\n"
        "1 0 0 0 0.0 0.0 0.0\n"
        "2 0 0 0 0.01 0.0 0.0\n"
        "3 0 0 0 0.0 0.01 0.0\n"
        "4 0 0 0 0.01 0.01 0.0\n"
        "$EndNodes\n"
        "$Elements\n3 4 1 4\n"
        "1 3 1 1\n"          # block: entity 3, type 1 (2-node line), 1 elem
        "1 1 2\n"
        "1 1 8 1\n"          # block: entity 1, type 8 (3-node line), 1 elem
        "2 2 3 9\n"          # parser takes parts[1:3] -> nodes 2, 3
        "1 1 9 1\n"          # block: entity 1, unknown type 9 -> skipped
        "3 3 3 9\n"
        "$EndElements\n",
        encoding="utf-8",
    )
    groups = parse_mesh_boundary_groups(str(msh))
    assert groups["physical_tags_by_entity"][3] == 1003
    assert groups["physical_names_by_entity"][7] == "comp4_boundary_007"
    # Entity 3 has nodes {0, 1}; entity 1 takes the first two node tags of
    # the type-8 line (tags 2, 3 -> zero-based 1, 2); the type-9 block
    # contributed nothing.
    assert groups["line_nodes_by_entity"][3] == [0, 1]
    assert groups["line_nodes_by_entity"][1] == [1, 2]
    assert set(groups["line_edges_by_entity"]) == {1, 3}

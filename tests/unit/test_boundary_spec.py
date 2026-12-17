"""Unit tests for the solver-neutral TOML boundary specification."""

from pathlib import Path

import pytest
import numpy as np

from tmcore.config import SimulationConfig, StepState
from tmcore.mesh.boundary_spec import (
    BoundarySpec, DirichletSpec, TractionSpec, _side_for_nodes,
    load_boundary_file, validate_boundary_spec,
)
from tmcore.solver.simulation import _apply_boundary_data_step


ROOT = Path(__file__).resolve().parents[2]
POROUS_MESH = ROOT / "data/mesh/porous_plate.msh"
SEN_MESH = ROOT / "data/mesh/sen.msh"


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_porous_split_sides_are_complete(tmp_path):
    spec = load_boundary_file(_write(tmp_path / "boundary.toml", """
[[dirichlet]]
field = "v"
edges = [1, 4, 5, 7]
column = ""
[[dirichlet]]
field = "v"
edges = [3, 6]
column = "mechanics_top_v_mm"
[[dirichlet]]
field = "T"
edges = [3, 6]
column = "thermal_T_top_K"
anchor_xy_mm = [0.0, 0.0]
"""))
    result = validate_boundary_spec(
        spec, POROUS_MESH,
        {"mechanics_top_v_mm", "thermal_T_top_K"},
    )
    assert result["field_sides"] == {"u": [], "v": ["bottom", "top"], "T": ["top"]}


def test_sen_boundary_is_complete(tmp_path):
    spec = load_boundary_file(_write(tmp_path / "boundary.toml", """
[[dirichlet]]
field = "v"
edges = [1]
column = ""
[[dirichlet]]
field = "v"
edges = [9]
column = "mechanics_top_v_mm"
[[dirichlet]]
field = "T"
edges = [9]
column = "thermal_T_top_K"
"""))
    result = validate_boundary_spec(spec, SEN_MESH, {"mechanics_top_v_mm", "thermal_T_top_K"})
    assert result["field_sides"]["v"] == ["bottom", "top"]


def test_missing_entity_and_non_opposite_sides_are_rejected(tmp_path):
    spec = load_boundary_file(_write(tmp_path / "boundary.toml", """
[[dirichlet]]
field = "v"
edges = [1]
column = ""
[[dirichlet]]
field = "v"
edges = [3]
column = "top_v"
"""))
    with pytest.raises(ValueError, match="every entity"):
        validate_boundary_spec(spec, POROUS_MESH, {"top_v"})


def test_temperature_dirichlet_requires_column(tmp_path):
    with pytest.raises(ValueError, match="cannot be empty"):
        load_boundary_file(_write(tmp_path / "boundary.toml", """
[[dirichlet]]
field = "T"
edges = [9]
column = ""
"""))


def test_traction_components_can_share_edge_with_other_dirichlet_component(tmp_path):
    """A named zero-valued tx remains a natural x component beside v=0."""
    spec = load_boundary_file(_write(tmp_path / "boundary.toml", """
[[dirichlet]]
field = "v"
edges = [1]
column = ""
[[traction]]
edges = [1]
columns = ["tx", ""]
"""))
    result = validate_boundary_spec(spec, SEN_MESH, {"tx"})
    assert result["natural_entities"] == [1]
    assert spec.traction[0].columns == ("tx", "")


def test_traction_named_component_conflicts_with_same_dirichlet_component(tmp_path):
    """The component-wise validator still rejects v traction on v Dirichlet."""
    spec = load_boundary_file(_write(tmp_path / "boundary.toml", """
[[dirichlet]]
field = "v"
edges = [1]
column = ""
[[traction]]
edges = [1]
columns = ["", "ty"]
"""))
    with pytest.raises(ValueError, match="v displacement"):
        validate_boundary_spec(spec, SEN_MESH, {"ty"})


@pytest.mark.parametrize("entries,match", [
    ((DirichletSpec("v", (1,), ""), DirichletSpec("v", (0, 2, 5, 7), "")), "opposite"),
    ((DirichletSpec("v", (1,), ""), DirichletSpec("v", (9,), ""),
      DirichletSpec("v", (11, 12, 13), "")), "opposite"),
    ((DirichletSpec("v", (1,), ""), DirichletSpec("v", (1,), "")), "repeats"),
    ((DirichletSpec("v", (1, 9), ""),), "one bounding-box"),
    ((DirichletSpec("v", (4,), ""),), "one bounding-box"),
    ((DirichletSpec("v", (999,), ""),), "unknown"),
])
def test_invalid_essential_geometry_and_combinations(entries, match):
    """Reject adjacent/three/repeated sides and non-straight/unknown entities."""
    with pytest.raises(ValueError, match=match):
        validate_boundary_spec(BoundarySpec(dirichlet=entries), SEN_MESH)


def test_both_displacement_components_without_essential_sides_are_rejected():
    """An anchor for translations cannot remove the free rigid rotation."""
    spec = BoundarySpec(dirichlet=(DirichletSpec("T", (9,), "temperature"),))
    with pytest.raises(ValueError, match="at least one of u or v"):
        validate_boundary_spec(spec, SEN_MESH, {"temperature"})


def test_no_temperature_dirichlet_is_allowed():
    """A problem may prescribe only mechanical sides and natural heat data."""
    spec = BoundarySpec(dirichlet=(DirichletSpec("v", (1,), ""),))
    result = validate_boundary_spec(spec, SEN_MESH)
    assert result["field_sides"]["T"] == []


@pytest.mark.parametrize("kind", ["essential", "traction"])
def test_missing_load_columns_are_rejected(kind):
    """Every named component must resolve against the actual load table."""
    spec = BoundarySpec(dirichlet=(DirichletSpec("v", (1,), "missing"),))
    if kind == "traction":
        spec = BoundarySpec(dirichlet=(DirichletSpec("v", (1,), ""),),
                            traction=(TractionSpec((9,), ("missing", "")),))
    with pytest.raises(ValueError, match="missing"):
        validate_boundary_spec(spec, SEN_MESH, {"different"})


def test_repeated_traction_component_is_rejected():
    """Two entries cannot silently overwrite one prescribed edge component."""
    spec = BoundarySpec(dirichlet=(DirichletSpec("v", (1,), ""),), traction=(
        TractionSpec((9,), ("tx_first", "")),
        TractionSpec((9,), ("tx_second", "")),
    ))
    with pytest.raises(ValueError, match="traction repeats the u component"):
        validate_boundary_spec(spec, SEN_MESH, {"tx_first", "tx_second"})


def test_distinct_traction_entries_merge_components_in_runtime():
    """The boundary runtime preserves tx and ty declared in separate entries."""
    spec = BoundarySpec(dirichlet=(DirichletSpec("v", (1,), ""),), traction=(
        TractionSpec((9,), ("tx", "")), TractionSpec((9,), ("", "ty")),
    ))
    row = {"tx": 0.003, "ty": -0.004}
    validate_boundary_spec(spec, SEN_MESH, row)
    cfg = SimulationConfig(mesh_file=SEN_MESH, schedule_file=ROOT / "unused.csv",
                           boundary_file=ROOT / "data/boundaries/sen_tension.toml")
    step_state = StepState()
    _apply_boundary_data_step(cfg, step_state, row, spec)
    assert step_state.traction_values[9] == (0.003, -0.004)


@pytest.mark.parametrize("columns,match", [
    ('["", ""]', "at least one component"),
    ('["tx", 1]', "two string names"),
    ('["tx"]', "two string names"),
])
def test_invalid_traction_column_declarations(tmp_path, columns, match):
    """Reject empty two-component entries and malformed component names."""
    with pytest.raises(ValueError, match=match):
        load_boundary_file(_write(tmp_path / "boundary.toml", f"""
[[traction]]
edges = [9]
columns = {columns}
"""))


@pytest.mark.parametrize("span,offset,allowed", [
    (1.0e-2, 1.0e-13, False), (1.0e-2, 1.0e-15, True),
    (100.0, 1.0e-11, True),
])
def test_straight_side_tolerance_is_relative_to_domain(span, offset, allowed):
    """The same relative rule applies to micron-scale and large domains."""
    coordinates = np.array([[0.0, 0.0], [span, 0.0], [0.0, span], [span, span],
                            [0.0, offset], [span, offset]])
    if allowed:
        assert _side_for_nodes((4, 5), coordinates) == "bottom"
    else:
        with pytest.raises(ValueError, match="one bounding-box"):
            _side_for_nodes((4, 5), coordinates)

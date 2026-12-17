"""Configuration and resume identity tests for physical problem data.

Input paths alone do not identify a mesh or boundary: their contents and the
physical interpretation of coordinates and initial temperature must match.
Older checkpoints may omit only the newly added physical summary entries.
"""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from tmcore.config import SimulationConfig, load_config
from tmcore.io.checkpoint import load_step_checkpoint


ROOT = Path(__file__).resolve().parents[2]


def _case(tmp_path):
    """Use small input files because this test never parses or solves them."""
    mesh = tmp_path / "mesh.msh"
    boundary = tmp_path / "boundary.toml"
    mesh.write_bytes(b"original mesh content")
    boundary.write_text('anchor_xy_mm = [0.0, 0.0]\n', encoding="utf-8")
    return SimulationConfig(
        mesh_file=mesh, schedule_file=tmp_path / "schedule.csv",
        boundary_file=boundary,
    )


def _checkpoint(tmp_path, summary):
    path = tmp_path / "checkpoint.pt"
    torch.save({"checkpoint_format": "tmcore_step_v1", "physical_config": summary}, path)
    return path


@pytest.mark.parametrize("case", ["porous_cooling", "sen_tension", "sen_cooling"])
def test_formal_configuration_has_explicit_boundary_problem_data(case):
    cfg = load_config(ROOT / "configs" / (case + ".toml"))
    assert cfg.boundary_file.is_file()
    summary = cfg.physical_summary()
    assert "roller_edge_entities" not in summary
    assert "thermal_dirichlet_edge_entities" not in summary


def test_configuration_rejects_missing_boundary_file_and_old_entity_keys(tmp_path):
    path = tmp_path / "configs" / "case.toml"
    path.parent.mkdir()
    prefix = 'mesh_file="mesh.msh"\nschedule_file="schedule.csv"\n'
    path.write_text(prefix, encoding="utf-8")
    with pytest.raises(ValueError, match="requires boundary_file"):
        load_config(path)
    path.write_text(prefix + 'boundary_file="boundary.toml"\nroller_edge_entities=[1]\n',
                    encoding="utf-8")
    with pytest.raises(ValueError, match="unknown configuration keys.*roller_edge_entities"):
        load_config(path)


@pytest.mark.parametrize("field,value", [
    ("domain_x_min", -0.001), ("domain_x_max", 0.02),
    ("domain_y_min", -0.001), ("domain_y_max", 0.02),
    ("thermal_initial_K", 700.0), ("thermal_damage_conductivity", False),
])
def test_resume_rejects_changed_physical_interpretation(tmp_path, field, value):
    cfg = _case(tmp_path)
    path = _checkpoint(tmp_path, cfg.physical_summary())
    with pytest.raises(ValueError, match="physical configuration mismatch"):
        load_step_checkpoint(path, replace(cfg, **{field: value}), torch.device("cpu"))


@pytest.mark.parametrize("input_name", ["mesh_file", "boundary_file"])
def test_resume_rejects_changed_physical_input_contents_at_same_path(tmp_path, input_name):
    cfg = _case(tmp_path)
    path = _checkpoint(tmp_path, cfg.physical_summary())
    getattr(cfg, input_name).write_bytes(b"different contents at the same path")
    with pytest.raises(ValueError, match=input_name + "_sha256"):
        load_step_checkpoint(path, cfg, torch.device("cpu"))


def test_older_checkpoint_skips_only_absent_new_physical_keys(tmp_path):
    cfg = _case(tmp_path)
    summary = cfg.physical_summary()
    for key in ("mesh_file_sha256", "domain_extrema", "thermal_initial_K",
                "thermal_damage_conductivity"):
        summary.pop(key)
    path = _checkpoint(tmp_path, summary)
    assert load_step_checkpoint(path, cfg, torch.device("cpu"))["physical_config"] == summary
    # Existing physical keys continue to be enforced for the older summary.
    with pytest.raises(ValueError, match="mat_E"):
        load_step_checkpoint(path, replace(cfg, mat_E=99.0), torch.device("cpu"))


def test_fe_summary_drops_only_network_keys(tmp_path):
    """FE chain identity = physical_summary without the network-only keys."""
    from tmcore.config import NETWORK_SUMMARY_KEYS

    cfg = _case(tmp_path)
    full, fe = cfg.physical_summary(), cfg.fe_summary()
    assert NETWORK_SUMMARY_KEYS <= set(full)          # every network key is in the summary
    assert not (NETWORK_SUMMARY_KEYS & set(fe))
    assert fe == {key: value for key, value in full.items() if key not in NETWORK_SUMMARY_KEYS}
    # A network change leaves the FE identity unchanged; a physical change does not.
    assert replace(cfg, phase_hidden_layers=4, phase_neurons=800).fe_summary() == fe
    assert replace(cfg, thermal_neurons=64).fe_summary() == fe
    assert replace(cfg, mat_E=cfg.mat_E * 1.01).fe_summary() != fe


def test_fe_identity_view_compares_old_and_new_chains(tmp_path):
    """A chain stored with the full summary (older code, other networks) equals
    a chain stored with fe_summary once both are viewed; physics still counts."""
    from tmcore.config import fe_identity_view

    cfg = _case(tmp_path)
    old = {"physical": replace(cfg, thermal_hidden_layers=3, thermal_neurons=64).physical_summary(),
           "scheme": "am_converged"}
    for key in ("thermal_hidden_layers", "thermal_neurons", "thermal_fourier_frequencies"):
        old["physical"].pop(key)                       # keys absent in older identities
    new = {"physical": cfg.fe_summary(), "scheme": "am_converged"}
    assert fe_identity_view(old) == fe_identity_view(new)
    assert old["physical"].get("phase_neurons") is not None  # the input itself is not modified
    changed = {"physical": replace(cfg, l0=cfg.l0 * 2.0).fe_summary(), "scheme": "am_converged"}
    assert fe_identity_view(changed) != fe_identity_view(new)
    assert fe_identity_view({"scheme": "lagged"})["physical"] == {}


def test_relative_paths_resolve_from_configs_subdirectory():
    """Configs in configs/<group>/ resolve relative inputs against the project root."""
    cfg = load_config(ROOT / "configs" / "fe" / "sen_tension.toml")
    assert cfg.mesh_file == ROOT / "data" / "mesh" / "sen.msh"
    assert cfg.boundary_file.is_file() and cfg.schedule_file.is_file()
    top = load_config(ROOT / "configs" / "porous_cooling.toml")
    assert top.mesh_file == ROOT / "data" / "mesh" / "porous_plate.msh"

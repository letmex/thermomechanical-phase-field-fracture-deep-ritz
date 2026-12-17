"""The configurations of the published runs (configs/network) and finite element
reference chains (configs/fe): every file loads, its load path starts at the
initial temperature, all share one physical model, and they differ only in the
problem data, the load-step bounds, the network seeds and the stated variants
(trend test gating the rate exit with its tolerances; no Fourier features)."""

import dataclasses
from pathlib import Path

import pytest

from tmcore.config import load_config
from tmcore.solver.simulation import _prepare_load_path, read_schedule

ROOT = Path(__file__).resolve().parents[2]
NETWORK = sorted((ROOT / "configs" / "network").rglob("*.toml"))
FE = sorted((ROOT / "configs" / "fe").rglob("*.toml"))
MODEL_KEYS = ("mat_E", "mat_nu", "l0", "w1", "gc_I", "gcII", "gcII_factor", "split_mode",
              "formulation", "chi_strength", "eta_residual", "tm_eps_r", "thermal_alpha_T", "thermal_Tref",
              "thermal_initial_K", "thermal_k0_W_per_mK", "thermal_rho_kg_per_m3",
              "thermal_c_J_per_kgK")
CASE_KEYS = {"mesh_file", "schedule_file", "boundary_file", "load_dt_init_s", "load_dt_min_s",
             "load_dt_max_s", "mechanics_network_seed", "phase_network_seed", "thermal_network_seed"}
GATED_KEYS = {"fixed_load_am_trend_gate_rate", "fixed_load_am_abs_tol_max", "fixed_load_am_abs_tol_avg"}
# The FE chains take their iteration cap from tools/fe_chain.py (--am-max), not from the config.
FE_IGNORED = {"fixed_load_am_max_iterations"}


def _name(path):
    return path.relative_to(ROOT / "configs").as_posix()


def test_every_published_run_has_a_configuration():
    assert len(NETWORK) == 36 and len(FE) == 36


@pytest.mark.parametrize("path", NETWORK + FE, ids=_name)
def test_configuration_loads_and_its_load_path_starts_at_T0(path):
    cfg = load_config(path)
    _prepare_load_path(read_schedule(cfg.schedule_file), cfg)
    assert cfg.split_mode == "voldev"
    assert cfg.formulation == "variational"
    assert type(cfg.fixed_load_am_max_iterations) is int
    for key in ("mesh_file", "schedule_file", "boundary_file"):
        assert getattr(cfg, key).is_file()


def test_all_published_configurations_share_one_physical_model():
    reference = load_config(FE[0])
    for path in NETWORK + FE:
        cfg = load_config(path)
        differing = [key for key in MODEL_KEYS if getattr(cfg, key) != getattr(reference, key)]
        assert not differing, "%s differs in %s" % (_name(path), differing)


def test_network_runs_share_one_numerical_method():
    reference = dataclasses.asdict(load_config(ROOT / "configs" / "network" / "sen_tension_seed13.toml"))
    for path in NETWORK:
        allowed = set(CASE_KEYS)
        if path.parent.name == "gated_rule":
            allowed |= GATED_KEYS
        if path.stem.endswith("no_fourier"):
            allowed |= {"mechanics_fourier_frequencies"}
        fields = dataclasses.asdict(load_config(path))
        differing = sorted(key for key in fields if key not in allowed and fields[key] != reference[key])
        assert not differing, "%s differs in %s" % (_name(path), differing)


def test_finite_element_chains_share_one_numerical_method():
    reference = dataclasses.asdict(load_config(ROOT / "configs" / "fe" / "sen_tension.toml"))
    for path in FE:
        fields = dataclasses.asdict(load_config(path))
        differing = sorted(key for key in fields if key not in CASE_KEYS | FE_IGNORED
                           and fields[key] != reference[key])
        assert not differing, "%s differs in %s" % (_name(path), differing)

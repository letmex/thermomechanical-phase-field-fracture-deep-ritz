"""Tiny real FE-chain tests of boundary, heat, controller and resumed state."""

from dataclasses import replace

import numpy as np
import pytest

from tmcore.config import SimulationConfig
from verification.chain import run_chain, read_chain_csv


@pytest.fixture
def tiny_case(tmp_path):
    """Write a real Gmsh v4 square so no FE or parser operation is mocked."""
    mesh = tmp_path / "mesh.msh"
    mesh.write_text(
        "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n"
        "$Nodes\n1 5 1 5\n2 1 0 5\n1\n2\n3\n4\n5\n"
        "0 0 0\n1 0 0\n1 1 0\n0 1 0\n0.5 0.5 0\n$EndNodes\n"
        "$Elements\n5 8 1 8\n"
        "1 1 1 1\n1 1 2\n1 2 1 1\n2 2 3\n"
        "1 3 1 1\n3 3 4\n1 4 1 1\n4 4 1\n"
        "2 1 2 4\n5 1 2 5\n6 2 3 5\n7 3 4 5\n8 4 1 5\n$EndElements\n",
        encoding="utf-8",
    )
    boundary = tmp_path / "boundary.toml"
    boundary.write_text(
        'anchor_xy_mm=[0.0,0.0]\n'
        '[[dirichlet]]\nfield="v"\nedges=[1]\ncolumn=""\n'
        '[[dirichlet]]\nfield="v"\nedges=[3]\ncolumn="top_v"\n'
        '[[dirichlet]]\nfield="T"\nedges=[3]\ncolumn="top_T"\n', encoding="utf-8")
    schedule = tmp_path / "schedule.csv"
    schedule.write_text("dt_s,top_v,top_T\n0.01,0.00001,773.12\n"
                        "0.01,0.00002,773.09\n0.01,0.00003,773.05\n",
                        encoding="utf-8")
    return SimulationConfig(mesh_file=mesh, boundary_file=boundary, schedule_file=schedule,
                            domain_x_max=1., domain_y_max=1., load_dt_init_s=.01,
                            load_dt_min_s=.01, load_dt_max_s=.01)


def supplied_temperature(_t, row, mesh, _cfg):
    return np.full(mesh["V"], row["top_T"])


@pytest.mark.parametrize("scheme", ["am_converged", "lagged"])
@pytest.mark.parametrize("provider", [None, supplied_temperature])
def test_small_chain_heat_or_given_temperature_resumes_exactly(tiny_case, tmp_path, scheme, provider):
    kwargs = dict(scheme=scheme, temperature_provider=provider, phase_solver="improved")
    full = run_chain(tiny_case, tmp_path / "full", **kwargs)
    split = run_chain(tiny_case, tmp_path / "split", n_steps=1, **kwargs)
    run_chain(tiny_case, tmp_path / "split", **kwargs)
    a, b = read_chain_csv(full), read_chain_csv(split)
    assert a["t"][-1] == .03
    assert len(a["t"]) == 3
    for key in a:
        if key != "seconds":
            np.testing.assert_array_equal(a[key], b[key])
    assert np.all(a["converged"] == 1)
    assert np.max(a["kkt_max"]) <= 1.e-9
    np.testing.assert_array_equal(a["top_reaction_kN_per_mm"], a["reaction_v_top_kN_per_mm"])
    with np.load(tmp_path / "full/chain_dvert.npz") as f, np.load(tmp_path / "split/chain_dvert.npz") as s:
        for key in ("alpha_p2", "d_vert", "temperature_K", "U", "H_old"):
            np.testing.assert_array_equal(f[key], s[key])
        assert f["alpha_p2"].shape == (13, 3)
        assert f["temperature_K"].shape == (5, 3)
        if provider is None:
            assert np.max(f["temperature_K"][:, 0]) > np.min(f["temperature_K"][:, 0])


def test_adaptive_chain_lands_on_keypoints_and_uses_actual_dt(tiny_case, tmp_path):
    schedule = tmp_path / "adaptive.csv"
    schedule.write_text("time_s,top_v,top_T\n0,0,773.15\n0.1,0.00001,773.15\n"
                        "0.2,0.00002,773.15\n", encoding="utf-8")
    cfg = replace(tiny_case, schedule_file=schedule, load_dt_init_s=.03,
                  load_dt_min_s=.005, load_dt_max_s=.08)
    output = read_chain_csv(run_chain(cfg, tmp_path / "run", temperature_provider=supplied_temperature))
    # Same sequence as the tmcore loop test: the 0.08 s request cut to the
    # key point 0.1 does not reset the step memory.
    np.testing.assert_allclose(output["t"], [.03, .09, .1, .18, .2], rtol=0., atol=1.e-15)
    np.testing.assert_allclose(output["dt_s"], [.03, .06, .01, .08, .02], rtol=0., atol=1.e-15)
    assert output["t"][2] == .1 and output["t"][-1] == .2
    assert output["top_v_mm"][-1] == .00002


def test_chain_rejects_changed_physical_inputs_and_invalid_modes(tiny_case, tmp_path):
    run_chain(tiny_case, tmp_path / "run", n_steps=1)
    with pytest.raises(ValueError, match="physical input or load-path identity"):
        run_chain(replace(tiny_case, thermal_initial_K=700.), tmp_path / "run")
    with pytest.raises(ValueError, match="scheme"):
        run_chain(tiny_case, tmp_path / "invalid", scheme="wrong")
    with pytest.raises(ValueError, match="phase_solver"):
        run_chain(tiny_case, tmp_path / "invalid", phase_solver="wrong")
    with pytest.raises(ValueError, match="one finite value per vertex"):
        run_chain(tiny_case, tmp_path / "bad_T", temperature_provider=lambda *_: [700.])
    with pytest.raises(ValueError, match="am_max"):
        run_chain(tiny_case, tmp_path / "invalid", am_max=0)


def test_am_max_caps_the_iterations_and_marks_unconverged_steps(tiny_case, tmp_path):
    """A step stopped by the cap is committed with converged = 0 (the tiny
    case needs the minimum two AM iterations, so a cap of one stops every step)."""
    default = read_chain_csv(run_chain(tiny_case, tmp_path / "default",
                                       temperature_provider=supplied_temperature))
    capped = read_chain_csv(run_chain(tiny_case, tmp_path / "capped", am_max=1,
                                      temperature_provider=supplied_temperature))
    assert np.all(default["converged"] == 1) and np.all(default["am_iterations"] == 2)
    assert np.all(capped["am_iterations"] == 1) and np.all(capped["converged"] == 0)


def test_missing_or_old_state_is_rejected_before_resume(tiny_case, tmp_path):
    out_dir = tmp_path / "run"
    run_chain(tiny_case, out_dir, n_steps=1)
    state = out_dir / "chain_dvert.npz"
    state.unlink()
    with pytest.raises(ValueError, match="state file is missing"):
        run_chain(tiny_case, out_dir)
    np.savez(state, old_state=np.zeros(1))
    with pytest.raises(ValueError, match="predates generic load control"):
        run_chain(tiny_case, out_dir)


@pytest.mark.parametrize("field,value", [("next_cursor", 99), ("next_dt_s", -1.),
                                         ("next_dt_reason", 9), ("elapsed_time_s", .2)])
def test_corrupted_controller_state_cannot_change_the_resumed_problem(tiny_case, tmp_path, field, value):
    out_dir = tmp_path / "run"
    run_chain(tiny_case, out_dir, n_steps=1)
    path = out_dir / "chain_dvert.npz"
    with np.load(path, allow_pickle=False) as original:
        saved = {key: original[key].copy() for key in original.files}
    saved[field] = value
    np.savez_compressed(path, **saved)
    with pytest.raises(ValueError, match="invalid committed chain"):
        run_chain(tiny_case, out_dir)

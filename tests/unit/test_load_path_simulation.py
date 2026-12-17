"""Lightweight integration tests of the real loop, outputs and checkpoint.

Only the expensive mesh/network/AM work is replaced.  The tests execute the
actual endpoint selection, load application, controller, CSV logging and
checkpoint restore paths, without optimization or GPU work.
"""

import csv
from dataclasses import replace
from types import SimpleNamespace
from pathlib import Path

import pytest
import torch

from tmcore.config import SimulationConfig
from tmcore.io.checkpoint import load_step_checkpoint
from tmcore.solver import am_step, simulation


@pytest.fixture
def stub_case(tmp_path, monkeypatch):
    """Build a four-node solver stub that commits T_prev in place."""
    inp = torch.tensor([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    conn = torch.tensor([[0, 1, 2], [1, 3, 2]])
    data = SimpleNamespace(coordinates=inp.clone())
    calls = []
    response = {"inc": lambda state: 0.0, "temperature": lambda state: state.previous_temperature_K + 0.0}
    monkeypatch.setattr(simulation, "load_mesh_tensors", lambda *_: (inp, conn, torch.ones(2)))
    monkeypatch.setattr(simulation, "prepare_quadratic_phase_data", lambda *_: data)
    # The real boundary-data resolution remains active on this tiny mesh.
    groups = {"line_edges_by_entity": {1: [(0, 1)], 2: [(1, 3)],
                                       3: [(2, 3)], 4: [(0, 2)]},
              "line_nodes_by_entity": {1: [0, 1], 2: [1, 3],
                                       3: [2, 3], 4: [0, 2]}}
    from tmcore.mesh import gmsh_io, boundary_spec
    parse_vertices = lambda *_: (inp[:, 0].numpy(), inp[:, 1].numpy(),
                                  conn.numpy(), [1., 1.])
    monkeypatch.setattr(gmsh_io, "parse_mesh_vertices", parse_vertices)
    monkeypatch.setattr(boundary_spec, "parse_mesh_vertices", parse_vertices)
    monkeypatch.setattr(boundary_spec, "parse_mesh_boundary_groups", lambda *_: groups)
    monkeypatch.setattr(simulation, "parse_mesh_boundary_groups", lambda *_: groups)

    def models(_cfg, _device):
        # The temperature field is a stub: these tests exercise the load path.
        return torch.nn.Linear(1, 1), torch.nn.Linear(1, 1), SimpleNamespace(
            net=torch.nn.Linear(1, 1), prepare_step=lambda *_a, **_kw: 1.0
        )

    monkeypatch.setattr(simulation, "build_models", models)

    def solve(_mech, _phase, _temp, _inp, _conn, _area, _data,
              history, _mat, _pff, _cfg, state, **_kw):
        calls.append({"dt": state.time_step_s, "T": state.top_temperature_K,
                      "v": state.top_displacement_mm})
        temperature = response["temperature"](state).detach().clone()
        # Deliberately mutate the existing tensor to expose accidental use of
        # a reference instead of a pre-step snapshot in the dT controller.
        state.previous_temperature_K.copy_(temperature)
        entry = am_step.AMIterationLog(iteration=0, inc_max=response["inc"](state), converged=True)
        return SimpleNamespace(am_logs=[entry], converged=True, iterations_used=1,
                               temperature_K=temperature, alpha_committed_p2=history.alpha_old_quadratic,
                               alpha_centroid=torch.zeros(2), u=torch.zeros(4), v=torch.zeros(4),
                               top_reaction_kN_per_mm=0.0)

    monkeypatch.setattr(am_step, "run_load_step", solve)

    def make(schedule_text, **parameters):
        schedule = tmp_path / "schedule.csv"
        schedule.write_text(schedule_text, encoding="utf-8")
        mesh = tmp_path / "mesh.msh"
        mesh.write_text("four-node stub mesh identity", encoding="utf-8")
        boundary = tmp_path / "boundary.toml"
        boundary.write_text(
            '[[dirichlet]]\nfield="v"\nedges=[1]\ncolumn=""\n'
            '[[dirichlet]]\nfield="v"\nedges=[3]\ncolumn="top_v_mm"\n'
            '[[dirichlet]]\nfield="T"\nedges=[3]\ncolumn="T_top_K"\n',
            encoding="utf-8",
        )
        cfg = SimulationConfig(mesh_file=mesh, schedule_file=schedule,
                               boundary_file=boundary, thermal_initial_K=700., **parameters)
        return cfg, calls, response

    return make


def _rows(directory):
    with (directory / "steps.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _adaptive():
    return {"load_dt_init_s": .03, "load_dt_min_s": .005,
            "load_dt_max_s": .08, "load_inc_target": 1.e9, "load_dT_target_K": 1.e9}


def test_zero_point_interpolation_exact_keypoints_and_actual_dt(stub_case, tmp_path):
    cfg, calls, _ = stub_case(
        "time_s,thermal_T_top_K,mechanics_top_v_mm\n0,700,0\n0.1,600,0.1\n0.2,500,0.2\n",
        **_adaptive(),
    )
    run = tmp_path / "run"
    last = simulation.run_simulation(cfg, run, torch.device("cpu"))
    rows = _rows(run)
    assert last == len(rows) - 1
    # 0.08 s was requested at t=0.09 and cut to the key point 0.1.  The cut
    # does not reset the step memory, so the next step is the full 0.08 s
    # rather than twice the 0.01 s remainder.
    assert [float(row["t"]) for row in rows] == pytest.approx([.03, .09, .1, .18, .2])
    assert [call["dt"] for call in calls] == pytest.approx([.03, .06, .01, .08, .02])
    assert [call["T"] for call in calls] == pytest.approx([670., 610., 600., 520., 500.])
    assert calls[2]["T"] == 600. and calls[-1]["T"] == 500.
    assert calls[2]["v"] == .1 and calls[-1]["v"] == .2
    assert [int(row["dt_reason"]) for row in rows] == [0, 0, 1, 0, 1]


def test_small_remainder_merges_to_next_keypoint(stub_case, tmp_path):
    cfg, calls, _ = stub_case("time_s,top_v_mm\n0,0\n0.05,1\n0.12,2\n",
                              load_dt_init_s=.04, load_dt_min_s=.02, load_dt_max_s=.08)
    simulation.run_simulation(cfg, tmp_path / "run", torch.device("cpu"))
    assert [call["dt"] for call in calls] == pytest.approx([.05, .07])
    assert [call["v"] for call in calls] == [1., 2.]
    assert [int(row["dt_reason"]) for row in _rows(tmp_path / "run")] == [1, 1]


def test_legacy_variable_dt_aliases_and_omitted_loads_are_preserved(stub_case, tmp_path):
    cfg, calls, _ = stub_case("thermal_time_step_s,thermal_T_top_K,mechanics_top_v_mm\n"
                              "0.015,650,0.1\n0.027,,\n")
    assert simulation.run_simulation(cfg, tmp_path / "run", torch.device("cpu")) == 1
    assert [call["dt"] for call in calls] == [.015, .027]
    assert [call["T"] for call in calls] == [650., 650.]
    assert [call["v"] for call in calls] == [.1, .1]
    assert float(_rows(tmp_path / "run")[-1]["t"]) == .015 + .027


def test_before_first_keypoint_holds_first_load_and_logs_choice(stub_case, tmp_path):
    cfg, calls, _ = stub_case("time_s,top_v_mm\n0.02,4\n0.04,8\n",
                              load_dt_init_s=.005, load_dt_min_s=.0025, load_dt_max_s=.01)
    simulation.run_simulation(cfg, tmp_path / "run", torch.device("cpu"), max_steps=2)
    assert [call["v"] for call in calls] == [4., 4.]
    assert "holding its first load" in (tmp_path / "run/run.log").read_text(encoding="utf-8")


def test_controller_uses_precommit_temperature_and_excludes_T_boundary(stub_case, tmp_path):
    cfg, calls, response = stub_case("time_s,top_v_mm\n0,0\n0.1,1\n",
                                    load_dt_init_s=.02, load_dt_min_s=.005,
                                    load_dt_max_s=.04, load_dT_target_K=.1)
    def temperature(state):
        value = state.previous_temperature_K.clone()
        value[:2] += 10. * state.time_step_s
        value[2:] += 1000.
        return value
    response["temperature"] = temperature
    simulation.run_simulation(cfg, tmp_path / "run", torch.device("cpu"), max_steps=2)
    assert calls[0]["dt"] == .02
    assert calls[1]["dt"] == pytest.approx(.01, rel=1.e-3)


def test_adaptive_resume_matches_uninterrupted_cursor_proposal_and_reason(stub_case, tmp_path):
    cfg, calls, response = stub_case("time_s,top_v_mm\n0,0\n0.1,0.1\n0.2,0.2\n", **_adaptive())
    response["inc"] = lambda state: .4 if state.top_displacement_mm == .03 else 0.
    simulation.run_simulation(cfg, tmp_path / "full", torch.device("cpu"))
    full_calls = list(calls)
    calls.clear()
    simulation.run_simulation(cfg, tmp_path / "split", torch.device("cpu"), max_steps=1)
    checkpoint = tmp_path / "split/checkpoints/step_0000.pt"
    payload = torch.load(checkpoint, weights_only=False)
    assert payload["load_path_state"]["next_keypoint_index"] == 1
    assert payload["load_path_state"]["time_s"] == .03
    assert payload["load_path_state"]["next_dt_s"] == .005
    assert payload["load_path_state"]["next_dt_reason"] == 3
    simulation.run_simulation(cfg, tmp_path / "split", torch.device("cpu"), resume_checkpoint=checkpoint)
    assert calls == full_calls
    keys = ("step", "t", "dt_s", "dt_reason", "top_v_mm")
    assert [[row[key] for key in keys] for row in _rows(tmp_path / "split")] == [
        [row[key] for key in keys] for row in _rows(tmp_path / "full")]
    assert _rows(tmp_path / "split")[0]["dt_reason"] == "0"
    assert _rows(tmp_path / "split")[1]["dt_reason"] == "3"


def test_legacy_resume_repairs_bad_time_and_rejects_adaptive_without_state(stub_case, tmp_path):
    cfg, calls, _ = stub_case("dt_s,top_v_mm\n0.01,1\n0.02,2\n")
    simulation.run_simulation(cfg, tmp_path / "run", torch.device("cpu"), max_steps=1)
    checkpoint = tmp_path / "run/checkpoints/step_0000.pt"
    payload = torch.load(checkpoint, weights_only=False)
    del payload["load_path_state"]
    payload["time_s"] = 999.
    torch.save(payload, checkpoint)
    adaptive_cfg = replace(cfg, **_adaptive())
    with pytest.raises(ValueError, match="no adaptive load-path state"):
        simulation.run_simulation(adaptive_cfg, tmp_path / "reject", torch.device("cpu"),
                                  resume_checkpoint=checkpoint)
    simulation.run_simulation(cfg, tmp_path / "run", torch.device("cpu"), resume_checkpoint=checkpoint)
    assert float(_rows(tmp_path / "run")[-1]["t"]) == .01 + .02
    assert calls[-1]["dt"] == .02
    assert "reconstructed time" in (tmp_path / "run/run.log").read_text(encoding="utf-8")


def test_checkpoint_without_boundary_identity_requires_conversion(stub_case, tmp_path):
    """The removed entity-number format cannot silently bypass the hash check."""
    cfg, _, _ = stub_case("dt_s,top_v_mm\n0.01,0.1\n")
    stored = cfg.physical_summary()
    stored.pop("boundary_file_sha256")
    checkpoint = tmp_path / "unconverted.pt"
    torch.save({"checkpoint_format": "tmcore_step_v1", "physical_config": stored}, checkpoint)
    with pytest.raises(ValueError, match="convert it before resume"):
        load_step_checkpoint(checkpoint, cfg, torch.device("cpu"))


def test_resume_rejects_time_before_preceding_keypoint(stub_case, tmp_path):
    """A corrupted cursor must not skip physical loads despite a matching hash."""
    cfg, _calls, _response = stub_case("time_s,top_v_mm\n0,0\n0.1,1\n0.2,2\n", **_adaptive())
    simulation.run_simulation(cfg, tmp_path / "run", torch.device("cpu"), max_steps=1)
    checkpoint = tmp_path / "run/checkpoints/step_0000.pt"
    payload = torch.load(checkpoint, weights_only=False)
    payload["load_path_state"]["next_keypoint_index"] = 2
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="precedes its previously reached key point"):
        simulation.run_simulation(cfg, tmp_path / "reject", torch.device("cpu"),
                                  resume_checkpoint=checkpoint)


@pytest.mark.parametrize("key,value,message", [
    ("version", 99, "state or schedule"),
    ("schedule_sha256", "different", "state or schedule"),
    ("next_keypoint_index", -1, "invalid load-path"),
    ("next_dt_s", 0., "invalid load-path"),
    ("next_dt_s", float("nan"), "invalid load-path"),
    ("next_dt_reason", 9, "invalid load-path"),
    ("time_s", -.01, "invalid load-path"),
    ("time_s", .1, "cursor does not follow"),
])
def test_resume_rejects_corrupted_controller(stub_case, tmp_path, key, value, message):
    """Valid physical hashes do not make a corrupted controller admissible."""
    cfg, _calls, _response = stub_case("time_s,top_v_mm\n0,0\n0.1,1\n0.2,2\n", **_adaptive())
    simulation.run_simulation(cfg, tmp_path / "run", torch.device("cpu"), max_steps=1)
    checkpoint = tmp_path / "run/checkpoints/step_0000.pt"
    payload = torch.load(checkpoint, weights_only=False)
    payload["load_path_state"][key] = value
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match=message):
        simulation.run_simulation(cfg, tmp_path / "reject", torch.device("cpu"),
                                  resume_checkpoint=checkpoint)


def test_stop_time_ends_at_first_step_reaching_it_and_resume_continues(stub_case, tmp_path):
    """A stop time ends the run at a step end; resuming completes the path unchanged."""
    cfg, calls, _ = stub_case(
        "time_s,thermal_T_top_K,mechanics_top_v_mm\n0,700,0\n0.1,600,0.1\n0.2,500,0.2\n",
        **_adaptive(),
    )
    simulation.run_simulation(cfg, tmp_path / "full", torch.device("cpu"))
    full_calls = list(calls)
    calls.clear()
    # 0.095 s is not a step end: the run stops after the first end past it,
    # the 0.1 s key point (ends 0.03, 0.09, 0.1 as in the uninterrupted run).
    last = simulation.run_simulation(cfg, tmp_path / "split", torch.device("cpu"),
                                     stop_time_s=.095)
    assert last == 2
    assert [float(row["t"]) for row in _rows(tmp_path / "split")] == pytest.approx([.03, .09, .1])
    assert "reached the requested stop time" in (
        tmp_path / "split/run.log").read_text(encoding="utf-8")
    checkpoint = tmp_path / "split/checkpoints/step_0002.pt"
    with pytest.raises(ValueError, match="already reaches the requested stop time"):
        simulation.run_simulation(cfg, tmp_path / "reject", torch.device("cpu"),
                                  resume_checkpoint=checkpoint, stop_time_s=.1)
    simulation.run_simulation(cfg, tmp_path / "split", torch.device("cpu"),
                              resume_checkpoint=checkpoint)
    assert calls == full_calls
    keys = ("step", "t", "dt_s", "dt_reason", "top_v_mm")
    assert [[row[key] for key in keys] for row in _rows(tmp_path / "split")] == [
        [row[key] for key in keys] for row in _rows(tmp_path / "full")]


def test_stop_time_accepts_step_ends_with_accumulated_rounding(stub_case, tmp_path):
    """Eight 0.1 s steps end just below 0.8 s; that end reaches a 0.8 s stop."""
    cfg, _calls, _response = stub_case("time_s,top_v_mm\n0,0\n1,1\n", load_dt_init_s=.1,
                                       load_dt_min_s=.1, load_dt_max_s=.1)
    last = simulation.run_simulation(cfg, tmp_path / "run", torch.device("cpu"), stop_time_s=.8)
    assert last == 7
    payload = torch.load(tmp_path / "run/checkpoints/step_0007.pt", weights_only=False)
    reached = payload["load_path_state"]["time_s"]
    # Without the relative tolerance the loop would add a ninth step.
    assert reached < .8 and reached == pytest.approx(.8, rel=1.e-15)


@pytest.mark.parametrize("stop", [0., -1., float("nan"), float("inf")])
def test_stop_time_must_be_finite_and_positive(stub_case, tmp_path, stop):
    cfg, _calls, _response = stub_case("dt_s,top_v_mm\n0.01,0\n0.01,1\n")
    with pytest.raises(ValueError, match="stop_time_s must be a finite positive"):
        simulation.run_simulation(cfg, tmp_path / "run", torch.device("cpu"), stop_time_s=stop)


def test_resume_rejects_already_completed_requested_step_count(stub_case, tmp_path):
    """The step budget counts total committed steps, including resumed ones."""
    cfg, _calls, _response = stub_case("dt_s,top_v_mm\n0.01,0\n0.01,1\n")
    simulation.run_simulation(cfg, tmp_path / "run", torch.device("cpu"), max_steps=1)
    with pytest.raises(ValueError, match="already reaches requested step count"):
        simulation.run_simulation(cfg, tmp_path / "reject", torch.device("cpu"), max_steps=1,
                                  resume_checkpoint=tmp_path / "run/checkpoints/step_0000.pt")


@pytest.mark.parametrize("key,length,message", [
    ("HI_old", 3, "HI size"), ("alpha_old", 3, "alpha_old size"),
    ("alpha_old_quadratic", 3, "alpha_old_quadratic size"),
    ("previous_temperature_K", 3, "previous temperature size"),
])
def test_restore_history_rejects_mismatched_mesh_arrays(key, length, message):
    """The payload must contain the mesh's committed nodal/element sizes."""
    payload = {"HI_old": torch.zeros(2), "HII_old": torch.zeros(2),
               "He": torch.zeros(2), "alpha_old": torch.zeros(4),
               "alpha_old_quadratic": torch.zeros(4), "previous_temperature_K": torch.zeros(4)}
    payload[key] = torch.zeros(length)
    with pytest.raises(ValueError, match=message):
        simulation._restore_history(payload, torch.ones(2), torch.zeros(4, 2),
                                    SimpleNamespace(coordinates=torch.zeros(4, 2)), torch.device("cpu"))


@pytest.mark.parametrize("text,message", [
    ("", "empty"), ("dt_s,T\n", "empty"),
    ("dt_s,T\n0.01,bad\n", "must be numeric"),
    ("dt_s\n0\n", "positive"),
])
def test_schedule_rejects_incomplete_or_invalid_numeric_data(tmp_path, text, message):
    """Malformed input is rejected before any numerical solve starts."""
    schedule = tmp_path / "invalid.csv"
    schedule.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        simulation.read_schedule(schedule)

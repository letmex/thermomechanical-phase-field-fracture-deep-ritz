"""Validate public load-path inputs and step-controller boundary semantics."""

from dataclasses import asdict
import math

import pytest

from tmcore.solver.load_path import (
    DT_REASON_JUMP,
    DT_REASON_KEYPOINT,
    DT_REASON_NORMAL,
    LoadPath,
    LoadStepParameters,
    compute_next_dt,
    convert_dt_rows_to_keypoints,
    load_path_from_rows,
    read_load_path_csv,
    select_step_endpoint,
    validate_keypoint_rows,
)


def _parameters():
    """Use representable bounds so endpoint assertions avoid rounding noise."""
    return LoadStepParameters(
        load_dt_init_s=0.125, load_dt_min_s=0.03125,
        load_dt_max_s=0.5, load_inc_target=0.125,
        load_dT_target_K=8.0, load_dt_growth_max=2.0,
        load_dt_shrink_min=0.25, load_jump_inc_threshold=0.5,
    )


@pytest.mark.parametrize("rows, exception, message", [
    ([], ValueError, "at least one row"),
    ([0.125], TypeError, "must be a mapping"),
    ([{"load": 1.0}], ValueError, "dt column"),
    ([{"dt_s": 0.125, "load": 1.0}, {"load": 2.0}], ValueError,
     "missing dt column"),
    ([{"dt_s": 0.125, "load": 1.0}, {"dt_s": 0.125, "other": 2.0}],
     ValueError, "columns do not match"),
    ([{"dt_s": True, "load": 1.0}], ValueError, "finite number"),
    ([{"dt_s": 0.125, "load": "1.0"}], ValueError, "finite number"),
])
def test_old_load_rows_reject_invalid_tables(rows, exception, message):
    """Reject malformed prescriptions instead of silently changing the load."""
    with pytest.raises(exception, match=message):
        convert_dt_rows_to_keypoints(rows)


@pytest.mark.parametrize("rows, message", [
    ([{"time_s": 0.0, "load": 1.0}, {"load": 2.0}], "missing time_s"),
    ([{"TIME_S": 0.0, "load": 1.0}], "must be named time_s"),
    ([{"time_s": float("inf"), "load": 1.0}], "finite number"),
    ([{"time_s": 0.0, "load": False}], "finite number"),
])
def test_keypoint_rows_require_canonical_finite_prescriptions(rows, message):
    with pytest.raises(ValueError, match=message):
        validate_keypoint_rows(rows)


@pytest.mark.parametrize("source_dt, message", [
    ((0.125,), "one entry per load row"),
    ((0.125, 0.0), "must be positive"),
    ((0.125, float("nan")), "finite number"),
])
def test_source_intervals_must_match_and_be_positive(source_dt, message):
    with pytest.raises(ValueError, match=message):
        LoadPath(({"time_s": 0.125, "load": 1.0},
                  {"time_s": 0.25, "load": 2.0}), source_dt_s=source_dt)


@pytest.mark.parametrize("index, exception, message", [
    (True, TypeError, "must be an integer"),
    (0.0, TypeError, "must be an integer"),
    (2, IndexError, "out of range"),
])
def test_keypoint_index_is_validated(index, exception, message):
    path = LoadPath.from_rows([{"time_s": 0.125, "load": 1.0}])
    with pytest.raises(exception, match=message):
        path.keypoint(index)


def test_explicit_intervals_and_factory_keep_endpoint_copies():
    """Explicit intervals are differences; editing returned rows is harmless."""
    rows = [{"time_s": 0.125, "load": 1.0},
            {"time_s": 0.375, "load": 3.0}]
    path = load_path_from_rows(rows)
    assert path.step_dt_s(0) == 0.125
    assert path.step_dt_s(1) == 0.25
    assert path.value_at(0.25) == {"time_s": 0.25, "load": 2.0}
    returned = path.value_at_endpoint(0)
    returned["load"] = 9.0
    assert path.keypoint(0)["load"] == rows[0]["load"] == 1.0
    for index in (-1, 2):
        with pytest.raises(IndexError, match="out of range"):
            path.step_dt_s(index)


@pytest.mark.parametrize("contents, message", [
    ("# only comments\n\n", "CSV is empty"),
    ("time_s,load\n0.125,invalid\n", "non-numeric"),
    ("time_s,load\n0.125,\n", "finite number"),
    ("time_s,load\n0.125\n", "finite number"),
])
def test_csv_does_not_supply_defaults_for_missing_loads(tmp_path, contents, message):
    schedule = tmp_path / "invalid_schedule.csv"
    schedule.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        read_load_path_csv(schedule)


def test_parameter_mapping_preserves_controller_result():
    """A config mapping and the dataclass have the same step semantics."""
    parameters = _parameters()
    mapped = asdict(parameters)
    expected = compute_next_dt(0.125, 0.0625, 4.0, parameters)
    assert compute_next_dt(0.125, 0.0625, 4.0, mapped) == expected
    assert expected.dt_s == 0.25
    assert LoadStepParameters.from_mapping(mapped) == parameters
    del mapped["load_inc_target"]
    with pytest.raises(ValueError, match="missing.*load_inc_target"):
        LoadStepParameters.from_mapping(mapped)


@pytest.mark.parametrize("kwargs, message", [
    ({"current_dt_s": 0.0}, "must be positive"),
    ({"current_dt_s": -0.125}, "must be positive"),
    ({"am_reached_iteration_limit": 1}, "must be bool"),
    ({"load_jump_detected": 0}, "must be bool"),
    ({"requested_dt_s": -0.125}, "must be positive"),
    ({"requested_dt_s": float("nan")}, "finite number"),
    ({"delta_T_internal_K": float("inf")}, "finite number"),
])
def test_step_control_rejects_invalid_measurements_and_events(kwargs, message):
    arguments = dict(current_dt_s=0.125, inc_max_n=0.0,
                     delta_T_internal_K=0.0, parameters=_parameters())
    arguments.update(kwargs)
    with pytest.raises(ValueError, match=message):
        compute_next_dt(**arguments)


def test_threshold_and_keypoint_decisions_record_their_cause():
    """An exact threshold is not a jump; geometric truncation keeps its cause."""
    parameters = _parameters()
    at_threshold = compute_next_dt(0.125, 0.5, 0.0, parameters)
    above_threshold = compute_next_dt(
        0.125, math.nextafter(0.5, math.inf), 0.0, parameters,
    )
    assert at_threshold.dt_reason == DT_REASON_NORMAL
    assert above_threshold.dt_reason == DT_REASON_JUMP
    forced_jump = compute_next_dt(0.125, 0.0, 0.0, parameters,
                                  load_jump_detected=True)
    assert forced_jump.dt_reason == DT_REASON_JUMP
    assert forced_jump.dt_s == parameters.load_dt_min_s
    path = LoadPath.from_rows([{"time_s": 0.0, "load": 0.0},
                               {"time_s": 0.25, "load": 1.0}])
    cut = select_step_endpoint(path, 1, 0.125, 0.25, DT_REASON_NORMAL, parameters)
    assert (cut.dt_s, cut.requested_dt_s, cut.dt_reason) == (0.125, 0.25, DT_REASON_KEYPOINT)

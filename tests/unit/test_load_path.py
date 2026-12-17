"""Unit tests for key-point paths and automatic step sizing."""

import math

import pytest

from tmcore.solver.load_path import (
    DT_REASON_ITERATION_LIMIT,
    DT_REASON_JUMP,
    DT_REASON_KEYPOINT,
    DT_REASON_NORMAL,
    LoadPath,
    LoadStepParameters,
    build_load_path,
    compute_next_dt,
    convert_dt_rows_to_keypoints,
    read_load_path_csv,
    select_step_endpoint,
)


def _params(**overrides):
    values = dict(
        load_dt_init_s=0.01,
        load_dt_min_s=0.0025,
        load_dt_max_s=0.1,
        load_inc_target=0.01,
        load_dT_target_K=10.0,
        load_dt_growth_max=2.0,
        load_dt_shrink_min=0.25,
        load_jump_inc_threshold=0.3,
    )
    values.update(overrides)
    return LoadStepParameters(**values)


def test_old_dt_table_is_float64_cumulative_and_preserves_dt():
    rows = [
        {"dt_s": 0.01, "top": 2.0},
        {"dt_s": 0.02, "top": 4.0},
    ]
    path = build_load_path(rows)
    assert path.rows[0]["time_s"] == pytest.approx(0.01)
    assert path.rows[1]["time_s"] == pytest.approx(0.03)
    assert path.step_dt_s(0) == 0.01
    assert path.step_dt_s(1) == 0.02
    assert rows[0] == {"dt_s": 0.01, "top": 2.0}


def test_keypoint_interpolation_and_exact_endpoint_values():
    path = build_load_path([
        {"time_s": 0.0, "top": 1.0},
        {"time_s": 1.0, "top": 3.0},
        {"time_s": 2.0, "top": 7.0},
    ])
    assert path.value_at(0.5) == {"time_s": 0.5, "top": 2.0}
    # The endpoint branch returns the stored key-point value, without an
    # interpolation operation that could alter a decimal's binary value.
    assert path.value_at(1.0) == path.keypoint(1)
    assert path.value_at_endpoint(2) == {"time_s": 2.0, "top": 7.0}


def test_keypoint_rows_must_be_strictly_increasing_and_numeric():
    with pytest.raises(ValueError, match="strictly increasing"):
        build_load_path([{"time_s": 1.0, "x": 0.0}, {"time_s": 1.0, "x": 1.0}])
    with pytest.raises(ValueError, match="finite number"):
        build_load_path([{"time_s": 0.0, "x": float("nan")}])
    with pytest.raises(ValueError, match="outside"):
        build_load_path([{"time_s": 0.0, "x": 0.0}]).value_at(1.0)


def test_dt_aliases_and_mixed_formats_are_checked():
    assert convert_dt_rows_to_keypoints([
        {"thermal_time_step_s": 0.1, "x": 1.0},
        {"thermal_time_step_s": 0.2, "x": 2.0},
    ])[1]["time_s"] == pytest.approx(0.3)
    with pytest.raises(ValueError, match="both time_s and dt_s"):
        build_load_path([{"time_s": 0.0, "dt_s": 0.1, "x": 1.0}])
    with pytest.raises(ValueError, match="positive"):
        build_load_path([{"dt_s": 0.0, "x": 1.0}])


def test_csv_reader_parses_numeric_cells(tmp_path):
    schedule = tmp_path / "schedule.csv"
    schedule.write_text("# comment\ndt_s,top\n0.1,1\n0.2,3\n", encoding="utf-8")
    path = read_load_path_csv(schedule)
    assert path.value_at(0.1)["top"] == 1.0
    assert path.end_time_s == pytest.approx(0.3)


def test_fixed_step_is_a_controller_special_case():
    params = _params(load_dt_init_s=0.01, load_dt_min_s=0.01, load_dt_max_s=0.01,
                     load_inc_target=1.0e9, load_dT_target_K=1.0e9)
    # With an old table and equal numerical bounds, every endpoint keeps the
    # exact source dt and the controller leaves the fixed value unchanged.
    path = build_load_path([
        {"dt_s": 0.01, "top": 1.0},
        {"dt_s": 0.01, "top": 2.0},
    ])
    first = select_step_endpoint(path, 0, 0.0, 0.01, DT_REASON_NORMAL, params)
    assert (first.dt_s, first.time_s, first.next_cursor, first.dt_reason) == (
        0.01, path.endpoint_time_s(0), 1, DT_REASON_NORMAL)
    proposal = compute_next_dt(first.dt_s, 0.0, 0.0, params,
                               requested_dt_s=first.requested_dt_s)
    assert tuple(proposal) == (0.01, DT_REASON_NORMAL)
    second = select_step_endpoint(path, 1, first.time_s, proposal.dt_s,
                                  proposal.dt_reason, params)
    assert second.dt_s == path.step_dt_s(1) == 0.01
    assert second.row == path.keypoint(1)


def test_controller_growth_and_shrink_are_bounded():
    params = _params()
    grown = compute_next_dt(0.05, 1.0e-12, 1.0e-12, params)
    assert grown.dt_s == pytest.approx(0.1)
    shrunk = compute_next_dt(0.05, 0.2, 1.0e5, params)
    assert shrunk.dt_s == pytest.approx(0.0125)


def test_endpoint_cut_merge_and_small_remainder():
    params = _params(load_dt_init_s=0.1, load_dt_min_s=0.0025, load_dt_max_s=0.1)
    path = build_load_path([{"time_s": 0.0, "top": 0.0}, {"time_s": 0.12, "top": 12.0}])
    # A request that would cross the key point is cut to it.
    cut = select_step_endpoint(path, 1, 0.05, 0.1, DT_REASON_NORMAL, params)
    assert cut.dt_s == pytest.approx(0.07) and cut.requested_dt_s == 0.1
    assert (cut.time_s, cut.next_cursor, cut.dt_reason) == (0.12, 2, DT_REASON_KEYPOINT)
    assert cut.row == path.keypoint(1)
    # A request leaving less than dt_min before the key point is merged.
    merged = select_step_endpoint(path, 1, 0.05, 0.069, DT_REASON_NORMAL, params)
    assert merged.dt_s == pytest.approx(0.07) and merged.requested_dt_s == 0.069
    assert merged.dt_reason == DT_REASON_KEYPOINT
    # Otherwise the step ends inside the interval with interpolated loads.
    inside = select_step_endpoint(path, 1, 0.0, 0.06, DT_REASON_NORMAL, params)
    assert (inside.dt_s, inside.next_cursor, inside.dt_reason) == (0.06, 1, DT_REASON_NORMAL)
    assert inside.row["top"] == pytest.approx(6.0)
    # A remaining interval below dt_min is taken in full; an event reason
    # (here a jump) is kept instead of the geometric one.
    pulled = select_step_endpoint(path, 1, 0.119, 0.0025, DT_REASON_JUMP, params)
    assert pulled.dt_s == pytest.approx(0.001)
    assert pulled.dt_reason == DT_REASON_JUMP


def test_growth_after_keypoint_cut_refers_to_the_requested_step():
    params = _params(load_dt_min_s=0.0025, load_dt_max_s=0.1)
    # The step asked for 0.08 s but a key point cut it to 0.01 s.  With a
    # zero increment the bound is 2x the request, clipped to dt_max.
    after_cut = compute_next_dt(0.01, 0.0, 0.0, params, requested_dt_s=0.08)
    assert after_cut.dt_s == pytest.approx(0.1)
    after_small_cut = compute_next_dt(0.01, 0.0, 0.0, params, requested_dt_s=0.03)
    assert after_small_cut.dt_s == pytest.approx(0.06)
    # The rate is still measured on the actual step: an increment of 0.02
    # over 0.01 s with target 0.01 halves the actual step.
    measured = compute_next_dt(0.01, 0.02, 0.0, params, requested_dt_s=0.08)
    assert measured.dt_s == pytest.approx(0.005)
    # Without a cut, or after a merge (which only lengthens the step), the
    # plain growth factor applies, bit for bit equal to omitting the request.
    plain = compute_next_dt(0.03, 0.0, 0.0, params)
    assert compute_next_dt(0.03, 0.0, 0.0, params, requested_dt_s=0.03) == plain
    assert compute_next_dt(0.03, 0.0, 0.0, params, requested_dt_s=0.02) == plain
    assert plain.dt_s == 0.06


def test_controller_iteration_limit_and_jump_reasons_have_priority():
    params = _params()
    limited = compute_next_dt(0.05, 0.01, 0.01, params,
                              am_reached_iteration_limit=True)
    assert limited.dt_s == params.load_dt_min_s
    assert limited.dt_reason == DT_REASON_ITERATION_LIMIT
    jumped = compute_next_dt(0.05, 0.4, 0.01, params)
    assert jumped.dt_s == params.load_dt_min_s
    assert jumped.dt_reason == DT_REASON_JUMP
    both = compute_next_dt(0.05, 0.4, 0.01, params,
                           am_reached_iteration_limit=True, requested_dt_s=0.1)
    assert both.dt_reason == DT_REASON_JUMP
    assert both.dt_s == params.load_dt_min_s


@pytest.mark.parametrize(
    "field,value",
    [
        ("load_dt_init_s", 0.0),
        ("load_dt_min_s", 0.2),
        ("load_dt_max_s", 0.001),
        ("load_inc_target", float("nan")),
        ("load_dT_target_K", -1.0),
        ("load_dt_growth_max", 2.1),
        ("load_dt_shrink_min", 0.2),
        ("load_jump_inc_threshold", -1.0),
    ],
)
def test_controller_rejects_invalid_numeric_parameters(field, value):
    values = dict(
        load_dt_init_s=0.01,
        load_dt_min_s=0.0025,
        load_dt_max_s=0.1,
        load_inc_target=0.01,
        load_dT_target_K=10.0,
        load_dt_growth_max=2.0,
        load_dt_shrink_min=0.25,
        load_jump_inc_threshold=0.3,
    )
    values[field] = value
    with pytest.raises(ValueError):
        LoadStepParameters(**values)


def test_controller_rejects_invalid_measurements_and_keypoint_order():
    params = _params()
    with pytest.raises(ValueError, match="non-negative"):
        compute_next_dt(0.01, -1.0, 0.0, params)
    with pytest.raises(ValueError, match="requested_dt_s must be positive"):
        compute_next_dt(0.01, 0.0, 0.0, params, requested_dt_s=0.0)
    path = build_load_path([{"time_s": 0.0, "top": 0.0}, {"time_s": 1.0, "top": 1.0}])
    with pytest.raises(ValueError, match="does not follow"):
        select_step_endpoint(path, 1, 1.0, 0.01, DT_REASON_NORMAL, params)
    with pytest.raises(ValueError, match="finite and positive"):
        select_step_endpoint(path, 1, 0.5, float("nan"), DT_REASON_NORMAL, params)

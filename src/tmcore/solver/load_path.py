"""Generic load paths and numerical load-step control.

The module is deliberately independent from the simulation loop.  It turns
either a key-point table (``time_s``) or an old per-row ``dt_s`` table into a
validated :class:`LoadPath`, evaluates loads at a backward-Euler step end, and
computes the next step size from the two numerical targets.  Keeping these
operations pure makes their floating-point and endpoint semantics testable
before they are connected to the solver.
"""

from __future__ import annotations

import bisect
import csv
import math
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, Union


# The integer values are written to steps.csv (column dt_reason).
DT_REASON_NORMAL = 0
DT_REASON_KEYPOINT = 1
DT_REASON_ITERATION_LIMIT = 2
DT_REASON_JUMP = 3

_TIME_KEY = "time_s"
_DEFAULT_DT_KEYS = ("dt_s", "thermal_time_step_s", "time_step_s")


def _finite_number(value: Any, name: str) -> float:
    """Convert a scalar to a finite Python float with a clear error."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("%s must be a finite number" % name)
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("%s must be a finite number" % name)
    return result


def _normalise_rows(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Copy row mappings and reject non-mapping/empty input."""
    copied = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError("load row %d must be a mapping" % index)
        copied.append(dict(row))
    if not copied:
        raise ValueError("load path must contain at least one row")
    return copied


def _find_key(row: Mapping[str, Any], candidates: Sequence[str]) -> Optional[str]:
    """Find a case-insensitive spelling of one of ``candidates``."""
    by_lower = {str(key).strip().lower(): key for key in row}
    for candidate in candidates:
        if candidate.lower() in by_lower:
            return by_lower[candidate.lower()]
    return None


def _check_load_columns(rows: Sequence[Mapping[str, Any]], excluded: set[str]) -> tuple[str, ...]:
    """Validate common numeric load columns and return their original names."""
    first = {str(key) for key in rows[0] if str(key) not in excluded}
    for index, row in enumerate(rows[1:], start=1):
        current = {str(key) for key in row if str(key) not in excluded}
        if current != first:
            missing = sorted(first - current)
            extra = sorted(current - first)
            raise ValueError(
                "load row %d columns do not match row 0 (missing=%s, extra=%s)"
                % (index, missing, extra)
            )
    for index, row in enumerate(rows):
        for key in first:
            _finite_number(row[key], "load column %r at row %d" % (key, index))
    return tuple(str(key) for key in rows[0] if str(key) in first)


def convert_dt_rows_to_keypoints(
    rows: Iterable[Mapping[str, Any]],
    *,
    dt_key: Optional[str] = None,
    dt_keys: Sequence[str] = _DEFAULT_DT_KEYS,
) -> list[dict[str, float]]:
    """Convert an old per-step table to key points by float64 accumulation.

    Every input row contributes one endpoint.  The time is accumulated in
    Python ``float`` (IEEE-754 binary64), while the selected ``dt`` column is
    removed from the load values.  Input load values are copied as floats and
    the input mappings are never modified.
    """
    copied = _normalise_rows(rows)
    first = copied[0]
    selected = dt_key or _find_key(first, tuple(dt_keys))
    if selected is None:
        raise ValueError("old load table must contain a dt column (%s)" % ", ".join(dt_keys))
    selected_lower = str(selected).strip().lower()
    # Resolve the same spelling in every row; a missing dt is an invalid table.
    resolved = []
    for index, row in enumerate(copied):
        match = _find_key(row, (selected_lower,))
        if match is None:
            raise ValueError("load row %d is missing dt column %r" % (index, selected))
        resolved.append(match)
    excluded = {str(key) for key in resolved}
    columns = _check_load_columns(copied, excluded)

    keypoints: list[dict[str, float]] = []
    time_s = 0.0
    for index, row in enumerate(copied):
        dt = _finite_number(row[resolved[index]], "dt at row %d" % index)
        if dt <= 0.0:
            raise ValueError("dt at row %d must be positive" % index)
        # This is deliberately an explicit binary64 accumulation.  Do not use
        # decimal rounding: old fixed-step schedules must retain their values.
        time_s += dt
        point = {_TIME_KEY: float(time_s)}
        point.update({column: float(row[column]) for column in columns})
        keypoints.append(point)
    return keypoints


def validate_keypoint_rows(
    rows: Iterable[Mapping[str, Any]],
) -> list[dict[str, float]]:
    """Validate and copy a strict ``time_s`` key-point table."""
    copied = _normalise_rows(rows)
    time_keys = []
    for index, row in enumerate(copied):
        match = _find_key(row, (_TIME_KEY,))
        if match is None:
            raise ValueError("key-point row %d is missing time_s" % index)
        time_keys.append(match)
    # A key-point table must use the canonical spelling so callers do not have
    # to guess which key should be emitted in a checkpoint or report.
    if any(str(key) != _TIME_KEY for key in time_keys):
        raise ValueError("key-point time column must be named time_s")
    columns = _check_load_columns(copied, {_TIME_KEY})
    previous = None
    output: list[dict[str, float]] = []
    for index, row in enumerate(copied):
        time_s = _finite_number(row[_TIME_KEY], "time_s at row %d" % index)
        if previous is not None and time_s <= previous:
            raise ValueError("time_s must be strictly increasing (row %d)" % index)
        previous = time_s
        point = {_TIME_KEY: time_s}
        point.update({column: float(row[column]) for column in columns})
        output.append(point)
    return output


@dataclass(frozen=True)
class LoadPath:
    """A validated load path whose values are defined at strict key points.

    ``rows`` contain only ``time_s`` and load columns.  Exact key-point times
    return the stored values directly, which preserves the old table's values
    instead of routing them through interpolation arithmetic.
    """

    rows: tuple[Mapping[str, float], ...]
    source_dt_s: Optional[tuple[float, ...]] = None

    def __post_init__(self) -> None:
        validated = validate_keypoint_rows(self.rows)
        if len(validated) != len(self.rows):  # pragma: no cover - defensive
            raise ValueError("invalid load path row count")
        object.__setattr__(self, "rows", tuple(validated))
        if self.source_dt_s is not None:
            dt = tuple(_finite_number(value, "source_dt_s") for value in self.source_dt_s)
            if len(dt) != len(validated):
                raise ValueError("source_dt_s must have one entry per load row")
            if any(value <= 0.0 for value in dt):
                raise ValueError("source_dt_s entries must be positive")
            object.__setattr__(self, "source_dt_s", dt)

    @classmethod
    def from_rows(cls, rows: Iterable[Mapping[str, Any]]) -> "LoadPath":
        """Build from either explicit key points or an old ``dt`` table."""
        copied = _normalise_rows(rows)
        has_time = _find_key(copied[0], (_TIME_KEY,)) is not None
        has_dt = _find_key(copied[0], _DEFAULT_DT_KEYS) is not None
        if has_time and has_dt:
            raise ValueError("a load row cannot contain both time_s and dt_s")
        if has_time:
            return cls(tuple(validate_keypoint_rows(copied)))
        converted = convert_dt_rows_to_keypoints(copied)
        selected = _find_key(copied[0], _DEFAULT_DT_KEYS)
        assert selected is not None  # convert_dt_rows_to_keypoints checked it
        source_dt = tuple(float(row[_find_key(row, (selected,))]) for row in copied)
        return cls(tuple(converted), source_dt_s=source_dt)

    @property
    def n_points(self) -> int:
        """Number of key points (and old-table load steps)."""
        return len(self.rows)

    @property
    def columns(self) -> tuple[str, ...]:
        """Load-column names in table order."""
        return tuple(key for key in self.rows[0] if key != _TIME_KEY)

    @property
    def start_time_s(self) -> float:
        return float(self.rows[0][_TIME_KEY])

    @property
    def end_time_s(self) -> float:
        return float(self.rows[-1][_TIME_KEY])

    def keypoint(self, index: int) -> dict[str, float]:
        """Return a copy of key point ``index`` including ``time_s``."""
        if not isinstance(index, int) or isinstance(index, bool):
            raise TypeError("key-point index must be an integer")
        try:
            return dict(self.rows[index])
        except IndexError as exc:
            raise IndexError("key-point index out of range: %d" % index) from exc

    def endpoint_time_s(self, index: int) -> float:
        """Return the exact endpoint time for a zero-based step index."""
        return float(self.rows[index][_TIME_KEY])

    def step_dt_s(self, index: int) -> float:
        """Return the interval ending at key point ``index``.

        For converted old rows the original ``dt`` scalar is returned.  This
        avoids replacing a legacy value by a subtraction of accumulated times.
        Explicit key-point tables use the mathematical time difference.
        """
        if not 0 <= index < self.n_points:
            raise IndexError("step index out of range: %d" % index)
        if self.source_dt_s is not None:
            return self.source_dt_s[index]
        if index == 0:
            return self.start_time_s
        return self.rows[index][_TIME_KEY] - self.rows[index - 1][_TIME_KEY]

    def value_at(self, time_s: Real) -> dict[str, float]:
        """Evaluate all loads at ``time_s`` using endpoint-preserving interpolation.

        A time equal to a key point returns that row directly.  This explicit
        branch is required for fixed-step bitwise regression.  Values outside
        the tabulated interval raise ``ValueError`` rather than silently
        extrapolating.
        """
        t = _finite_number(time_s, "time_s")
        if t < self.start_time_s or t > self.end_time_s:
            raise ValueError("time_s %.17g is outside [%.17g, %.17g]" %
                             (t, self.start_time_s, self.end_time_s))
        times = tuple(float(row[_TIME_KEY]) for row in self.rows)
        right = bisect.bisect_left(times, t)
        if right < self.n_points and t == times[right]:
            return self.keypoint(right)
        if right <= 0 or right >= self.n_points:
            raise ValueError("cannot interpolate load at time_s %.17g" % t)
        left = right - 1
        t0, t1 = times[left], times[right]
        fraction = (t - t0) / (t1 - t0)
        result = {_TIME_KEY: t}
        for column in self.columns:
            y0 = self.rows[left][column]
            result[column] = y0 + fraction * (self.rows[right][column] - y0)
        return result

    def value_at_endpoint(self, index: int) -> dict[str, float]:
        """Return the load for a step endpoint without interpolation."""
        return self.keypoint(index)


def build_load_path(rows: Iterable[Mapping[str, Any]]) -> LoadPath:
    """Public factory accepting both supported table formats."""
    return LoadPath.from_rows(rows)


def load_path_from_rows(rows: Iterable[Mapping[str, Any]]) -> LoadPath:
    """Backward-compatible alias for :func:`build_load_path`."""
    return build_load_path(rows)


def read_load_path_csv(path: Union[str, Path]) -> LoadPath:
    """Read a CSV key-point or old ``dt`` table and validate all numbers."""
    path = Path(path)
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(
            line for line in handle if line.strip() and not line.lstrip().startswith("#")
        )
        if reader.fieldnames is None:
            raise ValueError("load path CSV is empty: %s" % path)
        rows = []
        for row in reader:
            parsed = {}
            for key, value in row.items():
                # Keep an empty cell as an error in LoadPath's numeric
                # validation; silently turning it into zero would change the
                # prescribed load.
                if value is None or value.strip() == "":
                    parsed[key] = value
                else:
                    try:
                        parsed[key] = float(value)
                    except ValueError as exc:
                        raise ValueError(
                            "load path CSV column %r contains non-numeric value %r"
                            % (key, value)
                        ) from exc
            rows.append(parsed)
    return build_load_path(rows)


@dataclass(frozen=True)
class LoadStepParameters:
    """Numerical-only parameters for the G2 step-size controller."""

    load_dt_init_s: float
    load_dt_min_s: float
    load_dt_max_s: float
    load_inc_target: float
    load_dT_target_K: float
    load_dt_growth_max: float
    load_dt_shrink_min: float
    load_jump_inc_threshold: float

    def __post_init__(self) -> None:
        names = (
            "load_dt_init_s", "load_dt_min_s", "load_dt_max_s",
            "load_inc_target", "load_dT_target_K", "load_dt_growth_max",
            "load_dt_shrink_min", "load_jump_inc_threshold",
        )
        values = {name: _finite_number(getattr(self, name), name) for name in names}
        for name, value in values.items():
            object.__setattr__(self, name, value)
        if values["load_dt_min_s"] > values["load_dt_init_s"]:
            raise ValueError("load_dt_min_s must be <= load_dt_init_s")
        if values["load_dt_init_s"] > values["load_dt_max_s"]:
            raise ValueError("load_dt_init_s must be <= load_dt_max_s")
        for name in ("load_dt_init_s", "load_dt_min_s", "load_dt_max_s",
                     "load_inc_target", "load_dT_target_K"):
            if values[name] <= 0.0:
                raise ValueError("%s must be positive" % name)
        if not 1.0 <= values["load_dt_growth_max"] <= 2.0:
            raise ValueError("load_dt_growth_max must be in [1, 2]")
        if not 0.25 <= values["load_dt_shrink_min"] <= 1.0:
            raise ValueError("load_dt_shrink_min must be in [0.25, 1]")
        if values["load_jump_inc_threshold"] < 0.0:
            raise ValueError("load_jump_inc_threshold must be non-negative")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "LoadStepParameters":
        """Construct parameters from a config-like mapping."""
        names = cls.__dataclass_fields__.keys()
        missing = [name for name in names if name not in values]
        if missing:
            raise ValueError("missing load-step parameter(s): %s" % ", ".join(missing))
        return cls(**{name: values[name] for name in names})


@dataclass(frozen=True)
class StepEndpoint:
    """One selected load step, before the solver runs it.

    ``dt_s`` is the actual step length and ``requested_dt_s`` the controller's
    request before key-point landing changed it.  ``row`` holds the loads at
    the step end (backward Euler); ``next_cursor`` is the index of the key
    point that the following step must not cross.
    """

    row: Mapping[str, float]
    dt_s: float
    requested_dt_s: float
    time_s: float
    next_cursor: int
    dt_reason: int


def select_step_endpoint(
    path: LoadPath,
    cursor: int,
    time_s: Real,
    proposed_dt_s: Real,
    proposed_reason: int,
    parameters: LoadStepParameters,
) -> StepEndpoint:
    """Select one positive step without crossing key point ``cursor``.

    A step that would cross the key point is cut to it; a step that would
    leave less than ``load_dt_min_s`` before it is extended to it (merge).
    The key-point index is advanced only by this explicit endpoint decision,
    never by comparing a repeatedly accumulated time to all key-point times.
    Converted dt tables with equal numerical bounds retain the source dt,
    which keeps the fixed-step special case bitwise.
    """
    target = path.endpoint_time_s(cursor)
    remaining = float(target - time_s)
    if remaining <= 0.0:
        raise ValueError("load-path cursor does not follow the committed time")
    requested = float(proposed_dt_s)
    if path.source_dt_s is not None and parameters.load_dt_min_s == parameters.load_dt_max_s:
        requested = path.source_dt_s[cursor]
    if not math.isfinite(requested) or requested <= 0.0:
        raise ValueError("load-path proposed dt must be finite and positive")
    # This comparison absorbs subtraction roundoff only.  Reaching a key
    # point is still recorded by its cursor and its exact stored time.
    equals_interval = math.isclose(requested, remaining, rel_tol=1.0e-12, abs_tol=0.0)
    reaches_keypoint = (
        requested >= remaining or equals_interval
        or remaining - requested < parameters.load_dt_min_s
    )
    reason = int(proposed_reason)
    if reaches_keypoint:
        actual_dt = requested if equals_interval else remaining
        endpoint = target
        row = path.value_at_endpoint(cursor)
        next_cursor = cursor + 1
        if not equals_interval and reason == DT_REASON_NORMAL:
            reason = DT_REASON_KEYPOINT
    else:
        actual_dt = requested
        endpoint = float(time_s + actual_dt)
        next_cursor = cursor
        if endpoint < path.start_time_s:
            # A table without t=0 provides no earlier value.  Holding its
            # first load is conservative and explicit, instead of inventing
            # an initial ramp that could change the physical problem.
            row = path.value_at_endpoint(0)
            row[_TIME_KEY] = endpoint
        else:
            row = path.value_at(endpoint)
    return StepEndpoint(row, float(actual_dt), float(requested), float(endpoint),
                        next_cursor, reason)


@dataclass(frozen=True)
class StepSizeDecision:
    """Result of one post-commit step-size update."""

    dt_s: float
    dt_reason: int

    def __iter__(self):
        """Allow ``dt_s, dt_reason = decision`` in the simulation loop."""
        yield self.dt_s
        yield self.dt_reason


def _check_measurement(value: Any, name: str) -> float:
    """Validate a measured non-negative increment used by the controller."""
    result = _finite_number(value, name)
    if result < 0.0:
        raise ValueError("%s must be non-negative" % name)
    return result


def compute_next_dt(
    current_dt_s: Real,
    inc_max_n: Real,
    delta_T_internal_K: Real,
    parameters: LoadStepParameters,
    *,
    requested_dt_s: Optional[Real] = None,
    am_reached_iteration_limit: bool = False,
    load_jump_detected: Optional[bool] = None,
) -> StepSizeDecision:
    """Propose the next load step from the step just committed.

    ``current_dt_s`` is the actual length of that step.  The increments
    measured over it give ``r_d = load_inc_target / inc_max_n`` and
    ``r_T = load_dT_target_K / delta_T_internal_K``; their minimum is clipped
    to ``[load_dt_shrink_min, load_dt_growth_max * reference / current_dt]``
    and the resulting step to ``[dt_min, dt_max]``.

    ``requested_dt_s`` is the step the controller asked for before key-point
    landing changed it.  A key-point cut is a geometric constraint, not
    evidence that the solution needs smaller steps, so the growth bound is
    taken relative to the larger of the request and the actual step: a cut
    does not reset the step memory, while a merge (which only lengthens the
    step) and an uncut step keep the plain growth factor.  An iteration-limit
    event (reason 2) or a damage jump above the threshold (reason 3) resets
    the step to ``dt_min``; the jump takes precedence in the recorded reason.
    Key-point landing itself is done by :func:`select_step_endpoint`.
    """
    if not isinstance(parameters, LoadStepParameters):
        parameters = LoadStepParameters.from_mapping(parameters)  # type: ignore[arg-type]
    current_dt = _finite_number(current_dt_s, "current_dt_s")
    if current_dt <= 0.0:
        raise ValueError("current_dt_s must be positive")
    growth_reference = current_dt
    if requested_dt_s is not None:
        requested = _finite_number(requested_dt_s, "requested_dt_s")
        if requested <= 0.0:
            raise ValueError("requested_dt_s must be positive")
        growth_reference = max(current_dt, requested)
    inc = _check_measurement(inc_max_n, "inc_max_n")
    dtemp = _check_measurement(delta_T_internal_K, "delta_T_internal_K")
    if not isinstance(am_reached_iteration_limit, bool):
        raise ValueError("am_reached_iteration_limit must be bool")
    jump = inc > parameters.load_jump_inc_threshold
    if load_jump_detected is not None:
        if not isinstance(load_jump_detected, bool):
            raise ValueError("load_jump_detected must be bool")
        jump = jump or load_jump_detected

    ratio_damage = parameters.load_inc_target / max(inc, 1.0e-12)
    ratio_temperature = parameters.load_dT_target_K / max(dtemp, 1.0e-12)
    ratio = min(ratio_damage, ratio_temperature)
    # growth_reference / current_dt is exactly 1.0 for an uncut step, so the
    # uncut and fixed-step paths are unchanged bit for bit.
    ratio = min(max(ratio, parameters.load_dt_shrink_min),
                parameters.load_dt_growth_max * (growth_reference / current_dt))
    candidate = min(max(current_dt * ratio, parameters.load_dt_min_s),
                    parameters.load_dt_max_s)
    reason = DT_REASON_NORMAL
    if am_reached_iteration_limit:
        candidate = parameters.load_dt_min_s
        reason = DT_REASON_ITERATION_LIMIT
    if jump:
        candidate = parameters.load_dt_min_s
        reason = DT_REASON_JUMP
    return StepSizeDecision(float(candidate), reason)


__all__ = [
    "DT_REASON_NORMAL", "DT_REASON_KEYPOINT", "DT_REASON_ITERATION_LIMIT",
    "DT_REASON_JUMP", "LoadPath", "build_load_path", "load_path_from_rows",
    "validate_keypoint_rows", "convert_dt_rows_to_keypoints",
    "read_load_path_csv", "LoadStepParameters", "StepEndpoint",
    "select_step_endpoint", "StepSizeDecision", "compute_next_dt",
]

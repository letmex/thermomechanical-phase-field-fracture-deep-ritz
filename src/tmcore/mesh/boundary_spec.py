"""Load and validate problem boundary data from a TOML file.

Boundary entities are problem data, while this module contains the single
generic validation path used by PINN and verification callers.  Essential
boundaries are restricted to complete straight sides of the mesh bounding box;
natural boundaries may contain arbitrary line entities, including hole edges.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

try:  # Python 3.11+
    import tomllib  # type: ignore
except ImportError:  # Python 3.9
    import tomli as tomllib  # type: ignore

from .gmsh_io import parse_mesh_boundary_groups, parse_mesh_vertices


_FIELDS = {"u", "v", "T"}
_SIDES = ("bottom", "top", "left", "right")
_OPPOSITE = {frozenset(("bottom", "top")), frozenset(("left", "right"))}


@dataclass(frozen=True)
class DirichletSpec:
    """One essential boundary entry."""

    field: str
    edges: tuple[int, ...]
    column: str


@dataclass(frozen=True)
class HeatFluxSpec:
    """Inward normal heat flux entry."""

    edges: tuple[int, ...]
    column: str


@dataclass(frozen=True)
class ConvectionSpec:
    """Outward convection entry ``h (T - T_inf)``."""

    edges: tuple[int, ...]
    h_W_per_m2K: float
    column: str


@dataclass(frozen=True)
class TractionSpec:
    """Mechanical traction entry in kN/mm^2, ordered as (tx, ty).

    An empty column omits that component; a named zero-valued column still
    prescribes the component and therefore cannot overlap its Dirichlet data.
    """

    edges: tuple[int, ...]
    columns: tuple[str, str]


@dataclass(frozen=True)
class BoundarySpec:
    """Validated boundary data independent of a particular solver."""

    dirichlet: tuple[DirichletSpec, ...] = ()
    heat_flux: tuple[HeatFluxSpec, ...] = ()
    convection: tuple[ConvectionSpec, ...] = ()
    traction: tuple[TractionSpec, ...] = ()
    anchor_xy_mm: tuple[float, float] = (0.0, 0.0)
    heat_source_column: str = ""

    @property
    def dirichlet_fields(self) -> dict[str, tuple[DirichletSpec, ...]]:
        """Group essential entries by field without losing declaration order."""
        grouped = {field: [] for field in _FIELDS}
        for entry in self.dirichlet:
            grouped[entry.field].append(entry)
        return {key: tuple(value) for key, value in grouped.items()}

    def entity_summary(self) -> dict[str, object]:
        """Return a stable, JSON-friendly physical-boundary summary."""
        return {
            "dirichlet": [
                {"field": x.field, "edges": list(x.edges), "column": x.column}
                for x in self.dirichlet
            ],
            "heat_flux": [{"edges": list(x.edges), "column": x.column} for x in self.heat_flux],
            "convection": [
                {"edges": list(x.edges), "h_W_per_m2K": x.h_W_per_m2K, "column": x.column}
                for x in self.convection
            ],
            "traction": [{"edges": list(x.edges), "columns": list(x.columns)} for x in self.traction],
            "anchor_xy_mm": list(self.anchor_xy_mm),
            "heat_source_column": self.heat_source_column,
        }


def _edges(value: object, label: str) -> tuple[int, ...]:
    """Parse a non-empty list of positive line entity IDs."""
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label}.edges must be a non-empty list")
    result = tuple(int(item) for item in value)
    if any(item < 0 for item in result):
        raise ValueError(f"{label}.edges must contain non-negative entity IDs")
    if len(set(result)) != len(result):
        raise ValueError(f"{label}.edges contains a duplicate entity")
    return result


def _column(value: object, label: str, *, allow_empty: bool = True) -> str:
    """Parse a load-table column name."""
    if not isinstance(value, str):
        raise ValueError(f"{label}.column must be a string")
    if not allow_empty and not value.strip():
        raise ValueError(f"{label}.column cannot be empty for this field")
    return value.strip()


def load_boundary_file(path: str | Path) -> BoundarySpec:
    """Read a boundary TOML file into a solver-neutral ``BoundarySpec``."""
    path = Path(path)
    with path.open("rb") as handle:
        raw = tomllib.load(handle)

    dirichlet = []
    for index, item in enumerate(raw.get("dirichlet", [])):
        if not isinstance(item, dict):
            raise ValueError(f"dirichlet[{index}] must be a table")
        field = str(item.get("field", ""))
        if field not in _FIELDS:
            raise ValueError(f"dirichlet[{index}].field must be one of u, v, T")
        dirichlet.append(DirichletSpec(field, _edges(item.get("edges"), f"dirichlet[{index}]"),
                                       _column(item.get("column", ""), f"dirichlet[{index}]",
                                               allow_empty=field != "T")))

    def table_list(name: str) -> list[dict]:
        value = raw.get(name, [])
        if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
            raise ValueError(f"{name} must be an array of tables")
        return value

    heat_flux = [HeatFluxSpec(_edges(item.get("edges"), f"heat_flux[{i}]"),
                              _column(item.get("column", ""), f"heat_flux[{i}]"))
                 for i, item in enumerate(table_list("heat_flux"))]
    convection = []
    for i, item in enumerate(table_list("convection")):
        h = float(item.get("h_W_per_m2K", 0.0))
        if h < 0.0:
            raise ValueError(f"convection[{i}].h_W_per_m2K must be non-negative")
        convection.append(ConvectionSpec(_edges(item.get("edges"), f"convection[{i}]"), h,
                                         _column(item.get("column", ""), f"convection[{i}]",
                                                 allow_empty=False)))
    traction = []
    for i, item in enumerate(table_list("traction")):
        columns = item.get("columns")
        if not isinstance(columns, list) or len(columns) != 2 or any(not isinstance(x, str) for x in columns):
            raise ValueError(f"traction[{i}].columns must contain two string names")
        if not any(x.strip() for x in columns):
            raise ValueError(f"traction[{i}].columns must prescribe at least one component")
        traction.append(TractionSpec(_edges(item.get("edges"), f"traction[{i}]"),
                                     (columns[0].strip(), columns[1].strip())))

    anchor = raw.get("anchor_xy_mm", [0.0, 0.0])
    if not isinstance(anchor, list) or len(anchor) != 2:
        raise ValueError("anchor_xy_mm must contain two numbers")
    return BoundarySpec(tuple(dirichlet), tuple(heat_flux), tuple(convection), tuple(traction),
                        (float(anchor[0]), float(anchor[1])),
                        _column(raw.get("heat_source_column", ""), "heat_source_column"))


def _side_for_nodes(nodes: Iterable[int], coordinates: np.ndarray, tolerance: float = 1.0e-12) -> str:
    """Infer a straight bounding-box side using a domain-relative tolerance."""
    values = coordinates[np.asarray(tuple(nodes), dtype=int)]
    xmin, xmax = coordinates[:, 0].min(), coordinates[:, 0].max()
    ymin, ymax = coordinates[:, 1].min(), coordinates[:, 1].max()
    # The tolerance is relative to the mesh extent, while retaining the
    # historical 1e-12 dimensionless requirement for the default argument.
    tol = float(tolerance) * max(xmax - xmin, ymax - ymin)
    matches = []
    if np.all(np.abs(values[:, 1] - ymin) <= tol): matches.append("bottom")
    if np.all(np.abs(values[:, 1] - ymax) <= tol): matches.append("top")
    if np.all(np.abs(values[:, 0] - xmin) <= tol): matches.append("left")
    if np.all(np.abs(values[:, 0] - xmax) <= tol): matches.append("right")
    if len(matches) != 1:
        raise ValueError("essential-boundary entities must lie on one bounding-box straight side")
    return matches[0]


def validate_boundary_spec(spec: BoundarySpec, mesh_file: str | Path,
                           schedule_columns: Iterable[str] = ()) -> dict[str, object]:
    """Validate geometry, admissible field-side combinations and load columns."""
    x, y, _triangles, _area = parse_mesh_vertices(mesh_file)
    coords = np.column_stack((x, y))
    groups = parse_mesh_boundary_groups(mesh_file)
    known = set(groups["line_edges_by_entity"])
    schedule = set(schedule_columns)
    side_entities: dict[str, set[int]] = {side: set() for side in _SIDES}
    for entity, nodes in groups["line_nodes_by_entity"].items():
        try:
            side_entities[_side_for_nodes(nodes, coords)].add(int(entity))
        except ValueError:
            # Hole and internal boundary entities are valid natural boundaries.
            continue

    field_sides: dict[str, list[str]] = {field: [] for field in _FIELDS}
    essential_entities_by_field: dict[str, set[int]] = {field: set() for field in _FIELDS}
    for index, item in enumerate(spec.dirichlet):
        if any(edge not in known for edge in item.edges):
            raise ValueError(f"dirichlet[{index}] references an unknown line entity")
        side = _side_for_nodes([node for edge in item.edges for node in groups["line_nodes_by_entity"][edge]], coords)
        expected = side_entities[side]
        if set(item.edges) != expected:
            raise ValueError(f"dirichlet[{index}] must list every entity on the {side} side")
        if side in field_sides[item.field]:
            raise ValueError(f"field {item.field} repeats the {side} essential boundary")
        field_sides[item.field].append(side)
        essential_entities_by_field[item.field].update(item.edges)
        if item.column:
            if item.column not in schedule_columns:
                raise ValueError(
                    f"dirichlet[{index}] load column {item.column!r} is missing"
                )
            schedule.add(item.column)
        elif item.field == "T":
            raise ValueError("temperature Dirichlet boundary requires a load-table column")

    for field, sides in field_sides.items():
        if len(sides) > 2 or (len(sides) == 2 and frozenset(sides) not in _OPPOSITE):
            raise ValueError(f"field {field} essential sides must be empty, one side, or opposite sides")

    natural_entities: set[int] = set()
    traction_entities_by_field: dict[str, set[int]] = {"u": set(), "v": set()}
    for entries in (spec.heat_flux, spec.convection, spec.traction):
        for item in entries:
            natural_entities.update(item.edges)
            if any(edge not in known for edge in item.edges):
                raise ValueError("natural boundary references an unknown line entity")
    for item in spec.traction:
        # Natural conditions are component-wise: prescribing v on an edge
        # still allows its x traction, including a named column with tx=0.
        for field, column in zip(("u", "v"), item.columns):
            if column:
                overlap = traction_entities_by_field[field] & set(item.edges)
                if overlap:
                    raise ValueError(f"traction repeats the {field} component on an edge")
                traction_entities_by_field[field].update(item.edges)
    for field in ("u", "v"):
        if essential_entities_by_field[field] & traction_entities_by_field[field]:
            raise ValueError(f"an edge cannot carry {field} displacement and natural traction data")
    if any(item.column and item.column not in schedule_columns for item in spec.heat_flux):
        raise ValueError("heat-flux column is missing from the load table")
    for item in spec.convection:
        if item.column not in schedule_columns:
            raise ValueError("convection ambient-temperature column is missing from the load table")
    for item in spec.traction:
        if any(column and column not in schedule_columns for column in item.columns):
            raise ValueError("traction column is missing from the load table")
    if spec.heat_source_column and spec.heat_source_column not in schedule_columns:
        raise ValueError("heat-source column is missing from the load table")
    # At least one displacement component must have an essential side.  The
    # generic anchor removes translation for an unconstrained component, but
    # it cannot by itself eliminate the rigid rotation of a fully free body.
    if not field_sides["u"] and not field_sides["v"]:
        raise ValueError("at least one of u or v must have an essential boundary")
    return {"field_sides": field_sides, "known_entities": sorted(known),
            "natural_entities": sorted(natural_entities), "entity_summary": spec.entity_summary()}

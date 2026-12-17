"""Incremental temperature representation.

    T_n = sum_s phi_s g_s + (1 - sum_s phi_s) T_{n-1} + D * S_n * N(x)

Checks: prescribed values are exact for every supported side set, the blend
is the exact one-dimensional backward-Euler solution (and reduces to the
earlier linear lifts for a long diffusion length), the baseline-free
gradient field differs from T only by a constant, small corrections survive
float32 at the 773 K scale, and the correction scale follows its rule.
"""

import math
from types import SimpleNamespace

import pytest
import torch

from tmcore.nn.fields import TemperatureField, thermal_dirichlet_blend, thermal_load_scale_K

BOUNDS = ((0.0, 1.0), (0.0, 1.0))
SIDES = [("bottom",), ("top",), ("left",), ("right",), ("bottom", "top"), ("left", "right")]


class ConstantNetwork(torch.nn.Module):
    """Network stand-in with a constant output (one column)."""

    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, inputs):
        return inputs.new_full((inputs.shape[0], 1), self.value)


class CoordinateNetwork(torch.nn.Module):
    """Network stand-in whose output varies over the domain."""

    def forward(self, inputs):
        return (0.3 * inputs[:, :1] - 0.2 * inputs[:, 1:2] + 0.1)


def _grid(dtype, n=11):
    """A square grid including all four sides of the unit box."""
    axis = torch.linspace(0.0, 1.0, n, dtype=torch.float64)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack((xx.reshape(-1), yy.reshape(-1)), dim=1).to(dtype)


def _masks(coordinates):
    return {"bottom": coordinates[:, 1] == 0.0, "top": coordinates[:, 1] == 1.0,
            "left": coordinates[:, 0] == 0.0, "right": coordinates[:, 0] == 1.0}


def _field(network, dtype_inp, previous, sides, dt=1.0, diffusivity=1.0, values=(773.15, 300.0)):
    """A prepared field with diffusion length sqrt(diffusivity * dt) (mm)."""
    field = TemperatureField(network, BOUNDS, (), diffusivity, 773.15, scale_floor_K=1.0)
    entries = tuple((side, values[index]) for index, side in enumerate(sides))
    field.prepare_step(dtype_inp, previous, entries, dt)
    return field, entries


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("sides", SIDES)
@pytest.mark.parametrize("ell_mm", [1.0e-3, 0.3, 1.0e4])
def test_prescribed_temperature_values_are_exact(dtype, sides, ell_mm):
    """phi = 1 and D = 0 on a prescribed side: T equals the value bit for bit."""
    coordinates = _grid(dtype)
    previous = 700.0 + 50.0 * torch.sin(3.0 * coordinates[:, 0]) * coordinates[:, 1]
    field, entries = _field(CoordinateNetwork(), coordinates, previous, sides,
                            dt=ell_mm ** 2, diffusivity=1.0)
    temperature, _gradient = field.temperature_and_gradient_field(coordinates)
    masks = _masks(coordinates)
    for side, value in entries:
        assert torch.all(temperature[masks[side]] == coordinates.new_tensor(value))


@pytest.mark.parametrize("sides", SIDES)
def test_long_diffusion_length_reduces_to_linear_lift(sides):
    """l >> L: one side shifts the whole field, a pair interpolates linearly."""
    coordinates = _grid(torch.float64)
    previous = torch.full((coordinates.shape[0],), 650.0, dtype=torch.float64)
    field, entries = _field(ConstantNetwork(0.0), coordinates, previous, sides, dt=1.0e12)
    temperature = field.temperature(coordinates)
    if len(entries) == 1:
        expected = torch.full_like(temperature, entries[0][1])
    else:
        lower, upper = entries if entries[0][0] in ("bottom", "left") else entries[::-1]
        r = coordinates[:, 1] if lower[0] == "bottom" else coordinates[:, 0]
        expected = lower[1] * (1.0 - r) + upper[1] * r
    torch.testing.assert_close(temperature, expected, rtol=0.0, atol=1.0e-9)


@pytest.mark.parametrize("pair", [False, True])
@pytest.mark.parametrize("ell", [0.05, 0.4, 3.0])
def test_blend_is_the_exact_backward_euler_solution(pair, ell):
    """phi - l^2 phi'' = 0 with phi = 1 on the side and phi' = 0 (one side) or
    phi = 0 (opposite side) at the far end, checked by finite differences."""
    n = 2001
    y = torch.linspace(0.0, 1.0, n, dtype=torch.float64)
    coordinates = torch.stack((torch.full_like(y, 0.5), y), dim=1)
    sides = (("bottom", 1.0), ("top", 0.0)) if pair else (("bottom", 1.0),)
    weights, _distance = thermal_dirichlet_blend(coordinates, BOUNDS, sides, ell)
    phi = weights[0][0]
    h = 1.0 / (n - 1)
    second = (phi[2:] - 2.0 * phi[1:-1] + phi[:-2]) / h ** 2
    residual = phi[1:-1] - ell ** 2 * second
    assert float(torch.max(torch.abs(residual))) < 1.0e-5
    assert float(phi[0]) == 1.0
    if pair:
        assert float(phi[-1]) == 0.0
        torch.testing.assert_close(weights[1][0], torch.flip(phi, [0]), rtol=0.0, atol=1e-12)
    else:
        assert abs(float(phi[-1] - phi[-2])) / h < 1.0e-3 * max(1.0, 1.0 / ell)


def test_short_diffusion_length_matches_the_semi_infinite_profile():
    """l << L: phi = exp(-d / l) away from the far side."""
    coordinates = _grid(torch.float64, n=101)
    weights, distance = thermal_dirichlet_blend(coordinates, BOUNDS, (("top", 300.0),), 0.02)
    d = 1.0 - coordinates[:, 1]
    near = d < 0.5
    torch.testing.assert_close(weights[0][0][near], torch.exp(-d[near] / 0.02),
                               rtol=1.0e-12, atol=1.0e-15)
    torch.testing.assert_close(distance, d, rtol=0.0, atol=1e-15)


@pytest.mark.parametrize("sides", SIDES + [()])
def test_gradient_field_differs_from_temperature_by_a_constant(sides):
    coordinates = _grid(torch.float64)
    previous = 760.0 + 10.0 * coordinates[:, 0] ** 2
    field, _entries = _field(CoordinateNetwork(), coordinates, previous, sides, dt=0.09)
    temperature, gradient = field.temperature_and_gradient_field(coordinates)
    offset = temperature - gradient
    torch.testing.assert_close(offset, torch.full_like(offset, float(offset[0])),
                               rtol=0.0, atol=1e-10)


def test_without_dirichlet_sides_the_field_is_previous_plus_scaled_correction():
    coordinates = _grid(torch.float64)
    previous = 700.0 + coordinates[:, 1]
    field = TemperatureField(ConstantNetwork(0.25), BOUNDS, (), 1.0, 773.15, scale_floor_K=1.0)
    scale = field.prepare_step(coordinates, previous, (), 0.01, load_scale_K=8.0)
    assert scale == 8.0
    temperature, gradient = field.temperature_and_gradient_field(coordinates)
    assert torch.equal(temperature, previous + 8.0 * 0.25)
    assert torch.equal(gradient, (previous - 773.15) + 8.0 * 0.25)


def test_float32_small_correction_survives_in_the_gradient_field():
    """A correction far below one ulp at 773 K is kept by the baseline-free field."""
    coordinates = torch.tensor([[0.5, 0.5], [0.5, 1.0]], dtype=torch.float32)
    previous = torch.full((2,), 773.15, dtype=torch.float32)
    field = TemperatureField(ConstantNetwork(1.0e-5), BOUNDS, (), 1.0, 773.15)
    field.prepare_step(coordinates, previous, (("top", 773.15),), 1.0e6)
    _temperature, gradient = field.temperature_and_gradient_field(coordinates)
    assert gradient[1] == 0.0
    assert 0.0 < float(gradient[0]) < 1.0e-5


def test_scale_rule_uses_the_largest_of_floor_jump_and_load_estimate():
    coordinates = _grid(torch.float64)
    previous = torch.full((coordinates.shape[0],), 773.15, dtype=torch.float64)
    field = TemperatureField(ConstantNetwork(0.0), BOUNDS, (), 1.0, 773.15, scale_floor_K=1.0)
    assert field.prepare_step(coordinates, previous, (("top", 373.15),), 1.0e-6) == pytest.approx(400.0)
    assert field.prepare_step(coordinates, previous, (("top", 773.15),), 1.0e-6) == 1.0
    assert field.prepare_step(coordinates, previous, (("top", 773.15),), 1.0e-6,
                              load_scale_K=3.5) == 3.5


def test_field_requires_prepared_nodal_evaluation():
    coordinates = _grid(torch.float64)
    field = TemperatureField(ConstantNetwork(0.0), BOUNDS, (), 1.0, 773.15)
    with pytest.raises(ValueError, match="prepare_step"):
        field.temperature(coordinates)
    field.prepare_step(coordinates, torch.zeros(coordinates.shape[0], dtype=torch.float64), (), 1.0)
    with pytest.raises(ValueError, match="mesh nodes"):
        field.temperature(coordinates[:5])
    with pytest.raises(ValueError, match="one value per mesh node"):
        field.prepare_step(coordinates, torch.zeros(3), (), 1.0)
    with pytest.raises(ValueError, match="time step"):
        field.prepare_step(coordinates, torch.zeros(coordinates.shape[0]), (), 0.0)
    with pytest.raises(ValueError, match="positive"):
        TemperatureField(ConstantNetwork(0.0), BOUNDS, (), 0.0, 773.15)


@pytest.mark.parametrize("side_values", [
    (("diagonal", 600.0),),
    (("bottom", 600.0), ("left", 600.0)),
    (("left", 600.0), ("right", 600.0), ("top", 600.0)),
])
def test_blend_rejects_unsupported_side_sets(side_values):
    with pytest.raises(ValueError, match="side"):
        thermal_dirichlet_blend(_grid(torch.float64), BOUNDS, side_values, 0.1)


def test_blend_rejects_nonpositive_diffusion_length():
    with pytest.raises(ValueError, match="diffusion length"):
        thermal_dirichlet_blend(_grid(torch.float64), BOUNDS, (("top", 1.0),), 0.0)


def test_natural_load_scale_estimates():
    """Flux, convection (capped at its temperature gap) and source estimates."""
    cfg = SimpleNamespace(thermal_rho_kg_per_m3=1040.0, thermal_c_J_per_kgK=170.0,
                          thermal_k0_W_per_mK=418.0)
    rho_c = 1040.0 * 170.0
    previous = torch.tensor([773.15, 700.0], dtype=torch.float64)
    dt = 1.0e-9
    l_eff_m = math.sqrt(418.0 / rho_c * dt)
    state = SimpleNamespace(time_step_s=dt, heat_flux_values={3: 1.0e9},
                            convection_values={}, heat_source_Q_W_per_m3=None,
                            previous_temperature_K=previous)
    assert thermal_load_scale_K(state, cfg, 0.01) == pytest.approx(1.0e9 * dt / (rho_c * l_eff_m))
    state = SimpleNamespace(time_step_s=dt, heat_flux_values={},
                            convection_values={5: {"h_W_per_m2K": 1.0e12, "T_inf_K": 300.0}},
                            heat_source_Q_W_per_m3=None, previous_temperature_K=previous)
    assert thermal_load_scale_K(state, cfg, 0.01) == pytest.approx(473.15)
    state = SimpleNamespace(time_step_s=0.5, heat_flux_values={}, convection_values={},
                            heat_source_Q_W_per_m3=2.0e8, previous_temperature_K=previous)
    assert thermal_load_scale_K(state, cfg, 0.01) == pytest.approx(2.0e8 * 0.5 / rho_c)
    state = SimpleNamespace(time_step_s=0.5, heat_flux_values={}, convection_values={},
                            heat_source_Q_W_per_m3=None, previous_temperature_K=previous)
    assert thermal_load_scale_K(state, cfg, 0.01) == 0.0

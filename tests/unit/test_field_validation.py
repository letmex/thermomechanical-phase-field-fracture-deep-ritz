"""Public field construction rejects invalid data and preserves exact lifts."""

import pytest
import torch

from tmcore.nn.features import unit_box_input
from tmcore.nn.fields import (
    generic_dirichlet_lift,
    generic_displacement_fields,
)


BOUNDS = ((2.0, 4.0), (3.0, 7.0))


def _coordinates():
    """Use domain corners and the center to test exact boundary values."""
    return torch.tensor([[2.0, 3.0], [3.0, 5.0], [4.0, 7.0]],
                        dtype=torch.float64)


class ObservedAffineNetwork(torch.nn.Module):
    """A coordinate field records the real batch size used by each lift."""

    def __init__(self):
        super().__init__()
        self.batch_sizes = []

    def forward(self, inputs):
        self.batch_sizes.append(inputs.shape[0])
        return inputs[:, :2] + inputs.new_tensor([1.0, 2.0])


@pytest.mark.parametrize("kwargs, values, message", [
    ({"field": "u"}, [1.0], "one entry per coordinate"),
    ({"field": "alpha"}, [1.0, 2.0, 3.0], "one of u, v, T"),
    ({"field": "u"}, [1.0, 2.0, 3.0], "anchor network value"),
    ({"field": "T"}, [1.0, 2.0, 3.0], "requires anchor_value"),
    ({"side_values": (("diagonal", 0.0),)}, [1.0, 2.0, 3.0],
     "side must be"),
    ({"side_values": (("left", 0.0), ("bottom", 0.0))},
     [1.0, 2.0, 3.0], "opposite pair"),
    ({"side_values": (("left", 0.0), ("right", 0.0), ("top", 0.0))},
     [1.0, 2.0, 3.0], "opposite pair"),
])
def test_dirichlet_lift_rejects_invalid_inputs(kwargs, values, message):
    with pytest.raises(ValueError, match=message):
        generic_dirichlet_lift(values, _coordinates(), BOUNDS, **kwargs)


def test_unconstrained_temperature_lift_adds_initial_baseline():
    """The temperature baseline is additive and leaves raw gradients intact."""
    coordinates = _coordinates().requires_grad_(True)
    raw = coordinates[:, 0] - 3.0
    temperature = generic_dirichlet_lift(
        raw, coordinates, BOUNDS, field="T", anchor_value=600.0,
    )
    torch.testing.assert_close(temperature, coordinates.new_tensor([599., 600., 601.]),
                               rtol=0.0, atol=0.0)
    derivative = torch.autograd.grad(temperature.sum(), coordinates)[0]
    torch.testing.assert_close(derivative, coordinates.new_tensor([[1., 0.]]).expand(3, 2),
                               rtol=0.0, atol=0.0)


@pytest.mark.parametrize("shape", ["vector", "one_column"])
def test_displacement_network_needs_two_component_outputs(shape):
    def invalid_network(inputs):
        """Deliberately provide a scalar field instead of vector displacement."""
        values = inputs[:, 0]
        return values if shape == "vector" else values[:, None]
    with pytest.raises(ValueError, match="must return"):
        generic_displacement_fields(invalid_network, _coordinates(), BOUNDS,
                                     scale_mm=0.5, frequencies=())


def test_fully_constrained_components_do_not_add_anchor_sample():
    """Two essential components need only the requested evaluation points."""
    network = ObservedAffineNetwork()
    coordinates = _coordinates()
    u, v = generic_displacement_fields(
        network, coordinates, BOUNDS, scale_mm=0.5, frequencies=(),
        u_side_values=(("left", 4.0), ("right", 8.0)),
        v_side_values=(("bottom", 1.0),),
    )
    assert network.batch_sizes == [len(coordinates)]
    torch.testing.assert_close(u, coordinates.new_tensor([4.0, 6.5, 8.0]),
                               rtol=0.0, atol=0.0)
    torch.testing.assert_close(v, coordinates.new_tensor([1.0, 1.5, 2.5]),
                               rtol=0.0, atol=0.0)


def test_feature_mapping_maps_physical_coordinates_to_unit_box():
    """All networks share this feature map (the temperature-side checks of the
    temperature representation live in test_temperature_field.py)."""
    expected = _coordinates().new_tensor([[-1., -1.], [0., 0.], [1., 1.]])
    assert torch.equal(unit_box_input(_coordinates(), BOUNDS), expected)


@pytest.mark.parametrize("bounds", [((2., 2.), (3., 7.)), ((4., 2.), (3., 7.))])
def test_feature_mapping_rejects_nonpositive_domain_spans(bounds):
    with pytest.raises(ValueError, match="positive ranges"):
        unit_box_input(_coordinates(), bounds)

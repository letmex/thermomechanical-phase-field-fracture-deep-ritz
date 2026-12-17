"""Exact supported side lifts and finite-difference energy-conjugate reactions."""

import pytest
import torch

from tmcore.mesh.p2 import prepare_quadratic_phase_data
from tmcore.nn.fields import generic_dirichlet_lift
from tmcore.physics.elastic import mechanics_elastic_energy
from tmcore.physics.material import MaterialProperties
from tmcore.physics.reaction import boundary_reaction_kN_per_mm

SIDE_SETS = [("bottom",), ("top",), ("left",), ("right",),
             ("bottom", "top"), ("left", "right")]


def _mesh(dtype=torch.float64):
    """A square with an interior node and exact binary side coordinates."""
    axis = torch.tensor([0., .005, .01], dtype=dtype)
    xy = torch.tensor([[x, y] for y in axis for x in axis], dtype=dtype)
    triangles = []
    for j in range(2):
        for i in range(2):
            a = 3 * j + i
            triangles.extend(((a, a + 1, a + 3), (a + 1, a + 4, a + 3)))
    conn = torch.tensor(triangles)
    vertices = xy[conn]
    area = .5 * ((vertices[:, 1, 0] - vertices[:, 0, 0]) *
                 (vertices[:, 2, 1] - vertices[:, 0, 1]) -
                 (vertices[:, 2, 0] - vertices[:, 0, 0]) *
                 (vertices[:, 1, 1] - vertices[:, 0, 1]))
    nodes = {"bottom": torch.tensor([0, 1, 2]), "top": torch.tensor([6, 7, 8]),
             "left": torch.tensor([0, 3, 6]), "right": torch.tensor([2, 5, 8])}
    return xy, conn, area, nodes


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("field", ["u", "v", "T"])
@pytest.mark.parametrize("sides", SIDE_SETS)
def test_supported_side_lifts_are_exact(dtype, field, sides):
    """All six side sets impose the prescribed value exactly for each field."""
    xy, _conn, _area, nodes = _mesh(dtype)
    values = torch.linspace(-.9, .8, len(xy), dtype=dtype)
    prescribed = tuple((side, 701.25 + index if field == "T" else .000125 * (index + 1))
                       for index, side in enumerate(sides))
    result = generic_dirichlet_lift(values, xy, ((0., .01), (0., .01)),
                                     prescribed, field=field, scale=1. if field == "T" else .0005)
    for side, value in prescribed:
        assert bool((result[nodes[side]] == torch.as_tensor(value, dtype=dtype)).all())
    # A unit raw field measures the distance factor independently of the lift.
    zero_data = tuple((side, 0.) for side in sides)
    distance = generic_dirichlet_lift(torch.ones_like(values), xy, ((0., .01), (0., .01)),
                                      zero_data, field=field)
    assert float(distance[4]) > 0.


@pytest.mark.parametrize("field", ["u", "v"])
@pytest.mark.parametrize("side", ["bottom", "top", "left", "right"])
@pytest.mark.parametrize("with_traction", [False, True])
def test_each_reaction_matches_total_potential_finite_difference(field, side, with_traction):
    """A side's component reaction is the derivative of E_el - W_ext."""
    xy, conn, area, nodes = _mesh()
    data = prepare_quadratic_phase_data(xy, conn)
    material = MaterialProperties(mat_E=torch.tensor(81.5, dtype=xy.dtype),
                                  mat_nu=torch.tensor(.38, dtype=xy.dtype),
                                  w1=torch.tensor(.016, dtype=xy.dtype),
                                  l0=torch.tensor(.00015, dtype=xy.dtype))
    alpha = torch.linspace(.03, .12, len(data.coordinates), dtype=xy.dtype)
    u = .001 * xy[:, 0] + .0002 * xy[:, 1]
    v = -.0001 * xy[:, 0] + .0007 * xy[:, 1]
    natural_edges = {1: [(0, 1), (1, 2)], 2: [(2, 5), (5, 8)],
                     3: [(6, 7), (7, 8)], 4: [(0, 3), (3, 6)]}
    # Apply traction to an opposite side, leaving the tested essential side's
    # component admissible while exercising the complete total-potential path.
    opposite_entity = {"bottom": 3, "top": 1, "left": 2, "right": 4}[side]
    traction = {opposite_entity: (.007, -.004)} if with_traction else None
    arguments = dict(alpha_quadratic=alpha, alpha_old_quadratic=torch.zeros_like(alpha),
                     thermal_temperature=torch.linspace(760., 766., len(xy), dtype=xy.dtype),
                     thermal_alpha_T=1.89e-5, thermal_Tref=773.15, matprop=material,
                     tm_eps_r=1.e-5, eta_residual=1.e-5,
                     line_edges_by_entity=natural_edges, traction=traction,
                     split_mode="tm_source", thermal_strain="quadrature")
    reaction = boundary_reaction_kN_per_mm(xy, u, v, area, conn, data,
                                            nodes=nodes[side], field=field, **arguments)
    direction = torch.zeros_like(u)
    direction[nodes[side]] = 1.
    h = 1.e-9
    def potential(shift):
        """Perturb the complete prescribed component by one uniform amount."""
        up = u + shift * direction if field == "u" else u
        vp = v + shift * direction if field == "v" else v
        return mechanics_elastic_energy(xy, up, vp, area, conn, data, **arguments)
    fd = (potential(h) - potential(-h)) / (2. * h)
    torch.testing.assert_close(reaction, fd, rtol=2.e-7, atol=1.e-12)

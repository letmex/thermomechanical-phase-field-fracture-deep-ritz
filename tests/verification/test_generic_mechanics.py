"""Shared-boundary mechanics checks on a small P1/P2 mesh."""

import numpy as np
import pytest
import torch

from tmcore.mesh.boundary_spec import BoundarySpec, DirichletSpec, TractionSpec
from tmcore.mesh.p2 import prepare_quadratic_phase_data
from tmcore.physics.elastic import mechanics_elastic_energy, traction_external_work
from tmcore.physics.material import MaterialProperties
from verification.fem.mechanics import FEMech, assemble_traction_load, newton
from verification.fem.schemes import ChainContext


def square():
    """Four CCW triangles have one interior vertex and four exterior sides."""
    xy = torch.tensor([[0., 0.], [1., 0.], [1., 1.], [0., 1.], [.5, .5]], dtype=torch.float64)
    conn = torch.tensor([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    area = torch.full((4,), .25, dtype=torch.float64)
    qdata = prepare_quadratic_phase_data(xy, conn)
    groups = {"line_edges_by_entity": {1: [(0, 1)], 2: [(1, 2)], 3: [(2, 3)], 4: [(3, 0)]},
              "line_nodes_by_entity": {1: [0, 1], 2: [1, 2], 3: [2, 3], 4: [0, 3]}}
    mat = MaterialProperties(mat_E=torch.tensor(81.5, dtype=torch.float64),
                             mat_nu=torch.tensor(.38, dtype=torch.float64),
                             w1=torch.tensor(.016, dtype=torch.float64),
                             l0=torch.tensor(.00015, dtype=torch.float64))
    return xy, conn, area, qdata, groups, mat


def context():
    xy, conn, area, qdata, groups, mat = square()
    ctx = ChainContext(xy, conn, area, qdata, mat, 2.38464e-6, .9936,
                       1.e-5, 1.e-5, 1.89e-5, 773.15, 1.e-10, .01,
                       np.array([0, 1]), np.array([2, 3]), 0, split_mode="tm_source",
                       formulation="history")
    return ctx, groups


def test_fe_traction_load_is_gradient_of_the_shared_external_work():
    xy, _conn, _area, _qdata, groups, _mat = square()
    U = torch.arange(10, dtype=torch.float64).reshape(5, 2).requires_grad_(True)
    traction = {1: (2., 3.), 2: (-1., 4.)}
    work = traction_external_work(xy, U[:, 0], U[:, 1], groups, traction)
    expected = torch.autograd.grad(work, U)[0].reshape(-1)
    actual = assemble_traction_load(xy, groups, traction)
    torch.testing.assert_close(actual, expected, rtol=0., atol=2.e-15)
    torch.testing.assert_close(actual.reshape(5, 2).sum(0), torch.tensor([1., 7.], dtype=torch.float64))


@pytest.mark.parametrize("temperature", [773.15, 750.0])
def test_fe_residual_matches_total_potential_gradient_with_thermal_strain(temperature):
    xy, conn, area, qdata, groups, mat = square()
    U = (torch.tensor([[0., 0.], [.0002, -.00007], [.0004, .0001],
                       [.0001, .0002], [.0002, .0001]], dtype=torch.float64)
         .requires_grad_(True))
    alpha = torch.linspace(.0, .3, qdata.coordinates.shape[0], dtype=torch.float64)
    temp = torch.full((5,), temperature, dtype=torch.float64)
    traction = {2: (.001, .002)}
    potential = mechanics_elastic_energy(xy, U[:, 0], U[:, 1], area, conn, qdata,
                                        alpha, alpha, temp, 1.89e-5, 773.15, mat,
                                        1.e-5, 1.e-5, groups, traction, split_mode="tm_source",
                                        thermal_strain="quadrature")
    expected = torch.autograd.grad(potential, U)[0].reshape(-1)
    fe = FEMech(xy, conn, area, qdata, alpha, temp, mat,
                line_edges_by_entity=groups, traction=traction, split_mode="tm_source",
                thermal_strain="quadrature")
    torch.testing.assert_close(fe.residual(U), expected, rtol=1.e-12, atol=2.e-16)


def test_shared_boundary_values_constraints_and_component_tractions():
    ctx, groups = context()
    spec = BoundarySpec(
        dirichlet=(DirichletSpec("v", (1,), ""), DirichletSpec("u", (4,), "left")),
        traction=(TractionSpec((1,), ("tx", "")), TractionSpec((3,), ("tx2", "")),
                  TractionSpec((3,), ("", "ty"))),
    )
    ctx.set_boundary_spec(spec, groups, {"left": 1.e-4, "tx": .1, "tx2": .2, "ty": -.3})
    assert ctx.traction == {1: (.1, 0.), 3: (.2, -.3)}
    U = ctx.apply_boundary(torch.ones((5, 2), dtype=torch.float64), 0.1)
    assert bool(torch.all(U[[0, 1], 1] == 0.))
    assert bool(torch.all(U[[0, 3], 0] == 1.e-4))
    assert bool(ctx.free[8:10].all())
    ctx.set_time_step(.005)
    assert ctx.c_visc == 1.e-10 / .005
    with pytest.raises(ValueError, match="time_step_s"):
        ctx.set_time_step(0.)


def test_anchor_restricts_only_the_component_without_a_dirichlet_side():
    ctx, groups = context()
    spec = BoundarySpec(dirichlet=(DirichletSpec("v", (1,), ""),))
    ctx.set_boundary_spec(spec, groups, {})
    assert set(ctx.constrained) == {0, 1, 3}
    bad = BoundarySpec(dirichlet=spec.dirichlet, anchor_xy_mm=(.3, .3))
    with pytest.raises(ValueError, match="coincide with a mesh vertex"):
        ctx.set_boundary_spec(bad, groups, {})


def test_newton_solves_shared_boundary_affine_patch_with_formal_residual():
    ctx, groups = context()
    xy = ctx.xy64
    # The stress is derived from the formal energy including residual eta.
    strain = torch.tensor([.0002, -.000076, 0.], dtype=torch.float64, requires_grad=True)
    Ustar = torch.stack((strain[0] * xy[:, 0], strain[1] * xy[:, 1]), 1)
    alpha = torch.zeros(ctx.qdata64.coordinates.shape[0], dtype=torch.float64)
    temp = torch.full((ctx.V,), 773.15, dtype=torch.float64)
    potential = mechanics_elastic_energy(xy, Ustar[:, 0], Ustar[:, 1], ctx.area64,
                                        ctx.conn, ctx.qdata64, alpha, alpha, temp,
                                        1.89e-5, 773.15, ctx.matprop, 1.e-5, 1.e-5,
                                        split_mode="tm_source", thermal_strain="quadrature")
    sx, sy, _shear = torch.autograd.grad(potential, strain)[0].detach().numpy()
    spec = BoundarySpec(dirichlet=(DirichletSpec("v", (1,), ""),), traction=(
        TractionSpec((1,), ("zero", "")), TractionSpec((2,), ("sx", "zero")),
        TractionSpec((3,), ("zero", "sy")), TractionSpec((4,), ("minus_sx", "zero"))))
    ctx.set_boundary_spec(spec, groups, {"zero": 0., "sx": sx, "sy": sy, "minus_sx": -sx})
    fe = FEMech(xy, ctx.conn, ctx.area64, ctx.qdata64, alpha, temp, ctx.matprop,
                line_edges_by_entity=groups, traction=ctx.traction, split_mode="tm_source",
                thermal_strain="quadrature")
    U, _iterations, residual = newton(fe, ctx.apply_boundary(torch.zeros_like(Ustar), 0.), ctx.free, 1.e-13)
    assert residual <= 1.e-13
    torch.testing.assert_close(U, Ustar.detach(), rtol=0., atol=1.e-13)


def test_newton_accepts_a_fully_prescribed_minimal_mesh():
    xy, conn, area, qdata, _groups, mat = square()
    fe = FEMech(xy, conn, area, qdata, torch.zeros(qdata.coordinates.shape[0]),
                torch.full((5,), 773.15), mat, split_mode="tm_source", thermal_strain="quadrature")
    given = torch.zeros((5, 2), dtype=torch.float64)
    result, iterations, residual = newton(fe, given, np.zeros(10, dtype=bool), 1.e-13)
    assert torch.equal(result, given) and iterations == 0 and residual == 0.0

"""Scaled total-potential gradients and zero-traction bitwise identity.

Finite differences hold the detached energy denominator at its base-point
value.  Differencing the fully reevaluated scalar instead would differentiate
through a stop-gradient and test a different derivative from the optimizer.
"""

import copy
import math
from pathlib import Path

import pytest
import torch

from tmcore.config import SimulationConfig, StepState
from tmcore.mesh.p2 import prepare_quadratic_phase_data
from tmcore.nn.fields import displacement_fields_for_state
from tmcore.physics.elastic import mechanics_elastic_energy, traction_external_work
from tmcore.physics.material import MaterialProperties
from tmcore.solver.mechanics_block import (
    evaluate_mechanics_loss,
    log10_energy,
    mechanics_energy_loss,
    run_mechanics_block,
    weight_decay_penalty,
)


def _context(dtype=torch.float64, weight_decay=1.0e-5, traction=True):
    """Small P1/P2 patch with smooth network, fixed damage and thermal strain."""
    inp = torch.tensor(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5]],
        dtype=dtype,
    )
    triangles = torch.tensor([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    area = torch.full((4,), 0.25, dtype=dtype)
    data = prepare_quadratic_phase_data(inp, triangles)
    cfg = SimulationConfig(
        mesh_file=Path("unused.msh"), schedule_file=Path("unused.csv"),
        boundary_file=None,
        domain_x_max=1.0, domain_y_max=1.0,
        mechanics_fourier_frequencies=(), weight_decay=weight_decay,
    )
    # Tanh avoids activation kinks in the parameter-direction finite difference.
    with torch.random.fork_rng():
        torch.manual_seed(13)
        net = torch.nn.Sequential(
            torch.nn.Linear(2, 6), torch.nn.Tanh(), torch.nn.Linear(6, 2),
        ).to(dtype=dtype)
    mat = MaterialProperties(
        torch.tensor(cfg.mat_E, dtype=dtype), torch.tensor(cfg.mat_nu, dtype=dtype),
        torch.tensor(cfg.w1, dtype=dtype), torch.tensor(cfg.l0, dtype=dtype),
    )
    state = StepState(
        mechanics_output_scale_mm=0.02,
        u_side_values=(), v_side_values=(("bottom", 0.0),),
        anchor_xy_mm=(0.0, 0.0),
        line_edges_by_entity={1: ((2, 3),), 2: ((1, 2),)},
        traction_values={1: (0.3, 0.2), 2: (0.1, -0.05)} if traction else None,
    )
    alpha = torch.full((data.coordinates.shape[0],), 0.2, dtype=dtype)
    old = torch.full_like(alpha, 0.1)
    temperature = torch.full((inp.shape[0],), cfg.thermal_Tref - 20.0, dtype=dtype)
    return (net, inp, triangles, area, data, alpha, old, temperature, mat, cfg, state)


def _energy_terms(context):
    """Reevaluate the formal energy and line work independently of the loss."""
    net, inp, triangles, area, data, alpha, old, temperature, mat, cfg, state = context
    u, v = displacement_fields_for_state(
        net, inp, cfg.domain_extrema, state.mechanics_output_scale_mm,
        cfg.mechanics_fourier_frequencies, state,
    )
    elastic = mechanics_elastic_energy(
        inp, u, v, area, triangles, data, alpha, old, temperature,
        cfg.thermal_alpha_T, cfg.thermal_Tref, mat, cfg.tm_eps_r, cfg.eta_residual,
        split_mode=cfg.split_mode, thermal_strain=cfg.thermal_strain_mode,
    )
    work = traction_external_work(inp, u, v, state.line_edges_by_entity,
                                  state.traction_values)
    return elastic, work


@pytest.mark.parametrize("weight_decay", [0.0, 1.0e-5])
def test_scaled_gradient_matches_total_potential_and_finite_difference(weight_decay):
    """Test every parameter plus an independent finite-difference direction."""
    context = _context(weight_decay=weight_decay)
    net, *_, cfg, _state = context
    parameters = tuple(net.parameters())
    loss, _loss_var, potential = evaluate_mechanics_loss(*context)
    elastic, work = _energy_terms(context)
    denominator = math.log(10.0) * elastic.detach().clamp_min(torch.finfo(elastic.dtype).tiny)
    expected = (elastic - work) / denominator + weight_decay * weight_decay_penalty(net)
    loss_grad = torch.autograd.grad(loss, parameters)
    expected_grad = torch.autograd.grad(expected, parameters)
    assert torch.equal(potential, (elastic - work).detach())
    assert float(work.detach()) != 0.0
    for got, want in zip(loss_grad, expected_grad):
        torch.testing.assert_close(got, want, rtol=1.0e-12, atol=1.0e-13)

    # A deterministic direction touches weights and unpenalized biases alike.
    directions = [torch.cos(torch.arange(p.numel(), dtype=p.dtype) + 0.4).reshape_as(p)
                  for p in parameters]
    norm = torch.sqrt(sum(torch.sum(direction**2) for direction in directions))
    directions = [direction / norm for direction in directions]
    analytic = sum(torch.sum(gradient * direction)
                   for gradient, direction in zip(loss_grad, directions))
    originals = [p.detach().clone() for p in parameters]

    def shifted_values(shift):
        with torch.no_grad():
            for p, original, direction in zip(parameters, originals, directions):
                p.copy_(original + shift * direction)
        shifted_elastic, shifted_work = _energy_terms(context)
        regularization = weight_decay * weight_decay_penalty(net)
        # Freeze the base denominator to represent the actual detach derivative.
        frozen_loss = (log10_energy(shifted_elastic) - shifted_work / denominator
                       + regularization)
        scaled_potential = (shifted_elastic - shifted_work) / denominator + regularization
        return float(frozen_loss.detach()), float(scaled_potential.detach())

    h = 1.0e-6
    plus = shifted_values(h)
    minus = shifted_values(-h)
    with torch.no_grad():
        for p, original in zip(parameters, originals):
            p.copy_(original)
    for p, m in zip(plus, minus):
        finite_difference = (p - m) / (2.0 * h)
        assert float(analytic) == pytest.approx(finite_difference, rel=1.0e-7, abs=1.0e-9)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("weight_decay", [0.0, 1.0e-5])
@pytest.mark.parametrize("zero_traction_kind", ["absent", "empty", "prescribed_zero"])
def test_zero_traction_loss_and_every_parameter_gradient_are_bitwise(dtype, weight_decay, zero_traction_kind):
    """The generic correction leaves the old objective and gradients identical."""
    context = _context(dtype=dtype, weight_decay=weight_decay, traction=False)
    if zero_traction_kind == "empty":
        context[-1].traction_values = {}
    elif zero_traction_kind == "prescribed_zero":
        context[-1].traction_values = {1: (0.0, 0.0), 2: (0.0, 0.0)}
    net = context[0]
    elastic, work = _energy_terms(context)
    old_loss_var = log10_energy(elastic)
    old_regularization = weight_decay_penalty(net) if weight_decay != 0 else 0.0
    old_loss = old_loss_var + weight_decay * old_regularization
    old_grad = torch.autograd.grad(old_loss, tuple(net.parameters()))
    diagnostics = {}
    loss, loss_var, potential = evaluate_mechanics_loss(*context, diagnostics=diagnostics)
    new_grad = torch.autograd.grad(loss, tuple(net.parameters()))
    assert float(work) == 0.0
    assert torch.equal(loss_var, old_loss_var)
    assert torch.equal(loss, old_loss)
    assert torch.equal(potential, elastic)
    for got, want in zip(new_grad, old_grad):
        assert torch.equal(got, want)
    assert torch.equal(diagnostics["mechanics_elastic_energy"], elastic)
    assert float(diagnostics["mechanics_external_work"]) == 0.0
    assert torch.equal(diagnostics["mechanics_total_potential"], elastic)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_zero_displacement_pure_traction_has_finite_gradient(dtype):
    """The dtype floor permits the first pure-traction RPROP step."""
    displacement = torch.zeros((), dtype=dtype, requires_grad=True)
    elastic = displacement**2
    external_work = 1.0e-3 * displacement
    loss = mechanics_energy_loss(elastic, external_work)
    gradient, = torch.autograd.grad(loss, displacement)
    expected = -1.0e-3 / (math.log(10.0) * torch.finfo(dtype).tiny)
    assert bool(torch.isfinite(loss))
    assert bool(torch.isfinite(gradient))
    assert float(gradient) == pytest.approx(expected, rel=1.0e-6)
    assert float(gradient) < 0.0


def test_signed_potential_is_logged_without_repeating_the_closure():
    """One RPROP closure records E_el, W_ext and their signed difference."""
    context = _context()
    net = context[0]
    elastic, work = _energy_terms(context)
    # Choose a dead traction direction with work greater than stored energy.
    factor = 10.0 * float(elastic.detach()) / float(work.detach())
    state = context[-1]
    state.traction_values = {
        entity: tuple(factor * component for component in value)
        for entity, value in state.traction_values.items()
    }
    initial = {}
    initial_loss, _loss_var, initial_potential = evaluate_mechanics_loss(
        *context, diagnostics=initial,
    )
    assert float(initial_potential) < 0.0
    assert bool(torch.isfinite(initial_loss))
    before = copy.deepcopy(net.state_dict())
    diagnostics = {}
    losses = run_mechanics_block(*context, num_epochs=1, diagnostics=diagnostics)
    assert len(losses) == 1 and losses[0] == float(initial_loss)
    for key, value in initial.items():
        assert torch.equal(diagnostics[key], value)
    assert any(not torch.equal(before[key], value) for key, value in net.state_dict().items())


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("traction_kind", ["integer_keys", "string_keys", "uniform"])
def test_two_gauss_edge_work_and_nodal_force_match_analytic_integral(wrapped, traction_kind):
    """Verify energy and both component forces on a slanted boundary segment."""
    inp = torch.tensor([[0.0, 0.0], [3.0, 4.0], [2.0, -1.0]], dtype=torch.float64)
    u = torch.tensor([0.2, -0.3, 1.0], dtype=inp.dtype, requires_grad=True)
    v = torch.tensor([-0.4, 0.1, -1.0], dtype=inp.dtype, requires_grad=True)
    groups = {7: ((0, 1),)}
    if traction_kind == "integer_keys":
        traction = {7: (0.6, -0.2)}
        # A segment without prescribed traction must contribute nothing.
        groups[8] = ((1, 2),)
    elif traction_kind == "string_keys":
        traction = {"7": (0.6, -0.2)}
    else:
        traction = (0.6, -0.2)
    if wrapped:
        groups = {"line_edges_by_entity": groups}
    work = traction_external_work(inp, u, v, groups, traction)
    expected = 5.0 * (0.6 * (0.2 - 0.3) / 2.0 - 0.2 * (-0.4 + 0.1) / 2.0)
    assert float(work) == pytest.approx(expected, abs=1.0e-15)
    grad_u, grad_v = torch.autograd.grad(work, (u, v))
    torch.testing.assert_close(grad_u, torch.tensor([1.5, 1.5, 0.0], dtype=inp.dtype),
                               rtol=1.0e-15, atol=1.0e-15)
    torch.testing.assert_close(grad_v, torch.tensor([-0.5, -0.5, 0.0], dtype=inp.dtype),
                               rtol=1.0e-15, atol=1.0e-15)


@pytest.mark.parametrize("energy", [torch.ones(2), torch.tensor(float("nan")),
                                   torch.tensor(float("inf")), torch.tensor(-0.1)])
def test_log10_rejects_invalid_physical_energy(energy):
    """The log transform rejects invalid physics instead of masking it."""
    with pytest.raises(ValueError):
        mechanics_energy_loss(energy, torch.zeros(()))


def test_elastic_kernel_requires_committed_damage_and_nodal_temperature():
    """Reject missing history or incorrectly discretized temperature data."""
    context = _context()
    net, inp, triangles, area, data, alpha, old, temperature, mat, cfg, state = context
    u, v = displacement_fields_for_state(
        net, inp, cfg.domain_extrema, state.mechanics_output_scale_mm,
        cfg.mechanics_fourier_frequencies, state,
    )
    kwargs = dict(alpha_quadratic=alpha, alpha_old_quadratic=old,
                  thermal_temperature=temperature, thermal_alpha_T=cfg.thermal_alpha_T,
                  thermal_Tref=cfg.thermal_Tref, matprop=mat,
                  tm_eps_r=cfg.tm_eps_r, eta_residual=cfg.eta_residual,
                  split_mode=cfg.split_mode, thermal_strain=cfg.thermal_strain_mode)
    with pytest.raises(ValueError, match="requires alpha_old_quadratic"):
        mechanics_elastic_energy(inp, u, v, area, triangles, data,
                                 **dict(kwargs, alpha_old_quadratic=None))
    with pytest.raises(ValueError, match="must be a P1 nodal field"):
        mechanics_elastic_energy(inp, u, v, area, triangles, data,
                                 **dict(kwargs, thermal_temperature=temperature[:1]))


def test_zero_traction_rprop_steps_match_legacy_loss_with_learning_rate_override():
    """The restart learning-rate override preserves the zero-work training path."""
    context = _context(traction=False)
    reference_context = (copy.deepcopy(context[0]),) + context[1:]
    reference_net = reference_context[0]
    learning_rate = 2.0e-6
    optimizer = torch.optim.Rprop(reference_net.parameters(), lr=learning_rate,
                                  step_sizes=(1.0e-10, 50))
    expected_losses = []
    for _epoch in range(3):
        optimizer.zero_grad()
        energy, _work = _energy_terms(reference_context)
        old_loss = log10_energy(energy) + context[-2].weight_decay * weight_decay_penalty(reference_net)
        expected_losses.append(float(old_loss.detach()))
        old_loss.backward()
        optimizer.step()
    actual_losses = run_mechanics_block(*context, num_epochs=3, lr_override=learning_rate)
    assert actual_losses == expected_losses
    for actual, expected in zip(context[0].parameters(), reference_net.parameters()):
        assert torch.equal(actual, expected)

"""Host-sync-free training blocks.

The epoch loops of the mechanics and phase blocks no longer read device
values back every epoch: constants are cached device tensors, the energy
checks and losses are read once per block, the phase block selects its best
candidate on the device, and RPROP is capturable on CUDA.  These tests pin
that the arithmetic and the error behaviour are unchanged:

- a full real load step on the tiny fixture reproduces the digest of the
  pre-refactor code (generated in the documented CPU
  environment, OMP_NUM_THREADS=2, MKL_CBWR=COMPATIBLE);
- the helpers keep the former values and error messages.
"""

import hashlib

import numpy as np
import pytest
import torch

from tmcore.device_constants import device_constant
from tmcore.physics.material import MaterialProperties, mixed_mode_ratio
from tmcore.solver import am_step
from tmcore.solver.mechanics_block import (
    log10_energy, new_invalid_flag, raise_if_invalid_energy,
)
from tmcore.solver.optim import rprop
from test_tiny_am_integration import _context

# sha256 of the committed state and networks after one tiny load step,
# produced by the pre-refactor code (see the module docstring).
PRE_REFACTOR_STEP_DIGEST = "f66ee233acd041c2747e0b8bb5afcb7dffcad0358a084731f5b594694e504cc9"


def _step_digest(args, result):
    """sha256 over every committed array, the networks and the AM log scalars."""
    mech, phase, thermal, _inp, _conn, _area, _data, history = args[:8]
    digest = hashlib.sha256()
    arrays = [result.u, result.v, result.temperature_K, result.alpha_committed_p2,
              history.HI, history.HII, history.He]
    for net in (mech, phase, thermal.net):
        arrays.extend(param.detach() for param in net.parameters())
    for array in arrays:
        digest.update(np.ascontiguousarray(array.detach().cpu().numpy()).tobytes())
    for log in result.am_logs:
        digest.update(np.asarray([log.inc_max, log.delta_max, log.mechanics_elastic_energy,
                                  log.phase_best_index, log.phase_energy_rel_decrease],
                                 dtype=np.float64).tobytes())
    digest.update(str(result.iterations_used).encode())
    return digest.hexdigest()


def test_tiny_load_step_matches_pre_refactor_digest():
    args, top = _context()
    result = am_step.run_load_step(*args, top_nodes=top)
    assert _step_digest(args, result) == PRE_REFACTOR_STEP_DIGEST


def test_device_constant_matches_as_tensor_and_is_cached():
    like = torch.zeros(3, dtype=torch.float32)
    value = ((0.0, 0.01), (0.0, 0.01))
    first = device_constant(value, like)
    assert torch.equal(first, torch.as_tensor(value, dtype=torch.float32))
    # Equal host values share one tensor (lists and tuples alike).
    assert device_constant([[0.0, 0.01], [0.0, 0.01]], like) is first
    assert device_constant(value, like.double()).dtype == torch.float64
    # Tensors bypass the cache and convert exactly as torch.as_tensor does.
    tensor = torch.tensor([1.0, 2.0])
    assert device_constant(tensor, like) is tensor
    # Unhashable host data still converts.
    assert torch.equal(device_constant(np.array([1.0, 2.0]), like), tensor)


@pytest.mark.parametrize("energy, message", [(float("nan"), "finite"), (float("inf"), "finite"),
                                             (-1.0, "non-negative")])
def test_deferred_energy_checks_raise_the_former_errors(energy, message):
    invalid = new_invalid_flag("cpu")
    log10_energy(torch.tensor(energy), invalid)          # recorded, not raised
    with pytest.raises(ValueError, match=message):
        raise_if_invalid_energy(invalid)
    with pytest.raises(ValueError, match=message):
        log10_energy(torch.tensor(energy))               # immediate check unchanged


def test_deferred_energy_check_keeps_the_value():
    invalid = new_invalid_flag("cpu")
    value = log10_energy(torch.tensor(2.0), invalid)
    raise_if_invalid_energy(invalid)
    assert torch.equal(value, log10_energy(torch.tensor(2.0)))


def test_mixed_mode_ratio_cache_follows_changes_of_w1_and_l0():
    matprop = MaterialProperties(torch.tensor(81.5), torch.tensor(0.38),
                                 torch.tensor(0.016), torch.tensor(1.5e-4))
    first = mixed_mode_ratio(matprop, gcII=2.0e-6, gcII_factor=1.0)
    assert first == float(matprop.w1 * matprop.l0 / torch.tensor(2.0e-6))
    assert mixed_mode_ratio(matprop, gcII=2.0e-6, gcII_factor=1.0) == first
    with torch.no_grad():
        matprop.w1.mul_(2.0)                             # in place: version changes
    assert mixed_mode_ratio(matprop, gcII=2.0e-6, gcII_factor=1.0) == float(
        matprop.w1 * matprop.l0 / torch.tensor(2.0e-6))
    matprop.l0 = torch.tensor(3.0e-4)                    # replaced tensor
    assert mixed_mode_ratio(matprop, gcII=2.0e-6, gcII_factor=1.0) == float(
        matprop.w1 * matprop.l0 / torch.tensor(2.0e-6))


def test_rprop_is_capturable_only_on_cuda():
    param = torch.nn.Parameter(torch.zeros(3))
    assert rprop([param], lr=1e-3, step_sizes=(1e-10, 50)).param_groups[0]["capturable"] is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_capturable_rprop_matches_the_default_update_bitwise_on_cuda():
    """Same trajectory as torch's default RPROP, including zero gradients and
    sign changes (the three sign rules)."""
    generator = torch.Generator().manual_seed(7)
    start = torch.randn(64, generator=generator).cuda()
    grads = [torch.randn(64, generator=generator).cuda() for _ in range(12)]
    for grad in grads[::3]:
        grad[::5] = 0.0
    results = []
    for build in (lambda p: torch.optim.Rprop([p], lr=1e-3, step_sizes=(1e-10, 50)),
                  lambda p: rprop([p], lr=1e-3, step_sizes=(1e-10, 50))):
        param = torch.nn.Parameter(start.clone())
        optimizer = build(param)
        for grad in grads:
            param.grad = grad.clone()
            optimizer.step()
        results.append(param.detach().cpu())
    assert torch.equal(results[0], results[1])

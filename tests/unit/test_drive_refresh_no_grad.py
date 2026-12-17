"""The drive refresh of the AM loop runs without an autograd graph.

am_step._drive_from_displacement replaced grad-mode code whose graph (kept
alive by the loop variables u, v and split) held the mechanics network's
activations during the phase block and the next mechanics block.  These tests
pin that the change only saves memory:

- at every AM iteration of a real tiny load step (history and variational
  formulations) the split and the refreshed drive are bitwise those of the
  former grad-mode computation, which did record a graph, and carry none;
- a whole load step with the former grad-mode refresh and one with the current
  refresh give the same committed state, networks and logs, bit for bit.
"""

import dataclasses

import pytest
import torch

from tmcore.config import check_physical_consistency
from tmcore.solver import am_step
from test_sync_free_blocks import _step_digest
from test_tiny_am_integration import _context

# The production function, captured before any test patches the module.
CURRENT_REFRESH = am_step._drive_from_displacement


def _grad_mode_refresh(*args, **kwargs):
    """The former code: the same computation with autograd recording."""
    with torch.enable_grad():
        return CURRENT_REFRESH.__wrapped__(*args, **kwargs)


def _tiny(variational):
    """The tiny AM fixture, optionally in the variational formulation of the
    production configs (vol/dev split, gcII = Gc)."""
    args, top = _context()
    if variational:
        cfg = args[10]
        gc = float(cfg.w1) * float(cfg.l0)
        cfg = dataclasses.replace(cfg, formulation="variational", split_mode="voldev",
                                  gcII=gc, gcII_factor=1.0, chi_strength=None)
        check_physical_consistency(cfg)
        args = args[:10] + (cfg,) + args[11:]
    return args, top


@pytest.mark.parametrize("variational", [False, True])
def test_refresh_equals_the_grad_mode_refresh_and_keeps_no_graph(monkeypatch, variational):
    args, top = _tiny(variational)
    checked = []

    def spy(*call_args, **kwargs):
        split, refreshed = CURRENT_REFRESH(*call_args, **kwargs)
        old_split, old_refreshed = _grad_mode_refresh(*call_args, **kwargs)
        # The former code recorded a graph through the mechanics network.
        assert old_split["psiI"].grad_fn is not None
        for new, old in ((split, old_split), (refreshed, old_refreshed)):
            assert set(new) == set(old)
            for key, value in new.items():
                if torch.is_tensor(value):
                    assert value.grad_fn is None and not value.requires_grad, key
                    assert torch.equal(value, old[key]), key
        checked.append(True)
        return split, refreshed

    monkeypatch.setattr(am_step, "_drive_from_displacement", spy)
    result = am_step.run_load_step(*args, top_nodes=top)
    assert len(checked) == len(result.am_logs) >= 2


@pytest.mark.parametrize("variational", [False, True])
def test_load_step_equals_the_grad_mode_load_step(monkeypatch, variational):
    digests = []
    for refresh in (_grad_mode_refresh, CURRENT_REFRESH):
        args, top = _tiny(variational)
        with monkeypatch.context() as patch:
            patch.setattr(am_step, "_drive_from_displacement", refresh)
            result = am_step.run_load_step(*args, top_nodes=top)
        digests.append(_step_digest(args, result))
    assert digests[0] == digests[1]

"""CUDA-graph replay of the training blocks (solver/replay.py).

On a CUDA device a full real load step (tiny fixture of
test_tiny_am_integration, with enough epochs for a capture) is run twice
from the same initial state: on the default stream, where the epochs run
eagerly, and on a dedicated run stream, where the mechanics and phase
epochs after the warm-up are graph replays.  Every committed array, every
network parameter and the AM log scalars must agree bit for bit.  The CPU
tests check the eager fallback of run_epochs.
"""

import hashlib
from dataclasses import replace

import numpy as np
import pytest
import torch

from tmcore.solver import am_step, replay
from tmcore.solver.replay import WARMUP_EPOCHS, run_epochs, run_stream

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def _to_device(value, device):
    """Move tensors (also inside tuples, lists and dicts) to ``device``."""
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _to_device(item, device) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_to_device(item, device) for item in value)
    return value


def _cuda_context(epochs=6, formulation="history"):
    """The tiny real fixture on CUDA, ``epochs`` epochs per block.

    ``formulation="variational"`` switches the fixture to the production route
    (vol/dev split, gcII = w1 * l0, no history field), so that the replay of that
    path is checked as well."""
    from tmcore.config import check_physical_consistency
    from tmcore.config import StepState
    from tmcore.mesh.p2 import prepare_quadratic_phase_data
    from tmcore.physics.history import initialize_history
    from tmcore.physics.material import MaterialProperties, PFFModel
    from tmcore.solver.simulation import build_models
    from test_tiny_am_integration import _context

    (_mech, _phase, _thermal, inp, conn, area, _data, _history, _material, _pff, cfg,
     state), top = _context()
    cfg = replace(cfg, mechanics_rprop_epochs=epochs, separate_phase_epochs=epochs)
    if formulation == "variational":
        cfg = replace(cfg, formulation="variational", split_mode="voldev",
                      gcII=float(cfg.w1) * float(cfg.l0), gcII_factor=1.0, chi_strength=None)
        check_physical_consistency(cfg)
    device = torch.device("cuda")
    inp, conn, area = inp.to(device), conn.to(device), area.to(device)
    data = prepare_quadratic_phase_data(inp, conn)
    with torch.random.fork_rng(devices=[]):
        mech, phase, thermal = build_models(cfg, device)
    with torch.no_grad():
        phase.output_layer.weight.zero_()
        phase.output_layer.bias.fill_(-2.0)
    history = initialize_history(area, len(inp), len(data.coordinates), device, inp.dtype)
    material = MaterialProperties(*(torch.tensor(value, device=device)
                                    for value in (cfg.mat_E, cfg.mat_nu, cfg.w1, cfg.l0)))
    state = StepState(**{name: _to_device(getattr(state, name), device)
                         for name in StepState.__dataclass_fields__})
    thermal.prepare_step(inp, state.previous_temperature_K, state.temperature_side_values,
                         state.time_step_s)
    args = (mech, phase, thermal, inp, conn, area, data, history, material, PFFModel(), cfg, state)
    return args, top.to(device)


def _digest(args, result):
    """sha256 over the committed state, all networks and the AM log scalars."""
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


@cuda
@pytest.mark.parametrize("formulation", ["history", "variational"])
def test_graph_replayed_load_step_is_bitwise_eager(monkeypatch, formulation):
    replays = []

    class CountingGraph(torch.cuda.CUDAGraph):
        def replay(self):
            replays.append(1)
            return super().replay()

    eager_args, top = _cuda_context(formulation=formulation)
    eager = am_step.run_load_step(*eager_args, top_nodes=top)   # default stream: eager
    assert not replays
    monkeypatch.setattr(torch.cuda, "CUDAGraph", CountingGraph)
    graph_args, top = _cuda_context(formulation=formulation)
    with run_stream("cuda"):
        graphed = am_step.run_load_step(*graph_args, top_nodes=top)
    torch.cuda.synchronize()
    # Both blocks of every AM iteration replayed (epochs - warm-up) times.
    assert len(replays) == 2 * graphed.iterations_used * (6 - WARMUP_EPOCHS)
    assert _digest(graph_args, graphed) == _digest(eager_args, eager)


@cuda
def test_run_epochs_replays_on_a_dedicated_stream():
    """A small Rprop fit: graph replay equals the eager loop bit for bit."""
    from tmcore.solver.optim import rprop

    def fit(on_run_stream):
        torch.manual_seed(3)
        net = torch.nn.Sequential(torch.nn.Linear(3, 16), torch.nn.ReLU(),
                                  torch.nn.Linear(16, 1)).cuda()
        x = torch.linspace(-1.0, 1.0, 60, device="cuda").reshape(20, 3)
        optimizer = rprop(net.parameters(), lr=1e-3, step_sizes=(1e-10, 50))
        seen = torch.zeros((), dtype=torch.int64, device="cuda")

        def epoch(first):
            optimizer.zero_grad()
            loss = torch.log10(net(x).pow(2).mean() + 1.0)
            loss.backward()
            optimizer.step()
            seen.add_(1)
            return loss.detach()

        context = run_stream("cuda") if on_run_stream else torch.cuda.stream(torch.cuda.default_stream())
        with context:
            losses = run_epochs(epoch, 9, "cuda")
        torch.cuda.synchronize()
        return losses.cpu(), [p.detach().cpu() for p in net.parameters()], int(seen)

    eager_losses, eager_params, eager_seen = fit(False)
    graph_losses, graph_params, graph_seen = fit(True)
    assert eager_seen == graph_seen == 9   # in-place state advances in every replay
    assert torch.equal(eager_losses, graph_losses)
    assert all(torch.equal(a, b) for a, b in zip(eager_params, graph_params))


def test_run_epochs_is_eager_on_cpu_and_handles_zero_epochs():
    calls = []

    def epoch(first):
        calls.append(first)
        return torch.tensor(float(len(calls)), dtype=torch.float64)

    losses = run_epochs(epoch, 4, "cpu")
    assert calls == [True, False, False, False]
    assert losses.dtype == torch.float64 and losses.tolist() == [1.0, 2.0, 3.0, 4.0]
    assert run_epochs(epoch, 0, "cpu").numel() == 0 and len(calls) == 4
    assert not replay._can_capture(torch.device("cpu"), 100)

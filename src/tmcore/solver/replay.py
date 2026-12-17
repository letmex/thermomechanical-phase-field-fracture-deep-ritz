"""Epoch loops of the training blocks, replayed from a CUDA graph on GPU.

A block runs the same epoch (zero_grad, forward, backward, RPROP step,
device-side bookkeeping) hundreds of times with fixed shapes and inputs.
On CUDA the epoch is captured once as a CUDA graph after two eager warm-up
epochs and then replayed.  A replay launches the kernels of the captured
epoch with the same arguments in the same order, so every result is
bitwise identical to the eager loop (verified on a full load step of 12 AM
iterations: checkpoint, fields and logs byte-equal).

Timing on an RTX 4060 laptop GPU, second mechanics / phase block, mean of two
rounds, ms per epoch:

    mesh                        before host-sync removal   eager   graph
    SEN, 7.9k vertices          31.7 / 34.6                22.1 / 29.9   18.9 / 27.3
    porous, 27.7k vertices      75.5 / 102.8               67.5 / 97.5   64.2 / 94.8

so one AM iteration (400 + 500 epochs) went from 30.0 to 21.2 s (SEN) and
from 81.6 to 73.1 s (porous).  On that GPU the porous epochs are mostly
arithmetic; the replay removes the per-epoch Python and launch work.

Requirements of an ``epoch`` function:
- every quantity that changes between epochs is a tensor updated in place
  (a replay re-runs kernels, not Python statements);
- no host synchronisation (``.item()``, ``float()``, ``bool()`` of a
  device tensor, host-to-device copies of new data);
- the same code path for every epoch after the first (the warm-up epochs
  also fill caches such as tmcore.device_constants, so the captured epoch
  allocates nothing that eager code relies on afterwards).

Capture needs the run on one non-default CUDA stream (``run_stream``,
entered by solver.simulation.run_simulation).  With earlier blocks on the
legacy default stream, capturing the backward pass failed ("operation would
make the legacy stream depend on a capturing blocking stream"); with
the whole run on one dedicated stream it works.  On the default stream, and
on the CPU, the epochs run eagerly with the same results.
"""

import contextlib

import torch

# Eager epochs before the capture: the first fills the optimizer state and
# the constant caches, the second runs the code path that is captured.
WARMUP_EPOCHS = 2


def run_stream(device):
    """Context entering a fresh dedicated CUDA stream on a CUDA device (a
    no-op elsewhere), for a whole run; see the module docstring."""
    device = torch.device(device)
    if device.type != "cuda":
        return contextlib.nullcontext()
    return torch.cuda.stream(torch.cuda.Stream(device=device))


def _can_capture(device, num_epochs):
    if device.type != "cuda" or num_epochs <= WARMUP_EPOCHS:
        return False
    return torch.cuda.current_stream(device) != torch.cuda.default_stream(device)


def run_epochs(epoch, num_epochs, device):
    """Run ``epoch(first)`` ``num_epochs`` times (``first`` is True for epoch
    0 only); returns the 1-D tensor of the 0-dim losses the epochs returned
    (dtype of the first loss; empty float32 tensor for zero epochs).

    On CUDA (non-default stream, more than WARMUP_EPOCHS epochs) the epochs
    after the warm-up are replays of one captured epoch; otherwise all run
    eagerly.
    """
    device = torch.device(device)
    if num_epochs <= 0:
        return torch.empty(0, device=device)
    capture = _can_capture(device, num_epochs)
    eager = WARMUP_EPOCHS if capture else num_epochs
    first = epoch(True)
    losses = torch.empty(num_epochs, dtype=first.dtype, device=first.device)
    losses[0].copy_(first)
    for index in range(1, eager):
        losses[index].copy_(epoch(False))
    if not capture:
        return losses
    stream = torch.cuda.current_stream(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        static_loss = epoch(False)
    for index in range(eager, num_epochs):
        graph.replay()
        losses[index].copy_(static_loss)
    return losses

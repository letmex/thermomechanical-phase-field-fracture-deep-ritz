"""Mechanics-network restart after a damage jump.

It deliberately has no Boolean
feature switch: ``load_jump_inc_threshold`` controls whether a jump is large
enough to restart, and a value above one disables the restart for the usual
``alpha in [0, 1]`` problem.  Network construction is performed inside
``torch.random.fork_rng`` so a restart cannot perturb the caller's random
number stream.
"""

from dataclasses import dataclass
import math

import torch

from ..nn.mlp import MechanicsNet, init_xavier


@dataclass(frozen=True)
class MechanicsJumpConfig:
    """Validated numerical controls for one load-step jump restart."""

    threshold: float
    epochs: int
    lr: float
    seed: int
    min_post_iterations: int


def mechanics_jump_config(config):
    """Build and validate the restart controls from ``SimulationConfig``.

    ``threshold`` may be greater than one to disable triggering.  A negative
    or non-finite threshold is rejected because damage increments are
    non-negative and the comparison would otherwise be ambiguous.
    """

    threshold = float(getattr(config, "load_jump_inc_threshold", 0.3))
    epochs = int(getattr(config, "mechanics_jump_reinit_epochs", 30000))
    lr = float(getattr(config, "mechanics_jump_reinit_lr", 1.0e-5))
    seed_value = getattr(config, "mechanics_jump_reinit_seed", None)
    seed = int(getattr(config, "mechanics_network_seed", 13) if seed_value is None else seed_value)
    drift_window = int(getattr(config, "fixed_load_am_drift_window", 5))
    if not (math.isfinite(threshold) and threshold >= 0.0):
        raise ValueError("load_jump_inc_threshold must be a finite float >= 0")
    if epochs < 1:
        raise ValueError("mechanics_jump_reinit_epochs must be >= 1")
    if not (math.isfinite(lr) and lr > 0.0):
        raise ValueError("mechanics_jump_reinit_lr must be a finite float > 0")
    if drift_window < 0:
        raise ValueError("fixed_load_am_drift_window must be >= 0")
    return MechanicsJumpConfig(
        threshold=threshold,
        epochs=epochs,
        lr=lr,
        seed=seed,
        min_post_iterations=max(3, drift_window + 2),
    )


def should_restart(iteration, max_iterations, inc_max, already_restarted, controls):
    """Return whether a converged AM iterate must trigger the restart.

    The strict remaining-iteration test mirrors the production loop: after
    the restart at least ``min_post_iterations`` later loop slots must remain.
    """

    if already_restarted:
        return False
    if not (float(inc_max) > controls.threshold):
        return False
    return int(iteration) + controls.min_post_iterations < int(max_iterations)


def reinitialize_mechanics_network(net, seed):
    """Replace a mechanics MLP in place with a seeded Xavier initialization.

    ``tmcore`` mechanics networks have exactly two output rows, so the whole
    state is replaced.  The model's current dtype/device is retained by
    loading the freshly constructed state dictionary into the existing model.
    """

    required = ("input_dimension", "output_dimension", "n_hidden_layers", "neurons", "init_coeff")
    if any(not hasattr(net, name) for name in required):
        raise TypeError("net is not a tmcore MechanicsNet-compatible module")
    if int(net.output_dimension) != 2:
        raise ValueError("mechanics restart expects a two-output MechanicsNet")
    cuda_devices = sorted(
        {
            p.device.index
            for p in net.parameters()
            if p.is_cuda and p.device.index is not None
        }
    )
    try:
        reference_parameter = next(net.parameters())
        target_device = reference_parameter.device
        target_dtype = reference_parameter.dtype
    except StopIteration as exc:
        raise TypeError("mechanics network has no parameters") from exc
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(int(seed))
        fresh = MechanicsNet(
            int(net.input_dimension),
            int(net.output_dimension),
            int(net.n_hidden_layers),
            int(net.neurons),
            init_coeff=float(net.init_coeff),
        )
        # Match build_models exactly: initialize on CPU in the construction
        # dtype before moving to the live model's device and dtype.  Moving
        # first would draw from CUDA's RNG and change the seeded weights.
        init_xavier(fresh)
        fresh = fresh.to(device=target_device, dtype=target_dtype)
    net.load_state_dict(fresh.state_dict(), strict=True)
    return net


def retrain_mechanics_after_jump(
    net,
    inp,
    T_conn,
    area_T,
    data,
    alpha_trial_p2,
    alpha_old_quadratic,
    temperature,
    matprop,
    config,
    step_state,
    controls,
):
    """Restart and retrain the mechanics block at the trial phase field.

    The existing fixed-budget mechanics block is reused so its objective,
    RPROP step-size cap, and floating-point operation order stay identical to
    ordinary AM iterations.  No early stopping is introduced.
    """

    reinitialize_mechanics_network(net, controls.seed)
    from .mechanics_block import run_mechanics_block

    return run_mechanics_block(
        net,
        inp,
        T_conn,
        area_T,
        data,
        alpha_trial_p2,
        alpha_old_quadratic,
        temperature,
        matprop,
        config,
        step_state,
        controls.epochs,
        lr_override=controls.lr,
    )

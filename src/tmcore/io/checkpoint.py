"""Checkpoint save / load / resume-consistency check (own format).

A checkpoint stores the physical configuration summary, the step index, the
three network parameter sets and the committed state (alpha_old P2, HI, HII,
previous temperature).  Solver numerics (epochs, learning rates, AM
tolerances) are NOT part of the consistency check: they may differ on resume
and are recorded in the run log instead.
"""

import torch

def save_step_checkpoint(run_dir, step_index, time_s, cfg, mech_net, phase_net,
                         temp_field, history, step_state):
    """Write checkpoints/step_XXXX.pt for the committed state after step."""
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint_format": "tmcore_step_v1",
        "step_index": int(step_index),
        "next_step_index": int(step_index) + 1,
        "time_s": float(time_s),
        "physical_config": cfg.physical_summary(),
        "mech_net": {k: v.detach().cpu().clone() for k, v in mech_net.state_dict().items()},
        "phase_net": {k: v.detach().cpu().clone() for k, v in phase_net.state_dict().items()},
        "thermal_net": {
            k: v.detach().cpu().clone() for k, v in temp_field.net.state_dict().items()
        },
        "alpha_old": history.alpha_old.detach().cpu().clone(),
        "alpha_old_quadratic": history.alpha_old_quadratic.detach().cpu().clone(),
        "HI_old": history.HI.detach().cpu().clone(),
        "HII_old": history.HII.detach().cpu().clone(),
        "He": history.He.detach().cpu().clone(),
        "previous_temperature_K": step_state.previous_temperature_K.detach().cpu().clone(),
        # Largest interior temperature change of this step: it seeds the
        # next step's temperature-correction scale (TemperatureField).
        "thermal_last_increment_K": float(getattr(step_state, "thermal_last_increment_K", 0.0)),
    }
    # The load-path proposal belongs to the committed state: recovering only
    # a step index is insufficient when earlier steps used adaptive dt.
    if getattr(step_state, "load_next_keypoint_index", None) is not None:
        payload["load_path_state"] = {
            "version": 1,
            "time_s": float(step_state.load_time_s),
            "next_keypoint_index": int(step_state.load_next_keypoint_index),
            "next_dt_s": float(step_state.load_next_dt_s),
            "next_dt_reason": int(step_state.load_next_dt_reason),
            "schedule_sha256": step_state.load_schedule_sha256,
        }
    torch.save(payload, checkpoint_dir / ("step_%04d.pt" % step_index))


def load_step_checkpoint(path, cfg, device):
    """Load a checkpoint and verify the physical configuration (2.6).

    Returns (payload, history_kwargs); raises on any physical mismatch.
    """
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("checkpoint_format") != "tmcore_step_v1":
        raise ValueError("unsupported checkpoint format: %r" % payload.get("checkpoint_format"))
    stored = payload.get("physical_config") or {}
    current = cfg.physical_summary()
    # Boundary identity is mandatory after the generic-boundary migration.
    # Old entity-number checkpoints require explicit conversion beforehand;
    # newly introduced physical keys may be absent in older hashed payloads.
    if "boundary_file_sha256" not in stored:
        raise ValueError("checkpoint lacks boundary_file_sha256; convert it before resume")
    mismatches = {
        key: (stored.get(key), current[key])
        for key in current
        if key in stored and stored.get(key) != current[key]
    }
    if mismatches:
        raise ValueError(
            "checkpoint physical configuration mismatch: %s" % mismatches
        )
    return payload

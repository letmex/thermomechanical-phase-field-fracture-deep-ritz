"""Checkpoint save/load/restore roundtrip without running a load step.

Covers io/checkpoint.py directly: a synthetic committed state is saved,
loaded back (with the physical-consistency check), and rebuilt; every tensor
must be bitwise identical.  Mismatched configurations must be rejected.
"""

from pathlib import Path

import pytest
import torch

from tmcore.config import SimulationConfig
from tmcore.io.checkpoint import load_step_checkpoint, save_step_checkpoint
from tmcore.mesh.gmsh_io import load_mesh_tensors
from tmcore.physics.history import HistoryState
from tmcore.solver.simulation import _restore_history, build_models

CFG = SimulationConfig(
    mesh_file=Path(__file__).resolve().parents[2] / "data" / "mesh" / "porous_plate.msh",
    schedule_file=Path(__file__).resolve().parents[2] / "data" / "schedules" / (
        "top_cooling_200Kps_to_1p40s.csv"
    ),
    boundary_file=Path(__file__).resolve().parents[2] / "data" / "boundaries" / "porous_cooling.toml",
)


def _synthetic_state(device):
    inp, _T, area = load_mesh_tensors(str(CFG.mesh_file), device)
    mech, phase, temp = build_models(CFG, device)
    # Distinct values so a copy bug cannot pass unnoticed.
    for p in mech.parameters():
        p.detach().add_(0.123)
    for p in phase.parameters():
        p.detach().add_(-0.321)
    history = HistoryState(
        HI=area.clone().fill_(0.01),
        HII=area.clone().fill_(0.02),
        He=area.clone().fill_(0.03),
        alpha_old=inp.new_zeros(inp.shape[0]).fill_(0.05),
        alpha_old_quadratic=torch.zeros(108584, device=device).fill_(0.06),
    )
    return mech, phase, temp, history, inp.new_ones(inp.shape[0]) * 700.0


def test_checkpoint_save_load_restore_bitwise(tmp_path):
    device = torch.device("cpu")
    mech, phase, temp, history, prev_T = _synthetic_state(device)
    save_step_checkpoint(tmp_path, 3, 0.04, CFG, mech, phase, temp, history,
                         type("S", (), {"previous_temperature_K": prev_T})())
    payload = load_step_checkpoint(tmp_path / "checkpoints" / "step_0003.pt", CFG, device)
    assert payload["step_index"] == 3 and payload["next_step_index"] == 4
    restored_history, restored_prev = _restore_history(
        payload, torch.zeros(53233), torch.zeros(27672, 2),
        type("D", (), {"coordinates": torch.zeros(108584, 2)})(), device,
    )
    for key in ("HI", "HII", "He", "alpha_old", "alpha_old_quadratic"):
        assert torch.equal(getattr(restored_history, key), getattr(history, key))
    assert torch.equal(restored_prev, prev_T)
    mech2, phase2, temp2 = build_models(CFG, device)
    mech2.load_state_dict({k: v.to(device) for k, v in payload["mech_net"].items()})
    phase2.load_state_dict({k: v.to(device) for k, v in payload["phase_net"].items()})
    temp2.net.load_state_dict({k: v.to(device) for k, v in payload["thermal_net"].items()})
    for a, b in ((mech, mech2), (phase, phase2), (temp.net, temp2.net)):
        for (ka, va), (kb, vb) in zip(a.state_dict().items(), b.state_dict().items()):
            assert ka == kb and torch.equal(va, vb)


def test_checkpoint_rejects_config_mismatch(tmp_path):
    device = torch.device("cpu")
    mech, phase, temp, history, prev_T = _synthetic_state(device)
    save_step_checkpoint(tmp_path, 0, 0.01, CFG, mech, phase, temp, history,
                         type("S", (), {"previous_temperature_K": prev_T})())
    bad = SimulationConfig(
        mesh_file=CFG.mesh_file, schedule_file=CFG.schedule_file,
        boundary_file=CFG.boundary_file, mat_E=999.0,
    )
    with pytest.raises(ValueError, match="physical configuration mismatch"):
        load_step_checkpoint(tmp_path / "checkpoints" / "step_0000.pt", bad, device)
    wrong = tmp_path / "wrong.pt"
    torch.save({"checkpoint_format": "other_v9"}, wrong)
    with pytest.raises(ValueError, match="unsupported checkpoint format"):
        load_step_checkpoint(wrong, CFG, device)

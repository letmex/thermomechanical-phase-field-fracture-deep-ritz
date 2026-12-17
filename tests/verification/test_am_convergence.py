"""One-step AM convergence with the defined first-iteration delta contract.

The first AM iteration has no preceding *trial* phase field.  Its
``delta_max`` and ``delta_avg`` are therefore intentionally ``NaN`` and its
``converged`` flag is 0 by definition.  Starting with the second row, both
delta columns must be finite and non-negative.  The final row must be
converged and the complete one-step log must contain at most 15 rows.

This regression catches the historical ``tracker.remember`` defect: before the
fix, every iteration retained an undefined delta and no formal step could
converge.  The test is marked slow because each AM iteration evaluates the
full P2 energy and is part of the pre-commit checklist in the README.
"""

from pathlib import Path

import csv
import math

import pytest
import torch

from verification._bootstrap import tmcore  # noqa: F401
from tmcore.config import load_config
from tmcore.solver.simulation import run_simulation

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "testing_sen_tension.toml"


@pytest.mark.slow
def test_am_converges_within_one_step(tmp_path):
    cfg = load_config(CONFIG)
    run_simulation(cfg, tmp_path, torch.device("cpu"), max_steps=1)
    with open(tmp_path / "am_iterations.csv", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert rows, "no AM iterations logged"
    # The first row is the explicitly defined no-previous-trial state.
    first = rows[0]
    assert first["delta_max"].lower() == "nan", first
    assert first["delta_avg"].lower() == "nan", first
    assert int(first["converged"]) == 0, first

    # Every subsequent delta compares the current trial with the preceding
    # trial, so it must be a finite non-negative number.
    for row in rows[1:]:
        delta_max = float(row["delta_max"])
        delta_avg = float(row["delta_avg"])
        assert math.isfinite(delta_max) and delta_max >= 0.0, row
        assert math.isfinite(delta_avg) and delta_avg >= 0.0, row

    assert int(rows[-1]["converged"]) == 1
    assert len(rows) <= 15

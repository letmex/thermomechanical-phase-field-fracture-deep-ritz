"""Trend gate of the AM acceptance (tmcore.solver.convergence, fixed_load_am_trend_gate).

The Mann-Kendall statistics, the stall handling, the gated noise clause, the
record written to trend_gate.csv, and the configuration checks.
"""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tmcore.config import SimulationConfig, check_convergence_settings
from tmcore.solver import convergence


def _cfg(**overrides):
    """The AM keys of the production configs (the trend gate on)."""
    values = dict(fixed_load_am_rel_increment_tol=1e-6, fixed_load_am_abs_tol_max=0.002580195665359497,
                  fixed_load_am_abs_tol_avg=5.893067617432706e-06, fixed_load_am_convergence_mode="rate",
                  fixed_load_am_drift_window=5, fixed_load_am_drift_rel=1e-2,
                  fixed_load_am_drift_alpha_floor=0.01, l0=1.5e-4,
                  fixed_load_am_trend_gate=True, fixed_load_am_trend_window=8,
                  fixed_load_am_trend_alpha=0.01, fixed_load_am_trend_eps_l0sq=1e-4,
                  fixed_load_am_stall_cap=30)
    values.update(overrides)
    return SimpleNamespace(**values)


def _feed(tracker, fields, old):
    """Evaluate trial fields as am_step does (evaluate, then remember); returns
    the results and the trend records."""
    conn = torch.tensor([[0, 1, 2]])
    area = torch.tensor([0.5], dtype=torch.float64)
    results, records = [], []
    for field in fields:
        results.append(tracker.evaluate(field, old, conn, area, 3))
        records.append(tracker.trend_record)
        tracker.remember(field)
    return results, records


def test_kendall_null_and_mann_kendall():
    for n in (2, 5, 8):
        null = convergence.kendall_null(n)
        assert abs(sum(null.values()) - 1.0) < 1e-12
        assert all(abs(null[s] - null[-s]) < 1e-15 for s in null)        # symmetric
    # n = 8: the two monotone orders have probability 2 / 8!.
    s, p, sen = convergence.mann_kendall([float(k) for k in range(8)])
    assert s == 28 and abs(p - 2.0 / 40320) < 1e-15 and sen == 1.0
    # An L-panel window of step 33 (one reversal at an accelerator mode
    # switch): S = 22, p = 2 * 111 / 8! = 0.0055, below the 1 % level.
    s, p, _sen = convergence.mann_kendall([1.76, 2.10, 2.48, 3.18, 1.97, 4.48, 4.89, 5.67])
    assert s == 22 and abs(p - 222.0 / 40320) < 1e-12
    # Critical value of the gate at n = 8, alpha = 0.01: S >= 21.
    null = convergence.kendall_null(8)
    assert sum(q for v, q in null.items() if abs(v) >= 21) <= 0.01 < sum(q for v, q in null.items() if abs(v) >= 20)


def test_creep_detected_needs_same_sign_changes_above_the_floor():
    up = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert convergence.creep_detected(up, 5, 0.0)
    assert convergence.creep_detected(up[::-1], 5, 0.0)
    assert not convergence.creep_detected(up, 5, 10.0)                       # below the floor
    assert not convergence.creep_detected([0.0, 1.0, 0.5, 2.0, 3.0, 4.0], 5, 0.0)   # one reversal
    assert convergence.creep_detected([0.0, 1.0], 5, 0.0)
    assert not convergence.creep_detected([0.0], 5, 0.0)
    assert not convergence.creep_detected([0.3, 0.3], 5, 0.0)


def test_gate_off_keeps_the_base_decision():
    """A creep far below the absolute tolerances is accepted by the base decision."""
    old = torch.full((6,), 0.5, dtype=torch.float64)
    creep = [old + 1e-3 + 1e-7 * k for k in range(15)]
    off = convergence.AMConvergenceTracker(_cfg(fixed_load_am_trend_gate=False))
    results, records = _feed(off, creep, old)
    assert any(r["converged"] for r in results)
    assert all(rec is None for rec in records)
    # And the base path is literally the old evaluate: same results field by field
    # (compared through repr, so that NaN entries compare equal).
    base = convergence.AMConvergenceTracker(_cfg(fixed_load_am_trend_gate=False))
    conn, area = torch.tensor([[0, 1, 2]]), torch.tensor([0.5], dtype=torch.float64)
    for field, expected in zip(creep, results):
        got = base._evaluate_base(field, old, conn, area, 3)
        base.remember(field)
        assert {k: repr(v) for k, v in got.items()} == {k: repr(v) for k, v in expected.items()}


def test_gate_holds_a_creep_with_one_reversal():
    """Creep of 1e-7 per alternation with one reversed change: every change is
    below the absolute tolerances and the drift bound, but the trend is significant."""
    old = torch.full((6,), 0.5, dtype=torch.float64)
    offsets = [0, 1, 2, 3, 4, 5, 6, 5.5, 7, 8, 9, 10, 11]
    fields = [old + 1e-3 + 1e-7 * k for k in offsets]
    tracker = convergence.AMConvergenceTracker(_cfg())
    results, records = _feed(tracker, fields, old)
    assert not any(r["converged"] for r in results)
    assert all(r["trend"] for r in results[2:])
    # Record of a moving alternation: (stalled, stall_run, n, S, p, size, trend, rate, noise, drift_ok, by)
    last = records[-1]
    assert len(last) == 11 and last[0] == 0 and last[2] == 8 and last[6] == 1 and last[10] == ""


def test_gate_accepts_noise_and_caps_a_stall_run():
    old = torch.full((6,), 0.5, dtype=torch.float64)
    # Noise around a fixed point (alternating changes): accepted by the noise clause.
    noise = [old + 1e-3 + 1e-7 * (-1) ** k for k in range(10)]
    tracker = convergence.AMConvergenceTracker(_cfg())
    results, records = _feed(tracker, noise, old)
    assert results[-1]["converged"] and not results[-1]["trend"]
    assert records[-1][10] == "noise"
    # A creep that stalls for good: held until the stall run reaches the cap.
    creep = [old + 1e-3 + 1e-7 * k for k in range(8)]
    stalls = [creep[-1].clone() for _ in range(6)]
    tracker = convergence.AMConvergenceTracker(_cfg(fixed_load_am_stall_cap=4))
    results, records = _feed(tracker, creep + stalls, old)
    assert not any(r["converged"] for r in results[:8 + 3])
    assert all(r["stalled"] for r in results[8:])
    assert results[8 + 3]["converged"] and records[8 + 3][:2] == (1, 4) and records[8 + 3][10] == "cap"
    # Stalls after a passing moving alternation inherit the acceptance.
    tracker = convergence.AMConvergenceTracker(_cfg())
    results, records = _feed(tracker, noise + [noise[-1].clone()], old)
    assert results[-1]["stalled"] and results[-1]["converged"] and records[-1][10] == "inherit"


def test_stalls_do_not_enter_the_sequences():
    old = torch.full((6,), 0.5, dtype=torch.float64)
    fields = [old + 1e-3 + 1e-7 * k for k in range(4)]
    tracker = convergence.AMConvergenceTracker(_cfg())
    _feed(tracker, fields, old)
    before = (list(tracker.delta_max_seq), list(tracker.inc_max_seq), list(tracker.inc_proc_seq))
    _feed(tracker, [fields[-1].clone(), fields[-1].clone()], old)
    assert (tracker.delta_max_seq, tracker.inc_max_seq, tracker.inc_proc_seq) == before
    # A mechanics restart clears the sequences; a stall right after it inherits nothing.
    tracker.restart_after_mechanics_jump()
    results, _records = _feed(tracker, [fields[-1].clone()], old)
    assert results[0]["stalled"] and not results[0]["converged"]


def test_configuration_checks():
    base = SimulationConfig(mesh_file=Path("m.msh"), schedule_file=Path("s.csv"),
                            boundary_file=Path("b.toml"), fixed_load_am_drift_rel=0.01)
    check_convergence_settings(base)                                   # gate off: nothing to check
    on = replace(base, fixed_load_am_trend_gate=True)
    check_convergence_settings(on)
    for bad in (dict(fixed_load_am_convergence_mode="base"), dict(fixed_load_am_drift_window=0),
                dict(fixed_load_am_drift_rel=None), dict(fixed_load_am_trend_window=1),
                dict(fixed_load_am_trend_alpha=0.0), dict(fixed_load_am_trend_alpha=1.0),
                dict(fixed_load_am_trend_eps_l0sq=-1.0), dict(fixed_load_am_stall_cap=0)):
        with pytest.raises(ValueError):
            check_convergence_settings(replace(on, **bad))
    with pytest.raises(ValueError):
        check_convergence_settings(replace(base, fixed_load_am_trend_gate=1))   # not a bool


def test_trend_gate_rate_clause():
    """fixed_load_am_trend_gate_rate: a geometrically
    converging creep is accepted by the rate clause while the trend is still
    detected; with the gated rate clause that acceptance is vetoed, and the
    gated rule never accepts where the base rule does not."""
    old = torch.zeros(3, dtype=torch.float64)
    # creep converging geometrically, then noise around the limit (no trend)
    fields = [torch.tensor([0.5 + 0.4 * (1 - 0.6 ** k), 0.5, 0.5], dtype=torch.float64) for k in range(30)]
    fields += [torch.tensor([0.9 + 1e-9 * (-1) ** k * (k % 3), 0.5, 0.5], dtype=torch.float64) for k in range(20)]
    base = [r["converged"] for r in _feed(convergence.AMConvergenceTracker(_cfg()), fields, old)[0]]
    gated_res, rec = _feed(convergence.AMConvergenceTracker(_cfg(fixed_load_am_trend_gate_rate=True)), fields, old)
    gated = [r["converged"] for r in gated_res]
    assert not any(g and not b for g, b in zip(gated, base))
    vetoed = [i for i, (g, b) in enumerate(zip(gated, base)) if b and not g]
    assert vetoed and all(rec[i][6] == 1 for i in vetoed)
    assert any(gated)


def test_stall_no_inherit():
    """fixed_load_am_stall_no_inherit: a stalled alternation after an
    accepting moving one inherits the acceptance by default; with the flag it does not,
    and only the stall cap accepts."""
    old = torch.zeros(3, dtype=torch.float64)
    fields = [torch.tensor([0.5 + 0.4 * (1 - 0.6 ** k), 0.5, 0.5], dtype=torch.float64) for k in range(30)]
    fields += [torch.tensor([0.9 + 1e-9 * (-1) ** k * (k % 3), 0.5, 0.5], dtype=torch.float64) for k in range(20)]
    stall = [fields[-1].clone() for _ in range(6)]
    base, _ = _feed(convergence.AMConvergenceTracker(_cfg(fixed_load_am_stall_cap=4)), fields + stall, old)
    new, rec = _feed(convergence.AMConvergenceTracker(_cfg(fixed_load_am_stall_cap=4,
                                                          fixed_load_am_stall_no_inherit=True)), fields + stall, old)
    n = len(fields)
    assert base[n - 1]["converged"] and new[n - 1]["converged"]            # last moving one accepts
    assert all(r["converged"] for r in base[n:])                          # default: stalls inherit
    assert [r["converged"] for r in new[n:n + 3]] == [False] * 3            # flag: no inheritance
    assert new[n + 3]["converged"] and rec[n + 3][-1] == "cap"             # cap after 4 stalls
    # moving alternations decide exactly as before
    assert [r["converged"] for r in base[:n]] == [r["converged"] for r in new[:n]]

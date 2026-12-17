"""AM convergence criteria: rate decision, drift window, process-zone drift,
and the optional trend gate.

Components: the rate decision with the absolute-tolerance ("noise") clause,
the window drift of inc_max and the process-zone relative drift.

The numeric tolerances (iteration cap, absolute tolerances, process-zone
tolerance and alpha floor, rate mode on/off) are configuration values.  The first AM iteration has no predecessor: its deltas are
NaN and it can never converge (production behaviour).

Trend gate (``fixed_load_am_trend_gate``).  Two weaknesses of
the base decision in the network solver were measured: (A) in the slow
passage before a crack jump the changes between alternations are small, so
the absolute-tolerance ("noise") clause accepts while the process zone is
still growing steadily (notched specimen in shear: the jump came one load step late); (B) the
phase block sometimes returns its start parameters exactly ("stall"), and a
zero change carries no information about convergence.  With the gate on:
  - a stalled alternation (effective trial damage bit-identical to the
    previous one) enters no sequence; it inherits the decision of the last
    moving alternation, and ``fixed_load_am_stall_cap`` stalls in a row
    accept anyway ("cap": convergence undecided, logged);
  - on a moving alternation the noise clause may accept only when the
    process-zone increment of the last ``fixed_load_am_trend_window`` moving
    alternations shows no trend (trend_detected: a monotone run, or a
    Mann-Kendall trend at the two-sided level ``fixed_load_am_trend_alpha``,
    each larger than ``fixed_load_am_trend_eps_l0sq`` * l0^2 in size); the
    rate clause accepts as before;
  - the drift tests (i) and (ii) compare with the moving entry ``window``
    back, or with the first moving entry of the step while fewer exist.
The decision path of each evaluation is kept in ``trend_record`` and written
to <run-dir>/trend_gate.csv by the simulation loop.  The initial
RPROP step of the phase block (1e-8) is the configuration value
separate_phase_lr.
"""

import math

import torch


def vertex_elem_means(vertex_vec, conn):
    """Per-element mean of a vertex field over each triangle's 3 vertices."""
    return vertex_vec[conn].mean(dim=1)


def elem_wmean(values_elem, area_T):
    """Area-weighted mean of a per-element scalar field."""
    return (values_elem * area_T).sum() / area_T.sum()


# Exact null distributions of the Mann-Kendall statistic, cached per n.
_KENDALL_NULL = {}


def kendall_null(n):
    """Exact null distribution {S: probability} of the Mann-Kendall statistic
    S = sum_{i<j} sign(x_j - x_i) for n exchangeable distinct values.

    S = C(n, 2) - 2 * (number of inversions), and the inversion counts of the
    n! orderings are the Mahonian numbers: the coefficients of
    prod_{k=1}^{n-1} (1 + q + ... + q^k)."""
    if n not in _KENDALL_NULL:
        counts = [1]
        for k in range(1, n):
            grown = [0] * (len(counts) + k)
            for i, c in enumerate(counts):
                for j in range(k + 1):
                    grown[i + j] += c
            counts = grown
        total, pairs = math.factorial(n), n * (n - 1) // 2
        _KENDALL_NULL[n] = {pairs - 2 * inv: c / total for inv, c in enumerate(counts)}
    return _KENDALL_NULL[n]


def mann_kendall(values):
    """(S, two-sided p, Sen slope) of a short sequence (oldest first).

    p is the exact probability, for exchangeable values (noise around a
    fixed point), of |S| at least as large as observed; ties count zero in S.
    The Sen slope is the median of the pairwise slopes (x_j - x_i) / (j - i)."""
    n = len(values)
    if n < 2:
        return 0, 1.0, 0.0
    s, slopes = 0, []
    for i in range(n - 1):
        for j in range(i + 1, n):
            d = values[j] - values[i]
            s += (d > 0) - (d < 0)
            slopes.append(d / (j - i))
    p = sum(prob for value, prob in kendall_null(n).items() if abs(value) >= abs(s))
    slopes.sort()
    mid = len(slopes) // 2
    sen = slopes[mid] if len(slopes) % 2 else 0.5 * (slopes[mid - 1] + slopes[mid])
    return s, min(1.0, p), sen


def creep_detected(proc, creep_n, creep_eps):
    """Monotone creep of the process-zone increment over the last moving alternations.

    ``proc`` holds inc_proc of the moving alternations of the step (oldest
    first).  The last min(creep_n, len - 1) successive changes are examined:
    creep means they all have the same strict sign and their sum exceeds
    ``creep_eps`` (mm^2) in magnitude.  Under pure noise around a fixed point
    (independent values) n same-sign changes have probability 2 / (n + 1)!,
    so a monotone run is evidence of a systematic drift; the size floor
    ignores monotone tails too small to matter for the crack."""
    if creep_n <= 0 or len(proc) < 2:
        return False
    tail = proc[-1 - min(creep_n, len(proc) - 1):]
    changes = [b - a for a, b in zip(tail[:-1], tail[1:])]
    same_sign = all(c > 0.0 for c in changes) or all(c < 0.0 for c in changes)
    return bool(same_sign and abs(sum(changes)) > creep_eps)


def trend_detected(proc, trend_m, trend_alpha, eps):
    """Trend of the process-zone increment over the last trend_m moving values.

    Returns (trend, info) with info = {n, s, p, sen_size}.  A trend is either
    a monotone run of changes whose sum exceeds ``eps`` (mm^2) in size
    (creep_detected; it also covers the first alternations of a step, where
    no Mann-Kendall level is reachable), or a Mann-Kendall trend at the
    two-sided level ``trend_alpha`` whose Sen slope times (n - 1) exceeds
    ``eps``.  With n = 8, alpha = 0.01 the latter means at most 3 inversions
    among the 28 pairs, so a single reversed change no longer hides a creep,
    while noise is vetoed with probability below 1 %."""
    tail = list(proc[-int(trend_m):])
    n = len(tail)
    info = {"n": n, "s": 0, "p": 1.0, "sen_size": 0.0}
    if n < 2:
        return False, info
    if creep_detected(tail, n - 1, eps):
        s, p, sen = mann_kendall(tail)
        info.update(s=s, p=p, sen_size=abs(sen) * (n - 1))
        return True, info
    s, p, sen = mann_kendall(tail)
    size = abs(sen) * (n - 1)
    info.update(s=s, p=p, sen_size=size)
    return bool(p <= trend_alpha and size > eps), info


def rate_decision(delta_max_seq, delta_avg_seq, inc_max, inc_avg, r, tol_max, tol_avg):
    """Rate-based AM convergence decision (rate mode).

    delta_*_seq are the per-iteration deltas (the first NaN iteration is
    excluded by the caller).  Per norm n in {max, avg}:
      rho_i    = delta_i / delta_{i-1}          (i >= 2)
      rhohat_i = rho_2                          (i == 2)
                 max(rho_i, rho_{i-1})          (i >= 3)
      err_i    = delta_i * rhohat / (1-rhohat)  (rhohat < 1) else +inf
      thr_i    = max(r * inc_i, tol)
    converged_rate requires i >= 2 and err_i <= thr_i for both norms;
    converged_noise requires delta_i <= tol for both norms.
    """
    i = len(delta_max_seq)  # current iteration index (>= 1)
    out = {}
    converged_rate = (i >= 2)
    converged_noise = (
        (i >= 1)
        and delta_max_seq[-1] <= tol_max
        and delta_avg_seq[-1] <= tol_avg
    )
    for nm, dseq, inc, tol in (
        ("max", delta_max_seq, inc_max, tol_max),
        ("avg", delta_avg_seq, inc_avg, tol_avg),
    ):
        di = dseq[-1]
        if i >= 2:
            dprev = dseq[-2]
            rho_i = (di / dprev) if dprev > 0.0 else float("inf")
        else:
            rho_i = float("nan")
        if i == 2:
            rhohat_i = rho_i
        elif i >= 3:
            dprev2 = dseq[-3]
            rho_prev = (dseq[-2] / dprev2) if dprev2 > 0.0 else float("inf")
            rhohat_i = max(rho_i, rho_prev)
        else:
            rhohat_i = float("nan")
        if math.isnan(rhohat_i) or rhohat_i >= 1.0:
            err_i = float("inf")
        else:
            err_i = di * rhohat_i / (1.0 - rhohat_i)
        thr_i = max(r * inc, tol)
        out["rho_" + nm] = rho_i
        out["rhohat_" + nm] = rhohat_i
        out["err_est_" + nm] = err_i
        out["thr_" + nm] = thr_i
        if not (err_i <= thr_i):
            converged_rate = False
    out["converged_rate"] = bool(converged_rate)
    out["converged_noise"] = bool(converged_noise)
    out["converged"] = bool(converged_rate or converged_noise)
    return out


class AMConvergenceTracker:
    """Stateful convergence bookkeeping over one load step's AM iterations."""

    def __init__(self, config):
        self.config = config
        self.delta_max_seq = []
        self.delta_avg_seq = []
        self.inc_max_seq = []
        self.inc_proc_seq = []
        self._prev_eff_p2 = None
        # Trend gate state (module docstring): consecutive stalls, decision of
        # the last moving alternation, and the record of the last evaluation.
        self._stall_run = 0
        self._last_moving_ok = False
        self.trend_record = None

    def remember(self, eff_p2):
        """Store this iteration's effective trial alpha for the next delta."""
        self._prev_eff_p2 = eff_p2

    def restart_after_mechanics_jump(self):
        """Clear AM convergence memory after mechanics network reinitialization.

        Discard the old rate/drift windows, but retain the triggering trial
        alpha as the next delta's reference (``am_eff_p2_prev`` is kept for
        this comparison after the mechanics restart).
        """

        self.delta_max_seq.clear()
        self.delta_avg_seq.clear()
        self.inc_max_seq.clear()
        self.inc_proc_seq.clear()

    def thresholds(self, inc_max, inc_avg):
        r = float(self.config.fixed_load_am_rel_increment_tol)
        thr_max = max(r * inc_max, float(self.config.fixed_load_am_abs_tol_max))
        thr_avg = max(r * inc_avg, float(self.config.fixed_load_am_abs_tol_avg))
        return thr_max, thr_avg

    def evaluate(self, eff_p2, old_p2, conn, area_T, vertex_count):
        """Convergence decision for one AM iteration.

        eff_p2: effective trial alpha of this iteration (detached, (n_p2,));
        the previous iteration's value is kept by remember().  old_p2 is the
        committed P2 alpha.  With ``fixed_load_am_trend_gate`` the decision of
        the trend gate is returned (module docstring), otherwise the base
        decision.
        """
        if getattr(self.config, "fixed_load_am_trend_gate", False):
            return self._evaluate_trend_gate(eff_p2, old_p2, conn, area_T, vertex_count)
        return self._evaluate_base(eff_p2, old_p2, conn, area_T, vertex_count)

    def _evaluate_trend_gate(self, eff_p2, old_p2, conn, area_T, vertex_count):
        """Trend-gate decision (module docstring).

        The base evaluation runs unchanged for the logged quantities; a stalled
        alternation is taken back out of its sequences afterwards, and the
        decision is rebuilt from the moving alternations.  ``trend_record``
        receives (stalled, stall_run, n, mk_s, mk_p, sen_size_l0sq, trend,
        rate, noise, drift_ok, accepted_by) for trend_gate.csv.  The stall
        run is not reset by a mechanics restart (only the sequences are)."""
        cfg = self.config
        prev = self._prev_eff_p2
        stalled = prev is not None and bool(torch.equal(eff_p2, prev))
        if stalled:
            saved = (list(self.delta_max_seq), list(self.delta_avg_seq),
                     list(self.inc_max_seq), list(self.inc_proc_seq))
        result = self._evaluate_base(eff_p2, old_p2, conn, area_T, vertex_count)
        result["trend"] = False
        if stalled:
            # No information: restore the sequences, keep the last decision, and
            # accept anyway once the stall run reaches the cap.
            self.delta_max_seq[:], self.delta_avg_seq[:], self.inc_max_seq[:], self.inc_proc_seq[:] = saved
            if not self.delta_max_seq:          # right after a mechanics restart
                self._last_moving_ok = False
            self._stall_run += 1
            inherited = bool(self._last_moving_ok) and not getattr(cfg, "fixed_load_am_stall_no_inherit", False)
            capped = self._stall_run >= int(cfg.fixed_load_am_stall_cap)
            result["converged"] = bool(inherited or capped)
            result["stalled"] = True
            self.trend_record = (1, self._stall_run, "", "", "", "", "", "", "", "",
                                 "inherit" if inherited else ("cap" if capped else ""))
            return result
        self._stall_run = 0
        result["stalled"] = False
        if prev is None:
            # First alternation of the step: no change yet, never converged.
            self.trend_record = (0, 0, "", "", "", "", "", "", "", "", "")
            return result
        window = int(cfg.fixed_load_am_drift_window)
        incmax, incproc = self.inc_max_seq, self.inc_proc_seq
        if len(incmax) < 2:
            drift_ok = False                     # the drift needs two moving entries
        else:
            # Moving entry `window` back, or the first one of the step while fewer exist.
            ref = -1 - window if len(incmax) > window else 0
            drift_i = abs(incmax[-1] - incmax[ref]) <= result["thr_max"]
            diff = abs(incproc[-1] - incproc[ref])
            if incproc[-1] > 0.0:
                rel = diff / incproc[-1]
            else:
                rel = 0.0 if diff == 0.0 else float("inf")
            drift_ok = drift_i and rel <= float(cfg.fixed_load_am_drift_rel)
        l0sq = float(cfg.l0) ** 2
        trend, info = trend_detected(incproc, int(cfg.fixed_load_am_trend_window),
                                     float(cfg.fixed_load_am_trend_alpha),
                                     float(cfg.fixed_load_am_trend_eps_l0sq) * l0sq)
        rate_ok = bool(result["converged_rate"])
        if getattr(cfg, "fixed_load_am_trend_gate_rate", False):
            rate_ok = rate_ok and not trend      # gated rule (config docstring)
        noise_ok = bool(result["converged_noise"]) and not trend
        result["trend"] = trend
        result["converged"] = bool(drift_ok and (rate_ok or noise_ok))
        self._last_moving_ok = bool(result["converged"])
        accepted_by = ("rate" if rate_ok else "noise") if result["converged"] else ""
        self.trend_record = (0, 0, info["n"], info["s"], "%.3g" % info["p"],
                             "%.3g" % (info["sen_size"] / l0sq), int(trend),
                             int(bool(result["converged_rate"])), int(bool(result["converged_noise"])),
                             int(drift_ok), accepted_by)
        return result

    def _evaluate_base(self, eff_p2, old_p2, conn, area_T, vertex_count):
        """Base convergence decision (rate or base mode, drift tests)."""
        prev_eff_p2 = self._prev_eff_p2
        cfg = self.config
        eff_v = eff_p2[:vertex_count]
        old_v = old_p2[:vertex_count]
        inc_max = float(torch.max(eff_p2 - old_p2).detach().cpu())
        _inc_elem = vertex_elem_means(eff_v, conn) - vertex_elem_means(old_v, conn)
        inc_avg = float(elem_wmean(torch.clamp(_inc_elem, min=0.0), area_T).cpu())
        thr_max, thr_avg = self.thresholds(inc_max, inc_avg)

        result = {
            "inc_max": inc_max, "inc_avg": inc_avg,
            "thr_max": thr_max, "thr_avg": thr_avg,
            "delta_max": float("nan"), "delta_max_vertex": float("nan"),
            "delta_avg": float("nan"),
            "converged_base": False, "converged": False,
            "rho_max": float("nan"), "rho_avg": float("nan"),
            "rhohat_max": float("nan"), "rhohat_avg": float("nan"),
            "err_est_max": float("nan"), "err_est_avg": float("nan"),
            "converged_rate": False, "converged_noise": False,
            "drift_max": float("nan"), "inc_proc": float("nan"),
            "drift_proc_rel": float("nan"),
        }
        if prev_eff_p2 is not None:
            delta_p2 = torch.abs(eff_p2 - prev_eff_p2)
            delta_max = float(torch.max(delta_p2).detach().cpu())
            _delta_elem = torch.abs(
                vertex_elem_means(eff_v, conn)
                - vertex_elem_means(prev_eff_p2[:vertex_count], conn)
            )
            delta_avg = float(elem_wmean(_delta_elem, area_T).cpu())
            result["delta_max"] = delta_max
            result["delta_max_vertex"] = float(torch.max(delta_p2[:vertex_count]).detach().cpu())
            result["delta_avg"] = delta_avg
            result["converged_base"] = bool(delta_max <= thr_max and delta_avg <= thr_avg)
            converged = result["converged_base"]
            if cfg.fixed_load_am_convergence_mode == "rate":
                self.delta_max_seq.append(delta_max)
                self.delta_avg_seq.append(delta_avg)
                _rate = rate_decision(
                    self.delta_max_seq, self.delta_avg_seq,
                    inc_max, inc_avg, float(cfg.fixed_load_am_rel_increment_tol),
                    float(cfg.fixed_load_am_abs_tol_max),
                    float(cfg.fixed_load_am_abs_tol_avg),
                )
                for key in ("rho_max", "rho_avg", "rhohat_max", "rhohat_avg",
                            "err_est_max", "err_est_avg",
                            "converged_rate", "converged_noise"):
                    result[key] = _rate[key]
                converged = _rate["converged"]
            if cfg.fixed_load_am_drift_window > 0:
                self.inc_max_seq.append(inc_max)
                if len(self.inc_max_seq) > cfg.fixed_load_am_drift_window:
                    result["drift_max"] = abs(
                        self.inc_max_seq[-1]
                        - self.inc_max_seq[-1 - cfg.fixed_load_am_drift_window]
                    )
                else:
                    result["drift_max"] = float("inf")
                if converged and not (result["drift_max"] <= thr_max):
                    converged = False
            if cfg.fixed_load_am_drift_window > 0 and cfg.fixed_load_am_drift_rel is not None:
                _eff_el = vertex_elem_means(eff_v, conn)
                _inc_el = torch.clamp(
                    _eff_el - vertex_elem_means(old_v, conn), min=0.0
                )
                _proc = (_eff_el >= cfg.fixed_load_am_drift_alpha_floor).to(_inc_el.dtype)
                inc_proc = float(torch.sum(area_T * _inc_el * _proc).detach().cpu())
                result["inc_proc"] = inc_proc
                self.inc_proc_seq.append(inc_proc)
                if len(self.inc_proc_seq) > cfg.fixed_load_am_drift_window:
                    _ref = self.inc_proc_seq[-1 - cfg.fixed_load_am_drift_window]
                    _diff = abs(inc_proc - _ref)
                    if inc_proc > 0.0:
                        result["drift_proc_rel"] = _diff / inc_proc
                    else:
                        result["drift_proc_rel"] = 0.0 if _diff == 0.0 else float("inf")
                else:
                    result["drift_proc_rel"] = float("inf")
                if converged and not (result["drift_proc_rel"] <= cfg.fixed_load_am_drift_rel):
                    converged = False
            result["converged"] = converged
        return result

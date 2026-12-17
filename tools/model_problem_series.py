"""Model problem: alternating minimization of an AT2 damage segment in series
with an elastic spring (snap-back under displacement control).

    python tools/model_problem_series.py [--betas 5,10,20,50] [--out <json>]

The problem has one degree of freedom for the damage and one for the strain,
so every quantity of the alternation can be computed exactly.  It is used in
the paper to show, without networks and without discretization, the
mechanisms behind the convergence criterion:

  S1  At the fold of the equilibrium path (the critical load of an unstable
      jump) the contraction factor rho of the alternation tends to 1
      (critical slowing down, 1 - rho ~ (U_c - U)^(1/2)).  Beyond the fold the
      alternation crosses a bottleneck, whose number of iterations grows like
      (U - U_c)^(-1/2), before the damage jumps to the broken branch.
  S2  In the bottleneck the total energy (the loss of a deep Ritz method)
      decreases per alternation only by O(delta^2), where delta is the change
      of the damage, relative to an energy that grows with the compliance of
      the structure.  The elastic energy alone changes by O(delta), diluted
      by the same factor.  Stopping rules on these energies therefore stop
      inside the bottleneck for much larger overshoots than a rule on delta.

Normalization.  Segment of length l with Young's modulus E and homogeneous
damage alpha, spring of stiffness k, prescribed total displacement U:

    Pi = k/2 (U - l eps)^2 + l [ g(alpha) E eps^2 / 2 + Gc/(2 l0) alpha^2 ],

AT2 (c_w = 2, w = alpha^2, no gradient term for a homogeneous segment),
g = (1 - alpha)^2 without residual stiffness.  With eps0 = sqrt(Gc/(E l0)),
e = eps/eps0, U^ = U/(l eps0), beta = E/(k l) (spring compliance over the
intact segment compliance) and energies in units of l Gc/l0:

    Pi^(e, alpha) = (U^ - e)^2/(2 beta) + g(alpha) e^2/2 + alpha^2/2.

Alternation (same order as the paper: displacement first, then damage):
    e_k     = U^ / (1 + beta g(alpha_{k-1}))            (minimizer in e)
    alpha_k = max(alpha_old, e_k^2 / (1 + e_k^2))        (minimizer in alpha)
Equilibrium path: alpha = e^2/(1+e^2), U^ = e + beta e/(1+e^2)^2.  A fold
exists for beta > 4; its first point e_f solves (3 e^2 - 1) beta = (1+e^2)^3.
The contraction factor at an equilibrium is
    rho(e) = 4 e^2 beta / ((1 + e^2) ((1 + e^2)^2 + beta)),  rho(e_f) = 1.
"""

import argparse
import json
import math
from pathlib import Path

from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "out" / "model_problem" / "series.json"
# Tolerance that defines the converged reference state of a load step.
TOL_EXACT = 1.0e-13
# Iteration cap (the bottleneck of the smallest overshoot needs ~1e5).
MAX_IT = 2_000_000


# ---------------------------------------------------------------- the model
def g(alpha):
    """AT2 degradation without residual stiffness."""
    return (1.0 - alpha) ** 2


def energies(U, beta, e, alpha):
    """Total, elastic and fracture energy of the normalized problem."""
    elastic = (U - e) ** 2 / (2.0 * beta) + 0.5 * g(alpha) * e * e
    fracture = 0.5 * alpha * alpha
    return elastic + fracture, elastic, fracture


def u_step(U, beta, alpha):
    """Minimizer of Pi^ in e for fixed alpha (equilibrium of the series)."""
    return U / (1.0 + beta * g(alpha))


def alpha_step(e, alpha_old):
    """Minimizer of Pi^ in alpha for fixed e, with irreversibility."""
    return max(alpha_old, e * e / (1.0 + e * e))


def path_U(e, beta):
    """Prescribed displacement of the equilibrium with strain e."""
    return e + beta * e / (1.0 + e * e) ** 2


def rho(e, beta):
    """Contraction factor of the alternation at the equilibrium with strain e."""
    s = 1.0 + e * e
    return 4.0 * e * e * beta / (s * (s * s + beta))


def fold(beta):
    """First fold of the equilibrium path: (e_f, U^_c, alpha_c)."""
    if beta <= 4.0:
        raise ValueError("no fold for beta <= 4 (no snap-back)")
    e_f = brentq(lambda e: (3.0 * e * e - 1.0) * beta - (1.0 + e * e) ** 3,
                 1.0 / math.sqrt(3.0), 1.0, xtol=1e-15, rtol=1e-15)
    return e_f, path_U(e_f, beta), e_f * e_f / (1.0 + e_f * e_f)


def stable_equilibrium(U, beta, e_f):
    """Strain of the equilibrium on the first (stable) branch, U^ < U^_c."""
    return brentq(lambda e: path_U(e, beta) - U, 0.0, e_f, xtol=1e-15, rtol=1e-15)


def alternate(U, beta, alpha_old):
    """Alternating minimization of one load step to TOL_EXACT.

    Returns one record per alternation k >= 1: damage alpha_k, its change
    delta_k, the total energy after the iteration, the elastic energy after
    the displacement step (the mechanics loss of the paper's solver) and
    after the damage step.
    """
    alpha, records = alpha_old, []
    for k in range(1, MAX_IT + 1):
        e = u_step(U, beta, alpha)
        elastic_after_u = energies(U, beta, e, alpha)[1]
        alpha_new = alpha_step(e, alpha_old)
        total, elastic, _ = energies(U, beta, e, alpha_new)
        records.append({"k": k, "alpha": alpha_new, "delta": abs(alpha_new - alpha),
                        "total": total, "elastic_after_u": elastic_after_u,
                        "elastic": elastic})
        alpha = alpha_new
        if records[-1]["delta"] < TOL_EXACT:
            return records
    raise RuntimeError("alternation did not converge within MAX_IT")


# ------------------------------------------------------------ stopping rules
def stop_energy(records, key, tol, window=3):
    """First iteration at which the relative change of records[key] between
    consecutive alternations stayed below tol for `window` alternations."""
    run = 0
    for i in range(1, len(records)):
        previous, current = records[i - 1][key], records[i][key]
        run = run + 1 if abs(current - previous) / abs(current) < tol else 0
        if run >= window:
            return i
    return len(records) - 1


def stop_fixed_point(records, tol, drift_window=5):
    """The paper's criterion on the damage (single dof): the change, or the
    distance to the fixed point estimated from the contraction rate, below
    tol, and no drift of the damage over the last `drift_window` iterations
    by more than tol (the damaged-area test has no 1D analogue)."""
    for i in range(1, len(records)):
        delta, previous = records[i]["delta"], records[i - 1]["delta"]
        rate = delta / previous if previous > 0.0 else 0.0
        distance = delta * rate / (1.0 - rate) if rate < 1.0 else math.inf
        small = delta < tol or distance < tol
        if i >= drift_window:
            drift = abs(records[i]["alpha"] - records[i - drift_window]["alpha"])
        else:
            drift = math.inf
        if small and drift < tol:
            return i
    return len(records) - 1


# ---------------------------------------------------------------- the studies
def pre_fold(beta, e_f, U_c, distances):
    """Contraction factor on the stable branch at U^ = U^_c (1 - d)."""
    rows = []
    for d in distances:
        e = stable_equilibrium(U_c * (1.0 - d), beta, e_f)
        r = rho(e, beta)
        rows.append({"distance": d, "rho": r, "one_minus_rho": 1.0 - r,
                     "iterations_per_decade": math.log(10.0) / -math.log(r)})
    return rows


def rule_set(tolerances):
    """Stopping rules compared in the paper: plateaus of the total energy (the
    deep Ritz loss) and of the elastic energy after the displacement step (the
    mechanics loss of an alternating solver), each for three consecutive
    alternations; the fixed-point criterion on the damage; fixed budgets of
    alternations (1 = the one-pass staggered scheme); the converged step."""
    rules = []
    for t in tolerances["energy"]:
        rules.append(("total_energy_%g" % t, lambda rs, t=t: stop_energy(rs, "total", t)))
    for t in tolerances["energy"]:
        rules.append(("elastic_energy_%g" % t,
                      lambda rs, t=t: stop_energy(rs, "elastic_after_u", t)))
    for t in tolerances["fixed_point"]:
        rules.append(("fixed_point_%g" % t, lambda rs, t=t: stop_fixed_point(rs, t)))
    for budget in tolerances["budget"]:
        rules.append(("budget_%d" % budget, lambda rs, b=budget: min(b, len(rs)) - 1))
    rules.append(("converged", lambda rs: len(rs) - 1))
    return rules


def post_fold(beta, U_c, alpha_c, overshoots, rules):
    """Jump step from the fold state to U^ = U^_c (1 + mu)."""
    rows = []
    for mu in overshoots:
        records = alternate(U_c * (1.0 + mu), beta, alpha_c)
        alpha_final = records[-1]["alpha"]
        half = alpha_c + 0.5 * (alpha_final - alpha_c)
        crossing = next(r["k"] for r in records if r["alpha"] >= half)
        # The bottleneck: alternations before the damage reaches half its jump.
        bottleneck = [r for r in records if r["k"] < crossing]
        # The step starts at the fold, i.e. in the middle of the bottleneck,
        # so the slowest alternation is the first one; the energy changes are
        # taken between it and the next alternation (both inside the
        # bottleneck for small overshoots).
        slowest = min(bottleneck, key=lambda r: r["delta"])
        following = records[slowest["k"]]          # record of alternation k + 1
        rel_total = abs(following["total"] - slowest["total"]) / following["total"]
        rel_elastic = (abs(following["elastic_after_u"] - slowest["elastic_after_u"])
                       / following["elastic_after_u"])
        row = {"overshoot": mu, "alternations": len(records), "bottleneck": crossing - 1,
               "bottleneck_times_sqrt_mu": (crossing - 1) * math.sqrt(mu),
               "alpha_c": alpha_c, "alpha_final": alpha_final,
               "slowest_delta": slowest["delta"],
               "slowest_rel_total_change": rel_total,
               "slowest_rel_elastic_change": rel_elastic,
               "missed_jump": {}}
        for name, stop in rules:
            i = stop(records)
            row["missed_jump"][name] = records[i]["alpha"] < half
        rows.append(row)
    return rows


def load_stepping(beta, e_f, U_c, step, stop, steps_before=5, max_steps=200000):
    """Displacement-controlled stepping through the fold with one stopping
    rule.  Every step starts from the committed damage of the previous one
    (irreversibility).  Returns the relative overshoot (U^ - U^_c)/U^_c of the
    step in which the jump is committed (damage above 1/2, which lies inside
    the snap-back region because e = 1 lies between the two folds) and the
    total number of alternations."""
    # The grid is offset by half a step so that no step ends on the fold
    # itself (rho = 1 there, the alternation then converges only
    # algebraically); the first step past the fold overshoots by step/2.
    U = U_c * (1.0 - (steps_before + 0.5) * step)
    e = stable_equilibrium(U, beta, e_f)
    alpha_old, total = e * e / (1.0 + e * e), 0
    for _ in range(max_steps):
        U += step * U_c
        records = alternate(U, beta, alpha_old)
        i = stop(records)
        total += i + 1
        alpha_old = records[i]["alpha"]
        if alpha_old > 0.5:
            return (U - U_c) / U_c, total
    return math.nan, total


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--betas", default="5,10,20,50,100")
    parser.add_argument("--steps", default="1e-3,1e-4", help="load steps relative to U_c")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()
    distances = [10.0 ** -p for p in range(1, 8)]
    overshoots = [10.0 ** (-p / 2.0) for p in range(2, 17)]   # 1e-1 ... 1e-8
    tolerances = {"energy": [1e-3, 1e-4, 1e-5, 1e-6], "fixed_point": [2.58e-3, 1e-4],
                  "budget": [1, 10]}
    rules = rule_set(tolerances)
    steps = [float(v) for v in args.steps.split(",")]
    result = {"description": __doc__, "tol_exact": TOL_EXACT, "tolerances": tolerances,
              "load_steps_rel": steps, "cases": []}
    for beta in [float(b) for b in args.betas.split(",")]:
        e_f, U_c, alpha_c = fold(beta)
        case = {"beta": beta, "e_fold": e_f, "U_c": U_c, "alpha_c": alpha_c,
                "pre_fold": pre_fold(beta, e_f, U_c, distances),
                "post_fold": post_fold(beta, U_c, alpha_c, overshoots, rules),
                "detection_threshold": {}, "jump_delay": {}}
        # Largest overshoot at which a rule still stops inside the bottleneck.
        for name, _stop in rules:
            missed = [row["overshoot"] for row in case["post_fold"] if row["missed_jump"][name]]
            case["detection_threshold"][name] = max(missed) if missed else 0.0
        for name, stop in rules:
            case["jump_delay"][name] = {}
            for step in steps:
                delay, alternations = load_stepping(beta, e_f, U_c, step, stop)
                case["jump_delay"][name]["%g" % step] = {"overshoot": delay,
                                                          "alternations": alternations}
        result["cases"].append(case)
        print("beta %g: fold e %.6f  U_c %.6f  alpha_c %.6f" % (beta, e_f, U_c, alpha_c))
        print("  pre-fold  d: " + "  ".join("%.0e:1-rho=%.2e" % (r["distance"], r["one_minus_rho"])
                                            for r in case["pre_fold"]))
        for row in case["post_fold"]:
            print("  post mu %.1e  bottleneck %6d  N*sqrt(mu) %.3f  delta_min %.2e  "
                  "rel dE_tot %.2e  rel dE_el %.2e"
                  % (row["overshoot"], row["bottleneck"], row["bottleneck_times_sqrt_mu"],
                     row["slowest_delta"], row["slowest_rel_total_change"],
                     row["slowest_rel_elastic_change"]))
        for name, _stop in rules:
            delays = case["jump_delay"][name]
            print("  %-22s threshold mu %.1e   delay(step %s) %s" % (
                name, case["detection_threshold"][name], ",".join(delays),
                "  ".join("%.2e (%d alt)" % (v["overshoot"], v["alternations"])
                          for v in delays.values())))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

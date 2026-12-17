"""Field construction: displacement (exact roller/anchor ansatz), phase
decode, temperature (incremental representation with a diffusion-length
Dirichlet blend).

Units: coordinates and displacement in mm, temperature in K.

The displacement ansatz is adapted from FieldComputation.fieldCalculation
(examples/*/field_computation.py) of the public code of Manav et al. (2024),
GPL-3.0, with an exact roller/anchor lift.  The phase decode is the affine
map raw/4 + 1/2 (a piecewise-linear decoder with tail slope 0.25 equals it
on all three branches); the tails are clamped by the [0, 1] projection afterwards.
"""

import math

import torch

from ..device_constants import device_constant
from .features import network_input


def generic_dirichlet_lift(values, inp, domain_extrema, side_values=(), field="u",
                           scale=1.0, anchor_value=None):
    """Apply the single generic straight-side Dirichlet construction.

    ``side_values`` is a sequence of ``(side, g)`` pairs, where side is one of
    ``bottom/top/left/right`` and ``g`` is a spatially uniform scalar at the
    current load time.  The function deliberately evaluates the lift before
    adding the network term so the distance factors are exactly zero on the
    prescribed side(s).  For an unconstrained displacement component the
    anchor subtraction is used; an unconstrained temperature component uses a
    direct additive field with ``anchor_value`` as its initial temperature.
    """
    values = torch.as_tensor(values, device=inp.device, dtype=inp.dtype).reshape(-1)
    # Cached host constant (no per-call host-to-device copy / stream sync).
    bounds = device_constant(domain_extrema, inp)
    if values.shape[0] != inp.shape[0]:
        raise ValueError("values must have one entry per coordinate")
    if field not in {"u", "v", "T"}:
        raise ValueError("field must be one of u, v, T")
    entries = list(side_values)
    x0, x1 = bounds[0, 0], bounds[0, 1]
    y0, y1 = bounds[1, 0], bounds[1, 1]
    xi = (inp[:, 0] - x0) / (x1 - x0)
    eta = (inp[:, 1] - y0) / (y1 - y0)
    if len(entries) == 0:
        if field == "T":
            if anchor_value is None:
                raise ValueError("unconstrained temperature requires anchor_value")
            return device_constant(float(anchor_value), inp) + values
        if anchor_value is None:
            raise ValueError("unconstrained displacement requires anchor network value")
        anchor_tensor = torch.as_tensor(anchor_value, device=inp.device,
                                        dtype=inp.dtype)
        return device_constant(float(scale), inp) * (values - anchor_tensor)
    if len(entries) == 1:
        side, g = entries[0]
        distance = {"bottom": eta, "top": 1.0 - eta,
                    "left": xi, "right": 1.0 - xi}.get(side)
        if distance is None:
            raise ValueError("side must be bottom, top, left, or right")
        return device_constant(float(g), inp) + scale * distance * values
    if len(entries) != 2 or {item[0] for item in entries} not in ({"bottom", "top"}, {"left", "right"}):
        raise ValueError("essential sides must be empty, one side, or one opposite pair")
    first, second = entries
    if {first[0], second[0]} == {"bottom", "top"}:
        lower, upper, coordinate = (first, second, eta) if first[0] == "bottom" else (second, first, eta)
        # Keep the physical-coordinate operation order used by the legacy
        # top/bottom ansatz, which is required for bitwise regression.
        coordinate = (inp[:, 1] - y0) / (y1 - y0)
        dist = 4.0 * (inp[:, 1] - y0) * (y1 - inp[:, 1]) / (y1 - y0) ** 2
    else:
        lower, upper, coordinate = (first, second, xi) if first[0] == "left" else (second, first, xi)
        dist = 4.0 * (inp[:, 0] - x0) * (x1 - inp[:, 0]) / (x1 - x0) ** 2
    lift = lower[1] * (1.0 - coordinate) + upper[1] * coordinate
    return lift + scale * dist * values


def displacement_fields_for_state(net, inp, domain_extrema, scale_mm,
                                  frequencies, step_state):
    """Evaluate the generic lift from the current problem-data state."""
    return generic_displacement_fields(
        net, inp, domain_extrema, scale_mm, frequencies,
        u_side_values=step_state.u_side_values or (),
        v_side_values=step_state.v_side_values or (),
        anchor_xy_mm=step_state.anchor_xy_mm,
    )


def compute_mechanics_output_scale_mm(
    temperature, thermal_Tref, thermal_alpha_T, domain_extrema,
    delta_T_floor_K, scale_factor, top_displacement_mm=0.0,
    traction_values=None, mat_E=None, dirichlet_values=None,
):
    """s = factor * max(alpha_T * max(mean|T - Tref|, floor) * L_char, |Delta|).

    The mechanical term keeps the network output on scale when a load case
    drives the top boundary directly (pure tension: no temperature contrast,
    |Delta| dominates).  With Delta = 0 (the porous cooling case) the value is
    bitwise the thermal-characteristic scale alone.
    """
    delta_T = temperature - torch.as_tensor(
        float(thermal_Tref), device=temperature.device, dtype=temperature.dtype
    )
    delta_T_mean_abs = float(torch.mean(torch.abs(delta_T.detach())).cpu())
    extrema = torch.as_tensor(
        domain_extrema, dtype=temperature.dtype, device=temperature.device
    )
    characteristic_length_mm = float(torch.max(extrema[:, 1] - extrema[:, 0]).detach().cpu())
    delta_T_effective = max(delta_T_mean_abs, float(delta_T_floor_K))
    thermal_scale = (
        float(thermal_alpha_T) * delta_T_effective * characteristic_length_mm
    )
    traction_scale = 0.0
    if traction_values and mat_E is not None:
        max_traction = max(
            abs(float(component))
            for value in traction_values.values()
            for component in value
        )
        traction_scale = max_traction * characteristic_length_mm / float(mat_E)
    essential_scale = abs(float(top_displacement_mm))
    if dirichlet_values:
        essential_scale = max(essential_scale, max(
            abs(float(value)) for value in dirichlet_values
        ))
    return float(scale_factor) * max(thermal_scale, essential_scale, traction_scale)


def displacement_fields(net, inp, domain_extrema, scale_mm, frequencies,
                        top_displacement_mm=0.0):
    """(u, v) from the mechanics network under the exact comp4 ansatz.

    The anchor row (domain lower-left corner) is prepended to the batch so
    u(anchor) = N_u - N_u(anchor) = 0 in the same forward pass:
        u = s * (N_u - N_u(anchor)),
        v = Delta(t) * (y - y0) / (y1 - y0)
            + s * 4 (y - y0)(y1 - y) / (y1 - y0)^2 * N_v.
    Delta(t) = 0 (the porous cooling case) leaves v bitwise unchanged: the
    lift term adds exactly +0.0 to every entry.
    """
    # The public reference-case API delegates to the same generic algorithm;
    # it does not retain a second field-construction implementation.
    return generic_displacement_fields(
        net, inp, domain_extrema, scale_mm, frequencies,
        u_side_values=(),
        v_side_values=(("bottom", 0.0), ("top", float(top_displacement_mm))),
    )


def generic_displacement_fields(
    net, inp, domain_extrema, scale_mm, frequencies,
    u_side_values=(), v_side_values=(), anchor_xy_mm=None,
):
    """Evaluate displacement fields for arbitrary supported side pairs.

    ``u_side_values`` and ``v_side_values`` contain ``(side, value)`` pairs
    accepted by :func:`generic_dirichlet_lift`.  The network output is shared
    between both components and is evaluated at the anchor in one additional
    row whenever an unconstrained component needs an anchor subtraction.
    """
    extrema = device_constant(domain_extrema, inp)
    anchor = extrema[:, 0] if anchor_xy_mm is None else device_constant(anchor_xy_mm, inp)
    needs_anchor = not u_side_values or not v_side_values
    points = torch.cat((inp, anchor.reshape(1, 2)), dim=0) if needs_anchor else inp
    # Host extrema: network_input validates and caches them without a sync.
    output_all = net(network_input(points, domain_extrema, frequencies))
    output = output_all[: inp.shape[0]]
    if output.ndim != 2 or output.shape[1] < 2:
        raise ValueError("mechanics network must return (N_u, N_v)")
    if needs_anchor:
        anchor_output = output_all[-1]
    else:
        anchor_output = torch.zeros(2, device=inp.device, dtype=inp.dtype)
    u = generic_dirichlet_lift(
        output[:, 0], inp, domain_extrema, u_side_values, field="u",
        scale=scale_mm, anchor_value=anchor_output[0],
    )
    v = generic_dirichlet_lift(
        output[:, 1], inp, domain_extrema, v_side_values, field="v",
        scale=scale_mm, anchor_value=anchor_output[1],
    )
    return u, v


def _sinh_ratio(a, lam):
    """sinh(a) / sinh(lam) for 0 <= a <= lam, free of overflow.

    exp(a - lam) * expm1(-2 a) / expm1(-2 lam) is 0 for a = 0 and exactly 1
    for a = lam (numerator and denominator are the same expression), for
    every lam > 0; expm1 keeps it accurate when lam is small.
    """
    return torch.exp(a - lam) * torch.expm1(-2.0 * a) / torch.expm1(-2.0 * lam)


def _cosh_ratio(a, lam):
    """cosh(a) / cosh(lam) for 0 <= a <= lam, free of overflow; exactly 1 at a = lam."""
    return torch.exp(a - lam) * (1.0 + torch.exp(-2.0 * a)) / (1.0 + torch.exp(-2.0 * lam))


def thermal_dirichlet_blend(inp, domain_extrema, side_values, diffusion_length_mm):
    """Blending weights of the Dirichlet temperature data for one time step.

    Returns ``(weights, distance)``.  ``weights`` holds one ``(phi, g)`` pair
    per Dirichlet side (``g`` the prescribed value); ``distance`` is the factor
    that removes the network correction on those sides.  The weights are the
    exact backward-Euler solution of one-dimensional heat conduction across
    the domain for a spatially uniform previous field, with the one-step
    diffusion length l = sqrt(kappa * dt):

      one side (distance d from it, extent L, far side insulated):
          phi = cosh((L - d) / l) / cosh(L / l),          distance = d / L;
      opposite sides a, b (r = fraction of the way from a to b):
          phi_a = sinh((1 - r) L / l) / sinh(L / l),
          phi_b = sinh(r L / l) / sinh(L / l),            distance = 4 r (1 - r);
      no side: no weights, distance = 1.

    phi is exactly 1 on its own side and, for a pair, exactly 0 on the other,
    so the temperature equals the prescribed value there bit for bit.  For
    l >> L the weights tend to the linear lifts of the earlier formulation
    (uniform shift for one side, linear interpolation between opposite
    sides); for l << L they carry the thin boundary layer of a sudden change
    such as a quench, which a network alone resolves poorly.
    """
    entries = list(side_values or ())
    if not entries:
        return [], torch.ones(inp.shape[0], dtype=inp.dtype, device=inp.device)
    ell = float(diffusion_length_mm)
    if not ell > 0.0:
        raise ValueError("diffusion length must be positive")
    bounds = device_constant(domain_extrema, inp)
    x0, x1 = bounds[0, 0], bounds[0, 1]
    y0, y1 = bounds[1, 0], bounds[1, 1]
    if len(entries) == 1:
        side, value = entries[0]
        # r = d / L, computed in the coordinate dtype from the same bounds as
        # the mesh, so r is exactly 0 on the prescribed side.
        if side == "bottom":
            r, extent = (inp[:, 1] - y0) / (y1 - y0), y1 - y0
        elif side == "top":
            r, extent = 1.0 - (inp[:, 1] - y0) / (y1 - y0), y1 - y0
        elif side == "left":
            r, extent = (inp[:, 0] - x0) / (x1 - x0), x1 - x0
        elif side == "right":
            r, extent = 1.0 - (inp[:, 0] - x0) / (x1 - x0), x1 - x0
        else:
            raise ValueError("side must be bottom, top, left, or right")
        lam = extent / ell
        return [(_cosh_ratio((1.0 - r) * lam, lam), float(value))], r
    if len(entries) != 2 or {item[0] for item in entries} not in ({"bottom", "top"}, {"left", "right"}):
        raise ValueError("temperature essential sides must be empty, one side, or opposite sides")
    first, second = entries
    if {first[0], second[0]} == {"bottom", "top"}:
        lower, upper = (first, second) if first[0] == "bottom" else (second, first)
        coordinate, c0, c1 = inp[:, 1], y0, y1
    else:
        lower, upper = (first, second) if first[0] == "left" else (second, first)
        coordinate, c0, c1 = inp[:, 0], x0, x1
    r = (coordinate - c0) / (c1 - c0)
    lam = (c1 - c0) / ell
    distance = 4.0 * (coordinate - c0) * (c1 - coordinate) / (c1 - c0) ** 2
    return [(_sinh_ratio((1.0 - r) * lam, lam), float(lower[1])),
            (_sinh_ratio(r * lam, lam), float(upper[1]))], distance


def thermal_load_scale_K(step_state, cfg, domain_extent_mm):
    """Characteristic temperature change of one step caused by natural loads.

    A heat flux q raises the surface of a body by about q dt / (rho c l_eff)
    in one backward-Euler step, l_eff = min(sqrt(kappa dt), L); convection
    behaves like the flux h |T_inf - T_prev| but cannot overshoot
    |T_inf - T_prev|; a volumetric source Q gives Q dt / (rho c).  Returns
    0 without natural loads.  Used only to scale the network correction of
    :class:`TemperatureField`, never as part of the solution.
    """
    dt = float(step_state.time_step_s)
    rho_c = float(cfg.thermal_rho_kg_per_m3) * float(cfg.thermal_c_J_per_kgK)
    kappa_m2_per_s = float(cfg.thermal_k0_W_per_mK) / rho_c
    l_eff_m = min(math.sqrt(kappa_m2_per_s * dt), float(domain_extent_mm) * 1.0e-3)
    scale = 0.0
    for q in (step_state.heat_flux_values or {}).values():
        scale = max(scale, abs(float(q)) * dt / (rho_c * l_eff_m))
    previous = step_state.previous_temperature_K
    for value in (step_state.convection_values or {}).values():
        h, t_inf = float(value["h_W_per_m2K"]), float(value["T_inf_K"])
        gap = float(torch.max(torch.abs(previous - t_inf)).detach().cpu())
        scale = max(scale, min(gap, h * gap * dt / (rho_c * l_eff_m)))
    if step_state.heat_source_Q_W_per_m3 is not None:
        scale = max(scale, abs(float(step_state.heat_source_Q_W_per_m3)) * dt / rho_c)
    return scale


def decode_phase(raw):
    """Affine phase decode: dec = raw / 4 + 1/2 (equal to the slope-0.25
    piecewise-linear decoder; exact on the central branch, tails clamped by
    [0, 1] later)."""
    return raw / 4.0 + 0.5


def phase_network_alpha(phase_net, inp, domain_extrema, frequencies):
    """Raw phase-network output at arbitrary points (e.g. the P2 dofs)."""
    return phase_net(network_input(inp, domain_extrema, frequencies))[:, 0]


class TemperatureField:
    """Incremental temperature representation on the mesh nodes.

        T_n = sum_s phi_s g_s + (1 - sum_s phi_s) T_{n-1} + D * S_n * N(x)

    T_{n-1} is the committed nodal temperature of the previous step, (phi_s,
    g_s) the Dirichlet blend of :func:`thermal_dirichlet_blend` with the
    one-step diffusion length sqrt(kappa dt), D the factor that removes the
    correction on Dirichlet sides, N the output of the temperature network
    (TrainableReLU MLP on Fourier features, like the mechanics network) and
    S_n the characteristic temperature change of the step.

    The network therefore learns only the per-step correction, of order one
    after scaling, instead of the whole field: the earlier absolute form
    T = T_top + (1 - eta) N needed outputs of hundreds of kelvin for a quench
    and missed the thin boundary layer of a thermal shock completely.
    Temperatures are defined at the mesh nodes only (P1 field); evaluating
    at other points is an error.

    ``temperature_and_gradient_field`` also returns a copy of the field with
    a spatially constant baseline removed (the first Dirichlet value, else
    the initial temperature); its gradient equals grad T and it avoids
    float32 cancellation at the 773 K scale in the conduction energy.
    """

    def __init__(self, net, domain_extrema, frequencies, diffusivity_mm2_per_s,
                 initial_temperature_K, scale_floor_K=1.0):
        self.net = net
        self.domain_extrema = domain_extrema
        self.frequencies = tuple(float(f) for f in frequencies)
        self.diffusivity_mm2_per_s = float(diffusivity_mm2_per_s)
        self.initial_temperature_K = float(initial_temperature_K)
        self.scale_floor_K = float(scale_floor_K)
        if not self.diffusivity_mm2_per_s > 0.0 or not self.scale_floor_K > 0.0:
            raise ValueError("diffusivity and scale floor must be positive")
        self.previous_temperature_K = None
        self.side_values = ()
        self.diffusion_length_mm = None
        self.scale_K = self.scale_floor_K

    def prepare_step(self, inp, previous_temperature_K, side_values, time_step_s,
                     load_scale_K=0.0):
        """Fix the data of one step and its output scale; returns S_n.

        S_n = max(floor, max |sum_s phi_s (g_s - T_{n-1})|, load_scale_K): the
        largest change imposed by the new Dirichlet data, or the natural-load
        and last-increment estimate supplied by the caller.
        """
        previous = torch.as_tensor(previous_temperature_K, dtype=inp.dtype,
                                   device=inp.device).reshape(-1)
        if previous.shape[0] != inp.shape[0]:
            raise ValueError("previous temperature must have one value per mesh node")
        dt = float(time_step_s)
        if not dt > 0.0:
            raise ValueError("time step must be positive")
        self.previous_temperature_K = previous.detach()
        self.side_values = tuple(side_values or ())
        self.diffusion_length_mm = math.sqrt(self.diffusivity_mm2_per_s * dt)
        jump = 0.0
        with torch.no_grad():
            weights, _distance = thermal_dirichlet_blend(
                inp, self.domain_extrema, self.side_values, self.diffusion_length_mm)
            if weights:
                change = sum(phi * (g - self.previous_temperature_K) for phi, g in weights)
                jump = float(torch.max(torch.abs(change)).cpu())
        self.scale_K = max(self.scale_floor_K, jump, float(load_scale_K))
        return self.scale_K

    def temperature_and_gradient_field(self, inp):
        if self.previous_temperature_K is None:
            raise ValueError("TemperatureField.prepare_step must be called before evaluation")
        previous = self.previous_temperature_K
        if previous.shape[0] != inp.shape[0]:
            raise ValueError("the temperature field is defined on the mesh nodes only")
        values = self.net(network_input(inp, self.domain_extrema, self.frequencies))
        values = values[:, 0] if values.ndim == 2 else values
        weights, distance = thermal_dirichlet_blend(
            inp, self.domain_extrema, self.side_values, self.diffusion_length_mm)
        correction = distance * self.scale_K * values
        if not weights:
            baseline = self.initial_temperature_K
            return previous + correction, (previous - baseline) + correction
        baseline = weights[0][1]
        total = sum(phi for phi, _g in weights)
        # phi = 1 and correction = 0 on a prescribed side: T = g exactly.
        temperature = sum(phi * g for phi, g in weights) + (1.0 - total) * previous + correction
        gradient_field = (sum(phi * (g - baseline) for phi, g in weights)
                          + (1.0 - total) * (previous - baseline) + correction)
        return temperature, gradient_field

    def temperature(self, inp):
        return self.temperature_and_gradient_field(inp)[0]

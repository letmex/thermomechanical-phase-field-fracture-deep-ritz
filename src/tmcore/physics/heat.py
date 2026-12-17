"""Transient heat energy with damage-dependent conductivity (backward Euler).

Units: conductivity W/(m*K), density kg/m^3, heat capacity J/(kg*K),
coordinates mm, temperature K, time s.  The energy is per unit specimen
thickness: W/m.

    C(T) = sum_e A_e_m2 [ 0.5 k(d) |grad T_q|^2_K/m
                          + 0.5 rho c / dt (T_e - T_prev_e)^2 - Q T_e ]

with k(d) = k0 * ((1 - alpha_e)^2 + kappa) (raw mode, additive residual).

Only the raw conductivity mode and the transient branch with a previous
temperature are used by the solver.
"""

import torch

from ..mesh.p1 import field_grads

MM_TO_M = 1.0e-3


def _boundary_value(values, entity, default=None):
    """Resolve a scalar natural-boundary value from an entity mapping."""
    if values is None:
        return default
    if isinstance(values, dict):
        if entity in values:
            return values[entity]
        if str(entity) in values:
            return values[str(entity)]
        return default
    return values


def natural_heat_boundary_energy(
    inp, temperature_K, line_edges_by_entity=None, heat_flux=None,
    convection=None, heat_source_Q_W_per_m3=None, area_elem=None,
    T_conn=None,
):
    """Return natural-boundary and volumetric-source heat potential.

    ``heat_flux`` is inward q (the potential is ``-q*T``), while convection
    uses ``h/2*(T-T_inf)^2``.  Boundary traces are P1, so two-point Gauss is
    exact for these quadratic terms.  Coordinates are in mm and flux/source
    values use SI units, hence explicit mm-to-m conversions.
    """
    if line_edges_by_entity is None and heat_source_Q_W_per_m3 is None:
        return torch.zeros((), device=inp.device, dtype=inp.dtype)
    total = torch.zeros((), device=inp.device, dtype=inp.dtype)
    if line_edges_by_entity is not None:
        groups = (line_edges_by_entity.get("line_edges_by_entity", line_edges_by_entity)
                  if isinstance(line_edges_by_entity, dict) else line_edges_by_entity)
        for entity, edges in groups.items():
            q = _boundary_value(heat_flux, entity, None)
            cv = _boundary_value(convection, entity, None)
            if q is None and cv is None:
                continue
            for edge in edges:
                i, j = (int(edge[0]), int(edge[1]))
                length_m = torch.linalg.vector_norm(inp[j] - inp[i]) * MM_TO_M
                trace = 0.5 * (temperature_K[i] + temperature_K[j])
                edge_energy = torch.zeros((), device=inp.device, dtype=inp.dtype)
                if q is not None:
                    edge_energy = edge_energy - torch.as_tensor(
                        float(q), device=inp.device, dtype=inp.dtype) * trace
                if cv is not None:
                    if isinstance(cv, dict):
                        h = cv["h_W_per_m2K"]
                        t_inf = cv["T_inf_K"]
                    else:
                        h, t_inf = cv
                    endpoint_diff = torch.stack((
                        temperature_K[i] - float(t_inf),
                        temperature_K[j] - float(t_inf),
                    ))
                    # Integral of a linear square over the segment.
                    edge_energy = edge_energy + torch.as_tensor(
                        float(h), device=inp.device, dtype=inp.dtype
                    ) * (endpoint_diff[0] ** 2 + endpoint_diff[0] * endpoint_diff[1]
                         + endpoint_diff[1] ** 2) / 6.0
                total = total + edge_energy * length_m
    if heat_source_Q_W_per_m3 is not None:
        if area_elem is None or T_conn is None:
            raise ValueError("area_elem and T_conn are required with heat source")
        source = torch.as_tensor(heat_source_Q_W_per_m3, device=inp.device,
                                 dtype=inp.dtype).reshape(-1)
        if source.numel() == 1:
            source = source.expand(area_elem.numel())
        if source.numel() != area_elem.numel():
            raise ValueError("heat source must be scalar or one value per element")
        temp_elem = _temperature_on_elements(temperature_K, T_conn)
        total = total - torch.sum(
            source * area_elem * (MM_TO_M ** 2) * temp_elem
        )
    return total


def _temperature_on_elements(temperature, T_conn):
    return (
        temperature[T_conn[:, 0]] + temperature[T_conn[:, 1]] + temperature[T_conn[:, 2]]
    ) / 3.0


def heat_energy_fields(
    inp,
    temperature_K,
    area_elem,
    T_conn,
    thermal_k0_W_per_mK,
    previous_temperature_K,
    time_step_s,
    thermal_rho_kg_per_m3,
    thermal_c_J_per_kgK,
    alpha,
    damage_dependent_conductivity,
    thermal_conductivity_residual,
    temperature_gradient_field_K=None,
    line_edges_by_entity=None,
    heat_flux=None,
    convection=None,
    heat_source_Q_W_per_m3=None,
):
    """Return (heat_energy_W_per_m, fields) for the thermal block objective.

    ``temperature_gradient_field_K`` is the baseline-free field actually
    differentiated (production differentiates the gradient field, whose
    gradient equals grad T because the lift baseline is constant in space).
    """
    temperature_K = torch.as_tensor(temperature_K, device=inp.device, dtype=inp.dtype)
    if temperature_gradient_field_K is None:
        temperature_gradient_field_K = temperature_K
    grad_T_x_K_per_mm, grad_T_y_K_per_mm = field_grads(
        inp,
        temperature_gradient_field_K,
        area_elem,
        T_conn,
    )
    grad_T_x_K_per_m = grad_T_x_K_per_mm / MM_TO_M
    grad_T_y_K_per_m = grad_T_y_K_per_mm / MM_TO_M
    grad_T_norm_squared_K2_per_m2 = grad_T_x_K_per_m**2 + grad_T_y_K_per_m**2

    temperature_elem_K = _temperature_on_elements(temperature_K, T_conn)
    k0 = torch.as_tensor(thermal_k0_W_per_mK, device=inp.device, dtype=inp.dtype)
    alpha_elem = None
    if alpha is not None:
        alpha = torch.as_tensor(alpha, device=inp.device, dtype=inp.dtype)
        alpha_elem = _temperature_on_elements(alpha.reshape(-1), T_conn)
    if not damage_dependent_conductivity:
        raise ValueError("the solver always uses damage-dependent conductivity")
    residual = torch.as_tensor(
        thermal_conductivity_residual, device=inp.device, dtype=inp.dtype
    )
    if alpha_elem is None:
        alpha_elem = torch.zeros_like(temperature_elem_K)
    alpha_elem_for_k = torch.clamp(alpha_elem, 0.0, 1.0)
    # COMSOL's residual conductivity is additive: k/k0 = (1-d)^2 + kappa.
    conductivity_factor = (1.0 - alpha_elem_for_k) ** 2 + residual
    thermal_conductivity_W_per_mK = k0 * conductivity_factor

    conduction_energy_density_W_per_m3 = (
        0.5 * thermal_conductivity_W_per_mK * grad_T_norm_squared_K2_per_m2
    )

    previous_temperature = torch.as_tensor(
        previous_temperature_K, device=inp.device, dtype=inp.dtype
    ).reshape(-1)
    dt = torch.as_tensor(time_step_s, device=inp.device, dtype=inp.dtype)
    if torch.any(dt <= 0.0):
        raise ValueError("time_step_s must be positive for transient heat energy")
    previous_temperature_elem_K = _temperature_on_elements(previous_temperature, T_conn)
    rho = torch.as_tensor(thermal_rho_kg_per_m3, device=inp.device, dtype=inp.dtype)
    heat_capacity = torch.as_tensor(thermal_c_J_per_kgK, device=inp.device, dtype=inp.dtype)
    volumetric_heat_capacity_J_per_m3K = rho * heat_capacity
    thermal_storage_energy_density_W_per_m3 = (
        0.5 * volumetric_heat_capacity_J_per_m3K / dt * (temperature_elem_K - previous_temperature_elem_K) ** 2
    )

    # Q = 0 in all configurations (heat_source_Q_W_per_m3 = 0); the source
    # potential term is therefore absent from the executed objective.
    heat_energy_density_W_per_m3 = (
        conduction_energy_density_W_per_m3
        + thermal_storage_energy_density_W_per_m3
    )
    heat_energy_element_W_per_m = area_elem * (MM_TO_M**2) * heat_energy_density_W_per_m3
    heat_energy_W_per_m = torch.sum(heat_energy_element_W_per_m)
    heat_energy_W_per_m = heat_energy_W_per_m + natural_heat_boundary_energy(
        inp, temperature_K, line_edges_by_entity=line_edges_by_entity,
        heat_flux=heat_flux, convection=convection,
        heat_source_Q_W_per_m3=heat_source_Q_W_per_m3,
        area_elem=area_elem, T_conn=T_conn,
    )

    fields = {
        "temperature_K": temperature_K,
        "temperature_elem_K": temperature_elem_K,
        "previous_temperature_elem_K": previous_temperature_elem_K,
        "thermal_conductivity_W_per_mK": thermal_conductivity_W_per_mK,
        "thermal_alpha_elem_for_k": alpha_elem_for_k,
    }
    return heat_energy_W_per_m, fields

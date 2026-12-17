"""Dual-history fields: initialization, trial refresh, and commit.

Units: history fields HI/HII/He in kN/mm^2 (energy density drive), element
level (one value per triangle).

    H <- max(H_old, psi(u))   (irreversible history update)
    He = HI + r * HII         (r = Gc_I / Gc_II, or omega for the vol/dev split)

The trial refresh evaluates the P1 strain (element-level thermal strain)
and takes psi_I / psi_II from the split.

``split_mode`` (``"tm_source"`` or ``"voldev"``) propagates from the config
through every function that calls the split kernel.
"""

from dataclasses import dataclass

import torch

from .split import tm_source_split, apply_thermal_strain, energy_split
from ..device_constants import device_constant
from ..mesh.p1 import gradients


@dataclass
class HistoryState:
    """Committed state carried across load steps.

    HI / HII / He: (n_elem,) element history fields (kN/mm^2).
    alpha_old: (n_vertices,) committed vertex phase.
    alpha_old_quadratic: (n_p2,) committed P2 phase (vertices + midpoints).
    """

    HI: torch.Tensor
    HII: torch.Tensor
    He: torch.Tensor
    alpha_old: torch.Tensor
    alpha_old_quadratic: torch.Tensor


def initialize_history(area_T, vertex_count, p2_count, device, dtype):
    """Fresh-run state: alpha = 0, H = 0.
    """
    zeros_elem = torch.zeros(area_T.shape, device=device, dtype=dtype)
    return HistoryState(
        HI=zeros_elem.clone(),
        HII=zeros_elem.clone(),
        He=zeros_elem.clone(),
        alpha_old=torch.zeros(vertex_count, device=device, dtype=dtype),
        alpha_old_quadratic=torch.zeros(p2_count, device=device, dtype=dtype),
    )


def commit_history_from_fields(HI_old, HII_old, psiI, psiII, ratio):
    """H <- max(H_old, psi), detached (one refresh/commit of the history)."""
    HI = torch.maximum(HI_old.detach(), psiI.detach()).detach()
    HII = torch.maximum(HII_old.detach(), psiII.detach()).detach()
    He = (HI + float(ratio) * HII).detach()
    return {"HI": HI, "HII": HII, "He": He}


def element_mean_delta_T(thermal_temperature, T_conn, thermal_Tref):
    """Element mean of the NODAL delta_T = T - Tref.

    Production order: the nodal temperature is reduced by Tref first, then
    the element mean is taken (P1-branch _resolve_delta_T /
    _thermal_value_on_elements); the two orders are not bitwise identical.
    Tref is the cached device constant (same value as a fresh tensor), so the
    function also runs inside a captured CUDA-graph epoch (variational
    mechanics energy, tmcore.physics.elastic).
    """
    temperature = torch.as_tensor(thermal_temperature)
    delta_T_nodal = temperature - device_constant(float(thermal_Tref), temperature)
    return (
        delta_T_nodal[T_conn[:, 0]]
        + delta_T_nodal[T_conn[:, 1]]
        + delta_T_nodal[T_conn[:, 2]]
    ) / 3.0


def psi_split_from_displacement(
    inp, u, v, area_elem, T_conn, matprop,
    thermal_temperature, thermal_Tref, thermal_alpha_T, eps_r,
    *, split_mode,
):
    """Element psi_I / psi_II driving the history refresh.

    P1 strain of the network displacement, thermal strain subtracted at the
    element level, then the chosen split (split_mode = ``"tm_source"`` or
    ``"voldev"``).  Returns the split dictionary with psiI / psiII
    (kN/mm^2, detached by the caller's commit step).
    """
    strain_11, strain_22, strain_12, _gx, _gy = gradients(
        inp, u, v, torch.zeros_like(u), area_elem, T_conn
    )
    delta_T_elem = element_mean_delta_T(
        thermal_temperature, T_conn, thermal_Tref
    )
    elastic = apply_thermal_strain(
        strain_11, strain_22, strain_12,
        delta_T=delta_T_elem, alpha_T=thermal_alpha_T,
    )
    return energy_split(
        elastic["eps_xx"], elastic["eps_yy"], elastic["eps_xy"],
        matprop, split_mode=split_mode, eps_r=eps_r,
    )

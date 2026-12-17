"""Simulation configuration: static numbers/paths (TOML) + per-step state.

Units: E kN/mm^2, lengths mm, toughness kN/mm, temperature K, time s,
conductivity W/(m*K), density kg/m^3, heat capacity J/(kg*K), viscosity
Pa*s (converted to kN*s/mm^2 internally).

Every value is a number or a path - there are no mode switches.  Defaults:
mechanics network 4 x 800 without residual connection, temperature network
4 x 256 with the incremental representation, phase network 8 x 256.
"""

from dataclasses import dataclass, field
from pathlib import Path

# tomllib is Python 3.11+; the project runs 3.9.
try:
    import tomllib  # type: ignore
except ImportError:  # Python 3.9
    import tomli as tomllib  # type: ignore


@dataclass(frozen=True)
class SimulationConfig:
    """All static numbers and paths of the single supported case."""

    # Paths.
    mesh_file: Path
    schedule_file: Path
    # Boundary data are problem input, separate from the numerical method.
    # A configuration without this file is incomplete and is rejected by
    # ``load_config``; no entity-number fallback is retained here.
    boundary_file: Path

    # Material (comp4).
    mat_E: float = 81.5
    mat_nu: float = 0.38
    l0: float = 1.5e-4
    w1: float = 0.016                 # = Gc_I / l0
    gc_I: float = 2.4e-6              # = w1 * l0
    gcII_factor: float = 2.0 * (1.0 + 0.38) * (0.60 ** 2)
    gcII: float = 2.4e-6 * (2.0 * (1.0 + 0.38) * (0.60 ** 2))

    # Energy split model.
    # ``"tm_source"`` (default): COMSOL-aligned spectral split (legacy).
    # ``"voldev"``: exact plane-stress vol/dev split.
    split_mode: str = "tm_source"

    # Shear/tensile strength ratio chi = tau_c / sigma_t of the voldev
    # split.  Documentation only: the solver takes the drive weight
    # omega = Gc_I / Gc_II from w1 * l0 / gcII.  When set, load_config checks
    # it against omega via chi^2 = (1 + (1-nu)/(omega*(1+nu))) / 4.
    chi_strength: float = None

    # Phase-field formulation (the article uses "variational": no history field).
    # ``"history"`` (default, legacy): the phase block is driven by the
    #   history fields HI = max_t psiI, HII = max_t psiII, He = HI + r HII
    #   (r = Gc_I / Gc_II); thermal strain at the quadrature points.
    # ``"variational"``: no history field.  Every AM iteration drives the
    #   phase block with the current released energy psiI + psiII (weight 1)
    #   and irreversibility is only alpha >= alpha_old, so the mechanics and
    #   phase blocks minimise the same total energy.  The thermal strain is
    #   the element mean (P0, as the P1 mechanical strain), which makes the
    #   element-wise drive exactly the g(alpha) term of that energy.
    #   Requires split_mode = "voldev", gcII = Gc_I and no chi_strength.
    formulation: str = "history"

    # Phase physics.
    eta_residual: float = 1.0e-5      # residual degradation g = (1-a)^2 + eta
    tm_eps_r: float = 1.0e-5          # split smoothing (strain units)
    phase_viscous_etaPF_kN_per_mm2_s: float = 1.0e-10  # 0.1 Pa*s

    # Domain.
    domain_x_min: float = 0.0
    domain_x_max: float = 0.01
    domain_y_min: float = 0.0
    domain_y_max: float = 0.01

    # Mechanics network and features.
    mechanics_hidden_layers: int = 4
    mechanics_neurons: int = 800
    mechanics_init_coeff: float = 3.0
    mechanics_network_seed: int = 13
    mechanics_fourier_frequencies: tuple = (1.0, 2.0, 4.0)

    # Phase network: TrainableReLU MLP 8x256 with a single output.  It matched a
    # 4x800 network in accuracy against the FE reference at about 2.6x cheaper
    # phase epochs; 4x800 checkpoints need phase_hidden_layers = 4,
    # phase_neurons = 800 explicitly.
    phase_hidden_layers: int = 8
    phase_neurons: int = 256
    phase_network_seed: int = 13
    separate_phase_lr: float = 1.0e-6
    separate_phase_rprop_max_step: float = 1.0e-5
    separate_phase_epochs: int = 500

    # Temperature network: the same TrainableReLU MLP family and Fourier input
    # map as the mechanics network; it learns only the scaled per-step
    # correction of nn.fields.TemperatureField (a 3 x 64 Tanh net representing
    # the whole field could not represent a quench).
    thermal_hidden_layers: int = 4
    thermal_neurons: int = 256
    thermal_fourier_frequencies: tuple = (1.0, 2.0, 4.0, 8.0)
    # Lower bound of the correction scale S_n (K).
    thermal_output_scale_floor_K: float = 1.0
    thermal_network_seed: int = 10013

    # Thermal physics.
    thermal_alpha_T: float = 1.89e-5
    thermal_Tref: float = 773.15
    thermal_initial_K: float = 773.15
    thermal_k0_W_per_mK: float = 418.0
    thermal_rho_kg_per_m3: float = 1040.0
    thermal_c_J_per_kgK: float = 170.0
    thermal_conductivity_residual: float = 1.0e-5
    thermal_damage_conductivity: bool = True
    thermal_energy_scale_floor_W_per_m: float = 1.0e-12

    # Thermal block optimizer (one sequence per load step).
    thermal_adam_epochs: int = 200
    thermal_adam_lr: float = 5.0e-4
    n_epochs_RPROP: int = 100
    thermal_lbfgs_steps: int = 1
    thermal_lbfgs_max_iter: int = 100
    optim_rel_tol: float = 5.0e-7

    # Mechanics block optimizer.
    weight_decay: float = 1.0e-5
    mechanics_rprop_epochs: int = 400
    mechanics_rprop_lr: float = 1.0e-8
    # Mechanics restart after a crack jump.  There is no Boolean switch: a threshold above
    # one disables restart for a damage variable constrained to [0, 1].
    mechanics_jump_reinit_epochs: int = 30000
    mechanics_jump_reinit_lr: float = 1.0e-5
    mechanics_jump_reinit_seed: int = None

    # Mechanics output scale (thermal_characteristic).
    mechanics_output_scale_delta_T_floor_K: float = 0.5
    mechanics_output_scale_factor: float = 1.0

    # Fixed-load alternating minimization.
    fixed_load_am_max_iterations: int = 300
    fixed_load_am_rel_increment_tol: float = 1.0e-6
    fixed_load_am_abs_tol_max: float = 0.002580195665359497
    fixed_load_am_abs_tol_avg: float = 5.893067617432706e-06
    fixed_load_am_convergence_mode: str = "rate"
    fixed_load_am_drift_window: int = 5
    fixed_load_am_drift_rel: float = None
    fixed_load_am_drift_alpha_floor: float = 0.01
    fixed_load_am_drive_relax_omega: float = 1.5
    fixed_load_am_anderson_memory: int = 5
    fixed_load_am_anderson_window: int = 5
    fixed_load_am_anderson_check: int = 3
    # Trend gate of the AM acceptance (tmcore.solver.convergence module
    # docstring).  Off by
    # default: every existing configuration keeps the base decision.  The
    # window counts moving alternations, eps is in units of l0^2, the stall
    # cap is the number of consecutive stalled alternations that accept.
    fixed_load_am_trend_gate: bool = False
    fixed_load_am_trend_window: int = 8
    fixed_load_am_trend_alpha: float = 0.01
    fixed_load_am_trend_eps_l0sq: float = 1.0e-4
    fixed_load_am_stall_cap: int = 30
    # Variant: the trend also vetoes the rate clause,
    # accept = drift and not trend and (rate or absolute).  Off by default.
    fixed_load_am_trend_gate_rate: bool = False
    # Variant: a stalled alternation (field
    # unchanged) no longer inherits the acceptance of the last moving one; only
    # the stall cap accepts.  A stalled plain confirmation then confirms nothing
    # and the iteration continues.  Off by default.
    fixed_load_am_stall_no_inherit: bool = False

    # Numerical load-step controller.  Equal minimum, initial, and maximum
    # values retain the legacy fixed-step schedule as an exact special case.
    load_dt_init_s: float = 0.01
    load_dt_min_s: float = 0.01
    load_dt_max_s: float = 0.01
    load_inc_target: float = 1.0e9
    load_dT_target_K: float = 1.0e9
    load_dt_growth_max: float = 2.0
    load_dt_shrink_min: float = 0.25
    load_jump_inc_threshold: float = 0.3

    @property
    def domain_extrema(self):
        return ((self.domain_x_min, self.domain_x_max),
                (self.domain_y_min, self.domain_y_max))

    @property
    def thermal_strain_mode(self):
        """Thermal strain of the mechanics energy: ``"element"`` (P0 mean) for
        the variational formulation, ``"quadrature"`` (P1 at the quadrature
        points) for the history formulation (see ``formulation``)."""
        return "element" if self.formulation == "variational" else "quadrature"

    def physical_summary(self):
        """Values that must match a checkpoint on resume (section 2.6)."""
        import hashlib

        def _sha256(path):
            """Return a deterministic identity for a physical input file."""
            return hashlib.sha256(Path(path).read_bytes()).hexdigest()

        summary = {
            "mat_E": self.mat_E, "mat_nu": self.mat_nu, "w1": self.w1,
            "l0": self.l0, "gc_I": self.gc_I, "gcII": self.gcII,
            # The split defines the constitutive model, so a checkpoint or FE
            # chain of one split must not be continued with the other.
            "split_mode": self.split_mode,
            # Likewise for the formulation (history field or variational).
            "formulation": self.formulation,
            "eta_residual": self.eta_residual, "tm_eps_r": self.tm_eps_r,
            "phase_viscous_etaPF_kN_per_mm2_s": self.phase_viscous_etaPF_kN_per_mm2_s,
            "thermal_alpha_T": self.thermal_alpha_T, "thermal_Tref": self.thermal_Tref,
            "thermal_k0_W_per_mK": self.thermal_k0_W_per_mK,
            "thermal_rho_kg_per_m3": self.thermal_rho_kg_per_m3,
            "thermal_c_J_per_kgK": self.thermal_c_J_per_kgK,
            "thermal_conductivity_residual": self.thermal_conductivity_residual,
            "thermal_initial_K": self.thermal_initial_K,
            "thermal_damage_conductivity": self.thermal_damage_conductivity,
            "domain_extrema": [
                [self.domain_x_min, self.domain_x_max],
                [self.domain_y_min, self.domain_y_max],
            ],
            "mechanics_hidden_layers": self.mechanics_hidden_layers,
            "mechanics_neurons": self.mechanics_neurons,
            "phase_hidden_layers": self.phase_hidden_layers,
            "phase_neurons": self.phase_neurons,
            "mechanics_fourier_frequencies": list(self.mechanics_fourier_frequencies),
            "thermal_hidden_layers": self.thermal_hidden_layers,
            "thermal_neurons": self.thermal_neurons,
            "thermal_fourier_frequencies": list(self.thermal_fourier_frequencies),
            "mesh_file_sha256": _sha256(self.mesh_file),
            "boundary_file_sha256": _sha256(self.boundary_file),
        }
        return summary

    def fe_summary(self):
        """physical_summary without the network-only keys.

        Identity of FE reference chains: they solve the same discrete
        equations whatever the network architecture, so a network change
        (e.g. of the temperature or phase network) must not invalidate them.
        """
        return {key: value for key, value in self.physical_summary().items()
                if key not in NETWORK_SUMMARY_KEYS}


# Keys of SimulationConfig.physical_summary that only describe the neural
# networks (architecture and input features).  Checkpoints keep them; FE
# chain identities drop them (fe_summary / fe_identity_view).
NETWORK_SUMMARY_KEYS = frozenset({
    "mechanics_hidden_layers", "mechanics_neurons", "mechanics_fourier_frequencies",
    "phase_hidden_layers", "phase_neurons",
    "thermal_hidden_layers", "thermal_neurons", "thermal_fourier_frequencies",
})


def fe_identity_view(identity):
    """Copy of an FE chain identity whose "physical" entry has the network-only
    keys removed; applied to both sides when comparing stored and expected
    identities, so chains written before or after a network change compare
    on the FE-relevant inputs only.

    Identities written before split_mode entered the summary
    get split_mode = "tm_source": that was the only split before the voldev
    split was added.  Identities
    written before the formulation entered the summary get "history", the
    only formulation until then.  An identity without physical data stays
    without it.
    """
    view = dict(identity)
    view["physical"] = {key: value for key, value in dict(identity.get("physical") or {}).items()
                        if key not in NETWORK_SUMMARY_KEYS}
    if view["physical"]:
        view["physical"].setdefault("split_mode", "tm_source")
        view["physical"].setdefault("formulation", "history")
    return view


@dataclass
class StepState:
    """Values that change from load step to load step.

    previous_temperature_K: nodal T_{n-1} of the backward-Euler storage term.
    time_step_s: dt of the current step (from the schedule row).
    top_temperature_K: Dirichlet value on y = y1 (schedule row).
    top_displacement_mm: Delta(t) applied on y = y1 (schedule column
        mechanics_top_v_mm; 0 for the porous cooling case).
    mechanics_output_scale_mm: displacement output scale s, set once the
        step's temperature is frozen.
    """

    previous_temperature_K: object = None
    time_step_s: float = 0.01
    top_temperature_K: float = 773.15
    top_displacement_mm: float = 0.0
    mechanics_output_scale_mm: float = 1.0
    # Resolved generic boundary values supplied by problem data.  The solver
    # populates these on every load step from BoundarySpec and the load row.
    u_side_values: object = None
    v_side_values: object = None
    temperature_side_values: object = None
    anchor_xy_mm: object = None
    line_edges_by_entity: object = None
    heat_flux_values: object = None
    convection_values: object = None
    traction_values: object = None
    heat_source_Q_W_per_m3: object = None
    temperature_dirichlet_nodes: object = None
    essential_node_groups: object = None
    # Numeric load-path cursor/proposal persisted after each committed step.
    # ``None`` marks synthetic/legacy states without a controller snapshot.
    load_time_s: object = None
    load_next_keypoint_index: object = None
    load_next_dt_s: object = None
    load_next_dt_reason: int = 0
    load_schedule_sha256: object = None
    # Temperature correction scale (TemperatureField.prepare_step): the
    # largest interior temperature change of the last committed step feeds
    # the next step's scale; the scale itself is recorded for diagnostics.
    thermal_last_increment_K: float = 0.0
    thermal_scale_K: object = None


def load_config(path):
    """Read the TOML configuration into a SimulationConfig.

    Relative ``mesh_file`` / ``schedule_file`` values resolve against the
    project root (the parent of the configs/ directory holding ``path``,
    also for configs in a subdirectory such as configs/fe/),
    never against the current working directory.
    """
    path = Path(path).resolve()
    with open(path, "rb") as handle:
        raw = tomllib.load(handle)
    # Parent of the nearest enclosing directory named "configs"; a config
    # outside any configs/ directory keeps the old rule (two levels up).
    project_root = next((ancestor.parent for ancestor in path.parents if ancestor.name == "configs"),
                        path.parent.parent)
    kwargs = {}
    for key, value in raw.items():
        if key in ("mesh_file", "schedule_file", "boundary_file"):
            value = Path(value)
            if not value.is_absolute():
                value = project_root / value
            kwargs[key] = value
        elif key in ("mechanics_fourier_frequencies", "thermal_fourier_frequencies"):
            kwargs[key] = tuple(float(v) for v in value)
        else:
            kwargs[key] = value
    if "boundary_file" not in kwargs:
        raise ValueError("configuration requires boundary_file")
    unknown = set(kwargs) - {f for f in SimulationConfig.__dataclass_fields__}
    if unknown:
        raise ValueError("unknown configuration keys: %s" % sorted(unknown))
    cfg = SimulationConfig(**kwargs)
    check_physical_consistency(cfg)
    check_convergence_settings(cfg)
    return cfg


def check_convergence_settings(cfg):
    """Reject an inconsistent trend-gate setting (tmcore.solver.convergence).

    The gate rebuilds the decision of the rate mode from the moving
    alternations and needs both drift tests, so it requires the rate mode, a
    positive drift window and a process-zone drift bound."""
    if not isinstance(cfg.fixed_load_am_trend_gate, bool):
        raise ValueError("fixed_load_am_trend_gate must be true or false")
    if not cfg.fixed_load_am_trend_gate:
        return
    if cfg.fixed_load_am_convergence_mode != "rate":
        raise ValueError("the trend gate needs fixed_load_am_convergence_mode = 'rate'")
    if int(cfg.fixed_load_am_drift_window) <= 0 or cfg.fixed_load_am_drift_rel is None:
        raise ValueError("the trend gate needs fixed_load_am_drift_window > 0 and fixed_load_am_drift_rel")
    if int(cfg.fixed_load_am_trend_window) < 2:
        raise ValueError("fixed_load_am_trend_window must be >= 2")
    if not 0.0 < float(cfg.fixed_load_am_trend_alpha) < 1.0:
        raise ValueError("fixed_load_am_trend_alpha must lie in (0, 1)")
    if not float(cfg.fixed_load_am_trend_eps_l0sq) >= 0.0:
        raise ValueError("fixed_load_am_trend_eps_l0sq must be >= 0")
    if int(cfg.fixed_load_am_stall_cap) < 1:
        raise ValueError("fixed_load_am_stall_cap must be >= 1")


# Relative tolerance between redundant material entries; values written with
# repr() round-trip agree to ~1e-16, hand-rounded ones would not.
_CONSISTENCY_REL_TOL = 1.0e-9


def check_physical_consistency(cfg):
    """Reject a configuration whose redundant material entries disagree.

    The solver takes Gc_I = w1 * l0 and the drive weight omega = Gc_I / gcII
    (tmcore.physics.material).  gc_I, gcII_factor (= gcII / Gc_I) and the
    vol/dev strength ratio chi_strength are recorded alongside; a value that
    describes a different model than the one solved is an input error.
    """
    from .physics.material import omega_to_chi

    def close(a, b):
        return abs(a - b) <= _CONSISTENCY_REL_TOL * max(abs(a), abs(b))

    if cfg.split_mode not in ("tm_source", "voldev"):
        raise ValueError("unknown split_mode %r; expected 'tm_source' or 'voldev'" % cfg.split_mode)
    if cfg.formulation not in ("history", "variational"):
        raise ValueError("unknown formulation %r; expected 'history' or 'variational'" % cfg.formulation)
    gc = float(cfg.w1) * float(cfg.l0)
    if not close(float(cfg.gc_I), gc):
        raise ValueError("gc_I = %r differs from w1 * l0 = %r" % (cfg.gc_I, gc))
    if cfg.gcII is None or not float(cfg.gcII) > 0.0:
        raise ValueError("an explicit positive gcII is required")
    if cfg.gcII_factor is not None and not close(float(cfg.gcII_factor), float(cfg.gcII) / gc):
        raise ValueError("gcII_factor = %r differs from gcII / (w1 * l0) = %r"
                         % (cfg.gcII_factor, float(cfg.gcII) / gc))
    if cfg.formulation == "variational":
        # The drive is the released energy itself (weight 1): the recorded
        # toughness pair must say so and no strength ratio can be prescribed.
        if cfg.split_mode != "voldev":
            raise ValueError("the variational formulation is implemented for split_mode = 'voldev'")
        if not close(float(cfg.gcII), gc):
            raise ValueError("the variational formulation has drive weight 1: gcII must equal w1 * l0")
        if cfg.chi_strength is not None:
            raise ValueError("chi_strength cannot be prescribed in the variational formulation "
                             "(the split implies it)")
    if cfg.chi_strength is not None:
        if cfg.split_mode != "voldev":
            raise ValueError("chi_strength describes the voldev split only")
        chi = omega_to_chi(gc / float(cfg.gcII), cfg.mat_nu)
        if not close(float(cfg.chi_strength), chi):
            raise ValueError("chi_strength = %r differs from the chi = %r implied by "
                             "w1 * l0 / gcII" % (cfg.chi_strength, chi))

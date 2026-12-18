# A staggered deep Ritz solver for crack instabilities in transient thermo-mechanical phase-field fracture

Code accompanying the article of the same title (Y. Sun, S. He, J. Wu, X. Qin, B. Wang, Y. Huang).

- `src/tmcore/`: the staggered deep Ritz solver (displacement, phase-field and
  temperature networks evaluated at finite element nodes, the stopping rule of
  Algorithm 1, adaptive load stepping);
- `verification/`: the finite element reference for the same discrete problem
  (Newton for the displacement, active-set solver for the phase field, implicit
  heat conduction);
- `configs/network/`, `configs/fe/`: the configuration of every deep Ritz run and
  every finite element reference chain reported in the article;
- `data/`: meshes, boundary conditions and load schedules;
- `tools/`: finite element chains, the replays of the stopping rule, the reduced
  Hessian, the model problem of Section 3, the microstructure generator, the
  finite element reference of the public-code test, and the scripts that draw
  the figures;
- `patches/manav2024/`: the stopping-rule switches for the public code of
  Manav et al. (2024) used in Appendix B (GPL-3.0, see its README);
- `tests/`: unit and verification tests.

The results behind the figures and tables (finite element chains, network runs,
step logs of the public-code test, replays) form a separate data record:
DOI to be added on publication.

## Installation

Python 3.9 or later; PyTorch with CUDA for the network runs (the finite element
reference runs on one CPU core).

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt          # tests
MKL_CBWR=COMPATIBLE OMP_NUM_THREADS=2 python -m pytest tests/unit tests/verification -m "not slow"
```

One unit test compares a full load step bitwise with a stored digest; it needs the
CPU settings above (`MKL_CBWR=COMPATIBLE`, two OpenMP threads).

## Reproducing the computations

Deep Ritz run (one GPU; `--resume` continues from a checkpoint):

```bash
python scripts/run.py --config configs/network/sen_tension_seed13.toml --run-dir out/sen_tension_seed13 --device cuda
```

Finite element reference chain (CPU, one thread):

```bash
python tools/fe_chain.py configs/fe/sen_tension.toml out/fe/sen_tension
```

The L-shaped panel applies its load through `tools/lpanel/winkler.py`:

```bash
python tools/lpanel/winkler.py network --load data/boundaries/lpanel_load.toml -- --config configs/network/lpanel_seed13.toml --run-dir out/lpanel_seed13 --device cuda
python tools/lpanel/winkler.py fe --load data/boundaries/lpanel_load.toml -- configs/fe/lpanel.toml out/fe/lpanel
```

| Article | Deep Ritz runs (`configs/network/`) | Finite element chains (`configs/fe/`) |
|---|---|---|
| Notched specimen, tension | `sen_tension_seed13`, `_seed17`, `_seed29` | `sen_tension` |
| Notched specimen, shear | `sen_shear_seed13`, `_seed17`, `_seed29` | `sen_shear` |
| Notched specimen, thermal shock | `sen_thermal_shock_seed13`, `_seed17`, `_seed29` | `sen_thermal_shock` |
| L-shaped panel | `lpanel_seed13`, `_seed17`, `_seed29` | `lpanel` |
| Sintered copper 5 % (initializations 1-3) | `gen_p050_s1_seed13`, `_seed17`, `_seed29` | `gen_p050_s1` |
| Sintered copper 6.5 %, 8 % | `gen_p065_s2_seed13`, `gen_p080_s3_seed13` | `gen_p065_s2`, `gen_p080_s3` |
| Independent microstructures | `gen_p050_s102_seed13`, `gen_p065_s203_seed13` | `microstructures/gen_p050_s102`, `microstructures/gen_p065_s203` |
| Microstructure statistics (Appendix F) | - | `microstructures/gen_p0*_s*` |
| Minimum load step (Appendix D.1) | `sen_tension_seed13_dtmin_div4`, `sen_shear_seed13_dtmin_div4` | `sen_tension_dtmin_div4`, `sen_shear_dtmin_div4`, `sen_thermal_shock_dtmin_T600`, `sen_thermal_shock_dtmin_T9600` |
| Mesh refinement (Appendix D.2) | - | `*_refined` |
| Fourier features, mechanics reinitialization (Appendix C.4) | `ablation/*` | - |
| Trend test also gating the rate exit (Appendix C.3) | `gated_rule/*` | - |

The ablation runs `ablation/gen_p050_s1_seed17_*reinitialization` continue the run
`gen_p050_s1_seed17` from the end of its load step 33 (`--resume` with that
checkpoint). The network seeds are part of each configuration.

Further tools:

```bash
python tools/model_problem_series.py                 # model problem of Section 3
python tools/fe_step_replay.py --help                # finite element alternation of stored steps
python tools/fe_criterion_replay.py --help           # stopping rule on the finite element alternation (Table 3)
python tools/fe_rule_chain.py --help                 # rule-stopped finite element chain (Appendix C.3)
python tools/reduced_hessian.py --help               # contraction factor (Table 2)
python tools/public_code_fe/fe_reference_lpanel.py --help   # reference of the public-code test (Appendix B)
```

Relative paths in a configuration resolve against the parent of its `configs/` folder.

## Figures

Unpack the data record and point `TM_DATA_ROOT` to it (default: `data_record/`
in the repository root); the figures go to `TM_FIGURE_DIR` (default: `figures/`):

```bash
export TM_DATA_ROOT=/path/to/data_record
python tools/paper_case_figures.py                  # result figures, English and Chinese labels
python tools/paper_figure_instability.py            # Figures 3 and 4
python tools/paper_figures.py microstructures_mesh  # Figure 17; also porous_setup, sample_set
```

The numbers shown in each figure are written to `figures/preview/fig_<name>.json`.
The remaining figures are schematics drawn by hand.

## Licence

Copyright (C) 2026 Yitian Sun, Siliang He.

This program is free software: you can redistribute it and/or modify it under the terms
of the GNU General Public License as published by the Free Software Foundation, version 3
(`LICENSE`). It is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE.

Parts of `src/tmcore` are adapted from the public code of Manav et al. (2024),
GPL-3.0 (https://gitlab.ethz.ch/compmech/phase-field-fracture-with-pidl): the network
classes and their initialization, the P1 gradients and stresses, the mesh reading, the
material and AT2 model, the displacement ansatz, and the early stopping and epoch loop of
the thermal training; the docstrings of these modules name the adapted functions.

Please cite the article when using the code or the data.

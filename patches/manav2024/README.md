# Stopping-rule switches for the public code of Manav et al. (2024)

This directory holds the changes we made to the public code of

> M. Manav, R. Molinaro, S. Mishra, L. De Lorenzis, Phase-field modeling of fracture with
> physics-informed deep learning, Comput. Methods Appl. Mech. Engrg. 429 (2024) 117104,
> code: https://gitlab.ethz.ch/compmech/phase-field-fracture-with-pidl

to run the paired stopping-rule test of Appendix B of our paper.  Only the changes are
distributed here, as a patch.  The original code and this patch are licensed under the
GNU General Public License v3.0 (`LICENSE` in this directory), as is the rest of this
repository.

## Base version

The patch applies to a snapshot of the `main` branch of the repository above taken on
2024-06-24 (directory layout `LICENSE`, `README.md`, `examples/`, `source/`).  The upstream
commit of that snapshot was not recorded.  If the current `main` differs, check out the
version of that date.

## Applying the patch

```bash
git clone https://gitlab.ethz.ch/compmech/phase-field-fracture-with-pidl.git
cd phase-field-fracture-with-pidl
git apply -p1 /path/to/patches/manav2024/manav2024_stopping.diff
```

The patch changes `examples/Lpanel_initiation/config.py` and `source/{construct_model,
fit, model_train, network, optim}.py` and adds `source/study_overrides.py` and
`source/tm_convergence.py` (a copy of the stopping rule of our solver,
`src/tmcore/solver/convergence.py`, the version used for the article).  The `SENS_shear` example is
not changed and was not used.

SHA-256 of `manav2024_stopping.diff`:
`ae1449f2647f26218b15bcd6617cae858b9771c6d874a8401eda7a53b0ab3838`

## Switches

All changes are controlled by environment variables.  With none of them set, the code
runs as published (checked bitwise on CPU before the study).

| Variable | Meaning |
|---|---|
| `MANAV_N_NETWORKS` | `1`: one network for (u, v, alpha), as in the article; `2`: separate networks for displacement and phase field, the configuration of Appendix A of the article |
| `MANAV_STOP` | `loss`: the published loss-plateau test; `solution`: phase-field fixed-point rule; `ours`: the stopping rule of our paper |
| `MANAV_REL_TOL` | tolerance of the loss-plateau test (published configs: 5e-7; article text: 5e-6) |
| `MANAV_STOP_EVERY` | epochs between two phase-field checks (`solution`, `ours`), default 100 |
| `MANAV_STOP_TOL` | tolerance of the `solution` rule, default 1e-3 |
| `MANAV_MAX_EPOCHS` | epoch cap of a load step (`solution`, `ours`), default 50000 |
| `MANAV_N_STEPS` | run only the first N load steps |
| `MANAV_ALPHA_CONSTRAINT` | phase-field output mapping, `smooth` or `nonsmooth` |
| `MANAV_QUIET`, `MANAV_SAVE_EVERY`, `MANAV_MONITOR_EVERY`, `MANAV_TAG`, `MANAV_EPOCH_CAP`, `MANAV_LBFGS_MAX_ITER` | output, logging and smoke-test controls (see `source/study_overrides.py`) |

The chosen switches are appended to the name of the output directory.

## Runs of Appendix B

L-shaped panel, two networks of 8 x 200, trainable ReLU with initial slope 2.0, seeds
1-8.  The positional arguments of `main.py` are: hidden layers, neurons, seed, activation,
initial slope.  Common settings: `MANAV_QUIET=1 MANAV_SAVE_EVERY=0 MANAV_MONITOR_EVERY=100`.

```bash
SEED=1   # 1 ... 8
# present stopping rule
MANAV_N_NETWORKS=2 MANAV_STOP=ours MANAV_STOP_EVERY=100 MANAV_MAX_EPOCHS=50000 \
  python examples/Lpanel_initiation/main.py 8 200 $SEED TrainableReLU 2.0
# phase-field fixed-point rule (first 36 load steps, to U_p = 0.80)
MANAV_N_NETWORKS=2 MANAV_STOP=solution MANAV_STOP_EVERY=100 MANAV_STOP_TOL=1e-3 \
  MANAV_MAX_EPOCHS=50000 MANAV_N_STEPS=36 \
  python examples/Lpanel_initiation/main.py 8 200 $SEED TrainableReLU 2.0
# loss plateau, tolerance of the published code (5e-7)
MANAV_N_NETWORKS=2 \
  python examples/Lpanel_initiation/main.py 8 200 $SEED TrainableReLU 2.0
# loss plateau, tolerance of the article text (5e-6)
MANAV_N_NETWORKS=2 MANAV_REL_TOL=5e-6 \
  python examples/Lpanel_initiation/main.py 8 200 $SEED TrainableReLU 2.0
```

The one-network configuration of the article (8 x 400, seeds 1-3) is run with
`MANAV_N_NETWORKS=1` and the arguments `8 400 $SEED TrainableReLU 2.0`.

The finite element solution of the same discrete L-panel problem, used as the reference in
Appendix B, is computed by `tools/public_code_fe/fe_reference_lpanel.py` in the main repository
(our own code, GPL-3.0).  The step logs of all runs are in the folder `public_code/` of the data
record of the article.

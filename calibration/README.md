# polfit: Bayesian calibration of electrode kinetics

`polfit` fits the measured polarisation curves (current against potential)
of each phase of a metal surface with a Bayesian model, written in Python
with the PyMC library. The result is a posterior distribution for each
kinetic parameter (Tafel slopes, limiting currents, passive currents,
pinning potentials), ready to be passed to a corrosion model.

This is the basic version: the solver, its numerical checks and an example
with parameters from the literature.

## What the model fits

Each curve is cut into potential windows, and each window is tagged with
the regime it shows. Inside a window one law is fitted to log10|j|
(j in A/m2) against E (V vs SHE):

| regime | law |
|---|---|
| cathodic Tafel + O2 plateau | Koutecky-Levich: 1/j = 1/j_Tafel(E) + 1/j_lim |
| anodic Tafel | log10 j = a0 + E / b_a |
| passive | constant j_pass |
| breakdown | log10 j rises linearly from the breakdown potential, starting at j_pass |

All curves of all materials are fitted at once. The full model, with every
prior, is written out at the top of `polfit/model.py`.

## Why Bayesian

- Every parameter comes with its uncertainty, which a downstream model
  can propagate instead of using one best-fit value.
- Repeated measurements of the same material are kept apart: the cell
  transport (O2 limit) and the surface state (Tafel intercept) get one
  value per replicate, while the material kinetics (slopes) get one value
  per material. Cell-to-cell scatter does not leak into the kinetics.
- Cathodic slopes of different materials are partially pooled: a material
  with a short Tafel window borrows strength from the others.
- The noise is not fitted. It is measured from the scatter between
  replicate curves (`polfit.curves.replicate_sigma`) and fixed in the
  likelihood, so a poor law cannot hide behind a large noise.

## Install

Python 3.13:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On macOS 15 or later with recent Command Line Tools, PyTensor's C
compilation can fail with `ld: library 'd64' not found`. PyTensor passes
the flag `-ld64`, which the new linker no longer accepts. Point PyTensor
at a small wrapper that drops it:

```bash
printf '#!/bin/bash\nargs=(); for a in "$@"; do [ "$a" = "-ld64" ] || args+=("$a"); done\nexec /usr/bin/clang++ "${args[@]}"\n' > ~/clangxx_nold64
chmod +x ~/clangxx_nold64
export PYTENSOR_FLAGS="cxx=$HOME/clangxx_nold64"
```

## Run the example and the tests

```bash
python examples/zinc_synthetic.py     # ~1 min: fit + figure
python tests/test_curves.py           # ~1 s: units, noise estimate, sweep trimming
python tests/test_recovery.py         # ~1 min: parameter recovery
python examples/interval_coverage.py  # ~15 min: interval coverage, 20 datasets
```

The tests also run under `pytest tests` if pytest is installed.

## What the example shows

`polfit/synthetic.py` generates the curves of pure zinc in dilute NaCl
from known kinetics: an anodic Tafel branch (1 A/m2 at -0.758 V vs SHE,
70 mV/dec) and an O2-limited cathodic plateau (0.07 A/m2), with the
sources given in the file. The cathodic activation arm (120 mV/dec,
meeting the plateau at -1.05 V) is assumed, so that its slope can be
recovered. Two replicates per sweep carry the net current with noise of
0.03 decades in log10|j|. Nothing is read from disk: the data are
generated at run time.

The example then runs the full chain: conversion to V vs SHE and A/m2,
noise estimate from the replicates, selection of the fit windows, NUTS
sampling, and comparison of the posterior with the true values.

Fixed seeds (noise 2026, sampler 42) make the run deterministic. Result
(4 chains x 1000 draws, 94 % equal-tailed intervals, all R-hat <= 1.004,
no divergences; z = (posterior mean - true) / posterior sd):

| parameter | meaning | true | posterior mean | 94 % interval | z |
|---|---|---|---|---|---|
| slope_c | cathodic slope, -1/b_c (dec/V) | -8.333 | -8.562 | -9.215 to -7.950 | -0.68 |
| log10_ilim, replicate 1 | O2 limit, log10(A/m2) | -1.155 | -1.155 | -1.164 to -1.145 | 0.04 |
| log10_ilim, replicate 2 | | -1.155 | -1.162 | -1.172 to -1.153 | -1.54 |
| c0_c, replicate 1 | Tafel arm at the mean window potential | -0.064 | -0.052 | -0.140 to 0.042 | 0.26 |
| c0_c, replicate 2 | | -0.064 | -0.011 | -0.099 to 0.084 | 1.10 |
| inv_beta_a | anodic slope, 1/b_a (dec/V) | 14.286 | 14.429 | 14.298 to 14.557 | 2.11 |
| a0_a, replicate 1 | anodic intercept at E = 0 | 10.829 | 10.941 | 10.844 to 11.034 | 2.24 |
| a0_a, replicate 2 | | 10.829 | 10.937 | 10.842 to 11.031 | 2.17 |

The noise estimated from the replicates is 0.032 (anodic) and 0.030
(cathodic) decades, against the 0.03 put in. The figure
`examples/output/zinc_fit.png` shows the curves, the points in the fit,
the posterior-mean laws and the true laws.

In this dataset the anodic slope and its intercepts lie about 2 sd from
the truth, just outside their 94 % intervals. A least-squares line
through the same points gives the same slope, so the noise draw is
unusual and the fit is right. With eight parameters, a correct fit puts
at least one of them outside its 94 % interval in about 40 % of datasets,
so `tests/test_recovery.py` asks instead that every parameter lie within
3.5 sd of the truth (a correct fit fails this in about 0.4 % of
datasets), together with R-hat < 1.01, no divergences and the noise
estimate within 15 %. The interval coverage itself is checked by
`examples/interval_coverage.py`, which repeats the fit on 20 noise
realisations (seeds 2026-2045): the truth lies inside the 94 % interval
in 152 of 160 cases (95 %), with no parameter biased (mean z-score
between -0.39 and +0.40).

The example samples with `target_accept=0.99`. With the library default
of 0.9, NUTS reports some divergences here: with a single material, the
population mean and spread of the cathodic slope are constrained by one
value only, which makes a funnel. The posterior of the kinetic
parameters is the same at both settings.

## Use on your own curves

```python
from polfit.curves import tidy_curves, replicate_sigma
from polfit.model import select_points, build_and_sample, posterior_table

tidy = tidy_curves(raw, area_m2=1e-4, ref="SCE")   # raw: material, pH, scan,
                                                   # replicate, E_V_ref, I_A
sigma = replicate_sigma(tidy)
points = select_points(tidy, windows, sigma)        # windows: one row per
                                                   # fit window and regime
idata, df, labels = build_and_sample(points)
print(posterior_table(idata))
```

`scan` is `anodic` (potential rising) or `cathodic` (falling). A window row
gives material, pH, scan, replicate, regime, E_min_SHE, E_max_SHE and
in_fit. The regimes are `cathodic_tafel`, `jlim_plateau`, `anodic_tafel`,
`passive` and `breakdown`. `labels` maps each parameter index to its
material or replicate.

## Funding and licence

This work was funded by the EU Research Fund for Coal and Steel, project
ALCOAT (grant 101112544).

Licence: to be confirmed by RMIT (not yet licensed for reuse).

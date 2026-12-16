# ALCOAT corrosion model: basic version

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25278563.svg)](https://doi.org/10.5281/zenodo.25278563)

Two codes for modelling the atmospheric corrosion of metals under thin
layers of salt water, developed at RMIT Europe:

- [`fem/`](fem/README.md): a finite element model of a water film or a
  sessile droplet on a metal surface (Nernst-Planck transport of the
  dissolved species, electrode kinetics on the metal, one mixed
  potential), with its numerical checks, a worked example on pure zinc
  and AA1050 aluminium with kinetic parameters from the literature, and
  a first-year damage law.
- [`calibration/`](calibration/README.md): a Bayesian fit of measured
  polarisation curves (current against potential) to electrode-kinetic
  laws, with a synthetic example and a parameter-recovery test.

This is the first, basic release: the solvers, their checks and
examples with literature or synthetic parameters. A second release,
with the parameters fitted in the project, will follow together with
the journal papers that report them.

Each folder has its own README with installation, tests and examples.

## How to cite

Piccardo, S. (2026). ALCOAT corrosion model: basic version (v1.0.0).
Zenodo. https://doi.org/10.5281/zenodo.25278563

## Funding and licence

This work was funded by the EU Research Fund for Coal and Steel, project
ALCOAT (grant 101112544).

Licence: MIT (see LICENSE).

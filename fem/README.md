# Thin-electrolyte corrosion model (finite elements), basic version

A finite element model of atmospheric corrosion under a thin layer of
electrolyte: a water film or a sessile droplet on a metal surface.

This basic version holds the solver, its numerical checks and a worked
example with kinetic parameters from the literature (pure zinc and
AA1050 aluminium). It does not contain any fitted coating parameters.

## What the model is

- **Electrolyte.** 0.5 M NaCl by default. Six transported species
  (Na+, H+, OH-, dissolved O2, Zn2+, Al3+); Cl- follows from
  electroneutrality. Dilute-solution Nernst-Planck transport
  (diffusion and migration, no convection) and charge conservation
  for the electrolyte potential. 2D cross-sections: a planar film or a
  spherical-cap droplet.
- **Electrode kinetics** (`kinetics/laws.py`), as boundary fluxes on
  the metal:
  - anodic dissolution: a Tafel line or a Koutecky-Levich law with a
    plateau (passive or limiting current);
  - oxygen reduction (ORR): either a Tafel law, first order in O2, or
    a potential-independent mass-transfer law j = -4 F k_c c_O2.
  - No limiting current is built into the laws: the O2 field computed
    by the PDE sets it.
- **Mixed potential.** One scalar unknown, the metal potential E_m, is
  solved together with the fields. A global condition, zero net
  Faradaic current over all metal surfaces, closes the system (the
  free-corrosion or galvanic-couple potential).
- **Oxygen supply.** A mass-transfer (Robin) condition at the
  air-electrolyte interface: gas-side conductance for a droplet, a
  large Biot number for a film.
- **Time.** Backward Euler from a uniform, freshly wetted state to the
  plateau of the O2 field; the plateau is the reported state.
- **Numerics.** FEniCSx/dolfinx 0.11, gmsh meshes graded towards the
  metal and refined at phase junctions and contact lines, CG or DG
  elements, monolithic Newton with continuation (scifem, MUMPS).

## Scope limits

- No precipitation of corrosion products: computed pH and ion
  products are diagnostics, nothing is removed from solution.
- No evaporation: the droplet and the film keep their shape and volume.
- One binary salt (NaCl) at fixed concentration; isothermal (RT/F and
  diffusivities at 25 C; air-saturated O2 0.25 mol/m3 at 0.5 M, scaled
  with NaCl by a Setschenow law); activities equal to concentrations;
  no hydrolysis of Zn2+ or Al3+; no carbonate chemistry.
- ORR is the only cathodic reaction (no hydrogen evolution).
- No metal loss or moving boundaries; 2D only (currents per metre of
  out-of-plane length).
- The potential is referenced to the electrolyte at one pinned node;
  at 0.5 M the potential varies by ~0.1 mV across a droplet, much more
  in dilute electrolytes.

## Install

```bash
conda env create -f environment.yml
conda activate fem-basic
```

All commands below run from this folder. On macOS, if MPI start-up
hangs or prints network warnings, export
`FI_PROVIDER=sockets FI_TCP_IFACE=lo0` (the drivers set these when
absent).

## Numerical checks

```bash
python3 tests/test_kinetics_0d.py     # kinetic laws in 0D, ~2 s
python3 tests/test_droplet_march.py   # time marcher stop rule, ~2 s
python3 check_forms.py                # UFL analysis + FFCx compile, MMS forms
python3 check_faradaic.py             # FFCx compile, Faradaic forms
python3 tests/test_mms.py             # convergence study, ~2 min
python3 -m doctest damage/first_year.py
```

`tests/test_mms.py` solves the full 7-field system with a manufactured
solution on the unit square and checks the observed L2 convergence
order on the finest mesh pair (gate: >= p + 0.9 for the potential,
>= p + 0.5 for every concentration). Observed orders on the finest
pair: 1.98-2.00 (p = 1) and 2.99-3.07 (p = 2) for both CG and DG.

## Worked example: zinc and AA1050 (literature parameters)

`kinetics/params_ref_values.py` lists every kinetic value with its
source (DOI) and marks the assumed ones `[ASSUMED]`.

```bash
# free corrosion of zinc and AA1050 under a 5 um film of 0.5 M NaCl
python3 cases/refmetal.py --metal Zn     --geom film    --h_um 5 --cNaCl 500
python3 cases/refmetal.py --metal AA1050 --geom film    --h_um 5 --cNaCl 500
# zinc under a 1.15 mm droplet of 10 mM NaCl
python3 cases/refmetal.py --metal Zn     --geom droplet --Rd_mm 1.15 --cNaCl 10
```

Each run prints the potential and current at every time step and the
plateau result. Meshes go to `runs/meshes/` (set `FEM_RUNS` to write
elsewhere); add `--out file.csv` to save the result table.

## Regression anchors

Free corrosion with the literature parameters (central values), a
closed 5 um film over 1 mm of metal, or a droplet of contact radius
1.15 mm and contact angle 43.6 deg. E is the corrosion potential (V vs
SHE); I is the anodic current per metre of out-of-plane depth (A/m);
j is I divided by the wetted length (A/m2).

| case | NaCl | E (V SHE) | I (A/m) | j (A/m2) | time steps |
|---|---|---|---|---|---|
| zinc, 5 um film | 0.5 M | -0.6985847777131229 | 0.016526184590664548 | 16.53 | 5 |
| AA1050, 5 um film | 0.5 M | -0.4319007764651508 | 0.00015854552965225818 | 0.1585 | 5 |
| zinc, 1.15 mm droplet | 10 mM | -0.6386549728618739 | 0.0033276195959792278 | 1.447 | 40 |

`python3 tests/test_anchors.py` reruns the three cases (about 1 to 3
minutes each, one at a time) and compares all digits; with pytest it
runs only when `FEM_SLOW=1` is set. The values are bit-exact on the
stack of `environment.yml` (macOS arm64). Bit-exactness is not
expected on another platform or BLAS build: set `FEM_ANCHOR_RTOL`
(default 1e-12) to the relative tolerance you accept.

## Damage law (first-year loss)

`damage/first_year.py` turns a fresh-surface loss A into a first-year
loss with a product layer, L1 = Lp ln(1 + A/Lp) (Giessgen et al.,
Materials and Corrosion 70 (2019) 2247, Eq. 16):

```python
from damage.first_year import first_year_loss
first_year_loss(A=10.0, Lp=1.9)   # g/m2 -> 3.49 g/m2
```

## Layout

```
core/        transport weak forms, unit scaling, tags, output, paths
kinetics/    kinetic laws and the literature reference-metal parameters
geometry/    gmsh mesh builders (film, droplet)
cases/       solver core (galvanic.py), time marcher (droplet.py),
             reference-metal driver (refmetal.py)
damage/      first-year loss law
tests/       numerical checks and regression anchors
```

## Acknowledgement and licence

This work was funded by the EU Research Fund for Coal and Steel, project ALCOAT (grant 101112544).

Licence: to be confirmed by RMIT (not yet licensed for reuse).

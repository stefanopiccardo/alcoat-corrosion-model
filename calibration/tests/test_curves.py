"""Checks of the curve processing (no sampling, ~1 s).

    python tests/test_curves.py      (or: pytest tests)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polfit.curves import replicate_sigma, tidy_curves, trim_main_sweep  # noqa: E402
from polfit.units import diffusion_layer_from_jlim, to_she  # noqa: E402


def test_units():
    # -0.500 V vs SCE is -0.259 V vs SHE; 2e-5 A on 1 cm2 is 0.2 A/m2
    raw = pd.DataFrame(dict(material="X", pH=7, scan="anodic", replicate=1,
                            E_V_ref=[-0.500], I_A=[2e-5]))
    t = tidy_curves(raw, area_m2=1e-4, ref="SCE")
    assert abs(t["E_V_SHE"].iloc[0] - (-0.259)) < 1e-12
    assert abs(t["j_A_m2"].iloc[0] - 0.2) < 1e-12
    assert abs(t["log10_absj"].iloc[0] - np.log10(0.2)) < 1e-12
    assert abs(to_she(0.0, "AgAgCl_sat") - 0.197) < 1e-12
    # 0.07 A/m2 O2 limit -> delta = 4*96485*2.2e-9*0.24/0.07 = 2.91e-3 m
    assert abs(diffusion_layer_from_jlim(0.07) - 4 * 96485 * 2.2e-9 * 0.24 / 0.07) < 1e-15


def test_replicate_sigma_recovers_noise():
    # two replicates of one straight line with independent noise of sd 0.05:
    # the estimate must return 0.05 within its sampling error (~3 % for
    # ~1000 points; the bound below is 4 standard errors)
    rng = np.random.default_rng(1)
    E = np.arange(-1.0, 0.0, 0.001)
    rows = [pd.DataFrame(dict(material="X", pH=7, scan="anodic", replicate=r,
                              E_V_SHE=E, log10_absj=5 * E + rng.normal(0, 0.05, E.size)))
            for r in (1, 2)]
    s = replicate_sigma(pd.concat(rows, ignore_index=True))
    assert abs(s["sigma_log10j"].iloc[0] / 0.05 - 1) < 0.09


def test_trim_main_sweep():
    # anodic sweep up to 0.1 V, then a 30-point tail sweeping back in 5 mV
    # steps (reversals below the 2 mV tolerance would be kept)
    E = np.r_[np.linspace(0, 0.1, 100), 0.1 - 0.005 * np.arange(1, 31)]
    g = pd.DataFrame(dict(E_V_SHE=E))
    out, frac = trim_main_sweep(g, "anodic")
    assert len(out) == 100 and abs(frac - 30 / 130) < 1e-12


if __name__ == "__main__":
    for f in (test_units, test_replicate_sigma_recovers_noise, test_trim_main_sweep):
        f()
        print(f"{f.__name__}: ok")

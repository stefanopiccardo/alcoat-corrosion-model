"""Polarisation curves: conversion to internal units, sweep checks and the
replicate-noise estimate that fixes the likelihood width.

Raw curve table (one row per measured point), columns:
  material, pH, scan ('anodic' = E rising, 'cathodic' = E falling),
  replicate, E_V_ref (V vs the reference electrode), I_A (A).
The branch is set by the scan type, not by the sign of the current.
"""
import numpy as np
import pandas as pd

from .units import OCP_EXCLUSION_V, to_she


def tidy_curves(df, area_m2, ref="SCE"):
    """Add E_V_SHE, current density j_A_m2, log10_absj, sign and branch."""
    out = df.copy()
    out["E_V_SHE"] = to_she(out["E_V_ref"], ref)
    out["j_A_m2"] = out["I_A"] / area_m2
    out["log10_absj"] = np.log10(np.abs(out["j_A_m2"]).clip(lower=1e-12))
    out["sign"] = np.sign(out["j_A_m2"]).astype(int)
    out["branch"] = out["scan"]
    return out


def check_sweep_direction(tidy):
    """Anodic scans must sweep up in E, cathodic scans down.
    Returns the curves that violate this (empty = all good)."""
    bad = []
    for key, g in tidy.groupby(["material", "pH", "scan", "replicate"]):
        d = np.median(np.diff(g["E_V_SHE"].to_numpy()))
        if (key[2] == "anodic" and d < 0) or (key[2] == "cathodic" and d > 0):
            bad.append({"material": key[0], "pH": key[1], "scan": key[2],
                        "replicate": key[3], "median_dE": d})
    return pd.DataFrame(bad)


def _ocp_estimate(grp):
    """E at minimum |j|: proxy for the zero crossing of one scan."""
    return grp.loc[grp["log10_absj"].idxmin(), "E_V_SHE"]


def trim_main_sweep(g, scan, tol=0.002):
    """Keep the longest contiguous run (in row order) where E moves in the
    expected sweep direction, tolerating reversals smaller than tol (V).
    Removes end-of-scan oscillations that corrupt sorted-by-E processing.
    Returns (trimmed_df, discarded_fraction)."""
    E = g["E_V_SHE"].to_numpy()
    if len(E) < 3:
        return g, 0.0
    sgn = 1.0 if scan == "anodic" else -1.0
    ok = np.diff(E) * sgn > -tol
    best, start = (0, 0), 0
    for i, v in enumerate(ok):
        if not v:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = i + 1
    if len(ok) - start > best[1] - best[0]:
        best = (start, len(ok))
    i0, i1 = best
    out = g.iloc[i0:i1 + 1]
    return out, 1.0 - len(out) / len(E)


def replicate_sigma(tidy, keys=("material", "pH", "scan")):
    """Noise of log10|j| for one replicate, per (material, pH, scan).

    Replicate 2 is interpolated onto replicate 1's potential grid over the
    common E range, points within OCP_EXCLUSION_V of either scan's OCP are
    dropped, and sigma = std(r1 - r2) / sqrt(2): the difference of two
    independent replicates has twice the single-curve variance.
    """
    rows = []
    for gkey, grp in tidy.groupby(list(keys)):
        scan = gkey[list(keys).index("scan")] if "scan" in keys else "anodic"
        reps = sorted(grp["replicate"].unique())
        if len(reps) < 2:
            continue
        r1, _ = trim_main_sweep(grp[grp["replicate"] == reps[0]], scan)
        r2, _ = trim_main_sweep(grp[grp["replicate"] == reps[1]], scan)
        r1 = r1.sort_values("E_V_SHE")
        r2 = r2.sort_values("E_V_SHE")
        if len(r1) < 5 or len(r2) < 5:
            continue
        lo = max(r1["E_V_SHE"].min(), r2["E_V_SHE"].min())
        hi = min(r1["E_V_SHE"].max(), r2["E_V_SHE"].max())
        m1 = r1[(r1["E_V_SHE"] >= lo) & (r1["E_V_SHE"] <= hi)]
        if len(m1) < 5:
            continue
        ocp1, ocp2 = _ocp_estimate(r1), _ocp_estimate(r2)
        keep = (np.abs(m1["E_V_SHE"] - ocp1) > OCP_EXCLUSION_V) & \
               (np.abs(m1["E_V_SHE"] - ocp2) > OCP_EXCLUSION_V)
        m1 = m1[keep]
        if len(m1) < 5:
            continue
        s2 = np.interp(m1["E_V_SHE"], r2["E_V_SHE"], r2["log10_absj"])
        d = m1["log10_absj"].to_numpy() - s2
        rows.append({**dict(zip(keys, gkey)),
                     "n_points": len(d),
                     "sigma_log10j": float(np.std(d, ddof=1) / np.sqrt(2))})
    return pd.DataFrame(rows)

"""Synthetic polarisation curves from known kinetics, and the
parameter-recovery check: fit them and compare the posterior with the truth.

Illustrative system: pure zinc in dilute (0.1 M) NaCl.
  Anodic Tafel branch: j = 1.0 A/m2 at -0.758 V vs SHE, b_a = 70 mV/dec.
    Jang, Ooi, Tada 2024, Electrochemistry, doi:10.5796/electrochemistry.24-00061,
    Fig. 7(b) (read from the figure: +-0.02 V, factor ~3 in j);
    b_a: Kucharek et al. 2025, Molecules 30, 3648,
    doi:10.3390/molecules30173648, Table 1 (69 mV/dec).
  Cathodic O2 diffusion plateau: 0.07 A/m2, inside the 0.04-0.10 A/m2
    measured in quiescent NaCl by Hariyanti et al. 2012, Electrochemistry 80,
    218, doi:10.5796/electrochemistry.80.218, Fig. 2(b).
  Cathodic activation arm: b_c = 120 mV/dec, meeting the plateau at
    -1.05 V vs SHE. ASSUMED for the example, so that the arm is visible
    below the corrosion potential and its slope can be recovered.

The curves carry the NET current (anodic minus cathodic), as a real
potentiostat records it, with multiplicative noise (Gaussian in log10|j|).
"""
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .units import REF_TO_SHE

ZINC = dict(E_a_ref=-0.758, j_a_ref=1.0, b_a=0.070,   # anodic Tafel
            j_lim=0.07, b_c=0.120, E_knee=-1.05)       # cathodic KL

# Fit windows (V vs SHE). Their inner ends keep the opposite branch below
# 0.005 decades of log10|j| (checked by max_branch_bias).
CATHODIC_WINDOWS = [("jlim_plateau", -1.35, -1.10),
                    ("cathodic_tafel", -1.10, -1.015)]
ANODIC_WINDOWS = [("anodic_tafel", -0.82, -0.65)]


def anodic_j(E, p):
    return p["j_a_ref"] * 10.0 ** ((E - p["E_a_ref"]) / p["b_a"])


def cathodic_j(E, p):
    """Koutecky-Levich: 1/j = 1/j_activation + 1/j_lim (magnitude)."""
    j_act = p["j_lim"] * 10.0 ** (-(E - p["E_knee"]) / p["b_c"])
    return 1.0 / (1.0 / j_act + 1.0 / p["j_lim"])


def net_j(E, p):
    return anodic_j(E, p) - cathodic_j(E, p)


def corrosion_potential(p):
    return brentq(lambda E: net_j(E, p), -1.5, 0.0)


def make_curves(p=ZINC, material="Zn", pH=7, n_rep=2, noise_sd=0.03,
                seed=2026, area_m2=1e-4, ref="SCE", step=0.001,
                cathodic_end=-1.35, anodic_end=-0.65, start_offset=0.03):
    """Raw curve table in instrument units (E vs `ref`, current in A).
    Each scan starts `start_offset` V on the far side of E_corr."""
    rng = np.random.default_rng(seed)
    ecorr = corrosion_potential(p)
    sweeps = {"anodic": np.arange(ecorr - start_offset, anodic_end + step / 2, step),
              "cathodic": np.arange(ecorr + start_offset, cathodic_end - step / 2, -step)}
    rows = []
    for scan, E in sweeps.items():
        for r in range(1, n_rep + 1):
            j = net_j(E, p) * 10.0 ** rng.normal(0.0, noise_sd, E.size)
            rows.append(pd.DataFrame({
                "material": material, "pH": pH, "scan": scan, "replicate": r,
                "E_V_ref": E - REF_TO_SHE[ref], "I_A": j * area_m2}))
    return pd.concat(rows, ignore_index=True)


def make_windows(material="Zn", pH=7, n_rep=2):
    rows = []
    for scan, wins in (("cathodic", CATHODIC_WINDOWS), ("anodic", ANODIC_WINDOWS)):
        for r in range(1, n_rep + 1):
            for regime, lo, hi in wins:
                rows.append(dict(material=material, pH=pH, scan=scan,
                                 replicate=r, regime=regime, E_min_SHE=lo,
                                 E_max_SHE=hi, in_fit=True))
    return pd.DataFrame(rows)


def max_branch_bias(p=ZINC):
    """Largest |log10(net/own branch)| inside the windows: the error made by
    fitting one branch to the net current."""
    out = 0.0
    for wins, own in ((CATHODIC_WINDOWS, cathodic_j), (ANODIC_WINDOWS, anodic_j)):
        for _, lo, hi in wins:
            E = np.linspace(lo, hi, 200)
            out = max(out, float(np.max(np.abs(
                np.log10(np.abs(net_j(E, p))) - np.log10(own(E, p))))))
    return out


def true_values(df, labels, p=ZINC):
    """Model parameters implied by p, keyed like the posterior summary.
    df, labels: as returned by model.build_and_sample."""
    t = {}
    for i, _ in enumerate(labels["mats"]):
        t[f"slope_c[{i}]"] = -1.0 / p["b_c"]
    sub_c = df[df["scan"] == "cathodic"]
    for i, rep in enumerate(labels["creps"]):
        e_bar = sub_c[(sub_c["material"] == rep.split("_pH")[0]) &
                      (sub_c["pH"] == int(rep.split("_pH")[1].split("_")[0]))
                      ]["E_V_SHE"].mean()
        t[f"c0_c[{i}]"] = np.log10(p["j_lim"]) - (e_bar - p["E_knee"]) / p["b_c"]
        t[f"log10_ilim[{i}]"] = np.log10(p["j_lim"])
    for i, _ in enumerate(labels["btmats"]):
        t[f"inv_beta_a[{i}]"] = 1.0 / p["b_a"]
    for i, _ in enumerate(labels["btreps"]):
        t[f"a0_a[{i}]"] = np.log10(p["j_a_ref"]) - p["E_a_ref"] / p["b_a"]
    return t


def recovery_run(draws=1000, tune=1000, chains=4, seed=42, noise_seed=2026,
                 noise_sd=0.03, ci_prob=0.94, target_accept=0.99):
    """Generate -> convert -> noise estimate -> fit -> compare with truth.
    Returns (table, info): one row per checked parameter."""
    from .curves import check_sweep_direction, replicate_sigma, tidy_curves
    from .model import build_and_sample, select_points, posterior_table

    area = 1e-4
    raw = make_curves(noise_sd=noise_sd, seed=noise_seed, area_m2=area)
    tidy = tidy_curves(raw, area_m2=area, ref="SCE")
    sig = replicate_sigma(tidy)
    points = select_points(tidy, make_windows(), sig)
    idata, df, labels = build_and_sample(points, draws=draws, tune=tune,
                                         chains=chains, seed=seed,
                                         target_accept=target_accept)
    summ = posterior_table(idata, ci_prob=ci_prob)
    lo, hi = f"eti{round(ci_prob * 100)}_lb", f"eti{round(ci_prob * 100)}_ub"
    rows = []
    for name, true in true_values(df, labels).items():
        s = summ.loc[name]
        rows.append(dict(parameter=name, true=true, mean=s["mean"], sd=s["sd"],
                         ci_low=s[lo], ci_high=s[hi], r_hat=s["r_hat"],
                         inside=bool(s[lo] <= true <= s[hi])))
    info = dict(sweep_errors=len(check_sweep_direction(tidy)),
                sigma=sig, noise_sd=noise_sd, branch_bias=max_branch_bias(),
                ecorr=corrosion_potential(ZINC), n_points=len(points),
                max_r_hat=float(summ["r_hat"].max()),
                divergences=int(idata.sample_stats["diverging"].values.sum()),
                labels=labels, summary=summ, idata=idata, tidy=tidy,
                points=df)
    return pd.DataFrame(rows), info

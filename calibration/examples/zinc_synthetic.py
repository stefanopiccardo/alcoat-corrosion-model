"""Worked example: fit synthetic zinc polarisation curves and check that the
posterior recovers the kinetics they were generated from.

    python examples/zinc_synthetic.py        # ~30 s

Prints the noise estimate and the recovery table, and writes
examples/output/zinc_fit.png.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from polfit.model import CATH_REGIMES, LN10  # noqa: E402
from polfit.synthetic import (ANODIC_WINDOWS, CATHODIC_WINDOWS, ZINC,  # noqa: E402
                              anodic_j, cathodic_j, recovery_run)


def main():
    table, info = recovery_run()
    print(f"corrosion potential of the synthetic zinc: {info['ecorr']:.3f} V vs SHE")
    print(f"replicate noise estimate (true sd {info['noise_sd']}):")
    print(info["sigma"].to_string(index=False))
    print(f"points in the fit: {info['n_points']}; divergences: "
          f"{info['divergences']}; max R-hat: {info['max_r_hat']:.4f}")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    post = info["idata"].posterior

    def pmean(v):
        return post[v].mean(("chain", "draw")).values

    pts, tidy = info["points"], info["tidy"]
    e_bar = pts[pts["regime"].isin(CATH_REGIMES)]["E_V_SHE"].mean()
    Ec = np.linspace(min(w[1] for w in CATHODIC_WINDOWS),
                     max(w[2] for w in CATHODIC_WINDOWS), 200)
    Ea = np.linspace(ANODIC_WINDOWS[0][1], ANODIC_WINDOWS[0][2], 200)
    lt = pmean("c0_c")[0] + pmean("slope_c")[0] * (Ec - e_bar)
    fit_c = -np.logaddexp(-lt * LN10, -pmean("log10_ilim")[0] * LN10) / LN10
    fit_a = pmean("a0_a")[0] + pmean("inv_beta_a")[0] * Ea

    fig, ax = plt.subplots(figsize=(5, 3.8))
    for scan, colour in (("anodic", "C3"), ("cathodic", "C0")):
        g = tidy[tidy["scan"] == scan]
        ax.plot(g["E_V_SHE"], g["log10_absj"], ".", ms=1, color=colour,
                alpha=0.3, label=f"{scan} sweeps (2 replicates)")
    ax.plot(pts["E_V_SHE"], pts["log10_absj"], "o", ms=2, mfc="none",
            color="0.3", label="points in the fit")
    ax.plot(Ec, fit_c, "k-", lw=1.5, label="posterior mean, replicate 1")
    ax.plot(Ea, fit_a, "k-", lw=1.5)
    ax.plot(Ec, np.log10(cathodic_j(Ec, ZINC)), "y--", lw=1.2, label="true laws")
    ax.plot(Ea, np.log10(anodic_j(Ea, ZINC)), "y--", lw=1.2)
    ax.set_ylim(-4.0, 2.5)   # the point nearest E_corr has |j| ~ 0
    ax.set_xlabel("E vs SHE [V]")
    ax.set_ylabel(r"log$_{10}$|j| [A m$^{-2}$]")
    ax.legend(fontsize=7, markerscale=3)
    ax.grid(alpha=0.3)
    out = ROOT / "examples" / "output"
    out.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / "zinc_fit.png", dpi=150)
    print(f"figure: {out / 'zinc_fit.png'}")


if __name__ == "__main__":
    main()

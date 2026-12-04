"""tests/test_kinetics_0d.py — kinetic laws in 0D, NO dolfinx needed.

Run anywhere with numpy + scipy: python3 tests/test_kinetics_0d.py
(or pytest). Uses the literature reference-metal parameters of
kinetics/params_ref.py. Facts tested:
  1. O2 limiting current density of a stagnant film, against the
     hand formula 4 F D c / delta
  2. the KL anodic law has its knee at the pin: j_a(E_pin) = j_pin/2
  3. the zinc law is a Tafel line through its literature anchor
     (1 A/m2, b_a = 70 mV/dec), shifted with NaCl as in Okada 2011
  4. zinc coupled to an O2-limited steel cathode: E - E_ref equals
     b_a log10(j_demand / j_ref), and dE/dlog10(I) = b_a
  5. the net current G(E) is nondecreasing with a unique root
  6. Setschenow O2 solubility, anchored at 0.5 M
  7. closed-form two-electrode couple with ohmic drop vs an
     independent numerical solve
"""
import sys, os
_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, _root)
sys.path.insert(0, os.path.join(_root, "kinetics"))
import numpy as np
from scipy.optimize import brentq, fsolve
import laws
from kinetics import params_ref as PR

# 0D capped-Tafel steel fixture [ASSUMED]: Tafel ORR capped at the O2
# limiting current; at zinc potentials it always sits on the cap.
STEEL_TAFEL_0D = {"j0": 1.0e-2, "E_ref": 0.0, "s_c": -1.0 / 0.15,
                  "c_ref": 0.25}
AREA_RATIO = 10.0          # anode : steel area [ASSUMED]
ZN = PR.spec("Zn", "central", 500.0)["anodic"]
B_ZN = 0.070               # V/dec [LIT, params_ref_values.ZN]
E_REF_ZN_05M = -0.758 - 0.037 * np.log10(0.5 / 0.1)    # V SHE


def couple(th, delta):
    jlim = laws.j_lim_O2(delta)

    def G(E):
        jc = min(-laws.j_cathodic(E, 0.25, STEEL_TAFEL_0D), jlim)
        return AREA_RATIO * laws.j_anodic(E, th) - jc
    return brentq(G, -1.2, -0.3, xtol=1e-12)


def test_ilim():
    hand = 4 * 96485.33212 * 2.0e-9 * 0.25 / 0.3e-3     # A/m2
    assert abs(laws.j_lim_O2(0.3e-3) - hand) < 1e-12, laws.j_lim_O2(0.3e-3)
    assert abs(hand - 0.6432) < 1e-4, hand


def test_kl_knee():
    th = PR._passive_anodic(-0.5, 4e-3, 0.020)
    assert abs(laws.j_anodic(-0.5, th) - 4e-3) < 1e-15
    # far above the knee: flat plateau at 2 j_pass ... approached from below
    assert abs(laws.j_anodic(0.0, th) / 8e-3 - 1.0) < 1e-9


def test_zinc_tafel_line():
    assert abs(ZN["b_rise"] - B_ZN) < 1e-15
    j = laws.j_anodic(E_REF_ZN_05M, ZN)
    assert abs(j - 1.0) < 2e-5, j            # pin 5 decades above
    E1, E2 = E_REF_ZN_05M - 0.10, E_REF_ZN_05M - 0.05
    slope = (np.log10(laws.j_anodic(E2, ZN))
             - np.log10(laws.j_anodic(E1, ZN))) / (E2 - E1)
    assert abs(slope - 1.0 / B_ZN) < 1e-3, slope


def test_couple_offset():
    for delta in (0.1e-3, 0.3e-3, 0.5e-3):
        jd = laws.j_lim_O2(delta) / AREA_RATIO
        dE = couple(ZN, delta) - E_REF_ZN_05M
        pred = B_ZN * np.log10(jd / 1.0)
        assert abs(dE - pred) < 1e-4, (delta, dE, pred)


def test_pinning_slope():
    E1, E2 = couple(ZN, 0.3e-3), couple(ZN, 0.1e-3)
    slope = (E2 - E1) / np.log10(3.0)
    assert abs(slope - B_ZN) < 1e-4, slope


def test_monotone_unique_root():
    jlim = laws.j_lim_O2(0.3e-3)
    Es = np.linspace(-1.2, -0.3, 400)
    Gs = np.array([AREA_RATIO * laws.j_anodic(E, ZN)
                   - min(-laws.j_cathodic(E, 0.25, STEEL_TAFEL_0D), jlim)
                   for E in Es])
    assert np.all(np.diff(Gs) >= 0)
    assert np.count_nonzero(np.diff(np.sign(Gs))) == 1


def test_setschenow():
    # anchored EXACTLY at the 0.5 M reference point ...
    assert laws.c_o2_sat(500.0) == laws.C_O2_SAT
    # ... and Weisenberger-Schumpe values elsewhere (mol/m^3).
    expected = {1.0: 0.29570, 3.0: 0.29550, 10.0: 0.29480,
                50.0: 0.29086, 150.0: 0.28124,
                2300.0: 0.13645, 4900.0: 0.05690}
    for c, v in expected.items():
        got = laws.c_o2_sat(c)
        assert abs(got - v) < 2e-4, (c, got, v)


def test_verifyA_closed_form():
    ka = kc = 10.0; Ea, Ec = -0.70, -0.30; L = 1e-2; kap = 5.5
    i_ex = -(Ea - Ec) / (1 / ka + 1 / kc + L / kap)

    def sysm(v):
        Em, i = v
        return [ka * (Em - i * L / (2 * kap) - Ea) - i,
                kc * (Em + i * L / (2 * kap) - Ec) + i]
    Em, i = fsolve(sysm, [-0.5, 0.0], xtol=1e-14)
    Em_ex = Ea + i_ex / ka + i_ex * L / (2 * kap)
    assert abs(Em - Em_ex) < 1e-9 and abs(i - i_ex) < 1e-9


if __name__ == "__main__":
    for f in (test_ilim, test_kl_knee, test_zinc_tafel_line,
              test_couple_offset, test_pinning_slope,
              test_monotone_unique_root, test_setschenow,
              test_verifyA_closed_form):
        f(); print(f.__name__, "OK")

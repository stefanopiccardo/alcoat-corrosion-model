"""kinetics/laws.py — electrode kinetic laws.

PHYSICAL units throughout: E in V vs SHE, j in A/m^2, c in mol/m^3.
The hatted/nondimensional adaptation happens in core/config.py, never
here. Dual backend: pass m=numpy (default) or m=ufl for use inside
forms (10**x written as exp(x ln10)).

Anodic law, unified Koutecky-Levich form:
    j_rise = j_pin * 10^((E - E_pin)/b_rise)     (b_rise in V/dec)
    j_plat = j_pin * 10^(s_pl * (E - E_pin))     (s_pl in dec/V)
    j_a    = (1/j_rise + 1/j_plat)^-1            (KL reciprocal sum)
Knee signature: j_a(E_pin) = j_pin/2 (a -0.301 dec offset at the pin).
A plain Tafel line is the special case s_pl = 0 with the pin placed far
above the operating range (kinetics/params_ref._tafel_anodic).

Cathodic (oxygen reduction, ORR), two forms:
    j_c = -j0 * (c_O2/c_ref) * 10^(s_c*(E - E_ref)),  s_c < 0 in dec/V
          (Tafel, first order in O2), or
    j_c = -4 F k_c c_O2
          (potential-independent first-order mass transfer).
The O2 diffusion limit is NOT built into either law: the PDE resolves
the O2 transport, so the limiting current emerges from the field.
"""
import numpy as _np

LN10 = 2.302585092994046
F = 96485.33212      # C/mol
D_O2 = 2.0e-9        # m^2/s   [LIT]
C_O2_SAT = 0.25      # mol/m^3 [LIT, air-saturated, AT 0.5 M NaCl]

# Setschenow salting-out of O2 in NaCl, 25 C:
#   log10[c_O2(0)/c_O2(c)] = K_s * c_molar
# K_s = h_Na+ + h_Cl- + h_O2 = 0.1143 + 0.0318 + 0.0 L/mol
# [LIT, Weisenberger & Schumpe 1996 ion/gas contributions].
K_SETSCH_NACL = 0.1461   # L/mol [LIT]


def c_o2_sat(cNaCl):
    """Air-saturated O2 concentration vs NaCl (mol/m^3 in, mol/m^3
    out), ANCHORED at the model's 0.5 M reference point (C_O2_SAT),
    NOT at pure water.

    Re-basing to the literature pure-water value (0.258 mol/m^3 ->
    0.218 at 0.5 M via Setschenow) would move every regression anchor.
    The ~15% absolute-scale difference from the pure-water literature
    is therefore a stated scale uncertainty on absolute currents (the
    droplet Robin cap consumes absolute C_O2); it cancels in rankings.
    Solubility only: D_O2/viscosity shifts at high molality are NOT
    corrected, so results above ~1-2 M are exploratory."""
    return C_O2_SAT * 10.0 ** (-K_SETSCH_NACL * (cNaCl - 500.0)
                               / 1000.0)


def _pow10(x, m):
    return m.exp(LN10 * x)


def j_anodic(E, th, m=_np):
    """Unified KL anodic law (see module docstring).
    th: dict with E_pin (V SHE), log10_jpin (A/m^2), b_rise (V/dec),
    s_pl (dec/V)."""
    jpin = _pow10(th["log10_jpin"], m)
    jr = jpin * _pow10((E - th["E_pin"]) / th["b_rise"], m)
    jp = jpin * _pow10(th["s_pl"] * (E - th["E_pin"]), m)
    return 1.0 / (1.0 / jr + 1.0 / jp)

def j_cathodic_mt(c_o2, th, m=_np):
    # Mass-transfer-controlled ORR: first-order in O2, no Tafel term.
    # The limiting current emerges when the PDE depletes c_o2 at the
    # surface.
    return -4.0 * F * th["k_c"] * c_o2


def j_cathodic(E, c_o2, th, m=_np):
    """Transport-stripped Tafel ORR. th: j0 (A/m^2 at E_ref and
    c_ref), E_ref (V SHE), s_c (dec/V, negative), c_ref (mol/m^3).

    The O2 diffusion limit is INTENTIONALLY absent: the PDE resolves
    the O2 transport, so DO NOT add an i_lim cap here (a 0D model
    would need one); the limit emerges from the O2 boundary layer."""
    return -th["j0"] * (c_o2 / th["c_ref"]) \
        * _pow10(th["s_c"] * (E - th["E_ref"]), m)


def j_lim_O2(delta, c_o2=C_O2_SAT):
    """O2 transport-limited current density magnitude for a stagnant
    film of thickness delta (0D reference only; the PDE resolves this)."""
    return 4.0 * F * D_O2 * c_o2 / delta
"""kinetics/params_ref.py -- REFERENCE-METAL kinetics (pure Zn, AA1050)
for cases/refmetal.py and the worked examples.

Every number is [LIT] with its DOI in params_ref_values.py, or
[ASSUMED] where the literature gives a span and a central value had to
be chosen.

Law forms (kinetics/laws.py):
  anodic   j_a = KL(E; E_pin, log10_jpin, b_rise, s_pl)
           - Tafel branch only: E_pin far anodic, s_pl = 0 -> j_rise
             dominates over the whole relevant range, i.e. a plain
             Tafel line j = jpin 10^((E - E_pin)/b_a);
           - passive: s_pl = 0 gives a FLAT plateau at jpin above
             E_pin (knee j_pin/2 at E_pin), Tafel branch below.
  cathodic j_c = -j0 (c_O2/c_ref) 10^(s_c (E - E_ref))   (laws.j_cathodic)
           or   -4F k_c c_O2                              (laws.j_cathodic_mt)
Potentials V SHE, currents A/m2, c_ref = 0.25 mol/m3 (air-sat, 0.5 M).
"""
import math

C_REF = 0.25          # mol/m3, the model's air-saturated O2 at 0.5 M


def _tafel_anodic(E_ref, j_ref, b_a_V, decades=5.0):
    """Plain anodic Tafel line through (E_ref, j_ref) as a KL dict: pin
    `decades` above j_ref (E_pin = E_ref + decades*b_a), flat plateau
    (s_pl = 0) beyond it, never reached in practice. The pin offset is
    kept PROPORTIONAL to b_a on purpose: galvanic._brise multiplies
    b_rise by up to 4 during the continuation, and a pin 1 V away gives
    j(E_ref) ~ 10^35 A/m2 at the b x4 stage (Newton diverges). With 5
    decades the b x4 stage overshoots by 10^3.75 only; at b x1 the law
    is the exact Tafel line."""
    E_pin = E_ref + decades * b_a_V
    return {"E_pin": E_pin, "log10_jpin": math.log10(j_ref) + decades,
            "b_rise": b_a_V, "s_pl": 0.0}


def _passive_anodic(E_knee, j_pass, b_a_V):
    """Passive plateau at j_pass above E_knee (KL knee = j_pin/2)."""
    return {"E_pin": E_knee, "log10_jpin": math.log10(2.0 * j_pass),
            "b_rise": b_a_V, "s_pl": 0.0}


def _tafel_cathodic(E_ref, j_ref, b_c_V):
    """ORR Tafel through (E_ref, |j_ref|) at c_ref; b_c > 0 in V/dec."""
    return {"j0": j_ref, "E_ref": E_ref, "s_c": -1.0 / b_c_V, "c_ref": C_REF}


# ---------------------------------------------------------------- values
# The numbers live in params_ref_values.py, each with its source.
# Structure: metal -> variant -> spec dict. "central" is the run value,
# the other variants bracket one branch each.


def _cath(t):
    return (_tafel_cathodic(*t) if len(t) == 3 else {"k_c": t[0]})


def spec(metal, variant="central", cNaCl_mol_m3=500.0):
    """Kinetic spec for cases/refmetal.py at the run concentration.
    Zn: anodic anchor shifted by ZN_DE_PER_DECADE from the 0.1 M anchor
    [LIT Okada 2011]; AA1050: breakdown Tafel pinned at E_pit(c)
    [LIT Shimamura 2011]; cathodes scaled by f_cath (AA1050)."""
    import math
    from kinetics import params_ref_values as V
    c_M = cNaCl_mol_m3 / 1000.0
    if metal == "Zn":
        v = V.ZN[variant]
        E_ref, j_ref, b_a = v["anodic"]
        E_ref = E_ref + V.ZN_DE_PER_DECADE * math.log10(c_M / V.ZN_C_REF_M)
        return {"anodic": _tafel_anodic(E_ref, j_ref, b_a),
                "cathodic": _cath(v["cathodic"]), "xj": 1.0}
    if metal == "AA1050":
        v = V.AA1050[variant]
        _, j_pass, b_a = v["anodic"]
        E_pit = V.e_pit_aa1050_she(c_M)
        cath = _cath(v["cathodic"])
        f = v.get("f_cath", 1.0)
        if "j0" in cath:
            cath["j0"] *= f
        else:
            cath["k_c"] *= f
        return {"anodic": _tafel_anodic(E_pit, j_pass, b_a),
                "cathodic": cath, "xj": 0.0}
    raise KeyError(metal)


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    import laws
    for m in ("Zn", "AA1050"):
      for c in (10.0, 490.0, 2290.0):
        for var in ("lo", "central", "hi"):
            s = spec(m, var, c)
            # 0D check: mixed potential vs bulk-O2 cathode
            lo, hi = -1.5, 0.5
            for _ in range(100):
                mid = 0.5 * (lo + hi)
                ja = laws.j_anodic(mid, s["anodic"])
                jc = (-laws.j_cathodic(mid, C_REF, s["cathodic"])
                      if "j0" in s["cathodic"]
                      else -laws.j_cathodic_mt(C_REF, s["cathodic"]))
                lo, hi = ((mid, hi) if ja < jc else (lo, mid))
            E = 0.5 * (lo + hi)
            print(f"{m:7s} c={c:6.0f} {var:8s} E_corr(0D, bulk O2, kinetic cathode) = {E:+.3f} V SHE, "
                  f"j_corr = {laws.j_anodic(E, s['anodic']):.3g} A/m2")

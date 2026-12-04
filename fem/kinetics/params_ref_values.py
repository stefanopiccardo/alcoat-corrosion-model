"""kinetics/params_ref_values.py -- the NUMBERS behind params_ref.py, each
with its literature source. Conversions: SSE (Ag/AgCl sat. KCl)
+0.197 V, SCE +0.241 V.

Entry format
  ZN[variant]     = {"anodic": (E_ref_SHE, j_ref_A_m2, b_a_V_dec),
                     "cathodic": (k_c_m_s,) or (E_ref, j_ref, b_c)}
  AA1050[variant] = {"anodic": (E_knee_SHE, j_pass_A_m2, b_a_V_dec),
                     "cathodic": (k_c_m_s,), "f_cath": area fraction}
The concentration dependence is applied in params_ref.spec(c).

ZINC (pure, compact; 0.1 M anchor)
  anodic Tafel anchor  j = 1.0 A/m2 at -0.758 V SHE, b_a = 70 mV/dec
      [LIT] Jang, Ooi, Tada 2024, Electrochemistry 24-00061, DOI
      10.5796/electrochemistry.24-00061, Fig. 7(b) (read from figure,
      +-0.02 V, factor ~3 in j); b_a from tabulated Tafel fits: Kucharek
      et al. 2025, Molecules 30 3648, DOI 10.3390/molecules30173648,
      Table 1 (69 mV/dec); Hamlaoui et al. 2010, Corros. Sci. 52 1883,
      DOI 10.1016/j.corsci.2010.02.024, Table 2 (74-87 mV/dec).
  E_corr shift with NaCl  -0.037 V per decade of activity
      [LIT] Okada et al. 2011, Zairyo-to-Kankyo 60 333, DOI
      10.3323/jcorr.60.333, Eq. (4)  (-0.785 V SHE at 0.1 M, -0.810 at
      0.5 M). Applied to the anodic anchor as a rigid shift [ASSUMED:
      b_a itself also falls with c, 60 -> 25 mV/dec from 0.1 to 1 M in
      Jang Fig. 7; kept at 70].
  cathodic  ORR on Zn has NO activation-controlled Tafel region near
      E_corr; the measured branch is a diffusion plateau, 0.04-0.10 A/m2
      in quiescent bulk [LIT] Hariyanti et al. 2012, Electrochemistry
      80 218, DOI 10.5796/electrochemistry.80.218, Fig. 2(b); Jang 2024
      Fig. 7(b). Thin-film Zn models use j_c = 4F N_O2 (pure transport)
      [LIT] Okada et al. 2010, ISIJ Int. 50 743, DOI
      10.2355/isijinternational.50.743, Eq. (5).
      -> central: first-order O2 mass-transfer law with the SAME k_c as
         the steel (3e-4 m/s, O2-plateau regime) [ASSUMED]; the PDE
         resolves the O2 path, so this is "transport-limited";
      -> lo bracket: oxide-film-limited reading of the 0.08 A/m2 plateau,
         k_c = 0.08 / (4 F 0.25) = 8.3e-7 m/s [LIT-derived, Hariyanti].
  HER negligible at E_corr (onset 300-400 mV below) [LIT] Hariyanti
      2012; Tada & Kaneko 2011, ISIJ Int. 51 1882.
  i_corr for cross-check: 0.11 (compact Zn, Kucharek) - 0.26 (Zn/steel
      intersection, Kakinuma 2026 arXiv:2506.18362) A/m2 in 0.1 M.

AA1050 (Fe <= 0.4 wt%; 0.1-0.6 M)
  In AERATED near-neutral NaCl AA1050 sits AT its pitting potential: no
      passive plateau between E_corr and E_pit, the anodic branch does
      not polarise [LIT] Seri et al. 2014, Zairyo-to-Kankyo 63 496
      (J-STAGE jcorr/63/9/63_496), sec. 3.1; same for 99.99 % Al,
      Laurent et al. 2017, npj Mater. Degrad. 1:6, DOI
      10.1038/s41529-017-0011-4.
  E_pit(c) = -0.70 - 0.13 log10[Cl-] V vs SSE (deaerated, stirred)
      [LIT] Shimamura et al. 2011, J. Japan Inst. Light Metals 61 303,
      Eq. (1); -> SHE: +0.197. 0.1 M: -0.373; 0.5 M: -0.464 V SHE.
      Independent 0.1 M value -0.303 (Seri 2014). Spread ~0.07 V.
  j_pass = 4e-3 A/m2 (deaerated uniform-dissolution plateau) [LIT] Seri
      2014 sec. 3.1; i_corr 5.6e-3 A/m2 at 0.6 M [LIT] Ryu et al. 2011,
      J. Korean Ceram. Soc. 48 439, Table 2.
  -> anodic law: steep "breakdown" Tafel through (E_pit(c), j_pass) with
     b = 20 mV/dec [ASSUMED]: the couple then sits at E_pit and the rate
     equals the cathodic capacity, which is what the aerated data show.
     Below E_pit the law decays instead of staying at j_pass -> a LOWER
     bracket on the passive current in that regime (stated).
  cathodic  ORR on Fe-rich intermetallics only; matrix ~1e-4 A/m2
      [LIT] Laurent 2017. Plateau 0.02-0.06 A/m2 in quiescent bulk [LIT]
      Seri 2014; Jang 2024. Area fraction not measured in these sources;
      stoichiometric estimate: 0.305 wt% Fe bound in an Al-Fe
      intermetallic with 38.9 wt% Fe -> 0.78 wt% intermetallic,
      ~0.5-0.6 area% on rho 3.8-4.0 g/cm3 [DERIVED, unsourced density].
      -> central f_cath = 0.0055 with the steel-like k_c = 3e-4 m/s
         [ASSUMED]; brackets f_cath 0.003 / 0.01.
"""

ZN = {
    "central":     {"anodic": (-0.758, 1.0, 0.070), "cathodic": (3.0e-4,)},
    # brackets that vary ONE branch each
    "anodic_lo":   {"anodic": (-0.758, 1.0 / 3.0, 0.070), "cathodic": (3.0e-4,)},
    "anodic_hi":   {"anodic": (-0.758, 3.0, 0.070), "cathodic": (3.0e-4,)},
    "cathodic_lo": {"anodic": (-0.758, 1.0, 0.070), "cathodic": (8.3e-7,)},
    # combined brackets (lo = anodic/3 AND cathodic_lo; hi = anodic x3)
    "lo":          {"anodic": (-0.758, 1.0 / 3.0, 0.070), "cathodic": (8.3e-7,)},
    "hi":          {"anodic": (-0.758, 3.0, 0.070), "cathodic": (3.0e-4,)},
}
ZN_C_REF_M = 0.1                # anchor concentration of the anodic law
ZN_DE_PER_DECADE = -0.037       # V per decade of NaCl [LIT Okada 2011]

AA1050 = {
    "central": {"anodic": (None, 4.0e-3, 0.020), "cathodic": (3.0e-4,),
                "f_cath": 0.0055},
    "lo":      {"anodic": (None, 4.0e-3, 0.020), "cathodic": (3.0e-4,),
                "f_cath": 0.003},
    "hi":      {"anodic": (None, 4.0e-3, 0.020), "cathodic": (3.0e-4,),
                "f_cath": 0.010},
    # cathodic capacity = the measured aerated O2 plateau on AA1050
    # (0.02-0.05 A/m2 in quiescent 0.1 M, Seri 2014 / Jang 2024) taken
    # as the kinetic cap of the intermetallics:
    # k_c_eff = 0.05 / (4 F c_O2(0.1 M)) = 5.9e-7 m/s, f_cath = 1
    "cap_meas": {"anodic": (None, 4.0e-3, 0.020), "cathodic": (5.9e-7,),
                 "f_cath": 1.0},
}


def e_pit_aa1050_she(c_M):
    """Shimamura 2011 Eq. (1) + SSE->SHE. Fitted on 0.01-1 M; above 1 M
    it is an extrapolation [ASSUMED]."""
    import math
    return -0.70 - 0.13 * math.log10(c_M) + 0.197

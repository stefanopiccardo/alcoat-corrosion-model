"""Units and reference electrodes.

Internal conventions (everything downstream assumes these):
  - potential: V vs SHE
  - current density: A/m^2
  - fit variable: log10|j|
"""

# Reference electrode offsets at 25 C: E_SHE = E_ref + offset (V).
REF_TO_SHE = {
    "SHE": 0.0,
    "SCE": 0.241,          # saturated calomel
    "AgAgCl_sat": 0.197,   # Ag/AgCl in saturated KCl (3 M KCl would be 0.210)
}

# Oxygen reduction, for the diffusion-layer sanity check below.
F = 96485.0         # C/mol
N_E_ORR = 4
C_O2_SAT = 0.24     # mol/m^3, air-saturated dilute NaCl at 25 C
D_O2 = 2.2e-9       # m^2/s

# Half-width of the band around the open-circuit potential that is left
# out of the replicate-noise estimate (V): near OCP log10|j| is dominated
# by where the zero crossing falls, not by measurement noise.
OCP_EXCLUSION_V = 0.020


def to_she(e_v, ref="SCE"):
    """Potential vs reference electrode `ref` -> V vs SHE."""
    return e_v + REF_TO_SHE[ref]


def diffusion_layer_from_jlim(jlim_A_m2):
    """Nernst diffusion-layer thickness implied by an O2 limiting current,
    delta = n F D c / j_lim (m). Natural convection gives ~1e-4 to 5e-4 m."""
    return N_E_ORR * F * D_O2 * C_O2_SAT / abs(jlim_A_m2)

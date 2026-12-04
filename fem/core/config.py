"""core/config.py — scales and the Faradaic-flux adapter.

Boundary between unit systems: kinetics/ works in PHYSICAL units
(V SHE, A/m^2, mol/m^3); core/transport.py works in HATTED
(nondimensional) units. This module is the only place the conversion
happens.

Species order (fixed): 0 Na+, 1 H+, 2 OH-, 3 O2, 4 Zn2+, 5 Al3+.
Cl- is eliminated by electroneutrality (core/transport.eliminated).
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "kinetics"))
import laws

F = laws.F
VT = 0.025693           # RT/F at 25 C, V  [LIT]
IDX = {"Na": 0, "H": 1, "OH": 2, "O2": 3, "Zn": 4, "Al": 5}

def default_scales(L=1e-3, D0=2e-9, cNaCl=500.0):
    # cNaCl = 500 mol/m3 = 0.50 M NaCl [ASSUMED reference electrolyte].
    # The conductivity follows from the fields (0.5 M NaCl ~ 4.7 S/m).
    c0 = [cNaCl, 1e-4, 1e-4, 0.25, 1.0, 1.0]
    D_phys = [1.33e-9, 9.31e-9, 5.27e-9, 2.0e-9, 0.71e-9, 0.54e-9]  # Na H OH O2 Zn Al [LIT]
    D_Cl = 2.03e-9  # [LIT]
    return {"L": L, "D0": D0, "c0": c0, "VT": VT,
            "w": [c / cNaCl for c in c0], "wCl": 1.0, "cref": cNaCl,
            "D_phys": D_phys, "Dhat": [d / D0 for d in D_phys], "DCl_hat": D_Cl / D0}

def bulk_reservoir_hat():
    """Hatted bulk boundary state [Na,H,OH,O2,Zn,Al,phi]. Trace metals
    at 1e-6 (effectively zero), phi gauge 0."""
    return [1.0, 1.0, 1.0, 1.0, 1e-6, 1e-6, 0.0]

def make_faradaic(phase_specs, Em, scales, m=None, amp=1.0):
    """Build per-tag hatted-flux callables for
    transport.build_residual_faradaic.

    phase_specs: {tag_id: {"anodic": theta|None, "cathodic": theta|None,
                           "xj": fraction of the anodic current carried
                                 by Zn2+, the rest by Al3+ [ASSUMED
                                 congruent dissolution]}}
    Em: scalar (ufl Constant / fem.Constant / float): the mixed
        potential, physical V SHE.
    amp: homotopy amplitude on both half-reactions (1.0 = physical).
    Returns {tag_id: gfun(phi_hat, c_hat) -> (g_hat[6], g_charge_hat)}.
    The charge flux is the z,w-weighted sum of the species fluxes, so
    the consistency of the eliminated (Cl-) formulation holds BY
    CONSTRUCTION.
    """
    import ufl as _ufl
    m = m or _ufl
    L, D0, c0 = scales["L"], scales["D0"], scales["c0"]
    VT_ = scales.get("VT", VT)
    z = [1.0, 1.0, -1.0, 0.0, 2.0, 3.0]
    w = scales["w"]

    def mk(spec):
        def gfun(phi_hat, c_hat):
            # VT is read from scales so that RT/F can be rescaled;
            # default_scales stores the same float.
            E = Em - VT_ * phi_hat                     # physical V SHE
            cO2 = c_hat[IDX["O2"]] * c0[IDX["O2"]]     # physical mol/m3
            # Realizability: a CG undershoot to c_O2 < 0 would flip the
            # cathodic current anodic and unanchor E_m. A hard clamp
            # leaves a zero-Jacobian dead zone, so a smoothed positive
            # part is used instead: j_c stays >= 0 AND keeps a gradient
            # everywhere. eps = 0.1% of bulk; identical to linear for
            # c >> eps, so the converged physics is untouched. sqrt
            # exists in both ufl and numpy backends.
            _eps = 1e-3 * c0[IDX["O2"]]
            cO2 = 0.5 * (cO2 + m.sqrt(cO2 * cO2 + _eps * _eps))
            ja = amp * (laws.j_anodic(E, spec["anodic"], m)
                        if spec.get("anodic") else 0.0)

            if spec.get("cathodic"):
                cth = spec["cathodic"]
                jc = amp * (laws.j_cathodic_mt(cO2, cth, m) if "k_c" in cth
                            else laws.j_cathodic(E, cO2, cth, m))
            else:
                jc = 0.0
            xj = spec.get("xj", 0.0)
            g_phys = [0.0] * 6
            if spec.get("anodic"):
                g_phys[IDX["Zn"]] = xj * ja / (2 * F)
                g_phys[IDX["Al"]] = (1 - xj) * ja / (3 * F)
            if spec.get("cathodic"):
                g_phys[IDX["O2"]] = jc / (4 * F)
                g_phys[IDX["OH"]] = -jc / F
            # The hatted species flux in transport.py is
            # D_hat_k * grad(c_hat_k), so the natural-BC datum is
            # g_phys*L/(D0*c0_k): scaled by the reference D0, NOT by the
            # species D_k. Scaling by D_k would give the charge datum
            # sum z_k w_k g_hat_k a spurious D0/D_k weight. With D0 the
            # identity j_F = F*sum(z_k g_k) is exact, i.e. the mapping
            # documented in half_cell_current_form holds.
            g_hat = [g_phys[k] * L / (D0 * c0[k]) for k in range(6)]
            g_charge = sum(z[k] * w[k] * g_hat[k] for k in range(6))
            return g_hat, g_charge
        return gfun

    return {t: mk(s) for t, s in phase_specs.items()}

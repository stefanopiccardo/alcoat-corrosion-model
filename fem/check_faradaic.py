"""check_faradaic.py — FFCx verification of the Faradaic branch.

Builds the galvanic residual, its Jacobian and the current functional
on an abstract UFL domain, with real kinetic laws through the UFL
backend (anodic KL/Tafel law, Tafel ORR, mass-transfer ORR) and a
reservoir Dirichlet tag, and compiles them with FFCx for DG p=1,2 and
CG p=1. No dolfinx mesh needed. Re-run after any edit to
build_residual_faradaic or kinetics/laws.py:
    python3 check_faradaic.py
"""
import os, sys
_here = os.path.dirname(os.path.abspath(__file__))
for p_ in (_here, os.path.join(_here, "core"), os.path.join(_here, "kinetics")):
    sys.path.insert(0, p_)
import ufl, basix.ufl
import transport as tr, config as cfg
from kinetics import params_ref as PR

# illustrative Tafel ORR [ASSUMED, b_c = 0.15 V/dec]; any valid dict will do
TAFEL_ORR = {"j0": 1.0e-2, "E_ref": 0.0, "s_c": -1.0 / 0.15, "c_ref": 0.25}

dom = ufl.Mesh(basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)))
prm = tr.default_params(); scales = cfg.default_scales()
prm["w"] = scales["w"]
ok = True
for family, p in (("DG", 1), ("DG", 2), ("CG", 1)):
    fam = "DG" if family == "DG" else "Lagrange"
    el = basix.ufl.mixed_element([basix.ufl.element(fam, "triangle", p)]*7)
    V = ufl.FunctionSpace(dom, el)
    u, v = ufl.Coefficient(V), ufl.TestFunction(V)
    Em = ufl.Constant(dom)
    specs = {1: {"anodic": PR.spec("Zn")["anodic"], "xj": 1.0},
             2: {"cathodic": TAFEL_ORR},
             5: {"cathodic": {"k_c": 3e-4}}}
    fara = cfg.make_faradaic(specs, Em, scales)
    data = [1.0, 1.0, 1.0, 1.0, 1e-6, 1e-6, 0.0]
    try:
        F = tr.build_residual_faradaic(u, v, prm, fara, family=family,
              p=p, dirichlet={100: data} if family == "DG" else None)
        J = ufl.derivative(F, u)
        I = tr.total_current_form(u, prm, fara, scales)
        from ffcx.codegeneration.jit import compile_forms
        compile_forms([F, J], options={"scalar_type": "float64"})
        compile_forms([I], options={"scalar_type": "float64"})
        print(f"[faradaic {family} p={p}] F, J, I: FFCx OK")
    except Exception as e:
        ok = False
        print(f"[faradaic {family} p={p}] FAILED: {type(e).__name__}: {e}")
print("FARADAIC FORM CHECKS " + ("PASSED" if ok else "FAILED"))
sys.exit(0 if ok else 1)

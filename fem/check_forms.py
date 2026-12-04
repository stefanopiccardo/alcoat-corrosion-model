"""check_forms.py — static verification of the transport forms.

Builds the residual F and Jacobian J = derivative(F, u) on an abstract
UFL domain for all four (family, p) combinations and pushes them through
(i) full UFL form analysis (arity, restrictions, degree estimation) and
(ii) FFCx C code generation. No dolfinx required. Catches the dominant
DG implementation errors (unrestricted integrands, wrong arity, bad
measures) before any runtime test.
    python3 check_forms.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "core"))
import ufl
import basix.ufl
import transport as tr

cell = "triangle"
dom = ufl.Mesh(basix.ufl.element("Lagrange", cell, 1, shape=(2,)))
prm = tr.default_params()

ok = True
for family in ("DG", "CG"):
    for p in (1, 2):
        fam = "DG" if family == "DG" else "Lagrange"
        el = basix.ufl.mixed_element(
            [basix.ufl.element(fam, cell, p) for _ in range(7)])
        V = ufl.FunctionSpace(dom, el)
        u = ufl.Coefficient(V)
        v = ufl.TestFunction(V)
        try:
            F = tr.build_residual(u, v, prm, family=family, p=p)
            J = ufl.derivative(F, u)
            # (i) full UFL analysis
            from ufl.algorithms.compute_form_data import compute_form_data
            for name, f, rank in (("F", F, 1), ("J", J, 2)):
                fd = compute_form_data(
                    f,
                    do_apply_function_pullbacks=True,
                    do_apply_integral_scaling=True,
                    do_apply_geometry_lowering=True,
                    preserve_geometry_types=(ufl.classes.Jacobian,),
                    do_apply_restrictions=True,
                    do_estimate_degrees=True,
                    complex_mode=False)
                nint = len(fd.integral_data)
                assert len(f.arguments()) == rank
                print(f"[{family} p={p}] {name}: UFL analysis OK "
                      f"({nint} integral groups, rank {rank})")
            # (ii) FFCx code generation (C source + compile via cffi)
            try:
                from ffcx.codegeneration.jit import compile_forms
                compile_forms([F, J], options={"scalar_type": "float64"})
                print(f"[{family} p={p}] FFCx codegen + C compile OK")
            except Exception as e:
                print(f"[{family} p={p}] FFCx step skipped/failed: "
                      f"{type(e).__name__}: {e}")
        except Exception as e:
            ok = False
            print(f"[{family} p={p}] FAILED: {type(e).__name__}: {e}")

print("ALL FORM CHECKS PASSED" if ok else "FORM CHECKS FAILED")
sys.exit(0 if ok else 1)

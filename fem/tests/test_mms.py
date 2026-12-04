"""tests/test_mms.py — manufactured-solution (MMS) convergence study.

Run (conda env):
    python3 tests/test_mms.py            # both families, p = 1, 2
    pytest tests/test_mms.py             # same, as assertions

Exact fields on the unit square: c_k = 3 + a_k cos(pi x) sin(pi y),
phi = 3 + sin(pi x) + cos(pi y); sources from the continuous operators
applied symbolically (core/transport.mms_sources). Families: DG (SIPG
diffusion, upwind migration, phi one degree higher) and CG (Galerkin
with streamline diffusion).
Gates: asymptotic observed L2 order >= p+0.9 for phi and >= p+0.5 for
every concentration, on the finest mesh pair. Coarse meshes may sit at
p+1 pre-asymptotically for c; both regimes are reported.
NOTE: this guards the weak forms against regressions on a unit square;
it does not certify the production geometries (corners, thin films).
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "core"))

from mpi4py import MPI
from petsc4py import PETSc
import ufl
import basix.ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import NonlinearProblem

import transport as tr

PRM = tr.default_params()


def exact_np(prm):
    """NumPy mirrors of transport.mms_exact for interpolation / BCs."""
    a = prm["alpha"]
    fns = [(lambda X, ak=ak: 3.0 + ak * np.cos(np.pi * X[0])
            * np.sin(np.pi * X[1])) for ak in a]
    fns.append(lambda X: 3.0 + np.sin(np.pi * X[0]) + np.cos(np.pi * X[1]))
    return fns

def run_case(family, p, N):
    msh = mesh.create_unit_square(MPI.COMM_WORLD, N, N)
    fam = "DG" if family == "DG" else "Lagrange"

    phi_degree = p + 1 if family == "DG" else p
    scalar_elements = [
        basix.ufl.element(fam, msh.basix_cell(), p) for _ in range(6)
    ]
    scalar_elements.append(
        basix.ufl.element(fam, msh.basix_cell(), phi_degree)
    )

    el = basix.ufl.mixed_element(scalar_elements)

    W = fem.functionspace(msh, el)
    u = fem.Function(W)
    v = ufl.TestFunction(W)

    # initial guess: bulk constants (3.0 everywhere) — deliberately NOT
    # the exact solution, so Newton is genuinely exercised
    for i in range(7):
        Wi, dofmap = W.sub(i).collapse()
        gi = fem.Function(Wi)
        gi.x.array[:] = 3.0
        u.x.array[dofmap] = gi.x.array

    F = tr.build_residual(u, v, PRM, family=family, p=p,
                          phi_p=phi_degree)

    # DG imposes Dirichlet data WEAKLY (Nitsche/SIPG in build_residual);
    # strong BCs only for CG. Do not add DG strong BCs — double-imposes.
    bcs = []
    if family == "CG":
        exs = exact_np(PRM)
        msh.topology.create_connectivity(msh.topology.dim - 1,
                                         msh.topology.dim)
        bfacets = mesh.exterior_facet_indices(msh.topology)
        for i in range(7):
            Wi, _ = W.sub(i).collapse()
            gi = fem.Function(Wi)
            gi.interpolate(exs[i])
            dofs = fem.locate_dofs_topological((W.sub(i), Wi),
                                               msh.topology.dim - 1, bfacets)
            bcs.append(fem.dirichletbc(gi, dofs, W.sub(i)))



    # 1. Define the PETSc solver options in a dictionary
    petsc_options = {
        "snes_type": "newtonls",
        "snes_max_it": 30,
        "snes_atol": 0.0,  # Turn off absolute residual tolerance
        "snes_rtol": 0.0,  # Turn off relative residual tolerance
        "snes_stol": 1e-11,  # Incremental convergence tolerance (rtol = 1e-11)
        "ksp_type": "preonly",
        "pc_type": "lu",
    }

    # 2. Safely query for MUMPS package support in PETSc
    sys = PETSc.Sys()
    if sys.hasExternalPackage("mumps"):
        petsc_options["pc_factor_mat_solver_type"] = "mumps"

    # 3. Initialize the problem with our petsc_options
    problem = NonlinearProblem(
        F, u, bcs=bcs,
        petsc_options_prefix="mms_nls",
        petsc_options=petsc_options
    )

    # 4. Solve the problem (updates u in-place)
    problem.solve()

    # 5. Extract iteration count and convergence status from the SNES solver
    nit = problem.solver.getIterationNumber()
    conv = problem.solver.getConvergedReason() > 0

    assert conv, f"Newton failed: {family} p={p} N={N}"

    # errors + realizability monitors
    x = ufl.SpatialCoordinate(msh)
    c_ex, phi_ex = tr.mms_exact(x, PRM)
    exact = list(c_ex) + [phi_ex]
    dxm = ufl.Measure("dx", domain=msh)
    errs = []
    for i in range(7):
        e2 = fem.assemble_scalar(fem.form(
            (ufl.split(u)[i] - exact[i]) ** 2 * dxm))
        errs.append(np.sqrt(msh.comm.allreduce(e2, op=MPI.SUM)))
    cCl = tr.eliminated(ufl.split(u)[:6], PRM)
    kap = tr.conductivity(ufl.split(u)[:6], PRM)
    Vmon = fem.functionspace(msh, ("DG", p + 1))
    for name, expr in (("cCl", cCl), ("kappa", kap)):
        m = fem.Function(Vmon)
        m.interpolate(fem.Expression(expr, Vmon.element.interpolation_points))
        mn = msh.comm.allreduce(m.x.array.min(), op=MPI.MIN)
        assert mn > 0.0, f"realizability: min {name} = {mn}"
    return errs, nit

NAMES = ["c_Na", "c_H", "c_OH", "c_O2", "c_Zn", "c_Al", "phi"]




def study(family, p, Ns):
    E = np.array([run_case(family, p, N)[0] for N in Ns])
    rates = np.log2(E[:-1] / E[1:])
    phi_degree = p + 1 if family == "DG" else p
    print(f"\n== {family}  c_p={p}  phi_p={phi_degree}  N={list(Ns)} ==")
    hdr = "field   " + "  ".join(f"e(N={N})" for N in Ns) + "   rates"
    print(hdr)
    for i, nm in enumerate(NAMES):
        es = "  ".join(f"{e:8.2e}" for e in E[:, i])
        rs = " ".join(f"{r:5.2f}" for r in rates[:, i])
        print(f"{nm:7s} {es}   {rs}")
    # gates on the finest pair (asymptotic)
    r_last = rates[-1]
    assert r_last[6] >= p + 0.9, f"phi rate {r_last[6]:.2f} < {p+0.9}"
    for i in range(6):
        assert r_last[i] >= p + 0.5, \
            f"{NAMES[i]} rate {r_last[i]:.2f} < {p+0.5}"
    print("GATE PASSED")
    return rates


def test_dg_p1():
    study("DG", 1, [8, 16, 32, 64])


def test_dg_p2():
    study("DG", 2, [8, 16, 32])


def test_cg_p1():
    study("CG", 1, [8, 16, 32, 64])


def test_cg_p2():
    study("CG", 2, [8, 16, 32])


if __name__ == "__main__":
    for f in (test_dg_p1, test_dg_p2, test_cg_p1, test_cg_p2):
        f()

"""cases/galvanic.py — the shared solver core (dolfinx 0.11).

Monolithic floating-potential solve (scifem BlockedNewtonSolver): the
7-field electroneutral Nernst-Planck system (six species + phi) plus a
global scalar E_m, closed by the zero-net-current constraint
oint(j_a + j_c) ds = 0 (the mixed-potential condition). Continuation:
an amplitude homotopy on both half-reactions and, for stiff anodic
laws, a walk of the anodic Tafel slope back to its physical value.

The drivers (cases/refmetal.py, cases/droplet.py) build the mesh, the
kinetic specs per facet tag and the boundary conditions, then call
solve_couple once per time step.

UNITS of every reported I: A per metre of out-of-plane depth (A/m).
"""
import os as _os
# macOS libfabric workaround (utunN probing at MPI init/finalize):
# only set when absent/empty, so clusters and explicit exports win.
if not _os.environ.get("FI_PROVIDER"):
    _os.environ["FI_PROVIDER"] = "sockets"
if not _os.environ.get("FI_TCP_IFACE"):
    _os.environ["FI_TCP_IFACE"] = "lo0"

import sys, os, time
_r = os.path.join(os.path.dirname(__file__), "..")
for p_ in ("core", "kinetics", "geometry"):
    sys.path.insert(0, os.path.join(_r, p_))
import warnings, logging
warnings.filterwarnings("ignore", message=".*NewtonSolver is deprecated.*")
logging.getLogger("scifem").setLevel(logging.ERROR)
logging.getLogger("dolfinx").setLevel(logging.ERROR)

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
import ufl, basix.ufl
from dolfinx import fem
from dolfinx.io.gmsh import read_from_msh
from core.postprocess import write_fields
import transport as tr
import config as cfg
import laws
from scifem import create_real_functionspace
from core.tags import MATRIX, PARTICLE, COATING, STEEL, TOP
from core import paths as PATHS

# readable names for the per-tag diagnostics
NAMES = {MATRIX: "MATRIX", PARTICLE: "PARTICLE",
         COATING: "COATING", STEEL: "STEEL"}


# =====================================================================
# shared infrastructure
# =====================================================================
def _spaces(msh, family, p):
    fam = "DG" if family == "DG" else "Lagrange"
    el = basix.ufl.mixed_element(
        [basix.ufl.element(fam, msh.basix_cell(), p) for _ in range(7)])
    W = fem.functionspace(msh, el)          # 7-field space
    R = create_real_functionspace(msh)      # global scalar Em
    return W, R


def _pin_phi_dof(W, msh):
    """Gauge: pin one phi dof at the (x_min, y_min) corner."""
    Wp, _ = W.sub(6).collapse()
    z = fem.Function(Wp); z.x.array[:] = 0.0
    dofs = fem.locate_dofs_geometrical(
        (W.sub(6), Wp),
        lambda X: np.isclose(X[0], X[0].min()) & np.isclose(X[1], X[1].min()))
    return fem.dirichletbc(z, (dofs[0][:1], dofs[1][:1]), W.sub(6))


def _pin_phi_dof_full(W, msh):
    """Gauge for domains whose (x_min AND y_min) corner is not a vertex:
    pin the LEFT floor corner, min-x AMONG the floor (y = y_min). Where
    (x_min, y_min) is a vertex (planar layer) this selects the SAME dof
    as _pin_phi_dof."""
    Wp, _ = W.sub(6).collapse()
    z = fem.Function(Wp); z.x.array[:] = 0.0

    def _left_floor_corner(X):
        ymin = X[1].min()
        on_floor = np.isclose(X[1], ymin)
        xmin = X[0][on_floor].min()
        return on_floor & np.isclose(X[0], xmin)

    dofs = fem.locate_dofs_geometrical((W.sub(6), Wp), _left_floor_corner)
    return fem.dirichletbc(z, (dofs[0][:1], dofs[1][:1]), W.sub(6))


def _reservoir_strong_bcs(W, msh, ft, dirichlet, tag=TOP):
    """Strong Dirichlet on the reservoir tag for CG (all 7 fields)."""
    bcs = []
    fdim = msh.topology.dim - 1
    facets = ft.find(tag)
    data = dirichlet[tag]
    for i in range(7):
        Wi, _ = W.sub(i).collapse()
        gi = fem.Function(Wi)
        gi.x.array[:] = data[i]
        dofs = fem.locate_dofs_topological((W.sub(i), Wi), fdim, facets)
        bcs.append(fem.dirichletbc(gi, dofs, W.sub(i)))
    return bcs


def _brise(theta, fac):
    """Tafel-slope continuation: SOFTEN the anodic exponential.
    amp scales the magnitudes of BOTH half-reactions, so it does not
    change dln(j_a)/dE = ln10/b_rise, the actual source of Newton
    fragility for a steep anodic law. Scaling b_rise up flattens the
    law; the solver then walks it back to 1.0 with a warm start."""
    if fac == 1.0:
        return theta
    th = dict(theta)
    th["b_rise"] = th["b_rise"] * fac
    return th


AMP_DEFAULT = (0.01, 0.03, 0.1, 0.3, 0.6, 1.0)
# dense tail for stiff (high-Damkohler) cathodes: amp is a Da-ramp
# (j_c ~ amp*k_c), so the 0.6->1.0 jump is what breaks full-step Newton.
AMP_DENSE = (0.01, 0.03, 0.1, 0.2, 0.3, 0.45, 0.6, 0.75, 0.9, 1.0)
AMP_DENSE2 = tuple(np.geomspace(0.01, 1.0, 16))
# b_rise multipliers walked down to 1.0 (stiffness continuation)
STIFF_DEFAULT = (1.0,)
STIFF_HARD = (4.0, 2.0, 1.0)


def solve_couple(W, R, prm, fara_builder, scales, family, p,
                 dirichlet=None, ft=None, bc_mode="weak", metal_tags=None,
                 current_tags=None, defect_tags=(STEEL,),
                 amp_sched=AMP_DEFAULT,
                 stiff_sched=STIFF_DEFAULT, prestage=True, em0_fn=None,
                 Em0=-0.70, verbose=True, newton_max_it=30, relax=1.0,
                 u_prev=None, dt_hat=None, uh0=None,
                 robin=None, extra_bcs=None, pin_fn=None):
    """Monolithic floating-potential solve.

    fara_builder(Em, amp, bfac) -> {tag: gfun} (core.config.make_faradaic
    output). The Faradaic residual AND the zero-net-current constraint
    both iterate over all tags it returns, so every phase is covered;
    metal_tags is kept for signature compatibility and is not used.
    u_prev/dt_hat: BDF1 mass term (c - c_prev)/dt_hat, added by
    transport.build_residual_faradaic. uh0: warm start for time
    stepping (copies the previous step's state and skips the c=1
    init); pass prestage=False from step 2 on. pin_fn: override the
    phi gauge (default _pin_phi_dof); the full-domain droplet passes
    _pin_phi_dof_full.

    RETURNS (Em, uh, I_anodic, I_defect), currents in A per unit
    out-of-plane depth:
      I_anodic  integrated current over current_tags (the anodic tags):
                total anodic dissolution, i.e. the corrosion rate;
      I_defect  |integrated current over defect_tags| (default the
                steel): the current that crosses from the anode to the
                exposed steel, what an ammeter between the two
                electrodes would read; NaN if no defect tag is present.
    With verbose=True a per-tag block prints after the continuation:
    per-tag current split, facet-averaged O2 and the constraint check
    (sum over tags ~ 0)."""
    # The continuation below is the workaround for full-step Newton on
    # a steep anodic exponential; a line-search Newton (SNES newtonls)
    # would be the cure.
    if family == "DG" and bc_mode == "strong":
        raise ValueError("DG + strong BCs inconsistent; use weak or CG.")
    from scifem import BlockedNewtonSolver
    msh = W.mesh

    uh = fem.Function(W)
    Emh = fem.Function(R)
    if uh0 is not None:
        uh.x.array[:] = uh0.x.array
    # em0_fn(bfac) -> 0D couple estimate for the SOFTENED law: the
    # solution position scales as E_pin + bfac*b*log10(j_dem/j_pin),
    # so re-centering per stage is what makes the b-walk a valid
    # continuation.
    Emh.x.array[:] = (em0_fn(stiff_sched[0]) if em0_fn is not None
                      else Em0)
    if uh0 is None:
        for i in range(6):                  # bulk initial guess c_hat = 1
            Wi, dm = W.sub(i).collapse()
            g = fem.Function(Wi); g.x.array[:] = 1.0
            uh.x.array[dm] = g.x.array

    Wm = ufl.MixedFunctionSpace(W, R)
    v, vEm = ufl.TestFunctions(Wm)

    bcs = [(pin_fn or _pin_phi_dof)(W, msh)]   # phi gauge
    if extra_bcs:                     # droplet: e.g. O2-only Dirichlet
        bcs += list(extra_bcs)
    if family != "DG" and bc_mode == "strong" and dirichlet:
        bcs += _reservoir_strong_bcs(W, msh, ft, dirichlet)
        drv = None
    else:
        drv = dirichlet

    popts = {"ksp_type": "preonly", "pc_type": "lu",
             "pc_factor_mat_solver_type": "mumps"}

    # STAGE 0: fixed-Em transport pre-solve. Carve the O2/phi fields
    # ONCE with Em frozen at the presolve value BEFORE enabling the
    # floating-Em constraint, so Em cannot run away while the fields
    # equilibrate (uniform-c init -> O2 overshoot -> cathode dead ->
    # unanchored Em). SNES newtonls + backtracking line search.
    if prestage:
        try:
            from dolfinx.fem.petsc import NonlinearProblem
            v7 = ufl.TestFunction(W)
            fara0 = fara_builder(Emh, amp_sched[0], stiff_sched[0])
            F0 = tr.build_residual_faradaic(
                uh, v7, prm, fara0, family=family, p=p, dirichlet=drv,
                facet_tags=ft, bc_mode=bc_mode, vEm=None,
                metal_tags=metal_tags, u_prev=u_prev, dt=dt_hat,
                robin=robin)
            sopts = {"snes_type": "newtonls",
                     "snes_linesearch_type": "bt", "snes_max_it": 50,
                     "snes_atol": 1e-10, "snes_rtol": 1e-8,
                     "ksp_type": "preonly", "pc_type": "lu",
                     "pc_factor_mat_solver_type": "mumps"}
            prob = NonlinearProblem(F0, uh, bcs=bcs,
                                    petsc_options_prefix="pre0_",
                                    petsc_options=sopts)
            prob.solve()
            if verbose:
                print(f"  stage0: fixed-Em pre-solve at "
                      f"Em0={float(Emh.x.array[0]):+.4f} V done")
        except Exception as e:          # best effort — never fatal
            if verbose:
                print(f"  stage0: pre-solve skipped ({e})")

    # Continuation path: ramp amplitude at the SOFTEST b_rise, then
    # walk b_rise back to 1.0 at full amplitude; uh/Emh persist so
    # every stage is warm-started.
    path = [(bf, amp) for bf in stiff_sched
            for amp in (amp_sched if bf == stiff_sched[0] else (1.0,))]
    _last_bf = stiff_sched[0]
    for bfac, amp in path:
        if bfac != _last_bf and em0_fn is not None:
            Emh.x.array[:] = em0_fn(bfac)      # re-center per b stage
            _last_bf = bfac
        fara = fara_builder(Emh, amp, bfac)
        F = tr.build_residual_faradaic(uh, v, prm, fara, family=family,
                                       p=p, dirichlet=drv, facet_tags=ft,
                                       bc_mode=bc_mode, vEm=vEm,
                                       metal_tags=metal_tags,
                                       u_prev=u_prev, dt=dt_hat,
                                       robin=robin)
        res = ufl.extract_blocks(F)
        solver = BlockedNewtonSolver(res, [uh, Emh], bcs=bcs,
                                     petsc_options=popts)
        # solver knobs (guarded: scifem wraps dolfinx NewtonSolver,
        # whose defaults are a low max_it and full steps, no line search)
        for attr in ("max_it", "max_iterations"):
            if hasattr(solver, attr):
                setattr(solver, attr, newton_max_it)
        if relax != 1.0 and hasattr(solver, "relaxation_parameter"):
            solver.relaxation_parameter = relax
        try:
            solver.solve()
        except RuntimeError as e:
            raise RuntimeError(
                f"Newton failed at amp={amp}, b_rise x{bfac} "
                f"(Em so far {float(Emh.x.array[0]):+.5f} V): {e}"
                ) from e
        if verbose and (bfac == 1.0 or amp == 1.0):
            tagtxt = f"amp={amp}" + (f", b_rise x{bfac}"
                                     if bfac != 1.0 else "")
            print(f"  {tagtxt}: Em={Emh.x.array[0]:+.5f} V SHE")
        # Release the PETSc objects of every stage explicitly. The C++
        # NewtonSolver base stores setJ/setF/set_form/set_update as
        # std::function objects wrapping BOUND METHODS of the Python
        # instance: a reference cycle through C++ that the garbage
        # collector cannot traverse, so neither __del__ nor the C++
        # destructor ever runs and each stage would leak its MUMPS
        # factorization and Jacobian (~100 MB per time step on a
        # droplet march). Unbind the callbacks first; then the wrapper's
        # refcount can reach zero and KSP + factorization + operators
        # go with it. Only the solver is deleted: fara, uh, Emh, prm,
        # scales and ft are used by the diagnostics below.
        try:
            _noop = lambda *a, **k: None
            solver.setJ(_noop, solver._J)
            solver.setF(_noop, solver._b)
            solver.set_form(_noop)
            solver.set_update(_noop)
            solver._J.destroy()
            solver._b.destroy()
            solver._dx.destroy()
            solver._x.destroy()
        except Exception:
            pass
        del solver
        import gc
        gc.collect()
        try:
            PETSc.garbage_cleanup(msh.comm)
        except Exception:
            pass

    # --- diagnostics: per-tag current split, facet-averaged O2, and
    # the constraint check. All currents are A per unit out-of-plane
    # depth.
    if verbose:
        one = fem.Constant(msh, PETSc.ScalarType(1.0))
        dsd = ufl.Measure("ds", domain=msh, subdomain_data=ft)
        cO2 = ufl.split(uh)[cfg.IDX["O2"]]
        rows = []
        for tag in fara:
            It = msh.comm.allreduce(fem.assemble_scalar(fem.form(
                tr.half_cell_current_form(uh, prm, fara, scales,
                    facet_tags=ft, tags=(tag,)))), op=MPI.SUM)
            ln = msh.comm.allreduce(fem.assemble_scalar(
                fem.form(one * dsd(tag))), op=MPI.SUM)
            ca = msh.comm.allreduce(fem.assemble_scalar(
                fem.form(cO2 * dsd(tag))), op=MPI.SUM) / ln
            rows.append((tag, It, ln, ca))
        # share of the anodic (resp. cathodic) total carried by each tag:
        # which phase actually does the work. Anodic and cathodic totals
        # are equal and opposite by the floating-Em constraint.
        Ian = sum(r[1] for r in rows if r[1] > 0) or 1.0
        Ica = sum(-r[1] for r in rows if r[1] < 0) or 1.0
        Isum = sum(r[1] for r in rows)
        for tag, It, ln, ca in rows:
            kind = "anodic  " if It > 0 else "cathodic"
            share = 100.0 * (It / Ian if It > 0 else -It / Ica)
            print(f"    tag {NAMES.get(tag, tag):>8}: I={It:+.3e} A/m "
                  f"| {share:6.2f}% of {kind} "
                  f"| j={It / (ln * scales['L']):+.3e} A/m2 "
                  f"| <cO2>/bulk={ca:.3f} | len_hat={ln:.3f}")
        print(f"    totals: anodic {Ian:.3e} = cathodic {Ica:.3e} A/m "
              f"| sum {Isum:+.2e} (constraint check ~0)")

    Icoup = fem.form(tr.half_cell_current_form(uh, prm, fara, scales,
                                               facet_tags=ft, tags=current_tags))
    I = msh.comm.allreduce(fem.assemble_scalar(Icoup), op=MPI.SUM)
    zt = tuple(t for t in (defect_tags or ()) if t in fara)
    if zt:
        Idef = abs(msh.comm.allreduce(fem.assemble_scalar(fem.form(
            tr.half_cell_current_form(uh, prm, fara, scales,
                                      facet_tags=ft, tags=zt))),
            op=MPI.SUM))
    else:
        Idef = float("nan")
    return float(Emh.x.array[0]), uh, I, Idef


def _prm(scales):
    """Transport parameters with the physical diffusivity ratios and
    species weights of `scales`."""
    prm = tr.default_params()
    prm["D"] = scales["Dhat"]
    prm["DCl"] = scales["DCl_hat"]
    prm["w"] = scales["w"]
    return prm

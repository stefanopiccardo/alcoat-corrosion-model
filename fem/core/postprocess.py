"""core/postprocess.py — field output and current diagnostics.

write_fields: VTX (.bp) output, readable by ParaView >= 5.11, with the
primary fields (hatted) and physically meaningful derived fields:
  phi_V     electrolyte potential [V]      = VT * phi_hat
  pH        -log10(c_H)                     from hatted c_H * c0_H
  pH_OH     14 + log10(c_OH)                from the OH- field
  cO2_molm3 O2 concentration [mol/m3]
  i_mag     |ionic current density| (hatted)
boundary_phi_csv: potential profile along the metal boundary.
per_tag_currents / constraint_check: per-tag Faradaic currents and the
zero-net-current check.
"""
import numpy as np
import ufl
from dolfinx import fem
from dolfinx.io import VTXWriter
from mpi4py import MPI

import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import config as cfg
import transport as tr
from tags import TAGS


def write_fields(u, msh, prm, scales, path="fields.bp"):
    VT = scales["VT"]
    c0 = scales["c0"]
    uc = ufl.split(u)
    c = uc[:6]; phi = uc[6]

    # output space: DG1 is enough for visualisation (ParaView interpolates)
    V1 = fem.functionspace(msh, ("DG", 1))
    Vv = fem.functionspace(msh, ("DG", 1, (msh.geometry.dim,)))

    def project(expr, space):
        f = fem.Function(space)
        f.interpolate(fem.Expression(expr, space.element.interpolation_points))
        return f

    # derived expressions
    phi_V = project(VT * phi, V1); phi_V.name = "phi_V"
    cH = c[cfg.IDX["H"]] * c0[cfg.IDX["H"]]
    # c is in mol/m3, pH is defined on mol/L -> divide by 1000
    # (bulk c_H = 1e-4 mol/m3 = 1e-7 M -> pH 7).
    pH = project(-ufl.ln(ufl.max_value(cH / 1000.0, 1e-30)) / ufl.ln(10.0),
                 V1)
    pH.name = "pH"
    cO2 = project(c[cfg.IDX["O2"]] * c0[cfg.IDX["O2"]], V1); cO2.name = "cO2_molm3"

    # pH from the OH side: pH_OH = 14 + log10(c_OH [mol/L]). Water
    # self-ionization is NOT a reaction in this model, so c_H never
    # responds to the ORR while c_OH does: near the cathodes pH_OH is
    # the physical field, pH is not. They agree in the bulk (both 7).
    cOH = c[cfg.IDX["OH"]] * c0[cfg.IDX["OH"]]
    pH_OH = project(14.0 + ufl.ln(ufl.max_value(cOH / 1000.0, 1e-30))
                    / ufl.ln(10.0), V1)
    pH_OH.name = "pH_OH"

    # ionic current density i = F sum z_k N_k, N_k = -Dhat_k(grad c + z c grad phi)
    Z, D = prm["z"], prm["D"]
    ivec = sum(Z[k] * (-D[k] * (ufl.grad(c[k])
               + Z[k] * c[k] * ufl.grad(phi))) for k in range(6))
    i_mag = project(ufl.sqrt(ufl.dot(ivec, ivec) + 1e-30), V1)
    i_mag.name = "i_mag"

    # raw fields for completeness
    names = ["Na","H","OH","O2","Zn","Al"]
    craw = []
    for k in range(6):
        ck = project(c[k], V1); ck.name = f"c_{names[k]}_hat"; craw.append(ck)

    fields = [phi_V, pH, pH_OH, cO2, i_mag] + craw
    with VTXWriter(msh.comm, path, fields, engine="BP4") as vtx:
        vtx.write(0.0)
    return path


def boundary_phi_csv(u, msh, ft, scales, E_m, path):
    """Metal-boundary potential profile (CSV).

    Columns: tag, x_mm, y_mm, phi_hat, phi_V, E_loc_VSHE with
    E_loc = E_m - VT*phi (the local interfacial driving potential).
    Law-free by design: the local current j(x) follows from the tag and
    the run's kinetic parameters. Called only from write=True branches.
    """
    VT = scales["VT"]
    Lmm = scales["L"] * 1e3
    fdim = msh.topology.dim - 1
    V1 = fem.functionspace(msh, ("CG", 1))
    coords = V1.tabulate_dof_coordinates()[:, :2]
    f = fem.Function(V1)
    f.interpolate(fem.Expression(ufl.split(u)[6],
                                 V1.element.interpolation_points))
    phi_hat = f.x.array.real
    import csv as _csv
    with open(path, "w", newline="") as fh:
        w = _csv.writer(fh)
        w.writerow(["tag", "x_mm", "y_mm", "phi_hat", "phi_V",
                    "E_loc_VSHE"])
        for name, tag in TAGS.items():
            facets = ft.find(tag)
            if not len(facets):
                continue
            dofs = fem.locate_dofs_topological(V1, fdim, facets)
            for d in np.asarray(dofs).ravel():
                ph = float(phi_hat[d])
                w.writerow([name, coords[d, 0] * Lmm,
                            coords[d, 1] * Lmm, ph, VT * ph,
                            E_m - VT * ph])
    return path


def per_tag_currents(u, prm, fara, scales, ft):
    """Faradaic current of each metal tag, A per m of out-of-plane depth
    (>0 anodic, <0 cathodic)."""
    return {t: float(MPI.COMM_WORLD.allreduce(fem.assemble_scalar(fem.form(
        tr.half_cell_current_form(u, prm, fara, scales,
                                  facet_tags=ft, tags=(t,)))), op=MPI.SUM))
            for t in fara}


def constraint_check(u, prm, fara, scales, ft, rel_tol=1e-4):
    """Zero-net-current check: |sum over all metal tags of the Faradaic
    current| / anodic total; > rel_tol flags constraint_ok=False. The
    drift grows with problem size (1e-16 to ~1e-7 relative on meshes of
    10^4-10^5 cells); it is a tripwire, not a fix."""
    per = per_tag_currents(u, prm, fara, scales, ft)
    Isum = float(sum(per.values()))
    Ian = float(sum(v for v in per.values() if v > 0)) or 1.0
    rel = abs(Isum) / Ian
    return {"constraint_sum_Apm": Isum, "constraint_rel": rel,
            "constraint_ok": bool(rel <= rel_tol)}

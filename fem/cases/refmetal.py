"""cases/refmetal.py -- SINGLE reference metal (pure Zn, AA1050) under a
sessile droplet or a thin electrolyte film: no steel, no scratch.

Physics: one metal surface carries BOTH half-reactions (free
corrosion):
    j_a = KL law form of kinetics/laws.j_anodic with the reference-metal
          parameters of kinetics/params_ref.py (Tafel = KL with s_pl = 0
          and a far-anodic pin; passive = KL plateau at j_pass),
    j_c = Tafel ORR first order in O2 (laws.j_cathodic), or a
          potential-independent O2 mass-transfer law if the source only
          gives a limiting current.
The corrosion potential E_m is set by the zero-net-current constraint
on that single surface. The solver's reported `I` on current_tags is
the NET current (= 0 here by construction), so the corrosion current
is integrated from the ANODIC partial current directly
(`_anodic_current`), in A per m out-of-plane; divided by the wetted
length it is the rate per m2 of wetted surface.

Geometry: droplet = mesher.droplet_cap (plane mode, contact angle
43.6 deg), chord 2 R_d, scale L = R_d, O2 Robin cap (Sh = 2). Film =
mesher.planar_layer: a closed film of thickness h over a 1 mm length,
O2 Robin top with a large Biot number (gas side not limiting), all
other species no-flux, insulated sides.

All kinetic parameters are [LIT]/[ASSUMED] with sources in
kinetics/params_ref_values.py.

Run (conda env):
  python3 cases/refmetal.py --metal Zn --geom droplet --Rd_mm 1.15 --cNaCl 500
  python3 cases/refmetal.py --metal AA1050 --geom film --h_um 1,5,50 --cNaCl 500
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import cases.galvanic as G                      # noqa: E402
import cases.droplet as D                       # noqa: E402
import core.config as cfg                       # noqa: E402
from core.tags import MATRIX, TOP               # noqa: E402
from core import paths as PATHS                 # noqa: E402
from core.postprocess import constraint_check   # noqa: E402
from geometry import mesher                     # noqa: E402
from kinetics import laws                       # noqa: E402
import params_ref as PR                         # noqa: E402

THETA_DEG = 43.6         # droplet contact angle (H_d = 0.4 R_d)
KG_HAT_FILM = 1.0e5      # film O2 Robin Biot number (Bi = 100 at h = 1 um)


def _em0(spec, cO2, delta_m):
    """0D presolve: anodic law vs ORR fed through a 1D O2 path of
    length delta (film thickness or ~0.7 H_d)."""
    a = 4.0 * laws.F * laws.D_O2 / delta_m           # transport A/m2 per mol/m3
    cth = spec["cathodic"]

    def jc(E):
        if "k_c" in cth:
            keff = cth["k_c"] * (laws.D_O2 / delta_m) / (cth["k_c"] + laws.D_O2 / delta_m)
            return 4.0 * laws.F * keff * cO2
        J = -laws.j_cathodic(E, cth["c_ref"], cth)         # kinetic at c_ref
        c_s = a * cO2 / (J / cth["c_ref"] + a)             # surface O2
        return J * c_s / cth["c_ref"]

    lo, hi = -1.6, 0.5
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = ((mid, hi) if laws.j_anodic(mid, spec["anodic"]) < jc(mid)
                  else (lo, mid))
    return 0.5 * (lo + hi)


def _anodic_current(uh, Em, spec, scales, ft, msh):
    """Integral of the ANODIC partial current over the metal, A per m
    out-of-plane (physical), via the same law used in the residual."""
    import ufl
    from dolfinx import fem
    from mpi4py import MPI
    phi_hat = ufl.split(uh)[6]
    E = Em - scales["VT"] * phi_hat
    ja = laws.j_anodic(E, spec["anodic"], ufl)
    ds = ufl.Measure("ds", domain=msh, subdomain_data=ft)
    val = fem.assemble_scalar(fem.form(ja * ds(MATRIX)))
    return msh.comm.allreduce(val, op=MPI.SUM) * scales["L"]


def run_refmetal(metal="Zn", geom="droplet", Rd_mm=1.15, h_um=5.0,
                 L_film_mm=1.0, cNaCl=10.0, cO2_bulk=None,
                 kin_variant="central", dt_hat=None, max_steps=40,
                 tol_mV=0.1, tol_resid=0.005, tol_I_rel=0.005,
                 family="CG", p=1, h_surf=None, verbose=True, tag="ref",
                 march_all=False):
    spec = PR.spec(metal, kin_variant, cNaCl)
    if geom == "droplet":
        L = Rd_mm * 1e-3
        chord_hat = 2.0
        depth_m = 0.7 * float(np.tan(np.radians(THETA_DEG) / 2.0)) * L
        dt_hat = 0.05 if dt_hat is None else dt_hat
    elif geom == "film":
        L = L_film_mm * 1e-3
        chord_hat = 1.0
        depth_m = h_um * 1e-6
        dt_hat = 0.02 if dt_hat is None else dt_hat
    else:
        raise ValueError(geom)
    scales = D._scales_droplet(L, cNaCl, cO2_bulk)
    cO2b = scales["c0"][cfg.IDX["O2"]]
    t_scale = L * L / scales["D0"]
    segs = [(0.0, chord_hat, "matrix")]
    name = (f"{tag}_{metal}_{kin_variant}_{geom}_"
            + (f"Rd{D._sanitize(Rd_mm)}" if geom == "droplet"
               else f"h{D._sanitize(h_um)}")
            + f"_c{D._sanitize(cNaCl)}")
    if geom == "droplet":
        hs = h_surf or (1.0 / 400.0)
        path, ncell = mesher.droplet_cap(
            segs, contact_angle_deg=THETA_DEG, mode="plane",
            h_surf=hs, h_bulk=chord_hat / 20.0,
            out=PATHS.mesh(f"{name}.msh"))
        kg = 2.0 * D.D_O2_AIR / (2.0 * L)
        kg_hat = kg * L / scales["D0"]
    else:
        depth_hat = depth_m / L
        h_cell = depth_hat / 4.0
        hs = h_surf or min(1.0 / 400.0, h_cell)
        path, ncell = mesher.planar_layer(
            segs, depth=depth_hat, h_surf=hs, h_bulk=h_cell,
            out=PATHS.mesh(f"{name}.msh"))
        kg_hat = KG_HAT_FILM
    md = G.read_from_msh(path, G.MPI.COMM_WORLD, gdim=2)
    msh, ft = md.mesh, md.facet_tags
    prm = G._prm(scales)
    W, R = G._spaces(msh, family, p)

    def builder(Em, amp, bfac=1.0):
        s = {MATRIX: {"anodic": G._brise(spec["anodic"], bfac),
                      "cathodic": spec["cathodic"], "xj": spec["xj"]}}
        return cfg.make_faradaic(s, Em, scales, amp=amp)

    em0_fn = lambda bf: _em0(   # noqa: E731
        {"anodic": G._brise(spec["anodic"], bf), "cathodic": spec["cathodic"]},
        cO2b, depth_m)
    robin = {TOP: [(kg_hat, 1.0, cfg.IDX["O2"])]}
    kwc = dict(dirichlet=None, ft=ft, bc_mode="strong",
               metal_tags=(MATRIX,), current_tags=(MATRIX,), defect_tags=(),
               robin=robin, pin_fn=(G._pin_phi_dof_full if geom == "droplet"
                                    else G._pin_phi_dof_full))
    u_prev = G.fem.Function(W)
    for i in range(6):
        Wi, dm = W.sub(i).collapse()
        gg = G.fem.Function(Wi)
        gg.x.array[:] = 1.0
        u_prev.x.array[dm] = gg.x.array
    st = {"uh": None, "Em": None}

    def step(n):
        first = n == 1
        Em, u, I, Iz = G.solve_couple(
            W, R, prm, builder, scales, family, p,
            amp_sched=(G.AMP_DENSE2 if first else (1.0,)),
            # NO b_rise continuation: the reference laws (20-70 mV/dec)
            # are not stiff, and the b x4 -> x2 re-centring pivots a
            # Tafel line about a pin decades away from the operating
            # point (Newton fails at b x2 for thin AA1050 films). The
            # amp ramp alone is the continuation here.
            stiff_sched=G.STIFF_DEFAULT,
            em0_fn=(em0_fn if first else None),
            Em0=(st["Em"] if st["Em"] is not None else em0_fn(1.0)),
            prestage=first, uh0=st["uh"], u_prev=u_prev,
            dt_hat=dt_hat, verbose=verbose and first, **kwc)
        st["uh"] = u
        st["Em"] = Em
        u_prev.x.array[:] = u.x.array
        Ia = _anodic_current(u, Em, spec, scales, ft, msh)
        return Em, Ia, Ia          # anodic current as the marched channel

    if verbose:
        print(f"[refmetal {name}] {metal} {kin_variant} {geom} L={L*1e3:.3g} mm"
              f" depth={depth_m*1e6:.3g} um cNaCl={cNaCl} cO2={cO2b:.4f}"
              f" cells={ncell} em0={em0_fn(1.0):+.4f} V"
              f" t_scale={t_scale:.0f} s dt={dt_hat*t_scale:.1f} s")
    t0 = time.perf_counter()
    # local marcher: same rule as D._time_march but the tail extrapolation
    # is not trusted before 5 steps (at n = 3 the tail ratio is still
    # rising and est_resid under-estimates the remaining error)
    if march_all:          # run every row to max_steps
        tol_mV = tol_resid = tol_I_rel = 0.0
    hist = []
    for n_ in range(1, max_steps + 1):
        E_, I_, Iz_ = step(n_)
        hist.append((n_, n_ * dt_hat * t_scale, E_, I_, Iz_))
        stop, est_a, _e = D._plateau_reached(hist, tol_mV, tol_resid, tol_I_rel)
        if verbose:
            print(f"  step {n_:3d} t={n_*dt_hat*t_scale:7.1f} s: E={E_:+.5f} V"
                  f" | I_anodic={1e3*I_:.4f} uA/mm")
        if stop and n_ >= 5:
            break
    wall = time.perf_counter() - t0
    n, t_s, Em, Ia, _ = hist[-1]
    stop, est_a, _e = D._plateau_reached(hist, tol_mV, tol_resid, tol_I_rel)
    # `converged` = the default stop predicate (0.1 mV, 0.5 %, 0.5 %) on
    # the final history, so a forced long march is assessed by the same
    # rule as a stopped one; the two channels are the same current here
    # (Em, Ia, Ia), so the cross-channel guard of _plateau_reached
    # cannot fire.
    stop_c = D._plateau_reached(hist, 0.1, 0.005, 0.005)[0]
    I_inf = est_a["I_inf_est"] if est_a else Ia
    # potential seen by the metal SURFACE: E_surf = Em - VT*phi; the
    # gauge (phi = 0) sits at the left contact point of the cap, so in a
    # dilute droplet Em and E_surf differ by the ohmic drop (exported)
    from dolfinx import fem as _fem
    import ufl as _ufl
    _V1 = _fem.functionspace(msh, ("CG", 1))
    _phi = _fem.Function(_V1)
    _phi.interpolate(_fem.Expression(_ufl.split(st["uh"])[6],
                                     _V1.element.interpolation_points))
    _md = G.fem.locate_dofs_topological(_V1, msh.topology.dim - 1,
                                        ft.find(MATRIX))
    _pm = _phi.x.array[_md] * scales["VT"]
    phi_range_metal_V = float(_pm.max() - _pm.min())
    phi_mean_metal_V = float(_pm.mean())
    # the pinned gauge node (phi == 0 exactly) can sit off the smooth
    # field; report the field WITHOUT it as well
    _np = _pm[_pm != 0.0] if (_pm != 0.0).sum() >= 2 else _pm
    phi_range_nopin_V = float(_np.max() - _np.min())
    E_surf_median_V = float(Em - float(__import__("numpy").median(_pm)))
    E_surf_min_V = float(Em - _pm.max())
    E_surf_max_V = float(Em - _pm.min())
    wet_len = chord_hat * L                        # m per m out-of-plane
    j_area = I_inf / wet_len                       # A/m2 of wetted surface
    cc = constraint_check(st["uh"], prm, builder(st["Em"], 1.0), scales, ft)
    # one tag carries both branches: normalise the net current by the
    # ANODIC partial current (the positive per-tag total is undefined)
    cc["constraint_rel"] = abs(cc["constraint_sum_Apm"]) / max(abs(Ia), 1e-30)
    cc["constraint_ok"] = bool(cc["constraint_rel"] <= 1e-4)
    out = dict(metal=metal, kin_variant=kin_variant, geom=geom,
               Rd_mm=(Rd_mm if geom == "droplet" else ""),
               h_um=(h_um if geom == "film" else ""), cNaCl=cNaCl,
               cO2_bulk=cO2b,
               E_VSHE=Em, I_anodic_Apm=Ia, I_anodic_inf_Apm=I_inf,
               j_corr_A_m2=j_area, wet_len_m=wet_len,
               n_steps=n, t_plateau_s=t_s,
               converged=bool((len(hist) < max_steps) or stop or stop_c),
               march_all=march_all, phi_range_metal_V=phi_range_metal_V,
               phi_range_nopin_V=phi_range_nopin_V,
               E_surf_median_V=E_surf_median_V,
               phi_mean_metal_V=phi_mean_metal_V, E_surf_min_V=E_surf_min_V,
               E_surf_max_V=E_surf_max_V,
               # constraint_rel/ok are re-normalised above by the ANODIC
               # partial current (the postprocess default divides by the
               # positive per-tag total, undefined for one tag carrying
               # both branches)
               constraint_sum_Apm=cc.get("constraint_sum_Apm"),
               constraint_ok=cc.get("constraint_ok"),
               constraint_rel=cc.get("constraint_rel"),
               cells=ncell, elapsed_s=wall, tag=name,
               hist=[(k, t, e, i) for (k, t, e, i, _) in hist])
    if verbose:
        print(f"  RESULT {name}: E={Em:+.5f} V  j_corr={j_area:.4g} A/m2 "
              f"({n} steps, {wall:.0f} s, converged={out['converged']})")
    return out


KEYS = ["metal", "kin_variant", "geom", "Rd_mm", "h_um", "cNaCl",
        "ok", "E_VSHE", "j_corr_A_m2", "I_anodic_inf_Apm", "I_anodic_Apm",
        "wet_len_m", "cO2_bulk", "n_steps", "t_plateau_s", "converged",
        "march_all", "phi_range_metal_V", "phi_range_nopin_V",
        "E_surf_median_V", "phi_mean_metal_V",
        "E_surf_min_V", "E_surf_max_V",
        "constraint_sum_Apm", "constraint_ok", "constraint_rel", "cells",
        "elapsed_s", "tag", "error"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metal", default="Zn")
    ap.add_argument("--variant", default="central",
                    help="comma list of params_ref variants")
    ap.add_argument("--geom", default="droplet", choices=("droplet", "film"))
    ap.add_argument("--Rd_mm", default="1.15")
    ap.add_argument("--h_um", default="5")
    ap.add_argument("--cNaCl", default="10")
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--march_all", action="store_true",
                    help="run to max_steps (one numerical family) and "
                         "write the per-step history next to --out")
    ap.add_argument("--dt_hat", type=float, default=None,
                    help="override the marcher time step (hatted)")
    a = ap.parse_args()
    rows = []
    if a.resume and a.out and os.path.exists(a.out):
        rows = [r for r in csv.DictReader(open(a.out)) if r["ok"] == "True"]
    done = {r["tag"] for r in rows}
    sizes = ([float(x) for x in a.Rd_mm.split(",")] if a.geom == "droplet"
             else [float(x) for x in a.h_um.split(",")])
    for var in a.variant.split(","):
        for c in [float(x) for x in a.cNaCl.split(",")]:
            for sz in sizes:
                kw = dict(metal=a.metal, geom=a.geom, cNaCl=c,
                          kin_variant=var, dt_hat=a.dt_hat,
                          march_all=a.march_all)
                kw["Rd_mm" if a.geom == "droplet" else "h_um"] = sz
                try:
                    r = run_refmetal(**kw)
                    if r["tag"] in done:
                        continue
                    r["ok"] = True
                    if a.out:            # per-step history
                        hp = os.path.join(os.path.dirname(a.out) or ".",
                                          f"refhist_{r['tag']}.csv")
                        with open(hp, "w", newline="") as fh:
                            hw = csv.writer(fh)
                            hw.writerow(["n", "t_s", "E_VSHE", "I_anodic_Apm"])
                            hw.writerows(r["hist"])
                except Exception as e:
                    print(f"  FAILED {kw}: {e!r}")
                    r = dict(kw, ok=False, error=repr(e)[:200])
                rows.append({k: r.get(k, "") for k in KEYS})
                if a.out:
                    with open(a.out, "w", newline="") as fh:
                        w = csv.DictWriter(fh, fieldnames=KEYS)
                        w.writeheader()
                        w.writerows(rows)
    return rows


if __name__ == "__main__":
    main()

"""cases/droplet.py — droplet scales and the pure (dolfinx-free) time
marcher with its plateau stop rule, used by cases/refmetal.py.

TRANSIENT: a closed droplet has NO steady state for dissolving species
(take the test function w = 1 in the steady weak form: the residual
reduces to -INT g_k ds != 0). The run is a BDF1 transient from a
uniform initial state to the O2 plateau, and the plateau is the
reported state. The mass term lives in
transport.build_residual_faradaic (u_prev/dt); solve_couple threads it.

CAP BC: O2 Robin by default, physical gas-side conductance
k_g = Sh*D_O2_air/(2 R_d), Sh = 2, giving kg_hat = k_g R_d/D0 ~ 1e4:
Dirichlet-like in magnitude but with a BOUNDED flux at the triple
point.
"""
import os as _os
for _k, _v in (("FI_PROVIDER", "sockets"), ("FI_TCP_IFACE", "lo0")):
    if not _os.environ.get(_k):
        _os.environ[_k] = _v

import csv
import os
import sys

import numpy as np

_r = os.path.join(os.path.dirname(__file__), "..")
for _p in (_r, os.path.join(_r, "core"), os.path.join(_r, "kinetics")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cases import galvanic as G
import config as cfg
import laws

D_O2_AIR = 2.0e-5          # m2/s [LIT] O2 in air at ~21 C


def _scales_droplet(Rd_m, cNaCl=500.0, cO2_bulk=None):
    """Droplet scales: L = R_d (the droplet's own length scale)."""
    sc = cfg.default_scales(L=Rd_m, cNaCl=cNaCl)
    # Setschenow: off the 0.5 M reference point the air-saturated O2
    # follows laws.c_o2_sat (anchored AT 0.5 M, so the cNaCl == 500.0
    # path below is untouched). An explicit cO2_bulk still overrides.
    if cO2_bulk is None and cNaCl != 500.0:
        cO2_bulk = laws.c_o2_sat(cNaCl)
    if cO2_bulk is not None:
        sc["c0"][cfg.IDX["O2"]] = cO2_bulk
        sc["w"] = [c / sc["cref"] for c in sc["c0"]]
    return sc


def _rel_change(a, b):
    """|a-b| / |b|, safe at b = 0."""
    d = abs(b)
    return abs(a - b) / d if d > 1e-30 else (0.0 if abs(a) < 1e-30
                                             else float("inf"))


def _tail_extrap(a, b, c, noise=1e-9):
    """Geometric-tail extrapolation of a decaying sequence from three
    successive values a, b, c (= x_{n-2}, x_{n-1}, x_n).

    Returns (x_inf, resid, r, valid):
      x_inf  extrapolated limit  c + d2 * r / (1 - r)   (= c on a trip)
      resid  |x_inf - c| / |x_inf|  -- the ESTIMATED remaining distance
      r      decay ratio d2 / d1
      valid  False if the tail guard tripped: r outside (0.02, 0.98)
             (r>=1 not decaying; r<=0 oscillating/noise) OR |d1| at the
             noise floor (already flat). On a trip do NOT stop on `resid`.

    A per-STEP stop rule bounds the step, not the REMAINING distance:
    on a slow tail (r -> 1) a fixed per-step tolerance leaves a large
    residual. This bounds the residual instead: R = d2 * r / (1 - r)
    is the sum of the remaining geometric tail."""
    d1, d2 = b - a, c - b
    scale = max(abs(a), abs(b), abs(c), 1e-30)
    if abs(d1) < noise * scale:          # already flat -> E criterion governs
        return c, 0.0, 0.0, False
    r = d2 / d1
    if not (0.02 < r < 0.98):            # not decaying / oscillating
        return c, float("inf"), r, False
    x_inf = c + d2 * r / (1.0 - r)
    resid = abs(x_inf - c) / max(abs(x_inf), 1e-30)
    return x_inf, resid, r, True


def _tail_est(a, b, c):
    """Auditable per-channel tail estimate for the summary/CSV."""
    x_inf, resid, r, valid = _tail_extrap(a, b, c)
    return {"I_inf_est": x_inf, "est_resid": resid, "tail_r": r,
            "guard_tripped": not valid}


def _plateau_reached(hist, tol_mV, tol_resid, tol_I_rel):
    """Pure stop predicate. Returns (stop, est_a, est_d).

    Requires >=3 points and a settled E (|dE| < tol_mV); then stops when
    the EXTRAPOLATED remaining residual of BOTH currents is < tol_resid.
    When a channel's tail guard trips it falls back to the per-step
    rule (|dI/I| < tol_I_rel) for that channel, deliberately: a tripped
    guard means the tail is flat (per-step ~0, stop) or not decaying
    (per-step large, keep marching), and the per-step rule gives the
    right answer in both. est_a/est_d are the auditable tail dicts (or
    None before step 3).

    CROSS-CHANNEL GUARD: I_defect <= I_anodic always holds physically
    (the defect current is a subset of the total anodic current). The
    two channels are extrapolated INDEPENDENTLY, so near the noise
    floor their limits can cross unphysically. If I_inf_defect >
    I_inf_anodic, neither tail is trustworthy this step -> trip BOTH
    guards (per-step fallback) and reset I_inf_est to I_n."""
    n = len(hist)
    if n < 2:
        return False, None, None
    E, I, Iz = hist[-1][2], hist[-1][3], hist[-1][4]
    pE, pI, pIz = hist[-2][2], hist[-2][3], hist[-2][4]
    dE = abs(E - pE) * 1e3
    rel_I, rel_Iz = _rel_change(I, pI), _rel_change(Iz, pIz)
    if n < 3:
        return False, None, None
    est_a = _tail_est(hist[-3][3], hist[-2][3], I)
    est_d = _tail_est(hist[-3][4], hist[-2][4], Iz)
    # unphysical crossing of the two independent extrapolations
    if (not est_a["guard_tripped"] and not est_d["guard_tripped"]
            and est_d["I_inf_est"] > est_a["I_inf_est"] * (1.0 + 1e-6)):
        est_a = {"I_inf_est": I, "est_resid": 0.0,
                 "tail_r": est_a["tail_r"], "guard_tripped": True}
        est_d = {"I_inf_est": Iz, "est_resid": 0.0,
                 "tail_r": est_d["tail_r"], "guard_tripped": True}
    ok_a = (rel_I < tol_I_rel if est_a["guard_tripped"]
            else est_a["est_resid"] < tol_resid)
    ok_d = (rel_Iz < tol_I_rel if est_d["guard_tripped"]
            else est_d["est_resid"] < tol_resid)
    stop = (dE < tol_mV) and ok_a and ok_d
    return stop, est_a, est_d


def _time_march(step_fn, dt_hat, t_scale_s, max_steps=40, tol_mV=0.1,
                tol_resid=0.005, tol_I_rel=0.005, verbose=True,
                min_steps=1):
    """Pure BDF1 marcher (unit-tested): step_fn(n) -> (E, I, Iz).

    Stops when BOTH observables have settled: |dE| < tol_mV AND the
    EXTRAPOLATED remaining residual of I_anodic and I_defect < tol_resid
    (see _plateau_reached). `tol_I_rel` is the per-step fallback when
    the tail guard trips.

    Why both: E and the currents are decoupled and E settles FIRST,
    while the currents still follow the slower O2 tail. Stopping on E
    alone over-reports the currents by a few per cent, one-signed.

    Set tol_resid=0.0 AND tol_I_rel=0.0 to disable both criteria (runs
    to max_steps). min_steps: do not stop before this many steps (the
    geometric-tail ratio is still rising at n = 3, because step 1 is
    the cold-start solve)."""
    hist = []
    for n in range(1, max_steps + 1):
        E, I, Iz = step_fn(n)
        t_s = n * dt_hat * t_scale_s
        hist.append((n, t_s, E, I, Iz))
        stop, est_a, est_d = _plateau_reached(hist, tol_mV, tol_resid,
                                              tol_I_rel)
        if verbose:
            if len(hist) >= 2:
                p = hist[-2]
                dE = abs(E - p[2]) * 1e3
                dI = max(_rel_change(I, p[3]), _rel_change(Iz, p[4]))
                rtag = (f" r={est_a['tail_r']:.2f}/{est_d['tail_r']:.2f}"
                        f" resid={1e2*est_a['est_resid']:.2f}/"
                        f"{1e2*est_d['est_resid']:.2f}%" if est_a else "")
                tail = f" | dE={dE:.3f} mV dI={1e2*dI:.2f}%{rtag}"
            else:
                tail = ""
            print(f"  step {n:3d} t={t_s:7.1f} s: E={E:+.5f} V | "
                  f"I_anodic={1e3*I:.3f} uA/mm | "
                  f"I_defect={1e3*Iz:.3f} uA/mm{tail}")
        if stop and n >= min_steps:
            if verbose:
                print(f"  plateau: |dE| < {tol_mV} mV/step AND est. "
                      f"residual < {1e2*tol_resid:g}% (both currents) "
                      f"after {n} steps ({t_s:.0f} s)")
            break
    return hist


# --- parameter-tagged filenames + summary (all pure) -----------------
def _sanitize(x):
    """Filesystem-safe numeric token: 1.15 -> 1p15, -0.68 -> m0p68."""
    return f"{x:g}".replace("-", "m").replace(".", "p")


def _summary(name, hist, run_tag, mesh_path, csv_path, o2_mode,
             kg_hat, theta_deg, rho, tc_hat, max_steps, tol_mV,
             full_factor=2.0, tol_resid=0.005, tol_I_rel=0.005):
    """Build the returned summary dict from the marcher history.

    Currents in `hist` are the SOLVED current over the meshed metal
    boundary. `full_factor` maps that to the whole-domain current:
      2.0  right-half symmetric mesh -> x2;
      1.0  full mesh, where BOTH sides are meshed.
    Potential E is intensive and is NEVER scaled. `converged` = the
    marcher hit the plateau (BOTH the E and the extrapolated-residual
    criterion) before max_steps, or satisfies both on the final step.

    Carries the tail estimate per channel (I_inf_est, est_resid,
    tail_r, guard_tripped). The tail-extrapolated plateau I_inf
    (`*_inf_full_Apm`) is the headline current; the raw I_n columns
    (`I_anodic_full_Apm`) are kept alongside. When a guard trips, I_inf
    resets to I_n so the headline is never worse than the raw value."""
    n, t_s, E, I_solve, Iz_solve = hist[-1]
    if len(hist) >= 2:
        p = hist[-2]
        last_dmV = abs(E - p[2]) * 1e3
        last_dI = max(_rel_change(I_solve, p[3]),
                      _rel_change(Iz_solve, p[4]))
    else:
        last_dmV = last_dI = float("nan")
    stop, est_a, est_d = _plateau_reached(hist, tol_mV, tol_resid,
                                          tol_I_rel)
    # a forced march (tolerances 0) is assessed by the default predicate
    # on its final history; identical to `stop` otherwise
    converged = ((len(hist) < max_steps) or stop
                 or _plateau_reached(hist, 0.1, 0.005, 0.005)[0])
    # tail estimate. Falls back to the reported I_n when there are <3
    # points (estimate undefined) -> conservative, resid=0.
    if est_a is None:
        est_a = {"I_inf_est": I_solve, "est_resid": 0.0,
                 "tail_r": float("nan"), "guard_tripped": True}
        est_d = {"I_inf_est": Iz_solve, "est_resid": 0.0,
                 "tail_r": float("nan"), "guard_tripped": True}
    return {
        "name": name, "tag": run_tag,
        "E_plateau_VSHE": E,
        "I_anodic_solve_Apm": I_solve,      # raw, over the meshed metal
        "I_defect_solve_Apm": Iz_solve,
        "I_anodic_full_Apm": full_factor * I_solve,   # whole domain
        "I_defect_full_Apm": full_factor * Iz_solve,
        "full_factor": full_factor,
        # extrapolated plateau
        "I_anodic_inf_solve_Apm": est_a["I_inf_est"],
        "I_defect_inf_solve_Apm": est_d["I_inf_est"],
        "I_anodic_inf_full_Apm": full_factor * est_a["I_inf_est"],
        "I_defect_inf_full_Apm": full_factor * est_d["I_inf_est"],
        "I_anodic_est_resid": est_a["est_resid"],
        "I_defect_est_resid": est_d["est_resid"],
        "I_anodic_tail_r": est_a["tail_r"],
        "I_defect_tail_r": est_d["tail_r"],
        "tail_guard_tripped": est_a["guard_tripped"] or est_d["guard_tripped"],
        "n_steps": n, "t_plateau_s": t_s,
        "converged": bool(converged), "last_dE_mV": last_dmV,
        "last_dI_rel": last_dI,
        "tol_mV": tol_mV, "tol_resid": tol_resid, "tol_I_rel": tol_I_rel,
        "max_steps": max_steps,
        "o2_mode": o2_mode, "kg_hat": kg_hat,
        "theta_deg": theta_deg, "rho": rho, "tc_hat": tc_hat,
        "mesh_path": mesh_path, "csv_path": csv_path,
        "hist": hist,
    }

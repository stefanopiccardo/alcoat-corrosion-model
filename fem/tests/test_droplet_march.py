"""Pure unit tests for the extrapolated-tail plateau stop of the marcher.

No dolfinx/gmsh: the marcher, its stop predicate and the summary are pure.
Run anywhere:  python3 tests/test_droplet_march.py  (or pytest)."""
import math
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.join(_HERE, "..")
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from cases.droplet import (_tail_extrap, _plateau_reached, _time_march,
                           _summary)


def test_geometric_tail_exact():
    """A pure geometric decay c_n = L + A r^n is recovered exactly:
    x_inf == L and resid == |L-c|/|L|."""
    L, A, r = 0.644, 0.1, 0.5
    seq = [L + A * r ** n for n in range(1, 6)]
    a, b, c = seq[2], seq[3], seq[4]           # any three consecutive
    x_inf, resid, rr, valid = _tail_extrap(a, b, c)
    assert valid
    assert abs(x_inf - L) < 1e-12, x_inf
    assert abs(rr - r) < 1e-12, rr
    assert abs(resid - abs(L - c) / abs(L)) < 1e-12
    print("test_geometric_tail_exact OK")


def test_guard_rejects_nondecaying_and_flat():
    # r >= 1 (growing / not decaying) -> invalid, resid = inf
    _, resid, r, valid = _tail_extrap(0.0, 1.0, 2.5)   # d1=1, d2=1.5, r=1.5
    assert not valid and math.isinf(resid), (r, resid)
    # r <= 0 (sign flip) -> invalid
    _, _, r, valid = _tail_extrap(0.0, 1.0, 0.5)       # d1=1, d2=-0.5, r=-0.5
    assert not valid and r < 0
    # flat (d1 at noise floor) -> invalid, resid 0, E-criterion governs
    x_inf, resid, _, valid = _tail_extrap(1.0, 1.0, 1.0)
    assert not valid and resid == 0.0 and x_inf == 1.0
    print("test_guard_rejects_nondecaying_and_flat OK")


def _hist_from_currents(cur, dE_per_step=0.0, E0=-0.73):
    """Build a marcher hist [(n,t,E,I,Iz)] with E already settled (so the
    stop is governed by the current criterion) and I==Iz==cur[n]."""
    h = []
    for n, c in enumerate(cur, start=1):
        E = E0 + dE_per_step * n          # constant step in E -> |dE| fixed
        h.append((n, float(n), E, c, c))
    return h


def test_stops_on_residual_not_perstep():
    """A slow tail (r=0.7): the per-step rule (tol_I_rel=0.005) would
    stop early with a big residual left; the tail rule keeps marching
    until the ESTIMATED residual clears tol_resid."""
    L, A, r = 1.0, 0.5, 0.7
    cur = [L + A * r ** n for n in range(1, 41)]
    hist = []
    old_stop_step = tail_stop_step = None
    for n, c in enumerate(cur, start=1):
        hist.append((n, float(n), -0.73, c, c))       # E flat -> dE=0 < tol
        # old per-step rule
        if old_stop_step is None and n >= 2:
            rel = abs(cur[n - 1] - cur[n - 2]) / abs(cur[n - 1])
            if rel < 0.005:
                old_stop_step = n
        stop, _, _ = _plateau_reached(hist, tol_mV=0.1, tol_resid=0.005,
                                      tol_I_rel=0.005)
        if tail_stop_step is None and stop:
            tail_stop_step = n
    # tail rule must stop LATER (bounds residual) and closer to L
    assert old_stop_step is not None and tail_stop_step is not None
    assert tail_stop_step > old_stop_step, (old_stop_step, tail_stop_step)
    resid_old = abs(cur[old_stop_step - 1] - L) / L
    resid_tail = abs(cur[tail_stop_step - 1] - L) / L
    assert resid_tail < resid_old and resid_tail < 0.006, (resid_old, resid_tail)
    print(f"test_stops_on_residual_not_perstep OK "
          f"(old@{old_stop_step} resid {1e2*resid_old:.2f}%, "
          f"tail@{tail_stop_step} resid {1e2*resid_tail:.2f}%)")


def test_summary_carries_audit_fields():
    """_summary must expose I_inf_est / est_resid / tail_r / guard flag."""
    L, A, r = 0.5, 0.2, 0.5
    cur = [L + A * r ** n for n in range(1, 11)]
    hist = _hist_from_currents(cur)
    S = _summary("t", hist, "tag", "m", "c", "robin", 1e4, 43.6,
                 0.43, 0.087, max_steps=40, tol_mV=0.1, full_factor=1.0)
    for k in ("I_anodic_inf_full_Apm", "I_anodic_est_resid",
              "I_anodic_tail_r", "tail_guard_tripped",
              "I_defect_inf_full_Apm", "I_defect_est_resid"):
        assert k in S, k
    # extrapolated limit lands on L; headline stays I_n (not I_inf)
    assert abs(S["I_anodic_inf_full_Apm"] - L) < 1e-9, S["I_anodic_inf_full_Apm"]
    assert S["I_anodic_full_Apm"] == cur[-1]
    print("test_summary_carries_audit_fields OK")


def test_cross_channel_guard():
    """When the independent extrapolations cross unphysically
    (I_inf_defect > I_inf_anodic) BOTH channels fall back to the per-step
    rule and I_inf resets to I_n; on clean data (defect below anodic) the
    guard is inert."""
    E = -0.73                                   # settled -> dE = 0
    # anodic -> 1.000, defect -> 1.004 (overshoots anodic) : crossing
    hist = [(1, 1., E, 1.04, 0.980),
            (2, 2., E, 1.02, 0.992),
            (3, 3., E, 1.01, 0.998)]
    stop, est_a, est_d = _plateau_reached(hist, tol_mV=0.1,
                                          tol_resid=0.005, tol_I_rel=0.005)
    assert est_a["guard_tripped"] and est_d["guard_tripped"], (est_a, est_d)
    assert est_a["I_inf_est"] == 1.01 and est_d["I_inf_est"] == 0.998
    assert stop is False        # per-step fallback: still ~1%/step -> no stop
    # clean: defect -> 0.990 (below anodic 1.000) -> guard inert
    clean = [(1, 1., E, 1.04, 0.960),
             (2, 2., E, 1.02, 0.975),
             (3, 3., E, 1.01, 0.9825)]
    _, ea, ed = _plateau_reached(clean, tol_mV=0.1, tol_resid=0.005,
                                 tol_I_rel=0.005)
    assert not ea["guard_tripped"] and not ed["guard_tripped"], (ea, ed)
    assert ed["I_inf_est"] < ea["I_inf_est"]     # physical ordering intact
    print("test_cross_channel_guard OK")


if __name__ == "__main__":
    for f in (test_geometric_tail_exact,
              test_guard_rejects_nondecaying_and_flat,
              test_stops_on_residual_not_perstep,
              test_summary_carries_audit_fields):
        f()
    test_cross_channel_guard()
    print("all droplet-march tests OK")

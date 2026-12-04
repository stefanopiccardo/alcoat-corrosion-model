"""tests/test_anchors.py — regression anchors (SLOW: full FEM solves).

Three literature-parameter cases with their reference results. Any
change to core/, kinetics/, geometry/ or cases/ must reproduce them.
On the reference stack (environment.yml, macOS arm64) the agreement is
bit-exact; on another OS or BLAS build bit-exactness is not expected:
widen the relative tolerance with FEM_ANCHOR_RTOL (default 1e-12).

Run (conda env), one solve at a time, ~1-3 min per case:
    python3 tests/test_anchors.py                 # all three
    python3 tests/test_anchors.py zn_film aa_film # a subset
    FEM_SLOW=1 pytest tests/test_anchors.py       # as pytest (skipped
                                                  # without FEM_SLOW=1)
Run products go to $FEM_RUNS (default: a fresh temporary directory).
"""
import os
import sys
import tempfile

os.environ.setdefault("FEM_RUNS", tempfile.mkdtemp(prefix="fem_anchors_"))
_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

RTOL = float(os.environ.get("FEM_ANCHOR_RTOL", "1e-12"))

# reference results: E in V vs SHE, currents in A per m out-of-plane.
# film: 5 um closed film, 1 mm long, 0.5 M NaCl; droplet: R_d = 1.15 mm,
# contact angle 43.6 deg, 10 mM NaCl.
ANCHORS = {
    "zn_film": {"E": -0.6985847777131229, "I": 0.016526184590664548},
    "aa_film": {"E": -0.4319007764651508, "I": 0.00015854552965225818},
    "zn_droplet": {"E": -0.6386549728618739, "I": 0.0033276195959792278},
}

try:
    import pytest
    slow = pytest.mark.skipif(os.environ.get("FEM_SLOW") != "1",
                              reason="slow FEM solve: set FEM_SLOW=1")
except ImportError:                       # plain-script use
    def slow(f):
        return f


def run_case(case):
    """Solve one anchor case; return {"E": ..., "I": ...}."""
    if case in ("zn_film", "aa_film", "zn_droplet"):
        from cases.refmetal import run_refmetal
        metal = "AA1050" if case == "aa_film" else "Zn"
        geom = "droplet" if case == "zn_droplet" else "film"
        cN = 10.0 if case == "zn_droplet" else 500.0
        r = run_refmetal(metal=metal, geom=geom, Rd_mm=1.15, h_um=5.0,
                         cNaCl=cN, kin_variant="central")
        return {"E": r["E_VSHE"], "I": r["I_anodic_Apm"]}
    raise KeyError(case)


def check(case):
    got, ref = run_case(case), ANCHORS[case]
    for k, v in ref.items():
        exact = got[k] == v
        print(f"  {case:10s} {k:8s} ref {v!r:24} got {got[k]!r:24} "
              f"{'bit-exact' if exact else 'DIFF'}")
        assert abs(got[k] - v) <= RTOL * abs(v), (case, k, got[k], v)


@slow
def test_zn_film():
    check("zn_film")


@slow
def test_aa_film():
    check("aa_film")


@slow
def test_zn_droplet():
    check("zn_droplet")


if __name__ == "__main__":
    for c in (sys.argv[1:] or list(ANCHORS)):
        check(c)
    print("ANCHORS PASSED")

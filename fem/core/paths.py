"""core/paths.py — single source of truth for run-product locations.

Layout (all outside version control):
    runs/meshes/    every generated .msh
    runs/fields/    every .bp field output
    runs/results/   result tables (CSV)
Override the root with the environment variable FEM_RUNS. Import this
module instead of hardcoding relative paths; the drivers already do.
"""
import os

ROOT = os.environ.get(
    "FEM_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
RUNS = os.environ.get("FEM_RUNS", os.path.join(ROOT, "runs"))
MESHES = os.path.join(RUNS, "meshes")
FIELDS = os.path.join(RUNS, "fields")
RESULTS = os.path.join(RUNS, "results")


def _ensure(d):
    os.makedirs(d, exist_ok=True)
    return d


def mesh(name):
    return os.path.join(_ensure(MESHES), name)


def field(name):
    return os.path.join(_ensure(FIELDS), name)


def result(name):
    return os.path.join(_ensure(RESULTS), name)

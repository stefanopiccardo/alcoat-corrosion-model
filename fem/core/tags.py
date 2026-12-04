"""Canonical facet/cell tag ids. Single source of truth: the mesher and
the drivers import these names, never hardcode integers."""
# metal surface facets (phases)
MATRIX   = 1     # anodic matrix / single metal surface
PARTICLE = 2     # cathodic particle phase (optional, multi-phase traces)
COATING  = 4     # homogeneous coating surface
STEEL    = 5     # exposed steel (defect floor)
# domain boundaries
TOP  = 100   # reservoir / droplet cap (air-electrolyte)
SIDE = 101   # insulating walls / symmetry / axis
# cells
ELECTROLYTE = 200

# phase name -> facet tag, used by geometry/mesher.py for the physical
# groups of a surface trace [(x0, x1, name), ...]
TAGS = {"matrix": MATRIX, "particle": PARTICLE, "coating": COATING,
        "steel": STEEL}

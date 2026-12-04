"""geometry/mesher.py — gmsh builders for the electrolyte domain.

Only the ELECTROLYTE is meshed; the metal enters through its boundary
(facet tags) and the scalar mixed potential E_m. A metal surface is a
trace [(x0, x1, phase_name), ...]; phase names map to facet tags via
core.tags.TAGS.

Geometries:
  droplet_cap(...)          2D spherical-cap cross-section (mode="plane")
                            or axisymmetric half-section (mode="axi")
  planar_layer(...)         rectangle: electrolyte layer / thin film

Mesh strategy (fixed in time, geometry-graded):
  (i)  Distance+Threshold field from the metal surface:
       h = h_surf within d_surf of the metal, growing to h_bulk;
  (ii) extra Distance+Threshold cones at every phase-transition point
       (anode/cathode junctions: current-density concentration at
       mixed-BC material junctions -> local refinement, factor
       `junction_refine` below h_surf);
  (iii) background field = Min of all fields.
Facet physical groups: one per phase NAME present in the trace (ids
from core.tags.TAGS), plus "top" (air/reservoir) = 100,
"side"/"axis" = 101 where applicable. Cell group "electrolyte" = 200.

Requires: conda gmsh. Returns the .msh path; load in dolfinx with
   from dolfinx.io.gmsh import read_from_msh
   md = read_from_msh(path, MPI.COMM_WORLD, gdim=2)
"""
import gmsh
import numpy as np
from core.tags import TAGS, TOP, SIDE, ELECTROLYTE


def _sizing(metal_curves, junction_pts, h_surf, h_bulk, d_surf,
            junction_refine=4.0):
    fids = []
    f1 = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(f1, "CurvesList", metal_curves)
    gmsh.model.mesh.field.setNumber(f1, "Sampling", 200)
    f2 = gmsh.model.mesh.field.add("Threshold")
    gmsh.model.mesh.field.setNumber(f2, "InField", f1)
    gmsh.model.mesh.field.setNumber(f2, "SizeMin", h_surf)
    gmsh.model.mesh.field.setNumber(f2, "SizeMax", h_bulk)
    gmsh.model.mesh.field.setNumber(f2, "DistMin", d_surf)
    gmsh.model.mesh.field.setNumber(f2, "DistMax", 30 * d_surf)
    fids.append(f2)
    if junction_pts:
        f3 = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(f3, "PointsList", junction_pts)
        f4 = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(f4, "InField", f3)
        gmsh.model.mesh.field.setNumber(f4, "SizeMin",
                                        h_surf / junction_refine)
        gmsh.model.mesh.field.setNumber(f4, "SizeMax", h_bulk)
        gmsh.model.mesh.field.setNumber(f4, "DistMin", 2 * h_surf)
        gmsh.model.mesh.field.setNumber(f4, "DistMax", 20 * d_surf)
        fids.append(f4)
    fmin = gmsh.model.mesh.field.add("Min")
    gmsh.model.mesh.field.setNumbers(fmin, "FieldsList", fids)
    gmsh.model.mesh.field.setAsBackgroundMesh(fmin)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)


def _metal_boundary(segments, y=0.0, x_offset=0.0, reverse=False):
    """Points + lines along the tagged metal trace. Returns
    (point_tags, line_tags, tag_names, junction_point_tags)."""
    xs = [segments[0][0]] + [s[1] for s in segments]
    pts = [gmsh.model.geo.addPoint(x + x_offset, y, 0.0) for x in xs]
    lines, names = [], []
    for i, (x0, x1, name) in enumerate(segments):
        lines.append(gmsh.model.geo.addLine(pts[i], pts[i + 1]))
        names.append(name)
    junctions = [pts[i] for i in range(1, len(segments))
                 if segments[i][2] != segments[i - 1][2]]
    return pts, lines, names, junctions


def _finish(lines_by_name, other_groups, surface, out, order=1):
    gmsh.model.geo.synchronize()
    for name, ls in lines_by_name.items():
        gmsh.model.addPhysicalGroup(1, ls, TAGS[name], name=name)
    for name, (tag, ls) in other_groups.items():
        gmsh.model.addPhysicalGroup(1, ls, tag, name=name)
    gmsh.model.addPhysicalGroup(2, [surface], ELECTROLYTE, name="electrolyte")
    gmsh.option.setNumber("Mesh.ElementOrder", order)
    gmsh.model.mesh.generate(2)
    gmsh.write(out)
    n = len(gmsh.model.mesh.getElements(2)[1][0])
    return out, n


def droplet_cap(segments, contact_angle_deg=70.0, mode="plane",
                h_surf=None, h_bulk=None, out="droplet.msh", order=1):
    """Spherical-cap droplet. `segments` span the wetted metal chord:
    plane mode: [-a, a] remapped from [0, L]; axi mode: [0, a].
    contact_angle < 90 deg (single-arc cap). h defaults: h_surf =
    L/400, h_bulk = L/20."""
    L = segments[-1][1] - segments[0][0]
    th = np.radians(contact_angle_deg)
    assert 0 < th < np.pi / 2 + 1e-9, "split the arc for theta >= 90"
    h_surf = h_surf or L / 400
    h_bulk = h_bulk or L / 20
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("droplet")

    if mode == "plane":
        a = L / 2
        off = -a - segments[0][0]
        pts, lines, names, junc = _metal_boundary(segments, x_offset=off)
        R = a / np.sin(th)
        yc = a / np.tan(th)
        h_apex = R - yc
        pc = gmsh.model.geo.addPoint(0.0, -yc, 0.0)
        pap = gmsh.model.geo.addPoint(0.0, h_apex, 0.0)
        arc1 = gmsh.model.geo.addCircleArc(pts[-1], pc, pap)
        arc2 = gmsh.model.geo.addCircleArc(pap, pc, pts[0])
        loop = gmsh.model.geo.addCurveLoop(lines + [arc1, arc2])
        surf = gmsh.model.geo.addPlaneSurface([loop])
        other = {"top": (TOP, [arc1, arc2])}
    elif mode == "axi":
        a = L
        pts, lines, names, junc = _metal_boundary(segments)
        R = a / np.sin(th)
        yc = a / np.tan(th)
        h_apex = R - yc
        pc = gmsh.model.geo.addPoint(0.0, -yc, 0.0)
        pap = gmsh.model.geo.addPoint(0.0, h_apex, 0.0)
        arc = gmsh.model.geo.addCircleArc(pts[-1], pc, pap)
        axis = gmsh.model.geo.addLine(pap, pts[0])
        loop = gmsh.model.geo.addCurveLoop(lines + [arc, axis])
        surf = gmsh.model.geo.addPlaneSurface([loop])
        other = {"top": (TOP, [arc]), "axis": (SIDE, [axis])}
    else:
        raise ValueError(mode)

    by_name = {}
    for ln, nm in zip(lines, names):
        by_name.setdefault(nm, []).append(ln)
    gmsh.model.geo.synchronize()
    _sizing(lines, junc, h_surf, h_bulk, d_surf=3 * h_surf)
    path, n = _finish(by_name, other, surf, out, order)
    gmsh.finalize()
    return path, n


def planar_layer(segments, depth, h_surf=None, h_bulk=None,
                 out="layer.msh", order=1):
    """Electrolyte layer: rectangle of given depth over the tagged metal
    trace; top = "top" tag (reservoir or O2 Robin, set by the driver),
    sides insulated."""
    L = segments[-1][1] - segments[0][0]
    h_surf = h_surf or L / 200
    h_bulk = h_bulk or depth / 10
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("layer")
    pts, lines, names, junc = _metal_boundary(segments)
    ptl = gmsh.model.geo.addPoint(segments[0][0], depth, 0.0)
    ptr = gmsh.model.geo.addPoint(segments[-1][1], depth, 0.0)
    right = gmsh.model.geo.addLine(pts[-1], ptr)
    top = gmsh.model.geo.addLine(ptr, ptl)
    left = gmsh.model.geo.addLine(ptl, pts[0])
    loop = gmsh.model.geo.addCurveLoop(lines + [right, top, left])
    surf = gmsh.model.geo.addPlaneSurface([loop])
    by_name = {}
    for ln, nm in zip(lines, names):
        by_name.setdefault(nm, []).append(ln)
    other = {"top": (TOP, [top]), "side": (SIDE, [left, right])}
    gmsh.model.geo.synchronize()
    _sizing(lines, junc, h_surf, h_bulk, d_surf=3 * h_surf)
    path, n = _finish(by_name, other, surf, out, order)
    gmsh.finalize()
    return path, n

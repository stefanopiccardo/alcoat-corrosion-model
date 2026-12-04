"""core/transport.py — transport weak forms.

Electroneutral Nernst-Planck, Cl- eliminated, charge-conservation
equation for phi:
  - DG: SIPG diffusion, per-side upwind for migration (EchemFEM-verified
    facet flux), charge equation with consistency terms but NO penalty on
    concentrations, full SIP on phi. Dirichlet data imposed weakly
    (Nitsche/SIPG + inflow/outflow conditionals).
  - CG: Galerkin + streamline diffusion (Elman-Silvester-Wathen switch),
    Dirichlet via strong BCs in the driver.
Pure UFL: no dolfinx imports. The driver supplies u, v on a 7-field
mixed space: (c_Na, c_H, c_OH, c_O2, c_Zn, c_Al, phi), hatted variables.

Units: nondimensional (hatted). The parameter values in
default_params are placeholders for the manufactured-solution test;
the drivers overwrite D, DCl and w with physical ratios
(cases/galvanic._prm).
"""
import ufl
from ufl import (grad, div, inner, dot, jump, avg, conditional, gt,
                 sqrt, cos, sin, pi)
NSP = 6  # retained species; field 7 (index 6) is phi

def default_params():
    return {
        # retained: Na+, H+, OH-, O2, Zn2+, Al3+
        "z":    [1.0, 1.0, -1.0, 0.0, 2.0, 3.0],
        "zCl":  -1.0,
        # hatted diffusivities [MMS placeholder; the drivers set the
        # physical ratios; any O(1) distinct values are valid for MMS]
        "D":    [1.0, 4.7, 2.6, 1.0, 0.35, 0.28],
        "DCl":  1.02,
        # per-species weights w_k = c_k^0/c_ref (MMS: 1.0)
        "w":    [1.0] * 6,
        "wCl":  1.0,
        "C_IP": 10.0,
        # MMS exact-field amplitudes
        "alpha": [1.0, 0.5, 0.5, 1.0, 0.7, 0.7],
    }


# ---------------------------------------------------------------- MMS --
def mms_exact(x, prm):
    """Exact fields on (0,1)^2: c_k = 3 + a_k cos(pi x) sin(pi y),
    phi = 3 + sin(pi x) + cos(pi y). Returns (c_ex list, phi_ex)."""
    c_ex = [3.0 + a * cos(pi * x[0]) * sin(pi * x[1])
            for a in prm["alpha"]]
    phi_ex = 3.0 + sin(pi * x[0]) + cos(pi * x[1])
    return c_ex, phi_ex


def eliminated(c, prm):
    """Reconstructed Cl- concentration: cCl = -(1/(zCl wCl)) sum z w c."""
    s = sum(prm["z"][k] * prm["w"][k] * c[k] for k in range(NSP))
    return -s / (prm["zCl"] * prm["wCl"])


def conductivity(c, prm):
    """Hatted kappa, loop form over ALL charged species (EchemFEM
    form)."""
    cCl = eliminated(c, prm)
    kap = prm["zCl"] ** 2 * prm["DCl"] * prm["wCl"] * cCl
    for k in range(NSP):
        kap = kap + prm["z"][k] ** 2 * prm["D"][k] * prm["w"][k] * c[k]
    return kap


def mms_sources(x, prm):
    """Manufactured sources by applying the continuous operators to the
    exact fields symbolically (never hand-derived). Returns (f list, s):
    species  div(flux_k(exact)) = f_k,
    charge   div(sum_all zDF grad c + kappa grad phi)(exact) = s."""
    c_ex, phi_ex = mms_exact(x, prm)
    f = []
    for k in range(NSP):
        flux = (-prm["D"][k] * grad(c_ex[k])
                - prm["z"][k] * prm["D"][k] * c_ex[k] * grad(phi_ex))
        f.append(div(flux))
    cCl_ex = eliminated(c_ex, prm)
    ivec = conductivity(c_ex, prm) * grad(phi_ex)
    ivec = ivec + prm["zCl"] * prm["DCl"] * prm["wCl"] * grad(cCl_ex)
    for k in range(NSP):
        ivec = ivec + prm["z"][k] * prm["D"][k] * prm["w"][k] * grad(c_ex[k])
    s = -div(ivec)
    return f, s


# ---------------------------------------------------------- residuals --
def build_residual(u, v, prm, family="DG", p=1, mms=True,
                   u_prev=None, dt=None, phi_p=None):
    """Full residual F(u; v). All-Dirichlet MMS configuration: Dirichlet
    data = exact fields on the whole boundary (weakly for DG; for CG the
    driver applies strong BCs and the ds terms here are omitted).
    Faradaic boundaries are in build_residual_faradaic, not here.
    Optional backward-Euler term via (u_prev, dt) — not exercised by MMS.
    """
    dom = ufl.domain.extract_unique_domain(u)
    x = ufl.SpatialCoordinate(dom)
    n = ufl.FacetNormal(dom)
    he = ufl.CellVolume(dom) / ufl.FacetArea(dom)          # EchemFEM h_e

    qdeg = max(8, 2 * p + 6)
    qmeta = {"quadrature_degree": qdeg}
    dx = ufl.Measure("dx", domain=dom, metadata=qmeta)
    dS = ufl.Measure("dS", domain=dom, metadata=qmeta)
    ds = ufl.Measure("ds", domain=dom, metadata=qmeta)

    dpen = prm["C_IP"] * max(p * p, 1) / he                # per-side; avg below
    phi_p = phi_p if phi_p is not None else p
    dpen_phi = prm["C_IP"] * max(phi_p * phi_p, 1) / he

    c = ufl.split(u)[:NSP]
    phi = ufl.split(u)[NSP]
    w = ufl.split(v)[:NSP]
    vph = ufl.split(v)[NSP]

    c0, phi0 = mms_exact(x, prm)                            # Dirichlet data
    fsrc, ssrc = mms_sources(x, prm)
    if not mms:
        raise NotImplementedError("only the MMS configuration here")

    Z, D, W = prm["z"], prm["D"], prm["w"]
    q = [-Z[k] * D[k] * grad(phi) for k in range(NSP)]      # migration vel.

    F = 0
    for k in range(NSP):
        if u_prev is not None and dt is not None:
            cp = ufl.split(u_prev)[k]
            F += (c[k] - cp) / dt * w[k] * dx
        # -- diffusion: SIPG (DG) / Galerkin (CG)
        F += D[k] * inner(grad(c[k]), grad(w[k])) * dx
        if family == "DG":
            F += -inner(avg(D[k] * grad(c[k])), jump(w[k], n)) * dS \
                 - inner(jump(c[k], n), avg(D[k] * grad(w[k]))) * dS \
                 + avg(dpen) * avg(D[k]) * jump(c[k]) * jump(w[k]) * dS
            # Dirichlet boundary (Nitsche, EchemFEM pattern)
            F += inner(D[k] * (c0[k] - c[k]) * n, grad(w[k])) * ds \
                 - inner(D[k] * grad(c[k]), n * w[k]) * ds \
                 + dpen * D[k] * (c[k] - c0[k]) * w[k] * ds
        # -- migration (advective form)
        F += -inner(c[k] * q[k], grad(w[k])) * dx
        if family == "DG":
            # per-side upwind (EchemFEM facet flux)
            qN = 0.5 * (dot(q[k], n) + abs(dot(q[k], n)))
            F += (w[k]('+') - w[k]('-')) \
                 * (qN('+') * c[k]('+') - qN('-') * c[k]('-')) * dS

            # boundary: inflow uses data, outflow uses interior state
            qn = dot(q[k], n)
            F += conditional(gt(qn, 0.0), qn * c[k], 0.0) * w[k] * ds \
                 + conditional(gt(-qn, 0.0), qn * c0[k], 0.0) * w[k] * ds
        elif family == "CG":
            # streamline diffusion, Elman-Silvester-Wathen switch
            hk = sqrt(2.0) * ufl.CellVolume(dom) / ufl.CellDiameter(dom)
            unrm = sqrt(inner(q[k], q[k]) + 1e-30)
            Pe = hk * unrm / (2.0 * D[k])
            zeta = conditional(gt(Pe, 1.0), 1.0 - 1.0 / Pe, 0.0)
            dlt = hk / (2.0 * unrm) * zeta
            F += dlt * dot(q[k], grad(c[k])) * dot(q[k], grad(w[k])) * dx
            F += -fsrc[k] * dlt * dot(q[k], grad(w[k])) * dx
        # -- manufactured source
        F += -fsrc[k] * w[k] * dx

    # -- charge equation: loop ALL charged species incl. reconstructed Cl-
    cCl = eliminated(c, prm)
    cCl0 = eliminated(c0, prm)
    kap = conductivity(c, prm)
    allc = list(c) + [cCl]
    allc0 = list(c0) + [cCl0]
    allz = Z + [prm["zCl"]]
    allD = D + [prm["DCl"]]
    allw = W + [prm["wCl"]]
    for k in range(NSP + 1):
        if allz[k] == 0.0:
            continue
        zDF = allz[k] * allD[k] * allw[k]
        F += zDF * inner(grad(allc[k]), grad(vph)) * dx
        if family == "DG":
            # consistency terms only — NO penalty on concentrations
            F += -inner(avg(zDF * grad(allc[k])), jump(vph, n)) * dS \
                 - inner(jump(allc[k], n), avg(zDF * grad(vph))) * dS
            F += inner(zDF * (allc0[k] - allc[k]) * n, grad(vph)) * ds \
                 - inner(zDF * grad(allc[k]), n * vph) * ds
    F += kap * inner(grad(phi), grad(vph)) * dx
    if family == "DG":
        F += -inner(avg(kap * grad(phi)), jump(vph, n)) * dS \
             - inner(jump(phi, n), avg(kap * grad(vph))) * dS \
             + avg(dpen_phi) * avg(kap) * jump(phi) * jump(vph) * dS
        F += inner(kap * (phi0 - phi) * n, grad(vph)) * ds \
             - inner(kap * grad(phi), n * vph) * ds \
             + dpen * kap * (phi - phi0) * vph * ds
    F += -ssrc * vph * dx
    return F


# ---------------------------------------------------- faradaic branch --
def build_residual_faradaic(u, v, prm, fara, family="DG", p=1,
                            dirichlet=None, u_prev=None, dt=None, phi_p=None,
                            facet_tags=None, bc_mode="weak",
                            vEm=None, metal_tags=(4, 5), robin=None):
    """Galvanic-configuration residual (monolithic floating-E_m path).

    fara: {tag_id: gfun(phi, c) -> (g_hat[6], g_charge_hat)} from
          core.config.make_faradaic; E_m lives inside gfun as a
          symbolic scalar (scifem real-space Function). Passing the
          E_m test function vEm appends the zero-net-current
          constraint row over ALL tags in fara (the mixed-potential
          condition); metal_tags is kept for signature compatibility
          and is not used.
    dirichlet: {tag_id: [7 UFL data exprs]} reservoir boundaries; for
          family=="DG" imposed weakly (Nitsche + inflow), for "CG" the
          driver must add strong BCs and pass dirichlet=None here.
    robin: {tag: [(kg_hat, cinf_hat, k), ...]} mass-transfer BC for
          species k on the facet tag (droplet cap, film top):
          physical -D dc/dn = k_g (c - c_inf); hatted coefficient
          kg_hat = k_g * L / D0 (a Biot number, consistent with the
          D0-scaled datum convention of core/config.make_faradaic).
          Weak term: + kg_hat (c_k - cinf_hat) w_k ds(tag). The
          Dirichlet cap is the kg_hat -> inf limit. It is not a
          regularization: the triple point is not singular even with
          a Dirichlet cap (wedge < 90 deg, exponent pi/(2 theta)).
    All non-listed exterior facets are insulating (natural, no term).
    Gauge (pure-flux case): fix in the driver (one-dof pin of phi).
    NOTE: the CG branch here has NO streamline-diffusion term, unlike
    the MMS CG scheme in build_residual. Justified at galvanic current
    magnitudes (cell Peclet number << 1, migration weak); add the
    stabilization before cases with steeper gradients.
    The structure is duplicated from build_residual on purpose, so the
    manufactured-solution path stays byte-identical.
    """
    dom = ufl.domain.extract_unique_domain(u)
    n = ufl.FacetNormal(dom)
    he = ufl.CellVolume(dom) / ufl.FacetArea(dom)
    dpen = prm["C_IP"] * max(p * p, 1) / he
    phi_p = phi_p if phi_p is not None else p
    dpen_phi = prm["C_IP"] * max(phi_p * phi_p, 1) / he
    dx = ufl.Measure("dx", domain=dom)
    dS = ufl.Measure("dS", domain=dom)
    ds = ufl.Measure("ds", domain=dom, subdomain_data=facet_tags)

    c = ufl.split(u)[:NSP]; phi = ufl.split(u)[NSP]
    w = ufl.split(v)[:NSP]; vph = ufl.split(v)[NSP]
    Z, D, W = prm["z"], prm["D"], prm["w"]
    q = [-Z[k] * D[k] * grad(phi) for k in range(NSP)]

    F = 0
    for k in range(NSP):
        if u_prev is not None and dt is not None:
            F += (c[k] - ufl.split(u_prev)[k]) / dt * w[k] * dx
        F += D[k] * inner(grad(c[k]), grad(w[k])) * dx
        F += -inner(c[k] * q[k], grad(w[k])) * dx
        if family == "DG":
            F += -inner(avg(D[k] * grad(c[k])), jump(w[k], n)) * dS \
                 - inner(jump(c[k], n), avg(D[k] * grad(w[k]))) * dS \
                 + avg(dpen) * avg(D[k]) * jump(c[k]) * jump(w[k]) * dS
            qN = 0.5 * (dot(q[k], n) + abs(dot(q[k], n)))
            F += (w[k]('+') - w[k]('-')) \
                 * (qN('+') * c[k]('+') - qN('-') * c[k]('-')) * dS

    # charge equation (interior)
    cCl = eliminated(c, prm); kap = conductivity(c, prm)
    allc = list(c) + [cCl]; allz = Z + [prm["zCl"]]
    allD = D + [prm["DCl"]]; allw = W + [prm["wCl"]]
    for k in range(NSP + 1):
        if allz[k] == 0.0:
            continue
        zDF = allz[k] * allD[k] * allw[k]
        F += zDF * inner(grad(allc[k]), grad(vph)) * dx
        if family == "DG":
            F += -inner(avg(zDF * grad(allc[k])), jump(vph, n)) * dS \
                 - inner(jump(allc[k], n), avg(zDF * grad(vph))) * dS
    F += kap * inner(grad(phi), grad(vph)) * dx
    if family == "DG":
        F += -inner(avg(kap * grad(phi)), jump(vph, n)) * dS \
             - inner(jump(phi, n), avg(kap * grad(vph))) * dS \
             + avg(dpen_phi) * avg(kap) * jump(phi) * jump(vph) * dS

    # Faradaic metal boundary, per tag
    for tag, gfun in fara.items():
        g_hat, g_charge = gfun(phi, c)
        for k in range(NSP):
            if not isinstance(g_hat[k], float) or g_hat[k] != 0.0:
                F += -g_hat[k] * w[k] * ds(tag)
        F += -g_charge * vph * ds(tag)

    if robin:                                # mass-transfer (Robin) BC
        for tag, items in robin.items():
            for kg_hat, cinf_hat, k in items:
                F += kg_hat * (c[k] - cinf_hat) * w[k] * ds(tag)

    # DG: always weak. CG: weak only if bc_mode=="weak" (strong BCs are
    # applied in the driver instead). The Nitsche terms are consistent
    # for CG too; the penalty is the only overhead.
    apply_weak = dirichlet and (family == "DG" or bc_mode == "weak")
    if apply_weak:
        for tag, data in dirichlet.items():
            for k in range(NSP):
                F += inner(D[k] * (data[k] - c[k]) * n, grad(w[k])) * ds(tag) \
                     - inner(D[k] * grad(c[k]), n * w[k]) * ds(tag) \
                     + dpen * D[k] * (c[k] - data[k]) * w[k] * ds(tag)
                qn = dot(q[k], n)
                F += conditional(gt(qn, 0.0), qn * c[k], 0.0) * w[k] * ds(tag) \
                     + conditional(gt(-qn, 0.0), qn * data[k], 0.0) * w[k] * ds(tag)
            cCl0 = eliminated(data[:NSP], prm)
            alld = list(data[:NSP]) + [cCl0]
            for k in range(NSP + 1):
                if allz[k] == 0.0:
                    continue
                zDF = allz[k] * allD[k] * allw[k]
                F += inner(zDF * (alld[k] - allc[k]) * n, grad(vph)) * ds(tag) \
                     - inner(zDF * grad(allc[k]), n * vph) * ds(tag)
            F += inner(kap * (data[NSP] - phi) * n, grad(vph)) * ds(tag) \
                 - inner(kap * grad(phi), n * vph) * ds(tag) \
                 + dpen * kap * (phi - data[NSP]) * vph * ds(tag)

    # floating-potential constraint: net Faradaic current = 0
    # (mixed-potential condition), tested against the Em test function.
    # It iterates fara (ALL Faradaic tags), not the metal_tags argument,
    # so a caller passing a subset cannot get a wrong mixed-potential
    # condition.
    if vEm is not None:
        for tag in fara:
            _, g_charge = fara[tag](phi, c)
            F += g_charge * vEm * ds(tag)
    return F

def total_current_form(u, prm, fara, scales, facet_tags=None):
    """UFL form for the total Faradaic current over all metal tags,
    per unit out-of-plane depth [A/m]. NET current: ~0 at the solution
    by the floating-E_m constraint — a residual check, NOT the
    observable (use half_cell_current_form for the coupling current).
    Uses g_charge (hatted) mapped back: j_F = g_charge*F*D0*cref/L,
    the L cancelling once against dS_phys = L*ds_hat."""
    dom = ufl.domain.extract_unique_domain(u)
    ds = ufl.Measure("ds", domain=dom, subdomain_data=facet_tags)
    c = ufl.split(u)[:NSP];
    phi = ufl.split(u)[NSP]
    Iform = 0
    # j_F = g_charge*F*D0*cref/L; ds is hatted so dS_phys = L*ds:
    # the L cancels -> I' [A per unit depth] = F*D0*cref * sum g_charge ds
    fac = 96485.33212 * scales["D0"] * scales["cref"]
    for tag, gfun in fara.items():
        _, g_charge = gfun(phi, c)
        Iform = Iform + fac * g_charge * ds(tag)
    return Iform


def half_cell_current_form(u, prm, fara, scales, facet_tags=None,
                           tags=(4,)):
    """Physical galvanic (coupling) current PER UNIT OUT-OF-PLANE
    DEPTH [A/m]: the Faradaic current integrated over the given tag(s).
    Multiply by the out-of-plane width for absolute amperes. This is
    the observable: total_current_form returns the NET current, which
    the floating-Em constraint forces to ~0. Pass anodic tags for the
    coupling current; a single cathodic tag gives that cathode's
    (negative) share, the per-tag decomposition used by the
    solve_couple diagnostics."""
    dom = ufl.domain.extract_unique_domain(u)
    ds = ufl.Measure("ds", domain=dom, subdomain_data=facet_tags) \
        if facet_tags is not None else ufl.Measure("ds", domain=dom)
    c = ufl.split(u)[:NSP]
    phi = ufl.split(u)[NSP]
    fac = 96485.33212 * scales["D0"] * scales["cref"]
    Iform = 0
    for tag in tags:
        g_hat, g_charge = fara[tag](phi, c)
        # g_charge is the net (j_a + j_c) charge flux of the tag; on a
        # purely anodic tag it IS the anodic current density (hatted).
        Iform = Iform + fac * g_charge * ds(tag)
    return Iform
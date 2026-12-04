"""Hierarchical Bayesian fit of polarisation curves, per phase.

The curves are cut into potential windows, each tagged with the regime it
shows. Inside each window one kinetic law is fitted to log10|j| (A/m^2)
against E (V vs SHE); all materials and replicates are fitted jointly.

  Cathodic, windows 'cathodic_tafel' + 'jlim_plateau':
      log10 j = -log10( 10^-(c0 + s_c*(E - E_bar)) + 10^-(log10 j_lim) )
      Koutecky-Levich composition of a Tafel line and a cell-specific
      O2 diffusion limit. s_c (= -1/b_c, dec/V) per material, drawn from a
      population prior (partial pooling). Intercept c0 (at E_bar, the mean
      E of that material's cathodic points at that pH) and j_lim per
      replicate: surface state and cell transport differ between runs.

  Anodic:
      'anodic_tafel' -> line (1/b_a per material, intercept at E = 0 per
      replicate); 'passive' -> constant j_pass per replicate; 'breakdown'
      -> line from the window start E_b, sharing j_pass with the passive
      window of the same replicate.

  Optional ohmic drop (use_ir=True): E_corr = E - I*R_u with one shared
  R_u. Off by default: a single R_u times currents spanning ~5 decades
  gives a posterior that NUTS samples poorly.

  Likelihood: Normal on log10|j| with sigma FIXED per (material, pH, scan)
  from the replicate-noise estimate (curves.replicate_sigma), floored at
  0.02 dec; 0.05 dec where no estimate exists.
"""
import numpy as np
import pandas as pd

LN10 = np.log(10.0)

CATH_REGIMES = {"cathodic_tafel", "jlim_plateau"}
B_TAFEL, B_PASS, B_BREAK = "anodic_tafel", "passive", "breakdown"
REGIMES = CATH_REGIMES | {B_TAFEL, B_PASS, B_BREAK}

# Prior parameters (Normal: (mu, sigma); HalfNormal: sigma).
# None = specific to the system studied: give it in `priors=` when the
# corresponding data are present.
DEFAULT_PRIORS = {
    "Ru_Ohm": None,                 # (ln of centre in Ohm, sd); LogNormal
    "mu_slope_c": (-4.0, 2.0),      # dec/V
    "tau_slope_c": 2.0,             # dec/V, HalfNormal
    "c0_c": (0.0, 3.0),             # log10(A/m2)
    "log10_ilim": (0.0, 1.0),       # log10(A/m2)
    "inv_beta_a": (9.0, 8.0),       # dec/V
    "a0_a": (0.0, 4.0),             # log10(A/m2) at E = 0
    "log10_jpass": (0.0, 1.5),      # log10(A/m2)
    "inv_beta_pit": 30.0,           # dec/V, HalfNormal
}


def select_points(curves, windows, sigma_table=None, ph_list=None, thin=4,
                  materials=None, sigma_floor=0.02, sigma_fallback=0.05):
    """Points that enter the likelihood.

    curves:  tidy curve table (curves.tidy_curves).
    windows: one row per fit window, columns material, pH, scan, replicate,
             regime, E_min_SHE, E_max_SHE, in_fit (bool).
    sigma_table: output of curves.replicate_sigma (or None).
    Every `thin`-th point of each window is kept.
    """
    if ph_list is None:
        ph_list = [7]
    elif isinstance(ph_list, int):
        ph_list = [ph_list]
    curves = curves[curves["pH"].isin(ph_list)]
    win = windows[(windows["in_fit"] == True) &
                  (windows["regime"].isin(REGIMES)) &
                  (windows["pH"].isin(ph_list))].copy()
    if materials is not None:
        win = win[win["material"].isin(set(materials))]
    if sigma_table is not None and len(sigma_table):
        sig_df = sigma_table
        _nan_rows = sig_df[sig_df["pH"].isin(ph_list) &
                           sig_df["sigma_log10j"].isna()]
        nan_cells = {(r["material"], int(r["pH"]), r["scan"])
                     for _, r in _nan_rows.iterrows()}
        if nan_cells:
            print(f"select_points: skipping {len(nan_cells)} NaN-sigma cells "
                  f"(excluded from fit): {sorted(nan_cells)}")
        sig = {(r["material"], int(r["pH"]), r["scan"]):
               max(r["sigma_log10j"], sigma_floor)
               for _, r in sig_df.iterrows()
               if r["pH"] in ph_list and pd.notna(r["sigma_log10j"])}
    else:
        sig, nan_cells = {}, set()
    pts = []
    for _, w in win.iterrows():
        key = (w["material"], int(w["pH"]), w["scan"])
        if key in nan_cells:
            continue
        g = curves[(curves["material"] == w["material"]) &
                   (curves["pH"] == w["pH"]) &
                   (curves["scan"] == w["scan"]) &
                   (curves["replicate"] == w["replicate"]) &
                   (curves["E_V_SHE"] >= w["E_min_SHE"]) &
                   (curves["E_V_SHE"] <= w["E_max_SHE"])]
        g = g.iloc[::thin]
        if g.empty:
            continue
        d = g[["E_V_SHE", "log10_absj", "j_A_m2"]].copy()
        d["material"], d["scan"] = w["material"], w["scan"]
        d["replicate"], d["regime"] = w["replicate"], w["regime"]
        d["pH"] = int(w["pH"])
        d["Eb_anchor"] = w["E_min_SHE"] if w["regime"] == B_BREAK else np.nan
        d["sigma"] = sig.get(key, sigma_fallback)
        pts.append(d)
    return pd.concat(pts, ignore_index=True)


def build_and_sample(points, draws=1000, tune=1000, chains=4, seed=42,
                     use_ir=False, area_m2=None, priors=None,
                     target_accept=0.9):
    """Build the model on `points` (select_points) and sample it with NUTS.

    area_m2:       electrode area, needed only with use_ir=True.
    target_accept: NUTS acceptance target (sampler setting, not the model).
    Returns (idata, points with an 'mrep' column, index labels).
    """
    import pymc as pm
    import pytensor.tensor as pt

    P = dict(DEFAULT_PRIORS, **(priors or {}))
    df = points.copy()
    df["mrep"] = (df["material"] + "_pH" + df["pH"].astype(str) + "_" +
                  df["scan"] + "_r" + df["replicate"].astype(int).astype(str))
    mats = sorted(df["material"].unique())

    # family subsets: parameters exist only where data exist
    sub_c = df[df["regime"].isin(CATH_REGIMES)].reset_index(drop=True)
    sub_bt = df[df["regime"] == B_TAFEL].reset_index(drop=True)
    sub_bp = df[df["regime"] == B_PASS].reset_index(drop=True)
    sub_bk = df[df["regime"] == B_BREAK].reset_index(drop=True)

    def idx(sub, col, universe=None):
        u = universe or sorted(sub[col].unique())
        return u, sub[col].map({v: i for i, v in enumerate(u)}).to_numpy()

    creps, c_rid = idx(sub_c, "mrep")
    _, c_mid = idx(sub_c, "material", mats)
    def need(name):
        if P[name] is None:
            raise ValueError(f"prior '{name}' has no default: pass it in priors=")
        return P[name]

    btreps, bt_rid = idx(sub_bt, "mrep") if len(sub_bt) else ([], np.array([], int))
    btmats, bt_mid = idx(sub_bt, "material") if len(sub_bt) else ([], np.array([], int))
    # passive and breakdown windows of one replicate share j_pass
    bpreps = sorted(set(sub_bp["mrep"]).union(sub_bk["mrep"]))
    bp_map = {v: i for i, v in enumerate(bpreps)}
    bp_rid = sub_bp["mrep"].map(bp_map).to_numpy() if len(sub_bp) else np.array([], int)
    bk_rid = sub_bk["mrep"].map(bp_map).to_numpy() if len(sub_bk) else np.array([], int)
    bkreps, bk_own = idx(sub_bk, "mrep") if len(sub_bk) else ([], np.array([], int))

    if use_ir and area_m2 is None:
        raise ValueError("use_ir=True needs area_m2")

    def ecorr(sub, Ru_s):
        E = pt.constant(sub["E_V_SHE"].to_numpy())
        if Ru_s is None:  # ohmic correction off -> raw potential
            return E
        I = sub["j_A_m2"].to_numpy() * area_m2
        return E - pt.constant(I) * Ru_s

    # Centre each cathodic line on the mean potential of its (material, pH)
    # points, so the intercept c0 and slope s_c are not anti-correlated
    # along the window (that ridge makes NUTS inefficient). c0 is then the
    # log10|j| of the Tafel arm at E = E_bar.
    c_ebar = (sub_c.groupby(["material", "pH"])["E_V_SHE"].transform("mean")
              .to_numpy() if len(sub_c) else np.array([]))

    with pm.Model():
        if use_ir:
            ru_mu, ru_sd = need("Ru_Ohm")
            Ru = pm.LogNormal("Ru_Ohm", mu=ru_mu, sigma=ru_sd)
        else:
            Ru = None

        # ---- cathodic (all materials)
        mu_sc = pm.Normal("mu_slope_c", mu=P["mu_slope_c"][0],
                          sigma=P["mu_slope_c"][1])
        tau_sc = pm.HalfNormal("tau_slope_c", P["tau_slope_c"])
        z_sc = pm.Normal("z_slope_c", 0.0, 1.0, shape=len(mats))
        s_c = pm.Deterministic("slope_c", mu_sc + tau_sc * z_sc)
        c0 = pm.Normal("c0_c", mu=P["c0_c"][0], sigma=P["c0_c"][1],
                       shape=len(creps))
        log_ilim = pm.Normal("log10_ilim", mu=P["log10_ilim"][0],
                             sigma=P["log10_ilim"][1], shape=len(creps))
        Ec = ecorr(sub_c, Ru) - pt.constant(c_ebar)
        lt = c0[c_rid] + s_c[c_mid] * Ec
        lkl = -pt.logaddexp(-lt * LN10, -log_ilim[c_rid] * LN10) / LN10
        pm.Normal("obs_c", mu=lkl,
                  sigma=pt.constant(sub_c["sigma"].to_numpy()),
                  observed=sub_c["log10_absj"].to_numpy())

        # ---- anodic
        if len(sub_bt):
            inv_ba = pm.Normal("inv_beta_a", mu=P["inv_beta_a"][0],
                               sigma=P["inv_beta_a"][1], shape=len(btmats))
            a0_b = pm.Normal("a0_a", P["a0_a"][0], P["a0_a"][1],
                             shape=len(btreps))
            Eb_ = ecorr(sub_bt, Ru)
            lb = a0_b[bt_rid] + inv_ba[bt_mid] * Eb_
            pm.Normal("obs_bt", mu=lb,
                      sigma=pt.constant(sub_bt["sigma"].to_numpy()),
                      observed=sub_bt["log10_absj"].to_numpy())
        if bpreps:
            ljpass = pm.Normal("log10_jpass", P["log10_jpass"][0],
                               P["log10_jpass"][1], shape=len(bpreps))
        if len(sub_bp):
            pm.Normal("obs_bp", mu=ljpass[bp_rid],
                      sigma=pt.constant(sub_bp["sigma"].to_numpy()),
                      observed=sub_bp["log10_absj"].to_numpy())
        if len(sub_bk):
            inv_bpit = pm.HalfNormal("inv_beta_pit", P["inv_beta_pit"],
                                     shape=len(bkreps))
            Ek = ecorr(sub_bk, Ru)
            eb = pt.constant(sub_bk["Eb_anchor"].to_numpy())
            lk = ljpass[bk_rid] + inv_bpit[bk_own] * (Ek - eb)
            pm.Normal("obs_bk", mu=lk,
                      sigma=pt.constant(sub_bk["sigma"].to_numpy()),
                      observed=sub_bk["log10_absj"].to_numpy())

        idata = pm.sample(draws=draws, tune=tune, chains=chains,
                          cores=min(chains, 2), random_seed=seed,
                          target_accept=target_accept, max_treedepth=12,
                          progressbar=False)
    labels = dict(mats=mats, creps=creps, btmats=btmats,
                  btreps=btreps, bpreps=bpreps, bkreps=bkreps)
    return idata, df, labels


def posterior_table(idata, ci_prob=0.94):
    """Posterior table: mean, sd, equal-tailed interval at ci_prob, ESS, R-hat."""
    import arviz as az
    return az.summary(idata, ci_prob=ci_prob, ci_kind="eti", round_to=6)

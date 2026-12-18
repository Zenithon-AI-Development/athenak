"""
Multigroup FLD Marshak front against an independent method-of-lines solution (#256).

The ``multigroup_rad_front`` problem (PART 2 of
tst/inputs/multigroup_rad_equilibration.athinput) advances per-group flux-limited
diffusion (RKL2 super-steps, parabolic::OperatorSplitStep) and a point-implicit
(backward-Euler) multigroup emission/absorption step, operator-split (diffuse, then
couple).  The committed 256-cell / n_super 40 deck stays a regression anchor only
(test_verify_multigroup_rad_hydro_cpu): it is pre-asymptotic in space (0.9 cells per
Rosseland mfp 1/chi_R,max, 0.5 per absorption mfp 1/chi_P,max) and in time (dt_super =
0.5 is 250x tau_th = 1/(c chi_P,max) = 2e-3, the spectral thermalisation time of the
groups the white wall injects; the matter mode, c chi_P 4aT^3/cv ~ 4e5, is faster still
and is damped stably by the backward-Euler coupling).  It was NOT moved to a resolved
deck because no affordable deck is converged in time: at 2048 cells with the default LF
term the window E_g2 error against the continuum is -0.18 %, +0.64 %, +1.33 % at n_super
40960, 81920, 163840 (the last run takes ~17 min), still moving by ~0.7 % per halving.
So the accuracy of the LF-on production configuration in the resolved regime is NOT
verified here.  #344 kept the LF default: with the #255 guard the LF-off front is
bounded (the #194/#215 front legs of the FLD operator unit tests run LF-off too), but it
is not monotone (a ~10 % grid-scale sawtooth at moderate super-step ratios that the global
bounds guard cannot see).  This test verifies the LF-off scheme.

THE ORACLE.  ``reference/multigroup_front_mol.json``, written by
``reference/multigroup_front_mol.py`` (run by hand; it needs scipy).  The generator is
an independent re-implementation of the SAME second-order finite-volume
semi-discretization (same face mean, limiter, ghost rule) with an independent time
integration: method of lines with scipy's BDF (rtol 1e-9), no operator splitting, no
RKL2, no Lax-Friedrichs term.  ``same_dx`` is that semi-discretization on 1024 cells: the
dt -> 0 limit of an LF-off AthenaK run on 1024 cells.  So the binding gate checks the time
integration (RKL2 super-steps of the nonlinear limiter, the splitting, the backward-Euler
coupling and the #255 guard).  A design error shared by both space operators would not
show here; the spatial side is covered by the generator's own ladder: the shared
semi-discretization converges to the continuum at observed order ~1.7 (the JSON
``accuracy`` table), and its 1024-cell error against the continuum is recorded in
``same_dx_vs_continuum`` (window E_g2 about +2.3 %).  1024 cells is the convergent
regime of #256 (>= ~1024), not its "quote physics" regime (>= ~2048).

REGIONS (derived from the oracle, nothing hard-coded).  ``layer``: the non-equilibrium
wall layer, where some group is off its local Planck slice by >= LOCK_TOL a T^4 (the
white wall spectrum thermalising: about 5 thermalisation lengths 1/sqrt(3 chi_R chi_P)
of group 0).  ``window``: the locked front, from the layer edge to the toe where E_tot is
within a decade (TOE) of the cold floor (beyond it the initial floor, not the front, sets
E).  LOCK_TOL is the Planck-lock level of test_verify_multigroup_rad_hydro_cpu.  The gate
verdict does not depend on these levels: it is unchanged for LOCK_TOL from 2e-3 to 5e-2
and TOE from 2 to 100 (minimum observed order 1.03 throughout, on the gate's ladder).

WHAT IS ASSERTED (binding).  Three LF-off legs on 1024 cells at dt_super = tau_th/2,
tau_th/4, tau_th/8 (n_super 20480 / 40960 / 81920):
  1. the oracle's constants equal the deck and the groups file (no silent drift);
  2. every leg is finite and positive;
  3. the L1 error against ``same_dx`` falls at every dt halving, for every field (E_g0..2,
     Te), in the window and in the layer, with observed order >= ORDER_MIN = 0.8 at every
     halving.  The scheme is first order in time (Lie splitting and backward-Euler
     coupling are both first order), so a consistent scheme converges at order >= 1 in
     the asymptotic range; the 0.2 allowance is the usual margin of an observed-order
     test (Roache 1998, Verification and Validation in Computational Science and
     Engineering, ch. 5).  Measured minimum on this ladder: 1.03.  An oracle solved with
     a wrong model (chi_R +2 %, Larsen exponent 1, e_source +1 %, kboltz +1 %) fails this
     gate (orders -0.8 .. 0.65); chi_P and cv errors of a few % do not, because the front
     barely depends on them at this coupling strength.
Supporting evidence (not run here): the six-leg ladder n_super 10240 .. 327680 falls to
window E_g2 2.0e-4 and layer E_g0 8.5e-3 (orders 1.07, 1.04, 1.03, 1.00, 1.02 for layer
E_g0), which is the evidence that ``same_dx`` is the dt -> 0 limit.  The source of the
first-order error is not isolated: in an uncommitted experiment at n_super 10240,
sub-cycling the diffusion 8x moved the window E_g2 error from -5.1e-2 to +1.0e-2, while
sub-cycling the coupling 8x left it at -5.3e-2, so the RKL2 super-step error dominates
the window at that dt.

Shares the pgen build and run directory with the other multigroup verifications and must
not run concurrently with them.  Heavy tier (8 min on a laptop, 15 min on the pod CPU).

Oracle: Layer 1 -- other-code.  An independent re-implementation of the same
semi-discretization with independent time integration (scipy BDF, no splitting, no RKL2,
no LF), committed with its generator; binding: the LF-off legs converge to it at observed
order >= 0.8 at every dt halving, for every group and Te, in the derived window and wall
layer.
"""

# Modules
import json
import os
import re

import numpy as np
import test_suite.testutils as testutils

PROBLEM = "radiation_fld_multigroup_equilibration"
input_file = os.path.join(
    testutils._repo_root(), "tst", "inputs", "multigroup_rad_equilibration.athinput"
)
fixture = os.path.join(
    testutils._repo_root(), "inputs", "radiation_fld", "multigroup_rad_hydro_opacity.cn4"
)
REFERENCE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "reference", "multigroup_front_mol.json"
)

FIELDS = ("E_g0", "E_g1", "E_g2", "Te")
LOCK_TOL = 5.0e-3   # as test_verify_multigroup_rad_hydro_cpu (independent quadrature)
TOE = 10.0          # window ends where E_tot is within a decade of the cold floor
N_LADDER0 = 20480   # dt_super = 9.8e-4 <= tau_th/2 = 1e-3 (checked vs the groups file)
ORDER_MIN = 0.8     # first-order scheme, 0.2 observed-order allowance (Roache 1998)
MIN_LAYER = 3       # cells: a layer thinner than this is not a resolved region
MIN_WINDOW = 100    # cells: the window must cover the front, not a sliver


def _planck_fraction(x):
    """F(x) = (15/pi^4) int_0^x t^3/(e^t-1) dt by trapezoid quadrature (numpy only)."""
    x = np.asarray(x, dtype=float)
    flat = np.ravel(x)
    out = np.zeros_like(flat)
    for i, xv in enumerate(flat):
        if xv <= 0.0:
            continue
        n = max(400, int(xv * 400))
        t = np.linspace(0.0, xv, n + 1)
        safe = np.where(t > 1.0e-8, t, 1.0)
        integ = np.where(t > 1.0e-8, t ** 3 / np.expm1(safe), t ** 2)
        trap = np.sum(0.5 * (integ[1:] + integ[:-1]) * np.diff(t))
        out[i] = 15.0 / np.pi ** 4 * trap
    return out.reshape(x.shape)


def _planck_spectrum(temp, bounds, a_rad, kboltz):
    """Per-group Planck slices, shape (N, ngroups)."""
    temp = np.asarray(temp, dtype=float)
    frac = (_planck_fraction(bounds[1:][None, :] / (kboltz * temp[:, None]))
            - _planck_fraction(bounds[:-1][None, :] / (kboltz * temp[:, None])))
    return a_rad * (temp[:, None] ** 4) * frac


def _lock_dev(eg, te, bounds, a_rad, kboltz):
    """max_g |E_g - B_g(T)| / (a T^4) per cell."""
    lock = _planck_spectrum(te, bounds, a_rad, kboltz)
    return np.max(np.abs(eg - lock), axis=1) / (a_rad * te ** 4)


def _deck_value(deck, key):
    m = re.search(rf"^{key}\s*=\s*([0-9.eE+-]+)", deck, re.M)
    assert m, f"deck has no '{key}'"
    return float(m.group(1))


def _rel(a, b, m, signed=False):
    d = a[m] - b[m]
    return float((np.sum(d) if signed else np.sum(np.abs(d))) / np.sum(b[m]))


def _run_leg(nx1, n_super, upwind):
    """PART-2 front at nx1 cells, n_super super-steps, LF gate `upwind`; returns
    (fields dict, group table)."""
    run_dir = testutils.pgen_run_dir(PROBLEM)
    paths = [os.path.join(run_dir, f) for f in
             ("multigroup_rad_front.dat", "multigroup_rad_groups.dat",
              "multigroup_rad_equil.dat")]
    args = [f"problem/opacity_file={fixture}", f"mesh/nx1={nx1}",
            f"meshblock/nx1={nx1}", f"problem/n_super={n_super}",
            f"problem/mgfld_upwind={upwind}", "problem/eq_nstep=1"]
    assert testutils.run_pgen(PROBLEM, input_file, args=args), (
        f"front leg failed: nx1={nx1} n_super={n_super} upwind={upwind}")
    try:
        front = np.loadtxt(paths[0])
        grp = np.atleast_2d(np.loadtxt(paths[1]))
    finally:
        for p in paths:
            try:
                os.remove(p)
            except OSError:
                pass
    ng = grp.shape[0]
    assert ng == 3, f"expected 3 groups, got {ng}"
    assert front.shape[0] == nx1, f"front file has {front.shape[0]} cells, not {nx1}"
    got = {f"E_g{g}": front[:, 1 + g] for g in range(ng)}
    got["Te"] = front[:, 1 + ng + 1]
    return got, grp


def test_verify_multigroup_front_mol():
    """LF-off AthenaK converges to the independent MOL solution as dt_super halves."""
    with open(REFERENCE) as fh:
        ref = json.load(fh)
    coef = ref["coefficients"]
    bounds = np.asarray(coef["bounds"])
    a_rad, kboltz, c_light = coef["a"], coef["kboltz"], coef["c"]
    n_same = int(ref["n_same"])
    same = {k: np.asarray(v) for k, v in ref["same_dx"].items()}

    # (1) the oracle was solved with this deck's constants
    with open(input_file) as fh:
        deck = fh.read()
    gamma = _deck_value(deck, "gamma")
    for key, val in (("kboltz", kboltz), ("c_light", c_light), ("a_rad", a_rad),
                     ("e_source", coef["e_source"]), ("e_floor", coef["e_floor"]),
                     ("t_floor", coef["t_floor"]), ("tlim_fld", coef["tlim"]),
                     ("n_larsen", coef["n_larsen"]), ("x1min", 0.0), ("x1max", 1.0),
                     ("diff_rho", coef["cv"] * (gamma - 1.0))):
        assert np.isclose(_deck_value(deck, key), val, rtol=1e-12), (
            f"deck {key} = {_deck_value(deck, key)} but the oracle used {val}: "
            f"regenerate reference/multigroup_front_mol.json")

    # regions from the oracle itself
    eg_o = np.vstack([same[k] for k in FIELDS[:3]]).T
    dev_o = _lock_dev(eg_o, same["Te"], bounds, a_rad, kboltz)
    layer = dev_o >= LOCK_TOL
    window = (~layer) & (eg_o.sum(axis=1) > TOE * eg_o.shape[1] * coef["e_floor"])
    xs = (np.arange(n_same) + 0.5) / n_same
    assert ref["regions"]["lock_tol"] == LOCK_TOL and ref["regions"]["toe"] == TOE, (
        "the oracle's regions were derived with other levels: regenerate")
    assert int(layer.sum()) == ref["regions"]["same_dx_layer_cells"], (
        "layer differs from the generator's (Planck-fraction quadrature mismatch)")
    assert layer.sum() >= MIN_LAYER and window.sum() > MIN_WINDOW, (
        f"oracle regions degenerate: layer {layer.sum()} cells, window {window.sum()}")
    assert np.all(xs[layer] < xs[window][0]), "layer is not at the wall"

    n_ladder = [N_LADDER0, 2 * N_LADDER0, 4 * N_LADDER0]
    legs = {}
    try:
        for n in n_ladder:
            legs[n] = _run_leg(n_same, n, 0)
    finally:
        testutils.cleanup()

    grp = legs[n_ladder[0]][1]
    assert np.allclose(grp[:, 4], coef["chi_P"], rtol=1e-10) and np.allclose(
        grp[:, 5], coef["chi_R"], rtol=1e-10) and np.allclose(
        np.concatenate([[grp[0, 1]], grp[:, 2]]), bounds, rtol=1e-12), (
        "groups file differs from the oracle's chi_P/chi_R/bounds: regenerate the "
        "reference")
    tau_th = 1.0 / (c_light * grp[:, 4].max())
    tlim = coef["tlim"]
    assert tlim / n_ladder[0] <= 0.5 * tau_th, (
        f"ladder must start at dt_super <= tau_th/2 = {0.5 * tau_th:.3e}")

    print(f"\n[#256] LF-off front vs the independent MOL solution ({n_same} cells); "
          f"tau_th = {tau_th:.3e}; layer x < {xs[layer].max():.4f} "
          f"({layer.sum()} cells); window {xs[window][0]:.4f}..{xs[window][-1]:.4f}")
    errs = {}
    for n in n_ladder:
        got = legs[n][0]
        eg = np.vstack([got[k] for k in FIELDS[:3]]).T
        assert np.all(np.isfinite(eg)) and np.all(eg > 0.0) and np.all(got["Te"] > 0), (
            f"n_super={n}: unhealthy leg")
        # reported only: every group is compared with the oracle below, which
        # carries its own spectrum, so a separate lock gate would add nothing
        dev = float(np.max(_lock_dev(eg, got["Te"], bounds, a_rad, kboltz)[window]))
        errs[n] = {(r, k): _rel(got[k], same[k], m)
                   for r, m in (("window", window), ("layer", layer)) for k in FIELDS}
        win_txt = " ".join(f"{k} {errs[n][('window', k)]:.2e}" for k in FIELDS)
        lay_txt = " ".join(f"{k} {errs[n][('layer', k)]:.2e}" for k in FIELDS)
        print(f"  n_super={n:6d} (dt/tau_th={tlim / n / tau_th:.2f}) lock {dev:.1e}; "
              f"window L1 {win_txt}; layer L1 {lay_txt}; window signed E_g2 "
              f"{_rel(got['E_g2'], same['E_g2'], window, signed=True):+.2e}")

    for region in ("window", "layer"):
        for k in FIELDS:
            e = [errs[n][(region, k)] for n in n_ladder]
            orders = [float(np.log2(e[i] / e[i + 1])) for i in range(len(e) - 1)]
            print(f"  {region} {k}: L1 " + " -> ".join(f"{v:.2e}" for v in e)
                  + "; observed orders " + ", ".join(f"{p:.2f}" for p in orders))
            for i, p in enumerate(orders):
                assert p >= ORDER_MIN, (
                    f"{region} {k}: error vs the independent oracle falls at order "
                    f"{p:.2f} < {ORDER_MIN} from n_super {n_ladder[i]} to "
                    f"{n_ladder[i + 1]} ({e[i]:.3e} -> {e[i + 1]:.3e})")

    # REPORTED: the spatial error of the shared 1024-cell semi-discretization
    sp = ref["same_dx_vs_continuum"]
    print("  same_dx vs the continuum (spatial error, report): window "
          + " ".join(f"{k} {sp['window'][k]:+.2e}" for k in FIELDS) + "; layer "
          + " ".join(f"{k} {sp['layer'][k]:+.2e}" for k in FIELDS))

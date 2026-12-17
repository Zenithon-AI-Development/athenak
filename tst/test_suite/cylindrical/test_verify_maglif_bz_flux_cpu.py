"""
Axial premagnetization B_z0 (in tesla) + the fuel-magnetization diagnostic BR (#237).

Runs the maglif pgen (-D PROBLEM=maglif) on inputs/maglif_bz_flux.athinput: a 1-D radial
ideal-MHD liner implosion that flux-compresses a uniform axial premagnetization given in
TESLA (problem/bz0_tesla), with the fuel tagged by a passive-scalar tracer
(problem/fuel_scalar) and the Ellison et al. 2025 (arXiv:2504.10760) Eq. 17 history
diagnostic BR = Phi_z/(pi R) = (2/R) int_0^R r B_z dr (problem/br_hist).  Checks:

  1. SI initialization: B_z(t=0) equals B_T/sqrt(mu0_SI * P_unit) (the Heaviside-Lorentz
     magnetic-pressure calibration, recomputed here from the deck's <units>); the t=0
     R_fuel equals the face radius bounding the sharp initial fuel (checks the per-turn
     and per-length normalisation) and BR(0) = B_z0 * R_0.
  2. Flux freezing (the analytic flux-compression value): in every pure-fuel cell the
     ideal-MHD invariant B_z/rho equals B_z0/rho_fuel0 at a fuel density compression
     > 10x (so B_z itself is amplified > 10x exactly as rho is).
  3. The BR history column equals an independent post-processing of the output profile
     (f-weighted area and flux from s_00 and bcc3 on the face radii) at every snapshot.
  4. Flux conservation of the diagnostic: BR(t) R(t) = B_z0 R_0^2 up to the numerical
     mixing at the fuel/liner contact, whose error must CONVERGE under grid refinement
     (256 -> 512 zones; measured 29% -> 19% -> 12% at 1024, convergence ratio ~5).
     Check (3) only proves the column is wired to the f-weighted definition; the
     mass-fraction weighting itself is biased low in mixed cells (documented in
     src/pgen/maglif_magnetization.hpp), which (4) bounds.
  5. A 3-D (r, phi, z) wedge with B_z on and a seeded axial perturbation keeps
     max|div B| at machine precision (constrained transport unbroken).

Oracle: Layer 1 -- analytic.  Ideal-MHD flux freezing (B_z/rho is a Lagrangian
invariant in 1-D radial flow; the flux threading the fuel is conserved), the closed-form
SI field calibration, an independent re-integration of Eq. 17 from the output profile,
and the CT identity div B = 0.
"""

import os
import sys

import numpy as np
import test_suite.testutils as testutils

sys.path.insert(0, os.path.join(testutils._repo_root(), "vis", "python"))
import athena_read  # noqa: E402
import bin_convert  # noqa: E402

INPUT = os.path.join(testutils._repo_root(), "tst", "inputs", "maglif_bz_flux.athinput")
RUN_DIR = testutils.pgen_run_dir("maglif")

# Values that must match inputs/maglif_bz_flux.athinput.
BZ_TESLA = 35.0
DENSITY_CGS = 1.0
VELOCITY_CGS = 1.0e6
D_FUEL = 0.01          # code density (= g/cc with density_cgs = 1)
R_FUEL_CODE = 0.4      # r_fuel = 0.04 cm / length_cgs 0.1


def _tesla_to_code():
    """Independent SI calibration: B_code = B_T / sqrt(mu0_SI * P_unit[Pa])."""
    mu0 = 4.0e-7 * np.pi
    p_unit_pa = 0.1 * DENSITY_CGS * VELOCITY_CGS**2
    return 1.0 / np.sqrt(mu0 * p_unit_pa)


def _run(basename, args):
    """Run the deck with overrides; return (history dict, sorted snapshot paths)."""
    hst = os.path.join(RUN_DIR, f"{basename}.user.hst")
    if os.path.exists(hst):
        os.remove(hst)
    bindir = os.path.join(RUN_DIR, "bin")
    if os.path.isdir(bindir):
        for f in os.listdir(bindir):
            if f.startswith(basename + "."):
                os.remove(os.path.join(bindir, f))
    ok = testutils.run_pgen("maglif", INPUT, args=[f"job/basename={basename}"] + args)
    assert ok, f"maglif run {basename} failed"
    snaps = []
    if os.path.isdir(bindir):
        snaps = sorted(
            os.path.join(bindir, f) for f in os.listdir(bindir)
            if f.startswith(basename + ".prim.")
        )
    return athena_read.hst(hst), snaps


def _profile_br(d):
    """Eq. 17 from an output profile: f-weighted area and axial flux per unit length."""
    rf = np.asarray(d["x1f"], dtype=float)
    da = np.pi * (rf[1:] ** 2 - rf[:-1] ** 2)
    f = np.clip(np.asarray(d["s_00"], dtype=float)[0, 0], 0.0, 1.0)
    bz = np.asarray(d["bcc3"], dtype=float)[0, 0]
    area = np.sum(f * da)
    flux = np.sum(f * bz * da)
    radius = np.sqrt(area / np.pi)
    return radius, flux / (np.pi * radius)


def _flux_error(hst):
    """Max relative departure of BR*R from its t=0 value (flux conservation)."""
    br_r = hst["BR"] * hst["R_fuel"]
    return np.abs(br_r / br_r[0] - 1.0)


def test_bz0_flux_compression_and_br():
    """1-D radial: SI init, flux freezing, BR column == profile, converging flux."""
    hst, snaps = _run("maglif_bz_flux", [])
    assert "BR" in hst and "R_fuel" in hst, (
        "maglif history lacks the R_fuel/BR columns: the #237 fuel-magnetization "
        "diagnostic (problem/br_hist) is not wired"
    )
    assert len(snaps) >= 5, f"too few snapshots: {len(snaps)}"
    bz0 = BZ_TESLA * _tesla_to_code()

    # (1) SI initialization of the uniform premag field, and BR(0) = B_z0 * R_0.
    d0 = bin_convert.read_binary_as_athdf(snaps[0])
    bz_init = np.asarray(d0["bcc3"], dtype=float)
    assert np.allclose(bz_init, bz0, rtol=1e-6, atol=0.0), (
        f"B_z(t=0) != {BZ_TESLA} T in code units ({bz0:.6e}): got "
        f"[{bz_init.min():.6e}, {bz_init.max():.6e}]"
    )
    assert abs(hst["BR"][0] / (bz0 * hst["R_fuel"][0]) - 1.0) < 1e-10, (
        "BR(t=0) != B_z0 * R_0 for a uniform field"
    )
    # the t=0 fuel is sharp (cell centres r < r_fuel): R_0 is exactly the first face
    # radius past the last fuel cell, independent of the per-turn/per-length scaling
    rf = np.asarray(d0["x1f"], dtype=float)
    rc = 0.5 * (rf[1:] + rf[:-1])
    r0_exact = rf[np.count_nonzero(rc < R_FUEL_CODE)]
    assert abs(hst["R_fuel"][0] / r0_exact - 1.0) < 1e-12, (
        f"R_fuel(0)={hst['R_fuel'][0]:.15e} != sharp fuel face radius {r0_exact:.15e}"
    )

    # (2) Flux freezing in the pure fuel at a strong compression.
    dl = bin_convert.read_binary_as_athdf(snaps[-1])
    rho = np.asarray(dl["dens"], dtype=float)[0, 0]
    bz = np.asarray(dl["bcc3"], dtype=float)[0, 0]
    f = np.asarray(dl["s_00"], dtype=float)[0, 0]
    pure = f > 0.999
    assert pure.sum() >= 8, f"too few pure-fuel cells left: {pure.sum()}"
    comp = rho[pure].max() / D_FUEL
    assert comp > 10.0, f"fuel compression only {comp:.2f}x (need > 10x)"
    inv = (bz[pure] / rho[pure]) / (bz0 / D_FUEL)
    assert np.all(np.abs(inv - 1.0) < 5e-3), (
        f"flux freezing violated in the fuel: B_z/rho / (B_z0/rho_0) in "
        f"[{inv.min():.5f}, {inv.max():.5f}] (compression {comp:.1f}x)"
    )

    # (3) History BR equals an independent post-processing of the snapshot profile.
    th = hst["time"]
    for fp in snaps:
        d = bin_convert.read_binary_as_athdf(fp)
        t = float(d["Time"])
        idx = int(np.argmin(np.abs(th - t)))
        if abs(th[idx] - t) > 1e-6 * max(1.0, t):
            continue
        r_p, br_p = _profile_br(d)
        assert abs(hst["R_fuel"][idx] / r_p - 1.0) < 1e-5, (
            f"t={t:.3f}: R_fuel column {hst['R_fuel'][idx]:.6e} != profile {r_p:.6e}"
        )
        assert abs(hst["BR"][idx] / br_p - 1.0) < 1e-5, (
            f"t={t:.3f}: BR column {hst['BR'][idx]:.6e} != profile {br_p:.6e}"
        )

    # (4) BR*R = B_z0*R_0^2 (flux conservation) up to contact mixing that converges.
    err_lo = _flux_error(hst)
    # two 256-zone MeshBlocks: one 512-zone block exceeds the CUDA team scratch (#297)
    hst_hi, _ = _run("maglif_bz_flux_hi", ["mesh/nx1=512", "meshblock/nx1=256",
                                           "output1/dt=10.0"])
    err_hi = _flux_error(hst_hi)
    cr_lo = hst["R_fuel"][0] / hst["R_fuel"][-1]
    assert cr_lo > 4.0, f"fuel convergence ratio only {cr_lo:.2f} (need > 4)"
    # compare at a common time with CR ~ 2.3 (t = 0.4) and at the end (CR ~ 5)
    for t_c in (0.4, 0.6):
        e_lo = np.interp(t_c, hst["time"], err_lo)
        e_hi = np.interp(t_c, hst_hi["time"], err_hi)
        assert e_hi < 0.75 * e_lo, (
            f"t={t_c}: flux-conservation error does not converge: 256 zones "
            f"{e_lo:.4f}, 512 zones {e_hi:.4f}"
        )
    e_hi_mid = np.interp(0.4, hst_hi["time"], err_hi)
    assert e_hi_mid < 0.08, (
        f"BR*R departs from B_z0*R_0^2 by {e_hi_mid:.3f} at CR~2.3 on 512 zones"
    )


def _profile_br_mass(d):
    """#286 mass coordinate from an output profile: R where the enclosed mass equals the
    fuel mass (rho, B_z uniform in r^2 inside the crossing cell), flux int_0^R B_z dA."""
    rf = np.asarray(d["x1f"], dtype=float)
    da = np.pi * (rf[1:] ** 2 - rf[:-1] ** 2)
    rho = np.asarray(d["dens"], dtype=float)[0, 0]
    f = np.clip(np.asarray(d["s_00"], dtype=float)[0, 0], 0.0, None)
    bz = np.asarray(d["bcc3"], dtype=float)[0, 0]
    m = rho * da
    mf = np.sum(f * m)
    cum = np.concatenate(([0.0], np.cumsum(m)))
    i = int(np.searchsorted(cum, mf) - 1)          # cell where the enclosed mass hits mf
    theta = (mf - cum[i]) / m[i]
    r2 = rf[i] ** 2 + theta * (rf[i + 1] ** 2 - rf[i] ** 2)
    flux = np.sum(bz[:i] * da[:i]) + theta * bz[i] * da[i]
    radius = np.sqrt(r2)
    return radius, flux / (np.pi * radius)


def _flux_error_mass(hst):
    br_r = hst["BR_m"] * hst["R_fuel_m"]
    return np.abs(br_r / br_r[0] - 1.0)


def test_br_mass_coordinate():
    """#286: mass-coordinate R_fuel_m/BR_m: exact at t=0, == profile, conserves flux."""
    hst, snaps = _run("maglif_bz_mass", ["problem/br_mass=true"])
    assert "BR_m" in hst and "R_fuel_m" in hst, "problem/br_mass columns missing"
    bz0 = BZ_TESLA * _tesla_to_code()

    # (1) sharp initial fuel: the enclosed-mass radius is the fuel face radius, so it
    # equals the tracer R_fuel(0) and BR_m(0) = B_z0 R_0
    assert abs(hst["R_fuel_m"][0] / hst["R_fuel"][0] - 1.0) < 1e-12
    assert abs(hst["BR_m"][0] / (bz0 * hst["R_fuel_m"][0]) - 1.0) < 1e-10

    # (2) the history column equals an independent post-processing of the profile
    th = hst["time"]
    ncmp = 0
    for fp in snaps:
        d = bin_convert.read_binary_as_athdf(fp)
        t = float(d["Time"])
        idx = int(np.argmin(np.abs(th - t)))
        if abs(th[idx] - t) > 1e-6 * max(1.0, t):
            continue
        ncmp += 1
        r_p, br_p = _profile_br_mass(d)
        assert abs(hst["R_fuel_m"][idx] / r_p - 1.0) < 1e-5, (
            f"t={t:.3f}: R_fuel_m {hst['R_fuel_m'][idx]:.6e} != profile {r_p:.6e}"
        )
        assert abs(hst["BR_m"][idx] / br_p - 1.0) < 1e-5, (
            f"t={t:.3f}: BR_m {hst['BR_m'][idx]:.6e} != profile {br_p:.6e}"
        )
    assert ncmp >= 3, f"only {ncmp} history samples matched a snapshot"

    # (3) in 1-D radial ideal MHD the enclosed mass is a Lagrangian coordinate and B_z/rho
    # is frozen, so the flux inside the fuel mass is conserved: BR_m R_m = B_z0 R_0^2.
    # The mass coordinate does not see the tracer's mass-fraction weighting, but the
    # discrete B_z still diffuses relative to the mass at the contact, so its error is
    # smaller than the tracer's (measured at t = 0.4: tracer 10.9%, mass 6.2% on 256
    # zones, 3.8% on 512) and falls with resolution.
    err_m = _flux_error_mass(hst)
    err_f = _flux_error(hst)
    hst_hi, _ = _run("maglif_bz_mass_hi", ["mesh/nx1=512", "meshblock/nx1=256",
                                           "output1/dt=10.0", "problem/br_mass=true"])
    err_m_hi = _flux_error_mass(hst_hi)
    for t_c in (0.4, 0.6):
        e_m = np.interp(t_c, th, err_m)
        e_f = np.interp(t_c, th, err_f)
        e_hi = np.interp(t_c, hst_hi["time"], err_m_hi)
        print(f"### t={t_c}: flux error tracer {e_f:.4f}, mass 256 {e_m:.4f}, "
              f"mass 512 {e_hi:.4f}")
        assert e_m < 0.75 * e_f, f"t={t_c}: mass error {e_m:.4f} vs tracer {e_f:.4f}"
        assert e_hi < 0.75 * e_m or e_hi < 1e-3, (
            f"t={t_c}: mass-coordinate flux error does not converge: "
            f"{e_m:.4f} -> {e_hi:.4f}"
        )


def test_br_mass_needs_br_hist():
    """#286: problem/br_mass without problem/br_hist, or with a rod target, aborts."""
    ok = testutils.run_pgen("maglif", INPUT, args=[
        "job/basename=maglif_bz_mass_bad", "problem/br_mass=true",
        "problem/br_hist=false", "time/tlim=0.0"])
    assert not ok, "br_mass without br_hist must abort"
    ok = testutils.run_pgen("maglif", INPUT, args=[
        "job/basename=maglif_bz_mass_rod", "problem/br_mass=true",
        "problem/r_rod=0.01", "time/tlim=0.0"])
    assert not ok, "br_mass with a rod target must abort"


def test_bz0_wedge_divb():
    """3-D (r, phi, z) wedge with B_z on: max|div B| stays at machine precision."""
    hst, _ = _run(
        "maglif_bz_wedge",
        [
            "mesh/nx1=48", "meshblock/nx1=48",
            "mesh/nx2=4", "mesh/x2min=0.0", "mesh/x2max=0.1", "meshblock/nx2=4",
            "mesh/nx3=16", "mesh/x3min=0.0", "mesh/x3max=0.4", "meshblock/nx3=8",
            "problem/perturbation=single_mode", "problem/pert_amp=0.002",
            "problem/pert_mode=2",
            "time/tlim=0.3", "output1/dt=10.0", "problem/br_mass=true",
        ],
    )
    # #286: on the (r, phi, z) wedge the mass-coordinate radius per column (with the
    # per-turn and per-column normalisation) matches the tracer radius for the sharp
    # initial fuel
    assert abs(hst["R_fuel_m"][0] / hst["R_fuel"][0] - 1.0) < 1e-12
    assert abs(hst["BR_m"][0] / hst["BR"][0] - 1.0) < 1e-10
    bz0 = BZ_TESLA * _tesla_to_code()
    dr = 1.0 / 48
    scale = bz0 / dr
    maxdivb = np.max(np.abs(hst["maxdivb"]))
    assert maxdivb < 1e-10 * scale, (
        f"max|div B| = {maxdivb:.3e} (> 1e-10 B_z0/dr = {1e-10 * scale:.3e}) on the "
        f"B_z-on wedge: constrained transport broken"
    )
    assert np.all(np.isfinite(hst["BR"])) and hst["R_fuel"][-1] < hst["R_fuel"][0], (
        "wedge BR non-finite or the fuel did not converge"
    )

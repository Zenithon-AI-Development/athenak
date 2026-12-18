"""
Built-in history totals use the cylindrical cell volume (issue #401, ADR-0004/0016).

Runs two closed cylindrical problems with the built-in shock_tube pgen and reads the
built-in history (``.hydro.hst`` / ``.mhd.hst``):

  * inputs/cyl_hist_volume.athinput -- hydro, 3D (r,phi,z) annular sector
    r in [0.5,1.5], phi in [0,pi/2], z in [0,1]: a radial two-state Riemann problem
    (interface on a cell face) with a uniform axial velocity;
  * inputs/cyl_hist_volume_rz.athinput -- MHD, 2D axisymmetric (r,z) mode (nx2 = 1),
    a solid cylinder r in [0,1] (axis), z in [0,2], dphi = 2 pi, of uniform density and
    uniform B_z with a radial pressure jump.

It asserts:
  1. at t = 0 every conserved column equals its closed-form volume integral, built from
     the annulus volume V(a,b) = 1/2 (b^2 - a^2) dphi Lz (for the uniform solid cylinder
     the mass is pi r2^2 Lz rho);
  2. mass, total energy and (hydro) axial momentum stay constant to round-off while the
     radial waves move mass across radii and reflect off the walls and the axis (closed
     domain, run to t = 0.8; the waves reach the boundaries at t ~ 0.36);
  3. the analytic totals differ from the Cartesian sum rho * (r2 - r1) dphi Lz that the
     history wrote before #401 by far more than the tolerance, so check 1 cannot pass
     with the Cartesian weight.

Oracle: Layer 1 -- analytic.  The exact volume of an annular sector,
V = 1/2 (r_b^2 - r_a^2) dphi Lz (elementary integral of r dr dphi dz), times the uniform
initial states; and the exact conservation of mass, energy and axial momentum by the
conservative finite-volume update in a closed domain (LeVeque 2002, Finite Volume Methods
for Hyperbolic Problems, sec. 4.1, eq. 4.6 summed over cells; the cylindrical form of the
update and its cell volumes are ADR-0004).  Tolerances are round-off bounds: |rel| < 1e-12
covers the sum of ~1e3 cell terms (N eps ~ 2e-13) and the ~150 conservative steps.
"""

# Modules
import os

import numpy as np
import test_suite.testutils as testutils
import athena_read

HYDRO_INPUT = "inputs/cyl_hist_volume.athinput"
RZ_INPUT = "inputs/cyl_hist_volume_rz.athinput"

# Round-off bounds (see module docstring).
ANALYTIC_TOL = 1.0e-12
CONSERVE_TOL = 1.0e-12

# Parameters that must match the decks.
HYDRO = dict(r1=0.5, rs=1.0, r2=1.5, dphi=np.pi / 2.0, lz=1.0, gamma=1.4,
             rho_l=2.0, p_l=2.0, rho_r=0.5, p_r=0.25, w=0.3)
RZ = dict(r1=0.0, rs=0.5, r2=1.0, dphi=2.0 * np.pi, lz=2.0, gamma=5.0 / 3.0,
          rho=1.0, p_l=1.0, p_r=0.1, bz=0.5)


def _vol(a, b, dphi, lz):
    """Exact volume of the annular sector a <= r <= b, 0 <= phi <= dphi, 0 <= z <= lz."""
    return 0.5 * (b * b - a * a) * dphi * lz


def _read(path):
    hst = athena_read.hst(path)
    return {k: np.asarray(v, dtype=float) for k, v in hst.items()}


def _rel(a, b):
    return abs(a - b) / abs(b)


def _assert_conserved(h, col, tol=CONSERVE_TOL):
    x = h[col]
    drift = float(np.max(np.abs(x / x[0] - 1.0)))
    assert drift < tol, f"history '{col}' not conserved: max|x/x0-1| = {drift:g}"


def check_hydro_history(path):
    """Closed-form t=0 totals and conservation for the (r,phi,z) hydro annulus."""
    p = HYDRO
    h = _read(path)
    assert len(h["time"]) > 10 and h["time"][0] == 0.0, "history too short / no t=0 row"
    v_in = _vol(p["r1"], p["rs"], p["dphi"], p["lz"])
    v_out = _vol(p["rs"], p["r2"], p["dphi"], p["lz"])
    mass = p["rho_l"] * v_in + p["rho_r"] * v_out
    ekin = 0.5 * p["w"] ** 2 * mass
    etot = (p["p_l"] * v_in + p["p_r"] * v_out) / (p["gamma"] - 1.0) + ekin
    exact = {"mass": mass, "3-mom": p["w"] * mass, "3-KE": ekin, "tot-E": etot}
    for col, val in exact.items():
        err = _rel(h[col][0], val)
        assert err < ANALYTIC_TOL, (
            f"hydro.hst {col}(t=0) = {h[col][0]!r}, exact {val!r} (rel {err:g})")
    for col in ("1-mom", "2-mom", "1-KE", "2-KE"):
        assert abs(h[col][0]) < ANALYTIC_TOL * mass, f"{col}(t=0) not zero: {h[col][0]}"
    # the Cartesian sum (pre-#401) is far from the exact volume integral
    dr_in, dr_out = p["rs"] - p["r1"], p["r2"] - p["rs"]
    cart = (p["rho_l"] * dr_in + p["rho_r"] * dr_out) * p["dphi"] * p["lz"]
    assert _rel(cart, mass) > 1.0e3 * ANALYTIC_TOL, "test cannot tell the weights apart"
    # the radial wave really moves mass radially (radial KE appears) ...
    assert h["1-KE"].max() > 1.0e-3 * etot, "no radial flow: conservation check is empty"
    # ... yet the conserved integrals stay put
    for col in ("mass", "tot-E", "3-mom"):
        _assert_conserved(h, col)


def check_rz_history(path):
    """Closed-form t=0 totals and conservation for the (r,z) MHD solid cylinder."""
    p = RZ
    h = _read(path)
    assert len(h["time"]) > 10 and h["time"][0] == 0.0, "history too short / no t=0 row"
    v_in = _vol(p["r1"], p["rs"], p["dphi"], p["lz"])
    v_out = _vol(p["rs"], p["r2"], p["dphi"], p["lz"])
    vtot = np.pi * p["r2"] ** 2 * p["lz"]          # dphi = 2 pi: pi r2^2 Lz
    assert _rel(v_in + v_out, vtot) < 1.0e-15
    mass = p["rho"] * vtot
    emag = 0.5 * p["bz"] ** 2 * vtot
    etot = (p["p_l"] * v_in + p["p_r"] * v_out) / (p["gamma"] - 1.0) + emag
    exact = {"mass": mass, "3-ME": emag, "tot-E": etot}
    for col, val in exact.items():
        err = _rel(h[col][0], val)
        assert err < ANALYTIC_TOL, (
            f"mhd.hst {col}(t=0) = {h[col][0]!r}, exact {val!r} (rel {err:g})")
    for col in ("1-mom", "2-mom", "3-mom", "1-KE", "2-KE", "3-KE", "1-ME", "2-ME"):
        assert abs(h[col][0]) < ANALYTIC_TOL * mass, f"{col}(t=0) not zero: {h[col][0]}"
    cart = p["rho"] * (p["r2"] - p["r1"]) * p["dphi"] * p["lz"]
    assert _rel(cart, mass) > 1.0e3 * ANALYTIC_TOL, "test cannot tell the weights apart"
    assert h["1-KE"].max() > 1.0e-3 * etot, "no radial flow: conservation check is empty"
    for col in ("mass", "tot-E"):
        _assert_conserved(h, col)


def _clear(path):
    if os.path.exists(path):
        os.remove(path)   # history output appends to an existing file


def test_verify_cyl_hist_volume_hydro():
    """(r,phi,z) hydro: hydro.hst totals are the cylindrical volume integrals."""
    path = "cyl_hist_volume.hydro.hst"
    try:
        _clear(path)
        assert testutils.run(HYDRO_INPUT), "cylindrical hydro history run failed"
        check_hydro_history(path)
    finally:
        _clear(path)
        testutils.cleanup()


def test_verify_cyl_hist_volume_rz_mhd():
    """(r,z) MHD: mhd.hst totals are the cylindrical volume integrals."""
    path = "cyl_hist_volume_rz.mhd.hst"
    try:
        _clear(path)
        assert testutils.run(RZ_INPUT), "(r,z) MHD history run failed"
        check_rz_history(path)
    finally:
        _clear(path)
        testutils.cleanup()

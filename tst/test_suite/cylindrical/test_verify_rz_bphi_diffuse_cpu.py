"""
Resistive B_phi diffusion in the native (r,z) mode: Bessel J_1 decay (#309 item 4).

The cylindrical resistive B_phi operator (ResistiveBphiOperator, ADR-0004) is verified on
the J_1 eigenmode by test_verify_cyl_bphi_diffuse_cpu.py on a 1-D radial mesh (nx2 =
nx3 = 1).  That mesh is not the (r,z) mode: ADR-0016 switches the mode on for nx2 = 1
with nx3 > 1, where x2 (phi) is inactive and x3 (z) is active.  In (r,z) the operator
takes a different branch: no azimuthal flux and no azimuthal term in its stability
limit, and an active axial flux.  This test runs the same eigenmode on an (r,z) mesh
(nx3 = 4, uniform in z) so that branch is exercised.

Exact solution (independent of the code): B_phi(r,t) = A J_1(k r) exp(-eta k^2 t), k =
j_{1,1}/R.  J_1 solves Bessel's equation of order 1, so
[d_rr + (1/r) d_r - 1/r^2] J_1(k r) = -k^2 J_1(k r) (Abramowitz & Stegun 1972, ch. 9).
The field is uniform in z, so the axial flux is zero whatever the axial operator does:
this test pins the (r,z) branch's radial operator, its axis ghost and its stability
step, NOT the axial flux itself (a z-dependent mode is tracked in #346).

Asserts (same gates as the 1-D test, which states their origin; no new thresholds):
  * eigenmode shape preserved (r-weighted residual < 1e-2), decay rate within 2e-2 of
    exp(-eta k^2 t), near-axis (r < 0.2 R) and far (r > 0.5 R) profile within 2e-2 of
    the analytic one, for the (r,z) run.

Oracle: Layer 1 -- analytic.  Bessel J_1 decay.
"""

# Modules
import os

import numpy as np
import test_suite.testutils as testutils

PROBLEM = "cyl_bphi_diffuse"
input_file = os.path.join(
    testutils._repo_root(), "tst", "inputs", "cyl_bphi_diffuse.athinput"
)


def _weighted_amp(b, ref, w):
    return float((b * ref * w).sum() / (ref * ref * w).sum())


def _dt_exp(path):
    with open(path) as f:
        for line in f:
            if "dt_exp=" in line:
                return float(line.split("dt_exp=")[1].split()[0])
    raise AssertionError("dt_exp not found in the profile header")


def _run(args):
    run_dir = testutils.pgen_run_dir(PROBLEM)
    dat = os.path.join(run_dir, "cyl_bphi_diffuse.dat")
    try:
        os.remove(dat)
    except OSError:
        pass
    assert testutils.run_pgen(PROBLEM, input_file, args), "cyl_bphi_diffuse run failed"
    prof = np.loadtxt(dat)
    dt_exp = _dt_exp(dat)
    os.remove(dat)
    return prof, dt_exp


def test_verify_rz_bphi_diffuse():
    """(r,z) J_1 decay: the analytic gates of the 1-D test, on the (r,z) branch."""
    try:
        prz, _ = _run(["mesh/nx3=4", "meshblock/nx3=4"])
        r, b_num, b_init, b_ana = prz[:, 0], prz[:, 1], prz[:, 2], prz[:, 3]
        w = r
        bscale = float(np.abs(b_init).max())

        a_num = _weighted_amp(b_num, b_init, w)
        resid = float(np.sqrt(((b_num - a_num * b_init) ** 2 * w).sum()
                              / ((a_num * b_init) ** 2 * w).sum()))
        assert resid < 1.0e-2, f"(r,z): J_1 shape not preserved (residual {resid:.3e})"
        a_ana = _weighted_amp(b_ana, b_init, w)
        assert a_ana < 0.999, f"(r,z): analytic decay not applied (a_ana={a_ana:.4f})"
        rate_err = abs(a_num - a_ana) / a_ana
        assert rate_err < 2.0e-2, (
            f"(r,z): decay A={a_num:.5f} vs analytic {a_ana:.5f} ({rate_err:.3e})"
        )
        err = np.abs(b_num - b_ana)
        near = float(err[r < 0.2 * r.max()].max()) / bscale
        far = float(err[r > 0.5 * r.max()].max()) / bscale
        assert near < 2.0e-2, f"(r,z): near-axis max|dB|/B = {near:.3e}"
        assert far < 2.0e-2, f"(r,z): far-field max|dB|/B = {far:.3e}"

    finally:
        testutils.cleanup()

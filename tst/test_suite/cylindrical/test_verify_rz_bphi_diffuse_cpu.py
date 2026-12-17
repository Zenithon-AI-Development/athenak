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
the first leg pins the (r,z) branch's radial operator, its axis ghost and its stability
step, NOT the axial flux itself.

Second leg (#346, axial-flux follow-up): the z-dependent eigenmode
B_phi = A J_1(k r) cos(k_z (z - z_min)) exp(-eta (k^2 + k_z^2) t), k_z = n pi / L_z.
The axial factor solves d_zz f = -k_z^2 f with zero slope at both z ends, which is the
operator's zero-gradient (copy) axial ghost, so the product is an exact eigenmode of
the axisymmetric resistive B_phi equation (separation of variables).  This leg pins
the axial resistive flux F_z = -eta dB_phi/dz: without it the decay would follow
eta k^2 alone, 73 % slower at n = 2 on the unit box, far outside the gate.

Asserts (same gates as the 1-D test, which states their origin; no new thresholds):
  * eigenmode shape preserved (r-weighted residual < 1e-2), decay rate within 2e-2 of
    exp(-eta k^2 t), near-axis (r < 0.2 R) and far (r > 0.5 R) profile within 2e-2 of
    the analytic one, for the (r,z) run;
  * the same three gates on the full (r,z) field of the z-dependent mode against
    exp(-eta (k^2 + k_z^2) t).  The axial discretisation error of the cell-centred
    cosine, (k_z dz)^2/12 = 3e-3 at 32 cells, is inside the 2e-2 rate gate.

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


def _run_rz(args):
    run_dir = testutils.pgen_run_dir(PROBLEM)
    dat = os.path.join(run_dir, "cyl_bphi_diffuse_rz.dat")
    try:
        os.remove(dat)
    except OSError:
        pass
    assert testutils.run_pgen(PROBLEM, input_file, args), "cyl_bphi_diffuse run failed"
    with open(dat) as f:
        head = f.readline()
    kz = float(head.split("kz=")[1].split()[0])
    kw = float(head.split("kwave=")[1].split()[0])
    prof = np.loadtxt(dat)
    os.remove(dat)
    return prof, kw, kz


def test_verify_rz_bphi_diffuse_axial_mode():
    """(r,z) J_1(k r) cos(k_z z) decay: pins the axial resistive flux (#346)."""
    try:
        nz = 32
        prof, kw, kz = _run_rz([f"mesh/nx3={nz}", f"meshblock/nx3={nz}",
                                "problem/kz_mode=2", "problem/n_super=16"])
        r, b_num, b_init, b_ana = prof[:, 0], prof[:, 2], prof[:, 3], prof[:, 4]
        assert kz > kw, f"axial wavenumber {kz:.3f} should exceed k = {kw:.3f}"
        w = r
        bscale = float(np.abs(b_init).max())
        a_num = _weighted_amp(b_num, b_init, w)
        resid = float(np.sqrt(((b_num - a_num * b_init) ** 2 * w).sum()
                              / ((a_num * b_init) ** 2 * w).sum()))
        assert resid < 1.0e-2, f"(r,z) axial mode: shape not preserved ({resid:.3e})"
        a_ana = _weighted_amp(b_ana, b_init, w)
        assert a_ana < 0.999, f"analytic decay not applied (a_ana={a_ana:.4f})"
        # the field decays to ~0.65 of its start at n_super = 16 (radial flux alone:
        # 0.89), so the near/far gates (relative to the initial peak) are not met
        # trivially by a decayed field
        rate_err = abs(a_num - a_ana) / a_ana
        a_radial = a_ana ** (kw ** 2 / (kw ** 2 + kz ** 2))
        print(f"axial mode: k={kw:.4f} kz={kz:.4f} decay {a_num:.5f} vs {a_ana:.5f} "
              f"(error {rate_err:.3e}); radial-only decay would be {a_radial:.5f}")
        assert rate_err < 2.0e-2, (
            f"(r,z) axial mode: decay A={a_num:.5f} vs analytic {a_ana:.5f} "
            f"({rate_err:.3e})"
        )
        err = np.abs(b_num - b_ana)
        near = float(err[r < 0.2 * r.max()].max()) / bscale
        far = float(err[r > 0.5 * r.max()].max()) / bscale
        assert near < 2.0e-2, f"(r,z) axial mode: near-axis max|dB|/B = {near:.3e}"
        assert far < 2.0e-2, f"(r,z) axial mode: far-field max|dB|/B = {far:.3e}"
    finally:
        testutils.cleanup()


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

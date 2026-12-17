"""
Auto-collected wrapper for the operator-split conduction pgen-based unit test.

Builds src/pgen/unit_tests/parabolic_conduction_test.cpp
(-D PROBLEM=unit_tests/parabolic_conduction_test) into the isolated tst/build_unit
directory, runs it, and asserts it exited 0 (all checks passed). The test re-expresses
AthenaK's existing isotropic thermal conduction as a parabolic::ParabolicOperator
(ConductionOperator) and advances it operator-split by the RKL2 super-time-stepping
integrator (issue [4b]/#13, ADR-0001). It verifies, on a 1D static uniform-density medium:
the operator action M(u) equals lambda*(E-E0) for the analytic cosine diffusion eigenmode
(pinning both the conduction flux divergence and the coefficient D = kappa(gamma-1)); the
STS-advanced result matches the analytic exp(lambda t) decay AND the explicit
forward-Euler sub-cycled conduction result (the acceptance comparison); 2nd-order temporal
convergence
under superstep refinement; exact total-energy conservation by the insulated operator; and
stability/decay at dt = 256 dt_exp where forward Euler would diverge. It drives the same
parabolic::OperatorSplitStep tasklist-task body the production Hydro task uses.

Oracle: Layer 1 -- analytic.  On a cosine diffusion eigenmode the operator action equals
lambda*(E-E0) (pinning flux divergence and D = kappa(gamma-1)); the STS-advanced result
matches the analytic exp(lambda t) decay and the explicit forward-Euler reference, shows
2nd-order temporal convergence, conserves energy exactly, and stays stable at
dt = 256 dt_exp.  References: closed form (diffusion eigenmode); Meyer, Balsara & Aslam
2014 (RKL2).

Cylindrical legs (#284, the operator's radial divergence was 0/0 = NaN in cylindrical):
  test_cyl_annulus: on an (r,phi) annulus E = E0 + A cos(n phi) is an exact discrete
    eigenvector; M(u) must equal -(2D/(r dphi)^2)(1-cos(n dphi)) A cos(n phi) to machine
    precision (arc-length phi gradient and 1/r phi divergence); the explicit dt must
    use the arc width r dphi (the deck makes r_min dphi < dr, dphi); STS at 64 dt_exp
    stays bounded, decays the mode and conserves sum r dr dphi E.  #294: the same mode
    through the UNSPLIT explicit Conduction (the default, non-operator-split path): the
    phi-face heat flux, put through the finite-volume divergence (1/(r dphi)) dF2, must
    give the same closed-form tendency (the flux used to divide by dphi, not r dphi, so
    the tendency was r times too large); the radial flux is zero; and the explicit
    Conduction dt must use the arc width.  Oracle: closed form (3-point Laplacian
    eigenvalue).
  test_cyl_explicit_visc_refused: the explicit viscosity stencil is still Cartesian-only,
    so it must refuse <coord> system = cylindrical with a FATAL that names #294 (the
    explicit resistivity carries the same guard; it is MHD-only, so this hydro pgen
    cannot construct it).
  test_cyl_disk: on a radial disk [0,R] the Bessel mode E = E0 + A J0(k r), k = j_{1,1}/R
    (insulated wall, J0'(kR) = 0) has eigenvalue -D k^2; the action pointwise (axis cell
    to (k dr)^2/4), the Rayleigh quotient and the
    STS-advanced mode amplitude match it to O(dr^2), and the volume integral sum r dr E is
    conserved to round-off.  Oracle: analytic Bessel eigenmode (J0 by its power series in
    the test, not by the code under test).
"""

# Modules
import os
import subprocess

import test_suite.testutils as testutils


def test_run():
    """Build + run the operator-split conduction unit test; pass iff it exits 0."""
    passed = testutils.run_unit_test("parabolic_conduction_test")
    assert passed, "parabolic_conduction_test reported a failing check (nonzero exit)"


def test_cyl_annulus():
    """#284: cylindrical (r,phi) annulus, exact azimuthal eigenmode + arc-width dt."""
    passed = testutils.run_unit_test(
        "parabolic_conduction_test",
        args=[
            "coord/system=cylindrical",
            "mesh/nx1=16", "mesh/x1min=0.25", "mesh/x1max=1.25",
            "mesh/nx2=64", "mesh/x2min=0.0", "mesh/x2max=6.283185307179586",
            "meshblock/nx1=16", "meshblock/nx2=32",
        ],
    )
    assert passed, "parabolic_conduction_test (cyl annulus) reported a failing check"


def test_cyl_disk():
    """#284: cylindrical radial disk [0,1], J0 Bessel eigenmode, insulated wall."""
    passed = testutils.run_unit_test(
        "parabolic_conduction_test",
        args=[
            "coord/system=cylindrical", "mesh/x1min=0.0", "mesh/x1max=1.0",
            "meshblock/nx1=32",
        ],
    )
    assert passed, "parabolic_conduction_test (cyl disk) reported a failing check"


_ANNULUS = [
    "coord/system=cylindrical",
    "mesh/nx1=16", "mesh/x1min=0.25", "mesh/x1max=1.25",
    "mesh/nx2=64", "mesh/x2min=0.0", "mesh/x2max=6.283185307179586",
    "meshblock/nx1=16", "meshblock/nx2=32",
]


def test_cyl_explicit_visc_refused(tmp_path):
    """#294: explicit (Cartesian-stencil) viscosity is refused in cylindrical."""
    # build (and run the plain annulus leg once so the binary exists and works)
    assert testutils.run_unit_test("parabolic_conduction_test", args=_ANNULUS)
    exe = os.path.join(
        testutils.unit_build_dir("parabolic_conduction_test"), "src", "athena"
    )
    deck = os.path.join(
        testutils._repo_root(), "inputs", "unit_tests",
        "parabolic_conduction_test.athinput",
    )
    # the command line cannot add a new parameter: write a deck that enables viscosity
    with open(deck) as f:
        text = f.read()
    key = "conductivity = 1.0"
    assert key in text
    visc_deck = tmp_path / "visc_cyl.athinput"
    visc_deck.write_text(text.replace(key, "viscosity = 0.1\n" + key, 1))
    out = subprocess.run(
        [exe, "-i", str(visc_deck)] + _ANNULUS,
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
        cwd=str(tmp_path),
    )
    assert out.returncode != 0, "explicit viscosity ran in cylindrical coordinates"
    assert "explicit viscosity module is Cartesian-only" in out.stdout, out.stdout[-2000:]


def test_cyl_explicit_resistivity_refused(tmp_path):
    """#294: explicit (Cartesian-stencil) Ohmic resistivity is refused in cylindrical."""
    # any cylindrical MHD unit-test binary will do: hed_burn_test is small and fast
    assert testutils.run_unit_test("hed_burn_test")
    exe = os.path.join(testutils.unit_build_dir("hed_burn_test"), "src", "athena")
    deck = os.path.join(
        testutils._repo_root(), "inputs", "unit_tests", "hed_burn_test.athinput"
    )
    with open(deck) as f:
        text = f.read()
    key = "gamma       = 1.6666666666666667"
    assert key in text
    res_deck = tmp_path / "res_cyl.athinput"
    res_deck.write_text(text.replace(key, key + "\nohmic_resistivity = 0.1", 1))
    out = subprocess.run(
        [exe, "-i", str(res_deck)],
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
        cwd=str(tmp_path),
    )
    assert out.returncode != 0, "explicit resistivity ran in cylindrical coordinates"
    assert "Ohmic resistivity" in out.stdout and "Cartesian-only" in out.stdout, (
        out.stdout[-2000:]
    )

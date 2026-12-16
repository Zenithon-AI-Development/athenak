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
    stays bounded, decays the mode and conserves sum r dr dphi E.  Oracle: closed form
    (3-point Laplacian eigenvalue).
  test_cyl_disk: on a radial disk [0,R] the Bessel mode E = E0 + A J0(k r), k = j_{1,1}/R
    (insulated wall, J0'(kR) = 0) has eigenvalue -D k^2; the action pointwise (axis cell
    to (k dr)^2/4), the Rayleigh quotient and the
    STS-advanced mode amplitude match it to O(dr^2), and the volume integral sum r dr E is
    conserved to round-off.  Oracle: analytic Bessel eigenmode (J0 by its power series in
    the test, not by the code under test).
"""

# Modules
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

"""
Auto-collected wrapper for the grey FLD operator pgen-based unit test.

Builds src/pgen/unit_tests/fld_grey_operator_test.cpp
(-D PROBLEM=unit_tests/fld_grey_operator_test) into the isolated tst/build_unit directory,
runs it, and asserts it exited 0 (all checks passed). The test exercises the grey
flux-limited radiation diffusion operator (FLDGreyOperator) with the Larsen flux limiter,
re-expressed as a parabolic::ParabolicOperator (issue [8a]/#17, ADR-0001), on real device
kernels. It verifies: the Larsen limiter limits (lambda(0)=1/3 diffusion limit, the
free-streaming flux cap lambda*R<=1 with lambda*R->1 as R->inf, monotonicity); the
operator
action M(E) reproduces the discrete diffusion eigenvalue lambda_eig*(E-E0) with
D = c/(3 chi) on an optically-thick cosine eigenmode; conservation by the insulated
operator; and a finite, positive explicit stable dt.

Oracle: Layer 1 -- analytic.  The Larsen flux limiter is checked against its closed-form
limits (lambda(0)=1/3 diffusion limit, free-streaming cap lambda*R->1, monotonicity) and
the operator action against the discrete diffusion eigenvalue lambda_eig*(E-E0) with
D = c/(3 chi) on an optically-thick cosine eigenmode; plus exact conservation by the
insulated operator.  Plus the sustained steep front (#194), with the Lax-Friedrichs term
on and off (#344): finite, inside the discrete maximum-principle bounds [e_lo,
max(e_hi, e_source)] (both flux forms are D_eff (E_j - E_i), D_eff >= 0), and the #255
guard never accepted a violating step.  The bound is the guard's own rejection criterion,
so it bites only if the guard is disabled or gives up.  References: closed form; Larsen
flux limiter; discrete maximum principle (Harten 1983, J. Comput. Phys. 49, 357).
"""

# Modules
import test_suite.testutils as testutils


def test_run():
    """Build + run the grey FLD operator unit test; pass iff it exits 0."""
    passed = testutils.run_unit_test("fld_grey_operator_test")
    assert passed, "fld_grey_operator_test reported a failing check (nonzero exit)"

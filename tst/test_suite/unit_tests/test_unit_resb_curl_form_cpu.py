"""
Auto-collected wrapper for the cylindrical variable-eta resb operator unit test (#207).

Builds src/pgen/unit_tests/resb_curl_form_test.cpp
(-D PROBLEM=unit_tests/resb_curl_form_test) and asserts it exited 0.

Oracle: Layer 1 -- analytic.
Exact discrete identities.  Faraday + Ohm in (r,phi,z):
dB_phi/dt = d_r[eta (1/r) d_r(r B_phi)] (Jackson; any resistive-MHD text).  A current-free
B = c/r must stay fixed for any eta(r); B = r with uniform eta has dB/dt = 0 (axis cell
included); eta = eta0 r with B = r^2 gives dB/dt = 6 eta0 r; summation by parts gives the
discrete energy law sum r B M(B) = -sum eta_f r_f J_f^2; and the forward-Euler bound
lambda_max * dt_exp <= 2 from power iteration.
"""

# Modules
import test_suite.testutils as testutils


def test_run():
    """Build + run the resb curl-form unit test; pass iff it exits 0."""
    passed = testutils.run_unit_test("resb_curl_form_test")
    assert passed, "resb_curl_form_test reported a failing check (nonzero exit)"

"""
Auto-collected wrapper for the Cartesian internal-face prolongation unit test (#374).

Builds src/pgen/unit_tests/cart_prolong_divb_test.cpp
(-D PROBLEM=unit_tests/cart_prolong_divb_test), runs it, and asserts it exited 0.  The
test applies the Toth & Roe internal-face prolongation (ProlongFCInternal, Cartesian 2D
and 3D) to one coarse cell, for cubic cells and for fine cells of aspect ratio up to
8 (dx = 0.3 x 1 x 2.5 and 1 x 1 x 4), and checks that
  * every fine cell is div-free (relative FV divergence < 1e-14) for arbitrary div-free
    outer faces, and the outer faces are not modified;
  * the exact face averages of a quadratic div-free field B = curl(A), A a random cubic,
    are reproduced on the internal faces (relative error < 1e-12).
Before #374 the formula had no aspect-ratio factors: div-free and exact only for cubic
cells.

Oracle: Layer 1 -- analytic.  The finite-volume identity sum(A*B) = 0 per fine cell
(A1 = dx2 dx3, A2 = dx1 dx3, A3 = dx1 dx2) and the exact face averages of an analytic
div-free field (Toth & Roe 2002, JCP 180, 736: the prolongation is the
divergence-free quadratic reconstruction, exact for quadratic fields).  Method-correctness
anchor of the Cartesian AMR run tests test_verify_amr_shared_face_{cpu,mpicpu}.
"""

# Modules
import test_suite.testutils as testutils


def test_run():
    """Build + run the Cartesian prolongation div(B)=0 unit test; pass iff it exits 0."""
    passed = testutils.run_unit_test("cart_prolong_divb_test")
    assert passed, "cart_prolong_divb_test reported a failing check (nonzero exit)"

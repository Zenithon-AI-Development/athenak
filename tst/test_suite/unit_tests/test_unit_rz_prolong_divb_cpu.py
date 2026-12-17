"""
Auto-collected wrapper for the 2D axisymmetric (r,z) prolongation unit test (#247).

Builds src/pgen/unit_tests/rz_prolong_divb_test.cpp
(-D PROBLEM=unit_tests/rz_prolong_divb_test), runs it, and asserts it exited 0.  The test
applies the (r,z) Balsara / Toth & Roe internal-face prolongation (ProlongFCInternalRZ) to
one coarse cell with arbitrary div-free outer fluxes (incl. a cell on the r = 0 axis) and
checks that every fine cell is div-free under the cylindrical finite-volume operator, that
the shared faces are untouched, that the analytic div-free states B_z = const and
B_r = c/r are reproduced exactly, and that ProlongFCSharedX3FaceRZ conserves the coarse
annular face flux.

Oracle: Layer 1 -- analytic.  The finite-volume identity sum(A*B) = 0 per fine cell
(A1 = r dz, A3 = (r_p^2 - r_m^2)/2, as Face1Area / Face3Area), flux conservation, and the
exact analytic div-free states.  This is the method-correctness anchor for the Layer-1
run test test_verify_cyl_rz_amr_cpu (max|div B| on an adaptive (r,z) mesh).
"""

# Modules
import test_suite.testutils as testutils


def test_run():
    """Build + run the (r,z) prolongation div(B)=0 unit test; pass iff it exits 0."""
    passed = testutils.run_unit_test("rz_prolong_divb_test")
    assert passed, "rz_prolong_divb_test reported a failing check (nonzero exit)"

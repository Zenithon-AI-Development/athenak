"""
2D axisymmetric (r,z) AMR field loop under MPI (4 ranks) (ADR-0016, issue #247).

The MPI companion of test_verify_cyl_rz_amr_cpu: the same deck
(inputs/cyl_field_loop_rz_amr.athinput) on 4 ranks, so the refined block and its coarse
neighbours sit on different ranks and the (r,z) restriction / prolongation / flux and EMF
corrections cross rank boundaries (MPI buffer packing of the (r,z) neighbour set: x1
faces, x3 faces and x3x1 edges only).  The history reduction sums the per-rank columns:
nmb and mass are global sums, and the summed per-rank max|div(B)| is an upper bound of
the global maximum, so the round-off assertion stays valid.

Oracle: Layer 1 -- analytic.  Same as test_verify_cyl_rz_amr_cpu: the FV identity
div(B) = 0 (< 1e-10) and exact mass conservation (< 1e-12) in the closed domain.
"""

# Modules
import glob
import os

import test_suite.testutils as testutils
from test_suite.cylindrical.test_verify_cyl_rz_amr_cpu import check_rz_amr_history

NRANKS = 4
input_file = os.path.join(
    testutils._repo_root(), "tst", "inputs", "cyl_field_loop_rz_amr.athinput"
)


def test_verify_cyl_rz_amr_mpi():
    """Adaptive (r,z) loop on 4 ranks: div(B) and mass at round-off."""
    repo_root = testutils._repo_root()
    build_dir = testutils.pgen_build_dir("cyl_field_loop_mpi")
    run_dir = os.path.join(build_dir, "src")
    hst_file = os.path.join(run_dir, "cyl_field_loop_rz_amr.user.hst")
    original_dir = os.getcwd()
    try:
        os.chdir(repo_root)
        config = ["cmake", "-D", "Athena_ENABLE_MPI=ON", "-D", "PROBLEM=cyl_field_loop",
                  "-B", build_dir]
        assert testutils.run_command(config), "CMake (MPI) configuration failed"
        os.chdir(run_dir)
        assert testutils.run_command(["make", "-j", f"{os.cpu_count()}"]), (
            "MPI build of the cyl_field_loop pgen failed"
        )
        if os.path.exists(hst_file):
            os.remove(hst_file)
        assert testutils.run_command(
            ["mpirun", "-np", str(NRANKS), "./athena", "-i", input_file]
        ), "adaptive (r,z) cyl_field_loop MPI run failed"
        check_rz_amr_history(hst_file)
    finally:
        os.chdir(original_dir)
        for f in glob.glob(os.path.join(run_dir, "cyl_field_loop_rz_amr.*")):
            try:
                os.remove(f)
            except OSError:
                pass

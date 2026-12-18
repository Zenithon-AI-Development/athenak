"""
History output: per-column cross-rank reduction (SUM / MAX / MIN) on 4 ranks (#357).

Builds src/pgen/unit_tests/hist_reduce_test.cpp with -D Athena_ENABLE_MPI=ON and runs it
under ``mpirun -np 4`` (one MeshBlock per rank).  Each rank writes v = rank+1 (or -v,
2v) into six history columns marked SUM, MAX or MIN; rank 0 must write the global sum,
maximum or minimum of each.  Before #357 every column was summed (MAX/MIN did not
exist), so max would read 10 instead of 4.  max_neg (-1) also rules out a rank-0-only
scheme that pads the other ranks with 0.

Oracle: Layer 1 -- analytic.  Closed-form sum / max / min of v_r = r+1, r = 0..3
(test_unit_hist_reduce_cpu.expected_columns); exact in floating point.

Auto-collected by run_test_suite.py under --mpicpu (module name contains ``_mpicpu``).
"""

import os

import test_suite.testutils as testutils
from test_suite.unit_tests import test_unit_hist_reduce_cpu as base

NAME = base.NAME
NRANKS = 4


def test_run_mpi():
    repo_root = testutils._repo_root()
    build_dir = testutils.unit_build_dir(NAME + "_mpi")
    input_file = os.path.join(repo_root, "inputs", "unit_tests", NAME + ".athinput")
    hst = os.path.join(build_dir, "src", f"{NAME}.user.hst")
    original_dir = os.getcwd()
    try:
        os.chdir(repo_root)
        assert testutils.run_command(
            ["cmake", "-D", "Athena_ENABLE_MPI=ON", "-D", f"PROBLEM=unit_tests/{NAME}",
             "-B", build_dir]), "CMake (MPI) configuration failed"
        os.chdir(os.path.join(build_dir, "src"))
        assert testutils.run_command(["make", "-j", f"{os.cpu_count()}"]), "MPI build"
        if os.path.exists(hst):
            os.remove(hst)
        assert testutils.run_command(
            ["mpirun", "-np", str(NRANKS), "./athena", "-i", input_file]
        ), f"{NAME} failed under MPI (see test log)"
    finally:
        os.chdir(original_dir)
    base.check_columns(base.read_hst(hst), NRANKS)

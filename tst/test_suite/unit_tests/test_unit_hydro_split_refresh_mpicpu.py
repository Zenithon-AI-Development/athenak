"""
Multi-rank (MPI) check of the pure-Hydro refresh after split conduction (#366).

Builds src/pgen/unit_tests/hydro_split_refresh_test.cpp with -D Athena_ENABLE_MPI=ON and
runs it under ``mpirun -np 4`` with eight MeshBlocks along x1 (two per rank), so the
refresh's ghost exchange crosses ranks.

Oracle: Layer 1 -- analytic.  The same exact identity as
test_unit_hydro_split_refresh_cpu:
at stage 1, w0 == ConsToPrim(u1) on every active cell, and the rank-local internal
ghost zones equal the neighbour's active cells.

Auto-collected by run_test_suite.py under --mpicpu (module name contains ``_mpicpu``).
"""

import os

import test_suite.testutils as testutils

NAME = "hydro_split_refresh_test"
NRANKS = 4


def test_eight_blocks_mpi():
    """Eight blocks on 4 ranks."""
    repo_root = testutils._repo_root()
    build_dir = testutils.unit_build_dir(NAME + "_mpi")
    input_file = os.path.join(repo_root, "inputs", "unit_tests", NAME + ".athinput")
    original_dir = os.getcwd()
    try:
        os.chdir(repo_root)
        assert testutils.run_command(
            ["cmake", "-D", "Athena_ENABLE_MPI=ON", "-D", f"PROBLEM=unit_tests/{NAME}",
             "-B", build_dir]), "CMake (MPI) configuration failed"
        os.chdir(os.path.join(build_dir, "src"))
        assert testutils.run_command(["make", "-j", f"{os.cpu_count()}"]), "MPI build"
        assert testutils.run_command(
            ["mpirun", "-np", str(NRANKS), "./athena", "-i", input_file,
             "meshblock/nx1=8"]), f"{NAME} failed under MPI (see test log)"
    finally:
        os.chdir(original_dir)

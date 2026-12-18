"""
Multi-rank (MPI) check of the primitive refresh after the split tasks (#287 item 1).

Builds src/pgen/unit_tests/split_prim_refresh_test.cpp with -D Athena_ENABLE_MPI=ON and
runs it under ``mpirun -np 4`` with eight radial MeshBlocks (two per rank), on the
Strang + preheat and the Lie e-i exchange legs.  The refresh's ghost exchange now
crosses ranks.

Oracle: Layer 1 -- analytic.  The same exact identity as test_unit_split_prim_refresh_cpu:
at stage 1, w0 == ConsToPrim(u1) on every active cell, and the rank-local internal
ghost zones equal the neighbour's active cells.

Auto-collected by run_test_suite.py under --mpicpu (module name contains ``_mpicpu``).
"""

import os

import test_suite.testutils as testutils

NAME = "split_prim_refresh_test"
NRANKS = 4


def _build_and_run(input_name, args):
    repo_root = testutils._repo_root()
    build_dir = testutils.unit_build_dir(NAME + "_mpi")
    input_file = os.path.join(repo_root, "inputs", "unit_tests", input_name)
    original_dir = os.getcwd()
    try:
        os.chdir(repo_root)
        assert testutils.run_command(
            ["cmake", "-D", "Athena_ENABLE_MPI=ON", "-D", f"PROBLEM=unit_tests/{NAME}",
             "-B", build_dir]), "CMake (MPI) configuration failed"
        os.chdir(os.path.join(build_dir, "src"))
        assert testutils.run_command(["make", "-j", f"{os.cpu_count()}"]), "MPI build"
        assert testutils.run_command(
            ["mpirun", "-np", str(NRANKS), "./athena", "-i", input_file] + args
        ), f"{NAME} failed under MPI (see test log)"
    finally:
        os.chdir(original_dir)


def test_strang_preheat_mpi():
    """Strang + preheat on 4 ranks (8 blocks)."""
    _build_and_run("split_prim_refresh_test.athinput",
                   ["meshblock/nx1=8", "mhd/strang_split=true"])


def test_lie_eiq_mpi():
    """Lie e-i exchange, no HED sources, on 4 ranks (8 blocks)."""
    _build_and_run("split_prim_refresh_nohed_test.athinput",
                   ["meshblock/nx1=8", "mhd/eiq_coupling=true", "problem/fele0=0.9"])

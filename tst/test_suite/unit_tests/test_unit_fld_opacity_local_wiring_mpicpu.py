"""
MPI companion of test_unit_fld_opacity_local_wiring_cpu (#279), check (e) only.

Builds src/pgen/unit_tests/fld_opacity_local_wiring_test.cpp with -D Athena_ENABLE_MPI=ON
and runs it under ``mpirun -np 2`` on 4 MeshBlocks with problem/exchange_only=true. The u0
ghosts hold a stale state; after MHD::RefreshFldLocalChi every in-domain ghost chi must
equal chi of the true state at that position (taken from the neighbour, across the rank
boundary).

Oracle: Layer 2 -- self-consistency.
The per-cell table chain evaluated on the true state.
"""

# Modules
import os

import test_suite.testutils as testutils

NAME = "fld_opacity_local_wiring_test"
NRANKS = 2


def test_run_mpi():
    """Build (MPI) + mpirun check (e) of the grey local-chi wiring test (exit 0)."""
    repo_root = testutils._repo_root()
    build_dir = testutils.unit_build_dir(NAME + "_mpi")
    input_file = os.path.abspath(
        os.path.join(repo_root, "inputs", "unit_tests", NAME + ".athinput")
    )
    table = os.path.join(repo_root, "inputs", "ionmix", "al-imx-004.cn4")
    original_dir = os.getcwd()
    try:
        os.chdir(repo_root)
        config = [
            "cmake",
            "-D", "Athena_ENABLE_MPI=ON",
            "-D", f"PROBLEM=unit_tests/{NAME}",
            "-B", build_dir,
        ]
        assert testutils.run_command(config), "CMake (MPI) configuration failed"
        os.chdir(os.path.join(build_dir, "src"))
        assert testutils.run_command(
            ["make", "-j", f"{os.cpu_count()}"]
        ), "MPI build of fld_opacity_local_wiring_test failed"
        passed = testutils.run_command(
            ["mpirun", "-np", str(NRANKS), "./athena", "-i", input_file,
             f"mhd/eos_table={table}", "mesh/nx1=16",
             "meshblock/nx1=4", "problem/exchange_only=true"]
        )
        assert passed, (
            "fld_opacity_local_wiring_test (e) failed under MPI: chi ghosts were not "
            "taken from the neighbour across the rank boundary"
        )
    finally:
        os.chdir(original_dir)

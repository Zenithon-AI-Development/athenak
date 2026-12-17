"""
MPI companion of test_unit_mgfld_local_chi_cpu (#217), battery E only.

Builds src/pgen/unit_tests/mgfld_local_chi_test.cpp with -D Athena_ENABLE_MPI=ON and runs
it under ``mpirun -np 2`` on 4 MeshBlocks with problem/exchange_only=true. The u0 ghosts
hold a stale state; after MHD::RefreshMgfldLocalChi every in-domain ghost chi_g must equal
chi_g of the true state at that position (taken from the neighbour, across the rank
boundary).

Oracle: Layer 2 -- self-consistency.
The per-cell table chain evaluated on the true state (identity).
"""

# Modules
import os

import test_suite.testutils as testutils

NAME = "mgfld_local_chi_test"
NRANKS = 2


def test_run_mpi():
    """Build (MPI) + mpirun battery E of the multigroup local-chi test (exit 0)."""
    repo_root = testutils._repo_root()
    build_dir = os.path.join(repo_root, "tst", "build_unit", NAME + "_mpi")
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
        ), "MPI build of mgfld_local_chi_test failed"
        passed = testutils.run_command(
            ["mpirun", "-np", str(NRANKS), "./athena", "-i", input_file,
             f"mhd/eos_table={table}", f"mhd/mgfld_opacity_file={table}",
             "meshblock/nx1=8", "problem/exchange_only=true"]
        )
        assert passed, (
            "mgfld_local_chi_test (E) failed under MPI: chi_g ghosts were not taken from "
            "the neighbour across the rank boundary, or the stability dt differs by rank"
        )
    finally:
        os.chdir(original_dir)

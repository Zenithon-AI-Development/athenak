"""
MPI variant of the dynamic-AMR coefficient-staleness gate (#266): 4 ranks, so the
regrid's load balancing migrates blocks (and their u0) across ranks.  Same oracle as
test_verify_local_coeff_regrid_cpu.py: at every AMR check eta_resb and fld_chi_cell
equal the coefficients recomputed from the current state on every block and cell
(ghosts included), to round-off.

Oracle: Layer 2 -- self-consistency.
See the _cpu wrapper.
"""

import os

import test_suite.testutils as testutils

NAME = "local_coeff_regrid_test"
NRANKS = 4  # 4 root MeshBlocks; refinement + load balancing migrates blocks


def test_run_mpi():
    """Build (MPI) + mpirun the coefficient-staleness regrid test (exit 0)."""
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
        ), "MPI build of local_coeff_regrid_test failed"
        passed = testutils.run_command(
            ["mpirun", "-np", str(NRANKS), "./athena", "-i", input_file,
             f"mhd/eos_table={table}"]
        )
        assert passed, (
            "local_coeff_regrid_test failed under MPI: eta_resb and/or fld_chi_cell "
            "were stale after a dynamic AMR regrid that moved blocks across ranks"
        )
    finally:
        os.chdir(original_dir)

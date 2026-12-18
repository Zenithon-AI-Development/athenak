"""
Turbulence forcing refresh (#368) on 4 MPI ranks.

Same pgen and checks as test_unit_turb_prim_refresh_cpu.py with -D Athena_ENABLE_MPI=ON,
8 MeshBlocks in x1 on 4 ranks (two neighbouring blocks per rank), pure hydro and pure
MHD.  The pgen gathers the blocks of all ranks before the ghost check, so the faces
between ranks (filled by the refresh's MPI exchange) are checked bit for bit too.

Oracle: Layer 1 -- analytic.  Exact identities w0 = ConsToPrim(u1) and ghost =
neighbour's active cell (see test_unit_turb_prim_refresh_cpu.py).

Auto-collected by run_test_suite.py under --mpicpu (module name contains ``_mpicpu``).
"""

import os

import test_suite.testutils as testutils

NAME = "turb_prim_refresh_test"


def test_run_mpi():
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
            ["mpirun", "-np", "4", "./athena", "-i", input_file, "mesh/nx1=64"]
        ), f"{NAME} failed under MPI (see test log)"
        mhd_deck = os.path.join(repo_root, "inputs", "unit_tests",
                                "turb_prim_refresh_mhd.athinput")
        assert testutils.run_command(
            ["mpirun", "-np", "4", "./athena", "-i", mhd_deck, "mesh/nx1=64"]
        ), f"{NAME} (MHD) failed under MPI (see test log)"
    finally:
        os.chdir(original_dir)

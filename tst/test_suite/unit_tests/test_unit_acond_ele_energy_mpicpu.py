"""
Two-temperature anisotropic conduction across MPI ranks (#281, follow-up of #232).

The MPI companion to test_unit_acond_ele_energy_cpu: builds the same pgen
(src/pgen/unit_tests/acond_ele_energy_test.cpp) with -D Athena_ENABLE_MPI=ON into its
own build directory and runs the 2D oblique leg (4 MeshBlocks) under ``mpirun -np 4``,
so every block face is a cross-rank ghost exchange carrying e_ele.  The pgen reduces its
sums, extrema and the explicit dt over all ranks (MPI_Allreduce) so every rank checks the
same global values and exits the same way.  The hot spots sit inside one rank's block, so
the local explicit dt differs by rank and the leg needs the global dt reduction in
parabolic::OperatorSplitStep (without it the ranks take different RKL2 stage counts).

Oracle: Layer 1 -- analytic.  In the insulated box the volume-weighted sums of e_ele and
e_ion are each conserved, and T_e and T_i obey their maximum principles.
Auto-collected by run_test_suite.py under --mpicpu (module name contains ``_mpicpu``).
"""

# Modules
import os

import test_suite.testutils as testutils

NAME = "acond_ele_energy_test"
NRANKS = 4


def test_oblique_mpi():
    """Build (MPI) + mpirun the oblique leg on 4 ranks; pass iff it exits 0."""
    repo_root = testutils._repo_root()
    build_dir = os.path.join(repo_root, "tst", "build_unit", NAME + "_mpi")
    input_file = os.path.abspath(
        os.path.join(repo_root, "inputs", "unit_tests", NAME + ".athinput")
    )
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
        ), f"MPI build of {NAME} failed"
        args = [
            "problem/check=oblique",
            "mesh/nx2=64",
            "meshblock/nx2=32",
            "problem/b_angle_deg=30",
            "problem/amp=0.5",
            "problem/amp_i=0.5",
            f"problem/want_nmb={NRANKS}",
            f"problem/want_ranks={NRANKS}",
            # hot spots inside one rank's block (not on the shared corner), so the
            # explicit dt differs by rank: without the global dt reduction the ranks
            # take different RKL2 stage counts
            "problem/spot_frac=0.3",
        ]
        passed = testutils.run_command(
            ["mpirun", "-np", str(NRANKS), "./athena", "-i", input_file] + args
        )
        assert passed, (
            f"{NAME} oblique leg failed under MPI: e_ele/e_ion not conserved across "
            "rank boundaries (or a rank-dependent RKL2 stage count)"
        )
    finally:
        os.chdir(original_dir)

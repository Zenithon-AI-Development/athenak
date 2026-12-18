"""
Coupled resb driven radial ghosts on an SMR mesh across MPI ranks (#371).

The MPI companion to the SMR legs of test_unit_resb_driven_outer_cpu: builds the same
pgen (src/pgen/unit_tests/resb_driven_outer_test.cpp) with -D Athena_ENABLE_MPI=ON and
runs resb_driven_outer_smr_test.athinput (2D (r,z) mesh, z band [0.25, 0.75] refined over
the whole radius) on 1 and 4 ranks, for the axis and the annulus geometry.  On 4 ranks
the coarse/fine exchange that feeds the prolongation crosses ranks, and the coarse
ghosts at the driven faces are filled on each rank from its own blocks' driven ghosts.

Oracle: Layer 1 -- analytic.  B_phi = C r (uniform J_z) with uniform eta is an exact
steady state of the refined discrete operator when the coarse ghost across the driven
face holds C r at the coarse ghost centre; the pgen checks b0.x2f = C r to 1e-10 C R
after four RKL2 super-steps at 50x the explicit dt, and reads the coarse ghosts back
(C r_g at driven faces, -B(cis) at the axis) to 1e-12 C R, reduced over all ranks.
Auto-collected by run_test_suite.py under --mpicpu (module name contains ``_mpicpu``).
"""

import os

import pytest

import test_suite.testutils as testutils

NAME = "resb_driven_outer_test"
SMR_ANNULUS = ["mesh/x1min=0.25", "mesh/ix1_bc=user", "refined_region1/x1min=0.25"]


@pytest.mark.parametrize("args", [[], SMR_ANNULUS], ids=["axis", "annulus"])
def test_driven_outer_smr_mpi(args):
    repo_root = testutils._repo_root()
    build_dir = testutils.unit_build_dir(NAME + "_mpi")
    input_file = os.path.abspath(os.path.join(
        repo_root, "inputs", "unit_tests", "resb_driven_outer_smr_test.athinput"))
    original_dir = os.getcwd()
    try:
        os.chdir(repo_root)
        config = ["cmake", "-D", "Athena_ENABLE_MPI=ON",
                  "-D", f"PROBLEM=unit_tests/{NAME}", "-B", build_dir]
        assert testutils.run_command(config), "CMake (MPI) configuration failed"
        os.chdir(os.path.join(build_dir, "src"))
        assert testutils.run_command(["make", "-j", f"{os.cpu_count()}"]), "MPI build"
        for nranks in (1, 4):
            assert testutils.run_command(
                ["mpirun", "-np", str(nranks), "./athena", "-i", input_file] + args
            ), f"{NAME} (SMR) failed on {nranks} rank(s)"
    finally:
        os.chdir(original_dir)

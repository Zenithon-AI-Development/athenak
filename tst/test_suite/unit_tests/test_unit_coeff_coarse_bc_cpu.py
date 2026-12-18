"""
Coarse ghosts at physical faces for the per-cell coefficient fields on SMR (#413).

Builds src/pgen/unit_tests/coeff_coarse_bc_test.cpp and runs
inputs/unit_tests/coeff_coarse_bc_test.athinput (the two-band SMR box of
parabolic_coarse_bc_test, with a tabulated_3t Al gas and the grey FLD, multigroup FLD and
resb operators built with their local coefficients) in 2D and 3D.  For each coefficient
field (fld_chi, mgfld_chi, resb_eta):
Part 1: a linear field in every cell (what a pointwise refresh of a linear state gives),
a stale coarse scratch, one production exchange.  (A) every coarse ghost across a
physical face that the prolongation reads holds f at the coarse centre (the restriction
of the fine ghosts); (B) every fine ghost prolonged from a coarser neighbour holds f at
the fine centre (exact min-mod prolongation; a zero-gradient or stale coarse ghost
clips or spoils the slope next to the face).
Part 2: the production refreshes on a smooth (rho, Te) state; every such coarse ghost is
the mean of the fine physical ghosts it covers.
Red before #413: the coarse ghosts keep the stale value and (B) fails next to the outer
physical faces.

Oracle: Layer 1 -- analytic.  Closed-form linear field; restriction of a linear field is
exact at the coarse centre; min-mod prolongation (van Leer 1979, JCP 32, 101), to 1e-13.
Part 2 is a Layer 2 identity check of the production wiring.
"""

import os

import pytest

import test_suite.testutils as testutils

NAME = "coeff_coarse_bc_test"
DECK = os.path.join("inputs", "unit_tests", "coeff_coarse_bc_test.athinput")
ARGS_3D = ["mesh/nx3=16", "meshblock/nx3=4", "mesh/nx1=16", "meshblock/nx1=4",
           "mesh/nx2=16", "meshblock/nx2=4"]
CASES = [[], ARGS_3D, ["mesh/nghost=4"]]
IDS = ["2d", "3d", "2d_ng4"]


def run(args, nranks=0):
    repo_root = testutils._repo_root()
    build_dir = testutils.unit_build_dir(NAME + ("_mpi" if nranks else ""))
    deck = os.path.abspath(os.path.join(repo_root, DECK))
    table = os.path.join(repo_root, "inputs", "ionmix", "al-imx-004.cn4")
    original_dir = os.getcwd()
    try:
        os.chdir(repo_root)
        config = ["cmake", "-D", f"PROBLEM=unit_tests/{NAME}", "-B", build_dir]
        if nranks:
            config[1:1] = ["-D", "Athena_ENABLE_MPI=ON"]
        assert testutils.run_command(config), "CMake configuration failed"
        os.chdir(os.path.join(build_dir, "src"))
        assert testutils.run_command(["make", "-j", f"{os.cpu_count()}"]), "build"
        cmd = ["./athena", "-i", deck, f"mhd/eos_table={table}",
               f"mhd/mgfld_opacity_file={table}"] + args
        if nranks:
            cmd = ["mpirun", "-np", str(nranks)] + cmd
        assert testutils.run_command(cmd), f"{NAME} failed ({args}, {nranks} ranks)"
    finally:
        os.chdir(original_dir)


@pytest.mark.parametrize("args", CASES, ids=IDS)
def test_coeff_coarse_bc(args):
    run(args)

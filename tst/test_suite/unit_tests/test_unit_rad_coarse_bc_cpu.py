"""
Radiation intensity ghosts at physical faces on SMR: coarse BC before, fine BC after the
prolongation (#432).

Builds src/pgen/unit_tests/rad_coarse_bc_test.cpp and runs
inputs/unit_tests/rad_coarse_bc_test.athinput (radiation transport in flat space-time; a
box with outflow faces and two refined bands across it, so coarse/fine faces end on
every physical face) in 2D, 3D and 2D with nghost = 4. The pgen fills i0 with a linear
field per angle in the active cells (a sentinel in every ghost, a stale value in
coarse_i0), runs the production ghost refresh once (RestrictI, Send/RecvI,
ApplyPhysicalBCs, Prolongate, as Driver::InitBoundaryValuesAndPrimitives), and checks:
(A) every coarse ghost of i0 across a physical face that the prolongation can read holds
the coarse-level outflow value; (B) every fine ghost prolonged from a coarser neighbour
equals the min-mod prolongation with that coarse BC; (C) every fine ghost across a
physical face, the corner/edge ghosts where it meets a coarse/fine face included, is the
zero-gradient copy of the cell next to it. Red before #432: the coarse ghosts kept the
stale value (A, B) and the mixed corner ghosts the sentinel (C).

Oracle: Layer 1 -- analytic.  Closed-form linear field; the outflow BC applied on the
coarse level before the prolongation and on the fine level after it (Athena++
BoundaryValues::ProlongateBoundaries, Stone et al. 2020, ApJS 249, 4) and the min-mod
prolongation (van Leer 1979, JCP 32, 101), evaluated by the test, to 1e-13.
"""

import os

import pytest

import test_suite.testutils as testutils

NAME = "rad_coarse_bc_test"
DECK = os.path.join("inputs", "unit_tests", "rad_coarse_bc_test.athinput")
ARGS_3D = ["mesh/nx3=16", "meshblock/nx3=4", "mesh/nx1=16", "meshblock/nx1=4",
           "mesh/nx2=16", "meshblock/nx2=4"]
CASES = [[], ARGS_3D, ["mesh/nghost=4"]]
IDS = ["rad_2d", "rad_3d", "rad_2d_ng4"]


def run(args, nranks=0):
    repo_root = testutils._repo_root()
    build_dir = testutils.unit_build_dir(NAME + ("_mpi" if nranks else ""))
    deck = os.path.abspath(os.path.join(repo_root, DECK))
    original_dir = os.getcwd()
    try:
        os.chdir(repo_root)
        config = ["cmake", "-D", f"PROBLEM=unit_tests/{NAME}", "-B", build_dir]
        if nranks:
            config[1:1] = ["-D", "Athena_ENABLE_MPI=ON"]
        assert testutils.run_command(config), "CMake configuration failed"
        os.chdir(os.path.join(build_dir, "src"))
        assert testutils.run_command(["make", "-j", f"{os.cpu_count()}"]), "build"
        cmd = ["./athena", "-i", deck] + args
        if nranks:
            cmd = ["mpirun", "-np", str(nranks)] + cmd
        assert testutils.run_command(cmd), f"{NAME} failed ({args}, {nranks} ranks)"
    finally:
        os.chdir(original_dir)


@pytest.mark.parametrize("args", CASES, ids=IDS)
def test_rad_coarse_bc(args):
    run(args)

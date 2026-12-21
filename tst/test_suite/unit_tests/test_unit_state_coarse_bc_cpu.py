"""
MHD state ghosts at physical faces on SMR: coarse BC before, fine BC after the
prolongation (#409).

Builds src/pgen/unit_tests/state_coarse_bc_test.cpp and runs
inputs/unit_tests/state_coarse_bc_test.athinput (a box with outflow faces and two
refined bands across it, so coarse/fine faces end on every physical face): MHD in 2D,
3D and 2D with nghost = 4, and Hydro (state_coarse_bc_hydro_test.athinput, checks A-C)
in 2D and 3D.
The pgen fills u0 with a linear field and b0 with a uniform field in the active cells
and faces (a sentinel in every ghost, a stale value in coarse_u0/coarse_b0), runs the
production ghost refresh once (RestrictU/B, Send/RecvU/B, ApplyPhysicalBCs, Prolongate,
as Driver::InitBoundaryValuesAndPrimitives), and checks: (A) every coarse ghost of u0
across a physical face that the prolongation can read holds the coarse-level outflow
value; (B) every fine ghost prolonged from a coarser neighbour equals the min-mod
prolongation with that coarse BC; (C) every fine ghost across a physical face, the
corner/edge ghosts where it meets a coarse/fine face included, is the zero-gradient copy
of the cell next to it; (E) every face of b0 holds the uniform field.  Red before #409:
the coarse ghosts kept the stale value (A, B, E) and the mixed corner ghosts the
sentinel (C).

Oracle: Layer 1 -- analytic.  Closed-form linear and uniform fields; the outflow BC
applied on the coarse level before the prolongation and on the fine level after it
(Athena++ BoundaryValues::ProlongateBoundaries, Stone et al. 2020, ApJS 249, 4) and the
min-mod prolongation (van Leer 1979, JCP 32, 101), evaluated by the test, to 1e-13.
"""

import os

import pytest

import test_suite.testutils as testutils

NAME = "state_coarse_bc_test"
DECK = os.path.join("inputs", "unit_tests", "state_coarse_bc_test.athinput")
DECK_HYDRO = os.path.join("inputs", "unit_tests", "state_coarse_bc_hydro_test.athinput")
ARGS_3D = ["mesh/nx3=16", "meshblock/nx3=4", "mesh/nx1=16", "meshblock/nx1=4",
           "mesh/nx2=16", "meshblock/nx2=4"]
# (deck, args): MHD 2D, 3D, nghost = 4; Hydro 2D, 3D
CASES = [(DECK, []), (DECK, ARGS_3D), (DECK, ["mesh/nghost=4"]),
         (DECK_HYDRO, []), (DECK_HYDRO, ARGS_3D)]
IDS = ["mhd_2d", "mhd_3d", "mhd_2d_ng4", "hydro_2d", "hydro_3d"]


def run(case, nranks=0):
    deck_rel, args = case
    repo_root = testutils._repo_root()
    build_dir = testutils.unit_build_dir(NAME + ("_mpi" if nranks else ""))
    deck = os.path.abspath(os.path.join(repo_root, deck_rel))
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


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_state_coarse_bc(case):
    run(case)

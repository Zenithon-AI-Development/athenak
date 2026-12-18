"""
Coarse ghosts at physical faces for the explicit parabolic operators on SMR (#396).

Builds src/pgen/unit_tests/parabolic_coarse_bc_test.cpp and runs
inputs/unit_tests/parabolic_coarse_bc_test.athinput (a box with physical faces and two
refined bands across it, so coarse/fine faces end on every physical face) in 2D and 3D.
For isotropic and anisotropic conduction, grey FLD (insulated, and with the inner-x1
Dirichlet source), multigroup FLD (Dirichlet) and alpha diffusion the pgen fills a linear
field, sets the coarse scratch to a stale value, calls ApplyBoundary once, and checks:
(A) every coarse ghost across a physical face that the prolongation can read holds the
coarse-level copy of the operator's fill (zero-gradient copy of the clamped coarse cell;
2 e_src - f across the inner-x1 Dirichlet face); (B) every fine ghost prolonged from a
coarser neighbour equals the min-mod prolongation with that coarse BC (slope 0 at an
insulated face; for the Dirichlet legs, whose linear field has f(x1min) = e_src, the
exact linear field).  Red before #396: the coarse ghosts keep the stale value, and the
fine ghosts next to the inner x1 face take the stale slope.
#411: (C) every fine ghost across a physical face, corner and edge ghosts where a physical
face meets a block face included, holds the operator's physical fill of the exchanged (or
active) cell next to it.  Also run on the uniform multi-block mesh (refinement = none),
where only (C) applies.  Red before #411 at those corner/edge ghosts (they kept u(is,js)).

Oracle: Layer 1 -- analytic.  Closed-form linear field; the coarse-level BC rules of each
operator's ApplyBoundary (as Athena++ ApplyPhysicalBoundariesOnCoarseLevel, Stone et al.
2020, ApJS 249, 4) and the min-mod prolongation (van Leer 1979, JCP 32, 101), both
evaluated by the test from the analytic field, to 1e-13.
"""

import os

import pytest

import test_suite.testutils as testutils

NAME = "parabolic_coarse_bc_test"
DECK = os.path.join("inputs", "unit_tests", "parabolic_coarse_bc_test.athinput")
ARGS_3D = ["mesh/nx3=16", "meshblock/nx3=4", "mesh/nx1=16", "meshblock/nx1=4",
           "mesh/nx2=16", "meshblock/nx2=4"]
# #411: the same legs on the uniform multi-block mesh (no refined bands), check (C) only
ARGS_UNI = ["mesh_refinement/refinement=none", "problem/uniform=true"]
ARGS_PER2 = ["mesh/ix2_bc=periodic", "mesh/ox2_bc=periodic"]
CASES = [[], ARGS_3D, ARGS_UNI, ARGS_3D + ARGS_UNI, ARGS_UNI + ARGS_PER2,
         ["mesh/nghost=4"]]
IDS = ["2d", "3d", "2d_uniform", "3d_uniform", "2d_uniform_periodic_x2", "2d_ng4"]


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
def test_parabolic_coarse_bc(args):
    run(args)

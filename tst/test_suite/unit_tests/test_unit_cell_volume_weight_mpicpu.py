"""
OutputErrors L1 norms and the pdf output use the true cell volume, on 4 ranks (#405).

Same pgen, decks and closed-form checks as test_unit_cell_volume_weight_cpu.py, built
with -D Athena_ENABLE_MPI=ON and run under ``mpirun -np 4`` (one MeshBlock per rank, so
each rank's blocks have their own x1min/x1max and the cell radii come from the block
bounds).  OutputErrors sums the L1 norms with MPI_Allreduce and the pdf output reduces
its histogram to rank 0; both must give the single-rank closed-form values.

Oracle: Layer 1 -- analytic.  Closed forms: test_unit_cell_volume_weight_cpu.expected.
"""

import os

import test_suite.testutils as testutils
from test_suite.unit_tests import test_unit_cell_volume_weight_cpu as base

NRANKS = 4


def test_run_mpi():
    repo_root = testutils._repo_root()
    build_dir = testutils.unit_build_dir(base.NAME + "_mpi")
    run_dir = os.path.join(build_dir, "src")
    original_dir = os.getcwd()
    try:
        os.chdir(repo_root)
        assert testutils.run_command(
            ["cmake", "-D", "Athena_ENABLE_MPI=ON", "-D",
             f"PROBLEM=unit_tests/{base.NAME}", "-B", build_dir]), "CMake (MPI)"
        os.chdir(run_dir)
        assert testutils.run_command(["make", "-j", f"{os.cpu_count()}"]), "MPI build"
        for leg in ("hydro_cyl", "mhd_rz_amr", "mhd_rz", "mhd_rz_iso", "hydro_cart"):
            deck = base.LEGS[leg]["deck"]
            base.clear(run_dir, deck)
            assert testutils.run_command(
                ["mpirun", "-np", str(NRANKS), "./athena", "-i", base.deck_path(deck)]
                + base.leg_args(leg)), f"{leg} failed under MPI (see test log)"
            base.check(run_dir, leg)
    finally:
        os.chdir(original_dir)

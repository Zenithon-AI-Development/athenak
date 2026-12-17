"""
(r,z) AMR initial refinement (<mesh_refinement>/refine_initial) under MPI (4 ranks).

The MPI companion of test_verify_rz_amr_initial_refine_cpu: the same deck on 4 ranks,
so the initial-refinement pass redistributes the new MeshBlocks across ranks (load
balancing inside RedistAndRefineMeshBlocks, refine flags gathered over all ranks) before
the problem generator re-samples the IC.  Asserts the t = 0 snapshot only: refined, and
the analytic IC on every finest-level cell and on the whole finest-level composite.

Oracle: Layer 1 -- analytic.  The IC evaluated independently in Python from the deck
geometry, as in test_verify_rz_amr_initial_refine_cpu.
"""

import glob
import os

import test_suite.testutils as testutils
from test_suite.cylindrical.test_verify_rz_amr_initial_refine_cpu import (
    check_initial_snapshot, make_deck)

NRANKS = 4


def test_verify_rz_amr_initial_refine_mpi():
    """refine_initial on 4 ranks: the t = 0 IC is exact on the adapted mesh."""
    repo_root = testutils._repo_root()
    build_dir = testutils.pgen_build_dir("maglif_mpi")
    run_dir = os.path.join(build_dir, "src")
    original_dir = os.getcwd()
    base = "rzinit_mpi"
    try:
        os.chdir(repo_root)
        config = ["cmake", "-D", "Athena_ENABLE_MPI=ON", "-D", "PROBLEM=maglif",
                  "-B", build_dir]
        assert testutils.run_command(config), "CMake (MPI) configuration failed"
        os.chdir(run_dir)
        assert testutils.run_command(["make", "-j", f"{os.cpu_count()}"]), (
            "MPI build of the maglif pgen failed"
        )
        for f in glob.glob(os.path.join(run_dir, "bin", f"{base}.*")):
            os.remove(f)
        deck = make_deck(run_dir)
        assert testutils.run_command(
            ["mpirun", "-np", str(NRANKS), "./athena", "-i", deck,
             f"job/basename={base}", "time/nlim=0", "mesh_refinement/refine_initial=true"]
        ), "maglif (r,z) refine_initial MPI run failed"
        files = sorted(glob.glob(os.path.join(run_dir, "bin", f"{base}.*.bin")))
        assert files, "no snapshot written"
        check_initial_snapshot(files[0])
    finally:
        os.chdir(original_dir)
        for f in glob.glob(os.path.join(run_dir, "bin", f"{base}.*")) + \
                [os.path.join(run_dir, "rzinit.athinput")]:
            try:
                os.remove(f)
            except OSError:
                pass

"""
Turbulence driver on 4 MPI ranks, uniform mesh and SMR (#378, #381).

The MPI companion of test_unit_turb_driver_cpu (same pgen, built with MPI).  Legs on
4 ranks: the uniform 16^3 mesh (8 MeshBlocks), and a static-refinement mesh (one
octant refined: 15 MeshBlocks, fine/coarse faces between ranks), each with the energy
identity and the OU correlation.  The SMR legs need the volume-weighted means of the
driver (#381: the sums were per cell, so fine blocks counted 8x) and the flux
correction at fine/coarse faces (#381 item 1: the per-stage forcing task had been
inserted so that RKUpdate no longer waited for RecvFlux; the stage task is gone).

Oracle: Layer 1 -- analytic.  As in the CPU test: <E>(t) - <E>(0) = dedt t and <rho>
constant to the round-off bound (8 n_upd + N) u <|E|> (Higham 2002 eq. 4.4); the OU
residual within 5 sigma of 0 (Uhlenbeck & Ornstein 1930; Eswaran & Pope 1988).
"""

import os

import pytest

import test_suite.testutils as testutils

NAME = "turb_driver_test"


def _build():
    repo_root = testutils._repo_root()
    build_dir = testutils.unit_build_dir(NAME + "_mpi")
    config = ["cmake", "-D", "Athena_ENABLE_MPI=ON",
              "-D", f"PROBLEM=unit_tests/{NAME}", "-B", build_dir]
    os.chdir(repo_root)
    assert testutils.run_command(config), "CMake (MPI) configuration failed"
    rundir = os.path.join(build_dir, "src")
    os.chdir(rundir)
    assert testutils.run_command(["make", "-j", f"{os.cpu_count()}"]), "MPI build"
    return rundir, os.path.join(repo_root, "inputs", "unit_tests", NAME + ".athinput")


@pytest.mark.parametrize("mesh", ["none", "static"])
@pytest.mark.parametrize("check", ["energy", "ou"])
def test_mpi(mesh, check):
    original_dir = os.getcwd()
    try:
        _, deck = _build()
        assert testutils.run_command(
            ["mpirun", "-np", "4", "./athena", "-i", deck,
             f"mesh_refinement/refinement={mesh}", f"problem/check={check}"]
            + (["time/nlim=200"] if check == "ou" else [])), (
            f"{NAME} on 4 ranks (refinement={mesh}, check={check}) failed")
    finally:
        os.chdir(original_dir)

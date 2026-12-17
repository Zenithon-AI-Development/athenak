"""
Multi-rank (MPI) check of the thermonuclear burn history (#239).

Builds src/pgen/unit_tests/hed_burn_test.cpp with -D Athena_ENABLE_MPI=ON and runs the
isobaric radial-profile leg on FOUR MeshBlocks under ``mpirun -np 4`` (one block per
rank, each with a different temperature range).  The yield and the Eq.-24 burn-weighted
T_i, p, rho are nonlinear across ranks (MPI_Allreduce in HEDSources::AppendBurnHistory,
written on rank 0 only); they must match the same cell quadrature as on one rank.

Oracle: Layer 1 -- analytic.  Cell quadrature of the Eq.-24 weighting with an
independent Bosch-Hale transcription (test_unit_hed_burn_cpu.profile_oracle).

#347: the flow leg (test_unit_hed_burn_cpu.FLOW_ARGS: depleting fuel advected through 4
periodic MeshBlocks) on 2 ranks: species/rho keeps its seeded value to 1e-12 across the
rank boundaries too (pgen finalize check; oracle as in the serial leg).

Auto-collected by run_test_suite.py under --mpicpu (module name contains ``_mpicpu``).
"""

import os

import numpy as np

import test_suite.testutils as testutils
from test_suite.unit_tests import test_unit_hed_burn_cpu as burn

NAME = "hed_burn_test"
NRANKS = 4


def test_profile_weighting_mpi():
    repo_root = testutils._repo_root()
    build_dir = testutils.unit_build_dir(NAME + "_mpi")
    input_file = os.path.join(repo_root, "inputs", "unit_tests", NAME + ".athinput")
    hst = os.path.join(build_dir, "src", f"{NAME}.user.hst")
    kfac = burn.P_U * burn.ion_mass(0.5) / (burn.RHO_U * burn.KEV)
    original_dir = os.getcwd()
    try:
        os.chdir(repo_root)
        assert testutils.run_command(
            ["cmake", "-D", "Athena_ENABLE_MPI=ON", "-D", f"PROBLEM=unit_tests/{NAME}",
             "-B", build_dir]), "CMake (MPI) configuration failed"
        os.chdir(os.path.join(build_dir, "src"))
        assert testutils.run_command(["make", "-j", f"{os.cpu_count()}"]), "MPI build"
        if os.path.exists(hst):
            os.remove(hst)
        assert testutils.run_command(
            ["mpirun", "-np", str(NRANKS), "./athena", "-i", input_file]
            + burn.PROFILE_ARGS + [f"burn/ideal_t_kev={kfac!r}"]
        ), f"{NAME} failed under MPI (see test log)"
    finally:
        os.chdir(original_dir)
    with open(hst) as fh:
        lines = fh.readlines()
    names = [c.split("=")[1] for c in
             [ln for ln in lines if ln.startswith("#")][-1].strip("# \n").split()]
    data = np.loadtxt([ln for ln in lines if not ln.startswith("#")], ndmin=2)
    burn._profile_check({nm: data[:, k] for k, nm in enumerate(names)}, 16, 0.002)


def test_flow_depletion_mpi():
    """#347: the depleting-fuel advection leg on 2 ranks (2 MeshBlocks each)."""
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
            ["mpirun", "-np", "2", "./athena", "-i", input_file] + burn.FLOW_ARGS
        ), f"{NAME} flow leg failed under MPI (see test log)"
    finally:
        os.chdir(original_dir)

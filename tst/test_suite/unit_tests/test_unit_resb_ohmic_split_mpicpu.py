"""
resb local Ohmic heat split across MPI ranks (issue #280).

The MPI companion to test_unit_resb_ohmic_split_cpu: builds the same pgen
(src/pgen/unit_tests/resb_ohmic_split_test.cpp) with -D Athena_ENABLE_MPI=ON and runs the
stiff resistive-shell leg (4 radial MeshBlocks) on 1 and on 4 ranks.  Every block face
is then a cross-rank exchange of the stage-weighted mean field, the mid-step field and
the positivity-repair scratch.  The pgen reduces its sums and extrema over all ranks, so
on 4 ranks it checks the global closure sum V (dE_B + q) = 0 to round-off and q >= 0.
The 4-rank heat profile must equal the 1-rank profile to round-off (the split and the
repair use only exchanged neighbour values, so the result cannot depend on the rank
layout).

Oracle: Layer 1 -- analytic.  Poynting's theorem for a closed volume (Jackson,
Classical Electrodynamics, 3rd ed., sec. 6.7): field energy lost = Ohmic heat gained;
Ohmic heat eta J^2 >= 0 pointwise; rank-count independence of an exact identity.
Auto-collected by run_test_suite.py under --mpicpu (module name contains ``_mpicpu``).
"""

import os

import numpy as np

import test_suite.testutils as testutils

NAME = "resb_ohmic_split_test"
ARGS = ["problem/profile=bump", "problem/curl=true", "problem/eta_contrast=1000",
        "problem/eta0=2e-5", "problem/r_eta2=0.7", "problem/dt_super=0.5",
        "mesh/nx1=256",
        "meshblock/nx1=64", "problem/check_closure=true",
        "problem/require_positive=true"]


def _profile(rundir):
    rows = [np.atleast_2d(np.loadtxt(os.path.join(rundir, f)))
            for f in sorted(os.listdir(rundir)) if f.startswith("resb_ohmic_profile.")]
    d = np.vstack(rows)
    return d[np.argsort(d[:, 0])]


def test_ohmic_split_mpi():
    repo_root = testutils._repo_root()
    build_dir = testutils.unit_build_dir(NAME + "_mpi")
    input_file = os.path.abspath(
        os.path.join(repo_root, "inputs", "unit_tests", NAME + ".athinput"))
    original_dir = os.getcwd()
    try:
        os.chdir(repo_root)
        config = ["cmake", "-D", "Athena_ENABLE_MPI=ON",
                  "-D", f"PROBLEM=unit_tests/{NAME}", "-B", build_dir]
        assert testutils.run_command(config), "CMake (MPI) configuration failed"
        rundir = os.path.join(build_dir, "src")
        os.chdir(rundir)
        assert testutils.run_command(["make", "-j", f"{os.cpu_count()}"]), "MPI build"
        prof = {}
        for nranks in (1, 4):
            for f in os.listdir(rundir):
                if f.startswith("resb_ohmic_profile."):
                    os.remove(os.path.join(rundir, f))
            assert testutils.run_command(
                ["mpirun", "-np", str(nranks), "./athena", "-i", input_file] + ARGS
            ), f"{NAME} failed on {nranks} rank(s): closure or positivity broken"
            prof[nranks] = _profile(rundir)
        q1, q4 = prof[1][:, 1], prof[4][:, 1]
        assert q1.shape == q4.shape
        assert np.max(np.abs(q4 - q1)) <= 1e-12 * np.max(np.abs(q1)), (
            "the heat profile depends on the rank layout")
    finally:
        os.chdir(original_dir)

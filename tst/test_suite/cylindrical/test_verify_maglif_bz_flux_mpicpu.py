"""
Multi-RANK (MPI) companion of the #237 fuel-magnetization diagnostic test.

BR = Phi_z/(pi R) is NONLINEAR in the per-rank partial sums (R = sqrt(A/pi)), so the
maglif history must reduce the fuel area and flux GLOBALLY (MPI_Allreduce) and write the
result on rank 0 only; history.cpp's cross-rank SUM is then exact.  A rank-local
evaluation, or the value written on every rank, gives a wrong R_fuel/BR (e.g. x4 on 4
ranks).  This test runs inputs/maglif_bz_flux.athinput split into 4 radial MeshBlocks on
4 ranks (the fuel spans two ranks) and checks every history sample against an
independent post-processing of the snapshot profile, plus BR(0) = B_z0 R_0.  #286: the
same for the mass-coordinate columns R_fuel_m, BR_m (problem/br_mass).

Builds the maglif pgen with -D Athena_ENABLE_MPI=ON into tst/build_pgen/maglif_mpi.

Oracle: Layer 1 -- analytic.  Eq. 17 re-integrated from the output profile (rank-count
independent) and the uniform-field identity BR(0) = B_z0 R_0.
"""

import os
import sys

import numpy as np
import test_suite.testutils as testutils
from test_suite.cylindrical.test_verify_maglif_bz_flux_cpu import _profile_br_mass

sys.path.insert(0, os.path.join(testutils._repo_root(), "vis", "python"))
import athena_read  # noqa: E402
import bin_convert  # noqa: E402

NRANKS = 4
BASENAME = "maglif_bz_flux_mpi"
INPUT = os.path.join(testutils._repo_root(), "tst", "inputs", "maglif_bz_flux.athinput")
BZ0 = 35.0 / np.sqrt(4.0e-7 * np.pi * 0.1 * 1.0 * 1.0e6**2)   # 35 T in code units


def _profile_br(d):
    """Eq. 17 from an output profile: f-weighted area and axial flux per unit length."""
    rf = np.asarray(d["x1f"], dtype=float)
    da = np.pi * (rf[1:] ** 2 - rf[:-1] ** 2)
    f = np.clip(np.asarray(d["s_00"], dtype=float)[0, 0], 0.0, 1.0)
    bz = np.asarray(d["bcc3"], dtype=float)[0, 0]
    radius = np.sqrt(np.sum(f * da) / np.pi)
    return radius, np.sum(f * bz * da) / (np.pi * radius)


def test_maglif_br_history_mpi():
    """BR/R_fuel history on 4 ranks == profile re-integration (global reduction)."""
    repo_root = testutils._repo_root()
    build_dir = testutils.pgen_build_dir("maglif_mpi")
    run_dir = os.path.join(build_dir, "src")
    hst_file = os.path.join(run_dir, f"{BASENAME}.user.hst")
    bindir = os.path.join(run_dir, "bin")
    original_dir = os.getcwd()
    try:
        os.chdir(repo_root)
        config = ["cmake", "-D", "Athena_ENABLE_MPI=ON", "-D", "PROBLEM=maglif",
                  "-B", build_dir]
        assert testutils.run_command(config), "CMake (MPI) configuration failed"
        os.chdir(run_dir)
        assert testutils.run_command(["make", "-j", f"{os.cpu_count()}"]), (
            "MPI build of the maglif pgen failed"
        )
        if os.path.exists(hst_file):
            os.remove(hst_file)
        if os.path.isdir(bindir):
            for f in os.listdir(bindir):
                if f.startswith(BASENAME + "."):
                    os.remove(os.path.join(bindir, f))
        # 4 radial MeshBlocks of 64 zones, one per rank; only the BR block is enabled
        # here (the cons block under MPI: test_verify_maglif_hist_max_mpicpu.py, #357).
        ok = testutils.run_command([
            "mpirun", "-np", str(NRANKS), "./athena", "-i", INPUT,
            f"job/basename={BASENAME}", "meshblock/nx1=64", "problem/user_hist=false",
            "problem/br_mass=true",
        ])
        assert ok, "maglif BR MPI run failed"

        hst = athena_read.hst(hst_file)
        assert "BR" in hst and "R_fuel" in hst, "BR columns missing under MPI"
        assert abs(hst["BR"][0] / (BZ0 * hst["R_fuel"][0]) - 1.0) < 1e-9, (
            f"BR(0) != B_z0*R_0 on {NRANKS} ranks: BR={hst['BR'][0]:.6e}, "
            f"R={hst['R_fuel'][0]:.6e}"
        )
        snaps = sorted(os.path.join(bindir, f) for f in os.listdir(bindir)
                       if f.startswith(BASENAME + ".prim."))
        assert len(snaps) >= 5, f"too few snapshots: {len(snaps)}"
        nchk = 0
        for fp in snaps:
            d = bin_convert.read_binary_as_athdf(fp)
            t = float(d["Time"])
            idx = int(np.argmin(np.abs(hst["time"] - t)))
            if abs(hst["time"][idx] - t) > 1e-6 * max(1.0, t):
                continue
            r_p, br_p = _profile_br(d)
            assert abs(hst["R_fuel"][idx] / r_p - 1.0) < 1e-5, (
                f"t={t:.3f}: R_fuel {hst['R_fuel'][idx]:.6e} != profile {r_p:.6e} "
                f"on {NRANKS} ranks (rank-local or double-written reduction)"
            )
            assert abs(hst["BR"][idx] / br_p - 1.0) < 1e-5, (
                f"t={t:.3f}: BR {hst['BR'][idx]:.6e} != profile {br_p:.6e} on "
                f"{NRANKS} ranks"
            )
            # #286: the mass-coordinate columns (per-column profiles Allreduced across
            # the ranks that split the radius) match the same profile post-processing
            rm_p, brm_p = _profile_br_mass(d)
            assert abs(hst["R_fuel_m"][idx] / rm_p - 1.0) < 1e-5, (
                f"t={t:.3f}: R_fuel_m {hst['R_fuel_m'][idx]:.6e} != {rm_p:.6e} "
                f"on {NRANKS} ranks"
            )
            assert abs(hst["BR_m"][idx] / brm_p - 1.0) < 1e-5, (
                f"t={t:.3f}: BR_m {hst['BR_m'][idx]:.6e} != {brm_p:.6e} on {NRANKS} ranks"
            )
            nchk += 1
        assert nchk >= 5, f"only {nchk} snapshots matched history samples"
    finally:
        os.chdir(original_dir)

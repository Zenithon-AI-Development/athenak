"""
Faithful B1 on the native 2D (r,z) mesh vs the 3D phi-wedge oracle (ADR-0016, #246).

Until #246 the faithful MagLIF benchmarks ran on a thin 3D (r,phi,z) wedge (nx2 = 4,
periodic phi) because the mesh refused nx2 = 1, nx3 > 1.  The B1 initial condition is
axisymmetric (liner, drive and the single axial seed do not depend on phi), so the wedge
solution is phi-independent and must equal the native (r,z) solution: the same finite-
volume fluxes in r and z, the same r-weighted CT for (B_r, B_z) via E_phi, and B_phi
evolved by E_r / E_z, with every phi-difference identically zero.

This test runs inputs/maglif_b1_sinars.athinput (tabulated IONMIX 3T EOS, SI z2173 drive)
at the reduced CPU resolution of test_verify_maglif_b1_tabulated_cpu (72 x 16 in r,z) to
t = 90 ns twice -- as the nx2 = 4 wedge and as the native nx2 = 1 (r,z) mesh -- and
asserts:
  * the two runs take the identical time-step sequence (same cycle count, same final
    time; the CFL limit sits in the outer vacuum, where r*dphi > dr),
  * the wedge is phi-independent (every phi slice equals the first to round-off),
  * every primitive field of the (r,z) run (rho, v_r, v_phi, v_z, B_r, B_phi, B_z and the
    e_ele scalar) equals the wedge's to round-off (FIELD_RTOL, relative to each field's
    max), at every snapshot including the imploded state.

Oracle: Layer 2 -- self-consistency.  The 3D phi-wedge run of the same deck (the
established production geometry of the faithful benchmarks) is the reference; the
native (r,z) mode must reproduce it to round-off on an axisymmetric initial condition.
Heavy tier (~30 min on CI-class CPUs): the tabulated-EOS wedge dominates.
"""

# Modules
import glob
import os
import shutil
import sys

import numpy as np
import test_suite.testutils as testutils

sys.path.insert(0, os.path.join(testutils._repo_root(), "vis", "python"))
import bin_convert  # noqa: E402

FIELD_RTOL = 1.0e-9    # max |rz - wedge| / max|field| over all snapshots (see PR #246)
FIELDS = ("dens", "velx", "vely", "velz", "bcc1", "bcc2", "bcc3", "s_00")

input_file = os.path.join(
    testutils._repo_root(), "tst", "inputs", "maglif_b1_sinars.athinput"
)
table_file = os.path.join(
    testutils._repo_root(), "inputs", "ionmix", "al-imx-004.cn4"
)
trace_file = os.path.join(
    testutils._repo_root(), "tst", "inputs", "z2173_current.dat"
)
bin_dir = os.path.join(testutils.pgen_run_dir("maglif"), "bin")
build_dir = os.path.join(testutils._repo_root(), "tst", "build_pgen", "maglif")


def _build_dir_is_cuda():
    cache = os.path.join(build_dir, "CMakeCache.txt")
    if not os.path.isfile(cache):
        return False
    with open(cache, "r") as f:
        return "KOKKOS_ENABLE_CUDA:BOOL=ON" in f.read().upper()


def _run(basename, nx2):
    args = [
        f"mhd/eos_table={table_file}",
        f"problem/current_file={trace_file}",
        f"job/basename={basename}",
        "mesh/nx1=72", f"mesh/nx2={nx2}", "mesh/nx3=16",
        "meshblock/nx1=36", f"meshblock/nx2={nx2}", "meshblock/nx3=8",
        "time/tlim=90", "output1/dt=15.0", "output2/dt=1000",
    ]
    assert testutils.run_pgen("maglif", input_file, args=args), (
        f"B1 run failed (basename={basename}, nx2={nx2})"
    )
    files = sorted(glob.glob(os.path.join(bin_dir, f"{basename}.prim.*.bin")))
    assert len(files) >= 7, f"too few snapshots for {basename}: {len(files)}"
    return files


def test_verify_maglif_b1_rz_wedge():
    """Native (r,z) B1 equals the phi-wedge B1 to round-off."""
    if _build_dir_is_cuda():
        shutil.rmtree(build_dir, ignore_errors=True)
    try:
        wf = _run("b1_wedge", 4)
        rf = _run("b1_rz", 1)
        assert len(wf) == len(rf), f"snapshot count differs: {len(wf)} vs {len(rf)}"
        worst = 0.0
        for fw, fr in zip(wf, rf):
            dw = bin_convert.read_binary_as_athdf(fw)
            dr = bin_convert.read_binary_as_athdf(fr)
            assert dw["NumCycles"] == dr["NumCycles"], (
                f"time-step sequences differ: cycle {dw['NumCycles']} (wedge) vs "
                f"{dr['NumCycles']} (r,z)"
            )
            assert abs(dw["Time"] - dr["Time"]) <= 1.0e-12 * max(1.0, dw["Time"])
            for v in FIELDS:
                w = np.asarray(dw[v], dtype=float)          # (nz, 4, nr)
                r = np.asarray(dr[v], dtype=float)          # (nz, 1, nr)
                scale = max(np.abs(w).max(), 1.0e-300)
                spread = np.abs(w - w[:, :1, :]).max() / scale
                assert spread < FIELD_RTOL, (
                    f"wedge not phi-independent in {v} at t={dw['Time']:.3f}: {spread:g}"
                )
                diff = np.abs(r[:, 0, :] - w[:, 0, :]).max() / scale
                worst = max(worst, diff)
                assert diff < FIELD_RTOL, (
                    f"(r,z) differs from the phi-wedge in {v} at t={dw['Time']:.3f}: "
                    f"max rel diff {diff:g} >= {FIELD_RTOL:g}"
                )
        print(f"max relative (r,z) - wedge difference over all fields: {worst:.3e}")
    finally:
        for pat in ("b1_wedge.*", "b1_rz.*"):
            for f in glob.glob(os.path.join(bin_dir, pat)):
                os.remove(f)

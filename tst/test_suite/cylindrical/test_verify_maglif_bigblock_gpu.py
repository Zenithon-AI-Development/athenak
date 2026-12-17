"""
GPU long-row MeshBlocks (#297): 512- and 1024-zone MeshBlocks run on CUDA.

The MHD flux kernels hold reconstructed rows of the (nvars + 3) variables in Kokkos team
scratch, (nvars+3)*(nx1+2*ng)*2 Reals per team for the x1 sweep (3 rows for x2/x3).  On
CUDA level-0 scratch is the 48 KiB of on-chip shared memory per block, so with a passive
scalar a 512-zone row overflowed it and Kokkos aborted with "insufficient shared memory"
in the first cycle.  #297 (src/athena.hpp): a request that cannot fit level 0 even with a
one-warp team moves to level-1 (device-global) scratch; a request that fits level 0 only
with a smaller team gets its AUTO team size capped; the common case is untouched.

For this deck (maglif_bz_flux: nghost=2, PLM, nmhd=5 + 1 fuel scalar) the x1 request is
37,472 B per team at 256 zones (level 0, unchanged), 74,336 B at 512 and 148,064 B at
1024 (level 1).  The test runs the maglif pgen with CUDA for a short window:
  * 1-D: 512 zones in ONE MeshBlock vs TWO 256-zone MeshBlocks, and 1024 zones in ONE vs
    FOUR 256-zone MeshBlocks (one team per kernel);
  * 3-D (r, phi, z) wedge, 512 x 4 x 4, in ONE MeshBlock vs TWO 256 x 4 x 4 MeshBlocks:
    16 teams per x1 sweep and the x2/x3 sweeps (3-row requests) on level 1, so the
    per-team level-1 offsets are exercised.

Oracle: Layer 2 -- self-consistency.  Decomposition invariance: splitting a mesh into
MeshBlocks does not change the discrete equations (ghost cells are exact copies of the
neighbour's cells, the time step is the global minimum), so the single-block run
(level-1 scratch) and the 256-zone-block run (level-0 scratch, the path that already
worked) must give the same final primitive fields cell by cell, and the same history,
to round-off.
"""

import glob
import os
import shutil
import sys

import numpy as np
import test_suite.testutils as testutils

sys.path.insert(0, os.path.join(testutils._repo_root(), "vis", "python"))
import athena_read  # noqa: E402
import bin_convert  # noqa: E402

INPUT = os.path.join(testutils._repo_root(), "tst", "inputs", "maglif_bz_flux.athinput")
RUN_DIR = testutils.pgen_run_dir("maglif")
BUILD_DIR = testutils.pgen_build_dir("maglif")

GPU_ARCH = os.environ.get("ATHENAK_GPU_ARCH", "Kokkos_ARCH_AMPERE80")
NVCC_WRAPPER = os.environ.get(
    "ATHENAK_NVCC_WRAPPER",
    os.path.join(testutils._repo_root(), "kokkos", "bin", "nvcc_wrapper"),
)
GPU_FLAGS = [
    "-D", "Kokkos_ENABLE_CUDA=On",
    "-D", f"{GPU_ARCH}=On",
    "-D", f"CMAKE_CXX_COMPILER={NVCC_WRAPPER}",
]
TLIM = 0.15     # a quarter of the deck's implosion; history every 0.02
WEDGE = [
    "mesh/nx2=4", "mesh/x2min=0.0", "mesh/x2max=0.1", "meshblock/nx2=4",
    "mesh/nx3=4", "mesh/x3min=0.0", "mesh/x3max=0.2", "meshblock/nx3=4",
    "problem/perturbation=single_mode", "problem/pert_amp=0.002", "problem/pert_mode=1",
]
FIELDS = ("dens", "velx", "vely", "velz", "eint", "bcc1", "bcc2", "bcc3", "s_00")


def _build_dir_is_cuda():
    cache = os.path.join(BUILD_DIR, "CMakeCache.txt")
    if not os.path.isfile(cache):
        return False
    with open(cache, "r") as f:
        return "KOKKOS_ENABLE_CUDA:BOOL=ON" in f.read().upper()


def _run(basename, nx1, mbnx1, extra=()):
    hst = os.path.join(RUN_DIR, f"{basename}.user.hst")
    if os.path.exists(hst):
        os.remove(hst)
    bindir = os.path.join(RUN_DIR, "bin")
    for fp in glob.glob(os.path.join(bindir, f"{basename}.*")):
        os.remove(fp)
    args = [
        f"job/basename={basename}", f"mesh/nx1={nx1}", f"meshblock/nx1={mbnx1}",
        f"time/tlim={TLIM}", f"output1/dt={TLIM}",
    ] + list(extra)
    ok = testutils.run_pgen("maglif", INPUT, args=args, flags=GPU_FLAGS)
    assert ok, f"maglif {basename} ({nx1} zones, {mbnx1}-zone blocks) failed on the GPU"
    snaps = sorted(glob.glob(os.path.join(bindir, f"{basename}.prim.*.bin")))
    assert snaps, f"no snapshot from {basename}"
    return athena_read.hst(hst), bin_convert.read_binary_as_athdf(snaps[-1])


def _compare(one, ref, label):
    (h1, d1), (h2, d2) = one, ref
    assert abs(float(d1["Time"]) - float(d2["Time"])) < 1e-12
    assert abs(float(d1["Time"]) - TLIM) < 1e-9, "the run stopped early"
    for v in FIELDS:
        a, b = np.asarray(d1[v], dtype=float), np.asarray(d2[v], dtype=float)
        assert a.shape == b.shape and np.all(np.isfinite(a)), f"{label}: bad {v}"
        scale = max(np.max(np.abs(b)), 1e-300)
        rel = np.max(np.abs(a - b)) / scale
        print(f"### {label}: max |diff|/max|{v}| = {rel:.3e}")
        assert rel < 1.0e-12, f"{label}: {v} differs by {rel:.3e} (relative to max)"
    assert len(h1["time"]) == len(h2["time"]) and len(h1["time"]) >= 5
    for col in ("mass", "etot", "R_fuel", "BR"):
        a, b = np.asarray(h1[col]), np.asarray(h2[col])
        rel = np.max(np.abs(a - b) / np.maximum(np.abs(b), 1.0e-300))
        assert rel < 1.0e-12, f"{label}: history {col} differs by {rel:.3e}"
    # the run actually evolved: the drive put energy in and the gas moved (at t = 0.15
    # the liner has not reached the fuel yet, so R_fuel is still its initial value)
    assert np.ptp(h1["etot"]) > 1.0e-6 * abs(h1["etot"][0]), "etot did not change"
    assert np.max(np.abs(np.asarray(d1["velx"], dtype=float))) > 0.0, "no radial motion"


def test_verify_maglif_bigblock_gpu():
    """Single long-row MeshBlock == the same mesh in 256-zone MeshBlocks, on the GPU."""
    if not _build_dir_is_cuda():
        shutil.rmtree(BUILD_DIR, ignore_errors=True)
    _compare(_run("bigblock_1x512", 512, 512), _run("bigblock_2x256", 512, 256),
             "1x512 vs 2x256")
    _compare(_run("bigblock_1x1024", 1024, 1024), _run("bigblock_4x256", 1024, 256),
             "1x1024 vs 4x256")
    _compare(_run("bigblock_w1x512", 512, 512, WEDGE),
             _run("bigblock_w2x256", 512, 256, WEDGE), "3-D wedge 1x512 vs 2x256")

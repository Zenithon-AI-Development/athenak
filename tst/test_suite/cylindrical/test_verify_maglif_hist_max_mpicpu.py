"""
maglif cons history on 4 ranks: maxdens / maxdivb are global maxima, not sums (#357).

MagLIFConsHistory writes rank-local maxima of rho and |div B| into the maxdens and
maxdivb columns.  Before #357 history.cpp summed every column across ranks, so on N
ranks these two columns held the SUM of the per-rank maxima (e.g. liner density on two
ranks plus fuel and vacuum density on the others).  The columns are now marked MAX
(HistoryData::SetMax) and reduced with MPI_MAX.

Runs the #237 deck tst/inputs/maglif_bz_flux.athinput as the 3-D (r, phi, z) wedge with
B_z on and a seeded axial perturbation (the test_verify_maglif_bz_flux_cpu wedge leg),
split into 4 MeshBlocks (2 in r x 2 in z), once on 1 rank and once on 4 ranks with the
same MPI binary, and checks:
  1. maxdens(t=0) = d_liner = 1.85 g/cc (the deck's piecewise-uniform target; code
     density unit 1 g/cc) on 4 ranks;
  2. on 4 ranks, maxdens at every snapshot time equals the maximum of the density in the
     full-mesh snapshot written at that time (an independent post-processing of the
     output, which does not use the history reduction), to one float32 ulp (the .bin
     snapshot precision);
  3. the 4-rank maxdens and maxdivb columns equal the 1-rank ones row by row, exactly:
     the MeshBlocks are the same in both runs and each block's cells and face fields
     are updated by the same arithmetic (ghost exchange copies values, dt is a global
     minimum), so a rank-count-independent reduction must reproduce them bit for bit.
     This holds for the Serial-backend _mpicpu build (fixed-order neighbour sums, no
     global SUM feeding back into the driven-current deck); a threaded or GPU backend
     with atomics would need a round-off tolerance instead.
     The extensive mass column (a SUM) must agree to round-off of the summation order.
  4. max|div B| <= 1e-10 B_z0/dr (the bz_flux wedge gate: CT keeps the discrete
     divergence at round-off, Evans & Hawley 1988, ApJ 332, 659).

Oracle: Layer 1 -- analytic.  (1) the deck's initial density step; (2) the max of the
output snapshot (post-processing of the field, independent of history.cpp); (3) the
rank-count invariance of a maximum; (4) the CT div B = 0 identity.

Auto-collected by run_test_suite.py under --mpicpu (module name contains ``_mpicpu``).
"""

import math
import os
import sys

import numpy as np
import test_suite.testutils as testutils

sys.path.insert(0, os.path.join(testutils._repo_root(), "vis", "python"))
import athena_read  # noqa: E402
import bin_convert  # noqa: E402

NRANKS = 4
INPUT = os.path.join(testutils._repo_root(), "tst", "inputs", "maglif_bz_flux.athinput")
D_LINER = 1.85        # g/cc = code density (density_cgs = 1), deck <problem> d_liner
BZ_TESLA = 35.0
NX1 = 48
WEDGE = [
    f"mesh/nx1={NX1}", "meshblock/nx1=24",
    "mesh/nx2=4", "mesh/x2min=0.0", "mesh/x2max=0.1", "meshblock/nx2=4",
    "mesh/nx3=16", "mesh/x3min=0.0", "mesh/x3max=0.4", "meshblock/nx3=8",
    "problem/perturbation=single_mode", "problem/pert_amp=0.002",
    "problem/pert_mode=2",
    "time/tlim=0.3", "output1/dt=0.05", "output2/dt=0.05",
]


def _bz0_code():
    """B_code = B_T / sqrt(mu0_SI * P_unit[Pa]), P_unit = 0.1 rho_u v_u^2 (cgs->Pa)."""
    return BZ_TESLA / math.sqrt(4.0e-7 * math.pi * 0.1 * 1.0 * 1.0e6**2)


def _run(run_dir, nranks, basename):
    hst_file = os.path.join(run_dir, f"{basename}.user.hst")
    bindir = os.path.join(run_dir, "bin")
    if os.path.exists(hst_file):
        os.remove(hst_file)
    if os.path.isdir(bindir):
        for f in os.listdir(bindir):
            if f.startswith(basename + "."):
                os.remove(os.path.join(bindir, f))
    ok = testutils.run_command(
        ["mpirun", "-np", str(nranks), "./athena", "-i", INPUT,
         f"job/basename={basename}"] + WEDGE)
    assert ok, f"maglif wedge run on {nranks} rank(s) failed"
    snaps = []
    if os.path.isdir(bindir):
        snaps = sorted(os.path.join(bindir, f) for f in os.listdir(bindir)
                       if f.startswith(basename + ".prim."))
    return athena_read.hst(hst_file), snaps


def test_maglif_hist_max_mpi():
    repo_root = testutils._repo_root()
    build_dir = testutils.pgen_build_dir("maglif_mpi")
    run_dir = os.path.join(build_dir, "src")
    original_dir = os.getcwd()
    try:
        os.chdir(repo_root)
        assert testutils.run_command(
            ["cmake", "-D", "Athena_ENABLE_MPI=ON", "-D", "PROBLEM=maglif",
             "-B", build_dir]), "CMake (MPI) configuration failed"
        os.chdir(run_dir)
        assert testutils.run_command(["make", "-j", f"{os.cpu_count()}"]), (
            "MPI build of the maglif pgen failed")
        h1, _ = _run(run_dir, 1, "maglif_hmax_np1")
        h4, snaps = _run(run_dir, NRANKS, "maglif_hmax_np4")
    finally:
        os.chdir(original_dir)

    # (1) t = 0: the peak density is the liner's
    assert h4["maxdens"][0] == D_LINER, (
        f"maxdens(0) = {h4['maxdens'][0]!r} on {NRANKS} ranks, expected d_liner = "
        f"{D_LINER} (a cross-rank SUM of per-rank maxima gives more)")

    # (2) maxdens == max of the snapshot density at the same time
    assert len(snaps) >= 5, f"too few snapshots: {len(snaps)}"
    nchk = 0
    for fp in snaps:
        d = bin_convert.read_binary_as_athdf(fp)
        t = float(d["Time"])
        idx = int(np.argmin(np.abs(h4["time"] - t)))
        if abs(h4["time"][idx] - t) > 1e-9 * max(1.0, t):
            continue
        # .bin snapshots are float32: max commutes with the monotone float64->float32
        # rounding, so the two agree to one float32 ulp (2^-23 relative; the history's
        # %.15e text adds < 1e-15)
        dmax = float(np.max(np.asarray(d["dens"], dtype=np.float32)))
        assert abs(h4["maxdens"][idx] - dmax) <= 2.0**-23 * dmax, (
            f"t={t:.3f}: history maxdens {h4['maxdens'][idx]!r} != snapshot max "
            f"{dmax!r} on {NRANKS} ranks")
        nchk += 1
    assert nchk >= 5, f"only {nchk} snapshots matched history rows"

    # (3) rank-count invariance
    assert len(h1["time"]) == len(h4["time"]) and np.all(h1["time"] == h4["time"]), (
        "1-rank and 4-rank runs wrote different history times")
    for col in ("maxdens", "maxdivb"):
        assert np.array_equal(h1[col], h4[col]), (
            f"{col}: 4-rank column differs from 1-rank; max abs diff "
            f"{np.max(np.abs(h1[col] - h4[col])):.3e} (cross-rank reduction not a MAX)")
    assert np.allclose(h4["mass"], h1["mass"], rtol=1e-13, atol=0.0), (
        "mass (SUM column) differs between 1 and 4 ranks beyond round-off")
    assert np.all(h4["nmb"] == 4.0), f"nmb column {h4['nmb']} (expected 4 blocks)"

    # (4) CT keeps div B at round-off
    scale = _bz0_code() / (1.0 / NX1)
    assert np.max(h4["maxdivb"]) < 1e-10 * scale, (
        f"max|div B| = {np.max(h4['maxdivb']):.3e} > 1e-10 B_z0/dr")

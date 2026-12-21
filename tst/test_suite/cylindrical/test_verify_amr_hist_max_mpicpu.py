"""
AMR div(B) history columns are global maxima on N ranks, not sums of per-rank maxima.

The (r,phi) `divb-gface` column of cyl_field_loop (`<problem> hist_gface = true`, #363)
and the `max-divb`, `divb-gface` and `divb-gedge` columns of amr_field_loop (#363) hold
rank-local maxima.  history.cpp sums every column across ranks unless the column is
marked MAX (HistoryData::SetMax, #357), and these were not marked, so on N ranks they
held the SUM of the per-rank maxima: an over-count of the maximum by up to a factor N.

Each case runs the deck of its serial AMR test, with the same MPI binary, once on 1 rank
and once on 4 ranks, and checks, row by row over the rows where the two runs evolve the
same solution bit for bit (see below):
  1. the 4-rank div(B) maxima equal the 1-rank ones exactly.  The MeshBlocks, their
     refinement history and the arithmetic per block are the same in both runs (ghost
     exchange and the #363/#375 shared-face sync copy values; dt is a global minimum),
     so the field on every block is bit-identical and a rank-count independent
     reduction of a maximum must reproduce it exactly (a Kokkos/MPI MAX is exact in any
     order; what needs the Serial-backend _mpicpu build is the bit-identical solution).
  2. time, dt and nmb are equal and (amr_field_loop) the mass, a SUM, agrees to round-off
     of the summation order (rel 1e-14), so the two runs evolved the same mesh and
     solution;
  3. the face-ghost column is nonzero on some compared rows (round-off, ~1e-16), so the
     comparison is not between zeros.  Whether a SUM would differ needs nonzero values on
     two ranks, which the test cannot see from the reduced column: the red evidence is
     the run before the fix (every compared row of the Cartesian case and 48 of 48 rows
     of the (r,phi) divb-gface column differ, docs/verification.md).
Compared rows: the runs are bit-identical on 1 and 4 ranks over the whole run, so every
row is compared, and every history column except the SUM columns (mass: reduction-order
round-off, gated to 1e-14) must be bit-identical, written with 17 significant digits.
The (r,phi) case and a Cartesian case with outflow faces (#409) must de-refine at least
once in the run.  Before #409 the (r,phi) run
differed from the first de-refinement on (by 1e-3 relative in the cells next to the
corners where its outflow r faces meet a coarse/fine face, then everywhere): the
prolongation read a coarse ghost across the physical face that nothing wrote (after the
regrid it held whatever the reused memory held, which depends on the rank layout), and
the fine ghosts at those corners were copied before the prolongation wrote their source.
The periodic Cartesian deck never had the problem; with outflow faces it differed on
main from history row 36 (t = 0.072).

Oracle: Layer 2 -- self-consistency.  The rank-count invariance of a maximum (max over
the union of the ranks' cells = max over ranks of the per-rank maxima): the 4-rank
columns against the 1-rank run of the same binary, which has no cross-rank reduction.
The div(B) columns themselves are anchored by test_verify_amr_shared_face_cpu and
test_verify_rphi_amr_shared_face_cpu (FV identity div(B) = 0, Toth & Roe 2002).

Auto-collected by run_test_suite.py under --mpicpu (module name contains ``_mpicpu``).
"""

# Modules
import glob
import os

import numpy as np
import pytest
import test_suite.testutils as testutils
import test_suite.verification.amr_face_sync as sync
import test_suite.cylindrical.test_verify_rphi_amr_shared_face_cpu as rphi
import test_suite.verification.test_verify_amr_shared_face_cpu as cart
import athena_read

NRANKS = 4
MASS_RTOL = 1.0e-14

# (pgen, run args, max columns, the run must de-refine (#409)): the decks
# and arguments of the serial tests test_verify_rphi_amr_shared_face_cpu (two levels,
# shorter run, history about every step) and test_verify_amr_shared_face_cpu ("2d")
CASES = {
    "rphi": ("cyl_field_loop",
             ["output1/dt=0.002", "mesh_refinement/num_levels=2"] + rphi.ARGS
             + ["time/tlim=0.3"],
             ["max-divb", "divb-gface"], True),
    "cart2d": ("amr_field_loop", cart.CASES["2d"]["args"],
               ["max-divb", "divb-gface", "divb-gedge"], False),
    # #409: the Cartesian deck with outflow faces, history about every step (main
    # differs on 1 and 4 ranks from row 36; the periodic deck never had the problem)
    "cart2d_outflow": ("amr_field_loop", cart.CASES["2d"]["args"]
                       + ["mesh/ix1_bc=outflow", "mesh/ox1_bc=outflow",
                          "mesh/ix2_bc=outflow", "mesh/ox2_bc=outflow",
                          "output1/dt=0.002"],
                       ["max-divb", "divb-gface", "divb-gedge"], True),
}
# SUM columns: their last bits depend on the MPI reduction order (gated to MASS_RTOL)
SUM_COLS = ("mass",)


def _deck_and_args(name, run_dir, base):
    pgen, args = CASES[name][0], CASES[name][1]
    if pgen == "cyl_field_loop":
        deck = rphi.make_deck(run_dir, base)
        # #409: full precision, so that the comparison below is bit for bit (the deck's
        # default history format has 6 significant digits)
        with open(deck) as f:
            text = f.read()
        text = text.replace("user_hist_only = true",
                            "user_hist_only = true\ndata_format = %.17e", 1)
        with open(deck, "w") as f:
            f.write(text)
        return deck, list(args)
    return cart.INPUT, list(args)


def _run(name, nranks):
    pgen = CASES[name][0]
    base = f"hmax_{name}_np{nranks}"
    run_dir = os.path.join(testutils.pgen_build_dir(f"{pgen}_mpi"), "src")
    os.makedirs(run_dir, exist_ok=True)
    for f in glob.glob(os.path.join(run_dir, f"{base}.*")):
        os.remove(f)
    deck, args = _deck_and_args(name, run_dir, base)
    sync.build_and_run(pgen, deck, [f"job/basename={base}"] + args, nranks=nranks)
    return athena_read.hst(os.path.join(run_dir, f"{base}.user.hst"))


@pytest.mark.parametrize("name", sorted(CASES))
def test_amr_hist_max_mpi(name):
    cols, must_derefine = CASES[name][2], CASES[name][3]
    h1 = _run(name, 1)
    h4 = _run(name, NRANKS)
    n = len(h1["time"])
    assert n > 10 and len(h4["time"]) == n, (
        f"history lengths {n} (1 rank) and {len(h4['time'])} ({NRANKS} ranks)")
    nmb = np.asarray(h1["nmb"], dtype=float)
    drops = np.flatnonzero(np.diff(nmb) < 0)
    if must_derefine:
        assert len(drops) > 0, f"the {name} run never de-refined"
        assert n - 1 - int(drops[0]) >= 20, "too few rows after the first de-refinement"
    assert n >= 20, f"only {n} rows to compare"
    assert nmb[:n].max() > nmb[0], "the mesh did not refine in the compared rows"
    print(f"{name}: comparing all {n} rows (t <= {h1['time'][n-1]:.4f}), "
          f"{len(drops)} de-refinements")
    # (0) #409: the whole history is bit-identical on 1 and 4 ranks
    for c in h1:
        if c in SUM_COLS:
            continue
        a1 = np.asarray(h1[c], dtype=float)
        a4 = np.asarray(h4[c], dtype=float)
        bad = np.flatnonzero(a4 != a1)
        assert len(bad) == 0, (
            f"history column {c} differs between 1 and {NRANKS} ranks on {len(bad)} "
            f"rows, first at t={h1['time'][bad[0]]:.4f} (#409)")
    # (2) same mesh, same solution
    for c in ["time", "dt", "nmb"]:
        np.testing.assert_array_equal(h4[c][:n], h1[c][:n], err_msg=c)
    if "mass" in h1:   # amr_field_loop only; (r,phi) cyl_field_loop has no mass column
        m1 = np.asarray(h1["mass"][:n], dtype=float)
        m4 = np.asarray(h4["mass"][:n], dtype=float)
        rel = float(np.max(np.abs(m4 - m1)/np.abs(m1)))
        assert rel < MASS_RTOL, (
            f"mass differs between 1 and {NRANKS} ranks: rel {rel:.3e}")
    # (3) not a comparison of zeros: nonzero face-ghost values on the compared rows
    g1 = np.asarray(h1["divb-gface"][:n], dtype=float)
    seen = int(np.count_nonzero(g1 > 0.0))
    assert seen > n//2, f"face-ghost div(B) nonzero on only {seen} of {n} rows"
    # (1) maxima are rank-count independent
    for c in cols:
        a1 = np.asarray(h1[c][:n], dtype=float)
        a4 = np.asarray(h4[c][:n], dtype=float)
        bad = np.flatnonzero(a4 != a1)
        print(f"{name} {c}: max {a1.max():.3e} (1 rank), {a4.max():.3e} ({NRANKS} ranks),"
              f" {len(bad)} of {n} rows differ")
        assert len(bad) == 0, (
            f"{c} on {NRANKS} ranks differs from 1 rank on {len(bad)} rows, first at "
            f"t={h1['time'][bad[0]]:.4f}: {a4[bad[0]]:.6e} vs {a1[bad[0]]:.6e} "
            "(a cross-rank SUM of per-rank maxima over-counts)")

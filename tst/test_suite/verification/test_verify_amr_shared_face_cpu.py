"""
Cartesian 2D and 3D AMR: one copy of each shared face after a regrid (#363).

inputs/amr_field_loop.athinput (pgen amr_field_loop): a weak field loop with a density
blob, advected diagonally through a periodic box, with a density-slope refinement
criterion.  The blocks ahead of the blob refine and the blocks behind it de-refine, so
new fine blocks appear next to fine blocks of the same level that already exist (the
#363 case).  2D: 32^2 root cells in 4x4 MeshBlocks, t = 0.6.  3D: 32^3 in 4x4x4
MeshBlocks, v_z = 0.25 and an extra (y,z) loop so all three field components and the
x3 faces carry flux, t = 0.3.

Asserts, on every history row (dt = 0.01):
  * the mesh refines and de-refines (the MeshBlock count rises above the root count and
    later drops);
  * max|div(B)| < 1e-10 over the active cells;
  * max|div(B)| < 1e-10 over the FACE ghost cells (out of the active range in one
    direction).  Next to a same-level face neighbour such a cell is the neighbour's
    copy of the cell closed by this block's copy of the shared face, so its div(B) is
    the difference of the two copies over dx.  Before the #363 fix a block refined next
    to an existing same-level fine block kept its own prolonged copy: 3.6e-3 (2D) and
    5.5e-3 (3D) here; with the fix 3e-16 and 6e-16;
  * the end-of-run statistics show faces taken from same-level neighbours (the #363 case
    happened) and the largest flux-matching shift is below 1e-10*dx (the neighbour's fine
    faces carried the parent's coarse-face flux, see SyncSharedFacesOfNewBlocks);
  * relative mass drift < 1e-12 (periodic box: the finite-volume update conserves mass
    to round-off).  This is a conservation gate, not the #363 separator: the #363 drift
    here is only 1.2e-12 in 2D, and in 3D the round-off floor of the mass sum over ~2.6e5
    cells is 7e-14 (the same run without AMR).  The face-ghost div(B) gate separates the
    cases (factor > 1e12) in both.
Two levels only: with three levels Cartesian AMR has an older active-cell div(B) defect
(#375) that these gates would catch; it is tracked there, not here.
Reported, not asserted: div(B) in edge/corner ghost cells (out of range in two or three
directions).  Overlapping edge/corner buffers write some of their faces
(src/bvals/buffs_fc.cpp, upstream AthenaK design), so they hold up to 5e-4 (2D) and 4e-3
(3D) with and without the fix; the active cells never read those values for div(B).

Oracle: Layer 1 -- analytic.  The FV identity div(B) = 0 of constrained transport
(Evans & Hawley 1988, ApJ 332, 659; Toth & Roe 2002, JCP 180, 736) in every active and
face-ghost cell, and exact mass conservation of the conservative update in a periodic
box.  Gates as test_verify_cyl_rz_amr_cpu (div(B) < 1e-10 for O(1e-3) fields, mass
< 1e-12).  No reference run.
"""

# Modules
import glob
import os

import numpy as np
import test_suite.testutils as testutils
import test_suite.verification.amr_face_sync as sync
import athena_read

PGEN = "amr_field_loop"
INPUT = os.path.join(testutils._repo_root(), "tst", "inputs", "amr_field_loop.athinput")
DIVB_TOL = 1.0e-10
MASS_TOL = 1.0e-12
CASES = {
    "2d": dict(args=[], nroot=16, tmin=0.55),
    "3d": dict(args=["mesh/nx3=32", "meshblock/nx3=8", "problem/vz=0.25",
                     "time/tlim=0.3"], nroot=64, tmin=0.25),
}


def check_history(hst_file, nroot, tmin):
    hst = athena_read.hst(hst_file)
    t = np.asarray(hst["time"], dtype=float)
    nmb = np.asarray(hst["nmb"], dtype=float)
    mass = np.asarray(hst["mass"], dtype=float)
    divb = np.asarray(hst["max-divb"], dtype=float)
    gface = np.asarray(hst["divb-gface"], dtype=float)
    gedge = np.asarray(hst["divb-gedge"], dtype=float)
    assert len(t) > 20 and t[-1] > tmin, f"run too short: {len(t)} rows, t={t[-1]}"
    first_up = int(np.argmax(nmb > nroot))
    assert nmb[first_up] > nroot, "the mesh never refined"
    drops = np.flatnonzero(np.diff(nmb[first_up:]) < 0)
    assert len(drops) > 0, f"the mesh never de-refined (MeshBlocks {nmb.tolist()})"
    drift = float(np.abs(mass / mass[0] - 1.0).max())
    print(f"MeshBlocks {nmb[0]:g} -> max {nmb.max():g}; mass drift {drift:.3e}; "
          f"div(B) active {divb.max():.3e}, face ghosts {gface.max():.3e}, "
          f"edge/corner ghosts {gedge.max():.3e} (reported only)")
    assert divb.max() < DIVB_TOL, f"active-cell div(B) {divb.max():.3e}"
    assert gface.max() < DIVB_TOL, (
        f"face-ghost div(B) {gface.max():.3e}: two copies of a shared face (#363)")
    assert drift < MASS_TOL, f"mass drift {drift:.3e}"


def run_case(name, nranks=0):
    case = CASES[name]
    base = f"amr_sf_{name}_{nranks}"
    run_dir = None
    try:
        run_dir, stdout = sync.build_and_run(
            PGEN, INPUT, [f"job/basename={base}"] + case["args"], nranks=nranks)
        check_history(os.path.join(run_dir, f"{base}.user.hst"), case["nroot"],
                      case["tmin"])
        # finest cell width 1/64: a shift d of a shared face gives |div(B)| ~ d/dx in the
        # ghost cell next to it, so d < DIVB_TOL*dx matches the div(B) gate
        sync.check_sync(stdout, mpi=nranks > 0, shift_tol=DIVB_TOL/64.0)
    finally:
        if run_dir is not None:
            for f in glob.glob(os.path.join(run_dir, f"{base}.*")):
                try:
                    os.remove(f)
                except OSError:
                    pass


def test_verify_amr_shared_face_2d():
    run_case("2d")


def test_verify_amr_shared_face_3d():
    run_case("3d")

"""
Cartesian 2D and 3D AMR: div(B) = 0 in active and all ghost cells across regrids
(#363, #374, #375, #393).

inputs/amr_field_loop.athinput (pgen amr_field_loop): a weak field loop with a density
blob, advected diagonally through a periodic box, with a density-slope refinement
criterion.  The blocks ahead of the blob refine and the blocks behind it de-refine, so
new fine blocks appear next to fine blocks of the same level that already exist (the
#363 case).  2D: 32^2 root cells in 4x4 MeshBlocks, t = 0.6.  3D: 32^3 in 4x4x4
MeshBlocks, v_z = 0.25 and an extra (y,z) loop so all three field components and the
x3 faces carry flux, t = 0.3.  Variants:
  * 2d_aspect / 3d_aspect (#374): non-cubic cells, dx2 = 2 dx1 (2D) and
    dx1 : dx2 : dx3 = 1 : 2 : 4 (3D).  Before #374 the Toth & Roe internal faces of a
    new fine cell had no aspect-ratio factors: active div(B) 2.2e-3 (2D), 3.2e-3 (3D).
  * 2d_l3 / 3d_l3 (#375): three levels.  A regrid can create a level-L block X (from a
    level-(L-1) parent) next to a level-(L+1) block F created in the same regrid (from a
    level-L block Q).  X's copy of the shared face was interpolated from the coarse
    parent, F's faces are Q's evolved faces: the copies disagree (face-ghost div(B)
    1.6e-3), and a later de-refinement joins them (active div(B) 1.6e-3 in 2D, 1.9e-3
    in 3D).  Now X takes the restriction of F's faces (SyncSharedFacesOfNewBlocks).
    3d_l3 stops at t = 0.08, after the first three-level regrids and a de-refinement.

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
    faces carried the parent's coarse-face flux, see SyncSharedFacesOfNewBlocks); with
    three levels also faces taken from finer new neighbours (the #375 case), with the
    same shift gate;
  * relative mass drift < 1e-12 (periodic box: the finite-volume update conserves mass
    to round-off).  This is a conservation gate, not the #363 separator: the #363 drift
    here is only 1.2e-12 in 2D, and in 3D the round-off floor of the mass sum over ~2.6e5
    cells is 7e-14 (the same run without AMR).  The face-ghost gate separates the cases
    (factor > 1e12) in both.
  * max|div(B)| < 1e-10 over the EDGE and CORNER ghost cells too (out of range in two
    or three directions; #393).  Where a ghost face lies between a region filled from a
    coarser neighbour and one filled from a same-level (or finer) neighbour, the
    coarse/fine ghost prolongation used to overwrite the copied fine face with an
    interpolation of the coarse face; the ghost cell on the copied side then held
    copied faces plus one interpolated face.  ProlongateFC now keeps such a face (the
    Athena++ rule, Stone et al. 2020, ApJS 249, 4) and the Toth & Roe internal faces
    close the prolonged cells against it.  Red before #393: 4.7e-4 (2d), 4.1e-3 (3d),
    2.6e-3 (2d_aspect), 4.8e-3 (3d_aspect), 1.0e-3 (2d_l3), 3.0e-3 (3d_l3); with the
    fix 2e-16 to 1.0e-15.  These ghosts feed the reconstruction at block edges and
    corners, so the solution there changes at truncation level.

Oracle: Layer 1 -- analytic.  The FV identity div(B) = 0 of constrained transport
(Evans & Hawley 1988, ApJ 332, 659; Toth & Roe 2002, JCP 180, 736) in every active and
ghost cell, and exact mass conservation of the conservative update in a periodic
box.  Gates as test_verify_cyl_rz_amr_cpu (div(B) < 1e-10 for O(1e-3) fields, mass
< 1e-12).  No reference run.  The operator itself is anchored by
test_unit_cart_prolong_divb_cpu (any aspect ratio).
"""

# Modules
import glob
import os

import numpy as np
import pytest
import test_suite.testutils as testutils
import test_suite.verification.amr_face_sync as sync
import athena_read

PGEN = "amr_field_loop"
INPUT = os.path.join(testutils._repo_root(), "tst", "inputs", "amr_field_loop.athinput")
DIVB_TOL = 1.0e-10
MASS_TOL = 1.0e-12
ARGS_3D = ["mesh/nx3=32", "meshblock/nx3=8", "problem/vz=0.25", "time/tlim=0.3"]
# nroot = root MeshBlocks; tmin = last history time the run must reach; dxf = finest
# cell width (the smallest of dx1, dx2, dx3) for the flux-matching shift gate; fine =
# the run must take faces from finer new neighbours (#375, three levels)
CASES = {
    "2d": dict(args=[], nroot=16, tmin=0.55, dxf=1.0/64, fine=False),
    "3d": dict(args=ARGS_3D, nroot=64, tmin=0.25, dxf=1.0/64, fine=False),
    "2d_aspect": dict(args=["mesh/nx2=16", "meshblock/nx2=4"], nroot=16, tmin=0.55,
                      dxf=1.0/64, fine=False),
    "3d_aspect": dict(args=["mesh/nx2=16", "meshblock/nx2=4", "mesh/nx3=8",
                            "meshblock/nx3=4", "problem/vz=0.25", "time/tlim=0.3"],
                      nroot=32, tmin=0.25, dxf=1.0/64, fine=False),
    "2d_l3": dict(args=["mesh_refinement/num_levels=3"], nroot=16, tmin=0.55,
                  dxf=1.0/128, fine=True),
    "3d_l3": dict(args=ARGS_3D[:-1] + ["mesh_refinement/num_levels=3", "time/tlim=0.08"],
                  nroot=64, tmin=0.075, dxf=1.0/128, fine=True),
}


def check_history(hst_file, nroot, tmin):
    hst = athena_read.hst(hst_file)
    t = np.asarray(hst["time"], dtype=float)
    nmb = np.asarray(hst["nmb"], dtype=float)
    mass = np.asarray(hst["mass"], dtype=float)
    divb = np.asarray(hst["max-divb"], dtype=float)
    gface = np.asarray(hst["divb-gface"], dtype=float)
    gedge = np.asarray(hst["divb-gedge"], dtype=float)
    assert len(t) > 5 and t[-1] > tmin, f"run too short: {len(t)} rows, t={t[-1]}"
    first_up = int(np.argmax(nmb > nroot))
    assert nmb[first_up] > nroot, "the mesh never refined"
    drops = np.flatnonzero(np.diff(nmb[first_up:]) < 0)
    assert len(drops) > 0, f"the mesh never de-refined (MeshBlocks {nmb.tolist()})"
    drift = float(np.abs(mass / mass[0] - 1.0).max())
    print(f"MeshBlocks {nmb[0]:g} -> max {nmb.max():g}; mass drift {drift:.3e}; "
          f"div(B) active {divb.max():.3e}, face ghosts {gface.max():.3e}, "
          f"edge/corner ghosts {gedge.max():.3e}")
    assert divb.max() < DIVB_TOL, f"active-cell div(B) {divb.max():.3e}"
    assert gface.max() < DIVB_TOL, (
        f"face-ghost div(B) {gface.max():.3e}: two copies of a shared face (#363)")
    assert gedge.max() < DIVB_TOL, (
        f"edge/corner-ghost div(B) {gedge.max():.3e}: a coarse/fine prolongation "
        "overwrote a face copied from a same-level neighbour (#393)")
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
        # a shift d of a shared face gives |div(B)| ~ d/dx in the ghost cell next to it,
        # so d < DIVB_TOL*dx (finest dx) matches the div(B) gate
        sync.check_sync(stdout, mpi=nranks > 0, shift_tol=DIVB_TOL*case["dxf"])
        if case["fine"]:
            sync.check_fine_sync(stdout, mpi=nranks > 0, shift_tol=DIVB_TOL*case["dxf"])
    finally:
        if run_dir is not None:
            for f in glob.glob(os.path.join(run_dir, f"{base}.*")):
                try:
                    os.remove(f)
                except OSError:
                    pass


@pytest.mark.parametrize("name", list(CASES))
def test_verify_amr_shared_face(name):
    run_case(name)

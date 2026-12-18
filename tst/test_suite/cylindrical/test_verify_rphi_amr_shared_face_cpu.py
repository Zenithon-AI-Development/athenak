"""
(r,phi) AMR with refine and de-refine: div-free ghost cells (#363, #373, #375).

inputs/cyl_field_loop_amr.athinput (the #38 (r,phi) field loop) with a density blob on
the loop (cyl_field_loop `blob_amp`), rigid rotation omega = 2 and a density-slope
criterion in place of the fixed `location` criterion, on 2x4 root MeshBlocks.  The
rotation carries the blob round in phi, so blocks ahead of it refine and blocks behind
it de-refine, and new fine blocks appear next to fine blocks of the same level that
already exist (the #363 case), here with the (r,phi) flux-form Balsara rebuild of the
internal faces (ProlongFCInternal, cylindrical branch).

Asserts, on every history row:
  * the mesh refines and de-refines;
  * max|div(B)| < 1e-10 over the active cells (the gate of the #38 test);
  * max|div(B)| < 1e-10 over the face ghost cells inside the domain (out of range in r
    or in phi, not both).  Next to a same-level neighbour such a cell is the
    neighbour's copy closed by this block's copy of the shared face, so its div(B) is
    the difference of the two copies over the cell width.  Red before the fixes: 1.4e-3
    on main; 4.1e-4 with only the #373 fix (the (r,phi) ghost cells next to a coarser
    neighbour used the Cartesian internal-face formula, O(B dr/r)); 1.3e-16 with both;
  * max|div(B)| < 1e-10 over the CORNER ghost cells inside the domain (out of range in
    both r and phi; #393).  Red before #393 with three levels: 5.2e-4 (a corner ghost
    next to a coarser face neighbour held faces copied from the same-level corner
    neighbour and one face interpolated from the coarser neighbour); with the fix
    3.6e-16.  The two-level run has no such corner (1.2e-16 before and after);
  * the end-of-run statistics show faces taken from same-level neighbours with a
    flux-matching shift below 1e-10 times the finest radial cell width.
Mass is not gated: the radial boundaries are outflow.
Run with two and with three levels.  With three levels a regrid can create a block next
to a finer block created in the same regrid; the new block now takes the restriction of
the finer block's faces (#375).  Red before #375: active and face-ghost div(B) 7.0e-5
(three levels); 4.7e-16 with the fix.  The three-level run also asserts faces were taken
from finer new neighbours, with the same shift gate.

Oracle: Layer 1 -- analytic.  The FV identity div(B) = 0 with cylindrical face areas
(Balsara 2001, JCP 174, 614; Toth & Roe 2002, JCP 180, 736) in every active and
ghost cell.  No reference run.
"""

# Modules
import glob
import os

import numpy as np
import pytest
import test_suite.testutils as testutils
import test_suite.verification.amr_face_sync as sync
import athena_read

INPUTS = os.path.join(testutils._repo_root(), "tst", "inputs")
SRC = "cyl_field_loop_amr.athinput"
DIVB_TOL = 1.0e-10
NROOT_MB = 8
CRIT = "\n<amr_criterion1>\nmethod = slope\nvariable = mhd_w_d\nvalue_max = 0.02\n"
ARGS = ["meshblock/nx2=16", "time/nlim=-1", "time/tlim=2.0", "problem/omega=2.0"]
# new <problem> keys (the command line can only override keys present in the deck)
EXTRA = ["blob_amp = 0.5     # density blob on the loop (#363)",
         "blob_w   = 0.15    # blob width",
         "hist_gface = true  # face-ghost div(B) history column (#363)"]
DR_FINE = 1.0/64.0   # (x1max - x1min)/(2*nx1) of the base deck (two levels)


def make_deck(rdir, base):
    """Base deck with the location criterion replaced by a density-slope one."""
    with open(os.path.join(INPUTS, SRC)) as f:
        lines = f.read().split("\n")
    out, blk = [], None
    for ln in lines:
        s = ln.split("#")[0].strip()
        if s.startswith("<") and s.endswith(">"):
            blk = "drop" if s[1:-1] == "amr_criterion1" else s[1:-1]
        if blk != "drop":
            out.append(ln)
        if s == "<problem>":
            out += EXTRA
    path = os.path.join(rdir, f"{base}.athinput")
    os.makedirs(rdir, exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(out) + CRIT)
    return path


def check_history(hst_file):
    hst = athena_read.hst(hst_file)
    t = np.asarray(hst["time"], dtype=float)
    nmb = np.asarray(hst["nmb"], dtype=float)
    divb = np.asarray(hst["max-divb"], dtype=float)
    gface = np.asarray(hst["divb-gface"], dtype=float)
    gedge = np.asarray(hst["divb-gedge"], dtype=float)
    assert len(t) > 50 and t[-1] > 1.9, f"run too short: {len(t)} rows, t={t[-1]}"
    first_up = int(np.argmax(nmb > NROOT_MB))
    assert nmb[first_up] > NROOT_MB, "the mesh never refined"
    drops = np.flatnonzero(np.diff(nmb[first_up:]) < 0)
    assert len(drops) > 0, f"the mesh never de-refined (MeshBlocks {nmb.tolist()})"
    print(f"MeshBlocks {nmb[0]:g} -> max {nmb.max():g}; div(B) active {divb.max():.3e}, "
          f"face ghosts {gface.max():.3e}, corner ghosts {gedge.max():.3e}")
    assert divb.max() < DIVB_TOL, f"active-cell div(B) {divb.max():.3e}"
    assert gface.max() < DIVB_TOL, (
        f"face-ghost div(B) {gface.max():.3e}: two copies of a shared face (#363)")
    assert gedge.max() < DIVB_TOL, (
        f"corner-ghost div(B) {gedge.max():.3e}: a coarse/fine prolongation overwrote "
        "a face copied from a same-level neighbour (#393)")


@pytest.mark.parametrize("nlev", [2, 3])
def test_verify_rphi_amr_shared_face(nlev):
    base = f"rphi_sf_l{nlev}"
    dr_fine = DR_FINE/2**(nlev - 2)
    run_dir = os.path.join(testutils.pgen_build_dir("cyl_field_loop"), "src")
    deck = make_deck(run_dir, base)
    try:
        _, stdout = sync.build_and_run("cyl_field_loop", deck,
                                       [f"job/basename={base}", "output1/dt=0.02",
                                        f"mesh_refinement/num_levels={nlev}"] + ARGS)
        check_history(os.path.join(run_dir, f"{base}.user.hst"))
        sync.check_sync(stdout, mpi=False, shift_tol=DIVB_TOL*dr_fine)
        if nlev > 2:
            sync.check_fine_sync(stdout, mpi=False, shift_tol=DIVB_TOL*dr_fine)
    finally:
        for f in glob.glob(os.path.join(run_dir, f"{base}.*")):
            try:
                os.remove(f)
            except OSError:
                pass

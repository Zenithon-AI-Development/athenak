"""
(r,z) AMR refine-then-DEREFINE, no mass in- or outflow (#346; #309 items 6-8; #363;
#375).

inputs/cyl_field_loop_rz_amr.athinput with a density blob on the field loop (the
cyl_field_loop pgen's blob_amp/blob_w) and a density-slope criterion in place of the
fixed `location` criterion: the blob and loop are advected axially at v_z = 1, so the
MeshBlocks around them refine, and the blocks they leave behind DE-refine.  The domain is
closed to mass flow (axis, reflecting outer wall, periodic z; the reflecting z of
#346 item 2 is not used because the divb-ghost column needs periodic z).  The drho/dr
slope, the radial flow and the rigid rotation of the base deck are kept, so the
r-weighted restriction of a de-refined block, the ghost prolongation and the flux / EMF
corrections all act on real slopes, and B_phi grows from the rotation.

Asserts, on every history row (dt = 0.01):
  * the mesh refines (MeshBlocks above the 4 root blocks) AND de-refines (the count
    drops at least once after its first rise), so both regrid directions ran;
  * max|div(B)| < 1e-10 over the active cells (the gate of test_verify_cyl_rz_amr_cpu);
  * the two stored copies of the azimuthal face field, b0.x2f(j = js) and
    b0.x2f(j = je+1), are bitwise equal (item 8): both are written by the same
    kernels (CT update, restriction, prolongation), so any difference is a bug;
  * total mass sum(rho V_cyl) conserved: relative drift < 1e-12 (the domain is closed);
  * max|div(B)| < 1e-10 over the GHOST cells inside the domain too, face, edge and
    corner ghosts (#363, #393);
  * the end-of-run statistics show faces taken from same-level neighbours (the #363 case
    happened) with a flux-matching shift below 1e-10*dx.

#363: a block refined next to an existing same-level fine block used to keep its own
min-mod copy of the shared face field (RefineFC), which same-level CT then kept; the
ghost cells saw the two copies (div(B) 2.9e-3) and the two blocks booked different HLLD
mass fluxes on that face (drift 1.4e-11).  MeshRefinement::SyncSharedFacesOfNewBlocks
now gives the new block the neighbour's copy; with it this deck gives ghost div(B)
4e-16 and mass drift 4.7e-15.  The gates are the round-off gates of
test_verify_cyl_rz_amr_cpu (div(B) < 1e-10 for O(1e-3) fields; mass < 1e-12, more than
100x the measured round-off and 14x below the #363 drift).  The MPI companion
(test_verify_rz_amr_derefine_mpicpu) runs the same deck on 4 ranks.

#375 (four levels, `nlev=4`): a regrid can create a level-L block X next to a level-(L+1)
block F created in the same regrid.  X's copy of the shared face was interpolated from
X's coarse parent, F's faces are the evolved faces of F's level-L parent: the copies
disagree, and a later de-refinement joins them.  On main this deck with four levels gives
active div(B) 1.2e-3 and mass drift 2.3e-14; with the fix (X takes the restriction of F's
faces) 1.7e-15 and 7.5e-15.  The four-level run also asserts faces were taken from finer
new neighbours, with the same shift gate.

#393 (four levels): a corner ghost cell whose corner neighbour is at the same level and
one of whose face neighbours is coarser held faces copied from the corner neighbour on
one side and a face interpolated from the coarser neighbour on the other (the c/f ghost
prolongation overwrote the copied face): ghost div(B) 1.1e-3.  ProlongateFC now keeps a
ghost face whose other side is filled at the same or a finer level (Athena++ rule, Stone
et al. 2020, ApJS 249, 4), and the all-ghost gate holds at four levels too (1.5e-15).

Oracle: Layer 1 -- analytic.  The FV identity div(B) = 0 with cylindrical face areas
(Toth & Roe 2002, JCP 180, 736) in every active and ghost cell; exact mass conservation of
the finite-volume update in a closed domain; identity of the two copies of one face.  No
reference run.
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
SRC = "cyl_field_loop_rz_amr.athinput"
DIVB_TOL = 1.0e-10   # test_verify_cyl_rz_amr_cpu.py gate (round-off of O(1e-3) fields)
MASS_TOL = 1.0e-12   # test_verify_cyl_rz_amr_cpu.py gate (closed domain, round-off)
NROOT_MB = 4

CRIT = ("\n<amr_criterion1>\nmethod = slope\nvariable = mhd_w_d\nvalue_max = 0.02\n")


def make_deck(rdir, base):
    """Base deck with the location criterion replaced by a density-slope one."""
    with open(os.path.join(INPUTS, SRC)) as f:
        lines = f.read().split("\n")
    out, blk = [], None
    for ln in lines:
        s = ln.split("#")[0].strip()
        if s.startswith("<") and s.endswith(">"):
            blk = s[1:-1]
            if blk == "amr_criterion1":
                blk = "drop"
        if blk == "drop":
            continue
        out.append(ln)
        if s == "<problem>":
            out += ["blob_amp = 0.5   # density blob on the loop (#346)",
                    "blob_w   = 0.1   # blob width",
                    "hist_gface = true  # face-ghost div(B) column (#375)"]
    path = os.path.join(rdir, f"{base}.athinput")
    os.makedirs(rdir, exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(out) + CRIT)
    return path


ARGS = ["time/tlim=0.6"]


def _deck_value(path, key):
    """Float value of `key` in the deck's <problem> block."""
    blk = None
    with open(path) as f:
        for ln in f:
            t = ln.split("#")[0].strip()
            if t.startswith("<"):
                blk = t
            elif blk == "<problem>" and "=" in t and t.split("=")[0].strip() == key:
                return float(t.split("=")[1])
    raise AssertionError(f"{key} not in <problem> of {path}")


def check_history(hst_file, deck, nlev=2):
    hst = athena_read.hst(hst_file)
    t = np.asarray(hst["time"], dtype=float)
    nmb = np.asarray(hst["nmb"], dtype=float)
    mass = np.asarray(hst["mass"], dtype=float)
    divb = np.asarray(hst["max-divb"], dtype=float)
    divg = np.asarray(hst["divb-ghost"], dtype=float)
    gface = np.asarray(hst["divb-gface"], dtype=float)
    bcopy = np.asarray(hst["bphi-copy"], dtype=float)
    assert len(t) > 50 and t[-1] > 0.55, f"run too short: {len(t)} rows, t={t[-1]}"
    first_up = int(np.argmax(nmb > NROOT_MB))
    assert nmb[first_up] > NROOT_MB, "the mesh never refined"
    drops = np.flatnonzero(np.diff(nmb[first_up:]) < 0)
    print(f"MeshBlocks: {nmb[0]:g} -> max {nmb.max():g}, final {nmb[-1]:g}; "
          f"{len(drops)} de-refinement rows")
    assert len(drops) > 0, f"the mesh never de-refined (MeshBlocks {nmb.tolist()})"
    drift = float(np.abs(mass / mass[0] - 1.0).max())
    print(f"mass drift {drift:.3e}; max div(B) active {divb.max():.3e}, ghost "
          f"{divg.max():.3e} (face ghosts {gface.max():.3e}); B_phi copy difference "
          f"{bcopy.max():.3e}")
    assert drift < MASS_TOL, f"mass drift {drift:.3e} (#363: same-level face copies)"
    assert gface.max() < DIVB_TOL, f"face-ghost div(B) {gface.max():.3e} (#363, #375)"
    assert divg.max() < DIVB_TOL, f"ghost-cell div(B) {divg.max():.3e} (#363, #393)"
    assert divb.max() < DIVB_TOL, f"active-cell div(B) {divb.max():.3e}"
    # the copy check is vacuous unless B_phi is present: the base deck's rigid rotation
    # (omega != 0) winds B_phi up from the poloidal loop
    assert _deck_value(deck, "omega") != 0.0, "deck has no rotation"
    assert bcopy.max() == 0.0, (
        f"b0.x2f(js) and b0.x2f(je+1) differ by {bcopy.max():.3e} after the regrids"
    )


def run_derefine(nranks=0, nlev=2):
    base = f"rz_deref_{nranks}_l{nlev}"
    run_dir = testutils.pgen_build_dir(
        "cyl_field_loop_mpi" if nranks > 0 else "cyl_field_loop")
    run_dir = os.path.join(run_dir, "src")
    os.makedirs(run_dir, exist_ok=True)
    deck = make_deck(run_dir, base)
    try:
        _, stdout = sync.build_and_run(
            "cyl_field_loop", deck,
            [f"job/basename={base}", f"mesh_refinement/num_levels={nlev}"] + ARGS,
            nranks=nranks)
        check_history(os.path.join(run_dir, f"{base}.user.hst"), deck, nlev)
        # finest cell 1/64 in r and z with two levels (halved per extra level): a shift d
        # of a shared face gives |div(B)| ~ d/dx in the ghost cell next to it, so
        # d < DIVB_TOL*dx matches the div(B) gate
        dxf = 1.0/(64.0*2**(nlev - 2))
        sync.check_sync(stdout, mpi=nranks > 0, shift_tol=DIVB_TOL*dxf)
        if nlev > 2:
            sync.check_fine_sync(stdout, mpi=nranks > 0, shift_tol=DIVB_TOL*dxf)
    finally:
        for f in glob.glob(os.path.join(run_dir, f"{base}.*")):
            try:
                os.remove(f)
            except OSError:
                pass


@pytest.mark.parametrize("nlev", [2, 4])
def test_verify_rz_amr_derefine(nlev):
    run_derefine(nlev=nlev)

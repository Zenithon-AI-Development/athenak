"""
(r,z) AMR refine-then-DEREFINE, no mass in- or outflow (#346; #309 items 6-8; #363).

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
    kernels (CT update, restriction, prolongation), so any difference is a bug.

Reported, not asserted (item 6 and 7 findings, issue #363): total mass sum(rho V_cyl)
and max|div(B)| over the ghost cells inside the domain.  Both are exact in this closed
domain in principle, but a block refined next to an existing same-level fine block
gets its own min-mod copy of the shared face field (RefineFC), which same-level CT then
keeps; the ghost cells see the two copies (div(B) ~3e-3) and the two blocks book
different HLLD mass fluxes on that face (drift ~1e-11).  The same happens in Cartesian
2-D and in upstream AthenaK.  #363 adds both gates (1e-12, 1e-10) with its fix.  Until
then the two values carry provisional regression ceilings only (mass 1e-10, ghost div(B)
1e-2: about 7x and 3x the measured 1.4e-11 and 2.9e-3), which catch a new, larger
defect but are not oracles.

Oracle: Layer 1 -- analytic.  The FV identity div(B) = 0 with cylindrical face areas
(Toth & Roe 2002, JCP 180, 736) in every active cell; identity of the two copies of one
face.  No reference run.
"""

# Modules
import glob
import os

import numpy as np
import test_suite.testutils as testutils
import athena_read

INPUTS = os.path.join(testutils._repo_root(), "tst", "inputs")
SRC = "cyl_field_loop_rz_amr.athinput"
run_dir = testutils.pgen_run_dir("cyl_field_loop")

DIVB_TOL = 1.0e-10   # test_verify_cyl_rz_amr_cpu.py gate (round-off of O(1e-3) fields)
# provisional regression ceilings, not oracles (see the docstring; #363 replaces them)
MASS_CEIL_363 = 1.0e-10
GHOST_CEIL_363 = 1.0e-2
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
                    "blob_w   = 0.1   # blob width"]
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


def check_history(hst_file, deck):
    hst = athena_read.hst(hst_file)
    t = np.asarray(hst["time"], dtype=float)
    nmb = np.asarray(hst["nmb"], dtype=float)
    mass = np.asarray(hst["mass"], dtype=float)
    divb = np.asarray(hst["max-divb"], dtype=float)
    divg = np.asarray(hst["divb-ghost"], dtype=float)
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
          f"{divg.max():.3e}; B_phi copy difference {bcopy.max():.3e}")
    print("  (mass drift and ghost div(B): provisional ceilings only, see #363)")
    assert drift < MASS_CEIL_363, f"mass drift {drift:.3e} above the #363 ceiling"
    assert divg.max() < GHOST_CEIL_363, f"ghost div(B) {divg.max():.3e} above ceiling"
    assert divb.max() < DIVB_TOL, f"active-cell div(B) {divb.max():.3e}"
    # the copy check is vacuous unless B_phi is present: the base deck's rigid rotation
    # (omega != 0) winds B_phi up from the poloidal loop
    assert _deck_value(deck, "omega") != 0.0, "deck has no rotation"
    assert bcopy.max() == 0.0, (
        f"b0.x2f(js) and b0.x2f(je+1) differ by {bcopy.max():.3e} after the regrids"
    )


def test_verify_rz_amr_derefine():
    base = "rz_deref"
    hst_file = os.path.join(run_dir, f"{base}.user.hst")
    deck = make_deck(run_dir, base)
    try:
        if os.path.exists(hst_file):
            os.remove(hst_file)
        ok = testutils.run_pgen("cyl_field_loop", deck,
                                args=[f"job/basename={base}"] + ARGS)
        assert ok, "(r,z) refine/de-refine run failed"
        check_history(hst_file, deck)
    finally:
        for f in glob.glob(os.path.join(run_dir, f"{base}.*")):
            try:
                os.remove(f)
            except OSError:
                pass

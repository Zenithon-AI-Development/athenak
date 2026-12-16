"""
Premagnetized MagLIF-like liner: native (r,z) mesh vs the 3D phi-wedge (ADR-0016, #246).

inputs/maglif_rz_liner.athinput (ideal EOS, constant drive current, B_z
premagnetization, single-mode axial seed) runs twice: on the native (r, phi=1, z) mesh
and on a 3D (r,phi,z) wedge with nx2 = 4 over the full circle.  The initial condition is
axisymmetric, so the wedge solution is phi-independent and must equal the (r,z) one.
Unlike the B1 comparison (B_z = 0), every field component evolves here: B_phi through
E_r = v_z B_phi - v_phi B_z and E_z, and B_r, B_z through E_phi.  The 2 x 2 MeshBlock
layout puts r- and z-faces between blocks, so the shared-face EMF averaging of the (r,z)
mode is exercised (a doubled E_r on the z-faces between blocks fails this test).  Both
runs take the same fixed step (<time> dt_max below every CFL limit), so the comparison
is step by step.

Asserts, at every snapshot: the wedge is phi-independent, and every primitive field of
the (r,z) run equals the wedge's to FIELD_RTOL (relative to the largest component of the
same vector, or to the scalar's maximum); div(B) stays at round-off in both runs.

Oracle: Layer 2 -- self-consistency.  The 3D phi-wedge (the established production
geometry of the MagLIF decks) is the reference for the native (r,z) mode on an
axisymmetric initial condition.
"""

# Modules
import glob
import os
import sys

import numpy as np
import test_suite.testutils as testutils
import athena_read

sys.path.insert(0, os.path.join(testutils._repo_root(), "vis", "python"))
import bin_convert  # noqa: E402

FIELD_RTOL = 1.0e-10
DIVB_TOL = 1.0e-10
FIELDS = ("dens", "velx", "vely", "velz", "eint", "bcc1", "bcc2", "bcc3")

INPUT = os.path.join(testutils._repo_root(), "tst", "inputs", "maglif_rz_liner.athinput")
RUN_DIR = testutils.pgen_run_dir("maglif")
BIN_DIR = os.path.join(RUN_DIR, "bin")


def _run(basename, nx2):
    hst = os.path.join(RUN_DIR, f"{basename}.user.hst")
    if os.path.exists(hst):
        os.remove(hst)
    args = [f"job/basename={basename}", f"mesh/nx2={nx2}", f"meshblock/nx2={nx2}"]
    assert testutils.run_pgen("maglif", INPUT, args=args), f"run failed: {basename}"
    files = sorted(glob.glob(os.path.join(BIN_DIR, f"{basename}.prim.*.bin")))
    assert len(files) >= 5, f"too few snapshots for {basename}: {len(files)}"
    return files, athena_read.hst(hst)


def test_verify_maglif_rz_wedge():
    """Native (r,z) premagnetized liner equals the phi-wedge to round-off."""
    try:
        rf, rh = _run("maglif_rz_liner_rz", 1)
        wf, wh = _run("maglif_rz_liner_wedge", 4)
        assert len(rf) == len(wf)
        for name, h in (("(r,z)", rh), ("wedge", wh)):
            worst = float(np.max(h["maxdivb"]))
            assert worst < DIVB_TOL, f"max|div(B)| {worst:g} in the {name} run"
        r_end = rh["massr"][-1] / rh["mass"][-1]
        assert r_end < 0.9 * rh["massr"][0] / rh["mass"][0], "liner did not implode"
        worst = 0.0
        for fr, fw in zip(rf, wf):
            dr = bin_convert.read_binary_as_athdf(fr)
            dw = bin_convert.read_binary_as_athdf(fw)
            assert dr["NumCycles"] == dw["NumCycles"], "step sequences differ"
            # vector components are scaled by the largest component of their vector (a
            # component that is itself ~0, e.g. v_phi, would otherwise amplify round-off)
            vscale = max(float(np.abs(np.asarray(dw[c])).max()) for c in FIELDS[1:4])
            bscale = max(float(np.abs(np.asarray(dw[c])).max()) for c in FIELDS[5:8])
            for v in FIELDS:
                r = np.asarray(dr[v], dtype=float)       # (nz, 1, nr)
                w = np.asarray(dw[v], dtype=float)       # (nz, 4, nr)
                scale = max(float(np.abs(w).max()), 1.0e-300)
                if v.startswith("vel"):
                    scale = max(vscale, 1.0e-300)
                elif v.startswith("bcc"):
                    scale = max(bscale, 1.0e-300)
                spread = np.abs(w - w[:, :1, :]).max() / scale
                assert spread < FIELD_RTOL, (
                    f"wedge not phi-independent in {v} at t={dw['Time']:.3f}: {spread:g}"
                )
                diff = np.abs(r[:, 0, :] - w[:, 0, :]).max() / scale
                worst = max(worst, diff)
                assert diff < FIELD_RTOL, (
                    f"(r,z) differs from the phi-wedge in {v} at t={dw['Time']:.3f}: "
                    f"{diff:g} >= {FIELD_RTOL:g}"
                )
        print(f"max relative (r,z) - wedge difference: {worst:.3e}")
    finally:
        for b in ("maglif_rz_liner_rz", "maglif_rz_liner_wedge"):
            for f in glob.glob(os.path.join(BIN_DIR, f"{b}.*")):
                os.remove(f)
            try:
                os.remove(os.path.join(RUN_DIR, f"{b}.user.hst"))
            except OSError:
                pass

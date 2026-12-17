"""
MagLIF-like liner implosion on a statically refined native (r,z) mesh (ADR-0016, #247).

inputs/maglif_rz_smr.athinput runs the idealized driven liner (constant current, ideal
EOS, B_z premagnetization) with an axial single-mode seed on the native (r, phi=1, z)
mesh; a static refined region covers the liner annulus, so the imploding liner and the
driven B_phi cross fine/coarse (r,z) boundaries the whole run.  The same deck with
refinement off at twice the root resolution is the matched UNIFORM fine-grid reference.

A third run, inputs/maglif_rz_amr.athinput (adaptive, min_max density criterion, stronger
drive so the liner reaches the axis), refines the liner blocks and later DEREFINES them,
exercising the (r,z) restriction of a block family back into its parent.

Asserts:
  * the adaptive run refined and derefined (MeshBlock count rises above the root grid
    and later falls again) with max|div(B)| at round-off on every row,
  * the refined run really is multilevel (more MeshBlocks than the root grid, fewer
    cells than the uniform fine grid),
  * max|div(B)| stays at round-off on every history row of BOTH runs (the (r,z)
    divergence-preserving prolongation + EMF correction keep the composite mesh clean),
  * the implosion trajectory (mass-weighted radius <r>(t)) and the peak compression of
    the SMR run match the uniform fine run (measured: 1.3e-4 and 0.4%).

Oracle: Layer 1 -- analytic.  div(B) = 0 under the cylindrical FV operator (< 1e-10 for
a field of order 10) is the binding check; the dynamical match is
self-consistency against the matched uniform fine (r,z) grid (RADIUS_RTOL, MAXDENS_RTOL),
resting on the wedge-oracle test test_verify_maglif_rz_wedge_cpu for the uniform
(r,z) geometry.
"""

# Modules
import os

import numpy as np
import test_suite.testutils as testutils
import athena_read

INPUT = os.path.join(testutils._repo_root(), "tst", "inputs", "maglif_rz_smr.athinput")
INPUT_AMR = os.path.join(
    testutils._repo_root(), "tst", "inputs", "maglif_rz_amr.athinput"
)
RUN_DIR = testutils.pgen_run_dir("maglif")
NROOT_MB = 32          # 8 radial x 4 axial root MeshBlocks
DIVB_TOL = 1.0e-10
RADIUS_RTOL = 2.0e-3   # measured 1.3e-4
MAXDENS_RTOL = 0.02    # measured 4.2e-3


def _hst(basename):
    return os.path.join(RUN_DIR, f"{basename}.user.hst")


def _run(basename, args, deck=INPUT):
    if os.path.exists(_hst(basename)):
        os.remove(_hst(basename))
    ok = testutils.run_pgen("maglif", deck, args=[f"job/basename={basename}"] + args)
    assert ok, f"maglif (r,z) run failed: {basename}"
    hst = athena_read.hst(_hst(basename))
    return {k: np.asarray(v, dtype=float) for k, v in hst.items()}


def test_verify_maglif_rz_smr():
    """(r,z) SMR liner implosion: div(B) clean and matches the uniform fine grid."""
    try:
        smr = _run("maglif_rz_smr", [])
        uni = _run("maglif_rz_uni", ["mesh/nx1=128", "mesh/nx3=64",
                                     "mesh_refinement/refinement=none"])
        assert smr["time"].shape == uni["time"].shape and len(smr["time"]) > 15
        assert np.allclose(smr["time"], uni["time"], atol=2.0e-3)

        assert smr["nmb"].min() > NROOT_MB, "SMR run has no refined MeshBlocks"
        assert smr["ncells"].max() < uni["ncells"][0], "SMR not cheaper than uniform"

        for name, h in (("SMR", smr), ("uniform", uni)):
            worst = float(h["maxdivb"].max())
            assert worst < DIVB_TOL, (
                f"max|div(B)| not at round-off in the (r,z) {name} run: {worst:g}"
            )

        r_smr = smr["massr"] / smr["mass"]
        r_uni = uni["massr"] / uni["mass"]
        assert r_smr[-1] < r_smr[0], "liner did not implode"
        dr = float(np.abs(r_smr / r_uni - 1.0).max())
        assert dr < RADIUS_RTOL, f"SMR <r>(t) departs from uniform: {dr:g}"
        dd = float(np.abs(smr["maxdens"] / uni["maxdens"] - 1.0).max())
        assert dd < MAXDENS_RTOL, f"SMR peak density departs from uniform: {dd:g}"

        amr = _run("maglif_rz_amr", [], deck=INPUT_AMR)
        nmb = amr["nmb"]
        ipk = int(np.argmax(nmb))
        assert nmb[0] == NROOT_MB and nmb[ipk] > NROOT_MB, "adaptive run did not refine"
        assert nmb[ipk:].min() < nmb[ipk], "adaptive run never derefined"
        worst = float(amr["maxdivb"].max())
        assert worst < DIVB_TOL, f"max|div(B)| not at round-off in the AMR run: {worst:g}"
    finally:
        for b in ("maglif_rz_smr", "maglif_rz_uni", "maglif_rz_amr"):
            try:
                os.remove(_hst(b))
            except OSError:
                pass

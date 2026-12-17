"""
2D axisymmetric (r,z) field loop on an ADAPTIVE mesh (ADR-0016, issue #247).

inputs/cyl_field_loop_rz_amr.athinput: the (r,z) field loop of test_verify_cyl_rz_cpu,
but a `location` criterion refines the root MeshBlock r in [0.5,1], z in [0,0.5] during
the run, so RefineFC's (r,z) divergence-preserving prolongation (ProlongFCInternalRZ +
the flux-conservative shared x3-face ProlongFCSharedX3FaceRZ) creates the fine block from
its coarse parent, and the loop is then advected axially through the fine/coarse boundary
(the (r,z) restriction, ghost prolongation and flux / EMF corrections run every step).
The density rises with r (rho = 1 + 0.5 r), a radial flow vr sin(pi r) and a rigid
rotation (which grows B_phi, so E_r and E_z are nonzero) make the r-weights and the
E_r/E_z restriction matter: a plain (Cartesian) x3 flux average fails the mass check.

Asserts:
  * refinement happened (MeshBlock count rises above the 4 root blocks), else the
    prolongation was never exercised and round-off div(B) would be a false pass,
  * max|div(B)| < 1e-10 on every history row, including after refinement (red state:
    the Cartesian internal-face prolongation leaves an O(B dr / r) residual),
  * total mass sum(rho V_cyl) is conserved to round-off across the refinement and the
    fine/coarse boundary (volume-weighted restriction, conservative refinement split,
    area-weighted flux correction),
  * max|div(B)| < 1e-10 over the GHOST cells inside the domain on every row (#309
    item 7, #346): at the fine/coarse boundary these are filled by the (r,z)
    divergence-preserving ghost prolongation with its r-weights, which the active cells
    cannot see.  Only one block is refined here, so no block is ever refined next to a
    same-level fine block and the #363 shared-face defect cannot occur.

Oracle: Layer 1 -- analytic.  The FV identity div(B) = 0 (cylindrical face areas) and
exact mass conservation in the closed domain (|M/M0 - 1| < 1e-12), in active and
prolonged ghost cells (Toth & Roe 2002, JCP 180, 736).  The unit anchor is
test_unit_rz_prolong_divb_cpu (prolongation operator on one cell).
"""

# Modules
import glob
import os

import numpy as np
import test_suite.testutils as testutils
import athena_read

input_file = os.path.join(
    testutils._repo_root(), "tst", "inputs", "cyl_field_loop_rz_amr.athinput"
)
run_dir = testutils.pgen_run_dir("cyl_field_loop")

DIVB_TOL = 1.0e-10
MASS_TOL = 1.0e-12
NROOT_MB = 4


def check_rz_amr_history(hst_file):
    """Shared assertions for the serial and the MPI run of the (r,z) AMR loop."""
    hst = athena_read.hst(hst_file)
    t = np.asarray(hst["time"], dtype=float)
    max_divb = np.asarray(hst["max-divb"], dtype=float)
    nmb = np.asarray(hst["nmb"], dtype=float)
    mass = np.asarray(hst["mass"], dtype=float)
    assert len(t) > 40 and t[-1] > 0.45, f"run too short: {len(t)} rows, t={t[-1]}"
    assert nmb[0] == NROOT_MB and nmb.max() > NROOT_MB, (
        f"no refinement occurred (MeshBlocks {nmb[0]:g} -> max {nmb.max():g}): the "
        f"(r,z) prolongation was not exercised"
    )
    worst = float(max_divb.max())
    assert worst < DIVB_TOL, (
        f"max|div(B)| not at round-off on the (r,z) AMR mesh: {worst:g} >= {DIVB_TOL:g}"
    )
    drift = float(np.abs(mass / mass[0] - 1.0).max())
    assert drift < MASS_TOL, (
        f"total mass not conserved across (r,z) refinement: drift {drift:g}"
    )
    ghost = float(np.asarray(hst["divb-ghost"], dtype=float).max())
    print(f"(r,z) AMR: div(B) active {worst:.3e}, ghost {ghost:.3e}; mass {drift:.3e}")
    assert ghost < DIVB_TOL, (
        f"max|div(B)| in the prolonged ghost cells not at round-off: {ghost:g}"
    )


def test_verify_cyl_rz_amr():
    """Run the adaptive (r,z) loop; div(B) and mass at round-off post-refinement."""
    hst_file = os.path.join(run_dir, "cyl_field_loop_rz_amr.user.hst")
    try:
        if os.path.exists(hst_file):
            os.remove(hst_file)
        assert testutils.run_pgen("cyl_field_loop", input_file), (
            "adaptive (r,z) cyl_field_loop run failed"
        )
        check_rz_amr_history(hst_file)
    finally:
        for f in glob.glob(os.path.join(run_dir, "cyl_field_loop_rz_amr.*")):
            try:
                os.remove(f)
            except OSError:
                pass

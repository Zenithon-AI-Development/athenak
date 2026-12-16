"""
Native 2D axisymmetric (r,z) cylindrical mode (ADR-0016, issue #246): field-loop check.

Before #246 the mesh refused any nx2 = 1, nx3 > 1 mesh ("2D problems in the x1-x3 plane
are not supported"), so an axisymmetric run had to use a thin 3D phi-wedge.  This test
runs inputs/cyl_field_loop_rz.athinput: a weak magnetic loop in the (r,z) plane, laid
down from an azimuthal vector potential A_phi through the cylindrical discrete curl,
advected axially (v_z = 1) through the periodic z boundary on a native (r, phi=1, z) mesh
that reaches the r = 0 axis and is closed by a reflecting outer wall.  It asserts:
  * the run completes on the 2x2 MeshBlock (r,z) mesh (the red state is the mesh FATAL),
  * max|div(B)| stays at round-off on every history row (cylindrical CT in (r,z): the
    E_phi curl updates B_r and B_z),
  * the total mass sum(rho * V_cyl) is conserved to round-off (closed domain).

Oracle: Layer 1 -- analytic.  The FV identity div(B) = 0 for a field built as the
discrete curl of A_phi and evolved by constrained transport (max|div B| < 1e-10 for a
1e-3 field), and exact mass conservation of the conservative FV update in a closed
domain (|M(t)/M(0) - 1| < 1e-12), both measured with the cylindrical cell volumes /
face areas (coord_geometry.hpp).  The geometry match against the phi-wedge oracle is
test_verify_maglif_b1_rz_wedge_cpu.
"""

# Modules
import glob
import os

import numpy as np
import test_suite.testutils as testutils
import athena_read

input_file = os.path.join(
    testutils._repo_root(), "tst", "inputs", "cyl_field_loop_rz.athinput"
)
run_dir = testutils.pgen_run_dir("cyl_field_loop")

DIVB_TOL = 1.0e-10
MASS_TOL = 1.0e-12


def _hst_path():
    return os.path.join(run_dir, "cyl_field_loop_rz.user.hst")


def test_verify_cyl_rz():
    """Run the native (r,z) field loop; div(B) and mass stay at round-off."""
    try:
        if os.path.exists(_hst_path()):
            os.remove(_hst_path())   # history files are appended to
        assert testutils.run_pgen("cyl_field_loop", input_file), (
            "native (r,z) cyl_field_loop run failed (the nx2=1, nx3>1 mesh was refused?)"
        )
        hst = athena_read.hst(_hst_path())
        t = np.asarray(hst["time"], dtype=float)
        max_divb = np.asarray(hst["max-divb"], dtype=float)
        mass = np.asarray(hst["mass"], dtype=float)
        assert len(t) > 40 and t[-1] > 0.45, f"run too short: {len(t)} rows, t={t[-1]}"

        worst = float(max_divb.max())
        assert worst < DIVB_TOL, (
            f"max|div(B)| not at round-off in the (r,z) mode: {worst:g} >= {DIVB_TOL:g}"
        )
        drift = float(np.abs(mass / mass[0] - 1.0).max())
        assert drift < MASS_TOL, (
            f"total mass not conserved in the closed (r,z) domain: drift {drift:g}"
        )
    finally:
        for f in glob.glob(os.path.join(run_dir, "cyl_field_loop_rz.*")):
            try:
                os.remove(f)
            except OSError:
                pass

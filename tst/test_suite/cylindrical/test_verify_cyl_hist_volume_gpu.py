"""
Built-in history totals in cylindrical coordinates on the GPU (issue #401).

The GPU companion of test_verify_cyl_hist_volume_cpu: the same two decks on the device
build, so the history reduction kernel (HistCellVolume inside the Kokkos lambda) runs on
the GPU.  The same closed-form totals and conservation checks apply.

Oracle: Layer 1 -- analytic.  Same as test_verify_cyl_hist_volume_cpu: the exact annular
sector volume 1/2 (r_b^2 - r_a^2) dphi Lz times the uniform initial states, and exact
conservation of mass / energy / axial momentum by the finite-volume update in a closed
domain (round-off tolerance 1e-12).
"""

# Modules
import test_suite.testutils as testutils
from test_suite.cylindrical.test_verify_cyl_hist_volume_cpu import (
    HYDRO_INPUT, RZ_INPUT, check_hydro_history, check_rz_history, _clear)


def test_verify_cyl_hist_volume_hydro_gpu():
    """(r,phi,z) hydro on the GPU: hydro.hst totals are the cylindrical integrals."""
    path = "cyl_hist_volume.hydro.hst"
    try:
        _clear(path)
        assert testutils.run(HYDRO_INPUT), "GPU hydro history run failed"
        check_hydro_history(path)
    finally:
        _clear(path)
        testutils.cleanup()


def test_verify_cyl_hist_volume_rz_mhd_gpu():
    """(r,z) MHD on the GPU: mhd.hst totals are the cylindrical integrals."""
    path = "cyl_hist_volume_rz.mhd.hst"
    try:
        _clear(path)
        assert testutils.run(RZ_INPUT), "GPU (r,z) MHD history run failed"
        check_rz_history(path)
    finally:
        _clear(path)
        testutils.cleanup()

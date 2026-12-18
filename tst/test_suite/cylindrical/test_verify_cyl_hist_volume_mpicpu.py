"""
Built-in history totals in cylindrical coordinates under MPI (4 ranks) (issue #401).

The MPI companion of test_verify_cyl_hist_volume_cpu: the same two decks, each split into
4 MeshBlocks on 4 ranks, so the per-rank partial volume integrals are summed by the
history MPI_Reduce.  The same closed-form totals and conservation checks apply.

Oracle: Layer 1 -- analytic.  Same as test_verify_cyl_hist_volume_cpu: the exact annular
sector volume 1/2 (r_b^2 - r_a^2) dphi Lz times the uniform initial states, and exact
conservation of mass / energy / axial momentum by the finite-volume update in a closed
domain (round-off tolerance 1e-12).
"""

# Modules
import test_suite.testutils as testutils
from test_suite.cylindrical.test_verify_cyl_hist_volume_cpu import (
    HYDRO_INPUT, RZ_INPUT, check_hydro_history, check_rz_history, _clear)

NRANKS = 4


def test_verify_cyl_hist_volume_hydro_mpi():
    """(r,phi,z) hydro on 4 ranks: hydro.hst totals are the cylindrical integrals."""
    path = "cyl_hist_volume.hydro.hst"
    try:
        _clear(path)
        assert testutils.mpi_run(HYDRO_INPUT, threads=NRANKS), "MPI hydro run failed"
        check_hydro_history(path)
    finally:
        _clear(path)
        testutils.cleanup()


def test_verify_cyl_hist_volume_rz_mhd_mpi():
    """(r,z) MHD on 4 ranks: mhd.hst totals are the cylindrical integrals."""
    path = "cyl_hist_volume_rz.mhd.hst"
    try:
        _clear(path)
        assert testutils.mpi_run(RZ_INPUT, threads=NRANKS), "MPI (r,z) MHD run failed"
        check_rz_history(path)
    finally:
        _clear(path)
        testutils.cleanup()

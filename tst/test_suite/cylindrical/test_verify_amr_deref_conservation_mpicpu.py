"""
AMR derefinement is conservative (#451), MPI.

The MPI companion of test_verify_amr_deref_conservation_cpu: the Strang leg on 4 ranks,
written with one restart file per rank, which shows on which rank every MeshBlock lives
before and after the regrid.  The test requires at least one derefined parent with a
child on another rank: that child reaches the parent through PackAMRBuffersCC/FC
(load_balance.cpp), which read the same coarse arrays.

Oracle: Layer 1 -- analytic.  Exact identity: conservative coarsening (Berger & Colella
1989), round-off gate from Higham 2002, eq. 4.4, see amr_deref_conservation.
"""

import pytest

import test_suite.cylindrical.amr_deref_conservation as dc
import test_suite.cylindrical.maglif_restart as mr


@pytest.fixture(scope="module")
def rundir():
    return mr.build("mpi")


def test_strang_split_deck_np4(rundir):
    ncross = dc.assert_conservative(rundir, ["mpirun", "-np", "4"], "strang_np4",
                                    "strang", 1100, 2, nranks_files=4)
    assert ncross > 0, "no derefined parent had a child on another rank"

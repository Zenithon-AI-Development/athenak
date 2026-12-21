"""
AMR derefinement is conservative (#451), MPI.

The MPI companion of test_verify_amr_deref_conservation_cpu: the Strang leg on 4 ranks,
where the children of a derefined parent can live on other ranks and reach it through
PackAMRBuffersCC/FC (load_balance.cpp), which read the same coarse arrays.

Oracle: Layer 1 -- analytic (an exact identity) (conservative coarsening, Berger & Colella 1989;
round-off gate from Higham 2002, eq. 4.4), see amr_deref_conservation.
"""

import pytest

import test_suite.cylindrical.amr_deref_conservation as dc
import test_suite.cylindrical.maglif_restart as mr


@pytest.fixture(scope="module")
def rundir():
    return mr.build("mpi")


def test_strang_split_deck_np4(rundir):
    dc.assert_conservative(rundir, ["mpirun", "-np", "4"], "strang_np4", True, 1100, 2)

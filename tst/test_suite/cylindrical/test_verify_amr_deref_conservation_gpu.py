"""
AMR derefinement is conservative (#451), GPU.

The GPU companion of test_verify_amr_deref_conservation_cpu (Strang leg): the
restriction at the top of RedistAndRefineMeshBlocks runs as a device kernel.

Oracle: Layer 1 -- analytic (an exact identity) (conservative coarsening, Berger & Colella 1989;
round-off gate from Higham 2002, eq. 4.4), see amr_deref_conservation.
"""

import pytest

import test_suite.cylindrical.amr_deref_conservation as dc
import test_suite.cylindrical.maglif_restart as mr


@pytest.fixture(scope="module")
def rundir():
    return mr.build("gpu")


def test_strang_split_deck(rundir):
    dc.assert_conservative(rundir, [], "strang_gpu", True, 1100, 2)

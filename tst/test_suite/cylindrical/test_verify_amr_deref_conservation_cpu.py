"""
AMR derefinement is conservative (#451), serial CPU.

A derefined parent MeshBlock must hold the volume-weighted restriction of its children's
CURRENT state.  Before #451 it was built from coarse_u0/coarse_b0, which the RestrictU /
RestrictB tasks fill inside the last stage, before ConsToPrim writes the floors into u0
and before the after-side operator-split tasks change u0: the parent dropped that part
of the step.  Legs (amr_deref_conservation.assert_conservative):
  * strang: the (r,z) AMR liner deck with the Strang matter-radiation stack of the
    coupled-stack smoke deck: the second halves change the gas energy after the last
    RestrictU.  Before the fix: total energy of the parent off by 8.2e-6 and 7.5e-6
    (relative) at the derefinements of cycles 738 and 1051; mass conserved.
  * plain: the same deck without split operators (nothing changes u0 after RestrictU):
    conservative before and after the fix; checks that the oracle is not biased.

Oracle: Layer 1 -- analytic (an exact identity).  Conservative coarsening (Berger & Colella 1989, JCP
82, 64, sec. 4): the parent total equals the sum over its children; gate = the
floating-point bound of the two sums (Higham 2002, eq. 4.4), see amr_deref_conservation.
"""

import pytest

import test_suite.cylindrical.amr_deref_conservation as dc
import test_suite.cylindrical.maglif_restart as mr


@pytest.fixture(scope="module")
def rundir():
    return mr.build("cpu")


def test_strang_split_deck(rundir):
    dc.assert_conservative(rundir, [], "strang", True, 1100, 2)


def test_plain_deck(rundir):
    dc.assert_conservative(rundir, [], "plain", False, 850, 1)

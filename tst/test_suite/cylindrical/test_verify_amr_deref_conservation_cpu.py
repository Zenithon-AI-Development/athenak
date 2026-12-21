"""
AMR derefinement is conservative (#451), serial CPU.

A derefined parent MeshBlock must hold the restriction of its children's CURRENT state.
Before #451 it was built from coarse_u0/coarse_b0, which the RestrictU/RestrictB tasks
fill inside the last stage, before ConsToPrim writes the floors into u0 and before the
after-side operator-split tasks change u0 (and b0): the parent dropped that part of the
step.  Legs (amr_deref_conservation.assert_conservative), on the (r,z) AMR liner deck:
  * strang: with the Strang matter-radiation stack of the coupled-stack smoke deck (the
    second halves change the gas energy after the last RestrictU);
  * resb: with the Strang resistive B_phi diffusion coupled to b0 (resb_couple_b0: the
    second half writes B_phi back into b0 after the last RestrictB);
  * plain: no split operator (nothing changes u0 after RestrictU): conservative before
    and after the fix; checks that the oracle is not biased.
The red values before the fix are in docs/verification.md.

Oracle: Layer 1 -- analytic.  Exact identity: conservative coarsening (Berger & Colella
1989, JCP 82, 64): the parent total equals the sum over its children; the gate is the
floating-point bound of the two sums (Higham 2002, eq. 4.4), see amr_deref_conservation.
"""

import pytest

import test_suite.cylindrical.amr_deref_conservation as dc
import test_suite.cylindrical.maglif_restart as mr


@pytest.fixture(scope="module")
def rundir():
    return mr.build("cpu")


def test_strang_split_deck(rundir):
    dc.assert_conservative(rundir, [], "strang", "strang", 1100, 2)


def test_resb_coupled_deck(rundir):
    dc.assert_conservative(rundir, [], "resb", "resb", 1200, 2)


def test_plain_deck(rundir):
    dc.assert_conservative(rundir, [], "plain", "plain", 850, 1)

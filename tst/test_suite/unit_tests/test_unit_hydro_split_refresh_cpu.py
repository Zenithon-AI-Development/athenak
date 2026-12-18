"""
Primitive and ghost refresh after the pure-Hydro operator-split conduction (#366,
the pure-Hydro side of #287 item 1).

Builds src/pgen/unit_tests/hydro_split_refresh_test.cpp (-D
PROBLEM=unit_tests/hydro_split_refresh_test) and runs 10 rk2 cycles of a 1-D gas with a
pressure bump and operator-split conduction, on 1 and 4 MeshBlocks.
Hydro::OperatorSplitConduction changes u0 in "before_timeintegrator".  Before the fix it
refreshed the active-cell primitives but not the ghost zones, so stage-1 Fluxes at every
block face used ghost primitives left over from the RKL2 recursion.

Oracle: Layer 1 -- analytic.  An exact code identity: at stage 1 the user source runs
after Fluxes and before the end-of-stage ConsToPrim, and CopyCons has saved the
stage-start state in u1.  So w0 (what Fluxes used) must equal ConsToPrim(u1) on every
active cell, and the internal ghost zones of u1 and w0 must equal the neighbour's active
cells, to round-off.  A third check shows conduction changes p between steps, so the
identity is not vacuous.  On main the ghost difference is one step of conduction (RED).
References: none (code identity).
"""

import test_suite.testutils as testutils

NAME = "hydro_split_refresh_test"


def _run(args=None):
    return testutils.run_unit_test(NAME, args=args or [])


def test_four_blocks():
    """Four MeshBlocks: active identity plus the internal ghost zones."""
    assert _run(), "4-block leg reported a failing check"


def test_one_block():
    """One MeshBlock: active identity (no internal faces)."""
    assert _run(["meshblock/nx1=64"]), "1-block leg reported a failing check"

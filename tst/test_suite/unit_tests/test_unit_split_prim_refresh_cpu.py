"""
Primitive refresh after the operator-split tasks (#287 item 1).

Builds src/pgen/unit_tests/split_prim_refresh_test.cpp (-D
PROBLEM=unit_tests/split_prim_refresh_test) and runs 10 rk2 cycles, with and without
HED sources, on the Lie and Strang paths, on 1 and 4 radial MeshBlocks.  The
"before_timeintegrator" split tasks (HED preheat, the Strang e-i exchange half step,
the parabolic super-steps) change u0 after the last ConsToPrim.  Before the fix nothing
refreshed w0 or the ghost zones, so stage-1 Fluxes used primitives that saw none of the
split update.

Oracle: Layer 1 -- analytic.  An exact code identity: at stage 1 the user source runs
after Fluxes and before the end-of-stage ConsToPrim, and CopyCons has saved the
stage-start state in u1.  So w0 (what Fluxes used) must equal ConsToPrim(u1) on every
active cell to round-off.  A second check shows the split update changes p or e_ele
between steps, so the identity is not vacuous, and the multi-block legs check that the
internal ghost zones of u1 and w0 equal the neighbour's active cells.  On main the
difference is one step of the split update (RED).
References: none (code identity).
"""

# Modules
import os

import test_suite.testutils as testutils

NAME = "split_prim_refresh_test"
NOHED = os.path.join(testutils._repo_root(), "inputs", "unit_tests",
                     "split_prim_refresh_nohed_test.athinput")


def _run(args=None, input_file=None):
    return testutils.run_unit_test(NAME, input_file=input_file, args=args or [])


def test_preheat_lie():
    """HED preheat (Lie path): the heated core's pressure reaches stage-1 Fluxes."""
    assert _run(), "preheat (Lie) leg reported a failing check"


def test_strang_eiq_preheat():
    """Strang path with the e-i exchange half steps and preheat."""
    assert _run(["mhd/strang_split=true", "mhd/eiq_coupling=true",
                 "problem/fele0=0.9"]), "Strang + eiq + preheat leg failed"


def test_strang_eiq_only():
    """Strang e-i exchange half steps alone (no HED sources): the electron scalar."""
    assert _run(["mhd/strang_split=true", "mhd/eiq_coupling=true", "problem/fele0=0.9"],
                NOHED), "Strang eiq-only leg failed"


def test_lie_eiq_only():
    """Lie-path full-step e-i exchange alone (no HED sources)."""
    assert _run(["mhd/eiq_coupling=true", "problem/fele0=0.9"], NOHED), \
        "Lie eiq-only leg failed"


def test_radial_blocks_preheat():
    """Four radial MeshBlocks, Strang + preheat: also checks internal ghost zones."""
    assert _run(["meshblock/nx1=16", "mhd/strang_split=true"]), \
        "4-block Strang + preheat leg failed"


def test_radial_blocks_lie_eiq():
    """Four radial MeshBlocks, Lie e-i exchange: also checks internal ghost zones."""
    assert _run(["meshblock/nx1=16", "mhd/eiq_coupling=true", "problem/fele0=0.9"],
                NOHED), "4-block Lie eiq leg failed"

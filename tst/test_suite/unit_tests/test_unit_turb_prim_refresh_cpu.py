"""
Turbulence forcing: stage-1 Fluxes see the forced state and fresh ghosts (#368).

Builds src/pgen/unit_tests/turb_prim_refresh_test.cpp (uniform gas at rest, <turb_driving>
on, rk2) and runs 10 cycles: pure hydro on 2 and on 8 MeshBlocks in x1, and pure MHD
(uniform oblique field, inputs/unit_tests/turb_prim_refresh_mhd.athinput) on 8.  At every
stage-1 user-source call the pgen checks that the w0 Fluxes used equals ConsToPrim of the
stage-start state u1 (density, three velocities, pressure) and that the internal x1
ghost zones of u1 and w0 equal the neighbour's active cells.  Before #368 the
before-timeintegrator AddForcing kicked u0 after the last ConsToPrim, so both checks
failed by the size of one kick.

Oracle: Layer 1 -- analytic.  Exact identities: w0 = ConsToPrim(u1) bit for bit (same
function, same input) and ghost = neighbour's active cell bit for bit (a copy); same
oracle as the #287 refresh test (PR #339).
"""

import os

import test_suite.testutils as testutils

NAME = "turb_prim_refresh_test"


def test_two_blocks():
    assert testutils.run_unit_test(NAME), f"{NAME} (2 blocks) failed; see test log"


def test_eight_blocks():
    assert testutils.run_unit_test(NAME, args=["mesh/nx1=64"]), (
        f"{NAME} (8 blocks) failed; see test log")


def test_mhd_eight_blocks():
    deck = os.path.join(testutils._repo_root(), "inputs", "unit_tests",
                        "turb_prim_refresh_mhd.athinput")
    assert testutils.run_unit_test(NAME, input_file=deck, args=["mesh/nx1=64"]), (
        f"{NAME} (MHD, 8 blocks) failed; see test log")

"""
User source-hook contract: once per RK stage, after every module's RK update, before
the boundary exchange (serial).

Builds src/pgen/unit_tests/user_src_exchange_test.cpp (-D
PROBLEM=unit_tests/user_src_exchange_test) and runs a periodic 2-D flow driven by a
body force applied in the user source hook (<problem> user_srcs), for every task list
that calls the hook: hydro, MHD, two-fluid ion-neutral, radiation + hydro and
radiation + MHD.  The radiation legs have zero opacity and zero intensity, so they test
where the fluid-side hook sits in the radiation task lists; a hook that writes the
intensity i0 is not covered here (its place relative to RadFluidCoupling and SendI is
unchanged by #403).

Checks (see user_src_exchange_common.py):
  * momentum budget (uniform force g0): P_x(T) - P_x(0) == g0 M T, and hook calls ==
    ncycle * nstages (in the pgen).  Main: radiation + fluid and ion-neutral called
    the hook twice per stage (RED).
  * decomposition invariance: the 4- and 16-block fingerprints equal the 1-block one
    (a hook after the exchange gives 5e-3, RED).
  * not vacuous: the body force changes the solution far above the gate.

Oracle: Layer 1 -- analytic. The g0 momentum budget P_x(T) - P_x(0) = g0 M T;
decomposition invariance (1 vs 4 vs 16 blocks) is a self-consistency check on top.
References: conservation identity; gate wording per Higham 2002 ch. 4 (see common).
"""

import numpy as np
import pytest

import test_suite.testutils as testutils
from test_suite.unit_tests import user_src_exchange_common as common


def _run(fluid, nblocks, tag, extra=None):
    fp = common.fp_path(tag)
    ok = testutils.run_unit_test(common.NAME, input_file=common.input_path(fluid),
                                 args=common.leg_args(nblocks, fp, extra))
    assert ok, f"{tag}: the pgen reported a failing check (see the test log)"
    return fp


@pytest.mark.parametrize("fluid", list(common.INPUTS))
def test_momentum_budget(fluid):
    """Uniform force: P_x(T) - P_x(0) == g0 M T (checked in the pgen), 1 and 4 blocks."""
    _run(fluid, 1, f"{fluid}_budget_b1", common.BUDGET)
    _run(fluid, 4, f"{fluid}_budget_b4", common.BUDGET)


@pytest.mark.parametrize("fluid", list(common.INPUTS))
def test_decomposition_invariance(fluid):
    """Hook once per stage; 4 and 16 blocks match 1 block to round-off."""
    ref = _run(fluid, 1, f"{fluid}_b1")
    for nb in (4, 16):
        fp = _run(fluid, nb, f"{fluid}_b{nb}")
        common.assert_same(ref, fp, f"{fluid} {nb} blocks vs 1 block")


def test_source_is_not_vacuous():
    """The body force changes the MHD solution far above the round-off gate."""
    ref = _run("mhd", 1, "mhd_b1_g")
    off = _run("mhd", 1, "mhd_b1_g0", ["problem/grav=0.0"])
    h0, f0 = common.read_fp(ref)
    _, f1 = common.read_fp(off)
    scale = np.maximum(np.abs(f0[:, 4:5]), np.finfo(np.float64).tiny)
    change = float((np.abs(f1 - f0) / scale).max())
    assert change > 1.0e6 * common.gate(h0), (
        f"the user source changed the solution by only {change:.3e}")

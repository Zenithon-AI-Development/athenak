"""
User source-hook contract under MPI: once per RK stage, after every module's RK update,
before the boundary exchange.

Same pgen and checks as test_unit_user_src_exchange_cpu.py, built with
-D Athena_ENABLE_MPI=ON.  The 1-block reference runs on one rank; the 4- and 16-block
legs and the momentum-budget leg run on 4 ranks, so the exchange that carries the
hook's change, and the budget's global sums, cross ranks.

Oracle: Layer 1 -- analytic. The g0 momentum budget P_x(T) - P_x(0) = g0 M T;
decomposition invariance is a self-consistency check on top.
See user_src_exchange_common.py.

Auto-collected by run_test_suite.py under --mpicpu (module name contains ``_mpicpu``).
"""

import os

import pytest

import test_suite.testutils as testutils
from test_suite.unit_tests import user_src_exchange_common as common

NRANKS = 4
BUILD = common.NAME + "_mpi"


def _build():
    repo_root = testutils._repo_root()
    build_dir = testutils.unit_build_dir(BUILD)
    original_dir = os.getcwd()
    try:
        os.chdir(repo_root)
        assert testutils.run_command(
            ["cmake", "-D", "Athena_ENABLE_MPI=ON",
             "-D", f"PROBLEM=unit_tests/{common.NAME}", "-B", build_dir]), \
            "CMake (MPI) configuration failed"
        os.chdir(os.path.join(build_dir, "src"))
        assert testutils.run_command(["make", "-j", f"{os.cpu_count()}"]), "MPI build"
    finally:
        os.chdir(original_dir)
    return os.path.join(build_dir, "src", "athena")


def _run(exe, fluid, nblocks, nranks, tag, extra=None):
    fp = common.fp_path(tag, BUILD)
    assert testutils.run_command(
        ["mpirun", "-np", str(nranks), exe, "-i", common.input_path(fluid)]
        + common.leg_args(nblocks, fp, extra)), f"{tag} failed under MPI (see test log)"
    return fp


@pytest.mark.parametrize("fluid", list(common.INPUTS))
def test_contract_mpi(fluid):
    """Momentum budget on 4 ranks; 4 and 16 blocks on 4 ranks match 1 block on 1 rank."""
    exe = _build()
    _run(exe, fluid, 16, NRANKS, f"{fluid}_budget_b16", common.BUDGET)
    ref = _run(exe, fluid, 1, 1, f"{fluid}_b1")
    for nb in (4, 16):
        fp = _run(exe, fluid, nb, NRANKS, f"{fluid}_b{nb}")
        common.assert_same(ref, fp, f"{fluid} {nb} blocks on {NRANKS} ranks vs 1 block")

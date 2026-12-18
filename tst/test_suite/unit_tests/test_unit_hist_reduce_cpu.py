"""
History output: per-column cross-rank reduction (SUM / MAX / MIN), single rank (#357).

Builds src/pgen/unit_tests/hist_reduce_test.cpp, whose user history writes the value
v = rank+1 (or -v, 2v) into six columns marked SUM, MAX or MIN, runs three cycles and
reads the .user.hst written by the real history output.  On one rank every reduction is
the identity, so each column must hold its rank-0 value in every row.  The companion
test_unit_hist_reduce_mpicpu.py runs the same binary (MPI build) on 4 ranks.

Oracle: Layer 1 -- analytic.  Closed-form sum / max / min of the rank values
v_r = r+1 over r = 0..N-1: sum = N(N+1)/2, max = N, min = 1, max(-v) = -1,
min(-v) = -N, sum(2v) = N(N+1); exact in floating point (small integers).
"""

import os

import numpy as np

import test_suite.testutils as testutils

NAME = "hist_reduce_test"


def expected_columns(nranks):
    """The exact reduced value of each column on ``nranks`` ranks (see the pgen)."""
    n = float(nranks)
    return {
        "sum": n * (n + 1.0) / 2.0,
        "max": n,
        "min": 1.0,
        "max_neg": -1.0,
        "min_neg": -n,
        "sum2": n * (n + 1.0),
    }


def read_hst(path):
    """Column name -> array, from an AthenaK .hst file (last header line)."""
    with open(path) as fh:
        lines = fh.readlines()
    head = [ln for ln in lines if ln.startswith("#")][-1]
    names = [c.split("=")[1] for c in head.strip("# \n").split()]
    data = np.loadtxt([ln for ln in lines if not ln.startswith("#")], ndmin=2)
    return {nm: data[:, k] for k, nm in enumerate(names)}


def check_columns(hst, nranks):
    """Every row of every column equals its closed-form reduced value."""
    assert len(hst["time"]) >= 4, f"expected >= 4 history rows, got {len(hst['time'])}"
    for name, want in expected_columns(nranks).items():
        got = hst[name]
        assert np.all(got == want), (
            f"column {name} on {nranks} rank(s): got {got}, expected {want} "
            f"(wrong cross-rank reduction)"
        )


def test_run():
    build_dir = testutils.unit_build_dir(NAME)
    hst = os.path.join(build_dir, "src", f"{NAME}.user.hst")
    if os.path.exists(hst):
        os.remove(hst)
    assert testutils.run_unit_test(NAME), f"{NAME} run failed"
    check_columns(read_hst(hst), 1)

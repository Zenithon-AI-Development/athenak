"""
Implicit grey FLD step under MPI (#330 stage 1): 1 rank vs 4 ranks.

Builds src/pgen/unit_tests/fld_implicit_test.cpp with -D Athena_ENABLE_MPI=ON.  The 2D
insulated cosine mode on 2x2 MeshBlocks is advanced 10 backward-Euler steps on 1 rank and
on 4 ranks (one block each), and the 1D nonlinear front (per-cell chi, Dirichlet wall,
dt = 1e4 dt_exp) on 4 ranks, lagged and with converged Picard; the assembled-operator
battery (2D and 3D, Dirichlet wall) on 4 ranks.  Every run passes the pgen's own checks
(closed-form BE amplitude, conservation, maximum principle, operator diagonal/symmetry/
M-matrix/positive definiteness, Dirichlet fixed point; see test_unit_fld_implicit_cpu).
The two mode fields must agree within the sum of the two runs' accumulated per-step
bounds (each is within its bound of the exact backward-Euler field): the only difference
between the decompositions is the order of the global sums (MPI_Allreduce).

Oracle: Layer 1 -- analytic.
As test_unit_fld_implicit_cpu (closed-form BE amplification of a DCT-II
eigenmode; Strang 1999, SIAM Rev. 41, 135), plus the decomposition identity
bounded through ||(W^-1 A)^-1||_inf <= 1 (Varah 1975, Linear Algebra Appl. 11, 3).

Auto-collected by run_test_suite.py under --mpicpu (module name contains ``_mpicpu``).
"""

import numpy as np
import test_suite.testutils as testutils
from test_suite.unit_tests import test_unit_fld_implicit_cpu as base


def test_fld_implicit_mpi():
    run_dir = base.build(testutils.unit_build_dir(base.NAME + "_mpi"),
                         ["-D", "Athena_ENABLE_MPI=ON"])
    args = base.mesh_args(64, 32, 64, 32) + ["problem/nsteps=10", "problem/dump=true"]
    fields, sb = [], 0.0
    for np_ in (1, 4):
        base.clear_dumps(run_dir)
        v = base.run(run_dir, base.DECK, args, "mode", mpi_ranks=np_)
        fields.append(base.read_dump(run_dir))
        sb += v["sum_bound"]
    a, b = fields
    assert a.shape == b.shape and np.array_equal(a[:, :3], b[:, :3]), "cell sets differ"
    diff = np.max(np.abs(a[:, 3] - b[:, 3]))
    print("1 vs 4 ranks: max diff", diff, "bound", sb)
    assert diff <= sb, f"1 vs 4 ranks differ beyond the solver bound: {diff} > {sb}"

    for extra in ([], ["problem/npicard=200", "problem/picard_tol=1e-6"]):
        v = base.run(run_dir, base.DECK, base.mesh_args(256, 64) + [
            "problem/battery=front", "problem/esrc_front=1"] + extra, "front",
            mpi_ranks=4)
        print("front on 4 ranks", extra, v)

    base.run_nan(run_dir, mpi_ranks=4)

    op = ["problem/battery=operator", "problem/nsteps=5", "problem/esrc_front=1"]
    for args in (base.mesh_args(16, 8, 16, 8), base.mesh_args(8, 4, 8, 4, 8, 4)):
        v = base.run(run_dir, base.DECK, args + op, "operator", mpi_ranks=4)
        print("operator on 4 ranks", args, v)

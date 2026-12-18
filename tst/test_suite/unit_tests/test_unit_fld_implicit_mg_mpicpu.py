"""
Multigrid preconditioner of the implicit grey FLD step under MPI (#330 stage 2).

Builds src/pgen/unit_tests/fld_implicit_test.cpp with -D Athena_ENABLE_MPI=ON and runs
with ``problem/precond=mg``.  The 2D insulated mode (4x4 MeshBlocks, stiff steps) on 1,
3 and 4 ranks: every run passes the pgen's closed-form checks; the multigrid V-cycle
does the same arithmetic on any decomposition up to the order of the global sums, so
the PCG iteration counts must match (to one iteration per step: round-off in the global
sums can move one stopping-test comparison across the threshold; 10 steps) and the
fields must agree within the sum of the runs' accumulated per-step bounds (the uneven
3-rank split puts block neighbours on the same rank and on other ranks).  The V-cycle
has no global reductions, so the preconditioner B = M^-1, assembled column by column
from the distributed V-cycle (operator battery), must be bitwise identical on every
decomposition: 2D and 3D with a Dirichlet wall on 1, 3 and 4 ranks, 2D periodic in x2
on 1, 3 and 4 ranks, and two blocks periodic in x2 on 1 and 2 ranks (two messages
between the same pair of ranks).  B is also symmetric and positive definite (pgen).

Oracle: Layer 1 -- analytic.
As test_unit_fld_implicit_mg_cpu: the closed-form BE amplification of a DCT-II
eigenmode (Strang 1999, SIAM Rev. 41, 135), plus the decomposition identity bounded
through ||(W^-1 A)^-1||_inf <= 1 (Varah 1975, Linear Algebra Appl. 11, 3).

Auto-collected by run_test_suite.py under --mpicpu (module name contains ``_mpicpu``).
"""

import os

import numpy as np
import test_suite.testutils as testutils
from test_suite.unit_tests import test_unit_fld_implicit_cpu as base

MG = ["problem/precond=mg"]


def test_fld_implicit_mg_mpi():
    run_dir = base.build(testutils.unit_build_dir(base.NAME + "_mg_mpi"),
                         ["-D", "Athena_ENABLE_MPI=ON"])
    args = base.mesh_args(64, 16, 64, 16) + ["problem/nsteps=10", "problem/t_end=1e6",
                                             "problem/dump=true"] + MG
    fields, iters, sb = [], [], []
    for np_ in (1, 3, 4):
        base.clear_dumps(run_dir)
        v = base.run(run_dir, base.DECK, args, "mode", mpi_ranks=np_)
        fields.append(base.read_dump(run_dir))
        iters.append(v["total_iters"])
        sb.append(v["sum_bound"])
    print("mg ranks 1/3/4: iterations", iters)
    assert max(iters) - min(iters) <= 10, "iteration count depends on the decomposition"
    for q in (1, 2):
        a, b = fields[0], fields[q]
        assert a.shape == b.shape and np.array_equal(a[:, :3], b[:, :3]), \
            "cell sets differ"
        diff = float(np.max(np.abs(a[:, 3] - b[:, 3])))
        print(f"1 vs {(1, 3, 4)[q]} ranks: max diff", diff, "bound", sb[0] + sb[q])
        assert diff <= sb[0] + sb[q], "decompositions disagree beyond the solver bound"

    # the V-cycle has no global reductions (the bottom system is gathered in gid
    # order and factored identically on every rank), so the assembled M^-1 must be
    # bitwise the same on every decomposition: uneven splits, same-rank and remote
    # neighbours, and periodic x2 with two blocks on two ranks (two messages between
    # the same pair of ranks, told apart by the side in the tag)
    op = ["problem/battery=operator", "problem/nsteps=5", "problem/dump=true"] + MG
    per2 = ["mesh/ix2_bc=periodic", "mesh/ox2_bc=periodic"]
    cases = [
        (base.mesh_args(16, 8, 16, 8) + ["problem/esrc_front=0.3"], (1, 3, 4),
         "cart2d dirichlet"),
        (base.mesh_args(8, 4, 8, 4, 8, 4) + ["problem/esrc_front=1"], (1, 3, 4),
         "cart3d dirichlet"),
        (base.mesh_args(16, 8, 16, 8) + per2, (1, 3, 4), "cart2d periodic x2"),
        (base.mesh_args(16, 16, 16, 8) + per2, (1, 2), "cart2d periodic x2, 2 blocks"),
    ]
    for a, ranks, label in cases:
        mats = []
        for np_ in ranks:
            v = base.run(run_dir, base.DECK, a + op, "operator", mpi_ranks=np_)
            mats.append(np.loadtxt(os.path.join(run_dir, "fld_implicit_precond.dat"),
                                   ndmin=2))
            assert v["precond_spd"] == 1
        same = all(np.array_equal(mats[0], q) for q in mats[1:])
        print("M^-1", label, "ranks", ranks, "bitwise equal:", same,
              "sym err", v["precond_sym_err"])
        assert same, f"{label}: the V-cycle depends on the decomposition"

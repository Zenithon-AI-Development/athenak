"""
Implicit grey FLD step on SMR composite meshes under MPI (#330 stage 3).

Builds src/pgen/unit_tests/fld_implicit_test.cpp with -D Athena_ENABLE_MPI=ON.  The
fine/coarse ghost exchange, the flux correction, the quadratic closure's coarse stencil
and the composite multigrid halo all cross ranks on the uneven 3-rank split.
(1) The assembled operator A and preconditioner M^-1 (operator battery, both coarse/fine
    closures, 2D zero-flux and Dirichlet, (r,z)) must be bitwise identical on 1, 3 and 4
    ranks: every entry is computed by the same arithmetic in the same order whatever
    the decomposition, and the V-cycle has no global reductions.
(2) The insulated mode on the 2D and (r,z) composite meshes on 1, 3 and 4 ranks, Jacobi
    and multigrid: every run passes the pgen's checks (conservation to round-off).  For
    the two_point closure (PCG on an M-matrix) the iteration counts match to one per step
    (round-off in the global sums can move one stopping-test comparison across the
    threshold) and the fields agree within the sum of the runs' accumulated per-step
    bounds; for the quadratic closure (BiCGStab) that bound is not proven and the
    differences are printed.

Oracle: Layer 1 -- analytic.
The decomposition identity: A and M^-1 are bitwise equal on every decomposition (no
global reductions).  Fields are compared within ||(W^-1 A)^-1||_inf tol S, with the
factor <= 1 proven for two_point (Varah 1975, Linear Algebra Appl. 11, 3) and measured
<= 1 + 1.3e-15 for quadratic (test_unit_fld_implicit_smr_cpu (b)), as
test_unit_fld_implicit_mpicpu.

Auto-collected by run_test_suite.py under --mpicpu (module name contains ``_mpicpu``).
"""

import os

import numpy as np
import test_suite.testutils as testutils
from test_suite.unit_tests import test_unit_fld_implicit_cpu as base
from test_suite.unit_tests import test_unit_fld_implicit_smr_cpu as smr

RANKS = (1, 3, 4)


def test_fld_implicit_smr_mpi():
    run_dir = base.build(testutils.unit_build_dir(base.NAME + "_smr_mpi"),
                         ["-D", "Athena_ENABLE_MPI=ON"])
    # (1) A and M^-1 bitwise on every decomposition
    op = ["problem/battery=operator", "problem/nsteps=5", "problem/dump=true"] + smr.MG
    cases = [
        (smr.DECK_SMR, base.mesh_args(16, 4, 16, 4), "smr2d"),
        (smr.DECK_SMR, base.mesh_args(16, 4, 16, 4) + ["problem/esrc_front=0.3"],
         "smr2d dirichlet"),
        (smr.DECK_RZ_SMR, base.mesh_args(16, 4, 1, 1, 16, 4), "smr rz axis"),
    ]
    for cf, cfl in smr.CLOSURES:
        for deck, a, label in cases:
            mats, pres = [], []
            for np_ in RANKS:
                v = base.run(run_dir, deck, a + op + cf, "operator", mpi_ranks=np_)
                mats.append(np.loadtxt(os.path.join(run_dir, "fld_implicit_matrix.dat"),
                                       ndmin=2))
                pres.append(np.loadtxt(os.path.join(run_dir, "fld_implicit_precond.dat"),
                                       ndmin=2))
                assert v["precond_spd"] == 1
            same_a = all(np.array_equal(mats[0], q) for q in mats[1:])
            same_m = all(np.array_equal(pres[0], q) for q in pres[1:])
            print(cfl, label, "ranks", RANKS, "A bitwise equal:", same_a,
                  "M^-1 bitwise equal:", same_m)
            assert same_a, f"{cfl} {label}: the operator depends on the decomposition"
            assert same_m, f"{cfl} {label}: the V-cycle depends on the decomposition"

    # (2) the mode on 1, 3 and 4 ranks
    nsteps = 5
    modes = [
        (smr.DECK_SMR, base.mesh_args(32, 8, 32, 8), "mode", "smr2d"),
        (smr.DECK_RZ_SMR, base.mesh_args(32, 8, 1, 1, 32, 8), "rz", "smr rz"),
    ]
    for (cf, cfl), (deck, mesh, battery, label) in [
            (c, m) for c in smr.CLOSURES for m in modes]:
        for pc in (smr.JAC, smr.MG):
            fields, iters, sb = [], [], []
            for np_ in RANKS:
                base.clear_dumps(run_dir)
                v = base.run(run_dir, deck, mesh + [f"problem/nsteps={nsteps}",
                                                    "problem/t_end=1e6",
                                                    "problem/dump=true"] + pc + cf,
                             battery, mpi_ranks=np_)
                assert v["multilevel"] == 1
                fields.append(base.read_dump(run_dir))
                iters.append(v["total_iters"])
                sb.append(v["sum_bound"])
            print(cfl, label, pc[0], "ranks", RANKS, "iterations", iters)
            if cfl == "two_point":
                assert max(iters) - min(iters) <= nsteps, \
                    f"{label} {pc[0]}: iteration count depends on the decomposition"
            for q in (1, 2):
                a, b = fields[0], fields[q]
                assert a.shape == b.shape and np.array_equal(a[:, :3], b[:, :3]), \
                    "cell sets differ"
                diff = float(np.max(np.abs(a[:, 3] - b[:, 3])))
                print(f"  1 vs {RANKS[q]} ranks: max diff", diff, "bound", sb[0] + sb[q])
                assert np.isfinite(diff)
                if cfl == "two_point":
                    assert diff <= sb[0] + sb[q], \
                        f"{label} {pc[0]}: decompositions disagree beyond the bound"

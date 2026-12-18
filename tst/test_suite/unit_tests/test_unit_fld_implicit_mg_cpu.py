"""
Multigrid preconditioner of the implicit grey FLD step (#330 stage 2, ADR-0001 addendum
"implicit (backward-Euler) grey FLD backend").

Builds src/pgen/unit_tests/fld_implicit_test.cpp (as test_unit_fld_implicit_cpu) and runs
its batteries with ``problem/precond=mg``: PCG preconditioned by one geometric multigrid
V-cycle (src/driver/implicit_mg.cpp).  Every run must pass the pgen's own checks, which
do not depend on the preconditioner (closed-form backward-Euler amplitude within the
solver bound, conservation, maximum principle).  Checked here:

(a) iteration scaling, 2D Cartesian insulated mode (16^2 MeshBlocks), N = 32..256,
    10 steps at a fixed dt, so dt/dt_exp grows as N^2 (1.3e3..8.7e4): fit
    iterations ~ N^p.  Jacobi-PCG must show p > 1/2 and multigrid p < 1/2 (see Oracle);
(b) the same in (r,z) (Bessel-cosine mode, N = 32..128) and, multigrid only, in 3D
    (N = 16..64);
(c) the multigrid and Jacobi fields agree within the sum of the two runs' accumulated
    per-step solver bounds (both are within their bound of the exact BE field), with
    power-of-two blocks and with 24^2 blocks (three levels, 3x3 bottom cells per block);
(d) the assembled-operator battery with the multigrid preconditioner in the eight
    geometries of test_unit_fld_implicit_cpu (h): besides the operator checks, the pgen
    assembles B = M^-1 column by column and requires it symmetric within a stated
    round-off allowance (2 gamma_n, n = 128 (2 nu + 3) L) and positive definite
    (Cholesky), as PCG needs (Saad 2003, sec. 9.2);
(e) the nonlinear front (insulated, and Dirichlet with converged Picard) with multigrid:
    maximum principle and conservation as in the Jacobi run.

Oracle: Layer 1 -- analytic.
Correctness is the closed-form BE amplification of a DCT-II / Bessel eigenmode
(Strang 1999, SIAM Rev. 41, 135) as in test_unit_fld_implicit_cpu.  The iteration-count
test compares two theoretical scalings: Jacobi-PCG needs O(sqrt(kappa)) iterations
(Saad 2003, Iterative Methods for Sparse Linear Systems, sec. 6.11.3) and kappa grows as
(dt/dx^2) ~ N^2 here, so p -> 1; a V-cycle with m_P + m_R > 2 (bilinear P, R = P^T) is
an h-independent preconditioner (Hackbusch 1985, Multi-Grid Methods and Applications,
ch. 6; Wesseling 1992, sec. 5.3), so p -> 0.  The threshold p = 1/2 is the midpoint
between the two predictions; the Jacobi fit shows the test can tell them apart.  This
separates a multigrid-class preconditioner from a Jacobi-class one; it does not by
itself prove the asymptotic flatness (on these short ranges the fitted p is 0.03-0.17,
which a weaker multigrid variant could also give).  The asymptote is recorded evidence
from longer A100 runs (docs/verification.md): the counts level off, e.g. 2D 61/63 at
N = 512/1024, (r,z) 55/56 at N = 128/256, 3D 63/64 at N = 64/128.
"""

import math

import numpy as np
import test_suite.testutils as testutils
from test_suite.unit_tests import test_unit_fld_implicit_cpu as base

MG = ["problem/precond=mg"]
JAC = ["problem/precond=jacobi"]
# The stopping test is reachable only above the round-off floor of the scaled residual,
# <= 64 eps (kappa + 1) with kappa the Gershgorin bound (test_unit_fld_implicit_cpu,
# Higham 2002 lemma 3.1).  kappa ~ dt/dx^2 reaches 1.7e5 (2D, N = 256), 1.6e4 (3D,
# N = 64) and 8e6 ((r,z), N = 128: small cells at the axis), so the scaling runs use
# tol = 1e-8 (Cartesian) and 1e-6 ((r,z)), checked against the floor per run.
STIFF = ["problem/nsteps=10", "problem/t_end=1e7"]
EPS = 2.220446049250313e-16


def slope(ns, its):
    """Least-squares exponent p of its ~ N^p."""
    x = np.log(np.asarray(ns, float))
    y = np.log(np.asarray(its, float))
    return float(np.polyfit(x, y, 1)[0])


def scaling(run_dir, deck, meshes, battery, pc, tol):
    its = []
    for m in meshes:
        v = base.run(run_dir, deck, m + STIFF + pc + [f"problem/tol={tol}"], battery)
        floor = 64.0*EPS*(v["kappa_bound"] + 1.0)
        assert floor < tol, f"{m}: tol {tol} at the round-off floor {floor}"
        its.append(v["total_iters"])
    return its


def test_fld_implicit_mg():
    run_dir = base.build(testutils.unit_build_dir(base.NAME + "_mg"))

    # (a) 2D Cartesian
    ns2 = (32, 64, 128, 256)
    m2 = [base.mesh_args(n, 16, n, 16) for n in ns2]
    it_mg = scaling(run_dir, base.DECK, m2, "mode", MG, 1e-8)
    it_jac = scaling(run_dir, base.DECK, m2, "mode", JAC, 1e-8)
    p_mg, p_jac = slope(ns2, it_mg), slope(ns2, it_jac)
    print("2D N", ns2, "mg iters", it_mg, "p", p_mg, "| jacobi iters", it_jac, "p", p_jac)
    assert p_jac > 0.5, f"Jacobi-PCG scaling p={p_jac} does not show the N growth"
    assert p_mg < 0.5, f"multigrid iterations grow with resolution: p={p_mg}"

    # (b) (r,z) and 3D
    nsr = (32, 64, 128)
    mr = [base.mesh_args(n, 16, 1, 1, n, 16) for n in nsr]
    it_mg = scaling(run_dir, base.DECK_RZ, mr, "rz", MG, 1e-6)
    it_jac = scaling(run_dir, base.DECK_RZ, mr, "rz", JAC, 1e-6)
    p_mg, p_jac = slope(nsr, it_mg), slope(nsr, it_jac)
    print("rz N", nsr, "mg iters", it_mg, "p", p_mg, "| jacobi iters", it_jac, "p", p_jac)
    assert p_jac > 0.5, f"(r,z) Jacobi-PCG scaling p={p_jac} does not show the N growth"
    assert p_mg < 0.5, f"(r,z) multigrid iterations grow with resolution: p={p_mg}"
    ns3 = (16, 32, 64)
    m3 = [base.mesh_args(n, 16, n, 16, n, 16) for n in ns3]
    it_mg = scaling(run_dir, base.DECK, m3, "mode", MG, 1e-8)
    p_mg = slope(ns3, it_mg)
    print("3D N", ns3, "mg iters", it_mg, "p", p_mg)
    assert p_mg < 0.5, f"3D multigrid iterations grow with resolution: p={p_mg}"

    # (c) multigrid and Jacobi give the same field (power-of-two blocks, and 24^2
    # blocks: three levels, 3x3 cells per block at the bottom)
    for mesh in (base.mesh_args(64, 16, 64, 16), base.mesh_args(96, 24, 96, 24)):
        fields, sb = [], 0.0
        for pc in (MG, JAC):
            base.clear_dumps(run_dir)
            v = base.run(run_dir, base.DECK, mesh
                         + ["problem/nsteps=10", "problem/dump=true"] + pc, "mode")
            fields.append(base.read_dump(run_dir))
            sb += v["sum_bound"]
        a, b = fields
        assert a.shape == b.shape and np.array_equal(a[:, :3], b[:, :3]), \
            "cell sets differ"
        diff = float(np.max(np.abs(a[:, 3] - b[:, 3])))
        print("mg vs jacobi", mesh[0], mesh[1], ": max diff", diff, "bound", sb)
        assert math.isfinite(diff) and diff <= sb, "multigrid and Jacobi fields differ"

    # (d) assembled operator and preconditioner, eight geometries
    op = ["problem/battery=operator", "problem/nsteps=5"] + MG
    for deck, args, label in base.OPERATOR_CASES:
        v = base.run(run_dir, deck, args + op, "operator")
        print("operator mg", label, {k: v[k] for k in (
            "ncell", "mg_levels", "precond_sym_err", "precond_spd", "uniform_dev")})

    # (e) nonlinear front
    fr = base.mesh_args(256, 64) + ["problem/battery=front"] + MG
    v = base.run(run_dir, base.DECK, fr + ["problem/esrc_front=-1"], "front")
    print("front mg insulated: iters", v["total_iters"])
    v = base.run(run_dir, base.DECK, fr + ["problem/esrc_front=1", "problem/npicard=200",
                                           "problem/picard_tol=1e-6"], "front")
    print("front mg Dirichlet Picard: iters", v["total_iters"], "passes",
          v["picard_passes"])

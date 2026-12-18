"""
Implicit grey FLD step on SMR composite meshes (#330 stage 3, ADR-0001 addendum
"implicit (backward-Euler) grey FLD backend").

Builds src/pgen/unit_tests/fld_implicit_test.cpp (as test_unit_fld_implicit_cpu) and runs
its batteries on statically refined meshes (inputs/unit_tests/fld_implicit_smr_test and
fld_implicit_rz_smr_test: one extra level over a central box, or next to the axis in
(r,z)).  Two coarse/fine closures (src/driver/implicit_diffusion.cpp), both with the
coarse face flux = the sum of the fine sub-face fluxes (conservative):
  quadratic (default): the fine ghost is the quadratic interpolant of the tangentially
    interpolated coarse value and two fine cells (Martin & Cartwright 1996; Johansen &
    Colella 1998, J. Comput. Phys. 147, 60): second order, not symmetric, solved by
    BiCGStab with the symmetric composite matrix as preconditioner; limited: a ghost
    outside the range of its data (Barth & Jespersen 1989), or built from a negative
    value at the solution, takes the two-point value (re-solve); quadratic_unlimited
    skips the limiter;
  two_point: the fine ghost is the coarse cell, the fine K uses the centre distance
    3 dx_f / 2 and the coarse K the sum of the fine ones: a symmetric M-matrix (PCG,
    maximum principle), but first order at the interface.
Checked here:

(a) patch test (battery=patch): with a uniform conductance a field linear in x_d has
    zero discrete flux divergence at every cell whose d-faces are internal.  quadratic:
    box refinement in 2D (the interpolation is exact for linear fields),
    3D and (r,z), and boxes on a physical face (2D, x1- and x2-linear) and in a corner
    (3D), where the tangential stencil is one-sided (in (r,z) only z-linear fields: in r
    a linear field has a nonzero divergence); two_point: strip refinement (every
    fine/coarse face normal to d; with tangential faces the coarse centre is offset and
    the residual is O(dx)).  Round-off
    allowance 56 eps of the row's term scale (operator battery); a wrong two-point
    distance factor leaves 8e-3 (2D) and 6e-3 ((r,z)), measured;
(b) the assembled operator (battery=operator) on 2D (zero-flux and Dirichlet), (r,z)
    and 3D composite meshes, both closures: row sums V/dt (>= on Dirichlet rows), column
    sums of A - W zero (conservation as a matrix identity, insulated meshes); two_point
    also Jacobi diagonal = A_cc, symmetric, off-diagonals <= 0, positive definite; the
    preconditioner M^-1 symmetric and positive definite (Jacobi and multigrid);
(c) the insulated mode on the 2D, (r,z) and 3D composite meshes: sum V E conserved to
    round-off (pgen), both closures; two_point: the multigrid and Jacobi fields agree
    within the sum of their accumulated per-step solver bounds (the M-matrix bound;
    for quadratic the bound is not proven and the difference is only printed);
(d) spatial convergence against the continuum mode, with backward Euler's O(dt) error
    removed by Richardson extrapolation in time (2 E(dt/2) - E(dt), Richardson 1911,
    Phil. Trans. R. Soc. A 210, 307), dt ~ dx^2 so the O(dt^2) remainder is O(dx^4),
    N = 32 -> 64, 2D and (r,z): quadratic must show an order closer to the expected 2
    than to 1 (> 1.5, the ADR-0009/#287 midpoint convention; measured 2.11, 2.03);
    two_point only has to converge (measured 0.89, 0.90: first order, docs);
(e) the nonlinear front on a composite mesh, insulated, both closures: conservation with
    the floor energy included, E >= efloor, and for two_point the maximum principle;
(f) multigrid iteration scaling on the 2D composite mesh (two_point, PCG, 10 stiff
    steps, N = 32..128): fitted exponent p < 1/2 with Jacobi alongside at p > 1/2, the
    criterion of test_unit_fld_implicit_mg_cpu (a).  The composite V-cycle uses
    block-local transfers, and its counts grow slowly (A100, docs/verification.md);
(g) positivity at a fine/coarse face: a steep front (e_hi/e_lo = 1e6, dt = 100 dt_exp)
    crossing it in both directions, 2D and (r,z), floor 1e-14 (it fires only on E < 0):
    quadratic (limited) and two_point need no floor energy at all; quadratic_unlimited
    must go negative on the fine -> coarse crossings (the cases are sensitive: measured
    floor energy 2.2e-3 of the total in 2D, 2.7e-6 in (r,z), from the -1/5 weight of
    the quadratic ghost), and there the limiter must have switched ghosts; also with
    the cold side below the solver noise (e_lo = 1e-12) and with three Picard passes.

Oracle: Layer 1 -- analytic.
Exactness of the closures for linear fields (patch test, Irons & Razzaque 1972), the
M-matrix properties (Varga 1962) as in
test_unit_fld_implicit_cpu (h), conservation (flux form), and the continuum
Fourier/Bessel mode for (d) with the second-order claim of Johansen & Colella 1998.
"""

import math
import os

import numpy as np
import test_suite.testutils as testutils
from test_suite.unit_tests import test_unit_fld_implicit_cpu as base
from test_suite.unit_tests import test_unit_fld_implicit_mg_cpu as mgtest

DECK_SMR = os.path.join(testutils._repo_root(), "inputs", "unit_tests",
                        "fld_implicit_smr_test.athinput")
DECK_RZ_SMR = os.path.join(testutils._repo_root(), "inputs", "unit_tests",
                           "fld_implicit_rz_smr_test.athinput")
MG = ["problem/precond=mg"]
JAC = ["problem/precond=jacobi"]
QUAD = ["problem/cf_interp=quadratic"]
TWOPT = ["problem/cf_interp=two_point"]
QUADU = ["problem/cf_interp=quadratic_unlimited"]
CLOSURES = ((QUAD, "quadratic"), (TWOPT, "two_point"))
# refined region of one octant [0, 0.4]^3 (one root block of 8^3/4^3): 960 cells, small
# enough for the dense assembled-operator battery
OCT = ["refined_region1/x1min=0", "refined_region1/x1max=0.4",
       "refined_region1/x2min=0", "refined_region1/x2max=0.4",
       "refined_region1/x3min=0", "refined_region1/x3max=0.4"]


def test_fld_implicit_smr():
    run_dir = base.build(testutils.unit_build_dir(base.NAME + "_smr"))

    # (a) patch test
    strip2 = ["refined_region1/x2min=0", "refined_region1/x2max=1"]
    strip3 = strip2 + ["refined_region1/x3min=0", "refined_region1/x3max=1"]
    edge2 = ["refined_region1/x2min=0", "refined_region1/x2max=0.5"]
    patch = [
        (DECK_SMR, base.mesh_args(32, 8, 32, 8), QUAD, "2d box quadratic"),
        (DECK_SMR, base.mesh_args(16, 4, 16, 4, 16, 4), QUAD, "3d box quadratic"),
        (DECK_RZ_SMR, base.mesh_args(32, 8, 1, 1, 32, 8) + ["problem/patch_dir=3"], QUAD,
         "rz box quadratic"),
        (DECK_SMR, base.mesh_args(32, 8, 32, 8) + strip2, TWOPT, "2d strip two_point"),
        (DECK_RZ_SMR, base.mesh_args(32, 8, 1, 1, 32, 8)
         + ["refined_region1/x1max=1.0", "problem/patch_dir=3"], TWOPT,
         "rz strip two_point"),
        (DECK_SMR, base.mesh_args(16, 4, 16, 4, 16, 4) + strip3, TWOPT,
         "3d strip two_point"),
        # refined box on the physical x2 = 0 face: the x1-normal fine/coarse faces end on
        # it, so their tangential stencil is the one-sided (shifted) one
        (DECK_SMR, base.mesh_args(32, 8, 32, 8) + edge2 + ["problem/patch_dir=2"],
         QUAD, "2d box on the x2 face, x2-linear, quadratic"),
        (DECK_SMR, base.mesh_args(32, 8, 32, 8) + edge2 + ["problem/patch_dir=1"],
         QUAD, "2d box on the x2 face, x1-linear, quadratic"),
        (DECK_SMR, base.mesh_args(16, 4, 16, 4, 16, 4) + OCT + ["problem/patch_dir=2"],
         QUAD, "3d corner box, x2-linear, quadratic"),
    ]
    for deck, args, cf, label in patch:
        v = base.run(run_dir, deck, args + cf + ["problem/battery=patch"], "patch")
        print("patch", label, ": rows", v["patch_rows"], "err", v["patch_err"])
        assert v["multilevel"] == 1 and v["patch_rows"] > 0

    # (b) assembled operator on composite meshes
    op = ["problem/battery=operator", "problem/nsteps=5"]
    cases = [
        (DECK_SMR, base.mesh_args(16, 4, 16, 4), "smr2d"),
        (DECK_SMR, base.mesh_args(16, 4, 16, 4) + ["problem/esrc_front=0.3"],
         "smr2d dirichlet"),
        (DECK_RZ_SMR, base.mesh_args(16, 4, 1, 1, 16, 4), "smr rz axis"),
        (DECK_SMR, base.mesh_args(8, 4, 8, 4, 8, 4) + OCT, "smr3d octant"),
    ]
    for cf, cfl in CLOSURES:
        for deck, args, label in cases:
            for pc in (JAC, MG):
                v = base.run(run_dir, deck, args + op + pc + cf, "operator")
                assert v["quad_cf"] == (1 if cfl == "quadratic" else 0)
                print("operator", cfl, label, pc[0], {k: v[k] for k in (
                    "ncell", "sym_err", "rowsum_err", "colsum_err", "inv_w", "spd",
                    "precond_sym_err", "precond_spd")})
                if cfl == "quadratic":
                    # regression guard, not a bound (none is proven for this matrix):
                    # measured <= 1 + 1.3e-15; the stopping test's meaning (ADR-0001)
                    # rests on it staying near 1
                    assert v["inv_w"] <= 1.1, f"{label}: ||A^-1 W|| = {v['inv_w']}"

    # (c) insulated mode: conservation (pgen); two_point: multigrid == Jacobi within the
    # accumulated M-matrix bounds
    modes = [
        (DECK_SMR, base.mesh_args(64, 8, 64, 8), "mode", "smr2d"),
        (DECK_RZ_SMR, base.mesh_args(64, 8, 1, 1, 64, 8), "rz", "smr rz"),
        (DECK_SMR, base.mesh_args(32, 8, 32, 8, 32, 8), "mode", "smr3d"),
    ]
    for cf, cfl in CLOSURES:
        for deck, args, battery, label in modes:
            fields, sb, its = [], 0.0, []
            for pc in (MG, JAC):
                base.clear_dumps(run_dir)
                v = base.run(run_dir, deck, args + ["problem/nsteps=5",
                                                    "problem/dump=true"] + pc + cf,
                             battery)
                assert v["multilevel"] == 1
                fields.append(base.read_dump(run_dir))
                sb += v["sum_bound"]
                its.append(v["total_iters"])
            a, b = fields
            assert a.shape == b.shape and np.array_equal(a[:, :3], b[:, :3]), \
                "cell sets differ"
            diff = float(np.max(np.abs(a[:, 3] - b[:, 3])))
            print("mode", cfl, label, ": iters mg/jacobi", its, "max diff", diff,
                  "M-matrix bound", sb)
            assert math.isfinite(diff)
            if cfl == "two_point":
                assert diff <= sb, "multigrid and Jacobi fields differ"

    # (d) spatial convergence (Richardson in time, dt ~ dx^2)
    for cf, cfl in CLOSURES:
        for deck, mk, battery, label in (
                (DECK_SMR, lambda n: base.mesh_args(n, 8, n, 8), "mode", "smr2d"),
                (DECK_RZ_SMR, lambda n: base.mesh_args(n, 8, 1, 1, n, 8), "rz",
                 "smr rz")):
            errs = []
            for n in (32, 64):
                v = base.run(run_dir, deck, mk(n) + MG + cf + [
                    f"problem/nsteps={n*n//25}", "problem/richardson=true",
                    "problem/tol=1e-10"], battery)
                errs.append(v["err_cont"])
                print("  N", n, cfl, label, "interface ghosts", v["cf_ghosts"],
                      "switched to two-point", v["cf_switched"])
            p = math.log2(errs[0]/errs[1])
            print("convergence", cfl, label, "err_cont N=32,64:", errs, "order", p)
            assert errs[1] < errs[0], f"{cfl} {label}: the error does not fall with N"
            if cfl == "quadratic":
                assert p > 1.5, f"{label}: quadratic closure order {p} is not second"

    # (e) nonlinear front on a composite mesh, insulated (conservation with the floor
    # energy, E >= efloor, and for two_point the maximum principle, checked by the pgen)
    for cf, cfl in CLOSURES:
        v = base.run(run_dir, DECK_SMR, base.mesh_args(64, 8, 64, 8)
                     + ["problem/battery=front", "problem/esrc_front=-1"] + MG + cf,
                     "front")
        print("front", cfl, "smr2d insulated: iters", v["total_iters"])

    # (g) a steep front (e_hi/e_lo = 1e6) crossing a fine/coarse face, coarse -> fine
    # and fine -> coarse, in 2D and (r,z), with the floor far below the cold state
    # (1e-14), so it fires only on a negative E.  E >= 0 is the physical bound; the
    # quadratic closure without the limiter breaks it on the fine -> coarse crossing
    # (asserted, so the case does provoke it), the limited one and two_point must not
    # need the floor at all, and the limiter must settle within its re-solve cap.
    fr = ["problem/battery=front", "problem/esrc_front=-1", "problem/e_lo=1e-6",
          "problem/fld_efloor=1e-14", "problem/dt_fac=100", "problem/nsteps=10"] + MG
    # (label, deck, mesh, x_front, extra args, the unlimited closure goes negative)
    m2, mrz = base.mesh_args(64, 8, 64, 8), base.mesh_args(64, 8, 1, 1, 64, 8)
    crossings = [
        ("2d coarse->fine", DECK_SMR, m2, "0.24", [], False),
        ("2d fine->coarse", DECK_SMR, m2, "0.74", [], True),
        ("rz fine->coarse", DECK_RZ_SMR, mrz, "0.45", [], True),
        ("rz coarse->fine", DECK_RZ_SMR, mrz, "0.55", [], False),
        # cold side below the solver noise (e_lo = 1e-12 < tol e_hi = 1e-10)
        ("2d fine->coarse cold", DECK_SMR, m2, "0.74", ["problem/e_lo=1e-12"], True),
        # three Picard passes: the marks only tighten within the step (the re-linearised
        # unlimited closure stays positive here, measured; this case guards the limiter
        # path under Picard, not its sensitivity)
        ("2d fine->coarse picard", DECK_SMR, m2, "0.74",
         ["problem/npicard=3", "problem/picard_tol=0"], False),
    ]
    resolves = 0
    for label, deck, args, xf, extra, neg in crossings:
        for cf, cfl in ((QUADU, "quadratic_unlimited"),) + CLOSURES:
            if cfl == "two_point" and "cold" in label:
                # e_lo below the solver bound: the pgen's maximum-principle check does not
                # bind there (it refuses such a case), and the M-matrix needs no test
                continue
            v = base.run(run_dir, deck, args + fr + cf + extra
                         + [f"problem/x_front={xf}"], "front")
            print("crossing", label, cfl, ": emin", v["emin"], "floor energy",
                  v["floor_injected"], "ghosts", v["cf_ghosts"], "switched",
                  v["cf_switched"], "re-solves", v["cf_resolves"], "floored at",
                  v["floor_at"])
            if cfl == "quadratic_unlimited":
                # sensitivity: where marked, the case does drive the unlimited closure
                # negative, so the checks below are not passed trivially
                if neg:
                    assert v["floor_injected"] > 0.0, \
                        f"{label}: the unlimited closure no longer goes negative"
            else:
                if neg and cfl == "quadratic":
                    assert v["cf_switched"] > 0, f"{label}: the limiter did nothing"
                if cfl == "quadratic":
                    resolves += v["cf_resolves"]
                if "picard" in label:
                    assert v["picard_passes"] == 3, \
                        f"{label}: {v['picard_passes']} Picard passes"
                assert v["floor_injected"] == 0.0, \
                    f"{cfl} {label}: E went negative (floor energy " \
                    f"{v['floor_injected']})"
                assert v["cf_unsettled"] == 0, f"{label}: limiter did not settle"
    # coverage: the re-check on the solution must have forced re-solves somewhere (the
    # re-solve path reuses the preconditioner), measured 4 + 2 in the 2D/(r,z) cases
    assert resolves > 0, "no crossing case exercised the limiter re-solve"

    # (f) multigrid on the composite mesh (two_point, PCG): iteration exponent below 1/2
    # (the midpoint of the Jacobi-PCG and multigrid predictions, as
    # test_unit_fld_implicit_mg_cpu (a)), Jacobi alongside above 1/2
    ns = (32, 64, 128)
    meshes = [base.mesh_args(n, 8, n, 8) + TWOPT for n in ns]
    it_mg = mgtest.scaling(run_dir, DECK_SMR, meshes, "mode", MG, 1e-8)
    it_jac = mgtest.scaling(run_dir, DECK_SMR, meshes, "mode", JAC, 1e-8)
    p_mg, p_jac = mgtest.slope(ns, it_mg), mgtest.slope(ns, it_jac)
    print("smr2d N", ns, "mg iters", it_mg, "p", p_mg, "| jacobi", it_jac, "p", p_jac)
    assert p_jac > 0.5, f"composite Jacobi-PCG scaling p={p_jac} shows no N growth"
    assert p_mg < 0.5, f"composite multigrid iterations grow with resolution: p={p_mg}"

"""
Implicit (backward-Euler, matrix-free PCG) grey FLD step (#330 stage 1, ADR-0001
addendum "implicit (backward-Euler) grey FLD backend").

Builds src/pgen/unit_tests/fld_implicit_test.cpp once and runs its batteries with
command-line overrides.  The pgen self-checks every run (exit 0 = its checks passed) and
writes ``key value`` lines to fld_implicit_<battery>.out, which this wrapper reads for the
order fits:

* mode (Cartesian, insulated cosine mode in the optically thick limit, D = c/(3 chi)).
  Binding in the pgen: N backward-Euler steps equal the closed form
  (1 - lambda_h dt)^-N within the bound the solver tolerance implies (lambda_h the
  discrete Neumann-Laplacian eigenvalue of the DCT-II mode), and sum V E is conserved to
  round-off.  Binding here: (a) temporal order against the semi-discrete solution
  exp(lambda_h T) at fixed grid, dt halved twice: first order; (b) spatial order against
  the continuum exp(-D k^2 T) with dt proportional to dx^2: second order, in 1D (one
  block) and 2D (2x2 MeshBlocks, so the per-matvec block exchange is in the loop);
  (c) one block vs four blocks on one rank give the same field within the solver bound.
* rz (cylindrical (r,z), insulated Bessel-cosine mode J0(j11 r/R) cos(kz z)): spatial
  order against the continuum, second order; conservation (pgen).
* front (steep nonlinear front: Larsen limiter in the streaming band, LF on, per-cell chi
  over three decades, dt = 1e4 dt_exp): the discrete maximum principle of the M-matrix
  system and, insulated, conservation to round-off (pgen); also with 3 Picard passes.
* explicit (the same front with a Dirichlet wall, BE against an RKL2 reference of the
  explicit operator with steps <= 20 dt_exp): the L1 difference falls at first order as
  dt halves (the BE truncation error), i.e. the implicit step converges to the explicit
  operator's solution.  Also at dt = 8e3-3e4 dt_exp with the limiter iterated to
  convergence (Picard, picard_tol = 1e-6): still first order, so the nonlinear BE step
  converges to the explicit solution at the large dt the implicit path is for.
* operator (the assembled matrix, column by column from the matrix-free product, on small
  meshes: Cartesian 1D/2D/3D, (r,z) on and off the axis, (r,phi), (r,phi,z); zero-flux
  and Dirichlet walls; several MeshBlocks): the Jacobi diagonal equals A_ii, A is
  symmetric with off-diagonals <= 0 and row sums V/dt (> V/dt exactly on the inner-x1
  wall cells), and positive definite (Cholesky); the solver's flux divergence at the lag
  state equals the explicit operator's OperatorAction (same K_f and wall ghosts); a
  uniform state with matching Dirichlet data stays fixed (pgen checks, all to stated
  round-off or tolerance bounds, Higham 2002 lemma 3.1).

Gates: an observed order p must lie closer to the expected order than to the
neighbouring one, i.e. 0.5 < p < 1.5 for first order and p > 1.5 for second order (the
midpoint convention of the ADR-0009 addendum, #287).

Oracle: Layer 1 -- analytic.  Closed-form backward-Euler amplification of an exact
discrete eigenvector (DCT-II eigenvectors of the Neumann three-point Laplacian: Strang
1999, SIAM Rev. 41, 135); continuum eigenmode decay exp(-D k^2 t) (Cartesian) and
exp(-D (j11^2/R^2 + kz^2) t) (cylinder; J0, j11 = 3.8317...: Abramowitz & Stegun 1964,
9.1.10, table 9.5); conservation identity of the flux-form update; discrete maximum
principle of a diagonally dominant M-matrix (Varga 1962, Matrix Iterative Analysis,
ch. 3); first-order convergence of backward Euler (Hairer & Wanner 1996, Solving ODEs II,
IV.3) toward the RKL2 solution of the same semi-discrete operator (Meyer, Balsara &
Aslam 2014).  Solver-tolerance bounds: with W = V/dt, ||(W^-1 A)^-1||_inf <= 1 for this
strictly diagonally dominant matrix (Varah 1975, Linear Algebra Appl. 11, 3), so the
scaled stopping test bounds the max-norm error per step by 2 tol S, plus round-off
<= 64 eps (kappa + 1) S (gamma_n of Higham 2002, lemma 3.1; derivation in the pgen header)
with the Gershgorin bound on kappa (Golub & Van Loan 2013, thm 7.2.1).
"""

import math
import os
import subprocess

import numpy as np
import test_suite.testutils as testutils

NAME = "fld_implicit_test"
DECK = os.path.join(testutils._repo_root(), "inputs", "unit_tests", NAME + ".athinput")
DECK_RZ = os.path.join(testutils._repo_root(), "inputs", "unit_tests",
                       "fld_implicit_rz_test.athinput")


def build(build_dir, flags=None):
    """Configure + build the unit-test binary; return the run directory."""
    flags = flags or []
    cwd = os.getcwd()
    try:
        os.chdir(testutils._repo_root())
        assert testutils.run_command(
            ["cmake"] + flags + ["-D", f"PROBLEM=unit_tests/{NAME}", "-B", build_dir]
        ), "cmake failed"
        os.chdir(os.path.join(build_dir, "src"))
        assert testutils.run_command(["make", "-j", f"{os.cpu_count()}"]), "build failed"
    finally:
        os.chdir(cwd)
    return os.path.join(build_dir, "src")


def run(run_dir, deck, args, battery, mpi_ranks=0):
    """Run one battery; assert the pgen's self-checks passed; return its key/values."""
    cwd = os.getcwd()
    out = os.path.join(run_dir, f"fld_implicit_{battery}.out")
    try:
        os.chdir(run_dir)
        if os.path.exists(out):
            os.remove(out)
        cmd = ["./athena", "-i", deck] + args
        if mpi_ranks > 0:
            cmd = ["mpirun", "-np", str(mpi_ranks)] + cmd
        assert testutils.run_command(cmd), f"{battery} {args}: a pgen check failed"
    finally:
        os.chdir(cwd)
    vals = {}
    with open(out) as f:
        for line in f:
            k, v = line.split()
            try:
                vals[k] = float(v)
            except ValueError:
                vals[k] = v
    return vals


def run_nan(run_dir, mpi_ranks=0):
    """A NaN cell must stop the step with the solver's fatal non-finite error."""
    cmd = ["./athena", "-i", DECK, "problem/battery=nan"] + mesh_args(64, 32, 64, 32)
    if mpi_ranks > 0:
        cmd = ["mpirun", "-np", str(mpi_ranks)] + cmd
    res = subprocess.run(cmd, cwd=run_dir, capture_output=True, text=True)
    out = res.stdout + res.stderr
    print("nan battery: return code", res.returncode)
    assert "MAXREDUCE_NAN_INF" in out, "a NaN was lost in the solver's max reductions"
    assert res.returncode != 0 and \
        "face conductances are negative or non-finite" in out, \
        "a NaN in the state was not stopped by the implicit step"


def read_dump(run_dir):
    """Merge fld_implicit_field.<rank>.dat; rows sorted by (x3, x2, x1)."""
    rows = []
    for fn in sorted(os.listdir(run_dir)):
        if fn.startswith("fld_implicit_field.") and fn.endswith(".dat"):
            rows.append(np.loadtxt(os.path.join(run_dir, fn), ndmin=2))
    a = np.vstack(rows)
    return a[np.lexsort((a[:, 0], a[:, 1], a[:, 2]))]


def clear_dumps(run_dir):
    for fn in os.listdir(run_dir):
        if fn.startswith("fld_implicit_field."):
            os.remove(os.path.join(run_dir, fn))


def order(e_coarse, e_fine, ratio=2.0):
    return math.log(e_coarse / e_fine) / math.log(ratio)


def mesh_args(n1, b1, n2=1, b2=1, n3=1, b3=1):
    return [f"mesh/nx1={n1}", f"meshblock/nx1={b1}", f"mesh/nx2={n2}",
            f"meshblock/nx2={b2}", f"mesh/nx3={n3}", f"meshblock/nx3={b3}"]


# (deck, overrides, label) of the assembled-operator battery: several geometries and walls
OPERATOR_CASES = [
    (DECK, mesh_args(32, 16), "cart1d"),
    (DECK, mesh_args(32, 16) + ["problem/esrc_front=1"], "cart1d dirichlet"),
    (DECK, mesh_args(16, 8, 16, 8) + ["problem/esrc_front=0.3"], "cart2d dirichlet"),
    (DECK, mesh_args(8, 4, 8, 4, 8, 4) + ["problem/esrc_front=1"],
     "cart3d dirichlet"),
    (DECK_RZ, mesh_args(16, 8, 1, 1, 16, 8), "rz axis"),
    (DECK_RZ, mesh_args(16, 8, 1, 1, 16, 8) + [
        "mesh/x1min=0.5", "mesh/x1max=1.5", "mesh/ix1_bc=outflow",
        "problem/esrc_front=1"], "rz offaxis dirichlet"),
    (DECK_RZ, mesh_args(16, 8, 8, 4, 1, 1) + [
        "mesh/x1min=0.5", "mesh/x1max=1.5", "mesh/ix1_bc=outflow",
        "mesh/x2min=0.0", "mesh/x2max=1.5707963267948966"], "rphi wedge"),
    (DECK_RZ, mesh_args(8, 4, 8, 4, 8, 4) + [
        "mesh/x2min=0.0", "mesh/x2max=1.5707963267948966"], "rphiz axis"),
]


def test_fld_implicit():
    run_dir = build(testutils.unit_build_dir(NAME))

    # (a) temporal order, 1D, fixed grid: error vs the semi-discrete solution
    errs = []
    for ns in (10, 20, 40):
        v = run(run_dir, DECK, mesh_args(128, 128) + [f"problem/nsteps={ns}"], "mode")
        errs.append(v["err_semi"])
    p_t = [order(errs[i], errs[i + 1]) for i in range(2)]
    print("mode1d temporal: err_semi", errs, "orders", p_t)
    assert all(0.5 < p < 1.5 for p in p_t), f"BE temporal order {p_t} is not first"

    # (b) spatial order, dt ~ dx^2: 1D one block, 2D 2x2 blocks
    for dim in (1, 2):
        errs = []
        for n in (32, 64, 128):
            ns = 4 * (n // 32) ** 2
            if dim == 1:
                args = mesh_args(n, n)
            else:
                args = mesh_args(n, n // 2, n, n // 2)
            v = run(run_dir, DECK, args + [f"problem/nsteps={ns}"], "mode")
            errs.append(v["err_cont"])
        p_x = [order(errs[i], errs[i + 1]) for i in range(2)]
        print(f"mode{dim}d spatial: err_cont", errs, "orders", p_x)
        assert all(p > 1.5 for p in p_x), f"{dim}D spatial order {p_x} is not second"

    # (c) one block vs four blocks (one rank): same solution within the solver bound
    # (each run is within its accumulated per-step bound sum_bound of the exact BE field)
    fields, sb = [], 0.0
    for b in (128, 32):
        clear_dumps(run_dir)
        v = run(run_dir, DECK,
                mesh_args(128, b) + ["problem/nsteps=10", "problem/dump=true"], "mode")
        fields.append(read_dump(run_dir)[:, 3])
        sb += v["sum_bound"]
    diff = np.max(np.abs(fields[0] - fields[1]))
    print("1 vs 4 blocks: max diff", diff, "bound", sb)
    assert diff <= sb, f"block decomposition changes the solution: {diff} > {sb}"

    # (d) cylindrical (r,z) spatial order
    errs = []
    for n in (16, 32, 64):
        ns = 4 * (n // 16) ** 2
        args = [f"mesh/nx1={n}", f"mesh/nx3={n}", f"meshblock/nx1={n}",
                f"meshblock/nx3={n}", f"problem/nsteps={ns}"]
        v = run(run_dir, DECK_RZ, args, "rz")
        errs.append(v["l1_cont"])
    p_rz = [order(errs[i], errs[i + 1]) for i in range(2)]
    print("rz spatial: l1_cont", errs, "orders", p_rz)
    assert all(p > 1.5 for p in p_rz), f"(r,z) spatial order {p_rz} is not second"

    # (e) nonlinear front at dt = 1e4 dt_exp: max principle + conservation (pgen checks)
    for extra in (["problem/esrc_front=-1"], ["problem/esrc_front=1"],
                  ["problem/esrc_front=-1", "problem/npicard=3"],
                  ["problem/esrc_front=1", "problem/npicard=200",
                   "problem/picard_tol=1e-6"]):
        v = run(run_dir, DECK, mesh_args(256, 64) + ["problem/battery=front"] + extra,
                "front")
        print("front", extra, {k: v[k] for k in (
            "emin", "emax", "mp_bound", "slack_lo", "slack_hi", "cons")})

    # (f) convergence to the explicit operator (RKL2) as dt -> 0
    # The finest run also measures the reference's own error: the gap to an RKL2 run at
    # half the step is (1 - 2^-p) of the reference error, so the error is <= 2x the gap
    # for any order p >= 1.  Requiring the gap <= 1% of the smallest BE difference keeps
    # the reference error <= 2%, which moves an observed order by < log2(1.02/0.98)
    # = 0.06.  The reference does not depend on nsteps, so one check covers (g) too.
    l1 = []
    for ns in (128, 256, 512):
        v = run(run_dir, DECK, mesh_args(256, 256) + [
            "problem/battery=explicit", "problem/esrc_front=1", f"problem/nsteps={ns}",
            f"problem/ref_check={'true' if ns == 512 else 'false'}"], "explicit")
        l1.append(v["l1_vs_rkl2"])
    p_e = [order(l1[i], l1[i + 1]) for i in range(2)]
    print("explicit: l1_vs_rkl2", l1, "orders", p_e, "ref error", v["l1_ref_halfstep"])
    ref_gap = v["l1_ref_halfstep"]
    assert ref_gap <= 0.01 * min(l1), "RKL2 reference not converged"
    assert l1[0] > l1[1] > l1[2], "BE does not approach the RKL2 solution as dt halves"
    assert all(0.5 < p < 1.5 for p in p_e), f"BE -> RKL2 order {p_e} is not first"

    # (g) the same at dt = 8e3-3e4 dt_exp, limiter iterated to convergence (Picard)
    l1 = []
    for ns in (8, 16, 32):
        v = run(run_dir, DECK, mesh_args(256, 256) + [
            "problem/battery=explicit", "problem/esrc_front=1", f"problem/nsteps={ns}",
            "problem/npicard=200", "problem/picard_tol=1e-6"], "explicit")
        l1.append(v["l1_vs_rkl2"])
        print("explicit picard", ns, "dt/dt_exp", v["dt_over_dtexp"], "passes",
              v["max_picard_passes"])
    p_p = [order(l1[i], l1[i + 1]) for i in range(2)]
    print("explicit picard: l1_vs_rkl2", l1, "orders", p_p)
    assert ref_gap <= 0.01 * min(l1), "RKL2 reference not converged"
    assert l1[0] > l1[1] > l1[2], "Picard BE does not approach the RKL2 solution"
    assert all(0.5 < p < 1.5 for p in p_p), f"Picard BE -> RKL2 order {p_p} is not first"

    # (j) an ACCEPTED unconverged Picard step (fld_implicit_picard_fail = accept, #330
    # stage 4): 3 passes where convergence needs 43-55 ((g)).  It must be counted, keep
    # the insulated front's conservation and positivity checks (pgen, front battery), and
    # be no less accurate against the RKL2 reference than the published linearly implicit
    # (lagged, one-pass) step at the same dt (Turner & Stone 2001): the stated bound.
    acc = ["problem/npicard=3", "problem/picard_tol=1e-6", "problem/picard_accept=true"]
    v = run(run_dir, DECK, mesh_args(256, 64) + ["problem/battery=front",
                                                 "problem/esrc_front=-1"] + acc, "front")
    print("accepted front: unconverged", v["picard_unconverged"], "max change",
          v["max_unconverged_dpicard"], "cons", v["cons"], "bound", v["cons_bound"])
    assert v["picard_unconverged"] > 0, "the accept case did not leave Picard unconverged"
    assert v["cons"] <= v["cons_bound"]
    l1 = {}
    conv = ["problem/npicard=200", "problem/picard_tol=1e-6"]
    for label, extra in (("lagged", []), ("accepted", acc), ("converged", conv)):
        v = run(run_dir, DECK, mesh_args(256, 256) + [
            "problem/battery=explicit", "problem/esrc_front=1",
            "problem/nsteps=8"] + extra, "explicit")
        l1[label] = v["l1_vs_rkl2"]
        if label == "accepted":
            assert v["picard_unconverged"] > 0, "accepted case converged: not a test"
    print("ns 8 l1_vs_rkl2:", l1)
    assert l1["accepted"] <= l1["lagged"], \
        "the accepted Picard step is less accurate than the lagged step"

    # (i) a NaN in the state is fatal (not reported as converged)
    run_nan(run_dir)

    # (h) assembled operator checks (pgen), several geometries and walls
    op = ["problem/battery=operator", "problem/nsteps=5"]
    for deck, args, label in OPERATOR_CASES:
        v = run(run_dir, deck, args + op, "operator")
        print("operator", label, {k: v[k] for k in (
            "ncell", "diag_err", "sym_err", "offdiag_max", "rowsum_err", "dirichlet_rows",
            "dirichlet_rows_expect", "wall_mismatch", "explicit_consistency",
            "uniform_dev",
            "uniform_bound")})

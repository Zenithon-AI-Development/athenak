"""
Backward-Euler grey FLD (``<mhd> fld_implicit``) through the MHD wiring on 4 MPI ranks
(#330 stage 4): the cases of test_verify_fld_implicit_marshak_cpu (analytic Marshak
wave on four blocks with the first-order dt convergence, static SMR, dynamic AMR with
load balancing across ranks), and the 4-rank Marshak L1 errors equal the 1-rank ones to
within n_steps 2 (2 tol + picard_tol) S / contrast (S = e_source = 1, contrast 0.9).
Per step, each run's field is within 2 tol S of the backward-Euler solution for its last
lag state (the linear solve; tol_raised = 0 is asserted, so tol is the tolerance in
force), and that lag state is within picard_tol S of the Picard fixed point if the
iteration contracts by at most 1/2 per pass (the remaining error is then at most the last
change; an assumption, not a proof, so this part of the threshold is a regression
tolerance).  Summing over steps uses the max-norm non-expansiveness of a BE step with
frozen K (Varah 1975), which holds only approximately when K depends on the state.  A
decomposition error (a wrong exchange or reduction) moves L1 by the scheme's own error,
~1e-3, far above this threshold (<= 4e-5 for n = 80).

Oracle: Layer 1 -- analytic.
As test_verify_fld_implicit_marshak_cpu (erfc Marshak wave; backward-Euler first order;
conservation under a conservative regrid).

Auto-collected by run_test_suite.py under --mpicpu (module name contains ``_mpicpu``).
"""

# Modules
import test_suite.unit_tests.test_verify_fld_implicit_marshak_cpu as base

MPI = ["-D", "Athena_ENABLE_MPI=ON"]
NRANKS = 4
TOL = 1.0e-8          # mhd/fld_implicit_tol default (tol_raised = 0 asserted)
CONTRAST = 0.9        # e_source - e_floor in the deck


def test_fld_implicit_marshak_mpi():
    serial, ptol = base.marshak_implicit(base.build(base.MARSHAK, "_imp"))
    run_dir = base.build(base.MARSHAK, "_imp_mpi", MPI)
    ranks, ptol4 = base.marshak_implicit(run_dir, NRANKS)
    for n, a, b, p1, p4 in zip((20, 40, 80), serial, ranks, ptol, ptol4):
        bound = n*2.0*(2.0*TOL + max(p1, p4))/CONTRAST
        print(f"n_super {n}: L1 1 rank {a:.10e}, {NRANKS} ranks {b:.10e}, "
              f"|diff| {abs(a - b):.2e} (bound {bound:.1e})")
        assert abs(a - b) <= bound, "the decomposition changed the implicit solution"
    base.regrid_implicit(base.build(base.REGRID, "_imp_mpi", MPI), NRANKS)

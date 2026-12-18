"""
Backward-Euler grey FLD (``<mhd> fld_implicit``) through the MHD wiring on 4 MPI ranks
(#330 stage 4): the cases of test_verify_fld_implicit_marshak_cpu (analytic Marshak
wave on four blocks with the first-order dt convergence, static SMR, dynamic AMR with
load balancing across ranks), and the 4-rank Marshak L1 errors equal the 1-rank ones to
within the solver bound n_steps 2 tol S / contrast (each step's field is within 2 tol S
of the exact BE solution whatever the decomposition; S = e_source = 1, contrast 0.9).

Oracle: Layer 1 -- analytic.
As test_verify_fld_implicit_marshak_cpu (erfc Marshak wave; backward-Euler first order;
conservation under a conservative regrid).

Auto-collected by run_test_suite.py under --mpicpu (module name contains ``_mpicpu``).
"""

# Modules
import test_suite.unit_tests.test_verify_fld_implicit_marshak_cpu as base

MPI = ["-D", "Athena_ENABLE_MPI=ON"]
NRANKS = 4
TOL = 1.0e-8          # mhd/fld_implicit_tol default
CONTRAST = 0.9        # e_source - e_floor in the deck


def test_fld_implicit_marshak_mpi():
    serial = base.marshak_implicit(base.build(base.MARSHAK, "_imp"))
    run_dir = base.build(base.MARSHAK, "_imp_mpi", MPI)
    ranks = base.marshak_implicit(run_dir, NRANKS)
    for n, a, b in zip((20, 40, 80), serial, ranks):
        bound = n*2.0*TOL/CONTRAST
        print(f"n_super {n}: L1 1 rank {a:.10e}, {NRANKS} ranks {b:.10e}, "
              f"|diff| {abs(a - b):.2e} (bound {bound:.1e})")
        assert abs(a - b) <= bound, "the decomposition changed the implicit solution"
    base.regrid_implicit(base.build(base.REGRID, "_imp_mpi", MPI), NRANKS)

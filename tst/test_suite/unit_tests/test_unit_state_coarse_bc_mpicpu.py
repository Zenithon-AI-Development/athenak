"""
MHD state ghosts at physical faces on SMR, 4 ranks (#409).

The MPI companion of test_unit_state_coarse_bc_cpu: the same pgen and decks (MHD 2D,
3D, nghost = 4; Hydro 2D, 3D) on 4 MPI ranks, so the exchange that fills the source
cells of the coarse BC, and the prolongation, cross ranks.  Failures are MPI-reduced in
the pgen.

Oracle: Layer 1 -- analytic.  Same as test_unit_state_coarse_bc_cpu: closed-form linear
and uniform fields, the outflow BC on the coarse level before and on the fine level after
the prolongation (Stone et al. 2020, ApJS 249, 4) and min-mod prolongation (van Leer
1979, JCP 32, 101), to 1e-13.
Auto-collected by run_test_suite.py under --mpicpu (module name contains ``_mpicpu``).
"""

import pytest

from test_suite.unit_tests.test_unit_state_coarse_bc_cpu import CASES, IDS, run


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_state_coarse_bc_mpi(case):
    run(case, nranks=4)

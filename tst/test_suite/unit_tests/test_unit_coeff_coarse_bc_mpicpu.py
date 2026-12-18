"""
Coarse ghosts at physical faces for the per-cell coefficient fields on SMR, 4 ranks.

The MPI companion of test_unit_coeff_coarse_bc_cpu (#413): the same pgen and deck (2D
and 3D) on 4 MPI ranks, so the exchange and the prolongation cross ranks.  Failures are
MPI-reduced in the pgen.

Oracle: Layer 1 -- analytic.  Same as test_unit_coeff_coarse_bc_cpu: closed-form linear
field, exact restriction at the coarse centre, min-mod prolongation (van Leer 1979, JCP
32, 101), to 1e-13.
Auto-collected by run_test_suite.py under --mpicpu (module name contains ``_mpicpu``).
"""

import pytest

from test_suite.unit_tests.test_unit_coeff_coarse_bc_cpu import CASES, IDS, run


@pytest.mark.parametrize("args", CASES, ids=IDS)
def test_coeff_coarse_bc_mpi(args):
    run(args, nranks=4)

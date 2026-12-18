"""
Coarse ghosts at physical faces for the explicit parabolic operators on SMR, 4 ranks.

The MPI companion of test_unit_parabolic_coarse_bc_cpu (#396, #411): the same pgen and
deck (2D and 3D, SMR and uniform) on 4 MPI ranks, so the exchange that fills the source
cells of the coarse BC and of the fine corner ghosts, and the prolongation, cross ranks.
Failures are MPI-reduced in the pgen.

Oracle: Layer 1 -- analytic.  Same as test_unit_parabolic_coarse_bc_cpu: closed-form
linear field, coarse-level BC rules (Stone et al. 2020, ApJS 249, 4) and min-mod
prolongation (van Leer 1979, JCP 32, 101), to 1e-13.
Auto-collected by run_test_suite.py under --mpicpu (module name contains ``_mpicpu``).
"""

import pytest

from test_suite.unit_tests.test_unit_parabolic_coarse_bc_cpu import CASES, IDS, run


@pytest.mark.parametrize("args", CASES, ids=IDS)
def test_parabolic_coarse_bc_mpi(args):
    run(args, nranks=4)

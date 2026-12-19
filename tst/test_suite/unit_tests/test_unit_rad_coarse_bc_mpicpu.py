"""
Radiation intensity ghosts at physical faces on SMR, on 4 MPI ranks (#432).

The checks of test_unit_rad_coarse_bc_cpu.py (2D, 3D, 2D with nghost = 4) with the
MeshBlocks spread over 4 ranks, so the coarse buffers and the neighbour ghosts come
through MPI.

Oracle: Layer 1 -- analytic.  As test_unit_rad_coarse_bc_cpu.py: closed-form linear
field, outflow BC on the coarse level before the prolongation and on the fine level
after it (Stone et al. 2020, ApJS 249, 4), min-mod prolongation (van Leer 1979), to 1e-13.
"""

import pytest

from test_suite.unit_tests import test_unit_rad_coarse_bc_cpu as cpu


@pytest.mark.parametrize("args", cpu.CASES, ids=cpu.IDS)
def test_rad_coarse_bc_mpi(args):
    cpu.run(args, nranks=4)

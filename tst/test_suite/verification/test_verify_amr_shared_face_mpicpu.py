"""
Cartesian 2D and 3D AMR shared faces on 4 MPI ranks (#363, #374, #375).

The MPI companion of test_verify_amr_shared_face_cpu: the same runs on 4 ranks, so a
block refined next to an existing same-level fine block often has that neighbour on
another rank and MeshRefinement::SyncSharedFacesOfNewBlocks fetches the neighbour's
copy over MPI.  The history reduction sums each column over ranks: nmb and mass are
global sums and a summed per-rank maximum is an upper bound of the global maximum, so
the gates of the serial test stay valid.  The test also asserts that some shared faces
were fetched over MPI (end-of-run statistics), so the MPI path really ran; with three
levels also that restricted faces of finer new neighbours came over MPI (#375).

Oracle: Layer 1 -- analytic.  Same as test_verify_amr_shared_face_cpu: div(B) = 0 of
constrained transport (Toth & Roe 2002, JCP 180, 736) in active and face-ghost cells
(< 1e-10) and exact mass conservation in a periodic box (< 1e-12).
"""

# Modules
import pytest
from test_suite.verification.test_verify_amr_shared_face_cpu import run_case

NRANKS = 4


@pytest.mark.parametrize("name", ["2d", "3d", "2d_aspect", "3d_aspect", "2d_l3", "3d_l3"])
def test_verify_amr_shared_face_mpi(name):
    run_case(name, nranks=NRANKS)

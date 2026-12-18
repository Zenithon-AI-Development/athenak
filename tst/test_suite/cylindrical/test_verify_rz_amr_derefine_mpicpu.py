"""
(r,z) AMR refine-then-DEREFINE on 4 MPI ranks (#363; four levels #375).

The MPI companion of test_verify_rz_amr_derefine_cpu: the same deck on 4 ranks, so a
block refined next to an existing same-level fine block often has that neighbour on
another rank, and MeshRefinement::SyncSharedFacesOfNewBlocks must fetch the
neighbour's copy of the shared faces over MPI.  The history reduction sums the per-rank
columns: nmb and mass are global sums, and a summed per-rank maximum (div(B) active and
ghost, B_phi copy difference) is an upper bound of the global maximum, so the gates of
the serial test stay valid.  The test also asserts that some shared faces were fetched
over MPI (end-of-run statistics), so the MPI path really ran; with four levels also that
restricted faces of finer new neighbours came over MPI (#375).

Oracle: Layer 1 -- analytic.  Same as test_verify_rz_amr_derefine_cpu: the FV identity
div(B) = 0 with cylindrical face areas (Toth & Roe 2002, JCP 180, 736) in active and
ghost cells (< 1e-10) and exact mass conservation in the closed domain (< 1e-12).
"""

# Modules
import pytest
from test_suite.cylindrical.test_verify_rz_amr_derefine_cpu import run_derefine

NRANKS = 4


@pytest.mark.parametrize("nlev", [2, 4])
def test_verify_rz_amr_derefine_mpi(nlev):
    """Refine + de-refine (r,z) loop on 4 ranks: div(B) and mass at round-off."""
    run_derefine(nranks=NRANKS, nlev=nlev)

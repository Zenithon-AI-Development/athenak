"""
Derived-variable outputs stay correct and in bounds when an AMR regrid raises the
number of MeshBlocks on a rank (#430).

The derived variables of src/outputs/derived_variables.cpp (temperature, vorticity,
current, curvature, |B|, div(B), ...) allocated their array only on first use, with
the MeshBlock count of that time.  After a regrid that raised nmb_thispack the kernels
wrote past the end of the array and LoadOutputData read past it.  The array is now
reallocated whenever its MeshBlock count differs from the rank's.

Run (4 MPI ranks, see derived_amr_common.py; the regrid moves blocks between ranks and
raises the count on some of them): the amr_field_loop pgen built with Kokkos bounds
checking (an out-of-range View index aborts), 2D field loop + density blob with a
density-slope AMR criterion to t = 0.6, binary dumps of mhd_bcc and the derived mhd_bmag
every 0.05. Binding: the run exits 0; the MeshBlock count rises after the first dump (so
the regrid that triggers the bug happened); in every dump and every cell the derived |B|
equals sqrt(bcc1^2 + bcc2^2 + bcc3^2) of the bcc dump at the same time, to the output
rounding: relative to max|B|, at most 2^-22 = 4u (u = 2^-24, the float32 unit roundoff;
the stored |B| and the stored components are each rounded once, <= 2u; Real is double).
Red before #430: the bounds-checked run aborts at the first derived output after the
count rises.

Oracle: Layer 1 -- analytic.  The definition |B| = (B_x^2 + B_y^2 + B_z^2)^(1/2)
evaluated from the independently dumped cell-centred field; the gate is the IEEE
single-precision rounding of the two dumps (Higham 2002, sec. 2.2).
"""

from test_suite.unit_tests import derived_amr_common as common

TOL = 2.0**-22


def test_derived_amr_regrid_mpi():
    worst = common.run_and_check(nranks=4)
    assert worst <= TOL, f"derived |B| differs from |B| by {worst:.3e} > {TOL:.3e}"

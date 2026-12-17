"""
Dynamic-AMR staleness gate for the per-cell operator COEFFICIENT fields (#266): the resb
diffusivity eta_resb (#207, resb_eta_local) and the grey FLD extinction fld_chi_cell
(#204, fld_opacity_local).

Both fields are derived from the conserved state, so they are deliberately NOT packed
through the AMR regrid; instead each is rebuilt from u0 (ghosts included) immediately
before every operator super-step, and the regrid refreshes u0's ghosts right after it
moves blocks.  The pgen runs a real tabulated_3t (Al IONMIX) gas with smooth rho and Te
variation through refine-then-derefine cycles and, at EVERY AMR check, compares the
stored fields with a fresh recomputation from the current state on every block and
active cell (ghosts are checked for finiteness through the NaN poison).

Oracle: Layer 2 -- self-consistency.
A coefficient field that is current equals eta(rho,Te) /
chi(rho,Te) of the current state to round-off; one carried over from the pre-regrid
block layout, missing on a new block, or built from stale ghosts differs at O(1)
because rho and Te vary across the refined blocks.  The physics of eta and chi is
anchored by test_unit_resb_eta_local_cpu and test_unit_fld_local_opacity_refresh_cpu.
"""

import os

import test_suite.testutils as testutils

NAME = "local_coeff_regrid_test"


def test_run():
    """Build + run the coefficient-staleness regrid test; pass iff it exits 0."""
    table = os.path.join(testutils._repo_root(), "inputs", "ionmix", "al-imx-004.cn4")
    passed = testutils.run_unit_test(NAME, args=[f"mhd/eos_table={table}"])
    assert passed, (
        "local_coeff_regrid_test failed: eta_resb and/or fld_chi_cell did not match the "
        "current state after a dynamic AMR regrid (stale coefficient field)"
    )

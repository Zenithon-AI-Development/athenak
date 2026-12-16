"""
Auto-collected wrapper for the cn4 EOS dimensional-anchor pgen-based unit test
(#209/#210).

Builds src/pgen/unit_tests/ionmix_cn4_units_test.cpp
(-D PROBLEM=unit_tests/ionmix_cn4_units_test) into the isolated tst/build_unit directory,
runs it against the REAL committed aluminum IONMIX table (inputs/ionmix/al-imx-004.cn4)
at the B1 deck's <units> and ion mass, and asserts it exited 0.

The test pins the ABSOLUTE dimensional scale of the cn4 EOS ingestion.  The cn4 EOS
blocks are Joule-based (J/g, J/cm^3); the reader must convert J -> erg (x 1e7) at load,
or every tabulated_3t pressure/energy/c_v is 1e7x too small in code units (#209).  At
the exact table node rho = 4.4804 g/cc, T = 1000 eV of the committed Al table it checks
the ion pressure, electron pressure, electron and ion specific energies and electron
heat capacity after EosTable3T::ScaleToCodeUnits.

Oracle: Layer 1 -- analytic.  (A) first principles: p_ion at the node equals the
ideal-gas n_i k_B T from CODATA constants and the B1 <units> (rtol 2e-4; the table
records nkT to ~4 digits), independent of the reader and of the file's unit
convention.  (B) file oracle: p_ion, p_ele, e_ele, e_ion and c_v,ele equal the raw
cn4 records converted J -> erg -> code (values hard-coded from an independent python
decode of the committed table; rtol 1e-9).  Part (B) alone would be other-code, like
the cn4 EOS/opacity tests; the type is analytic because (A) is the independent anchor.
"""

# Modules
import os

import test_suite.testutils as testutils


def test_run():
    """Build + run the degeneracy-floor unit test; pass iff it exits 0."""
    table = os.path.join(
        testutils._repo_root(), "inputs", "ionmix", "al-imx-004.cn4")
    passed = testutils.run_unit_test(
        "ionmix_cn4_units_test",
        args=[f"problem/eos_table={table}"],
    )
    assert passed, (
        "ionmix_cn4_units_test reported a failing check (nonzero exit)"
    )

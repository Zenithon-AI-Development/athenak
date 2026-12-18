"""
Auto-collected wrapper for the tabulated-EOS cold-start unit test (#377).

Builds src/pgen/unit_tests/eos_cold_start_test.cpp
(-D PROBLEM=unit_tests/eos_cold_start_test) into the isolated tst/build_unit directory
and runs it with ``<mhd> eos_cold_start = true`` against BOTH committed IONMIX tables
the MagLIF benchmarks use: aluminum (al-imx-004.cn4, 1 eV floor; B1) and beryllium
(Be-006-imx.cn4, 0.2 eV floor; B2), so the correction is checked table-agnostically.

Oracle: Layer 1 -- analytic. Thermodynamics: the added term is a density-only Helmholtz
free energy phi(rho), so p_c = rho^2 dphi/drho (Gibbs relation, checked by a centred
finite difference), phi differences equal a Simpson quadrature of p_f/r^2 computed
independently of the closed-form segment sum, the floor isotherm is pressure-free by
definition, e -> T -> e round-trips exactly, and the isentropic sound speed
c^2 = (dp/drho)_e + (p/rho^2)(dp/de)_rho is real (c^2 > 0) and bounded by the
uncorrected table's (so the LLF/newdt wave-speed estimate stays an upper bound).
"""

# Modules
import os

import pytest
import test_suite.testutils as testutils

# table, ion mass [g], cold valence Z*, solid reference density [code, 2.7 g/cc units]
TABLES = {
    "al": ("al-imx-004.cn4", 4.4804e-23, 3.0, 1.0),
    "be": ("Be-006-imx.cn4", 1.4965e-23, 2.0, 1.85 / 2.7),
}


@pytest.mark.parametrize("mat", sorted(TABLES))
def test_run(mat):
    """Build + run the cold-start unit test on one table; pass iff it exits 0."""
    name, mion, zstar, rho0 = TABLES[mat]
    table = os.path.join(testutils._repo_root(), "inputs", "ionmix", name)
    passed = testutils.run_unit_test(
        "eos_cold_start_test",
        args=[
            f"mhd/eos_table={table}",
            f"mhd/eos_mass_per_ion={mion}",
            f"mhd/eos_deg_zstar={zstar}",
            f"mhd/eos_deg_rho0={rho0}",
        ],
    )
    assert passed, f"eos_cold_start_test ({mat}) reported a failing check"
